# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Common RL helper classes and functions."""

import functools
import inspect
import types
from typing import Any, ClassVar, Iterable, Mapping, Sequence, TypeAlias

from absl import logging
import flax
from flax import nnx
import jax
from jax import numpy as jnp
import jax.tree_util as jtu
import numpy as np
from tunix.common import datatypes
from tunix.rl.common import packing
from tunix.rl.common import sharded_logps_head
from tunix.sft import utils

ArrayLike: TypeAlias = datatypes.ArrayLike
MetricReducer: TypeAlias = datatypes.MetricReducer
make_causal_attn_mask = utils.make_causal_attn_mask
build_positions_from_mask = utils.build_positions_from_mask


class RepeatIterable(Iterable[Any]):
  """An iterable that processes a list of rollout batches.

  For each rollout batch, it shuffles its contents, slices it into mini-batches,
  and yields them sequentially before moving to the next rollout batch. This
  entire process is repeated for a specified number of epochs.
  """

  def __init__(
      self,
      data: list[Any],
      repeat: int,
      mini_batch_size: int | None = None,
      shuffle: bool = False,
      key: jnp.ndarray | None = None,
  ):
    self._data = data

    self.repeat = repeat
    self.mini_batch_size = mini_batch_size

    self.shuffle = shuffle
    self.key = key if key is not None else jax.random.PRNGKey(0)

    # Maintain a private, mutable `mini_batch_size`, for simpler code.
    self._mini_batch_size = mini_batch_size

  def _shuffle_and_slice_one_batch(self, rollout_batch: Any):
    """A generator that shuffles and slices a single rollout batch."""
    leaves, _ = jtu.tree_flatten(rollout_batch)
    rollout_batch_size = leaves[0].shape[0]

    if self.mini_batch_size is None:
      self._mini_batch_size = rollout_batch_size

    if rollout_batch_size % self._mini_batch_size != 0:
      raise ValueError(
          "Each rollout batch's size must be divisible by `mini_batch_size`."
      )
    num_mini_batches = rollout_batch_size // self._mini_batch_size

    # Shuffle indices.
    if self.shuffle:
      self.key, _ = jax.random.split(self.key)
      shuffled_indices = jax.random.permutation(self.key, rollout_batch_size)
    else:
      shuffled_indices = jnp.arange(rollout_batch_size)

    # Slice the rollout batch into mini-batches.
    for i in range(num_mini_batches):
      start = i * self._mini_batch_size  # pyrefly: ignore[unsupported-operation]
      end = start + self._mini_batch_size  # pyrefly: ignore[unsupported-operation]
      batch_indices = shuffled_indices[start:end]

      mini_batch = jtu.tree_map(
          lambda leaf, indices=batch_indices: leaf[indices], rollout_batch
      )
      yield mini_batch

  def __iter__(self):
    """The main generator for the iterable."""
    for _ in range(self.repeat):
      for rollout_batch in self._data:
        yield from self._shuffle_and_slice_one_batch(rollout_batch)


ArrayType = jax.Array | np.ndarray


@flax.struct.dataclass(frozen=True)
class TrainExample:
  prompt_ids: ArrayType
  prompt_mask: ArrayType
  completion_ids: ArrayType
  completion_mask: ArrayType
  advantages: ArrayType
  ref_per_token_logps: ArrayType | None
  old_per_token_logps: ArrayType | None
  segment_ids: ArrayType | None = None
  segment_positions: ArrayType | None = None
  # Static (JIT-compile-time) upper bound on segments per packed row, including
  # the padding bucket (segment 0). Set by `pack_sequences` to
  # ``max_token_budget + 1`` -- a pack of ``budget`` tokens holds at most
  # ``budget`` segments (each >= 1 token), so this never overflows. Kept
  # ``pytree_node=False`` so it is a static Python int (a fixed value every
  # step -> the segment-aware loss compiles once, no per-step recompilation).
  num_segments: int | None = flax.struct.field(default=None, pytree_node=False)
  is_update_step: ArrayType | None = None
  # Truncated importance-sampling correction weights for off-policy
  # correction between the rollout sampler and the trainer. Per-token,
  # detached, multiplied into the policy-gradient loss BEFORE aggregation
  # to dampen positions where the trainer's recomputed log-probability
  # diverges from the rollout sampler's. ``None`` disables the correction.
  sampler_is_weights: ArrayType | None = None
  # The rollout sampler's `[B, C, k]` top-k token ids and log probs at each
  # completion position, used by Score Centering (arXiv:2609.20807).
  old_topk_token_ids: ArrayType | None = None
  old_topk_logps: ArrayType | None = None
  # `[B, P + C, num_layers, top_k]` MoE experts the rollout routed through,
  # laid out over the same `[prompt | completion]` padding as the token ids.
  # When set, a model that accepts `forced_routed_experts` replays these
  # instead of re-running its router. `-1` marks a slot to leave to the router.
  routed_experts: ArrayType | None = None
  sampler_agreement_applied: bool = flax.struct.field(
      default=False, pytree_node=False
  )

  def to_jax_array(self) -> "TrainExample":
    """Returns a copy of the batch with all array fields moved to JAX array."""
    return jax.tree.map(
        lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x,
        self,
    )


def compute_kl_divergence(
    per_token_logps: jax.Array,
    ref_per_token_logps: jax.Array,
    method: str = "low_var_kl",
    clamp_value: float | None = None,
) -> jax.Array:
  """Compute per token KL divergence between trained and reference policy.

  Based on `method`, we compute one of three kinds of KL divergence:
  - "kl": Unbiased, high-variance estimator. Simple Forward KL:
    `logp - ref_logp`.
  - "mse_kl": Biased, low-variance estimator. Squared log-difference:
    `0.5 * (logp - ref_logp)^2`.
  - "low_var_kl": Unbiased, low-variance estimator. J. Schulman low-variance
    approx: `(r - 1) - log r`, where `r = q/p = exp(ref_logp - logp)`.

  Args:
    per_token_logps: Per token log probabilities from the trained policy.
    ref_per_token_logps: Per token log probabilities from the reference policy.
    method: KL penalty method. Defaults to "low_var_kl".
    clamp_value: Optional symmetric clamp applied to the returned KL, i.e.
      `clip(kl, -clamp_value, +clamp_value)`. `None` (default) disables the
      clamp and preserves prior behavior. Set to a positive float (e.g.
      `10000.0`) to bound rare outliers — useful when the trained policy briefly
      drifts far from the reference and the `low_var_kl` estimator's `exp(diff)`
      term can overflow fp32 / saturate bf16.

  Returns:
    KL divergence.
  """
  per_token_logps = per_token_logps.astype(jnp.float32)
  if ref_per_token_logps is not None:
    ref_per_token_logps = ref_per_token_logps.astype(jnp.float32)
    per_token_logps = jnp.where(
        jnp.isnan(per_token_logps),
        -100.0,
        jnp.clip(per_token_logps, min=-100.0, max=100.0),
    )
    ref_per_token_logps = jnp.where(
        jnp.isnan(ref_per_token_logps),
        -100.0,
        jnp.clip(ref_per_token_logps, min=-100.0, max=100.0),
    )

  if method == "kl":
    kl = per_token_logps - ref_per_token_logps
  elif method == "mse_kl":
    kl = 0.5 * jnp.square(per_token_logps - ref_per_token_logps)
  elif method == "low_var_kl":
    diff = jnp.clip(ref_per_token_logps - per_token_logps, -20.0, 20.0)
    kl = jnp.exp(diff) - diff - 1
  else:
    raise ValueError(
        "`method` must be one of 'kl', 'mse_kl', 'low_var_kl'. Received:"
        f" {method}"
    )

  if clamp_value is not None:
    kl = jnp.clip(kl, -clamp_value, clamp_value)
  return kl


def selective_log_softmax(logits: jax.Array, input_ids: jax.Array) -> jax.Array:
  """Computes log probabilities at `input_ids` (`[B, L]` or `[B, L, K]`)."""
  logits_f32 = sharded_logps_head.sanitize_logits_f32(logits)
  idx = input_ids[..., None] if input_ids.ndim < logits.ndim else input_ids
  logps = jnp.take_along_axis(logits_f32, idx, axis=-1) - jax.nn.logsumexp(
      logits_f32, axis=-1, keepdims=True
  )
  return logps.squeeze(-1) if input_ids.ndim < logits.ndim else logps


pad_topk = packing.pad_topk


def compute_score_centering_correction(
    trainer_topk_logps: jax.Array,
    sampler_topk_logps: jax.Array,
    sampler_is: str | None,
    sampler_is_threshold: float | None,
    eps: float,
    completion_mask: jax.Array | None = None,
    has_sampler_is_weights: bool = True,
) -> tuple[jax.Array, dict[str, utils.WeightedMetric]]:
  """Zero-value Score Centering gradient correction and weighted diagnostics."""
  sg_p = jax.lax.stop_gradient(trainer_topk_logps).astype(jnp.float32)
  sg_q = jax.lax.stop_gradient(sampler_topk_logps).astype(jnp.float32)
  valid = jnp.isfinite(sg_q)
  safe_p = jnp.where(valid, sg_p, -1e9)
  safe_q = jnp.where(valid, sg_q, -1e9)
  p = jnp.where(valid, jnp.exp(safe_p), 0.0)
  q = jnp.where(valid, jnp.exp(safe_q), 0.0)
  head_mass_q = jnp.sum(q, axis=-1)
  rho = jnp.maximum(1.0 - head_mass_q, eps) / jnp.maximum(
      1.0 - jnp.sum(p, axis=-1), eps
  )
  if sampler_is == "token" and has_sampler_is_weights:
    c = jnp.inf if sampler_is_threshold is None else sampler_is_threshold
    w = jnp.minimum(jnp.exp(jnp.clip(safe_p - safe_q, -20.0, 20.0)), c)
    alpha = jnp.minimum(1.0, c * rho)
  else:
    w, alpha = 1.0, rho
  coeff = jnp.where(valid, q * w - alpha[..., None] * p, 0.0)

  has_valid_topk = jnp.any(valid, axis=-1)
  valid_pos = (
      has_valid_topk
      if completion_mask is None
      else (completion_mask > 0) & has_valid_topk
  )
  mask_f = valid_pos.astype(jnp.float32)
  denom = jnp.sum(mask_f)
  stats = {
      f"rollout_corr/score_centering/{name}_mean": utils.WeightedMetric(
          jnp.sum(val * mask_f), denom, min_denom=1.0
      )
      for name, val in (
          ("head_mass_q", head_mass_q),
          ("tail_ratio_rho", rho),
          ("abs_coeff_sum", jnp.sum(jnp.abs(coeff), axis=-1)),
      )
  }
  safe_trainer_logps = jnp.where(
      valid, trainer_topk_logps.astype(jnp.float32), 0.0
  )
  raw = jnp.sum(jax.lax.stop_gradient(coeff) * safe_trainer_logps, axis=-1)
  return raw - jax.lax.stop_gradient(raw), stats


# TODO(tsbao): remove this once old callsite is cleaned up.
@nnx.jit(static_argnames=("logits_to_keep",))
def get_per_token_logps(
    model: nnx.Module,
    input_tokens: jax.Array,
    positions: jax.Array,
    attn_mask: jax.Array,
    logits_to_keep: int,
    images: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Computes the per-token log probabilities."""
  kwargs = {} if images is None else {"images": images}
  logits, _ = model(
      input_tokens,
      positions=positions,
      attention_mask=attn_mask,
      cache=None,
      **kwargs,
  )
  logits = logits[:, -logits_to_keep - 1 : -1, :]
  input_tokens = input_tokens[:, -logits_to_keep:]
  per_token_logps = selective_log_softmax(logits, input_tokens)
  return per_token_logps


# TODO(abheesht): This is computed 4 times - twice in `compute_per_token_logps`
# and twice in `compute_score`. We can factor this out and compute it just once.
@functools.partial(jax.jit, static_argnames=("pad_id", "eos_id"))
def process_ids(
    prompt_tokens: jax.Array,
    completion_tokens: jax.Array,
    pad_id: int,
    eos_id: int,
    segment_ids: jax.Array | None = None,
    segment_positions: jax.Array | None = None,
    token_mask: jax.Array | None = None,
):
  """Processes prompt and completion ids.

  Args:
    prompt_tokens: jax.Array token IDs for prompt. If sequence packing is
      enabled, prompt_tokens will be empty (shape [B, 0]), because prompts and
      completions are already concatenated into completion_tokens.
    completion_tokens: jax.Array token IDs for completion. If sequence packing
      is enabled, completion_tokens functions as a unified 1D buffer holding
      pre-concatenated mixed prompt and completion boundaries padded
      sequentially.
    pad_id: pad token identifier.
    eos_id: end of sequence identifier.
    completion_mask: optional attention weights mapping completion sequences.
    segment_ids: optional 1D sequential document identifiers used for packing.
    segment_positions: optional 1D local position indices used for packing.
    token_mask: Explicit `[B, prompt_len + completion_len]` valid positions;
      distinct from a sampled-token loss mask. Cannot accompany packed segments.
  """
  prompt_completion_ids = jnp.concat([prompt_tokens, completion_tokens], axis=1)

  if segment_ids is not None:
    if token_mask is not None:
      raise ValueError("Use packed segment metadata or token_mask, not both")
    # Positions are either provided or must be computed correctly (assumed
    # provided for packed).
    if segment_positions is None:
      raise ValueError(
          "segment_positions must be explicitly provided for packed sequences. "
      )
    attn_mask = None  # Relies on segment_ids inside the model
    # Packed callers supply their own segment_ids that already separate
    # distinct documents in the buffer; no need for an additional padding
    # mask here.
    return prompt_completion_ids, segment_positions, attn_mask, None

  if token_mask is None:
    prompt_mask = prompt_tokens != pad_id
    completion_mask = completion_tokens != pad_id
    prompt_completion_mask = jnp.concatenate(
        [prompt_mask, completion_mask], axis=-1
    )
  else:
    if token_mask.shape != prompt_completion_ids.shape:
      raise ValueError("token_mask must match the full prompt/completion shape")
    prompt_completion_mask = token_mask.astype(jnp.bool_)
  positions = build_positions_from_mask(prompt_completion_mask)
  attn_mask = make_causal_attn_mask(prompt_completion_mask)

  # 1-D per-position non-pad mask for the full prompt+completion sequence.
  # Used as ``segment_ids`` by attention kernels that cannot consume the 2-D
  # ``attn_mask`` directly (e.g. pallas splash attention takes only a causal
  # mask kernel-side and respects per-position segment ids to suppress
  # cross-segment attention). With pad=0 and real=1, a real position never
  # attends to a pad position regardless of where padding lives in the
  # sequence (typically left-padded for prompt-side alignment).
  input_seg_ids = prompt_completion_mask.astype(jnp.int32)

  return prompt_completion_ids, positions, attn_mask, input_seg_ids


# Marks a router-replay slot the trainer must leave to the model's own router.
# `-1` and not `0`, because expert 0 is a real expert.
UNSET_ROUTED_EXPERT = -1


def align_routed_experts(
    routed_experts: Sequence[np.ndarray | None] | None,
    completion_lengths: Sequence[int],
    prompt_width: int,
    completion_width: int,
) -> np.ndarray | None:
  """Lays rollout routing out over the padded `[prompt | completion]` stream.

  The rollout reports `[prompt_len + completion_len, num_layers, top_k]` per
  generation, while the trainer sees prompts left-padded to `prompt_width` and
  completions right-padded to `completion_width`. Routing has to be padded the
  same way, or every replayed expert detaches from the token it was captured
  for -- a silent wrong-answer bug rather than a crash.

  Args:
    routed_experts: One array per generation, or None. Replay is all-or-nothing:
      if any row is missing, the whole batch falls back to the model's own
      router rather than mixing replayed and fresh rows.
    completion_lengths: Unpadded completion length per generation. The prompt /
      completion split cannot be inferred from the widths alone, since both
      sides are padded.
    prompt_width: Padded prompt length.
    completion_width: Padded completion length.

  Returns:
    `[B, prompt_width + completion_width, num_layers, top_k]`, or None.
  """
  if not routed_experts or any(r is None for r in routed_experts):
    return None
  if len(routed_experts) != len(completion_lengths):
    raise ValueError(
        f"got {len(routed_experts)} routing rows but"
        f" {len(completion_lengths)} completion lengths"
    )

  rows = []
  for routed, completion_len in zip(routed_experts, completion_lengths):
    routed = np.asarray(routed, dtype=np.int16)
    if routed.ndim != 3:
      raise ValueError(
          "routed_experts must be [length, num_layers, top_k]; got shape"
          f" {routed.shape}"
      )
    # Prompts are left-padded, so an over-long one keeps its tail; completions
    # are right-padded, so an over-long one keeps its head.
    split = max(routed.shape[0] - completion_len, 0)
    kept_prompt_start = max(split - prompt_width, 0)
    kept_completion_end = split + min(routed.shape[0] - split, completion_width)
    prompt_part = routed[kept_prompt_start:split]
    completion_part = routed[split:kept_completion_end]
    row = np.full(
        (prompt_width + completion_width,) + routed.shape[1:],
        UNSET_ROUTED_EXPERT,
        dtype=np.int16,
    )
    row[prompt_width - prompt_part.shape[0] : prompt_width] = prompt_part
    row[prompt_width : prompt_width + completion_part.shape[0]] = (
        completion_part
    )
    rows.append(row)
  return np.stack(rows)


@functools.cache
def _call_contains_by_type(target_cls: type[Any], target_arg: str) -> bool:
  """Determines if a class' call function contains a target argument and caches the result."""

  try:
    sig = inspect.signature(target_cls.__call__)
    return (target_arg in sig.parameters) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
  except Exception:
    return False


def model_call_contains(model, target_arg: str) -> bool:
  """Determines if a model's call function contains a target argument"""

  target_obj = model.transformer if hasattr(model, "transformer") else model

  return _call_contains_by_type(type(target_obj), target_arg)


def decode_routed_experts_jax(routed_experts: jax.Array) -> jax.Array:
  """Decodes batched `+1`-shifted `uint8`/`uint10` `routed_experts` to `int32`.

  Only batched layouts are accepted:
  - Mode 2 (`uint10` packed as 4 values per 5 bytes, 5D `(B, T, L, K // 4, 5)`
    or tail-packed `(B, T, L, 1, ceil(10 * K / 8))` `uint8`): branchless bitwise
    shift/mask unpack followed by `- 1` offset.
  - Mode 1 (`+1`-shifted `uint8`, 4D `(B, T, L, K)` `uint8`, including
    `K == 5`): `routed_experts.astype(jnp.int32) - 1`.
  - Raw `int16` / `int32` (4D `(B, T, L, K)`):
    `jnp.asarray(routed_experts, dtype=jnp.int32)`.

  Args:
    routed_experts: Batched `routed_experts` array (`uint8`, `int16`, or
      `int32`).

  Returns:
    4D `(B, T, L, K)` `jnp.int32` array with `-1` for unset positions.
  """
  arr = jnp.asarray(routed_experts)
  if arr.dtype == jnp.uint8:
    if arr.ndim == 5:
      top_k = packing.uint10_logical_k(arr.shape[3], arr.shape[4])
      if top_k is not None:
        if arr.shape[4] != 5:
          pad_b = (5 - arr.shape[4] % 5) % 5
          arr = jnp.pad(arr, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_b)))
          arr = arr.reshape(*arr.shape[:3], arr.shape[4] // 5, 5)
        b0 = arr[..., 0].astype(jnp.int32)
        b1 = arr[..., 1].astype(jnp.int32)
        b2 = arr[..., 2].astype(jnp.int32)
        b3 = arr[..., 3].astype(jnp.int32)
        b4 = arr[..., 4].astype(jnp.int32)
        v0 = (b0 | ((b1 & 0x03) << 8)) - 1
        v1 = ((b1 >> 2) | ((b2 & 0x0F) << 6)) - 1
        v2 = ((b2 >> 4) | ((b3 & 0x3F) << 4)) - 1
        v3 = ((b3 >> 6) | (b4 << 2)) - 1
        stacked = jnp.stack([v0, v1, v2, v3], axis=-1)
        return stacked.reshape(*arr.shape[:-2], arr.shape[-2] * 4)[..., :top_k]
    if arr.ndim == 4:
      return arr.astype(jnp.int32) - jnp.int32(1)
    raise ValueError(
        "decode_routed_experts_jax expects a batched 4D (B, T, L, K) uint8 or"
        " 5D (B, T, L, K // 4, 5) / (B, T, L, 1, ceil(10 * K / 8)) uint10"
        f" array, got shape={arr.shape}."
    )
  if arr.ndim != 4:
    raise ValueError(
        "decode_routed_experts_jax expects a batched 4D (B, T, L, K)"
        f" int16/int32 array, got dtype={arr.dtype} and shape={arr.shape}."
    )
  return arr.astype(jnp.int32)


def _prepare_target_ids(
    input_tokens_to_keep: jax.Array,
    topk_token_ids: jax.Array | None,
    expected_shape: tuple[int, ...],
) -> jax.Array:
  """Combines `[B, L]` target ids with aligned `[B, S, K]` top-k ids."""
  if topk_token_ids is None:
    return input_tokens_to_keep
  if topk_token_ids.ndim != 3 or topk_token_ids.shape[:2] != expected_shape:
    raise ValueError(
        f"topk_token_ids must have shape {(*expected_shape, 'K')}, got"
        f" {topk_token_ids.shape}."
    )
  offset = topk_token_ids.shape[1] - input_tokens_to_keep.shape[1]
  return jnp.concatenate(
      [input_tokens_to_keep[..., None], topk_token_ids[:, offset:, :]], axis=-1
  )


def _format_logp_outputs(
    logps: jax.Array,
    entropy: jax.Array | None,
    has_topk: bool,
    stop_gradient: bool,
    segment_ids: jax.Array | None,
) -> (
    jax.Array
    | tuple[jax.Array, jax.Array]
    | tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]
):
  """Masks pad-to-segment transitions, applies `stop_gradient`, splits top-k."""
  if segment_ids is not None:
    # Zero out transitions from padding (segment_ids == 0) into a real segment
    # (segment_ids > 0), such as at `t = shift` after leading padding under
    # `pad_position="start"` or after an inter-segment alignment gap. Under
    # `pad_position="end"` the first segment starts at `t = 0`, where log-probs
    # are already zero-padded by callers (unchunked entropy at `t = 0` is
    # masked out by `completion_mask` downstream). Masking `0 -> >0`
    # transitions ensures the first token after padding has 0.0 log-prob and
    # entropy and zero backward cotangent into `hidden_states[:, t - 1]`.
    after_pad = (segment_ids[:, :-1] == 0) & (segment_ids[:, 1:] > 0)
    after_pad_mask = jnp.pad(
        after_pad, ((0, 0), (1, 0)), constant_values=False
    )
    logp_mask = after_pad_mask[..., None] if has_topk else after_pad_mask
    logps = jnp.where(logp_mask, 0.0, logps)
    if entropy is not None:
      entropy = jnp.where(after_pad_mask, 0.0, entropy)
  if stop_gradient:
    logps = jax.lax.stop_gradient(logps)
    if entropy is not None:
      entropy = jax.lax.stop_gradient(entropy)
  per_token = logps[..., 0] if has_topk else logps
  result = per_token if entropy is None else (per_token, entropy)
  return (result, logps[..., 1:]) if has_topk else result


_COMPUTE_PER_TOKEN_LOGPS_STATIC_ARGNAMES = (
    "pad_id",
    "eos_id",
    "stop_gradient",
    "return_entropy",
    "temperature",
    "chunk_size",
    "is_zero_tim",
)


def _compute_per_token_logps_impl(
    graphdef,
    state,
    prompt_tokens: jax.Array,
    completion_tokens: jax.Array,
    pad_id: int,
    eos_id: int,
    images: jax.Array | None = None,
    stop_gradient: bool = True,
    return_entropy: bool = False,
    segment_ids: jax.Array | None = None,
    segment_positions: jax.Array | None = None,
    temperature: float = 1.0,
    chunk_size: int = 0,
    routed_experts: jax.Array | None = None,
    token_mask: jax.Array | None = None,
    topk_token_ids: jax.Array | None = None,
    is_zero_tim: bool = False,
) -> (
    jax.Array
    | tuple[jax.Array, jax.Array]
    | tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]
):
  body_fn = _compute_per_token_logps_body
  if is_zero_tim:
    # TODO(yatlas): Support sequence packing with Zero-TIM once packed segments
    # are aligned to `paged_attention.online_update_width()` via
    # `packing.pack_chunk(..., segment_alignment_boundary=...)`.
    if segment_ids is not None:
      raise ValueError(
          "is_zero_tim=True is not supported with sequence packing"
          " (segment_ids is not None)."
      )
    from tunix.experimental.zero_tim_hijax import intercept  # pylint: disable=g-import-not-at-top

    body_fn = intercept.canonicalize_fn(body_fn, is_zero_tim=True)
  return body_fn(
      graphdef,
      state,
      prompt_tokens,
      completion_tokens,
      pad_id=pad_id,
      eos_id=eos_id,
      images=images,
      stop_gradient=stop_gradient,
      return_entropy=return_entropy,
      segment_ids=segment_ids,
      segment_positions=segment_positions,
      temperature=temperature,
      chunk_size=chunk_size,
      routed_experts=routed_experts,
      token_mask=token_mask,
      topk_token_ids=topk_token_ids,
      is_zero_tim=is_zero_tim,
  )


_compute_per_token_logps_jitted = jax.jit(
    _compute_per_token_logps_impl,
    static_argnames=_COMPUTE_PER_TOKEN_LOGPS_STATIC_ARGNAMES,
)
_compute_per_token_logps_zero_tim_jitted = jax.jit(
    _compute_per_token_logps_impl,
    static_argnames=_COMPUTE_PER_TOKEN_LOGPS_STATIC_ARGNAMES,
    compiler_options={"xla_allow_excess_precision": False},
)


def compute_per_token_logps(
    graphdef,
    state,
    prompt_tokens: jax.Array,
    completion_tokens: jax.Array,
    pad_id: int,
    eos_id: int,
    images: jax.Array | None = None,
    stop_gradient: bool = True,
    return_entropy: bool = False,
    segment_ids: jax.Array | None = None,
    segment_positions: jax.Array | None = None,
    temperature: float = 1.0,
    chunk_size: int = 0,
    routed_experts: jax.Array | None = None,
    token_mask: jax.Array | None = None,
    topk_token_ids: jax.Array | None = None,
    is_zero_tim: bool = False,
) -> (
    jax.Array
    | tuple[jax.Array, jax.Array]
    | tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]
):
  """Computes the per-token log probabilities.

  Args:
    graphdef: Flax NNX GraphDef.
    state: Flax NNX State.
    prompt_tokens: jax.Array token IDs for prompt. If sequence packing is
      enabled, prompt_tokens will be empty (shape [B, 0]), because prompts and
      completions are already concatenated into completion_tokens.
    completion_tokens: jax.Array token IDs for completion. If sequence packing
      is enabled, completion_tokens functions as a unified 1D buffer holding
      pre-concatenated mixed prompt and completion boundaries padded
      sequentially.
    pad_id: pad token identifier.
    eos_id: end of sequence identifier.
    images: optional images array.
    stop_gradient: whether to stop gradient.
    return_entropy: whether to return per token entropy.
    segment_ids: optional 1D sequential document identifiers used for packing.
    segment_positions: optional 1D local position indices used for packing.
    temperature: temperature used for rollout.
    chunk_size: If not 0, computes the log probabilities in sequence chunks of
      this size. For packed rows (`segment_ids is not None`) on a compatible
      multi-device mesh, runs the sharded, fused chunked head automatically and
      falls back to `compute_chunked_logps` otherwise.
    routed_experts: Optional `[B, T, num_layers, top_k]` MoE experts captured
      during rollout (either `int16`/`int32`, `+1`-shifted `uint8`, or 5D `[B,
      T, num_layers, top_k // 4, 5]` / `[B, T, num_layers, 1, ceil(10 * top_k /
      8)]` `+1`-shifted `uint10`). Decoded on device and forwarded to the model
      as `forced_routed_experts` -- the name MaxText's adapter uses -- so it
      replays this routing instead of re-running its router. Ignored by models
      that do not accept the kwarg.
    token_mask: Optional explicit valid positions for prompt plus completion.
    topk_token_ids: Optional `[B, L, K]` token ids (e.g. the rollout sampler's
      top-k) whose log probs are also returned. Aligned with `completion_tokens`
      (the full packed row when `segment_ids` is set).
    is_zero_tim: Whether to canonicalize order-sensitive ops for Zero-TIM.

  Returns:
    per_token_logps: jax.Array token-level logarithmic values.
      Without sequence packing, returns log probs for completion tokens only,
      with shape `[B, completion_len]`. With sequence packing, returns log
      probs for the full packed sequence padded out (since prompts and
      completions of multiple sequences are concatenated), with shape `[B,
      FullSeqLen]`.
    entropy: optional per-token entropy jax.Array of shape matches
    per_token_logps,
      returned if return_entropy is True.
    With `topk_token_ids`, returns `(result, topk_logps)`: the value above and
    the `[B, L, K]` log probs of `topk_token_ids`.
  """
  # `compiler_options` is only allowed on top-level `jax.jit`; when called
  # nested inside `train_step` (traced inputs), use the plain jitted wrapper.
  use_zero_tim_jit = is_zero_tim and not isinstance(
      prompt_tokens, jax.core.Tracer
  )
  fn = (
      _compute_per_token_logps_zero_tim_jitted
      if use_zero_tim_jit
      else _compute_per_token_logps_jitted
  )
  return fn(
      graphdef,
      state,
      prompt_tokens,
      completion_tokens,
      pad_id=pad_id,
      eos_id=eos_id,
      images=images,
      stop_gradient=stop_gradient,
      return_entropy=return_entropy,
      segment_ids=segment_ids,
      segment_positions=segment_positions,
      temperature=temperature,
      chunk_size=chunk_size,
      routed_experts=routed_experts,
      token_mask=token_mask,
      topk_token_ids=topk_token_ids,
      is_zero_tim=is_zero_tim,
  )


def _compute_per_token_logps_body(
    graphdef,
    state,
    prompt_tokens: jax.Array,
    completion_tokens: jax.Array,
    *,
    pad_id: int,
    eos_id: int,
    images: jax.Array | None,
    stop_gradient: bool,
    return_entropy: bool,
    segment_ids: jax.Array | None,
    segment_positions: jax.Array | None,
    temperature: float,
    chunk_size: int,
    routed_experts: jax.Array | None,
    token_mask: jax.Array | None,
    topk_token_ids: jax.Array | None,
    is_zero_tim: bool,
) -> (
    jax.Array
    | tuple[jax.Array, jax.Array]
    | tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]
):
  model = nnx.merge(graphdef, state)

  input_tokens, calculated_positions, attn_mask, input_seg_ids = process_ids(
      prompt_tokens,
      completion_tokens,
      pad_id,
      eos_id,
      segment_ids,
      segment_positions,
      token_mask,
  )

  # Zero-TIM: roll each left-padded row so its first real token is at index 0,
  # as in the sampler's paged KV cache. Splash attention's online-softmax
  # update boundaries then fall on the same tokens as the sampler's RPA.
  start_idx = None
  model_input_tokens = input_tokens
  if is_zero_tim and segment_ids is None and input_seg_ids is not None:
    start_idx = jnp.argmax(input_seg_ids, axis=-1)
    roll_left_1d = jax.vmap(lambda x, s: jnp.roll(x, -s, axis=0))
    roll_left_2d = jax.vmap(
        lambda m, s: jnp.roll(jnp.roll(m, -s, axis=0), -s, axis=1)
    )
    model_input_tokens = roll_left_1d(input_tokens, start_idx)
    calculated_positions = roll_left_1d(calculated_positions, start_idx)
    attn_mask = roll_left_2d(attn_mask, start_idx)
    input_seg_ids = roll_left_1d(input_seg_ids, start_idx)
    if routed_experts is not None:
      routed_experts = roll_left_1d(routed_experts, start_idx)

  model_kwargs = {
      "positions": calculated_positions,
      "cache": None,
      "attention_mask": attn_mask,
  }
  if chunk_size > 0:
    sig = inspect.signature(model.__call__)
    if "skip_lm_head" not in sig.parameters:
      raise ValueError("Model __call__ must accept skip_lm_head.")
    if not hasattr(model, "compute_final_logits") or not callable(
        getattr(model, "compute_final_logits")
    ):
      raise ValueError(
          "Model must contain a function called compute_final_logits."
      )
    model_kwargs["skip_lm_head"] = True

  # Pass through any segment ids so the model's attention kernel can respect
  # them only if the model signature accepts it: caller-provided packing ids take
  # precedence; otherwise we pass the per-position non-pad mask derived in
  # ``process_ids`` so flash-attention variants that lack a separate
  # padding-mask input still skip pad positions.
  if model_call_contains(model, "segment_ids"):
    seg_to_pass = segment_ids if segment_ids is not None else input_seg_ids
    if seg_to_pass is not None:
      # Guard all-zero dummy padding rows (from batch-level padding) so
      # flash-attention and GDN kernels never encounter a completely empty row.
      seg_arr = jnp.asarray(seg_to_pass)
      if seg_arr.ndim >= 1 and seg_arr.shape[-1] > 0:
        row_all_zero = jnp.all(seg_arr == 0, axis=-1)
        seg_arr = seg_arr.at[..., 0].set(
            jnp.where(row_all_zero, 1, seg_arr[..., 0])
        )
      model_kwargs["segment_ids"] = seg_arr
  if images is not None:
    model_kwargs["images"] = images
  # Router replay. `forced_routed_experts` is the model-side name (MaxText's
  # adapter); only models that advertise it can consume it, so everything else
  # is unaffected.
  if routed_experts is not None and model_call_contains(
      model, "forced_routed_experts"
  ):
    model_kwargs["forced_routed_experts"] = decode_routed_experts_jax(
        routed_experts
    )

  outputs, _ = model(model_input_tokens, **model_kwargs)

  if segment_ids is not None:
    # Packed Mode: Evaluate the full sequence (mixed prompts + completions).
    # Since predicting token[i] requires logit[i-1], we skip the first token.
    # This shrinks the output shape to [Batch, FullSeqLen - 1]
    logits_to_keep = input_tokens.shape[1] - 1
  else:
    logits_to_keep = completion_tokens.shape[1]

  has_topk = topk_token_ids is not None
  packed_logp_pad = ((0, 0), (1, 0), (0, 0)) if has_topk else ((0, 0), (1, 0))

  if chunk_size > 0 and segment_ids is not None:
    sharded_out = sharded_logps_head.maybe_compute_sharded_chunked_logps(
        model,
        outputs,
        input_tokens,
        temperature,
        chunk_size,
        return_entropy,
        topk_token_ids=topk_token_ids,
    )
    if sharded_out is not None:
      return _format_logp_outputs(
          sharded_out[0], sharded_out[1], has_topk, stop_gradient, segment_ids
      )

  expected_shape = (
      input_tokens.shape if segment_ids is not None else completion_tokens.shape
  )
  target_ids = _prepare_target_ids(
      input_tokens[:, -logits_to_keep:], topk_token_ids, expected_shape
  )

  # Rows `-logits_to_keep - 1 : -1` of `outputs`, in the unrolled order. With
  # rolled rows, original row `p` is rolled row `p - start_idx`; gather just
  # those, rather than rolling all of `outputs` back, which materializes copies
  # of it (logits, at full vocab width, when unchunked).
  seq_len = outputs.shape[1]
  if start_idx is None:
    outputs = outputs[:, -logits_to_keep - 1 : -1, :]
  else:
    rows = jnp.arange(seq_len - logits_to_keep - 1, seq_len - 1)
    rows = (rows[None, :] - start_idx[:, None]) % seq_len
    outputs = jnp.take_along_axis(outputs, rows[..., None], axis=1)

  if chunk_size > 0:
    hidden_state = outputs
    out = compute_chunked_logps(
        model,
        hidden_state,
        target_ids,
        temperature,
        chunk_size,
        return_entropy,
    )
    per_token_logps, entropy = out if return_entropy else (out, None)
    if segment_ids is not None:
      per_token_logps = jnp.pad(
          per_token_logps, packed_logp_pad, constant_values=0.0
      )
      if entropy is not None:
        entropy = jnp.pad(entropy, ((0, 0), (1, 0)), constant_values=0.0)
    return _format_logp_outputs(
        per_token_logps, entropy, has_topk, stop_gradient, segment_ids
    )

  logits = outputs
  if temperature != 0.0 and temperature != 1.0:
    if is_zero_tim:
      logits = logits.astype(jnp.float32)
    logits /= temperature

  per_token_logps = selective_log_softmax(logits, target_ids)

  if segment_ids is not None:
    # Pad the front with 0.0 to restore [Batch, FullSeqLen] so logp[i] matches
    # token[i] without downstream mask slicing.
    per_token_logps = jnp.pad(
        per_token_logps, packed_logp_pad, constant_values=0.0
    )
    logits = jnp.pad(logits, ((0, 0), (1, 0), (0, 0)), constant_values=0.0)

  if stop_gradient:
    logits = jax.lax.stop_gradient(logits)
  entropy = compute_entropy_from_logits(logits) if return_entropy else None
  return _format_logp_outputs(
      per_token_logps, entropy, has_topk, stop_gradient, segment_ids
  )


@flax.struct.dataclass
class PearsonMetric(utils.WeightedMetric):
  """WeightedMetric subclass for exact parallel Pearson correlation via Chan's formula.

  Packs `(c_xy, c_xx, c_yy)` into `unreduced_sum` (shape `(3,)` per microbatch,
  or `(M, 3)` when stacked across `M` microbatches) and `(count, mean_x,
  mean_y)` into `denominator` (shape `(3,)` or `(M, 3)`).
  """

  cross_process_weighted_kind: ClassVar[str] = "pearson"

  def _stats_2d(self, xp: Any, dtype: Any = None) -> tuple[Any, Any]:
    raw_sum = xp.asarray(self.unreduced_sum, dtype=dtype)
    raw_denom = xp.asarray(self.denominator, dtype=dtype)
    sums, denoms = xp.atleast_2d(raw_sum), xp.atleast_2d(raw_denom)
    if (
        sums.ndim != 2
        or sums.shape[0] == 0
        or sums.shape[-1] != 3
        or denoms.shape != sums.shape
    ):
      raise ValueError(
          "PearsonMetric expects unreduced_sum and denominator of shape (3,)"
          f" or (M, 3), got {raw_sum.shape} and {raw_denom.shape}."
      )
    return sums, denoms

  @staticmethod
  def _combine_stats(
      sums: Any,
      denoms: Any,
      eps: float | None,
      min_denom: float | None,
      xp: Any,
  ) -> Any:
    """Combines 2D `(M, 3)` Pearson stats into a scalar via Chan's formula."""
    ns, mean_xs, mean_ys = denoms[:, 0], denoms[:, 1], denoms[:, 2]
    total_n = xp.sum(ns)
    safe_n = xp.where(total_n > 0, total_n, 1.0)
    idx = xp.argmax(ns > 0)
    sx = mean_xs - mean_xs[idx]
    sy = mean_ys - mean_ys[idx]
    dx = sx - xp.sum(ns * sx) / safe_n
    dy = sy - xp.sum(ns * sy) / safe_n
    c_xy = xp.sum(sums[:, 0] + ns * dx * dy)
    c_xx = xp.sum(sums[:, 1] + ns * dx * dx)
    c_yy = xp.sum(sums[:, 2] + ns * dy * dy)
    denom = xp.sqrt(xp.maximum(c_xx * c_yy, 0.0))
    if eps is not None:
      denom = denom + eps
    if min_denom is not None:
      denom = xp.maximum(denom, min_denom)
    safe_denom = xp.where(denom == 0, 1.0, denom)
    return xp.where((total_n > 0) & (denom != 0), c_xy / safe_denom, 0.0)

  def compute(self) -> jax.Array:
    """Computes Pearson correlation from single or stacked microbatches."""
    sums, denoms = self._stats_2d(jnp)
    return self._combine_stats(sums, denoms, self.eps, self.min_denom, jnp)

  @classmethod
  def reduce(cls, values: Iterable["PearsonMetric"]) -> float:
    """Combines single `(3,)` or stacked `(M, 3)` stats via Chan's formula."""
    values = list(values)
    if not values:
      return 0.0
    eps, min_denom = values[0].eps, values[0].min_denom
    if any(v.eps != eps or v.min_denom != min_denom for v in values[1:]):
      raise ValueError("PearsonMetric values must use consistent bounds.")
    blocks = [v._stats_2d(np, np.float64) for v in values]  # pylint: disable=protected-access
    sums = np.concatenate([b[0] for b in blocks], axis=0)
    denoms = np.concatenate([b[1] for b in blocks], axis=0)
    return float(cls._combine_stats(sums, denoms, eps, min_denom, np))


def make_pearson_metric(
    c_xy: jax.Array,
    c_xx: jax.Array,
    c_yy: jax.Array,
    count: jax.Array,
    mean_x: jax.Array,
    mean_y: jax.Array,
    min_denom: float = 1e-12,
) -> PearsonMetric:
  """Packs Chan's parallel covariance/variance sufficient statistics into a PearsonMetric."""
  return PearsonMetric(
      unreduced_sum=jnp.stack([c_xy, c_xx, c_yy]),
      denominator=jnp.stack([count, mean_x, mean_y]),
      min_denom=min_denom,
  )


_AgreementMetricValue = jax.Array | utils.WeightedMetric | PearsonMetric
_AgreementMetricEntry = tuple[_AgreementMetricValue, MetricReducer]
_AgreementMetrics = dict[str, _AgreementMetricEntry]


def _with_reducers(
    raw_metrics: Mapping[str, _AgreementMetricValue],
) -> _AgreementMetrics:
  """Pairs each `rollout_corr/*` metric value with its registry reducer."""
  return {k: (v, ROLLOUT_CORR_METRICS[k]) for k, v in raw_metrics.items()}


def _resolve_segment_ids(
    segment_ids: ArrayLike | None,
    comp_mask_shape: tuple[int, ...],
    num_segments: int | None,
) -> tuple[jax.Array | None, int]:
  """Validates optional packing `segment_ids` and resolves `num_segments`."""
  if segment_ids is None:
    return None, 0
  seg_ids_jnp = jnp.maximum(jnp.asarray(segment_ids, dtype=jnp.int32), 0)
  if seg_ids_jnp.shape != comp_mask_shape:
    raise ValueError(
        f"Shape mismatch: `segment_ids` ({seg_ids_jnp.shape}) must match "
        f"`completion_mask` ({comp_mask_shape})."
    )
  if num_segments is not None:
    resolved_num_segments = num_segments
  elif isinstance(seg_ids_jnp, jax.core.Tracer):
    resolved_num_segments = seg_ids_jnp.shape[-1] + 1
  else:
    resolved_num_segments = int(jnp.max(seg_ids_jnp)) + 1
  return seg_ids_jnp, resolved_num_segments


def _seq_stats(
    values: jax.Array,
    mask_f: jax.Array,
    seg_ids_jnp: jax.Array | None,
    num_segments: int,
) -> tuple[jax.Array, jax.Array]:
  """Pools masked token values into per-sequence (or per-segment) `(mean, active)`."""
  if seg_ids_jnp is None:
    seq_cnt = jnp.sum(mask_f, axis=-1, keepdims=True)
    seq_sum = jnp.sum(values * mask_f, axis=-1, keepdims=True)
    active_seq = seq_cnt > 0
  else:
    seq_cnt = segmented_count(seg_ids_jnp, num_segments, mask=mask_f)
    seq_sum = segmented_sum(values * mask_f, seg_ids_jnp, num_segments)
    active_seq = (seq_cnt > 0).at[:, 0].set(False)
  seq_mean = seq_sum / jnp.maximum(seq_cnt, 1.0)
  return seq_mean, active_seq


def _seq_to_tokens(
    seq_mask: jax.Array, seg_ids_jnp: jax.Array | None
) -> jax.Array:
  """Broadcasts a `[B, 1]` row mask or scatters a `[B, S]` segment mask to `[B, L]`."""
  if seg_ids_jnp is None:
    return seq_mask
  return jnp.take_along_axis(seq_mask, seg_ids_jnp, axis=1)


def _token_agreement_metrics(
    safe_rollout_logps: jax.Array,
    safe_trainer_logps: jax.Array,
    mask: jax.Array,
) -> tuple[jax.Array, _AgreementMetrics]:
  """Computes token-level `rollout_corr/*` logp/prob diff and Pearson metrics."""
  mask_f = mask.astype(jnp.float32)
  raw_mask_sum = mask_f.sum()
  mask_sum = jnp.maximum(raw_mask_sum, 1.0)

  diff = jnp.abs(safe_rollout_logps - safe_trainer_logps)
  diff_mean = utils.WeightedMetric(
      (diff * mask_f).sum(), raw_mask_sum, min_denom=1.0
  )
  diff_max = jnp.where(mask, diff, 0.0).max()

  # Multiplicative probability error: exp(min(|trainer_logp - rollout_logp|, 20))
  token_mult_err = jnp.exp(jnp.minimum(diff, 20.0))
  mult_err_mean = utils.WeightedMetric(
      (token_mult_err * mask_f).sum(), raw_mask_sum, min_denom=1.0
  )
  mult_err_max = jnp.where(mask, token_mult_err, 0.0).max()

  rp = jnp.exp(safe_rollout_logps)
  tp = jnp.exp(safe_trainer_logps)
  prob_diff = jnp.abs(rp - tp)
  prob_diff_mean = utils.WeightedMetric(
      (prob_diff * mask_f).sum(), raw_mask_sum, min_denom=1.0
  )
  prob_diff_max = jnp.where(mask, prob_diff, 0.0).max()

  rp_flat, tp_flat, mf = rp.reshape(-1), tp.reshape(-1), mask_f.reshape(-1)
  rp_mean = (rp_flat * mf).sum() / mask_sum
  tp_mean = (tp_flat * mf).sum() / mask_sum
  rp_d = (rp_flat - rp_mean) * mf
  tp_d = (tp_flat - tp_mean) * mf
  pearson = make_pearson_metric(
      c_xy=(rp_d * tp_d).sum(),
      c_xx=(rp_d * rp_d).sum(),
      c_yy=(tp_d * tp_d).sum(),
      count=raw_mask_sum,
      mean_x=rp_mean,
      mean_y=tp_mean,
      min_denom=1e-12,
  )
  raw_metrics: dict[str, _AgreementMetricValue] = {
      "rollout_corr/logp_diff_mean": diff_mean,
      "rollout_corr/logp_diff_max": diff_max,
      "rollout_corr/mult_prob_error_mean": mult_err_mean,
      "rollout_corr/mult_prob_error_max": mult_err_max,
      "rollout_corr/prob_diff_mean": prob_diff_mean,
      "rollout_corr/prob_diff_max": prob_diff_max,
      "rollout_corr/probs_pearson_corr": pearson,
  }
  return token_mult_err, _with_reducers(raw_metrics)


def _apply_seq_error_threshold(
    comp_mask: jax.Array,
    orig_mask_dtype: jnp.dtype,
    token_mult_err: jax.Array,
    invalid_scored_tok: jax.Array,
    threshold: float,
    seg_ids_jnp: jax.Array | None,
    num_segments: int,
) -> tuple[jax.Array, _AgreementMetrics]:
  """Masks out sequences/segments exceeding `seq_logprob_error_threshold`."""
  mask_f = jnp.asarray(comp_mask, dtype=jnp.bool_).astype(jnp.float32)
  seq_mult_err, active_seq = _seq_stats(
      token_mult_err, mask_f, seg_ids_jnp, num_segments
  )
  _, seq_has_invalid = _seq_stats(
      jnp.ones_like(mask_f),
      invalid_scored_tok.astype(jnp.float32),
      seg_ids_jnp,
      num_segments,
  )
  keep_seq = (seq_mult_err <= threshold) & active_seq & (~seq_has_invalid)
  keep_token_mask = _seq_to_tokens(keep_seq, seg_ids_jnp)
  filtered_mask = jnp.where(keep_token_mask, comp_mask, 0).astype(
      orig_mask_dtype
  )

  raw_num_active = jnp.sum(active_seq.astype(jnp.float32))
  num_masked = jnp.sum((~keep_seq & active_seq).astype(jnp.float32))
  raw_metrics: dict[str, _AgreementMetricValue] = {
      "rollout_corr/seq_error_masked_frac": utils.WeightedMetric(
          num_masked, raw_num_active, min_denom=1.0
      ),
      "rollout_corr/seq_error_masked_count": num_masked,
  }
  return filtered_mask, _with_reducers(raw_metrics)


def _seq_is_diagnostics(
    log_ratio: jax.Array,
    asst_mask_f: jax.Array,
    seg_ids_jnp: jax.Array | None,
    num_segments: int,
) -> tuple[jax.Array, jax.Array, _AgreementMetrics]:
  """Computes sequence-level geometric-mean ratio and KL(sampler || trainer)."""
  seq_mean_log_ratio, active_seq = _seq_stats(
      log_ratio, asst_mask_f, seg_ids_jnp, num_segments
  )
  seq_kl = -seq_mean_log_ratio
  seq_geo_ratio = jnp.exp(jnp.clip(seq_mean_log_ratio, min=-20.0, max=20.0))
  active_seq_f = active_seq.astype(jnp.float32)
  n_active_seq = jnp.sum(active_seq_f)

  raw_metrics: dict[str, _AgreementMetricValue] = {
      "rollout_corr/seq_kl_mean": utils.WeightedMetric(
          jnp.sum(seq_kl * active_seq_f), n_active_seq, min_denom=1.0
      ),
      "rollout_corr/seq_geo_ratio_mean": utils.WeightedMetric(
          jnp.sum(seq_geo_ratio * active_seq_f),
          n_active_seq,
          min_denom=1.0,
      ),
      "rollout_corr/seq_geo_ratio_max": jnp.where(
          jnp.any(active_seq),
          jnp.max(jnp.where(active_seq, seq_geo_ratio, 0.0)),
          0.0,
      ),
  }
  return seq_geo_ratio, active_seq, _with_reducers(raw_metrics)


def _compute_is_rs_weights(
    token_ratio: jax.Array,
    valid_tok: jax.Array,
    asst_mask: jax.Array,
    seq_geo_ratio: jax.Array,
    active_seq: jax.Array,
    seg_ids_jnp: jax.Array | None,
    sampler_is: str | None,
    sampler_is_threshold: float | None,
    sampler_rs: str | None,
    sampler_rs_min: float | None,
    sampler_rs_max: float | None,
) -> tuple[jax.Array, _AgreementMetrics]:
  """Computes composed per-token IS (`sampler_is`) and RS (`sampler_rs`) weights."""
  if sampler_is not in (None, "token"):
    raise ValueError(
        f"sampler_is should be None or 'token'. Received: {sampler_is!r}"
    )
  if sampler_rs not in (None, "geometric", "token"):
    raise ValueError(
        "sampler_rs should be None, 'geometric', or 'token'. Received:"
        f" {sampler_rs!r}"
    )

  asst_mask_f = asst_mask.astype(jnp.float32)
  raw_is_mask_sum = asst_mask_f.sum()
  n_active_seq = jnp.sum(active_seq.astype(jnp.float32))
  raw_metrics: dict[str, _AgreementMetricValue] = {}

  if sampler_is == "token":
    w_is = (
        jnp.minimum(token_ratio, sampler_is_threshold)
        if sampler_is_threshold is not None
        else token_ratio
    )
  else:
    w_is = jnp.ones_like(token_ratio)

  if sampler_rs == "geometric":
    if sampler_rs_min is None or sampler_rs_max is None:
      raise ValueError(
          "sampler_rs='geometric' requires both sampler_rs_min and"
          " sampler_rs_max."
      )
    in_band_seq = (
        (seq_geo_ratio >= sampler_rs_min)
        & (seq_geo_ratio <= sampler_rs_max)
        & active_seq
    )
    rejected_seq = (~in_band_seq) & active_seq
    rs_keep_tok = _seq_to_tokens(in_band_seq, seg_ids_jnp)
    raw_metrics["rollout_corr/rs_rejected_frac"] = utils.WeightedMetric(
        jnp.sum(rejected_seq.astype(jnp.float32)),
        n_active_seq,
        min_denom=1.0,
    )
  elif sampler_rs == "token":
    if sampler_rs_min is None or sampler_rs_max is None:
      raise ValueError(
          "sampler_rs='token' requires both sampler_rs_min and"
          " sampler_rs_max."
      )
    rs_keep_tok = (
        (token_ratio >= sampler_rs_min)
        & (token_ratio <= sampler_rs_max)
        & valid_tok
    )
    rejected_tok = (~rs_keep_tok) & asst_mask
    raw_metrics["rollout_corr/rs_rejected_frac"] = utils.WeightedMetric(
        jnp.sum(rejected_tok.astype(jnp.float32)),
        raw_is_mask_sum,
        min_denom=1.0,
    )
  else:
    rs_keep_tok = valid_tok

  sampler_is_weights = jax.lax.stop_gradient(
      jnp.where(valid_tok & rs_keep_tok, w_is, 0.0).astype(jnp.float32)
  )
  raw_metrics["rollout_corr/is_weight_mean"] = utils.WeightedMetric(
      (sampler_is_weights * asst_mask_f).sum(),
      raw_is_mask_sum,
      min_denom=1.0,
  )
  raw_metrics["rollout_corr/is_weight_max"] = jnp.where(
      asst_mask, sampler_is_weights, 0.0
  ).max()
  if sampler_is == "token":
    clipped_mask = (
        (token_ratio > sampler_is_threshold) & valid_tok
        if sampler_is_threshold is not None
        else jnp.zeros_like(asst_mask)
    )
    raw_metrics["rollout_corr/is_clipped_frac"] = utils.WeightedMetric(
        clipped_mask.astype(jnp.float32).sum(),
        raw_is_mask_sum,
        min_denom=1.0,
    )
  return sampler_is_weights, _with_reducers(raw_metrics)


def compute_sampler_trainer_agreement_jax(
    rollout_per_token_logps: ArrayLike | None,
    trainer_per_token_logps: ArrayLike | None,
    completion_mask: ArrayLike | None,
    sampler_is: str | None = None,
    sampler_is_threshold: float | None = 2.0,
    sampler_rs: str | None = None,
    sampler_rs_min: float | None = None,
    sampler_rs_max: float | None = None,
    seq_logprob_error_threshold: float | None = None,
    segment_ids: ArrayLike | None = None,
    num_segments: int | None = None,
) -> tuple[_AgreementMetrics, jax.Array | None, ArrayLike | None]:
  """JIT-safe pure-JAX sampler-vs-trainer agreement metrics, RS gating, and IS weights."""
  metrics: _AgreementMetrics = {}
  sampler_is_weights = None
  filtered_completion_mask = completion_mask
  if rollout_per_token_logps is None or trainer_per_token_logps is None:
    return metrics, sampler_is_weights, filtered_completion_mask
  if completion_mask is None:
    raise ValueError(
        "Completion mask is required for sampler-trainer agreement metrics."
    )

  orig_mask_dtype = jnp.asarray(completion_mask).dtype
  rollout_logps = jnp.asarray(rollout_per_token_logps, dtype=jnp.float32)
  trainer_logps = jnp.asarray(trainer_per_token_logps, dtype=jnp.float32)
  comp_mask = jnp.asarray(completion_mask)
  if (
      rollout_logps.shape != trainer_logps.shape
      or rollout_logps.shape != comp_mask.shape
  ):
    raise ValueError(
        "Shape mismatch: `rollout_per_token_logps`"
        f" ({rollout_logps.shape}), `trainer_per_token_logps`"
        f" ({trainer_logps.shape}), and `completion_mask`"
        f" ({comp_mask.shape}) must all have the same shape."
    )
  seg_ids_jnp, resolved_num_segments = _resolve_segment_ids(
      segment_ids, comp_mask.shape, num_segments
  )

  # 1. Sanitize non-finite logps and compute token-level agreement metrics.
  mask = jnp.asarray(comp_mask, dtype=jnp.bool_)
  finite_logps = jnp.isfinite(rollout_logps) & jnp.isfinite(trainer_logps)
  valid_tok = mask & finite_logps
  invalid_scored_tok = mask & (~finite_logps)
  safe_rollout_logps = jnp.where(valid_tok, rollout_logps, 0.0)
  safe_trainer_logps = jnp.where(valid_tok, trainer_logps, 0.0)
  token_mult_err, tok_metrics = _token_agreement_metrics(
      safe_rollout_logps, safe_trainer_logps, valid_tok
  )
  metrics.update(tok_metrics)

  # 2. Optional sequence-level logprob error masking.
  if seq_logprob_error_threshold is not None:
    filtered_completion_mask, seq_err_metrics = _apply_seq_error_threshold(
        comp_mask,
        orig_mask_dtype,
        token_mult_err,
        invalid_scored_tok,
        seq_logprob_error_threshold,
        seg_ids_jnp,
        resolved_num_segments,
    )
    comp_mask = filtered_completion_mask
    metrics.update(seq_err_metrics)

  # 3. Sequence-level geometric-mean ratio and KL(sampler || trainer) diagnostics.
  asst_mask = jnp.asarray(comp_mask, dtype=jnp.bool_)
  asst_mask_f = asst_mask.astype(jnp.float32)
  valid_tok = asst_mask & finite_logps
  log_ratio = jnp.where(
      valid_tok, safe_trainer_logps - safe_rollout_logps, 0.0
  )
  token_ratio = jnp.where(
      valid_tok, jnp.exp(jnp.clip(log_ratio, min=-20.0, max=20.0)), 0.0
  )
  seq_geo_ratio, active_seq, seq_is_metrics = _seq_is_diagnostics(
      log_ratio, asst_mask_f, seg_ids_jnp, resolved_num_segments
  )
  metrics.update(seq_is_metrics)

  # 4. Optional importance-sampling (sampler_is) & rejection-sampling (sampler_rs).
  if sampler_is is not None or sampler_rs is not None:
    sampler_is_weights, is_rs_metrics = _compute_is_rs_weights(
        token_ratio=token_ratio,
        valid_tok=valid_tok,
        asst_mask=asst_mask,
        seq_geo_ratio=seq_geo_ratio,
        active_seq=active_seq,
        seg_ids_jnp=seg_ids_jnp,
        sampler_is=sampler_is,
        sampler_is_threshold=sampler_is_threshold,
        sampler_rs=sampler_rs,
        sampler_rs_min=sampler_rs_min,
        sampler_rs_max=sampler_rs_max,
    )
    metrics.update(is_rs_metrics)

  return metrics, sampler_is_weights, filtered_completion_mask


def sampler_trainer_agreement(
    rollout_per_token_logps: ArrayLike | None,
    trainer_per_token_logps: ArrayLike | None,
    completion_mask: ArrayLike | None,
    sampler_is: str | None = None,
    sampler_is_threshold: float | None = 2.0,
    sampler_rs: str | None = None,
    sampler_rs_min: float | None = None,
    sampler_rs_max: float | None = None,
    seq_logprob_error_threshold: float | None = None,
    segment_ids: ArrayLike | None = None,
):
  """Sampler-vs-trainer agreement metrics, sequence error masking, RS gating, and IS weights.

  Shared by the RL orchestrator (``rl_program``), the agentic GRPO learner, and
  the standard GRPO learner. The unpacked and packed paths differ only in
  whether ``segment_ids`` is supplied.

  Args:
    rollout_per_token_logps: per-token logps recorded by the sampler at rollout
      time, or None (in which case no metrics/weights are produced).
    trainer_per_token_logps: per-token logps recomputed under the trainer's
      (actor) weights, or None.
    completion_mask: assistant-vs-env mask (1 for assistant-generated tokens, 0
      for env-injected tokens) scoping the comparison to model-emitted positions.
    sampler_is: if ``"token"``, builds per-token importance-sampling weights
      ``p_trainer_t / q_sampler_t``.
    sampler_is_threshold: optional upper clamp applied to per-token IS weights
      (``None`` leaves token ratios unclipped beyond ``exp(20)``).
    sampler_rs: optional rejection-sampling mode (``"geometric"`` for
      sequence-level geometric-mean gating or ``"token"`` for token-level
      IcePop gating).
    sampler_rs_min: lower keep-band edge for ``sampler_rs``.
    sampler_rs_max: upper keep-band edge for ``sampler_rs``.
    seq_logprob_error_threshold: if set, sequences (or packed segments) whose
      mean multiplicative probability error ``exp(|trainer_logp - rollout_logp|)``
      exceeds this threshold are masked out in ``filtered_completion_mask`` (and
      in ``sampler_is_weights``).
    segment_ids: optional ``[B, L]`` packing segment IDs (``1..K`` for packed
      trajectories, ``0`` for padding). When provided, sequence-level error
      gating operates per segment rather than per row.

  Returns:
    ``(metrics, sampler_is_weights, filtered_completion_mask)``, where
    ``filtered_completion_mask`` is ``completion_mask`` with any sequences
    exceeding ``seq_logprob_error_threshold`` masked to 0 (or the unchanged
    ``completion_mask`` when ``seq_logprob_error_threshold`` is None).
  """
  jax_metrics, sampler_is_weights, filtered_completion_mask = (
      compute_sampler_trainer_agreement_jax(
          rollout_per_token_logps=rollout_per_token_logps,
          trainer_per_token_logps=trainer_per_token_logps,
          completion_mask=completion_mask,
          sampler_is=sampler_is,
          sampler_is_threshold=sampler_is_threshold,
          sampler_rs=sampler_rs,
          sampler_rs_min=sampler_rs_min,
          sampler_rs_max=sampler_rs_max,
          seq_logprob_error_threshold=seq_logprob_error_threshold,
          segment_ids=segment_ids,
      )
  )
  scalar_metrics = {
      k: float(_metric_scalar(v)) for k, (v, _) in jax_metrics.items()
  }
  metrics = {
      k: (
          v if utils.is_weighted_metric(v) else scalar_metrics[k],
          op,
      )
      for k, (v, op) in jax_metrics.items()
  }
  if scalar_metrics:
    logging.info(
        "rollout_corr: logp_diff=(%.5f,%.5f) mult_prob_error=(%.5f,%.5f)"
        " prob_diff=(%.5f,%.5f) pearson=%.5f",
        scalar_metrics["rollout_corr/logp_diff_mean"],
        scalar_metrics["rollout_corr/logp_diff_max"],
        scalar_metrics["rollout_corr/mult_prob_error_mean"],
        scalar_metrics["rollout_corr/mult_prob_error_max"],
        scalar_metrics["rollout_corr/prob_diff_mean"],
        scalar_metrics["rollout_corr/prob_diff_max"],
        scalar_metrics["rollout_corr/probs_pearson_corr"],
    )
    if seq_logprob_error_threshold is not None:
      masked_count = scalar_metrics["rollout_corr/seq_error_masked_count"]
      masked_frac = scalar_metrics["rollout_corr/seq_error_masked_frac"]
      num_active = masked_count / masked_frac if masked_frac > 0 else 0.0
      logging.info(
          "rollout_corr: seq_error_masked=%.0f/%.0f (%.4f) at threshold=%.2f",
          masked_count,
          num_active,
          masked_frac,
          seq_logprob_error_threshold,
      )
    if sampler_is == "token":
      threshold_str = (
          "%.2f" % sampler_is_threshold
          if sampler_is_threshold is not None
          else "none"
      )
      logging.info(
          "rollout_corr: is_weight_mean=%.4f is_weight_max=%.4f"
          " is_clipped_frac=%.4f (threshold=%s)",
          scalar_metrics["rollout_corr/is_weight_mean"],
          scalar_metrics["rollout_corr/is_weight_max"],
          scalar_metrics["rollout_corr/is_clipped_frac"],
          threshold_str,
      )
  return metrics, sampler_is_weights, filtered_completion_mask


def compute_chunked_logps(
    model,
    hidden_states,
    target_ids,
    temperature,
    chunk_size,
    return_entropy,
):
  """Computes per-token log probabilities in sequence chunks to save VRAM.

  Args:
      model: The actor model (needs to expose `lm_head`)
      hidden_states: [Batch, SeqLen, HiddenDim]
      target_ids: [Batch, SeqLen] or [Batch, SeqLen, K]
      temperature: Sampling temperature.
      chunk_size: Number of tokens to process at a time per sequence.
      return_entropy: Whether to also compute per-token entropy.

  Returns:
     per_token_logps (matching `target_ids` shape), or `(per_token_logps,
     per_token_entropy)` when `return_entropy` is True.
  """
  batch_size, seq_len, hidden_dim = hidden_states.shape
  extra_dims = target_ids.shape[2:]

  # 1. Pad the sequence dimension if it's not perfectly divisible by chunk_size
  pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
  if pad_len > 0:
    # Pad sequence dimension (axis 1)
    hidden_states = jnp.pad(hidden_states, ((0, 0), (0, pad_len), (0, 0)))
    id_pads = ((0, 0), (0, pad_len)) + ((0, 0),) * len(extra_dims)
    target_ids = jnp.pad(target_ids, id_pads)

  padded_seq_len = seq_len + pad_len
  num_chunks = padded_seq_len // chunk_size

  # 2. Reshape into chunks: [Batch, NumChunks, ChunkSize, ...]
  hs_reshaped = hidden_states.reshape(
      batch_size, num_chunks, chunk_size, hidden_dim
  )
  ids_reshaped = target_ids.reshape(
      batch_size, num_chunks, chunk_size, *extra_dims
  )

  # 3. Swap B, T axes to make it time-major for jax.lax.scan
  hs_scannable = jnp.swapaxes(hs_reshaped, 0, 1)
  ids_scannable = jnp.swapaxes(ids_reshaped, 0, 1)

  @nnx.remat
  def logp_step(carry, xs):
    hs_chunk, ids_chunk = xs
    hs_chunk = jnp.where(jnp.isfinite(hs_chunk), hs_chunk, 0.0)

    # Project to vocabulary for just this chunk
    # Peak memory: [Batch, ChunkSize, VocabSize]
    logits_chunk = model.compute_final_logits(hs_chunk).astype(jnp.float32)

    if temperature != 0.0 and temperature != 1.0:
      logits_chunk /= temperature

    logps_chunk = selective_log_softmax(logits_chunk, ids_chunk)

    if return_entropy:
      entropy_chunk = compute_entropy_from_logits(logits_chunk)
      return None, (logps_chunk, entropy_chunk)
    return None, logps_chunk

  # 4. Scan over the NumChunks dimension
  _, scanned_out = jax.lax.scan(
      logp_step, init=None, xs=(hs_scannable, ids_scannable)
  )

  logps_shape = (batch_size, padded_seq_len, *extra_dims)
  if return_entropy:
    logps_chunked, entropy_chunked = scanned_out
    per_token_logps = jnp.swapaxes(logps_chunked, 0, 1).reshape(logps_shape)[
        :, :seq_len
    ]
    per_token_entropy = jnp.swapaxes(entropy_chunked, 0, 1).reshape(
        batch_size, padded_seq_len
    )[:, :seq_len]
    return per_token_logps, per_token_entropy
  logps_chunked = scanned_out
  return jnp.swapaxes(logps_chunked, 0, 1).reshape(logps_shape)[:, :seq_len]


@nnx.jit(static_argnames=("pad_id", "eos_id", "stop_gradient"))
def compute_score(
    model,
    prompt_tokens: jax.Array,
    completion_tokens: jax.Array,
    pad_id: int,
    eos_id: int,
    stop_gradient: bool = True,
    segment_ids: jax.Array | None = None,
    segment_positions: jax.Array | None = None,
    token_mask: jax.Array | None = None,
):
  """Computes reward using the provided model."""
  (
      prompt_completion_ids,
      calculated_positions,
      attn_mask,
      input_seg_ids,
  ) = process_ids(
      prompt_tokens,
      completion_tokens,
      pad_id,
      eos_id,
      segment_ids,
      segment_positions,
      token_mask,
  )

  has_segment_ids = model_call_contains(model, "segment_ids")
  model_kwargs = {"positions": calculated_positions, "cache": None}
  if has_segment_ids and segment_ids is not None:
    model_kwargs["segment_ids"] = segment_ids
  else:
    model_kwargs["attention_mask"] = attn_mask
    if has_segment_ids and input_seg_ids is not None:
      model_kwargs["segment_ids"] = input_seg_ids

  out = model(prompt_completion_ids, **model_kwargs)
  per_token_scores = out[0] if isinstance(out, tuple) else out
  # The model returns a tensor of shape [B, T, 1]. We squeeze the last
  # dimension to get a tensor of shape [B, T].
  per_token_scores = jnp.squeeze(per_token_scores, axis=-1)

  if stop_gradient:
    per_token_scores = jax.lax.stop_gradient(per_token_scores)

  return per_token_scores


def np_make_completion_mask(
    completion_ids: np.ndarray, eos_tok: int = 0
) -> np.ndarray:
  """Numpy version of make_completion_mask which executes on CPU.

  Args:
    completion_ids: Completion ids with shape [B, T].
    eos_tok: EOS token id.

  Returns:
    Completion mask.
  """
  is_eos = completion_ids == eos_tok
  seq_len = is_eos.shape[1]

  first_eos_idx = np.argmax(is_eos, axis=1)
  any_eos = np.any(is_eos, axis=1)
  eos_idx = np.where(any_eos, first_eos_idx, seq_len)
  sequence_indices = np.arange(seq_len)

  return (sequence_indices < eos_idx[:, None] + 1).astype(np.int32)


def make_completion_mask(
    completion_ids: jax.Array, eos_tok: int = 0
) -> jax.Array:
  """Create completion mask based on the EOS token.

  Args:
    completion_ids: Completion ids with shape [B, T].
    eos_tok: EOS token id.

  Returns:
    Completion mask.
  """
  is_eos = completion_ids == eos_tok
  eos_idx = jnp.full((is_eos.shape[0],), is_eos.shape[1], dtype=jnp.int32)

  any_eos = jnp.any(is_eos, axis=1)
  eos_idx = jax.lax.select(any_eos, jnp.argmax(is_eos, axis=1), eos_idx)

  sequence_indices = jnp.arange(is_eos.shape[1])[None, :]
  sequence_indices = jnp.broadcast_to(
      sequence_indices, (is_eos.shape[0], is_eos.shape[1])
  )
  return (sequence_indices <= eos_idx[:, None]).astype(jnp.int32)


def pad_to_length(
    x: jax.Array,
    target_length: int,
    pad_value: int = 0,
    left=False,
    axis: int = 0,
) -> jax.Array:
  """Pads a JAX array to a specified target length along a given axis.

  Args:
      x: The JAX array to pad.
      target_length: The desired length of the padded array.
      pad_value: The value to use for padding (default: 0).
      left: If True, add padding tokens to the left of the array.
      axis: The axis along which to pad (default: 0).

  Returns:
      A new JAX array that is padded to the target length along the specified
      axis. Return original array if it is already longer than the target
      length.
  """
  length = x.shape[axis]
  if length >= target_length:
    return x

  padding_shape = list(x.shape)
  padding_shape[axis] = target_length - length
  padding = jnp.full(padding_shape, pad_value, dtype=x.dtype)

  if left:
    return jnp.concatenate([padding, x], axis=axis)
  else:
    return jnp.concatenate([x, padding], axis=axis)


def segmented_sum(
    values: jax.Array,
    segment_ids: jax.Array,
    num_segments: int,
) -> jax.Array:
  """Per-row segment sum: `[B, T]` values grouped by `[B, T]` ids -> `[B, S]`.

  `jax.ops.segment_sum` is 1-D, so this `vmap`s it across the batch. Segment 0
  is the padding bucket by the `pack_sequences` convention. `indices_are_sorted`
  is left False on purpose: our ids look like `[1,1,2,2,3,0,0]` (real segments
  ascending, then trailing pad 0), which is non-monotonic, so the sorted-scan
  fast path would be an invalid promise (undefined behaviour on TPU) -- we take
  correctness over a marginal perf hint on this tiny `[B, S]` reduction.

  Args:
    values: `[batch_size, sequence_len]` values to group and sum per segment.
    segment_ids: `[batch_size, sequence_len]` segment id per position (0 = pad).
    num_segments: static upper bound on segment ids (padding bucket included).
      Must be a Python int because the output width `S` is static under JIT.

  Returns:
    `[batch_size, num_segments]` per-row per-segment sums.
  """
  return jax.vmap(
      functools.partial(
          jax.ops.segment_sum,
          num_segments=num_segments,
          indices_are_sorted=False,
      )
  )(values, segment_ids)


def segmented_count(
    segment_ids: jax.Array,
    num_segments: int,
    mask: jax.Array | None = None,
) -> jax.Array:
  """Per-row per-segment token count -> `[B, S]` (float32).

  Counts positions per segment. With `mask` (typically `completion_mask`), only
  `mask != 0` positions are counted, so the count matches the denominator of a
  per-segment token mean (scored tokens only). Segment 0 is the padding bucket.

  Args:
    segment_ids: `[batch_size, sequence_len]` segment id per position (0 = pad).
    num_segments: static upper bound on segment ids (padding bucket included).
    mask: optional `[batch_size, sequence_len]`; when given, only `mask != 0`
      positions are counted.

  Returns:
    `[batch_size, num_segments]` per-row per-segment counts (float32).
  """
  if mask is None:
    ones = jnp.ones_like(segment_ids, dtype=jnp.float32)
  else:
    ones = mask.astype(jnp.float32)
  return segmented_sum(ones, segment_ids, num_segments)


def aggregate_loss(
    per_token_loss: jax.Array,
    completion_mask: jax.Array,
    loss_agg_mode: str,
    segment_ids: jax.Array | None = None,
    num_segments: int | None = None,
    **kwargs: Any,
) -> utils.WeightedMetric:
  """Aggregate loss based on the loss aggregation mode.

  Args:
      per_token_loss: Per token loss.[batch_size, sequence_len]
      completion_mask: Completion mask.[batch_size, sequence_len]
      loss_agg_mode: Loss aggregation mode.
    segment_ids: optional [batch_size, sequence_len] packing segment ids. When
      provided, per-sequence reductions operate on segments rather than rows (a
      packed row holding K segments contributes K separate "sequences"); segment
      0 is the padding bucket and is excluded. Pairs with num_segments. When
      None, the per-row branch below runs unchanged.
    num_segments: static upper bound on segments per row (padding bucket
      included). Required when segment_ids is not None.

  Returns:
      Aggregated loss.
  """

  # Sever forward and reverse-mode autodiff paths on masked tokens before any
  # multiplicative reduction so 0.0 * Inf = NaN cannot propagate from padding.
  per_token_loss = jnp.where(
      completion_mask > 0, per_token_loss.astype(jnp.float32), 0.0
  )

  if segment_ids is not None:
    return _aggregate_loss_segmented(
        per_token_loss,
        completion_mask,
        loss_agg_mode,
        segment_ids,
        num_segments,
        **kwargs,
    )

  if loss_agg_mode == "token-mean":
    # sum all the token loss, and average by total number of completion tokens
    # in the batch
    unreduced_sum = per_token_loss.sum()
    denominator = completion_mask.sum()
    min_denom = 1.0
  elif loss_agg_mode == "sequence-mean-token-mean":
    seq_mask = completion_mask.sum(axis=-1)  # per-sequence token count
    seq_loss = per_token_loss.sum(axis=-1) / jnp.clip(
        seq_mask, min=1.0
    )
    unreduced_sum = seq_loss.sum()
    # Count non-empty rows so unpacked [N_max, R] padding rows do not inflate the
    # denominator (matches seq-mean-token-sum). For a fully-populated batch this
    # equals shape[0], so the non-packed path is unchanged.
    denominator = (seq_mask > 0).sum()
    min_denom = 1.0
  elif loss_agg_mode == "sequence-mean-token-scale":
    # Look up custom normalization factor, default to max response length.
    norm = _check_get_norm(kwargs, per_token_loss.shape[-1])

    # Scale by maximum response length instead of actual response length.
    seq_loss = per_token_loss.sum(axis=-1) / jnp.clip(
        norm, min=1e-6
    )
    unreduced_sum = seq_loss.sum()
    denominator = (completion_mask.sum(axis=-1) > 0).sum()
    min_denom = 1.0
  elif loss_agg_mode == "seq-mean-token-sum":
    # 1) sum token losses within each sequence
    # 2) average only across sequences that have at least one valid token
    unreduced_sum = per_token_loss.sum()
    denominator = (completion_mask.sum(axis=-1) > 0).sum()
    min_denom = 1e-6
  elif loss_agg_mode == "sequence-mean-token-sum-norm":
    # Get custom normalization factor from kwargs, default to batch size.
    norm = _check_get_norm(kwargs, per_token_loss.shape[0])
    unreduced_sum = per_token_loss.sum()
    denominator = norm
    min_denom = 1e-6
  else:
    raise ValueError(
        f"Unsupported loss aggregation mode: {loss_agg_mode}. Supported modes:"
        " 'token-mean', 'sequence-mean-token-mean',"
        " 'sequence-mean-token-scale', 'seq-mean-token-sum',"
        " 'sequence-mean-token-sum-norm'."
    )
  return utils.WeightedMetric(
      jnp.asarray(unreduced_sum, dtype=jnp.float32),
      jnp.asarray(denominator, dtype=jnp.float32),
      min_denom=min_denom,
  )


def _aggregate_loss_segmented(
    per_token_loss: jax.Array,
    completion_mask: jax.Array,
    loss_agg_mode: str,
    segment_ids: jax.Array,
    num_segments: int | None,
    **kwargs: Any,
) -> utils.WeightedMetric:
  """Segment-aware `aggregate_loss` for packed batches.

  A packed row holds K sequences separated by `segment_ids` (real ids 1..K;
  0 = padding bucket). Per-sequence reductions group by SEGMENT instead of by
  row, so the K packed sequences each contribute separately -- the per-segment
  mirror of `aggregate_loss`'s per-row branch. The padding bucket (segment 0)
  is excluded from both numerator and denominator, so dummy/padding segments
  never dilute the loss. Returns the same `WeightedMetric` as the per-row
  branch, so no downstream (LossOutput / gradient) change is needed.

  Args:
    per_token_loss: Per token loss. [batch_size, sequence_len]
    completion_mask: Completion mask. [batch_size, sequence_len]
    loss_agg_mode: Loss aggregation mode (same set as `aggregate_loss`).
    segment_ids: [batch_size, sequence_len] packing segment ids (0 = padding).
    num_segments: static upper bound on segments per row (padding bucket
      included). Required -- raises ValueError if None.
    **kwargs: mode-specific extras, e.g. `norm` for the token-scale and
      token-sum-norm modes.

  Returns:
    Aggregated loss as a `WeightedMetric` (division deferred).
  """
  if num_segments is None:
    raise ValueError(
        "num_segments must be provided when segment_ids is not None."
    )

  # [B, S]: per-segment loss sum and scored-token count.
  l_seg = segmented_sum(per_token_loss, segment_ids, num_segments)
  c_seg = segmented_count(segment_ids, num_segments, mask=completion_mask)
  # Active = segments with >=1 scored token; zero the padding bucket (seg 0) so
  # dummy/padding never dilutes numerator or denominator (denom = n_act).
  a_seg = (c_seg > 0).astype(jnp.float32)
  a_seg = a_seg.at[:, 0].set(0.0)
  l_seg = jnp.where(a_seg > 0, l_seg, 0.0)
  n_act = a_seg.sum()

  if loss_agg_mode == "token-mean":
    # Segment-agnostic: the completion mask already handles everything.
    unreduced_sum = per_token_loss.sum()
    denominator = completion_mask.sum()
    min_denom = 1.0
  elif loss_agg_mode == "sequence-mean-token-mean":
    per_seg_mean = l_seg / jnp.clip(c_seg, min=1.0)
    unreduced_sum = per_seg_mean.sum()
    denominator = n_act
    min_denom = 1.0
  elif loss_agg_mode == "sequence-mean-token-scale":
    # Fail-loud: the default row-width norm is the whole pack budget, which
    # would dilute every segment -- require an explicit norm.
    if "norm" not in kwargs:
      raise ValueError(
          "sequence-mean-token-scale under sequence packing requires an"
          " explicit 'norm' (e.g. max_response_length); the default row-width"
          " norm is the pack budget, which dilutes every sequence."
      )
    norm = _check_get_norm(kwargs, per_token_loss.shape[-1])
    per_seg_scaled = l_seg / jnp.clip(norm, min=1e-6)
    unreduced_sum = per_seg_scaled.sum()
    denominator = n_act
    min_denom = 1.0
  elif loss_agg_mode == "seq-mean-token-sum":
    unreduced_sum = l_seg.sum()
    denominator = n_act
    min_denom = 1e-6
  elif loss_agg_mode == "sequence-mean-token-sum-norm":
    # Default norm = active segment count (per-segment analog of row count).
    norm = _check_get_norm(kwargs, n_act)
    unreduced_sum = per_token_loss.sum()
    denominator = norm
    min_denom = 1e-6
  else:
    raise ValueError(
        f"Unsupported loss aggregation mode: {loss_agg_mode}. Supported modes:"
        " 'token-mean', 'sequence-mean-token-mean',"
        " 'sequence-mean-token-scale', 'seq-mean-token-sum',"
        " 'sequence-mean-token-sum-norm'."
    )
  return utils.WeightedMetric(
      jnp.asarray(unreduced_sum, dtype=jnp.float32),
      jnp.asarray(denominator, dtype=jnp.float32),
      min_denom=min_denom,
  )


def reduced_loss_agg(
    per_token_loss: jax.Array,
    completion_mask: jax.Array,
    loss_agg_mode: str,
    segment_ids: jax.Array | None = None,
    num_segments: int | None = None,
    **kwargs: Any,
) -> jax.Array:
  """Eager per-sequence loss reduction (the pre-unreduced form).

  Divides immediately and returns a scalar, unlike `aggregate_loss` which
  defers division into a `WeightedMetric`. Used only as the `reduced_pg_loss`
  logging metric to guard against regression; it never feeds the gradient.
  Numerically equal to `aggregate_loss(...).compute()` (asserted in
  common_test.py::CommonTest.test_reduced_equals_unreduced_compute) -- kept as
  an INDEPENDENT eager form (this divides eagerly; `aggregate_loss` defers into
  a WeightedMetric) so the two computation paths cross-check each other.

  Segment-aware: when `segment_ids` is given it reduces per SEGMENT via an
  independent eager branch (`_reduced_loss_agg_segmented`, NOT a call into
  `aggregate_loss`), so the metric is packing-invariant -- the same sequences
  give the same value packed or unpacked.

  Args:
    per_token_loss: Per token loss. [batch_size, sequence_len]
    completion_mask: Completion mask. [batch_size, sequence_len]
    loss_agg_mode: Loss aggregation mode.
    segment_ids: optional [batch_size, sequence_len] packing segment ids; when
      given, reduce per segment (segment 0 = padding bucket, excluded).
    num_segments: static upper bound on segments per row; required with
      segment_ids.
    **kwargs: Mode-specific extras (e.g. `norm`).

  Returns:
    A scalar reduced loss.
  """
  per_token_loss = jnp.where(
      completion_mask > 0, per_token_loss.astype(jnp.float32), 0.0
  )

  if segment_ids is not None:
    return _reduced_loss_agg_segmented(
        per_token_loss,
        completion_mask,
        loss_agg_mode,
        segment_ids,
        num_segments,
        **kwargs,
    )

  if loss_agg_mode == "token-mean":
    return per_token_loss.sum() / jnp.clip(
        completion_mask.sum(), min=1.0
    )
  elif loss_agg_mode == "sequence-mean-token-mean":
    seq_mask = completion_mask.sum(axis=-1)
    seq_loss = per_token_loss.sum(axis=-1) / jnp.clip(
        seq_mask, min=1.0
    )
    n_act = (seq_mask > 0).sum()
    return seq_loss.sum() / jnp.clip(n_act, min=1.0)
  elif loss_agg_mode == "sequence-mean-token-scale":
    norm = _check_get_norm(kwargs, per_token_loss.shape[-1])
    seq_loss = per_token_loss.sum(axis=-1) / jnp.clip(
        norm, min=1e-6
    )
    n_act = (completion_mask.sum(axis=-1) > 0).sum()
    return seq_loss.sum() / jnp.clip(n_act, min=1.0)
  elif loss_agg_mode == "seq-mean-token-sum":
    n_act = (completion_mask.sum(axis=-1) > 0).sum()
    return per_token_loss.sum() / jnp.clip(n_act, min=1e-6)
  elif loss_agg_mode == "sequence-mean-token-sum-norm":
    norm = _check_get_norm(kwargs, per_token_loss.shape[0])
    return per_token_loss.sum() / jnp.clip(norm, min=1e-6)
  else:
    raise ValueError(
        f"Unsupported loss aggregation mode: {loss_agg_mode}. Supported modes:"
        " 'token-mean', 'sequence-mean-token-mean',"
        " 'sequence-mean-token-scale', 'seq-mean-token-sum',"
        " 'sequence-mean-token-sum-norm'."
    )


def _reduced_loss_agg_segmented(
    per_token_loss: jax.Array,
    completion_mask: jax.Array,
    loss_agg_mode: str,
    segment_ids: jax.Array,
    num_segments: int | None,
    **kwargs: Any,
) -> jax.Array:
  """Eager per-SEGMENT reduction (scalar): the packed mirror of the per-row

  branch of `reduced_loss_agg`.

  Deliberately INDEPENDENT of `_aggregate_loss_segmented` (which defers division
  into a WeightedMetric) -- it divides eagerly -- so the two forms cross-check.
  Shares only the `segmented_sum`/`segmented_count` primitives. Each mode's
  `jnp.clip(denom, min=X)` uses the SAME `X` as the matching WeightedMetric
  `min_denom` (1.0 for the mean modes, 1e-6 for the sum modes) so the eager and
  deferred forms produce the same scalar.

  Args:
    per_token_loss: Per token loss. [batch_size, sequence_len]
    completion_mask: Completion mask. [batch_size, sequence_len]
    loss_agg_mode: Loss aggregation mode (same set as `reduced_loss_agg`).
    segment_ids: [batch_size, sequence_len] packing segment ids (0 = padding).
    num_segments: static upper bound on segments per row (padding bucket
      included). Required -- raises ValueError if None.
    **kwargs: mode-specific extras, e.g. `norm` for the token-scale and
      token-sum-norm modes.

  Returns:
    The reduced scalar loss.
  """
  if num_segments is None:
    raise ValueError(
        "num_segments must be provided when segment_ids is not None."
    )

  l_seg = segmented_sum(per_token_loss, segment_ids, num_segments)
  c_seg = segmented_count(segment_ids, num_segments, mask=completion_mask)
  a_seg = (c_seg > 0).astype(jnp.float32)
  a_seg = a_seg.at[:, 0].set(0.0)
  l_seg = jnp.where(a_seg > 0, l_seg, 0.0)
  n_act = a_seg.sum()

  if loss_agg_mode == "token-mean":
    return per_token_loss.sum() / jnp.clip(completion_mask.sum(), min=1.0)
  elif loss_agg_mode == "sequence-mean-token-mean":
    per_seg_mean = l_seg / jnp.clip(c_seg, min=1.0)
    return per_seg_mean.sum() / jnp.clip(n_act, min=1.0)
  elif loss_agg_mode == "sequence-mean-token-scale":
    if "norm" not in kwargs:
      raise ValueError(
          "sequence-mean-token-scale under sequence packing requires an"
          " explicit 'norm' (e.g. max_response_length); the default row-width"
          " norm is the pack budget, which dilutes every sequence."
      )
    norm = _check_get_norm(kwargs, per_token_loss.shape[-1])
    per_seg_scaled = l_seg / jnp.clip(norm, min=1e-6)
    return per_seg_scaled.sum() / jnp.clip(n_act, min=1.0)
  elif loss_agg_mode == "seq-mean-token-sum":
    return l_seg.sum() / jnp.clip(n_act, min=1e-6)
  elif loss_agg_mode == "sequence-mean-token-sum-norm":
    norm = _check_get_norm(kwargs, n_act)
    return per_token_loss.sum() / jnp.clip(norm, min=1e-6)
  else:
    raise ValueError(
        f"Unsupported loss aggregation mode: {loss_agg_mode}. Supported modes:"
        " 'token-mean', 'sequence-mean-token-mean',"
        " 'sequence-mean-token-scale', 'seq-mean-token-sum',"
        " 'sequence-mean-token-sum-norm'."
    )


def _metric_scalar(value: Any) -> Any:
  """A WeightedMetric reduced to its scalar via compute(); scalars pass through.

  Metric aux values may be `WeightedMetric` (deferred division) or plain
  scalars. This normalizes either to a scalar for reduction / logging.
  """
  return value.compute() if isinstance(value, utils.WeightedMetric) else value


def mean_of_means(values: Iterable[Any]) -> np.ndarray:
  """Reducer: mean of per-micro-batch values (a WeightedMetric-safe np.mean).

  Each value is reduced to a scalar first (WeightedMetric via compute(), i.e.
  divided per micro-batch), then averaged. For plain scalars this is exactly
  np.mean, so it is a safe drop-in replacement.
  """
  return np.mean([np.asarray(_metric_scalar(v)) for v in values])  # pyrefly: ignore[bad-return]


def global_weighted_mean(values: Iterable[utils.WeightedMetric]) -> float:
  """Reducer: global sum(S)/sum(d) across per-micro-batch WeightedMetric values.

  Sums numerators and denominators before dividing (token-weighted / global),
  as opposed to `mean_of_means` which averages per-micro-batch means. Equal to
  `mean_of_means` when the denominator is constant across micro-batches; they
  diverge otherwise (e.g. sequence packing). Also supports Chan's parallel
  covariance/variance reduction for Pearson correlation metrics.
  """
  return utils.weighted_metric_mean(values)


# Cross-process reduction tags read by `tunix.perf.metrics_reduction`.
setattr(global_weighted_mean, "cross_process_kind", "global_weighted_mean")
setattr(mean_of_means, "cross_process_kind", "mean_of_means")


# Single source of truth for all `rollout_corr/*` metrics and their canonical
# cross-microbatch reducers. Consumed both when building per-microbatch metric
# tuples in this module and when registering learner metrics to log. Note: on
# the single-controller `LossOutput` path, non-weighted scalar reducers
# (`np.max`/`np.min`/`np.sum`) still await the `TODO(tsbao)` in
# `tunix/rl/trainer.py` (`_post_process_train_step`).
ROLLOUT_CORR_METRICS: Mapping[str, MetricReducer] = types.MappingProxyType({
    "rollout_corr/logp_diff_mean": global_weighted_mean,
    "rollout_corr/logp_diff_max": np.max,
    "rollout_corr/prob_diff_mean": global_weighted_mean,
    "rollout_corr/prob_diff_max": np.max,
    "rollout_corr/mult_prob_error_mean": global_weighted_mean,
    "rollout_corr/mult_prob_error_max": np.max,
    "rollout_corr/probs_pearson_corr": global_weighted_mean,
    "rollout_corr/seq_kl_mean": global_weighted_mean,
    "rollout_corr/seq_geo_ratio_mean": global_weighted_mean,
    "rollout_corr/seq_geo_ratio_max": np.max,
    "rollout_corr/is_weight_mean": global_weighted_mean,
    "rollout_corr/is_weight_min": np.min,
    "rollout_corr/is_weight_max": np.max,
    "rollout_corr/is_clipped_frac": global_weighted_mean,
    "rollout_corr/rs_rejected_frac": global_weighted_mean,
    "rollout_corr/seq_error_masked_frac": global_weighted_mean,
    "rollout_corr/seq_error_masked_count": np.sum,
    "rollout_corr/score_centering/head_mass_q_mean": global_weighted_mean,
    "rollout_corr/score_centering/tail_ratio_rho_mean": global_weighted_mean,
    "rollout_corr/score_centering/abs_coeff_sum_mean": global_weighted_mean,
})


def compute_entropy_from_logits(logits: jax.Array) -> jax.Array:
  """Computes the entropy of a distribution given its logits.

  Args:
    logits: Logits as returned by the model. Of shape `[batch_size, seq_len,
      emb_dim]`.

  Returns:
    A JAX array of shape `[batch_size, seq_len]`, containing the entropy values.
  """
  logits_f32 = sharded_logps_head.sanitize_logits_f32(logits)
  log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
  return -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)


def _check_get_norm(arguments: dict[str, Any], default: Any) -> Any:
  """Get custom normalization factor from kwargs with a default value.

  Args:
      arguments: The arguments dictionary.
      default: The default value to use if no 'norm' key is found.

  Returns:
      The normalization factor.

  Raises:
      ValueError: If the 'norm' key is present but has an invalid value or type.
  """
  if "norm" in arguments:
    try:
      norm = float(arguments["norm"])
    except (ValueError, TypeError):
      raise ValueError(
          f"Invalid 'norm' value: {arguments['norm']}. Must be a positive"
          " number."
      )
    if norm <= 0:
      raise ValueError(
          f"Invalid 'norm' value: {norm}. Must be a positive number."
      )
    return norm
  return default
