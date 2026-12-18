# Copyright 2026 The Tunix Authors.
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

"""Model runner for token generation.

`ModelRunner` owns the transformer weights and runs the forward pass and token
sampling on device.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import math
import operator
from typing import Any, TypeVar

from flax import nnx
from flax import struct
from flax.nnx import filterlib
from flax.nnx import graph
from flax.nnx import statelib
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
from tunix.common import datatypes
from tunix.experimental.generate import configs
from tunix.experimental.generate import request as request_lib
from tunix.experimental.generate import utils
from tunix.models import paged_attention
from tunix.rl import common as rl_common
from tunix.rl import utils as rl_utils
from tunix.utils import reshard


_HIERARCHICAL_BLOCK_SIZE = 256
_TOPK_TARGET_BLOCK_SIZE = 8192
_MIN_SAFE_TEMP = float(np.finfo(np.float32).tiny)
_MAX_SAFE_TEMP = 1.0 / _MIN_SAFE_TEMP


@struct.dataclass
class SamplingMetadata:
  """The sampling settings of each request in a batch.

  Each array has one entry per request in the batch. Rows past the scheduled
  requests are padding, and sample greedily.
  """

  # Zero samples greedily.
  temperature: jax.Array | np.ndarray  # `[num_rows]` float32
  # Samples only from the smallest set of most likely tokens whose probability
  # reaches this value.
  top_p: jax.Array | np.ndarray        # `[num_rows]` float32, in (0, 1].
  # Samples only from the `top_k` most likely tokens. <= 0 means no limit.
  top_k: jax.Array | np.ndarray        # `[num_rows]` int32, in [1, max_top_k].
  # Whether every request samples from the full vocabulary without `top_k` or
  # `top_p` truncation.
  unconstrained: bool = struct.field(pytree_node=False, default=False)

  # TODO(yatlas): Remove sampling_params. It is being deprecated.
  @classmethod
  def from_sampling_params(
      cls,
      sampling_params: Sequence[request_lib.SamplingParams],
      num_rows: int,
      max_top_k: int,
      distribution: jax.Array | np.ndarray,
  ) -> 'SamplingMetadata':
    """Packs the scheduled requests' sampling settings into host arrays.

    Args:
      sampling_params: The sampling settings of each scheduled request, in row
        order.
      num_rows: The row capacity of the batch.
      max_top_k: The maximum `top_k` value allowed.
      distribution: `[num_groups, 3]` row layout of each DP group. Group `i`'s
        `distribution[i, 2]` requests are packed starting at row
        `i * (num_rows // num_groups)`.

    Returns:
      The metadata, padded out to `num_rows` rows.
    """
    if len(sampling_params) > num_rows:
      raise ValueError(
          f'Got {len(sampling_params)} sampling params for {num_rows} rows.'
      )

    temperature = np.zeros((num_rows,), dtype=np.float32)
    top_p = np.ones((num_rows,), dtype=np.float32)
    top_k = np.ones((num_rows,), dtype=np.int32)
    unconstrained = bool(max_top_k <= 0)

    dists = np.asarray(distribution)
    rows_per_group = num_rows // dists.shape[0]
    n_tokens = dists[:, 2]
    row_indices = []
    for i, n in enumerate(n_tokens):
      start = i * rows_per_group
      row_indices.extend(range(start, start + int(n)))

    for row, params in zip(row_indices, sampling_params):
      if (
          max_top_k > 0
          and params.top_k is not None
          and params.top_k > max_top_k
      ):
        raise ValueError(
            f'top_k={params.top_k} exceeds the engine max_top_k={max_top_k}.'
        )
      temperature[row] = params.temperature

      # No `top_p` keeps every token.
      top_p[row] = 1.0 if params.top_p is None else params.top_p
      top_k[row] = max_top_k if params.top_k is None else params.top_k
      if temperature[row] > 0.0 and (top_k[row] > 0 or top_p[row] < 1.0):
        unconstrained = False

    return cls(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        unconstrained=unconstrained,
    )


def _finite_or_zero(x: jax.Array) -> jax.Array:
  return jnp.where(jnp.isfinite(x), x, 0.0)


def _hierarchical_num_blocks(vocab_size: int, tp_size: int = 1) -> int:
  """Returns the `tp_size`-multiple number of 256-token blocks for the vocab."""
  if tp_size < 1:
    raise ValueError(f'tp_size must be positive, got {tp_size}.')

  return utils.cdiv(vocab_size, tp_size * _HIERARCHICAL_BLOCK_SIZE) * tp_size


def _sample_hierarchical_256(
    logits: jax.Array,
    key: jax.Array,
    is_greedy: jax.Array,
    temp: jax.Array,
    return_logprobs: bool = False,
    num_top_logprobs: int = 0,
    tp_size: int = 1,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
  """Samples tokens in two 256-wide stages without full-vocab fp32 buffers."""
  num_rows, vocab_size = logits.shape

  # A multiple of `tp_size` blocks keeps alignment with the vocabulary
  # sharding.
  num_blocks = _hierarchical_num_blocks(vocab_size, tp_size)
  pad_width = num_blocks * _HIERARCHICAL_BLOCK_SIZE - vocab_size
  inv_temp = 1.0 / temp

  padded_logits = logits
  if pad_width:
    padded_logits = jnp.pad(
        logits,
        ((0, 0), (0, pad_width)),
        constant_values=-jnp.inf,
    )
  blocks = padded_logits.reshape(num_rows, num_blocks, _HIERARCHICAL_BLOCK_SIZE)
  block_max = jnp.max(blocks, axis=-1).astype(jnp.float32)
  row_max = _finite_or_zero(jnp.max(block_max, axis=-1))

  shifted = (
      blocks.astype(jnp.float32) - _finite_or_zero(block_max)[:, :, None]
  ) * inv_temp[:, None, None]
  block_lse = (block_max - row_max[:, None]) * inv_temp[:, None] + jnp.log(
      jnp.sum(jnp.exp(shifted), axis=-1)
  )

  k_block, k_within = jax.random.split(key)
  block_idx = jnp.where(
      is_greedy,
      jnp.argmax(block_max, axis=-1),
      jax.random.categorical(k_block, block_lse, axis=-1),
  )
  chosen_raw = blocks[jnp.arange(num_rows), block_idx]
  chosen_scaled = (
      chosen_raw.astype(jnp.float32) - row_max[:, None]
  ) * inv_temp[:, None]
  greedy_within = jnp.argmax(chosen_raw, axis=-1)
  sampled_within = jax.random.categorical(k_within, chosen_scaled, axis=-1)
  within_idx = jnp.where(is_greedy, greedy_within, sampled_within)
  next_tokens = (block_idx * _HIERARCHICAL_BLOCK_SIZE + within_idx).astype(
      jnp.int32
  )

  if not return_logprobs:
    return next_tokens, None, None, None

  row_lse = jax.nn.logsumexp(block_lse, axis=-1)
  chosen_logit = chosen_scaled[jnp.arange(num_rows), within_idx]
  logprobs = chosen_logit - row_lse
  if not num_top_logprobs:
    return next_tokens, logprobs, None, None

  top_logits, top_token_ids = _top_k(logits, num_top_logprobs, tp_size)
  top_logprobs = (
      (top_logits.astype(jnp.float32) - row_max[:, None]) * inv_temp[:, None]
      - row_lse[:, None]
  )
  return next_tokens, logprobs, top_token_ids, top_logprobs


def _top_k_num_blocks(vocab: int, k: int, tp_size: int = 1) -> int:
  """Returns a `tp_size`-multiple block count with `k <= cdiv(vocab, blocks)`."""
  if tp_size < 1:
    raise ValueError(f'tp_size must be positive, got {tp_size}.')

  if k >= vocab:
    return 1

  max_blocks = vocab if k <= 1 else (vocab - 1) // (k - 1)
  blocks_per_tp = min(
      utils.cdiv(vocab, tp_size * _TOPK_TARGET_BLOCK_SIZE),
      max_blocks // tp_size,
  )

  return tp_size * blocks_per_tp if blocks_per_tp >= 1 else 1


# TODO(yatlas): Remove tp_size param, and derive it from active mesh axis.
def _top_k(
    logits: jax.Array,
    k: int,
    tp_size: int = 1,
) -> tuple[jax.Array, jax.Array]:
  """Returns the `k` largest logits of each row and their token ids."""
  # jax.lax.top_k lowers to two stages of top_k when the vocabulary is large
  # to take advantage of tp parallelism. But, when
  # jax.lax.top_k call leads into a sampling call, XLA is unable to shard the
  # logits, causing unnecessary collectives.
  #
  # Perform the two-stage top_k here manually so that logits are sharded across
  # the tp_axis.
  rows, vocab = logits.shape
  num_blocks = _top_k_num_blocks(vocab, k, tp_size)
  if num_blocks <= 1:
    return jax.lax.top_k(logits, k)

  # `_top_k_num_blocks` keeps every block at least `k` wide.
  block_size = utils.cdiv(vocab, num_blocks)
  pad = num_blocks * block_size - vocab
  if pad:
    # Padding lands at the end, so real -inf logits win ties against it.
    logits = jnp.pad(logits, ((0, 0), (0, pad)), constant_values=-jnp.inf)
  blocks = logits.reshape(rows, num_blocks, block_size)

  # First stage: top_k within each block to get `num_blocks * k` candidates.
  top_block_vals, top_block_idxs = jax.lax.top_k(blocks, k)
  offsets = jnp.arange(num_blocks, dtype=jnp.int32)[None, :, None] * block_size
  cand_vals = top_block_vals.reshape(rows, num_blocks * k)
  cand_token_ids = (top_block_idxs + offsets).reshape(rows, num_blocks * k)

  # Second stage: top_k across the candidates.
  top_vals, pick = jax.lax.top_k(cand_vals, k)
  top_token_ids = jnp.take_along_axis(cand_token_ids, pick, axis=-1)

  return top_vals, top_token_ids


def _target_logprobs(
    logits: jax.Array,
    temperature: jax.Array,
    next_tokens: jax.Array,
    top_token_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Scores sampled (and optional top-k) tokens as the trainer scores them.

  The trainer runs the same `rl.common.selective_log_softmax` over the same
  temperature-scaled logits, so sampled and trained logprobs are bitwise equal.

  Args:
    logits: The `[num_rows, vocab_size]` next-token logits.
    temperature: The `[num_rows]` temperatures (1 for greedy rows).
    next_tokens: The `[num_rows]` sampled tokens.
    top_token_ids: Optional `[num_rows, num_top_logprobs]` top tokens to score
      in the same `selective_log_softmax` pass.

  Returns:
    `(sampled_logprobs, top_logprobs)` where `top_logprobs` is `None` when
    `top_token_ids` is `None`.
  """
  scaled = logits.astype(jnp.float32) / temperature[:, None]
  if top_token_ids is None:
    return rl_common.selective_log_softmax(scaled, next_tokens), None
  targets = jnp.concatenate([next_tokens[:, None], top_token_ids], axis=-1)
  logps = rl_common.selective_log_softmax(scaled, targets)
  return logps[:, 0], logps[:, 1:]


def sample(
    logits: jax.Array,
    key: jax.Array,
    metadata: SamplingMetadata,
    max_top_k: int,
    return_logprobs: bool = False,
    num_top_logprobs: int = 0,
    tp_size: int = 1,
    is_zero_tim: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
  """Samples one token per row, under each row's own sampling settings.

  A row with zero temperature takes its most likely token. Every other row
  samples from its `top_k` most likely tokens, cut down further to the smallest
  prefix whose probability reaches its `top_p`, at its own temperature.

  Args:
    logits: The `[num_rows, vocab_size]` next-token logits.
    key: The step's PRNG key, derived from the engine seed. Every row samples
      independently under it.
    metadata: Each row's sampling settings.
    max_top_k: How many candidate tokens to draw for every row. Each row's
      `top_k` must not exceed it. -1 draws every token in the vocabulary.
    return_logprobs: Whether to return logprobs.
    num_top_logprobs: How many of the most likely tokens to also return. Must
      be 0 unless `return_logprobs` is set, and at most the vocabulary size.
    tp_size: Size of the `'tp'` mesh axis, used to align the vocabulary blocks
      of two-stage `top_k` and of unconstrained block sampling with
      tensor-parallel vocabulary sharding.
    is_zero_tim: If True, scores the sampled tokens with `_target_logprobs` so
      sampler and trainer logprobs agree bitwise.

  Returns:
    A tuple of
    - `next_tokens`: The `[num_rows]` sampled tokens.
    - `logprobs`: The `[num_rows]` logprobs, or None if `return_logprobs` is
      False.
    - `top_token_ids`: The `[num_rows, num_top_logprobs]` most likely tokens,
      most likely first, or None if `num_top_logprobs` is 0.
    - `top_logprobs`: The `[num_rows, num_top_logprobs]` logprobs of
      `top_token_ids`, or None if `num_top_logprobs` is 0.

  Raises:
    ValueError: If `num_top_logprobs` is set without `return_logprobs`, or is
      not between 0 and the vocabulary size.
  """
  # For most current use cases of Tunix, k does not vary across rows. If this
  # changes, this function should be updated to sample individually per row so
  # that performance is not dependent on max_top_k.
  temp = jnp.asarray(metadata.temperature, dtype=jnp.float32)
  is_greedy = temp <= 0.0
  temperature = jnp.where(
      is_greedy, 1.0, jnp.clip(temp, _MIN_SAFE_TEMP, _MAX_SAFE_TEMP)
  )
  if num_top_logprobs and not return_logprobs:
    raise ValueError('num_top_logprobs requires return_logprobs.')

  vocab_size = logits.shape[-1]
  if not 0 <= num_top_logprobs <= vocab_size:
    raise ValueError(
        f'num_top_logprobs must be between 0 and {vocab_size}, got'
        f' {num_top_logprobs}.'
    )
  if metadata.unconstrained:
    next_tokens, logp, top_token_ids, top_logprobs = _sample_hierarchical_256(
        logits,
        key,
        is_greedy,
        temperature,
        return_logprobs=return_logprobs and not is_zero_tim,
        num_top_logprobs=0 if is_zero_tim else num_top_logprobs,
        tp_size=tp_size,
    )
    if return_logprobs and is_zero_tim:
      if num_top_logprobs:
        _, top_token_ids = _top_k(logits, num_top_logprobs, tp_size)
      logp, top_logprobs = _target_logprobs(
          logits, temperature, next_tokens, top_token_ids
      )
    return next_tokens, logp, top_token_ids, top_logprobs

  k = vocab_size if max_top_k <= 0 else min(max_top_k, vocab_size)
  top_logits, top_tokens = _top_k(logits, max(k, num_top_logprobs), tp_size)
  candidate_logits, candidate_tokens = top_logits[:, :k], top_tokens[:, :k]
  scaled_logits = candidate_logits.astype(jnp.float32) / temperature[:, None]

  ranks = jnp.arange(k)
  top_k = jnp.where(metadata.top_k <= 0, k, metadata.top_k)
  scaled_logits = jnp.where(
      ranks[None, :] < top_k[:, None], scaled_logits, -jnp.inf
  )

  # Keep each token whose predecessors have not yet reached `top_p`, which
  # always keeps the most likely token.
  probs = jax.nn.softmax(scaled_logits, axis=-1)
  probs_before = jnp.cumsum(probs, axis=-1) - probs
  scaled_logits = jnp.where(
      probs_before > metadata.top_p[:, None], -jnp.inf, scaled_logits
  )

  sampled = jax.random.categorical(key, scaled_logits, axis=-1)
  sampled_tokens = jnp.take_along_axis(
      candidate_tokens, sampled[:, None], axis=-1
  )[:, 0]

  # The candidates are sorted, so the first one is the most likely token.
  next_tokens = jnp.where(is_greedy, candidate_tokens[:, 0], sampled_tokens)

  if not return_logprobs:
    return next_tokens, None, None, None
  if is_zero_tim:
    top_token_ids = (
        top_tokens[:, :num_top_logprobs] if num_top_logprobs else None
    )
    logp_sampled, top_logprobs = _target_logprobs(
        logits, temperature, next_tokens, top_token_ids
    )
    return next_tokens, logp_sampled, top_token_ids, top_logprobs

  # Upscale logits before computing logprobs to preserve precision.
  scaled_full_logits = logits.astype(jnp.float32) / temperature[:, None]

  logp = jax.nn.log_softmax(scaled_full_logits, axis=-1)
  logp_sampled = logp[jnp.arange(logp.shape[0]), next_tokens]
  if not num_top_logprobs:
    return next_tokens, logp_sampled, None, None

  top_token_ids = top_tokens[:, :num_top_logprobs]
  top_logprobs = jnp.take_along_axis(logp, top_token_ids, axis=-1)
  return next_tokens, logp_sampled, top_token_ids, top_logprobs


Cache = dict[str, jax.Array]
_PyTree = TypeVar('_PyTree')


@struct.dataclass
class ModelRunnerOutput:
  """The sampled tokens of one or more steps, and what else was asked for.

  Every array is indexed by `[num_rows, ...]`, with an optional step axis after
  the row axis.
  """

  # `[num_rows, ...]` sampled tokens.
  sampled_tokens: jax.Array
  # `[num_rows, ..., vocab_size]` logits, or None unless `return_logits`.
  logits: jax.Array | None
  # `[num_rows, ...]` logprobs of `sampled_tokens`, or None unless
  # `return_logprobs`.
  logprobs: jax.Array | None
  # `[num_rows, ..., num_top_logprobs]` most likely tokens, most likely first,
  # or None unless `num_top_logprobs`.
  top_token_ids: jax.Array | None
  # `[num_rows, ..., num_top_logprobs]` logprobs of `top_token_ids`, or None
  # unless `num_top_logprobs`.
  top_logprobs: jax.Array | None


@functools.partial(jax.jit, static_argnames=['num_steps'])
def _stack_steps(
    first_step: ModelRunnerOutput,
    decode_steps: ModelRunnerOutput | None,
    num_steps: int,
) -> ModelRunnerOutput:
  """Packs per-step outputs into `[num_rows, num_steps, ...]` device arrays.

  Args:
    first_step: The `[num_rows, ...]` output of the scheduled batch's step.
    decode_steps: The `[num_rows, num_scheduler_steps - 1, ...]` output of the
      decode loop, or None when the loop did not run.
    num_steps: The step capacity to pad out to.

  Returns:
    The outputs indexed by `[row, step, ...]`.
  """
  if decode_steps is not None:
    return jax.tree.map(
        lambda first, rest: jnp.concatenate([first[:, None], rest], axis=1),
        first_step,
        decode_steps,
    )

  def pad(first: jax.Array) -> jax.Array:
    if num_steps == 1:
      return first[:, None]
    out = jnp.zeros(
        (first.shape[0], num_steps, *first.shape[1:]), dtype=first.dtype
    )
    return out.at[:, 0].set(first)

  return jax.tree.map(pad, first_step)


@functools.partial(jax.jit, donate_argnames=('device_pages', 'slices'))
def _scatter_device_pages(
    device_pages: dict[str, jax.Array],
    indices: jax.Array,
    slices: dict[str, jax.Array],
) -> dict[str, jax.Array]:
  """Scatters pages into the device KV cache buffers."""
  return {k: device_pages[k].at[indices].set(slices[k]) for k in device_pages}


@jax.jit
def _get_device_slices(
    device_pages: dict[str, jax.Array],
    indices: jax.Array,
) -> dict[str, jax.Array]:
  """Gathers slices from the device KV cache buffers."""
  return {layer: device_pages[layer][indices] for layer in device_pages}


def _pad_page_indices(indices: Sequence[int], max_length: int) -> list[int]:
  """Pads `indices` to the next power of 2 (capped at `max_length`)."""
  padded_length = min(1 << (len(indices) - 1).bit_length(), max_length)
  return [*indices, *[indices[0]] * (padded_length - len(indices))]


class ModelRunner:
  """Runs the transformer forward pass and samples tokens."""

  def __init__(
      self,
      transformer: nnx.Module,
      config: configs.ModelRunnerConfig,
      cache_config: configs.CacheConfig,
      cache_geometries: Mapping[str, datatypes.CacheGeometry],
  ):
    """Initializes the runner and allocates physical KV cache buffers.

    Args:
      transformer: An instance of the transformer to run.
      config: The runner's configuration.
      cache_config: The KV cache configuration.
      cache_geometries: The KV cache geometries of the model.
    """
    if not cache_geometries:
      raise ValueError('At least one cache must be configured.')

    self._transformer_graphdef: graph.GraphDef[nnx.Module] = nnx.graphdef(
        transformer
    )
    self._transformer_state: statelib.State = nnx.variables(transformer)
    self._flattened_transformer_state: list[nnx.Variable] = jax.tree.leaves(
        self._transformer_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

    self._config = config
    self._rng = self._to_device(jax.random.PRNGKey(config.seed))
    self._kv_caches, self._host_kv_caches = self._init_kv_caches(
        cache_geometries, cache_config
    )
    if config.is_zero_tim:
      from tunix.experimental.zero_tim_hijax import intercept  # pylint: disable=g-import-not-at-top

      self._model_step_fn = intercept.canonicalize_fn(
          self._model_step_fn, is_zero_tim=True
      )

    compiler_options = (
        {'xla_allow_excess_precision': False} if config.is_zero_tim else None
    )
    self._compiled_model_step_fn = jax.jit(
        self._model_step_fn,
        donate_argnames=['cache'],
        compiler_options=compiler_options,
    )
    self._compiled_decode_loop_fn = jax.jit(
        self._decode_loop_fn,
        donate_argnames=['cache'],
        static_argnames=['num_steps'],
        compiler_options=compiler_options,
    )

  @property
  def config(self) -> configs.ModelRunnerConfig:
    return self._config

  @property
  def kv_caches(self) -> Cache:
    """The physical device KV cache buffers owned by this runner."""
    return self._kv_caches

  @property
  def page_limits(self) -> Mapping[datatypes.CacheGeometry, tuple[int, int]]:
    """Global `(num_device_pages, num_host_pages)` per cache geometry."""
    return self._page_limits

  def _init_kv_caches(
      self,
      cache_geometries: Mapping[str, datatypes.CacheGeometry],
      cache_config: configs.CacheConfig,
  ) -> tuple[Cache, dict[str, np.ndarray]]:
    """Initializes the physical device KV cache buffers."""
    with jax.set_mesh(self._config.mesh):
      kv_caches, self._page_limits = utils.allocate_kv_caches(
          cache_config, cache_geometries
      )

    has_host_pages = any(
        num_host_pages > 0 for _, num_host_pages in self._page_limits.values()
    )
    if has_host_pages and (
        utils.dp_size(self._config.mesh) > 1 or jax.process_count() > 1
    ):
      raise ValueError(
          'Host KV cache offloading is not supported with multiple DP ranks'
          f' (dp_size={utils.dp_size(self._config.mesh)}) or multiple JAX'
          f' processes (process_count={jax.process_count()}).'
      )

    host_kv_caches: dict[str, np.ndarray] = {}
    for cache_name, geometry in cache_geometries.items():
      _, num_host_pages = self._page_limits[geometry]
      if num_host_pages > 0:
        host_kv_caches[cache_name] = np.zeros(
            (num_host_pages, *kv_caches[cache_name].shape[1:]),
            dtype=cache_config.dtype,
        )
    return kv_caches, host_kv_caches

  def load_kv_pages(
      self,
      cache_names: Sequence[str],
      host_idxs: Sequence[int],
      device_idxs: Sequence[int],
  ) -> None:
    """Transfers physical KV cache pages from host RAM to device HBM."""
    if len(host_idxs) != len(device_idxs):
      raise ValueError(
          f'Mismatched index lengths: {len(host_idxs)} host vs'
          f' {len(device_idxs)} device.'
      )

    if not host_idxs:
      return
    for k in cache_names:
      if k not in self._host_kv_caches:
        raise ValueError(f'Host KV cache not allocated for {k!r}.')

    device_pages = {k: self._kv_caches[k] for k in cache_names}
    first_arr = device_pages[cache_names[0]]

    max_length = first_arr.shape[0]
    padded_host_idxs = _pad_page_indices(host_idxs, max_length)
    padded_device_idxs = _pad_page_indices(device_idxs, max_length)
    host_slices = {
        k: self._host_kv_caches[k][padded_host_idxs] for k in cache_names
    }

    device_sharding = first_arr.sharding
    if isinstance(device_sharding, jax.sharding.NamedSharding):
      transferred_sharding: jax.sharding.Sharding = jax.sharding.NamedSharding(
          device_sharding.mesh,
          jax.sharding.PartitionSpec(None, *device_sharding.spec[1:]),
      )
    else:
      transferred_sharding = device_sharding

    device_slices = jax.device_put(host_slices, transferred_sharding)
    device_indices_arr = self._to_device(
        np.array(padded_device_idxs, dtype=np.int32)
    )
    updated = _scatter_device_pages(
        device_pages, device_indices_arr, device_slices
    )

    self._kv_caches.update(updated)

  def offload_kv_pages(
      self,
      cache_names: Sequence[str],
      device_idxs: Sequence[int],
      host_idxs: Sequence[int],
  ) -> None:
    """Transfers physical KV cache pages from device HBM to host RAM."""
    if len(device_idxs) != len(host_idxs):
      raise ValueError(
          f'Mismatched index lengths: {len(device_idxs)} device vs'
          f' {len(host_idxs)} host.'
      )
    if not device_idxs:
      return
    for k in cache_names:
      if k not in self._host_kv_caches:
        raise ValueError(f'Host KV cache not allocated for {k!r}.')

    device_pages = {k: self._kv_caches[k] for k in cache_names}
    max_length = device_pages[cache_names[0]].shape[0]

    padded_device_idxs = _pad_page_indices(device_idxs, max_length)
    device_indices_arr = self._to_device(
        np.array(padded_device_idxs, dtype=np.int32)
    )
    device_slices = _get_device_slices(device_pages, device_indices_arr)
    host_slices = jax.device_get(device_slices)

    for k, host_slice in host_slices.items():
      self._host_kv_caches[k][host_idxs] = host_slice[: len(device_idxs)]

  def delete_kv_caches(self) -> None:
    """Deletes the physical device KV cache buffers to free HBM."""
    live_arrays = [
        arr for arr in self._kv_caches.values() if not arr.is_deleted()
    ]
    if live_arrays:
      jax.block_until_ready(live_arrays)
      for arr in live_arrays:
        arr.delete()

  def reallocate_kv_caches(self) -> None:
    """Reallocates physical device KV cache buffers if deleted."""
    if not any(arr.is_deleted() for arr in self._kv_caches.values()):
      return
    reallocated: Cache = {
        k: jax.jit(
            lambda shape=arr.shape, dtype=arr.dtype: jnp.zeros(
                shape, dtype=dtype
            ),
            out_shardings=arr.sharding,
        )()
        for k, arr in self._kv_caches.items()
    }
    self._kv_caches.update(reallocated)

  def model_def_and_state(
      self,
  ) -> tuple[graph.GraphDef[nnx.Module], list[nnx.Variable]]:
    """Returns the transformer graphdef and state."""
    return self._transformer_graphdef, self._flattened_transformer_state

  @property
  def transformer(self) -> nnx.Module:
    return nnx.merge(
        self._transformer_graphdef, self._flattened_transformer_state
    )

  @property
  def transformer_state(self) -> statelib.State:
    return self._transformer_state

  @transformer_state.setter
  def transformer_state(self, state: statelib.State) -> None:
    def get_all_param_types(tree):
      param_types = set()
      jax.tree_util.tree_map(
          lambda x: param_types.add(type(x)),
          tree,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )
      return param_types

    def check_tree_structure(tree1, tree2):
      if jax.tree_util.tree_structure(tree1) != jax.tree_util.tree_structure(
          tree2
      ):
        raise ValueError(
            'New state must have the same structure as the old state.'
            f' {jax.tree_util.tree_structure(tree1)} vs'
            f' {jax.tree_util.tree_structure(tree2)}'
        )

      def check_shape_dtype_sharding(x, y):

        def equivalent_sharding(x, y):
          # Lift the condition on memory_kind due to offloading.
          # Besides it seems jax.jit might change some shardings of the params
          # to equivalent representation so here we check if the specs are
          # equivalent instead of checking the identity.
          if isinstance(
              x.sharding, jax.sharding.SingleDeviceSharding
          ) and isinstance(y.sharding, jax.sharding.SingleDeviceSharding):
            return x.sharding.device_set == y.sharding.device_set
          if not (
              isinstance(x.sharding, jax.sharding.NamedSharding)
              and isinstance(y.sharding, jax.sharding.NamedSharding)
          ):
            return False
          if x.sharding.mesh != y.sharding.mesh:
            return False
          mesh = x.sharding.mesh
          diff_spec = list(set(x.sharding.spec) - set(y.sharding.spec))
          for spec in diff_spec:
            if spec and mesh.shape[spec] != 1:
              return False
          return True

        return (
            jnp.shape(x) == jnp.shape(y)
            and x.dtype == y.dtype
            and equivalent_sharding(x, y)
        )

      if not all(
          jax.tree_util.tree_leaves(
              jax.tree_util.tree_map(check_shape_dtype_sharding, tree1, tree2)
          )
      ):
        raise ValueError(
            'New state must have the same shape, dtype and sharding as the old'
            f' state. {tree1} vs {tree2}'
        )

    param_types = get_all_param_types(state)

    if nnx.Param in param_types:
      # Full state replacement.
      check_tree_structure(self._transformer_state, state)
      self._transformer_state = state
    else:
      # LoRA state replacement.
      if not (len(param_types) == 1 and nnx.LoRAParam in param_types):
        raise ValueError(
            'Only LoRAParam is supported. Received invalid `param_types`: '
            f'{param_types}'
        )
      original_lora_params = statelib.filter_state(
          self._transformer_state, nnx.LoRAParam
      )
      check_tree_structure(original_lora_params, state)
      base_state = statelib.filter_state(
          self._transformer_state, filterlib.Not(nnx.LoRAParam)
      )
      self._transformer_state = statelib.merge_state(base_state, state)

    self._flattened_transformer_state = jax.tree.leaves(
        self._transformer_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

  def update_params(
      self,
      updated_weights: jaxtyping.PyTree,
      filter_types: tuple[Any, ...] | None = None,
  ) -> None:
    """Updates model parameters in the sampler."""
    if filter_types is not None:
      dst_params = nnx.state(self.transformer, filter_types)
      dst_leaves = jax.tree.leaves(dst_params)
      if dst_leaves and all(
          isinstance(x, jax.Array)
          and isinstance(x.sharding, jax.sharding.NamedSharding)
          for x in dst_leaves
      ):
        resharded_params = reshard.reshard_pytree(updated_weights, dst_params)
      else:
        resharded_params = updated_weights
    else:
      resharded_params = updated_weights
    flat_new_params, _ = rl_utils.to_flat_dict(resharded_params)
    # TODO(linchai): Cast on rollout devices when from lower precision to
    # higher precision.
    new_params_precision = jax.tree.leaves(flat_new_params)[0].dtype
    rollout_precision = jax.tree.leaves(self.transformer_state)[0].dtype
    if new_params_precision != rollout_precision:
      flat_new_params = jax.tree.map(
          lambda x: x.astype(rollout_precision), flat_new_params
      )
    flat_old_params, tree_def = rl_utils.to_flat_dict(
        self.transformer_state
    )
    merged_params = functools.reduce(
        operator.ior, [flat_old_params, flat_new_params], {}
    )
    merged_params = jax.tree.unflatten(tree_def, merged_params.values())
    new_model = nnx.merge(self._transformer_graphdef, merged_params)  # pyrefly: ignore[no-matching-overload]
    self.transformer_state = nnx.variables(new_model, nnx.Param)

  # TODO(yatlas): dtype should have one source of truth.
  @property
  def dtype(self) -> jnp.dtype:
    if hasattr(self.transformer, 'config') and (
        hasattr(self.transformer.config, 'dtype')
    ):
      return self.transformer.config.dtype
    return self._flattened_transformer_state[0].dtype

  def _get_token_positions(
      self,
      tokens: jax.Array,
      metadata: paged_attention.PagedAttnMetadata,
  ) -> jax.Array:
    """Returns the `[num_groups, tokens_per_group]` positions of each token."""
    num_groups = metadata.distribution.shape[0]
    group_query_lens = jnp.asarray(metadata.query_lens).reshape(num_groups, -1)
    group_kv_lens = jnp.asarray(metadata.kv_lens).reshape(num_groups, -1)

    def _group_positions(toks, q_lens, kv_lens):
      total_capacity = toks.shape[0]
      n_rows = q_lens.shape[0]

      # Example:
      # tokens: [a, b, c, d, e, f, PAD, PAD]
      # query_lens: [2, 1, 3]
      # row_idxs: [0, 0, 1, 2, 2, 2, 2, 2]
      row_idxs = jnp.repeat(
          jnp.arange(n_rows),
          q_lens,
          total_repeat_length=total_capacity,
      )

      # Example:
      # tokens: [a, b, c, d, e, f, PAD, PAD]
      # query_lens: [2, 1, 3]
      # intra_offsets: [0, 1, 0, 0, 1, 2, 3, 4]
      local_positions = jnp.arange(total_capacity)
      starts = jnp.zeros_like(q_lens)
      if len(q_lens) > 0:
        starts = starts.at[1:].set(jnp.cumsum(q_lens)[:-1])
      intra_offsets = local_positions - starts[row_idxs]

      # KV lens includes the query tokens. This yields the length of the
      # sequences before appending the query tokens.
      curr_seq_lens = kv_lens - q_lens

      return intra_offsets + curr_seq_lens[row_idxs]

    return jax.vmap(_group_positions)(tokens, group_query_lens, group_kv_lens)

  def _model_step_fn(
      self,
      params: list[nnx.Variable],
      cache: Cache,
      tokens: jax.Array,
      metadata: paged_attention.PagedAttnMetadata,
      sampling_metadata: SamplingMetadata,
      rng: jax.Array,
  ) -> tuple[ModelRunnerOutput, Cache, jax.Array]:
    """Runs the model over a mixed batch and samples the next tokens.

    Args:
      params: The flattened transformer state to run with.
      cache: The physical KV cache pages to read and write.
      tokens: `[num_groups, tokens_per_group]` array of tokens for the batch,
        where each row is a DP group's padded ragged token array.
      metadata: Ragged execution metadata for the attention kernel.
      sampling_metadata: Each row's sampling settings.
      rng: PRNG key to split for sampling this step.

    Returns:
      A tuple of
      - output: The step's sampled tokens, with their logits, logprobs and
        most likely tokens, as `[num_rows, ...]` arrays.
      - updated_cache: The updated KV cache pages.
      - rng: The updated PRNG key for subsequent steps.
    """
    config = self._config
    if config.is_zero_tim:
      metadata = dataclasses.replace(metadata, is_zero_tim=True)

    transformer = nnx.merge(self._transformer_graphdef, params)
    positions = self._get_token_positions(tokens, metadata)

    num_groups = metadata.distribution.shape[0]
    group_query_lens = jnp.asarray(metadata.query_lens).reshape(num_groups, -1)
    last_token_idxs = jnp.maximum(0, jnp.cumsum(group_query_lens, axis=-1) - 1)

    tokens, positions, last_token_idxs = (
        self._split_rows(x) for x in (tokens, positions, last_token_idxs)
    )
    metadata = jax.tree.map(self._split_rows, metadata)
    sampling_metadata = jax.tree.map(self._split_rows, sampling_metadata)

    # Each row samples from the logits of its last token, so the model only
    # computes those.
    logits, updated_cache = transformer(
        tokens,
        positions,
        cache=cache,
        metadata=metadata,
        mesh=config.mesh,
        logits_idxs=last_token_idxs,
    )
    # Sampling sorts every row's logits over the whole vocabulary, so each
    # device samples only its share of the rows rather than all of them. Keep
    # axis 1 sharded on `'tp'` so two-stage `top_k` only gathers `k` candidates
    # per block instead of the full vocabulary.
    tp_size = (
        int(config.mesh.shape['tp']) if 'tp' in config.mesh.axis_names else 1
    )
    logits = self._split_rows(
        logits, trailing_spec=('tp',) if tp_size > 1 else ()
    )

    rng, step_rng = jax.random.split(rng)
    next_tokens, logp, top_token_ids, top_logprobs = sample(
        logits,
        step_rng,
        sampling_metadata,
        max_top_k=config.max_top_k,
        return_logprobs=config.return_logprobs,
        num_top_logprobs=config.num_top_logprobs,
        tp_size=tp_size,
        is_zero_tim=config.is_zero_tim,
    )

    output = ModelRunnerOutput(
        sampled_tokens=next_tokens,
        logits=logits if config.return_logits else None,
        logprobs=logp,
        top_token_ids=top_token_ids,
        top_logprobs=top_logprobs,
    )
    return output, updated_cache, rng

  def _split_rows(
      self,
      x: jax.Array,
      *,
      trailing_spec: tuple[str | None, ...] = (),
  ) -> jax.Array:
    """Splits the rows of `x` across the mesh's DP axes, if they divide evenly.

    The `"dp"` and `"fsdp"` axes index the DP groups, as in `kv_cache_manager`.

    Args:
      x: An array with one row per scheduled row of the batch.
      trailing_spec: Optional `PartitionSpec` entries for axes after axis 0.

    Returns:
      `x` constrained to shard axis 0 across the DP axes (when there are
      multiple DP shards and `x.shape[0]` divides evenly, else `None`) and any
      `trailing_spec`, or `x` unchanged when neither axis 0 nor `trailing_spec`
      applies a sharding constraint.
    """
    mesh = self._config.mesh
    dp_axes = utils.kv_cache_dp_axes(mesh)
    num_shards = math.prod(mesh.shape[axis] for axis in dp_axes)
    row_spec = (
        dp_axes if num_shards > 1 and x.shape[0] % num_shards == 0 else None
    )
    if row_spec is None and not any(trailing_spec):
      return x
    return jax.lax.with_sharding_constraint(
        x,
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(row_spec, *trailing_spec)
        ),
    )

  def _decode_loop_fn(
      self,
      params: list[nnx.Variable],
      cache: Cache,
      next_tokens: jax.Array,
      metadata: paged_attention.PagedAttnMetadata,
      sampling_metadata: SamplingMetadata,
      rng: jax.Array,
      num_steps: int,
  ) -> tuple[ModelRunnerOutput, Cache, jax.Array]:
    """Decodes `num_steps` tokens from the batch `metadata` just ran.

    Args:
      params: The flattened transformer state to run with.
      cache: The physical KV cache pages to read and write.
      next_tokens: The tokens sampled by the step that just ran, indexed by the
        row of the scheduled batch.
      metadata: The metadata of the step that just ran.
      sampling_metadata: The sampling settings of the step that just ran,
        indexed by the row of the scheduled batch.
      rng: PRNG key to split across decode steps.
      num_steps: How many decode steps to run.

    Returns:
      A tuple of
      - output: Each decode step's sampled tokens, with their logits, logprobs
        and most likely tokens, as `[num_rows, num_steps, ...]` arrays.
      - updated cache: The updated KV cache pages.
      - rng: The updated PRNG key for subsequent steps.
    """
    num_rows = metadata.query_lens.shape[0]
    distribution = jnp.asarray(metadata.distribution, dtype=jnp.int32)
    num_groups = distribution.shape[0]
    rows_per_group = num_rows // num_groups

    # Each DP group's slice of `rows_per_group` rows is ordered `[decodes,
    # chunked prefills, full prefills, padding]`. A chunked prefill still has
    # prompt left to process, so its sampled token is discarded and it leaves
    # the batch for the decode loop.
    group_rows = jnp.arange(rows_per_group, dtype=jnp.int32)[None, :]
    is_chunked_prefill = (group_rows >= distribution[:, 0:1]) & (
        group_rows < distribution[:, 1:2]
    )
    is_surviving = (group_rows < distribution[:, 2:3]) & ~is_chunked_prefill
    # Each group's surviving rows are its decodes and full prefills.
    num_surviving_per_group = (
        distribution[:, 0] + distribution[:, 2] - distribution[:, 1]
    )
    # Move each group's surviving rows to the front of its own slice.
    local_order = jnp.argsort(~is_surviving, axis=1)
    group_row_offsets = (
        jnp.arange(num_groups, dtype=local_order.dtype)[:, None]
        * rows_per_group
    )
    order = (local_order + group_row_offsets).reshape(-1)
    is_active_decode = (group_rows < num_surviving_per_group[:, None]).reshape(
        -1
    )

    query_lens = jnp.where(is_active_decode, jnp.int32(1), jnp.int32(0))
    kv_lens = (
        jnp.where(
            is_active_decode,
            jnp.asarray(metadata.kv_lens, dtype=jnp.int32)[order],
            jnp.int32(0),
        )
        + query_lens
    )
    decode_metadata = paged_attention.PagedAttnMetadata(
        page_indices={
            cache_name: jnp.asarray(idxs, dtype=jnp.int32)[order]
            for cache_name, idxs in metadata.page_indices.items()
        },
        kv_lens=kv_lens,
        query_lens=query_lens,
        distribution=jnp.stack([num_surviving_per_group] * 3, axis=1),
        decode_only=True,
    )

    # Each surviving request's sampling settings move along with its row. The
    # rows past `num_surviving_per_group` in each group's slice become padding.
    def compact(values, padding):
      arr = jnp.asarray(values)
      return jnp.where(
          is_active_decode,
          arr[order],
          jnp.asarray(padding, dtype=arr.dtype),
      )

    decode_sampling_metadata = SamplingMetadata(
        temperature=compact(sampling_metadata.temperature, jnp.float32(0.0)),
        top_p=compact(sampling_metadata.top_p, jnp.float32(1.0)),
        top_k=compact(sampling_metadata.top_k, jnp.int32(1)),
        unconstrained=sampling_metadata.unconstrained,
    )

    # Each surviving sequence feeds the token it just sampled back in, packed
    # into the leading rows of its group's slice to match the compacted
    # metadata.
    decode_tokens = next_tokens[order].reshape(num_groups, rows_per_group)
    inverse_order = (
        jnp.argsort(local_order, axis=1) + group_row_offsets
    ).reshape(-1)

    def decode_step(carry, _):
      cache, tokens, kv_lens, rng = carry
      step_metadata = dataclasses.replace(decode_metadata, kv_lens=kv_lens)
      output, cache, rng = self._model_step_fn(
          params,
          cache,
          tokens,
          step_metadata,
          decode_sampling_metadata,
          rng,
      )
      carry = (
          cache,
          output.sampled_tokens.reshape(num_groups, rows_per_group),
          kv_lens + query_lens,
          rng,
      )
      return carry, output

    carry, outputs = jax.lax.scan(
        decode_step,
        (cache, decode_tokens, decode_metadata.kv_lens, rng),
        xs=None,
        length=num_steps,
    )
    cache, _, _, rng = carry
    # Send each output row back to the scheduled row it came from.
    outputs = jax.tree.map(lambda x: x[:, inverse_order], outputs)
    # Put the step axis after the row axis.
    outputs = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), outputs)
    return outputs, cache, rng

  def _to_device(self, tree: _PyTree) -> _PyTree:
    """Moves host arrays onto the device, replicated across the mesh."""
    return jax.device_put(
        tree,
        jax.sharding.NamedSharding(
            self._config.mesh, jax.sharding.PartitionSpec()
        ),
    )

  def execute_step(
      self,
      tokens: jax.Array,
      metadata: paged_attention.PagedAttnMetadata,
      sampling_params: Sequence[request_lib.SamplingParams],
  ) -> ModelRunnerOutput:
    """Runs model forward passes on a batch of requests, and samples tokens.

    Note: This function runs `num_scheduler_steps` forward passes, and samples
    `num_scheduler_steps` tokens, reading and updating `self.kv_caches` in
    place.

    Args:
      tokens: `[num_groups, tokens_per_group]` array of tokens for the batch,
        where each row is a DP group's padded ragged token array.
      metadata: Ragged execution metadata for the attention kernel.
      sampling_params: The sampling settings of each scheduled request, in row
        order.

    Returns:
      Each step's sampled tokens, with their logits, logprobs and most likely
      tokens, as `[num_rows, num_scheduler_steps, ...]` arrays.

    Raises:
      ValueError: If `sampling_params` does not hold one entry per scheduled
        request.
    """
    config = self._config
    num_rows = metadata.query_lens.shape[0]
    distribution = np.asarray(metadata.distribution)
    num_scheduled = int(np.sum(distribution[:, 2]))
    if len(sampling_params) != num_scheduled:
      raise ValueError(
          f'Got {len(sampling_params)} sampling params for {num_scheduled}'
          ' scheduled requests.'
      )

    device_metadata, sampling_metadata = self._to_device((
        metadata,
        SamplingMetadata.from_sampling_params(
            sampling_params,
            num_rows,
            self._config.max_top_k,
            distribution=distribution,
        ),
    ))

    with jax.set_mesh(config.mesh):
      output, self._kv_caches, self._rng = self._compiled_model_step_fn(
          self._flattened_transformer_state,
          self._kv_caches,
          tokens,
          device_metadata,
          sampling_metadata,
          self._rng,
      )
      num_steps = config.num_scheduler_steps

      # Chunked prefills drop out, but the rest of the batch carries on.
      # Each DP group's distribution is [i, j, k]:
      # i: num decodes
      # j: i + num chunked prefills
      # k: j + num full prefills
      # num_surviving: num decodes + num full prefills = i + k - j
      num_surviving = int(
          np.sum(distribution[:, 0] + distribution[:, 2] - distribution[:, 1])
      )

      num_decode_steps = num_steps - 1 if num_surviving else 0

      decode_output = None
      if num_decode_steps:
        decode_output, self._kv_caches, self._rng = (
            self._compiled_decode_loop_fn(
                self._flattened_transformer_state,
                self._kv_caches,
                output.sampled_tokens,
                dataclasses.replace(device_metadata, decode_only=True),
                sampling_metadata,
                self._rng,
                num_steps=num_decode_steps,
            )
        )

    return _stack_steps(output, decode_output, num_steps=num_steps)
