# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model FLOPs and hardware peak TFLOP/s helpers for Trainer MFU telemetry."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import importlib
import math
import re
from typing import Any

from absl import logging
from flax import nnx
import jax

# Published dense bf16 peak TFLOP/s per physical chip.
# More specific substrings MUST precede broader prefixes (for example
# "v5 lite" / "v5e" before "v5", which JAX reports for TPU v5p; "v6e" before
# "v6"). Word-bounded regexes prevent matching "l40s" as "l4".
_PEAK_BF16_TFLOPS_RULES: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"v5[\s_-]*lite|v5e"), 197.0),
    (re.compile(r"v5p|\bv5\b"), 459.0),
    (re.compile(r"v6e|\bv6\b"), 918.0),
    (re.compile(r"\bv4\b(?!\s*lite)"), 275.0),
    (re.compile(r"\bb200\b"), 2250.0),
    (re.compile(r"\bh200\b"), 989.0),
    (re.compile(r"\bh100\b"), 989.0),
    (re.compile(r"\ba100\b"), 312.0),
    (re.compile(r"\bl4\b"), 121.0),
)

_MOE_EXPERT_PARAM_NAMES: frozenset[str] = frozenset({
    "gate_proj",
    "up_proj",
    "down_proj",
    "gating_einsum",
    "linear",
})


def peak_bf16_tflops_from_device_kind(device_kind: str) -> float | None:
  """Returns published dense bf16 peak TFLOP/s per physical chip, or None."""
  normalized = device_kind.strip().lower()
  if not normalized:
    return None
  for pattern, peak_tflops in _PEAK_BF16_TFLOPS_RULES:
    if pattern.search(normalized):
      return peak_tflops
  return None


def _physical_chip_count(devices: Sequence[Any]) -> int:
  """Deduplicates physical chips across logical JAX devices."""
  coords_keys: set[tuple[int, tuple[int, ...]]] = set()
  for dev in devices:
    coords = getattr(dev, "coords", None)
    if coords is None:
      return len(devices)
    slice_idx = int(getattr(dev, "slice_index", 0) or 0)
    coords_keys.add((slice_idx, tuple(int(c) for c in coords)))
  return len(coords_keys)


def resolve_peak_bf16_tflops(
    devices: Sequence[Any],
    *,
    allocated_chips: int | None = None,
) -> float | None:
  """Resolves total trainer peak bf16 TFLOP/s across allocated physical chips.

  Prefers `allocated_chips` from `ProcessContext.allocated_chips()` when
  provided so dual-core TPUs and multi-host slices match scheduler accounting;
  falls back to deduplicating physical chips from `devices` when unset (such as
  single-host smoke runs). Returns None when the hardware family has no known
  peak bf16 rating (for example CPU or unpublished SKUs).

  Args:
    devices: Logical JAX devices visible to the trainer worker.
    allocated_chips: Optional physical chip count from `ProcessContext`.

  Returns:
    Aggregate peak dense bf16 TFLOP/s across all chips, or None.

  Raises:
    ValueError: If `allocated_chips` is provided and not a positive integer.
  """
  if allocated_chips is not None:
    if (
        isinstance(allocated_chips, bool)
        or not isinstance(allocated_chips, int)
        or allocated_chips < 0
    ):
      raise ValueError(
          "allocated_chips must be a non-negative int, got"
          f" {allocated_chips!r}."
      )
    if allocated_chips == 0:
      return None
  if not devices:
    return None
  device_kind = getattr(devices[0], "device_kind", "")
  if not isinstance(device_kind, str):
    return None
  per_chip = peak_bf16_tflops_from_device_kind(device_kind)
  if per_chip is None:
    return None
  num_chips = (
      allocated_chips
      if allocated_chips is not None
      else _physical_chip_count(devices)
  )
  return float(num_chips) * per_chip


@dataclasses.dataclass(frozen=True, slots=True)
class TrainerFlopsModel:
  """Per-token FLOPs coefficients (in TFLOPs/token) for one trainer model.

  Linear weight FLOPs scale linearly with non-pad `valid_tokens`. Attention
  FLOPs scale as `attn_tflops_per_token_sq * valid_tokens * avg_seq_len`,
  where `avg_seq_len = valid_tokens / num_sequences`.
  """

  fwd_bwd_tflops_per_token: float
  fwd_only_tflops_per_token: float
  fwd_bwd_attn_tflops_per_token_sq: float = 0.0
  fwd_only_attn_tflops_per_token_sq: float = 0.0

  def __post_init__(self) -> None:
    for field_name in (
        "fwd_bwd_tflops_per_token",
        "fwd_only_tflops_per_token",
        "fwd_bwd_attn_tflops_per_token_sq",
        "fwd_only_attn_tflops_per_token_sq",
    ):
      val = getattr(self, field_name)
      if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"{field_name} must be finite and non-negative, got {val!r}."
        )

  def tflops_for_batch(
      self,
      *,
      valid_tokens: int,
      num_sequences: int = 1,
      fwd_only: bool = False,
  ) -> float:
    """Returns useful TFLOPs for a microbatch with `valid_tokens` tokens."""
    if valid_tokens <= 0:
      return 0.0
    linear = (
        self.fwd_only_tflops_per_token
        if fwd_only
        else self.fwd_bwd_tflops_per_token
    )
    attn_sq = (
        self.fwd_only_attn_tflops_per_token_sq
        if fwd_only
        else self.fwd_bwd_attn_tflops_per_token_sq
    )
    avg_seq_len = float(valid_tokens) / float(max(1, num_sequences))
    return float(valid_tokens) * (linear + attn_sq * avg_seq_len)


def flops_model_from_maxtext_config(
    maxtext_config: Any,
    *,
    calculate_tflops_fn: Any = None,
) -> TrainerFlopsModel | None:
  """Derives a `TrainerFlopsModel` from MaxText's per-device FLOPs formula.

  Divides MaxText's static per-device training TFLOPs (which already account
  for MoE active experts, shared experts, GDN, MLA, Gemma4, and unembedding) by
  the static per-device token count so runtime RL microbatches scale cleanly
  with non-pad `valid_tokens` and dynamic sequence packing.

  Args:
    maxtext_config: MaxText `HyperParameters` config instance.
    calculate_tflops_fn: Optional override for
      `maxtext_utils.calculate_tflops_training_per_device` (for unit tests).

  Returns:
    A `TrainerFlopsModel`, or None if MaxText FLOPs calculation is unavailable.
  """
  if calculate_tflops_fn is None:
    try:
      mt_utils = importlib.import_module(
          "maxtext.src.maxtext.utils.maxtext_utils"
      )
    except ImportError:
      return None
    calculate_tflops_fn = mt_utils.calculate_tflops_training_per_device

  per_device_batch = float(getattr(maxtext_config, "per_device_batch_size", 0))
  max_target_len = float(getattr(maxtext_config, "max_target_length", 0))
  grad_accum = float(getattr(maxtext_config, "gradient_accumulation_steps", 1))
  per_device_tokens = per_device_batch * max_target_len * grad_accum
  if per_device_tokens <= 0.0 or max_target_len <= 0.0:
    return None

  _, weight_tflops, attn_tflops = calculate_tflops_fn(
      maxtext_config, log=False
  )
  weight_per_tok = float(weight_tflops) / per_device_tokens
  attn_per_tok_sq = float(attn_tflops) / (per_device_tokens * max_target_len)
  return TrainerFlopsModel(
      fwd_bwd_tflops_per_token=weight_per_tok,
      fwd_only_tflops_per_token=weight_per_tok / 3.0,
      fwd_bwd_attn_tflops_per_token_sq=attn_per_tok_sq,
      fwd_only_attn_tflops_per_token_sq=attn_per_tok_sq / 3.0,
  )


def _is_moe_expert_param(
    path_parts: tuple[str, ...],
    shape: tuple[int, ...],
    num_experts: int | None,
) -> bool:
  """Returns whether a parameter leaf is a routed MoE expert weight tensor."""
  if num_experts is None or num_experts <= 1:
    return False
  if len(shape) < 3 or shape[0] != num_experts:
    return False
  if any(part in _MOE_EXPERT_PARAM_NAMES for part in path_parts):
    return True
  return any("moe" in part.lower() for part in path_parts)


def _active_param_count(
    state: Any,
    *,
    skip_embedder: bool,
    num_experts: int | None,
    num_experts_per_tok: int | None,
) -> float:
  """Counts active parameters per token in an NNX state pytree."""
  active = 0.0
  for key_path, leaf in jax.tree_util.tree_leaves_with_path(state):
    shape = getattr(leaf, "shape", None)
    if shape is None:
      continue
    parts = tuple(
        str(getattr(k, "key", getattr(k, "name", k))) for k in key_path
    )
    if skip_embedder and "embedder" in parts:
      continue
    size = float(math.prod(shape))
    if (
        num_experts is not None
        and num_experts_per_tok is not None
        and _is_moe_expert_param(parts, tuple(shape), num_experts)
    ):
      size = size * (float(num_experts_per_tok) / float(num_experts))
    active += size
  return active


def flops_model_from_tunix_model(
    model: nnx.Module,
    *,
    lora_enabled: bool | None = None,
) -> TrainerFlopsModel | None:
  """Derives a `TrainerFlopsModel` from a native Tunix `nnx.Module`.

  Counts active parameters (`N_active`) across `nnx.Param`, excluding input
  embedding lookup when an untied `lm_head` is present (and counting tied
  `embedder` once for the unembedding projection), and scaling routed MoE
  expert tensors by `num_experts_per_tok / num_experts`. Under LoRA, base
  weights contribute `4 * N_active` (forward + activation backward) and LoRA
  adapters contribute `6 * N_lora`.

  Args:
    model: Native Tunix `nnx.Module` (for example Qwen3, Gemma3, Gemma4,
      Llama3).
    lora_enabled: Optional override; auto-detected from `nnx.LoRAParam` leaves
      when None.

  Returns:
    A `TrainerFlopsModel`, or None when `model` has no active parameters.
  """
  cfg = getattr(model, "config", None)
  num_experts = getattr(cfg, "num_experts", None) if cfg is not None else None
  num_experts_per_tok = (
      getattr(cfg, "num_experts_per_tok", None) if cfg is not None else None
  )
  has_separate_lm_head = getattr(model, "lm_head", None) is not None

  lora_state = nnx.state(model, nnx.LoRAParam)
  has_lora_leaves = bool(jax.tree_util.tree_leaves(lora_state))
  is_lora = has_lora_leaves if lora_enabled is None else lora_enabled

  if is_lora:
    base_state = nnx.state(
        model, nnx.filterlib.All(nnx.Param, nnx.filterlib.Not(nnx.LoRAParam))
    )
    n_base = _active_param_count(
        base_state,
        skip_embedder=has_separate_lm_head,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
    )
    n_lora = _active_param_count(
        lora_state,
        skip_embedder=False,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
    )
    if n_base + n_lora <= 0.0:
      return None
    fwd_bwd_flops = 4.0 * n_base + 6.0 * n_lora
    fwd_only_flops = 2.0 * (n_base + n_lora)
  else:
    param_state = nnx.state(model, nnx.Param)
    n_active = _active_param_count(
        param_state,
        skip_embedder=has_separate_lm_head,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
    )
    if n_active <= 0.0:
      return None
    fwd_bwd_flops = 6.0 * n_active
    fwd_only_flops = 2.0 * n_active

  attn_fwd_per_tok_sq = 0.0
  if cfg is not None:
    num_layers = getattr(cfg, "num_layers", None)
    num_heads = getattr(cfg, "num_heads", None)
    head_dim = getattr(cfg, "head_dim", None)
    if (
        isinstance(num_layers, int)
        and isinstance(num_heads, int)
        and isinstance(head_dim, int)
        and num_layers > 0
        and num_heads > 0
        and head_dim > 0
    ):
      # Causal self-attention: 2 * L * H * D * S forward FLOPs per token.
      attn_fwd_per_tok_sq = 2.0 * num_layers * num_heads * head_dim

  return TrainerFlopsModel(
      fwd_bwd_tflops_per_token=fwd_bwd_flops / 1e12,
      fwd_only_tflops_per_token=fwd_only_flops / 1e12,
      fwd_bwd_attn_tflops_per_token_sq=(3.0 * attn_fwd_per_tok_sq) / 1e12,
      fwd_only_attn_tflops_per_token_sq=attn_fwd_per_tok_sq / 1e12,
  )


def flops_model_from_trainer(trainer: Any) -> TrainerFlopsModel | None:
  """Resolves a `TrainerFlopsModel` for either a MaxText or Tunix trainer."""
  model = getattr(trainer, "model", None)
  if model is None:
    return None
  # MaxTextTrainingEngine wraps its Transformer in `TunixMaxTextAdapter`,
  # exposing the MaxText HyperParameters at `model.base.config`.
  base_model = getattr(model, "base", None)
  base_config = getattr(base_model, "config", None)
  if base_config is not None and hasattr(base_config, "per_device_batch_size"):
    try:
      return flops_model_from_maxtext_config(base_config)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to derive MaxText TrainerFlopsModel from %s: %s",
          type(base_config).__name__,
          exc,
      )
      return None
  if isinstance(model, nnx.Module):
    try:
      return flops_model_from_tunix_model(model)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to derive Tunix TrainerFlopsModel from %s: %s",
          type(model).__name__,
          exc,
      )
      return None
  return None
