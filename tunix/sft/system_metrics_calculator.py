# Copyright 2025 Google LLC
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

"""System metrics calculator for Tunix."""

from collections.abc import Callable
import math
from typing import Any

from absl import logging
from flax import nnx
import jax
from tunix.sft import flops_spec

ModelFlopsSpec = flops_spec.ModelFlopsSpec

# Non-text-token dense subtrees (gather-only embeddings and multimodal encoders
# / projections on text_only=False Gemma 3/4 models) excluded from per-text-tok
# active parameter counts.
_EXCLUDED_TEXT_PARAM_NAMES = frozenset({
    "per_layer_input_embedding",
    "vision_encoder",
    "audio_encoder",
    "mm_input_projection",
    "mm_soft_embedding_norm",
    "mm_pre_projection_norm",
    "audio_input_projection",
    "audio_soft_embedding_norm",
})
_MOE_EXPERT_PARAM_NAMES = frozenset(
    {"gate_proj", "up_proj", "down_proj", "gating_einsum", "linear"}
)
_QLORA_AUX_PARAM_NAMES = frozenset({"scale", "zero_point"})


def measure_tflops_per_step(
    train_step_fn: Callable[..., Any],
    model: nnx.Module,
    optimizer: nnx.ModelAndOptimizer,
    train_example: Any,
) -> float | None:
  """Performs a one-time static measurement of TFLOPs using JAX's cost analysis."""
  if not hasattr(train_step_fn, "lower"):
    logging.warning(
        "Cannot measure TFLOPs. The provided 'train_step_fn' must be a"
        " JIT-compiled function."
    )
    return None

  try:
    compiled = train_step_fn.lower(model, optimizer, train_example).compile()
    cost = compiled.cost_analysis()
    flops = cost.get("flops")
    if flops is None:
      logging.warning("JAX cost_analysis did not return a 'flops' value.")
      return None
    # Convert FLOPs to TFLOPs
    return float(flops) / 1e12
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.error("Could not measure TFLOPs due to an error: %s", e)
    return None


def approximate_tflops_per_second(
    total_model_params: int,
    global_batch_size: int,
    step_time_delta: float,
) -> float:
  """Approximates the TFLOPS (per second) rate using a 6*params heuristic."""
  if total_model_params <= 0:
    logging.warning(
        "total_model_params is zero or negative (%d), TFLOPS cannot be"
        " approximated and will be returned as 0.0.",
        total_model_params,
    )
    return 0.0
  if step_time_delta <= 0:
    logging.warning(
        "Step duration is zero or negative (%.4f s), TFLOPS cannot be"
        " approximated and will be returned as 0.0.",
        step_time_delta,
    )
    return 0.0

  # Heuristic: 6 * params for forward + backward pass.
  flops_per_step = 6 * global_batch_size * total_model_params
  flops_per_second = flops_per_step / step_time_delta
  # Convert FLOPS to TFLOPS
  return flops_per_second / 1e12


def _require_pos_int(name: str, val: Any) -> int:
  """Validates that `val` is a positive non-`bool` integer."""
  if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
    raise ValueError(f"{name} must be a positive int, got {val!r}.")
  return val


def _active_param_count(
    state: Any,
    *,
    skip_embedder: bool,
    moe: tuple[int, float] | None,
) -> float:
  """Counts active parameters per token in an NNX state pytree."""
  active = 0.0
  excluded = (
      _EXCLUDED_TEXT_PARAM_NAMES | {"embedder"}
      if skip_embedder
      else _EXCLUDED_TEXT_PARAM_NAMES
  )
  for key_path, leaf in jax.tree_util.tree_leaves_with_path(state):
    shape = getattr(leaf, "shape", None)
    if shape is None:
      continue
    parts = {str(getattr(k, "key", getattr(k, "name", k))) for k in key_path}
    if parts & excluded or (
        "array" in parts and parts & _QLORA_AUX_PARAM_NAMES
    ):
      continue
    size = float(math.prod(shape))
    if (
        moe is not None
        and len(shape) >= 3
        and shape[0] == moe[0]
        and (
            parts & _MOE_EXPERT_PARAM_NAMES
            or any("moe" in p.lower() for p in parts)
        )
    ):
      size *= moe[1]
    active += size
  return active


def _count_layer_types(
    layer_types: Any, cfg: Any, num_layers: int
) -> tuple[int, int, int | None, float]:
  """Counts full vs. linear attention layers from `config.layer_types`."""
  names = [str(getattr(lt, "value", lt)).lower() for lt in layer_types]
  if len(names) != num_layers:
    raise ValueError(
        f"layer_types length ({len(names)}) must match num_layers"
        f" ({num_layers})."
    )
  n_global = sum(n == "full_attention" for n in names)
  n_linear = sum(n == "linear_attention" for n in names)
  if n_global + n_linear != len(names):
    raise ValueError(f"Unsupported layer_types entries in {names!r}.")
  # Matches MaxText `calculate_gated_delta_net_flops_per_device`:
  # 4 recurrent O(D^2) ops * 2 FLOPs/FMA = 8 * H_v * D_k * D_v per token.
  c_lin = 0.0
  if n_linear > 0:
    h_v = _require_pos_int(
        "config.linear_num_value_heads", cfg.linear_num_value_heads
    )
    d_k = _require_pos_int(
        "config.linear_key_head_dim", cfg.linear_key_head_dim
    )
    d_v = _require_pos_int(
        "config.linear_value_head_dim", cfg.linear_value_head_dim
    )
    c_lin = 8.0 * n_linear * h_v * d_k * d_v / 1e12
  return n_global, 0, None, c_lin


def _attention_layer_counts(
    model: nnx.Module, cfg: Any, num_layers: int
) -> tuple[int, int, int | None, float]:
  """Returns `(global_layers, local_layers, sliding_window, linear_fwd)`."""
  raw_sw = (
      cfg.sliding_window_size if hasattr(cfg, "sliding_window_size") else None
  )
  window = (
      None
      if raw_sw is None
      else _require_pos_int("config.sliding_window_size", raw_sw)
  )
  # Every real Gemma/Gemma3/Gemma4 decoder sets `layer.attn.attn_type` in
  # `__init__`, making `model.layers` the single source for local/global splits.
  layers = model.layers if hasattr(model, "layers") else ()
  layer_attn = [
      str(getattr(layer.attn.attn_type, "name", layer.attn.attn_type)).lower()
      for layer in layers
      if hasattr(layer, "attn") and hasattr(layer.attn, "attn_type")
  ]
  if not layer_attn:
    if window is not None:
      raise ValueError(
          "Sliding-window models must expose `layer.attn.attn_type` on"
          " `model.layers`."
      )
    return num_layers, 0, None, 0.0
  if len(layer_attn) != num_layers:
    raise ValueError(
        f"model.layers attn_type count ({len(layer_attn)}) must match"
        f" num_layers ({num_layers})."
    )
  n_global = sum(t == "global" for t in layer_attn)
  n_local = sum(t == "local_sliding" for t in layer_attn)
  if n_global + n_local != num_layers:
    raise ValueError(f"Unsupported layer attn_type entries in {layer_attn!r}.")
  if n_local > 0 and window is None:
    raise ValueError(
        "config.sliding_window_size must be set when local_sliding layers are"
        " present."
    )
  return n_global, n_local, window if n_local > 0 else None, 0.0


def estimate_model_flops(model: nnx.Module) -> ModelFlopsSpec:
  """Derives a `ModelFlopsSpec` from a native Tunix `nnx.Module`."""
  if not isinstance(model, nnx.Module):
    raise TypeError(
        f"Expected a native Tunix nnx.Module, got {type(model).__name__}."
    )
  cfg = getattr(model, "config", None)
  if cfg is None:
    raise ValueError(
        f"Native Tunix model {type(model).__name__} must define `.config`."
    )
  num_layers = _require_pos_int("config.num_layers", cfg.num_layers)
  n_heads = _require_pos_int("config.num_heads", cfg.num_heads)
  h_dim = _require_pos_int("config.head_dim", cfg.head_dim)
  raw_n_exp = getattr(cfg, "num_experts", None)
  n_exp = (
      None
      if raw_n_exp is None
      else _require_pos_int("config.num_experts", raw_n_exp)
  )
  moe: tuple[int, float] | None = None
  if n_exp is not None and n_exp > 1:
    top_k = _require_pos_int(
        "num_experts_per_tok", getattr(cfg, "num_experts_per_tok", None)
    )
    if top_k > n_exp:
      raise ValueError(
          f"num_experts_per_tok ({top_k}) must be <= num_experts ({n_exp})."
      )
    moe = (n_exp, float(top_k) / float(n_exp))
  lora_state, base_state = nnx.state(model, nnx.LoRAParam, nnx.Param)
  n_lora = _active_param_count(lora_state, skip_embedder=False, moe=moe)
  n_base = _active_param_count(
      base_state,
      skip_embedder=getattr(model, "lm_head", None) is not None,
      moe=moe,
  )
  if n_base + n_lora <= 0.0:
    raise ValueError(
        f"Model {type(model).__name__} has no active text parameters."
    )
  layer_types = getattr(cfg, "layer_types", None)
  n_glob, n_loc, window, c_lin = (
      _count_layer_types(layer_types, cfg, num_layers)
      if layer_types is not None
      else _attention_layer_counts(model, cfg, num_layers)
  )
  raw_gdim = getattr(cfg, "global_key_size", None)
  gdim = (
      h_dim
      if raw_gdim is None
      else _require_pos_int("config.global_key_size", raw_gdim)
  )
  return ModelFlopsSpec(
      fwd_bwd_tflops_per_token=(
          (4.0 if n_lora > 0.0 else 6.0) * n_base + 6.0 * n_lora
      )
      / 1e12
      + 3.0 * c_lin,
      fwd_only_tflops_per_token=2.0 * (n_base + n_lora) / 1e12 + c_lin,
      attn_fwd_tflops_per_token_sq=2.0 * n_glob * n_heads * gdim / 1e12,
      local_attn_fwd_tflops_per_token_sq=2.0 * n_loc * n_heads * h_dim / 1e12,
      sliding_window_size=window,
  )
