# Copyright 2026 Google LLC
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
"""Minimal 2-hook `tpu-inference` plugin for `zero_tim_kernel` (Path A).

Because `zero_tim_kernel` uses Zero-TIM Batched RPA (`is_zero_tim=True`,
`kv_compute_size=128`) directly on `tpu-inference`'s native 5D paged KV cache
and ragged `AttentionMetadata`, this plugin requires NO `KVCacheManager` hook,
NO `TPUModelRunner._prepare_inputs` slot-packing hook, and NO static
`ZEROTIM_TEMPERATURE` hack. Only two thin hooks are installed:

1. `model_loader._get_model_architecture`: routes supported Qwen3 architectures
   (`"Qwen3ForCausalLM"`, `"Qwen3MoeForCausalLM"`) to `Qwen3ZeroTIMForCausalLM`
   and `Qwen3MoeZeroTIMForCausalLM`.
2. `sampling.compute_logprobs` (Path A, `logprobs_mode="processed_logprobs"`):
   replaces `jax.nn.log_softmax` with `qwen3_layers.canon_log_softmax_2d`
   (`VOCAB_TILE=1024`), matching Tunix Learner bit-for-bit across arbitrary
   dynamic per-request temperatures, greedy rows, and `prompt_logprobs`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from typing import Protocol

from flax import nnx
import jax
from tpu_inference import envs
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.jax.sample import sampling
from tpu_inference.models.common import model_loader
from transformers import PretrainedConfig
from tunix.experimental.zero_tim_kernel import mesh as mesh_lib
from tunix.experimental.zero_tim_kernel import qwen3_layers
from tunix.experimental.zero_tim_kernel.integrations.tpu_inference import qwen3_moe_zero_tim
from tunix.experimental.zero_tim_kernel.integrations.tpu_inference import qwen3_zero_tim
from vllm import config as vllm_config_lib


from collections.abc import Iterator


class _GetModelArchFn(Protocol):

  def __call__(self, config: PretrainedConfig) -> nnx.Module: ...


class _ComputeLogprobsFn(Protocol):

  def __call__(self, logits: jax.Array) -> jax.Array: ...


@dataclasses.dataclass
class _PluginState:
  installed: bool = False
  orig_get_model_architecture: _GetModelArchFn | None = None
  orig_compute_logprobs: _ComputeLogprobsFn | None = None
  interpret: bool | None = None
  virtual_tp_shards: int | None = None


_STATE = _PluginState()


def is_installed() -> bool:
  """Returns whether the `zero_tim_kernel` `tpu-inference` plugin is active."""
  return _STATE.installed


def verify_zero_tim_vllm_config(
    vllm_config: vllm_config_lib.VllmConfig,
) -> None:
  """Fails fast if `vllm_config` violates the Path A Zero-TIM contract."""
  logprobs_mode = vllm_config.model_config.logprobs_mode
  if logprobs_mode != "processed_logprobs":
    raise ValueError(
        "zero_tim_kernel tpu-inference Path A requires"
        f" logprobs_mode='processed_logprobs', got {logprobs_mode!r}."
    )
  cache_dtype = vllm_config.cache_config.cache_dtype
  if cache_dtype not in ("auto", "bfloat16"):
    raise ValueError(
        "zero_tim_kernel tpu-inference requires bfloat16 KV cache, got"
        f" cache_dtype={cache_dtype!r}."
    )


def _canonical_compute_logprobs(logits: jax.Array) -> jax.Array:
  """Canonical `VOCAB_TILE=1024` log-softmax hook for `sampling.compute_logprobs`."""
  active_mesh = mesh_lib.active_mesh()
  axes = qwen3_layers.CanonicalAxisSpec.from_tpu_inference_axes(
      active_mesh,
      tp_axes=ShardingAxisName.ATTN_HEAD,
      data_axes=ShardingAxisName.ATTN_DATA,
      ep_axes=ShardingAxisName.EXPERT,
      vocab_axes=ShardingAxisName.ATTN_HEAD,
      virtual_tp_shards=_STATE.virtual_tp_shards,
  )
  _, dp_size = axes.resolve_data_axes()
  m = int(logits.shape[0])
  sharded_rows = dp_size > 1 and (m % dp_size == 0)
  interpret = (
      _STATE.interpret
      if _STATE.interpret is not None
      else (jax.default_backend() != "tpu")
  )
  return qwen3_layers.canon_log_softmax_2d(
      logits,
      axes=axes,
      interpret=interpret,
      sharded_rows=sharded_rows,
  )


def _make_configured_qwen3_cls(
    *,
    interpret: bool | None,
    virtual_tp_shards: int | None,
) -> type[qwen3_zero_tim.Qwen3ZeroTIMForCausalLM]:
  if interpret is None and virtual_tp_shards is None:
    return qwen3_zero_tim.Qwen3ZeroTIMForCausalLM

  class _ConfiguredQwen3ZeroTIMForCausalLM(
      qwen3_zero_tim.Qwen3ZeroTIMForCausalLM
  ):
    _ZERO_TIM_INTERPRET = interpret
    _ZERO_TIM_VIRTUAL_TP_SHARDS = virtual_tp_shards

  return _ConfiguredQwen3ZeroTIMForCausalLM


def _make_configured_qwen3_moe_cls(
    *,
    interpret: bool | None,
    virtual_tp_shards: int | None,
) -> type[qwen3_moe_zero_tim.Qwen3MoeZeroTIMForCausalLM]:
  if interpret is None and virtual_tp_shards is None:
    return qwen3_moe_zero_tim.Qwen3MoeZeroTIMForCausalLM

  class _ConfiguredQwen3MoeZeroTIMForCausalLM(
      qwen3_moe_zero_tim.Qwen3MoeZeroTIMForCausalLM
  ):
    _ZERO_TIM_INTERPRET = interpret
    _ZERO_TIM_VIRTUAL_TP_SHARDS = virtual_tp_shards

  return _ConfiguredQwen3MoeZeroTIMForCausalLM


def _clear_sampling_jit_caches() -> None:
  jax.clear_caches()


def install(
    *,
    interpret: bool | None = None,
    virtual_tp_shards: int | None = None,
) -> None:
  """Installs the `zero_tim_kernel` model & logprobs hooks into `tpu-inference`.

  Args:
    interpret: Optional Pallas interpret override (`None` auto-selects TPU
      Mosaic on TPU and interpret mode on CPU).
    virtual_tp_shards: Optional total contract-parallel virtual TP shards to
      match a Tunix trainer with a different physical TP degree.

  Raises:
    ValueError: If `MODEL_IMPL_TYPE` is explicitly set to a non-`flax_nnx`
      backend (such as `"vllm"` / torchax).
  """
  existing_impl = os.environ.get("MODEL_IMPL_TYPE")
  if existing_impl is not None and existing_impl not in ("flax_nnx", "auto"):
    raise ValueError(
        "zero_tim_kernel tpu-inference plugin requires"
        f" MODEL_IMPL_TYPE='flax_nnx', got {existing_impl!r}."
    )
  os.environ["MODEL_IMPL_TYPE"] = "flax_nnx"
  if envs.MODEL_IMPL_TYPE != "flax_nnx":
    raise ValueError(
        "tpu_inference.envs.MODEL_IMPL_TYPE resolved to"
        f" {envs.MODEL_IMPL_TYPE!r}; expected 'flax_nnx'."
    )

  if not _STATE.installed:
    _STATE.orig_get_model_architecture = model_loader._get_model_architecture
    _STATE.orig_compute_logprobs = sampling.compute_logprobs

  _STATE.interpret = interpret
  _STATE.virtual_tp_shards = virtual_tp_shards
  orig_get_arch = _STATE.orig_get_model_architecture
  assert orig_get_arch is not None
  qwen3_cls = _make_configured_qwen3_cls(
      interpret=interpret, virtual_tp_shards=virtual_tp_shards
  )
  qwen3_moe_cls = _make_configured_qwen3_moe_cls(
      interpret=interpret, virtual_tp_shards=virtual_tp_shards
  )

  def _wrapped_get_model_architecture(config: PretrainedConfig):
    architectures = config.architectures or []
    for arch in architectures:
      if arch == "Qwen3ForCausalLM":
        return qwen3_cls
      if arch == "Qwen3MoeForCausalLM":
        return qwen3_moe_cls
    return orig_get_arch(config)

  model_loader._get_model_architecture = _wrapped_get_model_architecture
  sampling.compute_logprobs = _canonical_compute_logprobs
  _clear_sampling_jit_caches()
  _STATE.installed = True


def uninstall() -> None:
  """Restores original `tpu-inference` model loader and logprobs functions."""
  if not _STATE.installed:
    return
  assert _STATE.orig_get_model_architecture is not None
  assert _STATE.orig_compute_logprobs is not None
  model_loader._get_model_architecture = _STATE.orig_get_model_architecture
  sampling.compute_logprobs = _STATE.orig_compute_logprobs
  _clear_sampling_jit_caches()
  _STATE.orig_get_model_architecture = None
  _STATE.orig_compute_logprobs = None
  _STATE.interpret = None
  _STATE.virtual_tp_shards = None
  _STATE.installed = False


@contextlib.contextmanager
def installed(
    *,
    interpret: bool | None = None,
    virtual_tp_shards: int | None = None,
) -> Iterator[None]:
  """Context manager installing and cleanly uninstalling the plugin."""
  install(interpret=interpret, virtual_tp_shards=virtual_tp_shards)
  try:
    yield
  finally:
    uninstall()
