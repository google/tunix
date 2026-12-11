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
"""Zero-TIM Qwen3 MoE (`Qwen3MoeForCausalLM`) for vLLM-TPU (`tpu-inference`).

Hybrid Attention DP x TP + Full-Mesh EP architecture matching Tunix's
`CanonMoELayer` (`get_tp_ep_sharding_config`):

* Attention half (`Qwen3ZeroTIMAttention`, reused verbatim from
  `qwen3_zero_tim.py`): data-parallel across `ATTN_DATA`, tensor-parallel
  across `ATTN_HEAD` (`'model'`), running Zero-TIM Batched RPA
  (`is_zero_tim=True`, `kv_compute_size=128`) directly over `tpu-inference`'s
  native 5D paged KV caches and ragged `AttentionMetadata`.
* MoE half (`Qwen3ZeroTIMMoE`): expert-parallel across the full non-trivial
  mesh (`ep_axes`) via `qwen3_layers.canon_moe_block_2d` (`moe_block.moe_block`
  with full-K `wdot`, deterministic top-k, and live-token `row_mask` derived
  from `AttentionMetadata.query_start_loc[request_distribution[2]]` so padded
  bucket tokens never route to experts or overflow receive capacity).
* Expert parameters (`router.weight: (D, E)`, `gate_proj: (E, D, F)`,
  `up_proj: (E, D, F)`, `down_proj: (E, F, D)`) match Tunix `CanonMoELayer`
  layouts directly, enabling transpose-free weight sync and Raiden support.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import List, Optional, Tuple

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
from tpu_inference import envs
from tpu_inference.layers import jax as tpu_jax_layers
from tpu_inference.layers.common.attention_metadata import AttentionMetadata
from tpu_inference.layers.jax.base import create_param
from tpu_inference.layers.jax.embed import JaxEmbed
from tpu_inference.layers.jax.linear import JaxLinear
from tpu_inference.layers.jax.linear import JaxLmHead
from tpu_inference.layers.jax.norm import JaxRmsNorm
from tpu_inference.layers.jax.pp_utils import PPMissingLayer
from tpu_inference.layers.jax.quantization.unquantized import UnquantizedConfig
from tpu_inference.layers.jax.rope_interface import get_rope_scaling
from tpu_inference.models.jax.jax_intermediate_tensor import JaxIntermediateTensors
from tpu_inference.models.jax.utils.weight_utils import LoadableWithIterator
from transformers import Qwen3MoeConfig
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import pallas_qk_norm_rope
from tunix.experimental.zero_tim_kernel import qwen3_layers
from tunix.experimental.zero_tim_kernel.integrations.tpu_inference import qwen3_zero_tim
from tunix.generate import mappings as tunix_mappings
from tunix.models.qwen3 import mapping_vllm_jax
from vllm import config as vllm_config_lib

_INIT_FN = nnx.initializers.uniform()


def _validate_moe_zero_tim_config(
    vllm_config: vllm_config_lib.VllmConfig,
    hf_config: Qwen3MoeConfig,
    mesh: Mesh,
    backbone_axes: qwen3_layers.CanonicalAxisSpec,
) -> tuple[int, int, str | None, int, tuple[str, ...]]:
  """Fails fast on any unsupported Qwen3 MoE vLLM feature or geometry."""
  if (
      vllm_config.quant_config is not None
      and not isinstance(vllm_config.quant_config, UnquantizedConfig)
  ):
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM does not support quantized weights;"
        f" got quant_config={vllm_config.quant_config}."
    )
  if vllm_config.model_config.runner_type == "pooling":
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM does not support pooling runner."
    )
  dtype = jnp.dtype(vllm_config.model_config.dtype)
  if dtype != jnp.bfloat16:
    raise ValueError(
        f"Qwen3MoeZeroTIMForCausalLM requires bfloat16 model dtype, got {dtype}."
    )
  kv_cache_dtype = vllm_config.cache_config.cache_dtype
  if kv_cache_dtype not in ("auto", "bfloat16"):
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM requires bfloat16 KV cache (cache_dtype"
        f" 'auto' or 'bfloat16'), got {kv_cache_dtype!r}."
    )
  if envs.LAYOUT_Q_PROJ_AS_NDH:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM requires LAYOUT_Q_PROJ_AS_NDH=0."
    )
  if envs.USE_BATCHED_RPA_SEQ_ON_LANE:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM requires HEAD_ALONG_SUBLANE KV layout"
        " (USE_BATCHED_RPA_SEQ_ON_LANE=0)."
    )
  if vllm_config.parallel_config is not None:
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
      raise ValueError(
          "Qwen3MoeZeroTIMForCausalLM requires pipeline_parallel_size=1, got"
          f" {vllm_config.parallel_config.pipeline_parallel_size}."
      )
  for unsupported_axis in ("dcp", "pcp"):
    if unsupported_axis in mesh.shape and int(mesh.shape[unsupported_axis]) > 1:
      raise ValueError(
          f"Qwen3MoeZeroTIMForCausalLM does not support {unsupported_axis} > 1"
          f" on mesh {mesh}."
      )
  if hf_config.use_sliding_window:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM does not support sliding window."
    )
  if hf_config.attention_bias:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM does not support attention_bias."
    )
  if get_rope_scaling(hf_config) is not None:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM does not support rope_scaling."
    )
  if not hf_config.norm_topk_prob:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM requires norm_topk_prob=True."
    )
  if hf_config.mlp_only_layers:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM does not support dense mlp_only_layers:"
        f" {hf_config.mlp_only_layers}."
    )
  if int(hf_config.decoder_sparse_step) != 1:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM requires decoder_sparse_step=1, got"
        f" {hf_config.decoder_sparse_step}."
    )
  if hf_config.hidden_act != "silu":
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM requires hidden_act='silu', got"
        f" {hf_config.hidden_act!r}."
    )

  head_dim = int(vllm_config.model_config.get_head_size())
  if head_dim != pallas_qk_norm_rope.HEAD_DIM:
    raise ValueError(
        "Qwen3MoeZeroTIMForCausalLM requires"
        f" head_dim={pallas_qk_norm_rope.HEAD_DIM}, got {head_dim}."
    )

  tp_axis, tp_size = backbone_axes.resolve_tp_axis()
  vocab_size = int(vllm_config.model_config.get_vocab_size())
  if vocab_size % tp_size != 0:
    raise ValueError(
        f"Zero-TIM requires vocab_size ({vocab_size}) divisible by TP"
        f" ({tp_size})."
    )
  if int(hf_config.num_attention_heads) % tp_size != 0:
    raise ValueError(
        f"num_attention_heads ({hf_config.num_attention_heads}) must be"
        f" divisible by TP ({tp_size})."
    )
  if int(hf_config.num_key_value_heads) % tp_size != 0:
    raise ValueError(
        f"num_key_value_heads ({hf_config.num_key_value_heads}) must be"
        f" divisible by TP ({tp_size})."
    )
  num_experts = int(hf_config.num_experts)
  ep_axes = tuple(
      ax for ax in mesh.axis_names if int(mesh.shape[ax]) > 1
  )
  if num_experts % mesh.size != 0:
    raise ValueError(
        f"Qwen3MoeZeroTIMForCausalLM requires num_experts ({num_experts}) to"
        f" be divisible by full mesh size ({mesh.size}) for EP sharding."
    )
  return head_dim, vocab_size, tp_axis, tp_size, ep_axes


def _build_live_row_mask(
    num_tokens: int,
    md: AttentionMetadata,
    axes: qwen3_layers.CanonicalAxisSpec,
) -> jax.Array:
  """Builds `[num_tokens]` bool mask: True for active tokens, False for bucket padding."""
  data_axes, dp_size = axes.resolve_data_axes()

  def _local_mask(
      query_start_loc: jax.Array, request_distribution: jax.Array
  ) -> jax.Array:
    t_local = num_tokens // dp_size
    num_live = query_start_loc[request_distribution[2]]
    return jnp.arange(t_local, dtype=jnp.int32) < num_live

  if axes.mesh is not None and dp_size > 1:
    if num_tokens % dp_size != 0:
      raise ValueError(
          f"num_tokens ({num_tokens}) must be divisible by dp_size ({dp_size})."
      )
    return jax.shard_map(
        _local_mask,
        mesh=axes.mesh,
        in_specs=(P(data_axes), P(data_axes)),
        out_specs=P(data_axes),
        check_vma=False,
    )(md.query_start_loc, md.request_distribution)
  return _local_mask(md.query_start_loc, md.request_distribution)


def _ep_axis_spec(
    ep_axes: tuple[str, ...],
) -> str | tuple[str, ...] | None:
  if not ep_axes:
    return None
  return ep_axes[0] if len(ep_axes) == 1 else ep_axes


def build_tunix_vllm_jax_mapping(mesh: Mesh) -> tunix_mappings.MappingConfig:
  """Returns a Tunix `MappingConfig` syncing `Qwen3Canon` MoE -> `Qwen3MoeZeroTIMForCausalLM`.

  Produces transpose-free mappings for router and expert tensors using full-mesh
  EP sharding over all non-trivial axes of `mesh`, compatible with
  `tunix.generate.utils.transfer_state_with_mappings` and `VllmSampler`.
  """
  ep_axes = tuple(ax for ax in mesh.axis_names if int(mesh.shape[ax]) > 1)
  ep_spec = _ep_axis_spec(ep_axes)
  to_hf: dict[str, object] = dict(mapping_vllm_jax.TO_HF_MAPPINGS)
  to_hf.update({
      "layers.*.mlp.router.kernel": (
          "model.layers.*.mlp.router.weight",
          (None, None),
      ),
      "layers.*.mlp.gate_proj": (
          "model.layers.*.mlp.gate_proj",
          (ep_spec, None, None),
      ),
      "layers.*.mlp.up_proj": (
          "model.layers.*.mlp.up_proj",
          (ep_spec, None, None),
      ),
      "layers.*.mlp.down_proj": (
          "model.layers.*.mlp.down_proj",
          (ep_spec, None, None),
      ),
  })
  return tunix_mappings.MappingConfig(
      to_hf_mappings=to_hf,
      to_hf_transpose_keys={"embedding": (1, 0)},
      to_hf_hook_fns=None,
  )


def _tensor_to_jax_2d_transposed(
    weight: object, *, dtype: jnp.dtype
) -> jax.Array:
  """Converts a 2D HF `(out, in)` weight (torch/numpy/jax) to `(in, out)`."""
  if isinstance(weight, jax.Array):
    arr = weight.astype(dtype)
  else:
    arr = jnp.asarray(np.asarray(weight), dtype=dtype)
  if arr.ndim != 2:
    raise ValueError(f"Expected 2D HF linear weight, got shape {arr.shape}.")
  return jnp.swapaxes(arr, 0, 1)


class Qwen3ZeroTIMMoE(tpu_jax_layers.JaxModule):
  """Canonical full-mesh EP MoE layer backed by `qwen3_layers.canon_moe_block_2d`."""

  def __init__(
      self,
      *,
      config: Qwen3MoeConfig,
      dtype: jnp.dtype,
      rng: nnx.Rngs,
      backbone_axes: qwen3_layers.CanonicalAxisSpec,
      ep_axes: tuple[str, ...],
      interpret: bool,
      prefix: str = "",
  ) -> None:
    hidden_size = int(config.hidden_size)
    moe_intermediate = int(config.moe_intermediate_size)
    self.num_experts = int(config.num_experts)
    self.num_experts_per_tok = int(config.num_experts_per_tok)
    self.backbone_axes = backbone_axes
    self.interpret = interpret
    self.dtype = dtype
    self.prefix = prefix

    self._ep_sharding = _ep_axis_spec(ep_axes)
    ep_tuple = (self._ep_sharding, None, None)
    mesh = backbone_axes.mesh
    self.router = JaxLinear(
        hidden_size,
        self.num_experts,
        use_bias=False,
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (None, None)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".gate",
    )
    self.gate_proj = create_param(
        rng,
        shape=(self.num_experts, hidden_size, moe_intermediate),
        sharding=ep_tuple,
        dtype=dtype,
        random_init=False,
    )
    self.up_proj = create_param(
        rng,
        shape=(self.num_experts, hidden_size, moe_intermediate),
        sharding=ep_tuple,
        dtype=dtype,
        random_init=False,
    )
    self.down_proj = create_param(
        rng,
        shape=(self.num_experts, moe_intermediate, hidden_size),
        sharding=ep_tuple,
        dtype=dtype,
        random_init=False,
    )
    if (
        mesh is not None
        and mesh.size > 1
        and not isinstance(self.gate_proj.value, jax.core.Tracer)
    ):
      ep_named = NamedSharding(mesh, P(*ep_tuple))
      self.gate_proj.value = jax.device_put(self.gate_proj.value, ep_named)
      self.up_proj.value = jax.device_put(self.up_proj.value, ep_named)
      self.down_proj.value = jax.device_put(self.down_proj.value, ep_named)
      self.router.weight.value = jax.device_put(
          self.router.weight.value, NamedSharding(mesh, P(None, None))
      )
    self._pending_experts: dict[str, list[jax.Array | None]] = {
        "gate_proj": [None] * self.num_experts,
        "up_proj": [None] * self.num_experts,
        "down_proj": [None] * self.num_experts,
    }

  def load_weights(self, weights: Iterable[tuple[str, object]]) -> set[str]:
    """Loads HF `gate.weight` & `experts.{e}.{gate,up,down}_proj.weight`."""
    loaded: set[str] = set()
    mesh = self.backbone_axes.mesh
    ep_tuple = (self._ep_sharding, None, None)

    def _put(arr: jax.Array, pspec: P) -> jax.Array:
      if mesh is not None and mesh.size > 1:
        return jax.device_put(arr, NamedSharding(mesh, pspec))
      return arr

    for name, raw_weight in weights:
      if name == "gate.weight":
        router_w = _tensor_to_jax_2d_transposed(raw_weight, dtype=self.dtype)
        self.router.weight.value = _put(router_w, P(None, None))
        loaded.add("router.weight")
        continue
      parts = name.split(".")
      if (
          len(parts) == 4
          and parts[0] == "experts"
          and parts[1].isdigit()
          and parts[2] in self._pending_experts
          and parts[3] == "weight"
      ):
        expert_id = int(parts[1])
        proj_name = parts[2]
        if not 0 <= expert_id < self.num_experts:
          raise ValueError(
              f"Expert index {expert_id} out of range [0, {self.num_experts})"
              f" for weight {name!r}."
          )
        self._pending_experts[proj_name][expert_id] = (
            _tensor_to_jax_2d_transposed(raw_weight, dtype=self.dtype)
        )
        continue
      raise ValueError(
          f"Unexpected HF weight {name!r} for Qwen3ZeroTIMMoE ({self.prefix})."
      )

    for proj_name, param in (
        ("gate_proj", self.gate_proj),
        ("up_proj", self.up_proj),
        ("down_proj", self.down_proj),
    ):
      slices = self._pending_experts[proj_name]
      if all(s is not None for s in slices):
        stacked = jnp.stack(
            [s for s in slices if s is not None], axis=0
        ).astype(self.dtype)
        if stacked.shape != param.value.shape:
          raise ValueError(
              f"MoE HF weight {proj_name!r} stacked shape {stacked.shape} !="
              f" expected {param.value.shape}."
          )
        param.value = _put(stacked, P(*ep_tuple))
        self._pending_experts[proj_name] = [None] * self.num_experts
        loaded.add(proj_name)
    return loaded

  def __call__(
      self,
      x_mid: jax.Array,
      h2: jax.Array,
      *,
      row_mask: jax.Array,
  ) -> jax.Array:
    return qwen3_layers.canon_moe_block_2d(
        x_mid,
        h2,
        self.router.weight.value,
        self.gate_proj.value,
        self.up_proj.value,
        self.down_proj.value,
        top_k=self.num_experts_per_tok,
        row_mask_1d=row_mask,
        axes=self.backbone_axes,
        interpret=self.interpret,
        out_dtype=self.dtype,
    )


class Qwen3MoeZeroTIMDecoderLayer(tpu_jax_layers.JaxModule):
  """Canonical Qwen3 MoE decoder layer (Attention DP x TP -> Full-Mesh EP MoE)."""

  def __init__(
      self,
      *,
      config: Qwen3MoeConfig,
      head_dim: int,
      dtype: jnp.dtype,
      rng: nnx.Rngs,
      backbone_axes: qwen3_layers.CanonicalAxisSpec,
      contract: model_contracts.ModelContract,
      ep_axes: tuple[str, ...],
      interpret: bool,
      tp_axis_label: str,
      prefix: str = "",
  ) -> None:
    rms_norm_eps = float(config.rms_norm_eps)
    hidden_size = int(config.hidden_size)
    self.rms_norm_eps = rms_norm_eps
    self.backbone_axes = backbone_axes
    self.interpret = interpret
    self.dtype = dtype

    self.input_layernorm = JaxRmsNorm(
        hidden_size,
        epsilon=rms_norm_eps,
        dtype=dtype,
        param_dtype=dtype,
        scale_init=nnx.with_partitioning(_INIT_FN, (None,)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".input_layernorm",
    )
    self.self_attn = qwen3_zero_tim.Qwen3ZeroTIMAttention(
        config=config,
        head_dim=head_dim,
        dtype=dtype,
        rng=rng,
        backbone_axes=backbone_axes,
        contract=contract,
        interpret=interpret,
        tp_axis_label=tp_axis_label,
        prefix=prefix + ".self_attn",
    )
    self.post_attention_layernorm = JaxRmsNorm(
        hidden_size,
        epsilon=rms_norm_eps,
        dtype=dtype,
        param_dtype=dtype,
        scale_init=nnx.with_partitioning(_INIT_FN, (None,)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".post_attention_layernorm",
    )
    self.mlp = Qwen3ZeroTIMMoE(
        config=config,
        dtype=dtype,
        rng=rng,
        backbone_axes=backbone_axes,
        ep_axes=ep_axes,
        interpret=interpret,
        prefix=prefix + ".mlp",
    )

  def __call__(
      self,
      kv_cache: jax.Array,
      x: jax.Array,
      attention_metadata: AttentionMetadata,
      *,
      row_mask: jax.Array,
      sharded_rows: bool,
  ) -> Tuple[jax.Array, jax.Array]:
    kv_cache, attn_out = self.self_attn(
        kv_cache,
        x,
        attention_metadata,
        input_norm_weight=qwen3_zero_tim.norm_weight(self.input_layernorm),
        sharded_rows=sharded_rows,
    )
    residual = qwen3_layers.canon_residual_add(attn_out, x)
    h2 = qwen3_layers.canon_rmsnorm_2d(
        residual,
        qwen3_zero_tim.norm_weight(self.post_attention_layernorm),
        norm_eps=self.rms_norm_eps,
        axes=self.backbone_axes,
        interpret=self.interpret,
        sharded_rows=sharded_rows,
        out_dtype=self.dtype,
    )
    outputs = self.mlp(residual, h2, row_mask=row_mask)
    return kv_cache, outputs


class Qwen3MoeZeroTIMModel(tpu_jax_layers.JaxModule):
  """Canonical Qwen3 MoE backbone."""

  def __init__(
      self,
      *,
      vllm_config: vllm_config_lib.VllmConfig,
      rng: nnx.Rngs,
      head_dim: int,
      vocab_size: int,
      backbone_axes: qwen3_layers.CanonicalAxisSpec,
      contract: model_contracts.ModelContract,
      ep_axes: tuple[str, ...],
      interpret: bool,
      tp_axis_label: str,
      prefix: str = "model",
  ) -> None:
    hf_config = vllm_config.model_config.hf_config
    if not isinstance(hf_config, Qwen3MoeConfig):
      raise TypeError(
          "Qwen3MoeZeroTIMModel requires transformers.Qwen3MoeConfig, got"
          f" {type(hf_config).__name__}."
      )
    dtype = jnp.dtype(vllm_config.model_config.dtype)
    hidden_size = int(hf_config.hidden_size)
    rms_norm_eps = float(hf_config.rms_norm_eps)

    self.backbone_axes = backbone_axes
    self.rms_norm_eps = rms_norm_eps
    self.interpret = interpret
    self.dtype = dtype

    self.embed_tokens = JaxEmbed(
        num_embeddings=vocab_size,
        features=hidden_size,
        dtype=dtype,
        param_dtype=dtype,
        embedding_init=nnx.with_partitioning(_INIT_FN, (tp_axis_label, None)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".embed_tokens",
    )
    self.layers = nnx.List([
        Qwen3MoeZeroTIMDecoderLayer(
            config=hf_config,
            head_dim=head_dim,
            dtype=dtype,
            rng=rng,
            backbone_axes=backbone_axes,
            contract=contract,
            ep_axes=ep_axes,
            interpret=interpret,
            tp_axis_label=tp_axis_label,
            prefix=f"{prefix}.layers.{layer_index}",
        )
        for layer_index in range(int(hf_config.num_hidden_layers))
    ])
    self.norm = JaxRmsNorm(
        hidden_size,
        epsilon=rms_norm_eps,
        dtype=dtype,
        param_dtype=dtype,
        scale_init=nnx.with_partitioning(_INIT_FN, (None,)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".norm",
    )

  def __call__(
      self,
      kv_caches: List[jax.Array],
      input_ids: jax.Array,
      attention_metadata: AttentionMetadata,
  ) -> Tuple[List[jax.Array], jax.Array, List[jax.Array]]:
    if len(kv_caches) != len(self.layers):
      raise ValueError(
          f"Expected {len(self.layers)} kv_caches, got {len(kv_caches)}."
      )
    data_axes, dp_size = self.backbone_axes.resolve_data_axes()
    sharded_rows = dp_size > 1
    row_mask = _build_live_row_mask(
        int(input_ids.shape[0]), attention_metadata, self.backbone_axes
    )
    x = self.embed_tokens(input_ids).astype(self.dtype)
    if self.backbone_axes.mesh is not None and self.backbone_axes.mesh.size > 1:
      row_spec = data_axes if sharded_rows else None
      x = jax.lax.with_sharding_constraint(
          x, NamedSharding(self.backbone_axes.mesh, P(row_spec, None))
      )
    updated_caches = list(kv_caches)
    for i, layer in enumerate(self.layers):
      updated_caches[i], x = layer(
          updated_caches[i],
          x,
          attention_metadata,
          row_mask=row_mask,
          sharded_rows=sharded_rows,
      )
    x = qwen3_layers.canon_rmsnorm_2d(
        x,
        qwen3_zero_tim.norm_weight(self.norm),
        norm_eps=self.rms_norm_eps,
        axes=self.backbone_axes,
        interpret=self.interpret,
        sharded_rows=sharded_rows,
        out_dtype=self.dtype,
    )
    return updated_caches, x, []


class Qwen3MoeZeroTIMForCausalLM(tpu_jax_layers.JaxModule, LoadableWithIterator):
  """Zero-TIM drop-in `Qwen3MoeForCausalLM` for vLLM-TPU (`tpu-inference`)."""

  _ZERO_TIM_INTERPRET: bool | None = None
  _ZERO_TIM_VIRTUAL_TP_SHARDS: int | None = None

  def __init__(
      self,
      vllm_config: vllm_config_lib.VllmConfig,
      rng_key: jax.Array,
      mesh: Mesh,
  ) -> None:
    self.vllm_config = vllm_config
    self.mesh = mesh
    rng = nnx.Rngs(rng_key)

    hf_config = vllm_config.model_config.hf_config
    if not isinstance(hf_config, Qwen3MoeConfig):
      raise TypeError(
          "Qwen3MoeZeroTIMForCausalLM requires transformers.Qwen3MoeConfig, got"
          f" {type(hf_config).__name__}."
      )
    virtual_tp = self._ZERO_TIM_VIRTUAL_TP_SHARDS
    self.interpret = qwen3_zero_tim.resolve_interpret(self._ZERO_TIM_INTERPRET)
    self.backbone_axes, self.logits_axes = (
        qwen3_zero_tim.build_tpu_inference_axes(
            mesh, virtual_tp_shards=virtual_tp
        )
    )
    head_dim, vocab_size, tp_axis, tp_size, ep_axes = (
        _validate_moe_zero_tim_config(
            vllm_config, hf_config, mesh, self.backbone_axes
        )
    )
    effective_tp = tp_size if virtual_tp is None else int(virtual_tp)
    self.contract = qwen3_layers.resolve_qwen3_contract(
        hidden_size=int(hf_config.hidden_size),
        intermediate_size=int(hf_config.moe_intermediate_size),
        num_attention_heads=int(hf_config.num_attention_heads),
        num_kv_heads=int(hf_config.num_key_value_heads),
        head_dim=head_dim,
        vocab_size=vocab_size,
        tp_size=effective_tp,
    )
    tp_axis_label = tp_axis if tp_axis is not None else "model"

    self.model = Qwen3MoeZeroTIMModel(
        vllm_config=vllm_config,
        rng=rng,
        head_dim=head_dim,
        vocab_size=vocab_size,
        backbone_axes=self.backbone_axes,
        contract=self.contract,
        ep_axes=ep_axes,
        interpret=self.interpret,
        tp_axis_label=tp_axis_label,
        prefix="model",
    )
    dtype = jnp.dtype(vllm_config.model_config.dtype)
    if not hf_config.tie_word_embeddings:
      self.lm_head = JaxLmHead(
          hidden_size=int(hf_config.hidden_size),
          vocab_size=vocab_size,
          dtype=dtype,
          param_dtype=dtype,
          kernel_init=nnx.with_partitioning(_INIT_FN, (None, tp_axis_label)),
          rngs=rng,
          prefix="lm_head",
      )
    else:
      self.lm_head = PPMissingLayer()

  def __call__(
      self,
      kv_caches: List[jax.Array],
      input_ids: Optional[jax.Array],
      attention_metadata: AttentionMetadata,
      inputs_embeds: Optional[jax.Array] = None,
      _input_positions=None,
      _layer_name_to_kv_cache=None,
      _lora_metadata=None,
      intermediate_tensors: JaxIntermediateTensors | None = None,
      is_first_rank: bool = True,
      is_last_rank: bool = True,
      *args,
  ) -> Tuple[
      List[jax.Array],
      jax.Array,
      List[jax.Array],
      Optional[jax.Array],
  ]:
    del _input_positions, _layer_name_to_kv_cache, args
    if not is_first_rank or not is_last_rank or intermediate_tensors is not None:
      raise ValueError(
          "Qwen3MoeZeroTIMForCausalLM does not support pipeline parallelism."
      )
    if inputs_embeds is not None:
      raise ValueError(
          "Qwen3MoeZeroTIMForCausalLM does not support multimodal inputs_embeds."
      )
    if _lora_metadata is not None:
      raise ValueError("Qwen3MoeZeroTIMForCausalLM does not support LoRA.")
    if input_ids is None:
      raise ValueError("Qwen3MoeZeroTIMForCausalLM requires input_ids.")
    with self.backbone_axes.mesh_context():
      kv_caches, x, aux_hidden_states = self.model(
          kv_caches, input_ids, attention_metadata
      )
    return kv_caches, x, aux_hidden_states, None

  def compute_logits(self, hidden_states: jax.Array) -> jax.Array:
    """Computes canonical `bf16[M, V]` logits via `fixed_lm_head`."""
    _, mlp_dp_size = self.logits_axes.resolve_data_axes()
    sharded_rows = mlp_dp_size > 1
    with self.logits_axes.mesh_context():
      if isinstance(self.lm_head, JaxLmHead):
        return qwen3_layers.canon_lm_head_2d(
            hidden_states,
            self.lm_head.weight.value,
            endpoint="untied_lm_head",
            contract=self.contract,
            axes=self.logits_axes,
            interpret=self.interpret,
            sharded_rows=sharded_rows,
        )
      return qwen3_layers.canon_lm_head_2d(
          hidden_states,
          self.model.embed_tokens.weight.value,
          endpoint="tied_embed",
          contract=self.contract,
          axes=self.logits_axes,
          interpret=self.interpret,
          sharded_rows=sharded_rows,
      )
