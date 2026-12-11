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
"""Zero-TIM Dense Qwen3 (`Qwen3ForCausalLM`) for vLLM-TPU (`tpu-inference`).

Shares the exact leaf parameter tree and `JaxModule` / `LoadableWithIterator`
interface of `tpu_inference.models.jax.qwen3.Qwen3ForCausalLM` so native HF
checkpoint loading, Tunix `mapping_vllm_jax.py` / `vllm_hf_manifests/qwen3.py`
weight sync, Raiden worker sync, native 5D paged KV cache management, prefix
caching, and chunked prefill work without custom KV or scheduler hooks.

All Transformer math executes through the SSOT primitives in
`tunix.experimental.zero_tim_kernel.qwen3_layers` and
`tunix.experimental.zero_tim_kernel.batched_rpa.canonical`, agreeing bit-for-bit
with `Qwen3Canon(..., ragged_learner_bridge=True)`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from tpu_inference import envs
from tpu_inference.layers.common.attention_metadata import AttentionMetadata
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers import jax as tpu_jax_layers
from tpu_inference.layers.jax.embed import JaxEmbed
from tpu_inference.layers.jax.linear import JaxEinsum
from tpu_inference.layers.jax.linear import JaxLinear
from tpu_inference.layers.jax.linear import JaxLmHead
from tpu_inference.layers.jax.norm import JaxRmsNorm
from tpu_inference.layers.jax.pp_utils import PPMissingLayer
from tpu_inference.layers.jax.quantization.unquantized import UnquantizedConfig
from tpu_inference.layers.jax.rope_interface import get_rope_scaling
from tpu_inference.layers.jax.rope_interface import get_rope_theta
from tpu_inference.models.jax.jax_intermediate_tensor import JaxIntermediateTensors
from tpu_inference.models.jax.utils.weight_utils import LoadableWithIterator
from transformers import Qwen3Config
from transformers import Qwen3MoeConfig
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import pallas_qk_norm_rope
from tunix.experimental.zero_tim_kernel import qwen3_layers
from tunix.experimental.zero_tim_kernel.batched_rpa import canonical as batched_rpa_canonical
from vllm import config as vllm_config_lib

_INIT_FN = nnx.initializers.uniform()


def norm_weight(norm: JaxRmsNorm) -> jax.Array:
  """Returns the scale array of a `JaxRmsNorm`, failing fast if absent."""
  param = norm.weight
  if param is None:
    raise ValueError(f"JaxRmsNorm {norm} is missing scale parameter.")
  return param.value


def resolve_interpret(interpret: bool | None) -> bool:
  if interpret is not None:
    return interpret
  return jax.default_backend() != "tpu"


def build_tpu_inference_axes(
    mesh: Mesh,
    *,
    virtual_tp_shards: int | None,
) -> tuple[qwen3_layers.CanonicalAxisSpec, qwen3_layers.CanonicalAxisSpec]:
  """Builds explicit `(backbone_axes, logits_axes)` from `tpu-inference` sharding."""
  backbone_axes = qwen3_layers.CanonicalAxisSpec.from_tpu_inference_axes(
      mesh,
      tp_axes=ShardingAxisName.ATTN_HEAD,
      data_axes=ShardingAxisName.ATTN_DATA,
      ep_axes=ShardingAxisName.EXPERT,
      vocab_axes=ShardingAxisName.ATTN_HEAD,
      virtual_tp_shards=virtual_tp_shards,
  )
  logits_axes = qwen3_layers.CanonicalAxisSpec.from_tpu_inference_axes(
      mesh,
      tp_axes=ShardingAxisName.ATTN_HEAD,
      data_axes=ShardingAxisName.MLP_DATA,
      ep_axes=ShardingAxisName.EXPERT,
      vocab_axes=ShardingAxisName.ATTN_HEAD,
      virtual_tp_shards=virtual_tp_shards,
  )
  return backbone_axes, logits_axes


def _validate_dense_zero_tim_config(
    vllm_config: vllm_config_lib.VllmConfig,
    hf_config: Qwen3Config,
    mesh: Mesh,
    backbone_axes: qwen3_layers.CanonicalAxisSpec,
) -> tuple[int, int, str | None, int]:
  """Fails fast on any unsupported vLLM/Qwen3 feature or geometry."""
  if (
      vllm_config.quant_config is not None
      and not isinstance(vllm_config.quant_config, UnquantizedConfig)
  ):
    raise ValueError(
        "Qwen3ZeroTIMForCausalLM does not support quantized weights;"
        f" got quant_config={vllm_config.quant_config}."
    )
  if vllm_config.model_config.runner_type == "pooling":
    raise ValueError("Qwen3ZeroTIMForCausalLM does not support pooling runner.")
  dtype = jnp.dtype(vllm_config.model_config.dtype)
  if dtype != jnp.bfloat16:
    raise ValueError(
        f"Qwen3ZeroTIMForCausalLM requires bfloat16 model dtype, got {dtype}."
    )
  kv_cache_dtype = vllm_config.cache_config.cache_dtype
  if kv_cache_dtype not in ("auto", "bfloat16"):
    raise ValueError(
        "Qwen3ZeroTIMForCausalLM requires bfloat16 KV cache (cache_dtype"
        f" 'auto' or 'bfloat16'), got {kv_cache_dtype!r}."
    )
  if envs.LAYOUT_Q_PROJ_AS_NDH:
    raise ValueError(
        "Qwen3ZeroTIMForCausalLM requires LAYOUT_Q_PROJ_AS_NDH=0 (DNH layout)."
    )
  if envs.USE_BATCHED_RPA_SEQ_ON_LANE:
    raise ValueError(
        "Qwen3ZeroTIMForCausalLM requires HEAD_ALONG_SUBLANE KV layout"
        " (USE_BATCHED_RPA_SEQ_ON_LANE=0)."
    )
  if vllm_config.parallel_config is not None:
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
      raise ValueError(
          "Qwen3ZeroTIMForCausalLM requires pipeline_parallel_size=1, got"
          f" {vllm_config.parallel_config.pipeline_parallel_size}."
      )
  for unsupported_axis in ("dcp", "pcp"):
    if unsupported_axis in mesh.shape and int(mesh.shape[unsupported_axis]) > 1:
      raise ValueError(
          f"Qwen3ZeroTIMForCausalLM does not support {unsupported_axis} > 1"
          f" on mesh {mesh}."
      )
  if hf_config.use_sliding_window:
    raise ValueError("Qwen3ZeroTIMForCausalLM does not support sliding window.")
  if hf_config.attention_bias:
    raise ValueError("Qwen3ZeroTIMForCausalLM does not support attention_bias.")
  if get_rope_scaling(hf_config) is not None:
    raise ValueError("Qwen3ZeroTIMForCausalLM does not support rope_scaling.")

  head_dim = (
      hf_config.head_dim
      if hf_config.head_dim is not None
      else hf_config.hidden_size // hf_config.num_attention_heads
  )
  if head_dim != pallas_qk_norm_rope.HEAD_DIM:
    raise ValueError(
        "Qwen3ZeroTIMForCausalLM requires"
        f" head_dim={pallas_qk_norm_rope.HEAD_DIM}, got {head_dim}."
    )

  tp_axis, tp_size = backbone_axes.resolve_tp_axis()
  vocab_size = int(vllm_config.model_config.get_vocab_size())
  if vocab_size % tp_size != 0:
    raise ValueError(
        f"Zero-TIM requires vocab_size ({vocab_size}) divisible by TP"
        f" ({tp_size}) without zero-padding."
    )
  if hf_config.num_attention_heads % tp_size != 0:
    raise ValueError(
        f"num_attention_heads ({hf_config.num_attention_heads}) must be"
        f" divisible by TP ({tp_size})."
    )
  if hf_config.num_key_value_heads is None:
    raise ValueError("Qwen3Config.num_key_value_heads must be set.")
  num_kv_heads = int(hf_config.num_key_value_heads)
  if num_kv_heads % tp_size != 0:
    raise ValueError(
        f"num_key_value_heads ({num_kv_heads}) must be divisible by TP"
        f" ({tp_size})."
    )
  if hf_config.intermediate_size % tp_size != 0:
    raise ValueError(
        f"intermediate_size ({hf_config.intermediate_size}) must be divisible"
        f" by TP ({tp_size})."
    )
  return head_dim, vocab_size, tp_axis, tp_size


class Qwen3ZeroTIMAttention(tpu_jax_layers.JaxModule):
  """Canonical Qwen3 attention using SSOT `qwen3_layers` + Zero-TIM Batched RPA."""

  def __init__(
      self,
      *,
      config: Qwen3Config | Qwen3MoeConfig,
      head_dim: int,
      dtype: jnp.dtype,
      rng: nnx.Rngs,
      backbone_axes: qwen3_layers.CanonicalAxisSpec,
      contract: model_contracts.ModelContract,
      interpret: bool,
      tp_axis_label: str,
      prefix: str = "",
  ) -> None:
    self.hidden_size = int(config.hidden_size)
    self.num_heads = int(config.num_attention_heads)
    if config.num_key_value_heads is None:
      raise ValueError("Qwen3Config.num_key_value_heads must be set.")
    self.num_kv_heads = int(config.num_key_value_heads)
    self.head_dim = head_dim
    self.sm_scale = float(head_dim**-0.5)
    self.rms_norm_eps = float(config.rms_norm_eps)
    self.rope_theta = float(get_rope_theta(config, default=1000000.0))
    self.backbone_axes = backbone_axes
    self.contract = contract
    self.interpret = interpret
    self.dtype = dtype

    self.q_proj = JaxEinsum(
        "TD,DNH->TNH",
        (self.hidden_size, self.num_heads, self.head_dim),
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (None, tp_axis_label, None)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".q_proj",
    )
    self.q_norm = JaxRmsNorm(
        self.head_dim,
        epsilon=self.rms_norm_eps,
        dtype=dtype,
        param_dtype=dtype,
        scale_init=nnx.with_partitioning(_INIT_FN, (None,)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".q_norm",
    )
    self.k_proj = JaxEinsum(
        "TD,DKH->TKH",
        (self.hidden_size, self.num_kv_heads, self.head_dim),
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (None, tp_axis_label, None)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".k_proj",
    )
    self.k_norm = JaxRmsNorm(
        self.head_dim,
        epsilon=self.rms_norm_eps,
        dtype=dtype,
        param_dtype=dtype,
        scale_init=nnx.with_partitioning(_INIT_FN, (None,)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".k_norm",
    )
    self.v_proj = JaxEinsum(
        "TD,DKH->TKH",
        (self.hidden_size, self.num_kv_heads, self.head_dim),
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (None, tp_axis_label, None)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".v_proj",
    )
    self.o_proj = JaxEinsum(
        "TNH,NHD->TD",
        (self.num_heads, self.head_dim, self.hidden_size),
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (tp_axis_label, None, None)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".o_proj",
    )

  def _paged_attention(
      self,
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      kv_cache: jax.Array,
      md: AttentionMetadata,
      *,
      sharded_rows: bool,
  ) -> Tuple[jax.Array, jax.Array]:
    if not md.use_causal_mask:
      raise ValueError(
          "Qwen3ZeroTIMAttention requires AttentionMetadata.use_causal_mask=True."
      )
    if md.block_tables is None:
      raise ValueError("Qwen3ZeroTIMAttention requires AttentionMetadata.block_tables.")
    if md.pcp is not None:
      raise ValueError("Qwen3ZeroTIMAttention does not support PCP metadata.")

    axes = self.backbone_axes
    tp_axis, tp_size = axes.resolve_tp_axis()
    data_axes, dp_size = axes.resolve_data_axes()
    row_spec = data_axes if (sharded_rows and dp_size > 1) else None
    sm_scale = self.sm_scale

    def _local_rpa(
        q_loc: jax.Array,
        k_loc: jax.Array,
        v_loc: jax.Array,
        kv_loc: jax.Array,
        seq_lens_loc: jax.Array,
        block_tables_loc: jax.Array,
        cu_q_lens_loc: jax.Array,
        dist_loc: jax.Array,
    ) -> Tuple[jax.Array, jax.Array]:
      return batched_rpa_canonical.canonical_batched_rpa_local(
          q_loc,
          k_loc,
          v_loc,
          kv_loc,
          seq_lens_loc,
          block_tables_loc,
          cu_q_lens_loc,
          dist_loc,
          sm_scale=sm_scale,
          kv_compute_size=batched_rpa_canonical.DEFAULT_KV_COMPUTE_SIZE,
          update_kv_cache=True,
          use_causal_mask=True,
      )

    if axes.mesh is not None and (tp_size > 1 or row_spec is not None):
      qkv_spec = P(row_spec, tp_axis, None)
      kv_cache_spec = P(row_spec, None, tp_axis, None, None)
      meta_spec = P(row_spec)
      out, new_kv_cache = jax.shard_map(
          _local_rpa,
          mesh=axes.mesh,
          in_specs=(
              qkv_spec,
              qkv_spec,
              qkv_spec,
              kv_cache_spec,
              meta_spec,
              meta_spec,
              meta_spec,
              meta_spec,
          ),
          out_specs=(qkv_spec, kv_cache_spec),
          check_vma=False,
      )(
          q,
          k,
          v,
          kv_cache,
          md.seq_lens,
          md.block_tables,
          md.query_start_loc,
          md.request_distribution,
      )
      return new_kv_cache, out

    out, new_kv_cache = _local_rpa(
        q,
        k,
        v,
        kv_cache,
        md.seq_lens,
        md.block_tables,
        md.query_start_loc,
        md.request_distribution,
    )
    return new_kv_cache, out

  def __call__(
      self,
      kv_cache: jax.Array,
      x: jax.Array,
      attention_metadata: AttentionMetadata,
      *,
      input_norm_weight: jax.Array | None,
      sharded_rows: bool,
  ) -> Tuple[jax.Array, jax.Array]:
    q_raw, k_raw, v = qwen3_layers.canon_qkv_proj_2d(
        x,
        self.q_proj.weight.value,
        self.k_proj.weight.value,
        self.v_proj.weight.value,
        input_norm_w=input_norm_weight,
        norm_eps=self.rms_norm_eps,
        contract=self.contract,
        axes=self.backbone_axes,
        interpret=self.interpret,
        sharded_rows=sharded_rows,
        out_dtype=self.dtype,
    )
    q, k = qwen3_layers.canon_qk_norm_rope_2d(
        q_raw,
        k_raw,
        attention_metadata.input_positions,
        norm_weight(self.q_norm),
        norm_weight(self.k_norm),
        norm_eps=self.rms_norm_eps,
        rope_theta=self.rope_theta,
        axes=self.backbone_axes,
        interpret=self.interpret,
        sharded_rows=sharded_rows,
    )
    new_kv_cache, attn_raw = self._paged_attention(
        q, k, v, kv_cache, attention_metadata, sharded_rows=sharded_rows
    )
    o = qwen3_layers.canon_o_proj_2d(
        attn_raw,
        self.o_proj.weight.value,
        contract=self.contract,
        axes=self.backbone_axes,
        interpret=self.interpret,
        sharded_rows=sharded_rows,
        out_dtype=self.dtype,
    )
    return new_kv_cache, o


class Qwen3ZeroTIMMLP(tpu_jax_layers.JaxModule):
  """Canonical Dense Qwen3 MLP using SSOT `canon_dense_mlp_2d`."""

  def __init__(
      self,
      *,
      config: Qwen3Config,
      dtype: jnp.dtype,
      rng: nnx.Rngs,
      backbone_axes: qwen3_layers.CanonicalAxisSpec,
      contract: model_contracts.ModelContract,
      interpret: bool,
      tp_axis_label: str,
      prefix: str = "",
  ) -> None:
    if config.hidden_act != "silu":
      raise ValueError(
          f"Qwen3ZeroTIMMLP requires hidden_act='silu', got {config.hidden_act!r}."
      )
    hidden_size = int(config.hidden_size)
    intermediate_size = int(config.intermediate_size)
    self.rms_norm_eps = float(config.rms_norm_eps)
    self.backbone_axes = backbone_axes
    self.contract = contract
    self.interpret = interpret
    self.dtype = dtype

    self.gate_proj = JaxLinear(
        hidden_size,
        intermediate_size,
        use_bias=False,
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (None, tp_axis_label)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".gate_proj",
    )
    self.up_proj = JaxLinear(
        hidden_size,
        intermediate_size,
        use_bias=False,
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (None, tp_axis_label)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".up_proj",
    )
    self.down_proj = JaxLinear(
        intermediate_size,
        hidden_size,
        use_bias=False,
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nnx.with_partitioning(_INIT_FN, (tp_axis_label, None)),
        rngs=rng,
        quant_config=None,
        prefix=prefix + ".down_proj",
    )

  def __call__(
      self,
      x: jax.Array,
      *,
      post_norm_weight: jax.Array | None,
      sharded_rows: bool,
  ) -> jax.Array:
    return qwen3_layers.canon_dense_mlp_2d(
        x,
        self.gate_proj.weight.value,
        self.up_proj.weight.value,
        self.down_proj.weight.value,
        post_norm_w=post_norm_weight,
        norm_eps=self.rms_norm_eps,
        contract=self.contract,
        axes=self.backbone_axes,
        interpret=self.interpret,
        sharded_rows=sharded_rows,
        out_dtype=self.dtype,
    )


class Qwen3ZeroTIMDecoderLayer(tpu_jax_layers.JaxModule):
  """Canonical Dense Qwen3 decoder layer."""

  def __init__(
      self,
      *,
      config: Qwen3Config,
      head_dim: int,
      dtype: jnp.dtype,
      rng: nnx.Rngs,
      backbone_axes: qwen3_layers.CanonicalAxisSpec,
      contract: model_contracts.ModelContract,
      interpret: bool,
      tp_axis_label: str,
      prefix: str = "",
  ) -> None:
    rms_norm_eps = float(config.rms_norm_eps)
    hidden_size = int(config.hidden_size)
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
    self.self_attn = Qwen3ZeroTIMAttention(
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
    self.mlp = Qwen3ZeroTIMMLP(
        config=config,
        dtype=dtype,
        rng=rng,
        backbone_axes=backbone_axes,
        contract=contract,
        interpret=interpret,
        tp_axis_label=tp_axis_label,
        prefix=prefix + ".mlp",
    )

  def __call__(
      self,
      kv_cache: jax.Array,
      x: jax.Array,
      attention_metadata: AttentionMetadata,
      *,
      sharded_rows: bool,
  ) -> Tuple[jax.Array, jax.Array]:
    kv_cache, attn_out = self.self_attn(
        kv_cache,
        x,
        attention_metadata,
        input_norm_weight=norm_weight(self.input_layernorm),
        sharded_rows=sharded_rows,
    )
    residual = qwen3_layers.canon_residual_add(attn_out, x)
    mlp_out = self.mlp(
        residual,
        post_norm_weight=norm_weight(self.post_attention_layernorm),
        sharded_rows=sharded_rows,
    )
    outputs = qwen3_layers.canon_residual_add(residual, mlp_out)
    return kv_cache, outputs


class Qwen3ZeroTIMModel(tpu_jax_layers.JaxModule):
  """Canonical Dense Qwen3 backbone (embedder, decoder layers, final norm)."""

  def __init__(
      self,
      *,
      vllm_config: vllm_config_lib.VllmConfig,
      rng: nnx.Rngs,
      head_dim: int,
      vocab_size: int,
      backbone_axes: qwen3_layers.CanonicalAxisSpec,
      contract: model_contracts.ModelContract,
      interpret: bool,
      tp_axis_label: str,
      prefix: str = "model",
  ) -> None:
    hf_config = vllm_config.model_config.hf_config
    if not isinstance(hf_config, Qwen3Config):
      raise TypeError(
          "Qwen3ZeroTIMModel requires transformers.Qwen3Config, got"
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
        Qwen3ZeroTIMDecoderLayer(
            config=hf_config,
            head_dim=head_dim,
            dtype=dtype,
            rng=rng,
            backbone_axes=backbone_axes,
            contract=contract,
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
          sharded_rows=sharded_rows,
      )
    x = qwen3_layers.canon_rmsnorm_2d(
        x,
        norm_weight(self.norm),
        norm_eps=self.rms_norm_eps,
        axes=self.backbone_axes,
        interpret=self.interpret,
        sharded_rows=sharded_rows,
        out_dtype=self.dtype,
    )
    return updated_caches, x, []


class Qwen3ZeroTIMForCausalLM(tpu_jax_layers.JaxModule, LoadableWithIterator):
  """Zero-TIM drop-in `Qwen3ForCausalLM` for vLLM-TPU (`tpu-inference`)."""

  # Class-level config knobs injected by `plugin.install(...)` subclasses.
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
    if not isinstance(hf_config, Qwen3Config):
      raise TypeError(
          "Qwen3ZeroTIMForCausalLM requires transformers.Qwen3Config, got"
          f" {type(hf_config).__name__}."
      )
    virtual_tp = self._ZERO_TIM_VIRTUAL_TP_SHARDS
    self.interpret = resolve_interpret(self._ZERO_TIM_INTERPRET)
    self.backbone_axes, self.logits_axes = build_tpu_inference_axes(
        mesh, virtual_tp_shards=virtual_tp
    )
    head_dim, vocab_size, tp_axis, tp_size = _validate_dense_zero_tim_config(
        vllm_config, hf_config, mesh, self.backbone_axes
    )
    assert hf_config.num_key_value_heads is not None
    effective_tp = tp_size if virtual_tp is None else int(virtual_tp)
    self.contract = qwen3_layers.resolve_qwen3_contract(
        hidden_size=int(hf_config.hidden_size),
        intermediate_size=int(hf_config.intermediate_size),
        num_attention_heads=int(hf_config.num_attention_heads),
        num_kv_heads=int(hf_config.num_key_value_heads),
        head_dim=head_dim,
        vocab_size=vocab_size,
        tp_size=effective_tp,
    )
    # Use the active TP axis name (typically "model") for weight partitioning.
    tp_axis_label = tp_axis if tp_axis is not None else "model"

    self.model = Qwen3ZeroTIMModel(
        vllm_config=vllm_config,
        rng=rng,
        head_dim=head_dim,
        vocab_size=vocab_size,
        backbone_axes=self.backbone_axes,
        contract=self.contract,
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
          "Qwen3ZeroTIMForCausalLM does not support pipeline parallelism."
      )
    if inputs_embeds is not None:
      raise ValueError(
          "Qwen3ZeroTIMForCausalLM does not support multimodal inputs_embeds."
      )
    if _lora_metadata is not None:
      raise ValueError("Qwen3ZeroTIMForCausalLM does not support LoRA.")
    if input_ids is None:
      raise ValueError("Qwen3ZeroTIMForCausalLM requires input_ids.")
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
