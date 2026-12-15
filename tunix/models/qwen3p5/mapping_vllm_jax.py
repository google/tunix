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

"""vLLM JAX (tpu-inference VllmModelWrapper) weight mappings for Qwen3.5.

Targets `VllmModelWrapper`'s internal `runner.state` (`dict[str, jax.Array]`
with 2D linear weights stored as `(in_features, out_features)`), as consumed by
`VllmSampler._update_params_jax` and `RaidenSynchronizer` for both dense and
MoE Qwen3.5 models at `tensor_parallel_size >= 1`.

Precondition: Target parameter names (`vllm_model.model.*` and
`vllm_model.lm_head.weight`) correspond to vLLM's causal LM classes
`Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM`. Multimodal
`Qwen3_5ForConditionalGeneration` / `Qwen3_5MoeForConditionalGeneration`
nest language weights under `vllm_model.language_model.*`
(`VLLM_JAX_MULTIMODAL_MAPPING`).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence
import dataclasses
from typing import TypeAlias, TypedDict

from flax import nnx
import jax
import jax.numpy as jnp

Sharding: TypeAlias = tuple[str | None, ...]
MappingEntry: TypeAlias = tuple[str, Sharding]
StateLeaf: TypeAlias = nnx.Variable | jax.Array
FlatKey: TypeAlias = tuple[str | int, ...]


class VllmJaxMapping(TypedDict):
  to_hf_mappings: dict[str, MappingEntry]
  lora_to_hf_mappings: dict[str, MappingEntry]
  to_hf_transpose_keys: dict[str, tuple[int, ...]]
  to_hf_hook_fns: dict[str, Callable[[jax.Array], jax.Array]] | None
  preprocess_src_state: Callable[..., nnx.State]


# In tpu-inference, Qwen3.5 runs through VllmModelWrapper, whose internal
# runner.state is a TP-dependent flat dict keyed by `vllm_model.*` paths
# (`Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM`) with 2D linear weights stored
# in (in_features, out_features) layout, except router/shared_expert_gate
# weights which stay in (out_features, in_features) PyTorch layout.
TO_HF_MAPPINGS: dict[str, MappingEntry] = {
    'embedder.input_embedding': (
        'vllm_model.model.embed_tokens.weight',
        ('model', None),
    ),
    'lm_head.w': (
        'vllm_model.lm_head.weight',
        ('model', None),
    ),
    'final_norm.w': (
        'vllm_model.model.norm.weight',
        (None,),
    ),
    'layers.*.input_layernorm.w': (
        'vllm_model.model.layers.*.input_layernorm.weight',
        (None,),
    ),
    'layers.*.post_attention_layernorm.w': (
        'vllm_model.model.layers.*.post_attention_layernorm.weight',
        (None,),
    ),
    'layers.*.mlp.gate_up_proj.kernel': (
        'vllm_model.model.layers.*.mlp.gate_up_proj.weight',
        (None, 'model'),
    ),
    'layers.*.mlp.down_proj.kernel': (
        'vllm_model.model.layers.*.mlp.down_proj.weight',
        ('model', None),
    ),
    # MoE (Qwen3.5-35B-A3B / 397B-A17B)
    'layers.*.mlp.router.kernel': (
        'vllm_model.model.layers.*.mlp.gate.weight',
        (None, None),
    ),
    'layers.*.mlp.experts_gate_up': (
        'vllm_model.model.layers.*.mlp.experts.routed_experts.w13_weight',
        (None, None, 'model'),
    ),
    'layers.*.mlp.experts_down': (
        'vllm_model.model.layers.*.mlp.experts.routed_experts.w2_weight',
        (None, 'model', None),
    ),
    'layers.*.mlp.shared_expert.gate_up_proj.kernel': (
        'vllm_model.model.layers.*.mlp.shared_expert.gate_up_proj.weight',
        (None, 'model'),
    ),
    'layers.*.mlp.shared_expert.down_proj.kernel': (
        'vllm_model.model.layers.*.mlp.shared_expert.down_proj.weight',
        ('model', None),
    ),
    'layers.*.mlp.shared_expert_gate.kernel': (
        'vllm_model.model.layers.*.mlp.shared_expert_gate.weight',
        (None, None),
    ),
    'layers.*.attn.qkv_proj.w': (
        'vllm_model.model.layers.*.self_attn.qkv_proj.weight',
        (None, 'model'),
    ),
    'layers.*.attn.o_proj.w': (
        'vllm_model.model.layers.*.self_attn.o_proj.weight',
        ('model', None),
    ),
    'layers.*.attn.q_norm.w': (
        'vllm_model.model.layers.*.self_attn.q_norm.weight',
        (None,),
    ),
    'layers.*.attn.k_norm.w': (
        'vllm_model.model.layers.*.self_attn.k_norm.weight',
        (None,),
    ),
    'layers.*.linear_attn.in_proj_qkvz.kernel': (
        'vllm_model.model.layers.*.linear_attn.in_proj_qkvz.weight',
        (None, 'model'),
    ),
    'layers.*.linear_attn.in_proj_ba.kernel': (
        'vllm_model.model.layers.*.linear_attn.in_proj_ba.weight',
        (None, 'model'),
    ),
    'layers.*.linear_attn.conv1d.kernel': (
        'vllm_model.model.layers.*.linear_attn.conv1d.weight',
        ('model', None, None),
    ),
    'layers.*.linear_attn.dt_bias': (
        'vllm_model.model.layers.*.linear_attn.dt_bias',
        ('model',),
    ),
    'layers.*.linear_attn.A_log': (
        'vllm_model.model.layers.*.linear_attn.A_log',
        ('model',),
    ),
    'layers.*.linear_attn.norm.w': (
        'vllm_model.model.layers.*.linear_attn.norm.weight',
        (None,),
    ),
    'layers.*.linear_attn.out_proj.kernel': (
        'vllm_model.model.layers.*.linear_attn.out_proj.weight',
        ('model', None),
    ),
}

LORA_TO_HF_MAPPINGS: dict[str, MappingEntry] = {}

# Tunix conv1d.kernel is (K, 1, conv_dim) while vLLM conv1d.weight is
# (conv_dim, 1, K). Untied Tunix lm_head.w is (D, V) while vLLM ParallelLMHead
# keeps (V, D). MoE router and shared_expert_gate stay in (out, in) layout in
# vLLM (replicated nn.Linear / ReplicatedLinear).
TO_HF_TRANSPOSE_KEYS: dict[str, tuple[int, ...]] = {
    'layers.*.linear_attn.conv1d.kernel': (2, 1, 0),
    'layers.*.mlp.router.kernel': (1, 0),
    'layers.*.mlp.shared_expert_gate.kernel': (1, 0),
    'lm_head.w': (1, 0),
}


@dataclasses.dataclass(frozen=True)
class _LayerFusionSpec:
  """Describes a per-layer concatenation of Tunix projections into vLLM form."""

  suffixes: tuple[str, ...]
  target_tail: tuple[str, ...]
  flatten_3d_inputs: bool = False
  is_qkv: bool = False
  is_gdn_qkvz: bool = False

  @property
  def suffix_depth(self) -> int:
    return len(self.suffixes[0].split('.'))


_LAYER_FUSION_SPECS: tuple[_LayerFusionSpec, ...] = (
    # Output-gated GQA: q_proj has width 2 * N * H (query + sigmoid gate).
    _LayerFusionSpec(
        suffixes=('attn.q_proj.w', 'attn.k_proj.w', 'attn.v_proj.w'),
        target_tail=('attn', 'qkv_proj', 'w'),
        flatten_3d_inputs=True,
        is_qkv=True,
    ),
    _LayerFusionSpec(
        suffixes=('mlp.gate_proj.kernel', 'mlp.up_proj.kernel'),
        target_tail=('mlp', 'gate_up_proj', 'kernel'),
    ),
    _LayerFusionSpec(
        suffixes=(
            'mlp.shared_expert.gate_proj.kernel',
            'mlp.shared_expert.up_proj.kernel',
        ),
        target_tail=('mlp', 'shared_expert', 'gate_up_proj', 'kernel'),
    ),
    # QwenGatedDeltaNetAttention sets gqa_interleaved_layout=False, with
    # logical output_sizes [key_dim, key_dim, value_dim, value_dim] and
    # [num_v_heads, num_v_heads].
    _LayerFusionSpec(
        suffixes=(
            'linear_attn.in_proj_qkv.kernel',
            'linear_attn.in_proj_z.kernel',
        ),
        target_tail=('linear_attn', 'in_proj_qkvz', 'kernel'),
        is_gdn_qkvz=True,
    ),
    _LayerFusionSpec(
        suffixes=(
            'linear_attn.in_proj_b.kernel',
            'linear_attn.in_proj_a.kernel',
        ),
        target_tail=('linear_attn', 'in_proj_ba', 'kernel'),
    ),
)


def _build_suffix_to_spec() -> dict[str, _LayerFusionSpec]:
  mapping: dict[str, _LayerFusionSpec] = {}
  for spec in _LAYER_FUSION_SPECS:
    depths = {len(s.split('.')) for s in spec.suffixes}
    if len(depths) != 1:
      raise ValueError(
          f'Inconsistent suffix depths in {spec.suffixes}: {depths}'
      )
    for suffix in spec.suffixes:
      mapping[suffix] = spec
  return mapping


_SUFFIX_TO_SPEC: dict[str, _LayerFusionSpec] = _build_suffix_to_spec()


def _unwrap_array(param: StateLeaf) -> jax.Array:
  return param.get_value() if isinstance(param, nnx.Variable) else param


def _wrap_like(template: StateLeaf, val: jax.Array) -> StateLeaf:
  # Construct a fresh Variable of the same subtype without copying pre-reshape
  # 3D sharding metadata (e.g. q_proj's `('fsdp', 'tp', None)`) onto 2D fused
  # tensors.
  return type(template)(val) if isinstance(template, nnx.Variable) else val


def _match_fusion_suffix(src_key: str) -> tuple[_LayerFusionSpec, str] | None:
  for suffix, spec in _SUFFIX_TO_SPEC.items():
    if src_key.endswith('.' + suffix):
      return spec, suffix
  return None


def _align_operand_shardings(arrays: list[jax.Array]) -> list[jax.Array]:
  """Aligns operand shardings for `axis=-1` projection concatenation.

  Reshards operands to `PartitionSpec(row_spec, None)` whenever operand
  shardings differ or when an `AxisType.Explicit` mesh shards the concatenation
  axis (`axis=1`), even if all operands share the same sharding.

  Args:
    arrays: 2D projection operands to concatenate along `axis=-1`.

  Returns:
    Operands aligned to a common concatenation-compatible sharding.

  Raises:
    ValueError: If `NamedSharding` operands belong to distinct JAX meshes.
  """
  named = [
      arr.sharding
      for arr in arrays
      if isinstance(arr.sharding, jax.sharding.NamedSharding)
  ]
  if not named:
    return arrays
  ref_shd = named[0]
  if any(shd.mesh != ref_shd.mesh for shd in named[1:]):
    raise ValueError(
        'Cannot fuse Qwen3.5 projections across distinct JAX meshes:'
        f' {[shd.mesh for shd in named]}.'
    )
  explicit_mesh = jax.sharding.AxisType.Explicit in ref_shd.mesh.axis_types
  concat_axis_sharded = len(ref_shd.spec) > 1 and ref_shd.spec[1] is not None
  if all(arr.sharding == arrays[0].sharding for arr in arrays[1:]) and not (
      explicit_mesh and concat_axis_sharded
  ):
    return arrays
  row_spec = ref_shd.spec[0] if ref_shd.spec else None
  target_shd = jax.sharding.NamedSharding(
      ref_shd.mesh, jax.sharding.PartitionSpec(row_spec, None)
  )
  aligned: list[jax.Array] = []
  for arr in arrays:
    if arr.sharding == target_shd:
      aligned.append(arr)
    elif explicit_mesh and isinstance(arr.sharding, jax.sharding.NamedSharding):
      aligned.append(jax.sharding.reshard(arr, target_shd))
    else:
      aligned.append(jax.device_put(arr, target_shd))
  return aligned


def _unshard_trailing_axes(arr: jax.Array, keep_prefix_axes: int = 1) -> jax.Array:
  """Reshards `arr` so axes >= `keep_prefix_axes` are unsharded on Explicit meshes."""
  if not isinstance(arr.sharding, jax.sharding.NamedSharding):
    return arr
  mesh = arr.sharding.mesh
  if jax.sharding.AxisType.Explicit not in mesh.axis_types:
    return arr
  spec = arr.sharding.spec
  if all(
      (spec[i] if i < len(spec) else None) is None
      for i in range(keep_prefix_axes, arr.ndim)
  ):
    return arr
  new_spec = tuple(
      (spec[i] if i < len(spec) else None) for i in range(keep_prefix_axes)
  ) + (None,) * (arr.ndim - keep_prefix_axes)
  return jax.sharding.reshard(
      arr, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*new_spec))
  )


def _reorder_concatenated(
    tensor: jax.Array,
    split_sizes: Sequence[int],
    tp_size: int,
    dim: int = -1,
) -> jax.Array:
  """Reorders a fused projection tensor into vLLM's TP-interleaved layout.

  Mirrors `tpu_inference.layers.common.utils.reorder_concatenated_tensor_for_sharding`:
  for each TP shard `r`, places the `r`-th slice of every logical sub-projection
  contiguously so `PartitionSpec(..., 'model')` hands each TP rank its exact
  local `[proj0_r, proj1_r, ...]` block without cross-shard communication.
  """
  if tp_size <= 1:
    return tensor
  if dim < 0:
    dim += tensor.ndim
  old_shape = tensor.shape
  if sum(split_sizes) != old_shape[dim]:
    raise ValueError(
        f'Sum of split_sizes {list(split_sizes)} ({sum(split_sizes)}) does not'
        f' match tensor shape {old_shape} along axis {dim}.'
    )
  splits: list[jax.Array] = []
  offset = 0
  for sz in split_sizes:
    if sz % tp_size != 0:
      raise ValueError(
          f'Split size {sz} along axis {dim} is not divisible by'
          f' tp_size={tp_size}.'
      )
    piece = jax.lax.slice_in_dim(tensor, offset, offset + sz, axis=dim)
    piece_shape = (
        old_shape[:dim] + (tp_size, sz // tp_size) + old_shape[dim + 1 :]
    )
    splits.append(piece.reshape(piece_shape))
    offset += sz
  return jnp.concatenate(splits, axis=dim + 1).reshape(old_shape)


def _fuse_layer_group(
    spec: _LayerFusionSpec,
    layer_prefix: FlatKey,
    parts: dict[str, tuple[FlatKey, StateLeaf]],
    tp_size: int = 1,
) -> tuple[FlatKey, StateLeaf]:
  """Concatenates one layer's projection leaves according to `spec`."""
  if len(parts) != len(spec.suffixes):
    raise ValueError(
        f'Incomplete Qwen3.5 fusion group for layer {layer_prefix!r}: expected'
        f' {spec.suffixes}, got {tuple(sorted(parts))}.'
    )
  arrays: list[jax.Array] = []
  for idx, suffix in enumerate(spec.suffixes):
    arr = _unwrap_array(parts[suffix][1])
    if spec.flatten_3d_inputs:
      if (
          spec.is_qkv
          and idx in (1, 2)
          and tp_size > 1
          and arr.ndim == 3
          and arr.shape[1] < tp_size
      ):
        num_kv_heads = int(arr.shape[1])
        if tp_size % num_kv_heads != 0:
          raise ValueError(
              f'tp_size={tp_size} must be divisible by num_kv_heads='
              f'{num_kv_heads} for KV-head replication.'
          )
        arr = _unshard_trailing_axes(arr, keep_prefix_axes=1)
        arr = jnp.repeat(arr, tp_size // num_kv_heads, axis=1)
      arr = arr.reshape(arr.shape[0], -1)
    arrays.append(arr)

  _, first_param = parts[spec.suffixes[0]]
  fused = jnp.concatenate(_align_operand_shardings(arrays), axis=-1)
  if tp_size > 1:
    if spec.is_gdn_qkvz:
      qkv_width = int(arrays[0].shape[-1])
      val_dim = int(arrays[1].shape[-1])
      if qkv_width <= val_dim or (qkv_width - val_dim) % 2 != 0:
        raise ValueError(
            f'Invalid GDN in_proj_qkv/in_proj_z widths ({qkv_width}, {val_dim})'
            f' for layer {layer_prefix!r}.'
        )
      key_dim = (qkv_width - val_dim) // 2
      split_sizes = [key_dim, key_dim, val_dim, val_dim]
    else:
      split_sizes = [int(a.shape[-1]) for a in arrays]
    fused = _reorder_concatenated(fused, split_sizes, tp_size, dim=-1)
  return layer_prefix + spec.target_tail, _wrap_like(first_param, fused)


def preprocess_src_state(src_state: nnx.State, tp_size: int = 1) -> nnx.State:
  """Fuses Tunix Qwen3.5 projections to match vLLM's VllmModelWrapper state.

  Supports both dense and MoE Qwen3.5 models at `tp_size >= 1`, including
  TP-interleaved packing for fused projections (`qkv_proj`, `gate_up_proj`,
  `shared_expert.gate_up_proj`, `in_proj_qkvz`, `in_proj_ba`, and MoE
  `experts_gate_up` -> `w13_weight`) and KV-head replication when
  `tp_size > num_kv_heads`.

  Args:
    src_state: Tunix Qwen3.5 `nnx.State`.
    tp_size: Rollout tensor-parallel degree (`>= 1`).

  Returns:
    A new `nnx.State` with fused/reordered QKV, MLP/MoE, and GDN projections.

  Raises:
    ValueError: If `tp_size < 1`, if any layer has a partially populated fusion
      group, if split sizes are incompatible with `tp_size`, or if operands
      belong to distinct JAX meshes.
    NotImplementedError: If LoRA adapter leaves are present in `src_state`.
  """
  if tp_size < 1:
    raise ValueError(
        f'Qwen3.5 vLLM weight sync requires tp_size >= 1; got tp_size={tp_size}.'
    )

  new_flat_state: list[tuple[FlatKey, StateLeaf]] = []
  grouped: dict[
      tuple[_LayerFusionSpec, FlatKey], dict[str, tuple[FlatKey, StateLeaf]]
  ] = collections.defaultdict(dict)

  for keys, param in nnx.to_flat_state(src_state):
    src_key = '.'.join(str(k) for k in keys)
    if keys and str(keys[0]) == 'vision_encoder':
      continue
    if src_key.endswith(('_lora_a', '_lora_b', '.lora_a', '.lora_b')):
      raise NotImplementedError(
          'Qwen3.5 vLLM weight sync does not yet support LoRA adapter'
          f' weights (found {src_key!r}).'
      )
    matched = _match_fusion_suffix(src_key)
    if matched is not None:
      spec, suffix = matched
      grouped[(spec, keys[: -spec.suffix_depth])][suffix] = (keys, param)
    elif src_key.endswith('.attn.o_proj.w'):
      arr = _unwrap_array(param)
      new_flat_state.append(
          (keys, _wrap_like(param, arr.reshape(-1, arr.shape[-1])))
      )
    elif src_key.endswith('.mlp.experts_gate_up') and tp_size > 1:
      arr = _unshard_trailing_axes(_unwrap_array(param), keep_prefix_axes=2)
      if arr.ndim != 3 or arr.shape[-1] % 2 != 0:
        raise ValueError(
            f'Expected 3D experts_gate_up with even last dim, got {arr.shape}'
            f' for {src_key!r}.'
        )
      inter = int(arr.shape[-1]) // 2
      reordered = _reorder_concatenated(arr, [inter, inter], tp_size, dim=-1)
      new_flat_state.append((keys, _wrap_like(param, reordered)))
    else:
      new_flat_state.append((keys, param))

  for (spec, layer_prefix), parts in grouped.items():
    new_flat_state.append(
        _fuse_layer_group(spec, layer_prefix, parts, tp_size=tp_size)
    )

  return nnx.from_flat_state(new_flat_state)


VLLM_JAX_MAPPING: VllmJaxMapping = {
    'to_hf_mappings': TO_HF_MAPPINGS,
    'lora_to_hf_mappings': LORA_TO_HF_MAPPINGS,
    'to_hf_transpose_keys': TO_HF_TRANSPOSE_KEYS,
    'to_hf_hook_fns': None,
    'preprocess_src_state': preprocess_src_state,
}

MULTIMODAL_TO_HF_MAPPINGS: dict[str, MappingEntry] = {
    src_key: (
        dst_key.replace('vllm_model.', 'vllm_model.language_model.', 1),
        sharding,
    )
    for src_key, (dst_key, sharding) in TO_HF_MAPPINGS.items()
}

VLLM_JAX_MULTIMODAL_MAPPING: VllmJaxMapping = {
    'to_hf_mappings': MULTIMODAL_TO_HF_MAPPINGS,
    'lora_to_hf_mappings': LORA_TO_HF_MAPPINGS,
    'to_hf_transpose_keys': TO_HF_TRANSPOSE_KEYS,
    'to_hf_hook_fns': None,
    'preprocess_src_state': preprocess_src_state,
}

__all__ = [
    'LORA_TO_HF_MAPPINGS',
    'MULTIMODAL_TO_HF_MAPPINGS',
    'TO_HF_MAPPINGS',
    'TO_HF_TRANSPOSE_KEYS',
    'VLLM_JAX_MAPPING',
    'VLLM_JAX_MULTIMODAL_MAPPING',
    'preprocess_src_state',
]
