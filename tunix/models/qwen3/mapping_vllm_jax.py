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

"""vLLM JAX backend mappings for Qwen3 models."""

from __future__ import annotations

import collections
from typing import Any, Dict, Tuple

from flax import nnx
import jax
import jax.numpy as jnp

Sharding = Tuple[str | None, ...]
MappingEntry = Tuple[str, Sharding]


TO_HF_MAPPINGS: Dict[str, MappingEntry] = {
    'embedder.input_embedding': ('model.embed_tokens.weight', ('model', None)),
    'layers.*.input_layernorm.w': (
        'model.layers.*.input_layernorm.weight',
        (None,),
    ),
    'layers.*.mlp.down_proj.kernel': (
        'model.layers.*.mlp.down_proj.weight',
        ('model', None),
    ),
    'layers.*.mlp.gate_proj.kernel': (
        'model.layers.*.mlp.gate_proj.weight',
        (None, 'model'),
    ),
    'layers.*.mlp.up_proj.kernel': (
        'model.layers.*.mlp.up_proj.weight',
        (None, 'model'),
    ),
    'layers.*.post_attention_layernorm.w': (
        'model.layers.*.post_attention_layernorm.weight',
        (None,),
    ),
    'layers.*.attn.k_proj.w': (
        'model.layers.*.self_attn.k_proj.weight',
        (None, 'model', None),
    ),
    'layers.*.attn.k_norm.w': (
        'model.layers.*.self_attn.k_norm.weight',
        (None, 'model', None),
    ),
    'layers.*.attn.o_proj.w': (
        'model.layers.*.self_attn.o_proj.weight',
        ('model', None, None),
    ),
    'layers.*.attn.q_proj.w': (
        'model.layers.*.self_attn.q_proj.weight',
        (None, 'model', None),
    ),
    'layers.*.attn.q_norm.w': (
        'model.layers.*.self_attn.q_norm.weight',
        (None, 'model', None),
    ),
    'layers.*.attn.v_proj.w': (
        'model.layers.*.self_attn.v_proj.weight',
        (None, 'model', None),
    ),
    'layers.*.attn.q_bias': (
        'model.layers.*.self_attn.q_proj.bias',
        ('model', None),
    ),
    'layers.*.attn.k_bias': (
        'model.layers.*.self_attn.k_proj.bias',
        ('model', None),
    ),
    'layers.*.attn.v_bias': (
        'model.layers.*.self_attn.v_proj.bias',
        ('model', None),
    ),
    'final_norm.w': ('model.norm.weight', (None,)),
    'lm_head.w': ('lm_head.weight', (None, 'model')),
}


LORA_TO_HF_MAPPINGS: Dict[str, MappingEntry] = {
    'layers.*.mlp.gate_proj.kernel_lora_a': (
        'model.layers.*.mlp.gate_proj.weight_lora_a',
        (None, None),
    ),
    'layers.*.mlp.gate_proj.kernel_lora_b': (
        'model.layers.*.mlp.gate_proj.weight_lora_b',
        (None, 'model'),
    ),
    'layers.*.mlp.up_proj.kernel_lora_a': (
        'model.layers.*.mlp.up_proj.weight_lora_a',
        (None, None),
    ),
    'layers.*.mlp.up_proj.kernel_lora_b': (
        'model.layers.*.mlp.up_proj.weight_lora_b',
        (None, 'model'),
    ),
    'layers.*.mlp.down_proj.kernel_lora_a': (
        'model.layers.*.mlp.down_proj.weight_lora_a',
        ('model', None),
    ),
    'layers.*.mlp.down_proj.kernel_lora_b': (
        'model.layers.*.mlp.down_proj.weight_lora_b',
        (None, None),
    ),
    'layers.*.attn.q_proj.w_lora_a': (
        'model.layers.*.self_attn.q_proj.weight_lora_a',
        ('model', None),
    ),
    'layers.*.attn.q_proj.w_lora_b': (
        'model.layers.*.self_attn.q_proj.weight_lora_b',
        (None, None),
    ),
    'layers.*.attn.k_proj.w_lora_a': (
        'model.layers.*.self_attn.k_proj.weight_lora_a',
        ('model', None),
    ),
    'layers.*.attn.k_proj.w_lora_b': (
        'model.layers.*.self_attn.k_proj.weight_lora_b',
        (None, None),
    ),
    'layers.*.attn.v_proj.w_lora_a': (
        'model.layers.*.self_attn.v_proj.weight_lora_a',
        ('model', None),
    ),
    'layers.*.attn.v_proj.w_lora_b': (
        'model.layers.*.self_attn.v_proj.weight_lora_b',
        (None, None),
    ),
    'layers.*.attn.o_proj.w_lora_a': (
        'model.layers.*.self_attn.o_proj.weight_lora_a',
        ('model', None),
    ),
    'layers.*.attn.o_proj.w_lora_b': (
        'model.layers.*.self_attn.o_proj.weight_lora_b',
        (None, None),
    ),
}


VLLM_JAX_MAPPING: Dict[str, Any] = {
    'to_hf_mappings': TO_HF_MAPPINGS,
    'lora_to_hf_mappings': LORA_TO_HF_MAPPINGS,
    'to_hf_transpose_keys': {'embedding': (1, 0)},
    'to_hf_hook_fns': None,
}


# Multimodal Qwen3-VL (`Qwen3VLForConditionalGeneration`) runs in tpu-inference
# through `VllmModelWrapper`, whose `runner.state` is a flat dict keyed by
# `vllm_model.language_model.*` with fused `qkv_proj`/`gate_up_proj` weights
# stored in `(in_features, out_features)` layout. Frozen `vision_encoder.*` /
# `vllm_model.visual.*` weights are excluded from RL weight sync.
MULTIMODAL_TO_HF_MAPPINGS: Dict[str, MappingEntry] = {
    'embedder.input_embedding': (
        'vllm_model.language_model.model.embed_tokens.weight',
        ('model', None),
    ),
    'lm_head.w': (
        'vllm_model.language_model.lm_head.weight',
        ('model', None),
    ),
    'final_norm.w': (
        'vllm_model.language_model.model.norm.weight',
        (None,),
    ),
    'layers.*.input_layernorm.w': (
        'vllm_model.language_model.model.layers.*.input_layernorm.weight',
        (None,),
    ),
    'layers.*.post_attention_layernorm.w': (
        'vllm_model.language_model.model.layers.*.post_attention_layernorm.weight',
        (None,),
    ),
    'layers.*.attn.qkv_proj.w': (
        'vllm_model.language_model.model.layers.*.self_attn.qkv_proj.weight',
        (None, 'model'),
    ),
    'layers.*.attn.o_proj.w': (
        'vllm_model.language_model.model.layers.*.self_attn.o_proj.weight',
        ('model', None),
    ),
    'layers.*.attn.q_norm.w': (
        'vllm_model.language_model.model.layers.*.self_attn.q_norm.weight',
        (None,),
    ),
    'layers.*.attn.k_norm.w': (
        'vllm_model.language_model.model.layers.*.self_attn.k_norm.weight',
        (None,),
    ),
    'layers.*.mlp.gate_up_proj.kernel': (
        'vllm_model.language_model.model.layers.*.mlp.gate_up_proj.weight',
        (None, 'model'),
    ),
    'layers.*.mlp.down_proj.kernel': (
        'vllm_model.language_model.model.layers.*.mlp.down_proj.weight',
        ('model', None),
    ),
}


def _unwrap_array(param: Any) -> jax.Array:
  return param.get_value() if isinstance(param, nnx.Variable) else param


def _wrap_like(template: Any, val: jax.Array) -> Any:
  return type(template)(val) if isinstance(template, nnx.Variable) else val


def _align_operand_shardings(arrays: list[jax.Array]) -> list[jax.Array]:
  """Aligns operand shardings for `axis=-1` projection concatenation."""
  named = [
      arr.sharding
      for arr in arrays
      if isinstance(arr.sharding, jax.sharding.NamedSharding)
  ]
  if not named:
    return arrays
  ref_shd = named[0]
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


def preprocess_multimodal_src_state(
    src_state: nnx.State, tp_size: int = 1
) -> nnx.State:
  """Fuses Tunix Qwen3-VL LLM projections for vLLM `VllmModelWrapper`."""
  if tp_size != 1:
    raise NotImplementedError(
        'Qwen3-VL vLLM multimodal weight sync currently supports'
        f' tensor_parallel_size=1 only; got tp_size={tp_size}.'
    )
  new_flat_state: list[tuple[tuple[str | int, ...], Any]] = []
  qkv_groups: dict[tuple[str | int, ...], dict[str, Any]] = (
      collections.defaultdict(dict)
  )
  mlp_groups: dict[tuple[str | int, ...], dict[str, Any]] = (
      collections.defaultdict(dict)
  )
  for keys, param in nnx.to_flat_state(src_state):
    src_key = '.'.join(str(k) for k in keys)
    if keys and str(keys[0]) == 'vision_encoder':
      continue
    if src_key.endswith('.attn.q_proj.w'):
      qkv_groups[keys[:-3]]['q'] = param
    elif src_key.endswith('.attn.k_proj.w'):
      qkv_groups[keys[:-3]]['k'] = param
    elif src_key.endswith('.attn.v_proj.w'):
      qkv_groups[keys[:-3]]['v'] = param
    elif src_key.endswith('.attn.o_proj.w'):
      arr = _unwrap_array(param)
      new_flat_state.append(
          (keys, _wrap_like(param, arr.reshape(-1, arr.shape[-1])))
      )
    elif src_key.endswith('.mlp.gate_proj.kernel'):
      mlp_groups[keys[:-3]]['gate'] = param
    elif src_key.endswith('.mlp.up_proj.kernel'):
      mlp_groups[keys[:-3]]['up'] = param
    else:
      new_flat_state.append((keys, param))

  for layer_prefix, parts in qkv_groups.items():
    q = _unwrap_array(parts['q'])
    k = _unwrap_array(parts['k'])
    v = _unwrap_array(parts['v'])
    fused = jnp.concatenate(
        _align_operand_shardings([
            q.reshape(q.shape[0], -1),
            k.reshape(k.shape[0], -1),
            v.reshape(v.shape[0], -1),
        ]),
        axis=-1,
    )
    new_flat_state.append(
        (layer_prefix + ('attn', 'qkv_proj', 'w'), _wrap_like(parts['q'], fused))
    )

  for layer_prefix, parts in mlp_groups.items():
    g = _unwrap_array(parts['gate'])
    u = _unwrap_array(parts['up'])
    fused = jnp.concatenate(_align_operand_shardings([g, u]), axis=-1)
    new_flat_state.append((
        layer_prefix + ('mlp', 'gate_up_proj', 'kernel'),
        _wrap_like(parts['gate'], fused),
    ))

  return nnx.from_flat_state(new_flat_state)


VLLM_JAX_MULTIMODAL_MAPPING: Dict[str, Any] = {
    'to_hf_mappings': MULTIMODAL_TO_HF_MAPPINGS,
    'lora_to_hf_mappings': {},
    'to_hf_transpose_keys': {'lm_head.w': (1, 0)},
    'to_hf_hook_fns': None,
    'preprocess_src_state': preprocess_multimodal_src_state,
}

__all__ = [
    'MULTIMODAL_TO_HF_MAPPINGS',
    'VLLM_JAX_MAPPING',
    'VLLM_JAX_MULTIMODAL_MAPPING',
    'preprocess_multimodal_src_state',
]
