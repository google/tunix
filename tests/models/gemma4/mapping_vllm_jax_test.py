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

"""Tests for the Gemma 4 to vLLM weight preprocessing."""

from absl.testing import absltest
from flax import nnx
import jax.numpy as jnp
import numpy as np
from tunix.models.gemma4 import mapping_vllm_jax


def _shapes(state: nnx.State) -> dict[str, tuple[int, ...]]:
  return {
      '.'.join(map(str, path)): tuple(v.value.shape)
      for path, v in state.flat_state()
  }


class PreprocessSrcStateTest(absltest.TestCase):

  def test_splits_kv_and_fuses_gate_up(self):
    kv = jnp.stack([jnp.zeros((1, 8, 4)), jnp.ones((1, 8, 4))])
    state = nnx.State.from_flat_path([
        (('layers', 0, 'attn', 'kv_einsum', 'w'), nnx.Param(kv)),
        (
            ('layers', 0, 'mlp', 'gate_proj', 'kernel'),
            nnx.Param(jnp.zeros((8, 6))),
        ),
        (
            ('layers', 0, 'mlp', 'up_proj', 'kernel'),
            nnx.Param(jnp.ones((8, 6))),
        ),
    ])
    out = mapping_vllm_jax.preprocess_src_state(state)
    self.assertEqual(
        _shapes(out),
        {
            'layers.0.attn.k_einsum.w': (1, 8, 4),
            'layers.0.attn.v_einsum.w': (1, 8, 4),
            'layers.0.mlp.gate_up_proj.kernel': (8, 12),
        },
    )
    flat = dict(out.flat_state())
    np.testing.assert_array_equal(
        flat[('layers', 0, 'attn', 'v_einsum', 'w')].value, kv[1]
    )

  def test_full_state_with_lora_leaves_raises(self):
    # The full state of a LoRA model (initial load, peft_trainer_v2 sync):
    # adapters must not be dropped silently, and the LoRA B tensor must not be
    # split as if it were the stacked k/v weight.
    state = nnx.State.from_flat_path([
        (
            ('layers', 0, 'attn', 'kv_einsum', 'w'),
            nnx.Param(jnp.ones((2, 1, 8, 4))),
        ),
        (
            ('layers', 0, 'attn', 'kv_einsum', 'w_lora_b'),
            nnx.LoRAParam(jnp.zeros((16, 2, 1, 4))),
        ),
        (
            ('layers', 0, 'mlp', 'gate_proj', 'kernel'),
            nnx.Param(jnp.ones((8, 6))),
        ),
        (
            ('layers', 0, 'mlp', 'up_proj', 'kernel'),
            nnx.Param(jnp.ones((8, 6))),
        ),
    ])
    with self.assertRaisesRegex(
        NotImplementedError, 'no vLLM LoRA mapping.*#2883'
    ):
      mapping_vllm_jax.preprocess_src_state(state)

  def test_lora_only_update_raises(self):
    state = nnx.State.from_flat_path([
        (
            ('layers', 0, 'attn', 'kv_einsum', 'w_lora_a'),
            nnx.LoRAParam(jnp.zeros((8, 16))),
        ),
        (
            ('layers', 0, 'mlp', 'gate_proj', 'kernel_lora_b'),
            nnx.LoRAParam(jnp.zeros((16, 6))),
        ),
    ])
    with self.assertRaisesRegex(NotImplementedError, 'LoRA.*#2883'):
      mapping_vllm_jax.preprocess_src_state(state)

  def test_lora_named_raw_arrays_are_detected(self):
    state = nnx.State.from_flat_path([
        (('layers', 0, 'attn', 'q_einsum', 'w_lora_a'), jnp.zeros((8, 16))),
    ])
    with self.assertRaises(NotImplementedError):
      mapping_vllm_jax.preprocess_src_state(state)

  def test_leaves_containing_the_names_pass_through(self):
    # A substring test would split `w_scale` as k/v and treat
    # `kernel_scale` as the gate kernel.
    state = nnx.State.from_flat_path([
        (
            ('layers', 0, 'attn', 'kv_einsum', 'w_scale'),
            nnx.Param(jnp.ones((2, 4))),
        ),
        (
            ('layers', 0, 'mlp', 'gate_proj', 'kernel_scale'),
            nnx.Param(jnp.ones((6,))),
        ),
        (
            ('layers', 0, 'mlp', 'gate_proj', 'kernel'),
            nnx.Param(jnp.zeros((8, 6))),
        ),
        (
            ('layers', 0, 'mlp', 'up_proj', 'kernel'),
            nnx.Param(jnp.ones((8, 6))),
        ),
    ])
    out = mapping_vllm_jax.preprocess_src_state(state)
    self.assertEqual(
        _shapes(out),
        {
            'layers.0.attn.kv_einsum.w_scale': (2, 4),
            'layers.0.mlp.gate_proj.kernel_scale': (6,),
            'layers.0.mlp.gate_up_proj.kernel': (8, 12),
        },
    )

  def test_prefixed_paths(self):
    kv = jnp.stack([jnp.zeros((1, 8, 4)), jnp.ones((1, 8, 4))])
    prefix = ('model', 'decoder', 'layers', 3)
    state = nnx.State.from_flat_path([
        (prefix + ('attn', 'kv_einsum', 'w'), nnx.Param(kv)),
        (prefix + ('mlp', 'gate_proj', 'kernel'), nnx.Param(jnp.zeros((8, 6)))),
        (prefix + ('mlp', 'up_proj', 'kernel'), nnx.Param(jnp.ones((8, 6)))),
    ])
    out = mapping_vllm_jax.preprocess_src_state(state)
    self.assertEqual(
        _shapes(out),
        {
            'model.decoder.layers.3.attn.k_einsum.w': (1, 8, 4),
            'model.decoder.layers.3.attn.v_einsum.w': (1, 8, 4),
            'model.decoder.layers.3.mlp.gate_up_proj.kernel': (8, 12),
        },
    )

  def test_gate_up_keyed_by_mlp_block_path(self):
    # Two layer stacks share index 0; keying by `keys[1]` would mix them up.
    state = nnx.State.from_flat_path([
        (('a', 0, 'mlp', 'gate_proj', 'kernel'), nnx.Param(jnp.zeros((8, 6)))),
        (('a', 0, 'mlp', 'up_proj', 'kernel'), nnx.Param(jnp.ones((8, 6)))),
        (('b', 0, 'mlp', 'gate_proj', 'kernel'), nnx.Param(jnp.zeros((8, 4)))),
        (('b', 0, 'mlp', 'up_proj', 'kernel'), nnx.Param(jnp.ones((8, 4)))),
    ])
    out = mapping_vllm_jax.preprocess_src_state(state)
    self.assertEqual(
        _shapes(out),
        {
            'a.0.mlp.gate_up_proj.kernel': (8, 12),
            'b.0.mlp.gate_up_proj.kernel': (8, 8),
        },
    )

  def test_up_without_gate_and_gate_without_up_pass_through(self):
    state = nnx.State.from_flat_path([
        (
            ('layers', 0, 'mlp', 'gate_proj', 'kernel'),
            nnx.Param(jnp.zeros((8, 6))),
        ),
        (
            ('layers', 1, 'mlp', 'up_proj', 'kernel'),
            nnx.Param(jnp.ones((8, 6))),
        ),
    ])
    out = mapping_vllm_jax.preprocess_src_state(state)
    self.assertEqual(
        _shapes(out),
        {
            'layers.0.mlp.gate_proj.kernel': (8, 6),
            'layers.1.mlp.up_proj.kernel': (8, 6),
        },
    )


if __name__ == '__main__':
  absltest.main()
