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

"""Unit tests for Qwen3 `HF -> vLLM-JAX` manifest config contracts."""

from __future__ import annotations

import types

from absl.testing import absltest
from tunix.models.qwen3 import model as qwen3_model
from tunix.weights.vllm_jax import qwen3


def _hf_config(**overrides) -> types.SimpleNamespace:
  defaults = dict(
      vocab_size=1003,
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=2,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=32,
      tie_word_embeddings=True,
      attention_bias=False,
  )
  defaults.update(overrides)
  return types.SimpleNamespace(**defaults)


class Qwen3VllmJaxManifestTest(absltest.TestCase):

  def test_from_hf_config(self):
    self.assertEqual(
        qwen3.Qwen3ManifestConfig.from_hf_config(_hf_config()),
        qwen3.Qwen3ManifestConfig(
            vocab_size=1003,
            hidden_size=64,
            intermediate_size=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            tie_word_embeddings=True,
        ),
    )

    derived = qwen3.Qwen3ManifestConfig.from_hf_config(
        _hf_config(num_key_value_heads=None, head_dim=None),
        vocab_size=2048,
    )
    self.assertEqual(derived.vocab_size, 2048)
    self.assertEqual(derived.num_kv_heads, 4)
    self.assertEqual(derived.head_dim, 16)

  def test_from_tunix_config(self):
    tunix_cfg = qwen3_model.ModelConfig(
        num_layers=2,
        vocab_size=1003,
        embed_dim=64,
        hidden_dim=128,
        num_heads=4,
        head_dim=32,
        num_kv_heads=2,
        rope_theta=10000,
        norm_eps=1e-6,
        use_tied_embedding=True,
    )
    self.assertEqual(
        qwen3.Qwen3ManifestConfig.from_tunix_config(tunix_cfg),
        qwen3.Qwen3ManifestConfig(
            vocab_size=1003,
            hidden_size=64,
            intermediate_size=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            tie_word_embeddings=True,
        ),
    )

  def test_invalid_configs_raise(self):
    with self.assertRaisesRegex(ValueError, "Qwen3 MoE"):
      qwen3.Qwen3ManifestConfig.from_hf_config(_hf_config(num_experts=8))

    with self.assertRaisesRegex(ValueError, "attention_bias=True"):
      qwen3.Qwen3ManifestConfig.from_hf_config(_hf_config(attention_bias=True))

    with self.assertRaisesRegex(ValueError, "divisible"):
      qwen3.Qwen3ManifestConfig.from_hf_config(
          _hf_config(num_attention_heads=6, head_dim=None)
      )

    with self.assertRaisesRegex(ValueError, "hidden_size"):
      qwen3.Qwen3ManifestConfig.from_hf_config(_hf_config(hidden_size=0))


if __name__ == "__main__":
  absltest.main()
