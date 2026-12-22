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

"""Unit tests for Qwen3 declarative `HF -> vLLM-JAX` weight manifest builder."""

from __future__ import annotations

import json
import types

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax.numpy as jnp
import numpy as np
from tunix.models import hf_mapping
from tunix.models.qwen3 import model as qwen3_model
from tunix.models.qwen3 import params as qwen3_params
from tunix.weights.vllm_jax import qwen3


def _default_hf_config(**overrides) -> types.SimpleNamespace:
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


def _default_tunix_config(**overrides) -> qwen3_model.ModelConfig:
  defaults = dict(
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
  defaults.update(overrides)
  return qwen3_model.ModelConfig(**defaults)


def _make_hf_weights(
    config: qwen3.Qwen3ManifestConfig,
) -> dict[str, jnp.ndarray]:
  rng = np.random.default_rng(0)
  hidden_size = config.hidden_size
  intermediate_size = config.intermediate_size

  def _make_array(shape: tuple[int, ...]) -> jnp.ndarray:
    return jnp.asarray(rng.standard_normal(shape, dtype=np.float32))

  weights: dict[str, jnp.ndarray] = {
      "model.embed_tokens.weight": _make_array(
          (config.vocab_size, hidden_size)
      ),
      "model.norm.weight": _make_array((hidden_size,)),
      "lm_head.weight": _make_array((config.vocab_size, hidden_size)),
  }
  for layer_idx in range(config.num_layers):
    layer_prefix = f"model.layers.{layer_idx}"
    weights.update({
        f"{layer_prefix}.input_layernorm.weight": _make_array((hidden_size,)),
        f"{layer_prefix}.post_attention_layernorm.weight": _make_array(
            (hidden_size,)
        ),
        f"{layer_prefix}.self_attn.q_norm.weight": _make_array(
            (config.head_dim,)
        ),
        f"{layer_prefix}.self_attn.k_norm.weight": _make_array(
            (config.head_dim,)
        ),
        f"{layer_prefix}.self_attn.q_proj.weight": _make_array(
            (config.num_heads * config.head_dim, hidden_size)
        ),
        f"{layer_prefix}.self_attn.k_proj.weight": _make_array(
            (config.num_kv_heads * config.head_dim, hidden_size)
        ),
        f"{layer_prefix}.self_attn.v_proj.weight": _make_array(
            (config.num_kv_heads * config.head_dim, hidden_size)
        ),
        f"{layer_prefix}.self_attn.o_proj.weight": _make_array(
            (hidden_size, config.num_heads * config.head_dim)
        ),
        f"{layer_prefix}.mlp.gate_proj.weight": _make_array(
            (intermediate_size, hidden_size)
        ),
        f"{layer_prefix}.mlp.up_proj.weight": _make_array(
            (intermediate_size, hidden_size)
        ),
        f"{layer_prefix}.mlp.down_proj.weight": _make_array(
            (hidden_size, intermediate_size)
        ),
    })
  return weights


class Qwen3VllmJaxManifestTest(parameterized.TestCase):

  def test_from_hf_config(self):
    expected_tied = qwen3.Qwen3ManifestConfig(
        vocab_size=1003,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    default_config = qwen3.Qwen3ManifestConfig.from_hf_config(
        _default_hf_config()
    )
    self.assertEqual(default_config, expected_tied)

    # Dense variants with num_experts=0/None or attention_bias=None/False
    # normalize to identical, equally hashed configs.
    zero_experts = qwen3.Qwen3ManifestConfig.from_hf_config(
        _default_hf_config(num_experts=0, attention_bias=None)
    )
    self.assertEqual(zero_experts, default_config)
    self.assertEqual(hash(zero_experts), hash(default_config))

    untied = qwen3.Qwen3ManifestConfig.from_hf_config(
        _default_hf_config(tie_word_embeddings=False)
    )
    self.assertFalse(untied.tie_word_embeddings)

    derived = qwen3.Qwen3ManifestConfig.from_hf_config(
        _default_hf_config(num_key_value_heads=None, head_dim=None),
        vocab_size=2048,
    )
    self.assertEqual(derived.vocab_size, 2048)
    self.assertEqual(derived.num_kv_heads, 4)
    self.assertEqual(derived.head_dim, 16)

  def test_from_tunix_config(self):
    expected_tied = qwen3.Qwen3ManifestConfig(
        vocab_size=1003,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    default_config = qwen3.Qwen3ManifestConfig.from_tunix_config(
        _default_tunix_config()
    )
    self.assertEqual(default_config, expected_tied)

    zero_experts = qwen3.Qwen3ManifestConfig.from_tunix_config(
        _default_tunix_config(num_experts=0)
    )
    self.assertEqual(zero_experts, default_config)
    self.assertEqual(hash(zero_experts), hash(default_config))

    untied = qwen3.Qwen3ManifestConfig.from_tunix_config(
        _default_tunix_config(use_tied_embedding=False)
    )
    self.assertFalse(untied.tie_word_embeddings)

  @parameterized.named_parameters(
      dict(
          testcase_name="moe_num_experts",
          overrides=dict(num_experts=8),
          vocab_size_override=None,
          regex="Qwen3 MoE",
      ),
      dict(
          testcase_name="negative_num_experts",
          overrides=dict(num_experts=-1),
          vocab_size_override=None,
          regex="num_experts",
      ),
      dict(
          testcase_name="bool_num_experts",
          overrides=dict(num_experts=False),
          vocab_size_override=None,
          regex="num_experts",
      ),
      dict(
          testcase_name="float_num_experts",
          overrides=dict(num_experts=1.5),
          vocab_size_override=None,
          regex="num_experts",
      ),
      dict(
          testcase_name="attention_bias_true",
          overrides=dict(attention_bias=True),
          vocab_size_override=None,
          regex="attention_bias=True",
      ),
      dict(
          testcase_name="head_dim_indivisible",
          overrides=dict(
              num_attention_heads=6, num_key_value_heads=2, head_dim=None
          ),
          vocab_size_override=None,
          regex="divisible",
      ),
      dict(
          testcase_name="head_dim_none_zero_heads",
          overrides=dict(
              num_attention_heads=0, num_key_value_heads=2, head_dim=None
          ),
          vocab_size_override=None,
          regex="num_attention_heads",
      ),
      dict(
          testcase_name="head_dim_none_bool_hidden_size",
          overrides=dict(
              hidden_size=True, num_attention_heads=True, head_dim=None
          ),
          vocab_size_override=None,
          regex="hidden_size",
      ),
      dict(
          testcase_name="vocab_size_zero",
          overrides=dict(vocab_size=0),
          vocab_size_override=None,
          regex="vocab_size",
      ),
      dict(
          testcase_name="vocab_size_override_zero",
          overrides=dict(),
          vocab_size_override=0,
          regex="vocab_size",
      ),
      dict(
          testcase_name="vocab_size_override_bool",
          overrides=dict(),
          vocab_size_override=True,
          regex="vocab_size",
      ),
      dict(
          testcase_name="hidden_size_zero",
          overrides=dict(hidden_size=0),
          vocab_size_override=None,
          regex="hidden_size",
      ),
      dict(
          testcase_name="hidden_size_negative",
          overrides=dict(hidden_size=-4),
          vocab_size_override=None,
          regex="hidden_size",
      ),
      dict(
          testcase_name="hidden_size_bool",
          overrides=dict(hidden_size=True),
          vocab_size_override=None,
          regex="hidden_size",
      ),
      dict(
          testcase_name="hidden_size_float",
          overrides=dict(hidden_size=64.5),
          vocab_size_override=None,
          regex="hidden_size",
      ),
      dict(
          testcase_name="hidden_size_none",
          overrides=dict(hidden_size=None),
          vocab_size_override=None,
          regex="hidden_size",
      ),
      dict(
          testcase_name="intermediate_size_zero",
          overrides=dict(intermediate_size=0),
          vocab_size_override=None,
          regex="intermediate_size",
      ),
      dict(
          testcase_name="num_layers_zero",
          overrides=dict(num_hidden_layers=0),
          vocab_size_override=None,
          regex="num_layers",
      ),
      dict(
          testcase_name="num_heads_zero",
          overrides=dict(num_attention_heads=0),
          vocab_size_override=None,
          regex="num_heads",
      ),
      dict(
          testcase_name="num_kv_heads_zero",
          overrides=dict(num_key_value_heads=0),
          vocab_size_override=None,
          regex="num_kv_heads",
      ),
      dict(
          testcase_name="head_dim_zero",
          overrides=dict(head_dim=0),
          vocab_size_override=None,
          regex="head_dim",
      ),
      dict(
          testcase_name="indivisible_gqa_heads",
          overrides=dict(num_attention_heads=6, num_key_value_heads=4),
          vocab_size_override=None,
          regex="num_kv_heads",
      ),
  )
  def test_invalid_hf_configs_raise(
      self,
      overrides: dict[str, object],
      vocab_size_override: int | None,
      regex: str,
  ):
    with self.assertRaisesRegex(ValueError, regex):
      qwen3.Qwen3ManifestConfig.from_hf_config(
          _default_hf_config(**overrides),
          vocab_size=vocab_size_override,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="moe_num_experts",
          overrides=dict(num_experts=8),
          regex="Qwen3 MoE",
      ),
      dict(
          testcase_name="negative_num_experts",
          overrides=dict(num_experts=-1),
          regex="num_experts",
      ),
      dict(
          testcase_name="bool_num_experts",
          overrides=dict(num_experts=False),
          regex="num_experts",
      ),
      dict(
          testcase_name="indivisible_gqa_heads",
          overrides=dict(num_heads=6, num_kv_heads=4),
          regex="num_kv_heads",
      ),
  )
  def test_invalid_tunix_configs_raise(
      self,
      overrides: dict[str, object],
      regex: str,
  ):
    with self.assertRaisesRegex(ValueError, regex):
      qwen3.Qwen3ManifestConfig.from_tunix_config(
          _default_tunix_config(**overrides)
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="tied_padded_with_head_rep",
          vocab_size=1003,
          tp_size=2,
          head_sharding_size=4,
          num_heads=2,
          num_kv_heads=1,
          head_dim=32,
          tie_word_embeddings=True,
          expected_padded_vocab_size=1004,
          expected_padded_head_dim=128,
          expected_q_head_repeat_factor=2,
          expected_kv_head_repeat_factor=4,
      ),
      dict(
          testcase_name="untied_head_dim_64_no_pad",
          vocab_size=1024,
          tp_size=2,
          head_sharding_size=None,
          num_heads=4,
          num_kv_heads=2,
          head_dim=64,
          tie_word_embeddings=False,
          expected_padded_vocab_size=1024,
          expected_padded_head_dim=64,
          expected_q_head_repeat_factor=1,
          expected_kv_head_repeat_factor=1,
      ),
  )
  def test_round_trip_invertibility_and_shapes(
      self,
      vocab_size: int,
      tp_size: int,
      head_sharding_size: int | None,
      num_heads: int,
      num_kv_heads: int,
      head_dim: int,
      tie_word_embeddings: bool,
      expected_padded_vocab_size: int,
      expected_padded_head_dim: int,
      expected_q_head_repeat_factor: int,
      expected_kv_head_repeat_factor: int,
  ):
    config = qwen3.Qwen3ManifestConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tie_word_embeddings=tie_word_embeddings,
    )
    manifest = qwen3.build_manifest(
        config, tp_size=tp_size, head_sharding_size=head_sharding_size
    )
    manifest_json = json.dumps(manifest)
    rules_by_target = {
        rule["target_keys"][0]: rule for rule in manifest["rules"]
    }

    hf_weights = _make_hf_weights(config)
    vllm_weights = hf_mapping.from_hf(manifest_json, hf_weights)

    self.assertEqual(
        vllm_weights["model.embed_tokens.weight"].shape,
        (expected_padded_vocab_size, 64),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.q_proj.weight"].shape,
        (
            64,
            num_heads * expected_q_head_repeat_factor,
            expected_padded_head_dim,
        ),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.k_proj.weight"].shape,
        (
            64,
            num_kv_heads * expected_kv_head_repeat_factor,
            expected_padded_head_dim,
        ),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.o_proj.weight"].shape,
        (
            num_heads * expected_q_head_repeat_factor,
            expected_padded_head_dim,
            64,
        ),
    )

    if expected_q_head_repeat_factor > 1:
      self.assertEqual(
          rules_by_target["model.layers.0.self_attn.o_proj.weight"]["ops"][-1],
          {"scale": {"factor": 1.0 / expected_q_head_repeat_factor}},
      )
    else:
      self.assertEmpty(rules_by_target["model.embed_tokens.weight"]["ops"])
      self.assertEqual(
          rules_by_target["model.layers.0.self_attn.o_proj.weight"]["ops"][-1],
          {"transpose": {"axes": [1, 2, 0]}},
      )

    if tie_word_embeddings:
      self.assertEqual(manifest["dropped_keys"], ["lm_head.weight"])
      self.assertNotIn("lm_head.weight", vllm_weights)
    else:
      self.assertEqual(manifest["dropped_keys"], [])
      self.assertEqual(
          vllm_weights["lm_head.weight"].shape,
          (64, expected_padded_vocab_size),
      )

    inv_manifest = hf_mapping.invert_manifest(manifest)
    recovered = hf_mapping.to_hf(json.dumps(inv_manifest), vllm_weights)
    expected_keys = set(hf_weights.keys()) - set(manifest["dropped_keys"])
    self.assertEqual(set(recovered.keys()), expected_keys)
    for key in expected_keys:
      np.testing.assert_allclose(recovered[key], hf_weights[key])

  def test_ndh_and_materialized_tied_lm_head(self):
    tunix_config = qwen3_model.ModelConfig(
        num_layers=1,
        vocab_size=1003,
        embed_dim=32,
        hidden_dim=48,
        num_heads=2,
        head_dim=16,
        num_kv_heads=1,
        rope_theta=10000,
        norm_eps=1e-6,
        use_tied_embedding=True,
    )
    model = qwen3_model.Qwen3(tunix_config, rngs=nnx.Rngs(params=0))
    hf_weights = {
        key: np.asarray(value)
        for key, value in qwen3_params.export_to_hf_state_dict(
            model, tunix_config
        ).items()
    }
    manifest = qwen3.build_manifest(
        qwen3.Qwen3ManifestConfig.from_tunix_config(tunix_config),
        tp_size=4,
        head_sharding_size=4,
        q_proj_as_ndh=True,
        materialize_tied_lm_head=True,
    )
    rules_by_target = {
        rule["target_keys"][0]: rule for rule in manifest["rules"]
    }
    self.assertEqual(
        rules_by_target["model.layers.0.self_attn.q_proj.weight"]["sharding"],
        ["model", None, None],
    )
    vllm_weights = hf_mapping.apply_host_manifest(
        manifest, hf_weights, drop_tied_targets=False
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.q_proj.weight"].shape,
        (4, 32, 128),
    )
    np.testing.assert_array_equal(
        vllm_weights["lm_head.weight"],
        vllm_weights["model.embed_tokens.weight"].T,
    )

  def test_build_manifest_invalid_args_raise(self):
    config = qwen3.Qwen3ManifestConfig(
        vocab_size=1003,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=6,
        num_kv_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    with self.assertRaisesRegex(ValueError, "divisible"):
      qwen3.build_manifest(config, tp_size=4)
    with self.assertRaisesRegex(ValueError, "divisible"):
      qwen3.build_manifest(config, tp_size=1, head_sharding_size=9)
    with self.assertRaisesRegex(ValueError, "tp_size"):
      qwen3.build_manifest(config, tp_size=0)
    with self.assertRaisesRegex(ValueError, "head_sharding_size"):
      qwen3.build_manifest(config, tp_size=2, head_sharding_size=-1)


if __name__ == "__main__":
  absltest.main()
