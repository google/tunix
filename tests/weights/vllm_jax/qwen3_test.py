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

import dataclasses
import json
import types

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.models import hf_mapping
from tunix.models.qwen3 import model as qwen3_model
from tunix.models.qwen3 import params as qwen3_params
from tunix.weights.vllm_jax import qwen3


@dataclasses.dataclass
class _FakeQwen3Config:
  vocab_size: int
  hidden_size: int
  intermediate_size: int
  num_hidden_layers: int
  num_attention_heads: int
  num_key_value_heads: int | None
  head_dim: int | None
  tie_word_embeddings: bool
  attention_bias: bool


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
    *,
    include_lm_head: bool = True,
) -> dict[str, jnp.ndarray]:
  rng = np.random.default_rng(0)
  hidden_size = config.hidden_size
  intermediate_size = config.intermediate_size
  num_heads = config.num_heads
  num_kv_heads = config.num_kv_heads
  head_dim = config.head_dim

  def _make_array(shape: tuple[int, ...]) -> jnp.ndarray:
    return jnp.asarray(rng.standard_normal(shape, dtype=np.float32))

  weights: dict[str, jnp.ndarray] = {
      "model.embed_tokens.weight": _make_array(
          (config.vocab_size, hidden_size)
      ),
      "model.norm.weight": _make_array((hidden_size,)),
  }
  for layer_idx in range(config.num_layers):
    layer_prefix = f"model.layers.{layer_idx}"
    weights.update({
        f"{layer_prefix}.input_layernorm.weight": _make_array((hidden_size,)),
        f"{layer_prefix}.post_attention_layernorm.weight": _make_array(
            (hidden_size,)
        ),
        f"{layer_prefix}.self_attn.q_norm.weight": _make_array((head_dim,)),
        f"{layer_prefix}.self_attn.k_norm.weight": _make_array((head_dim,)),
        f"{layer_prefix}.self_attn.q_proj.weight": _make_array(
            (num_heads * head_dim, hidden_size)
        ),
        f"{layer_prefix}.self_attn.k_proj.weight": _make_array(
            (num_kv_heads * head_dim, hidden_size)
        ),
        f"{layer_prefix}.self_attn.v_proj.weight": _make_array(
            (num_kv_heads * head_dim, hidden_size)
        ),
        f"{layer_prefix}.self_attn.o_proj.weight": _make_array(
            (hidden_size, num_heads * head_dim)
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
  if include_lm_head:
    weights["lm_head.weight"] = _make_array((config.vocab_size, hidden_size))
  return weights


class Qwen3VllmJaxManifestTest(parameterized.TestCase):

  def test_protocol_compliance(self):
    config = _FakeQwen3Config(
        vocab_size=1003,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
        attention_bias=False,
    )
    self.assertIsInstance(config, qwen3.Qwen3HfConfig)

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

    coerced_true = qwen3.Qwen3ManifestConfig.from_hf_config(
        _default_hf_config(tie_word_embeddings=1)
    )
    self.assertIs(coerced_true.tie_word_embeddings, True)
    coerced_false = qwen3.Qwen3ManifestConfig.from_hf_config(
        _default_hf_config(tie_word_embeddings=0)
    )
    self.assertIs(coerced_false.tie_word_embeddings, False)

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
          testcase_name="padded_vocab_padded_head_kv_repeat_tied",
          vocab_size=1003,
          tp_size=4,
          head_sharding_size=None,
          head_dim=32,
          expected_padded_vocab_size=1004,
          expected_padded_head_dim=128,
          num_heads=4,
          num_kv_heads=2,
          expected_q_head_repeat_factor=1,
          expected_kv_head_repeat_factor=2,
          tie_word_embeddings=True,
          include_lm_head=True,
      ),
      dict(
          testcase_name="head_dim_64_no_pad_untied",
          vocab_size=1024,
          tp_size=2,
          head_sharding_size=None,
          head_dim=64,
          expected_padded_vocab_size=1024,
          expected_padded_head_dim=64,
          num_heads=4,
          num_kv_heads=2,
          expected_q_head_repeat_factor=1,
          expected_kv_head_repeat_factor=1,
          tie_word_embeddings=False,
          include_lm_head=True,
      ),
      dict(
          testcase_name="rep_q_and_rep_kv_both_gt_one",
          vocab_size=1000,
          tp_size=1,
          head_sharding_size=4,
          head_dim=64,
          expected_padded_vocab_size=1000,
          expected_padded_head_dim=64,
          num_heads=2,
          num_kv_heads=1,
          expected_q_head_repeat_factor=2,
          expected_kv_head_repeat_factor=4,
          tie_word_embeddings=False,
          include_lm_head=True,
      ),
      dict(
          testcase_name="tied_without_lm_head_in_src",
          vocab_size=1000,
          tp_size=1,
          head_sharding_size=None,
          head_dim=128,
          expected_padded_vocab_size=1000,
          expected_padded_head_dim=128,
          num_heads=2,
          num_kv_heads=1,
          expected_q_head_repeat_factor=1,
          expected_kv_head_repeat_factor=1,
          tie_word_embeddings=True,
          include_lm_head=False,
      ),
      dict(
          testcase_name="derived_head_dim_from_hidden_size",
          vocab_size=1024,
          tp_size=2,
          head_sharding_size=None,
          head_dim=None,
          expected_padded_vocab_size=1024,
          expected_padded_head_dim=128,
          num_heads=2,
          num_kv_heads=None,
          expected_q_head_repeat_factor=1,
          expected_kv_head_repeat_factor=1,
          tie_word_embeddings=True,
          include_lm_head=True,
      ),
  )
  def test_round_trip_invertibility_and_shapes(
      self,
      vocab_size: int,
      tp_size: int,
      head_sharding_size: int | None,
      head_dim: int | None,
      expected_padded_vocab_size: int,
      expected_padded_head_dim: int,
      num_heads: int,
      num_kv_heads: int | None,
      expected_q_head_repeat_factor: int,
      expected_kv_head_repeat_factor: int,
      tie_word_embeddings: bool,
      include_lm_head: bool,
  ):
    hidden_size = 64
    intermediate_size = 96
    effective_num_kv_heads = (
        num_heads if num_kv_heads is None else num_kv_heads
    )
    hf_config = _FakeQwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=False,
    )
    config = qwen3.Qwen3ManifestConfig.from_hf_config(hf_config)
    manifest = qwen3.build_manifest(
        config, tp_size=tp_size, head_sharding_size=head_sharding_size
    )
    manifest_json = json.dumps(manifest)
    self.assertEqual(manifest["model_type"], "qwen3")

    if tie_word_embeddings:
      self.assertEqual(manifest["dropped_keys"], ["lm_head.weight"])
    else:
      self.assertEqual(manifest["dropped_keys"], [])

    hf_weights = _make_hf_weights(config, include_lm_head=include_lm_head)
    vllm_weights = hf_mapping.from_hf(manifest_json, hf_weights)

    self.assertEqual(
        vllm_weights["model.embed_tokens.weight"].shape,
        (expected_padded_vocab_size, hidden_size),
    )
    self.assertEqual(vllm_weights["model.norm.weight"].shape, (hidden_size,))
    self.assertEqual(
        vllm_weights["model.layers.0.input_layernorm.weight"].shape,
        (hidden_size,),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.post_attention_layernorm.weight"].shape,
        (hidden_size,),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.q_norm.weight"].shape,
        (expected_padded_head_dim,),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.k_norm.weight"].shape,
        (expected_padded_head_dim,),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.q_proj.weight"].shape,
        (
            hidden_size,
            num_heads * expected_q_head_repeat_factor,
            expected_padded_head_dim,
        ),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.k_proj.weight"].shape,
        (
            hidden_size,
            effective_num_kv_heads * expected_kv_head_repeat_factor,
            expected_padded_head_dim,
        ),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.v_proj.weight"].shape,
        (
            hidden_size,
            effective_num_kv_heads * expected_kv_head_repeat_factor,
            expected_padded_head_dim,
        ),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.self_attn.o_proj.weight"].shape,
        (
            num_heads * expected_q_head_repeat_factor,
            expected_padded_head_dim,
            hidden_size,
        ),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.mlp.gate_proj.weight"].shape,
        (hidden_size, intermediate_size),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.mlp.up_proj.weight"].shape,
        (hidden_size, intermediate_size),
    )
    self.assertEqual(
        vllm_weights["model.layers.0.mlp.down_proj.weight"].shape,
        (intermediate_size, hidden_size),
    )

    # Verify right-padding places source values first and zeros in the tail.
    np.testing.assert_array_equal(
        vllm_weights["model.embed_tokens.weight"][:vocab_size],
        hf_weights["model.embed_tokens.weight"],
    )
    if expected_padded_vocab_size > vocab_size:
      np.testing.assert_array_equal(
          vllm_weights["model.embed_tokens.weight"][vocab_size:], 0
      )
    np.testing.assert_array_equal(
        vllm_weights["model.layers.0.self_attn.q_norm.weight"][
            : config.head_dim
        ],
        hf_weights["model.layers.0.self_attn.q_norm.weight"],
    )
    if expected_padded_head_dim > config.head_dim:
      np.testing.assert_array_equal(
          vllm_weights["model.layers.0.self_attn.q_norm.weight"][
              config.head_dim :
          ],
          0,
      )

    rules_by_target = {
        rule["target_keys"][0]: rule for rule in manifest["rules"]
    }
    expected_sharding = {
        "model.embed_tokens.weight": ["model", None],
        "model.norm.weight": [None],
        "model.layers.0.input_layernorm.weight": [None],
        "model.layers.0.post_attention_layernorm.weight": [None],
        "model.layers.0.self_attn.q_norm.weight": [None],
        "model.layers.0.self_attn.k_norm.weight": [None],
        "model.layers.0.self_attn.q_proj.weight": [None, "model", None],
        "model.layers.0.self_attn.k_proj.weight": [None, "model", None],
        "model.layers.0.self_attn.v_proj.weight": [None, "model", None],
        "model.layers.0.self_attn.o_proj.weight": ["model", None, None],
        "model.layers.0.mlp.gate_proj.weight": [None, "model"],
        "model.layers.0.mlp.up_proj.weight": [None, "model"],
        "model.layers.0.mlp.down_proj.weight": ["model", None],
    }
    for target, sharding in expected_sharding.items():
      self.assertEqual(rules_by_target[target]["sharding"], sharding, target)

    if expected_padded_vocab_size == vocab_size:
      self.assertEmpty(rules_by_target["model.embed_tokens.weight"]["ops"])

    if expected_q_head_repeat_factor > 1:
      self.assertEqual(
          rules_by_target["model.layers.0.self_attn.o_proj.weight"]["ops"][-1],
          {"scale": {"factor": 1.0 / expected_q_head_repeat_factor}},
      )
    else:
      self.assertEqual(
          rules_by_target["model.layers.0.self_attn.o_proj.weight"]["ops"][-1],
          {"transpose": {"axes": [1, 2, 0]}},
      )

    if tie_word_embeddings:
      self.assertNotIn("lm_head.weight", vllm_weights)
    else:
      self.assertEqual(
          vllm_weights["lm_head.weight"].shape,
          (hidden_size, expected_padded_vocab_size),
      )
      self.assertEqual(
          rules_by_target["lm_head.weight"]["sharding"], [None, None]
      )

    inv_manifest = hf_mapping.invert_manifest(manifest)
    recovered = hf_mapping.to_hf(json.dumps(inv_manifest), vllm_weights)
    expected_keys = set(hf_weights.keys()) - set(manifest["dropped_keys"])
    self.assertEqual(set(recovered.keys()), expected_keys)
    for key in expected_keys:
      np.testing.assert_allclose(recovered[key], hf_weights[key])

  def test_identity_pad_and_repeat_steps_are_stripped(self):
    config = qwen3.Qwen3ManifestConfig.from_hf_config(
        _FakeQwen3Config(
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            tie_word_embeddings=False,
            attention_bias=False,
        )
    )
    manifest = qwen3.build_manifest(config, tp_size=2)
    rules_by_target = {
        rule["target_keys"][0]: rule for rule in manifest["rules"]
    }
    self.assertEmpty(rules_by_target["model.embed_tokens.weight"]["ops"])
    self.assertEmpty(
        rules_by_target["model.layers.0.self_attn.q_norm.weight"]["ops"]
    )
    self.assertEqual(
        rules_by_target["model.layers.0.self_attn.q_proj.weight"]["ops"],
        [
            {"reshape": {"src_shape": [256, 128], "dst_shape": [4, 64, 128]}},
            {"transpose": {"axes": [2, 0, 1]}},
        ],
    )
    self.assertEqual(
        rules_by_target["lm_head.weight"]["ops"],
        [{"transpose": {"axes": [1, 0]}}],
    )

  def test_o_proj_head_replication_scales_and_preserves_attention_output(self):
    hidden_size = 64
    num_heads = 2
    head_dim = 64
    head_sharding_size = 4
    config = qwen3.Qwen3ManifestConfig.from_hf_config(
        _FakeQwen3Config(
            vocab_size=128,
            hidden_size=hidden_size,
            intermediate_size=96,
            num_hidden_layers=1,
            num_attention_heads=num_heads,
            num_key_value_heads=1,
            head_dim=head_dim,
            tie_word_embeddings=True,
            attention_bias=False,
        )
    )
    manifest = qwen3.build_manifest(
        config, tp_size=1, head_sharding_size=head_sharding_size
    )
    rules_by_target = {
        rule["target_keys"][0]: rule for rule in manifest["rules"]
    }
    self.assertEqual(
        rules_by_target["model.layers.0.self_attn.o_proj.weight"]["ops"][-1],
        {"scale": {"factor": 0.5}},
    )

    hf_weights = _make_hf_weights(config, include_lm_head=False)
    vllm_weights = hf_mapping.from_hf(json.dumps(manifest), hf_weights)

    rng = np.random.default_rng(7)
    queries = jnp.asarray(
        rng.standard_normal((3, num_heads, head_dim), dtype=np.float32)
    )
    o_proj = (
        hf_weights["model.layers.0.self_attn.o_proj.weight"]
        .reshape(hidden_size, num_heads, head_dim)
        .transpose(1, 2, 0)
    )
    repeated_queries = jnp.repeat(queries, 2, axis=1)
    repeated_o_proj = vllm_weights["model.layers.0.self_attn.o_proj.weight"]
    np.testing.assert_allclose(
        np.asarray(
            jnp.einsum(
                "tnh,nhd->td",
                repeated_queries,
                repeated_o_proj,
                precision=jax.lax.Precision.HIGHEST,
            )
        ),
        np.asarray(
            jnp.einsum(
                "tnh,nhd->td",
                queries,
                o_proj,
                precision=jax.lax.Precision.HIGHEST,
            )
        ),
        rtol=1e-5,
        atol=1e-5,
    )

    inv_manifest = hf_mapping.invert_manifest(manifest)
    recovered = hf_mapping.to_hf(json.dumps(inv_manifest), vllm_weights)
    np.testing.assert_allclose(
        recovered["model.layers.0.self_attn.o_proj.weight"],
        hf_weights["model.layers.0.self_attn.o_proj.weight"],
        rtol=1e-5,
        atol=1e-5,
    )

  def test_ndh_and_materialized_tied_lm_head(self):
    # Use non-square q_proj dimensions (num_heads * head_dim = 32 != embed_dim
    # = 48) so swapping src_shape axes in the NDH template fails.
    tunix_config = qwen3_model.ModelConfig(
        num_layers=1,
        vocab_size=1003,
        embed_dim=48,
        hidden_dim=64,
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
    manifest_config = qwen3.Qwen3ManifestConfig.from_tunix_config(tunix_config)
    ndh_manifest = qwen3.build_manifest(
        manifest_config,
        tp_size=4,
        head_sharding_size=4,
        q_proj_as_ndh=True,
        materialize_tied_lm_head=True,
    )
    dnh_manifest = qwen3.build_manifest(
        manifest_config,
        tp_size=4,
        head_sharding_size=4,
        q_proj_as_ndh=False,
    )
    self.assertEqual(ndh_manifest["dropped_keys"], [])
    rules_by_target = {
        rule["target_keys"][0]: rule for rule in ndh_manifest["rules"]
    }
    self.assertEqual(
        rules_by_target["model.layers.0.self_attn.q_proj.weight"]["sharding"],
        ["model", None, None],
    )
    self.assertEqual(
        rules_by_target["lm_head.weight"]["sharding"], [None, None]
    )
    ndh_weights = hf_mapping.apply_host_manifest(
        ndh_manifest, hf_weights, drop_tied_targets=False
    )
    dnh_weights = hf_mapping.apply_host_manifest(
        dnh_manifest, hf_weights, drop_tied_targets=False
    )
    self.assertEqual(
        ndh_weights["model.layers.0.self_attn.q_proj.weight"].shape,
        (4, 48, 128),
    )
    np.testing.assert_array_equal(
        ndh_weights["model.layers.0.self_attn.q_proj.weight"],
        np.transpose(
            dnh_weights["model.layers.0.self_attn.q_proj.weight"], (1, 0, 2)
        ),
    )
    np.testing.assert_array_equal(
        ndh_weights["lm_head.weight"],
        ndh_weights["model.embed_tokens.weight"].T,
    )

    ndh_invertible_manifest = qwen3.build_manifest(
        manifest_config,
        tp_size=4,
        head_sharding_size=4,
        q_proj_as_ndh=True,
        materialize_tied_lm_head=False,
    )
    ndh_vllm_weights = hf_mapping.from_hf(
        json.dumps(ndh_invertible_manifest),
        {key: jnp.asarray(value) for key, value in hf_weights.items()},
    )
    recovered = hf_mapping.to_hf(
        json.dumps(hf_mapping.invert_manifest(ndh_invertible_manifest)),
        ndh_vllm_weights,
    )
    np.testing.assert_allclose(
        recovered["model.layers.0.self_attn.q_proj.weight"],
        hf_weights["model.layers.0.self_attn.q_proj.weight"],
    )

  def test_indivisible_heads_and_invalid_args_raise(self):
    config = qwen3.Qwen3ManifestConfig(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        num_layers=1,
        num_heads=6,
        num_kv_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    with self.assertRaisesRegex(ValueError, "divisible"):
      qwen3.build_manifest(config, tp_size=4)
    with self.assertRaisesRegex(ValueError, "divisible"):
      qwen3.build_manifest(config, tp_size=1, head_sharding_size=3)
    with self.assertRaisesRegex(ValueError, "divisible"):
      qwen3.build_manifest(config, tp_size=1, head_sharding_size=9)
    with self.assertRaisesRegex(ValueError, "tp_size"):
      qwen3.build_manifest(config, tp_size=0)
    with self.assertRaisesRegex(ValueError, "tp_size"):
      qwen3.build_manifest(config, tp_size=True)
    with self.assertRaisesRegex(ValueError, "head_sharding_size"):
      qwen3.build_manifest(config, tp_size=2, head_sharding_size=-1)
    with self.assertRaisesRegex(ValueError, "tie_word_embeddings=True"):
      qwen3.build_manifest(
          dataclasses.replace(config, tie_word_embeddings=False),
          materialize_tied_lm_head=True,
      )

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

  def test_qwen3_hf_config_protocol_is_covariant_for_non_optional_fields(self):
    @dataclasses.dataclass
    class _ConcreteQwen3Config:
      vocab_size: int = 1024
      hidden_size: int = 128
      intermediate_size: int = 256
      num_hidden_layers: int = 1
      num_attention_heads: int = 2
      num_key_value_heads: int = 2
      head_dim: int = 64
      tie_word_embeddings: bool = True
      attention_bias: bool = False

    concrete_config = _ConcreteQwen3Config()
    protocol_config: qwen3.Qwen3HfConfig = concrete_config
    self.assertIsInstance(concrete_config, qwen3.Qwen3HfConfig)
    manifest = qwen3.build_manifest(
        qwen3.Qwen3ManifestConfig.from_hf_config(protocol_config), tp_size=2
    )
    self.assertEqual(manifest["model_type"], "qwen3")


if __name__ == "__main__":
  absltest.main()
