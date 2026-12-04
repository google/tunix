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

"""Unit tests for `vllm_from_hf_manifest`."""

from __future__ import annotations

from absl.testing import absltest
from flax import nnx
import numpy as np
from tunix.dist_rl.rollout import vllm_from_hf_manifest
from tunix.models import hf_mapping
from tunix.models.qwen3 import model as qwen3_model
from tunix.models.qwen3 import params as qwen3_params


def _make_vllm_jax_dst_shapes(
    cfg: qwen3_model.ModelConfig,
    *,
    include_tied_lm_head: bool = False,
    q_proj_ndh: bool = False,
    embed_leaf: str = "weight",
) -> dict[str, tuple[int, ...]]:
  """Builds live `vllm_jax` canonical target shapes for `cfg`."""
  d, n, k, h, v = (
      cfg.embed_dim,
      cfg.num_heads,
      cfg.num_kv_heads,
      cfg.head_dim,
      cfg.vocab_size,
  )
  shapes: dict[str, tuple[int, ...]] = {
      f"embed_tokens.{embed_leaf}": (v, d),
      "norm.weight": (d,),
  }
  if not cfg.use_tied_embedding or include_tied_lm_head:
    shapes["lm_head.weight"] = (d, v)
  q_shape = (n, d, h) if q_proj_ndh else (d, n, h)
  for i in range(cfg.num_layers):
    shapes[f"layers.{i}.input_layernorm.weight"] = (d,)
    shapes[f"layers.{i}.post_attention_layernorm.weight"] = (d,)
    shapes[f"layers.{i}.self_attn.q_norm.weight"] = (h,)
    shapes[f"layers.{i}.self_attn.k_norm.weight"] = (h,)
    shapes[f"layers.{i}.self_attn.q_proj.weight"] = q_shape
    shapes[f"layers.{i}.self_attn.k_proj.weight"] = (d, k, h)
    shapes[f"layers.{i}.self_attn.v_proj.weight"] = (d, k, h)
    shapes[f"layers.{i}.self_attn.o_proj.weight"] = (n, h, d)
    shapes[f"layers.{i}.mlp.gate_proj.weight"] = (d, cfg.hidden_dim)
    shapes[f"layers.{i}.mlp.up_proj.weight"] = (d, cfg.hidden_dim)
    shapes[f"layers.{i}.mlp.down_proj.weight"] = (cfg.hidden_dim, d)
  return shapes


class VllmFromHfManifestTest(absltest.TestCase):

  def test_qwen3_tied_untied_and_ndh(self):
    for label, tied, include_lm_head, q_ndh, embed_leaf in (
        ("tied_no_lm_head", True, False, False, "weight"),
        ("tied_materialized_lm_head", True, True, False, "embedding"),
        ("untied", False, False, False, "weight"),
        ("untied_ndh", False, False, True, "weight"),
    ):
      with self.subTest(case=label):
        cfg = qwen3_model.ModelConfig(
            num_layers=2,
            vocab_size=32,
            embed_dim=16,
            hidden_dim=24,
            num_heads=4,
            head_dim=4,
            num_kv_heads=2,
            rope_theta=10000,
            norm_eps=1e-6,
            use_tied_embedding=tied,
        )
        model = qwen3_model.Qwen3(cfg, rngs=nnx.Rngs(params=0))
        hf_weights = {
            k: np.asarray(v)
            for k, v in qwen3_params.export_to_hf_state_dict(model, cfg).items()
        }
        dst_shapes = _make_vllm_jax_dst_shapes(
            cfg,
            include_tied_lm_head=include_lm_head,
            q_proj_ndh=q_ndh,
            embed_leaf=embed_leaf,
        )
        manifest = vllm_from_hf_manifest.build_vllm_jax_from_hf_manifest(
            "qwen3", cfg, dst_shapes
        )
        vllm_weights = hf_mapping.apply_host_manifest(
            manifest, hf_weights, drop_tied_targets=False
        )
        self.assertEqual(set(vllm_weights), set(dst_shapes))
        for key, exp_shape in dst_shapes.items():
          self.assertEqual(vllm_weights[key].shape, exp_shape)
        embed_key = f"embed_tokens.{embed_leaf}"
        np.testing.assert_array_equal(
            vllm_weights[embed_key], hf_weights["model.embed_tokens.weight"]
        )
        if tied and include_lm_head:
          np.testing.assert_array_equal(
              vllm_weights["lm_head.weight"],
              vllm_weights[embed_key].T,
          )
        if q_ndh:
          expected_q = (
              hf_weights["model.layers.0.self_attn.q_proj.weight"]
              .reshape(cfg.num_heads, cfg.head_dim, cfg.embed_dim)
              .transpose(0, 2, 1)
          )
          np.testing.assert_array_equal(
              vllm_weights["layers.0.self_attn.q_proj.weight"], expected_q
          )

  def test_rejects_moe_uncovered_keys_and_unsupported_family(self):
    moe_cfg = qwen3_model.ModelConfig(
        num_layers=1,
        vocab_size=32,
        embed_dim=16,
        hidden_dim=24,
        num_heads=4,
        head_dim=4,
        num_kv_heads=2,
        rope_theta=10000,
        norm_eps=1e-6,
        num_experts=4,
        num_experts_per_tok=2,
    )
    with self.assertRaisesRegex(ValueError, "Qwen3 MoE"):
      vllm_from_hf_manifest.build_vllm_jax_from_hf_manifest("qwen3", moe_cfg)

    dense_cfg = qwen3_model.ModelConfig(
        num_layers=1,
        vocab_size=32,
        embed_dim=16,
        hidden_dim=24,
        num_heads=4,
        head_dim=4,
        num_kv_heads=2,
        rope_theta=10000,
        norm_eps=1e-6,
        use_tied_embedding=True,
    )
    bad_shapes = {
        **_make_vllm_jax_dst_shapes(dense_cfg),
        "unexpected.weight": (4, 4),
    }
    with self.assertRaisesRegex(ValueError, "have no HF source"):
      vllm_from_hf_manifest.build_vllm_jax_from_hf_manifest(
          "qwen3", dense_cfg, bad_shapes
      )

    with self.assertRaisesRegex(ValueError, "not supported for model family"):
      vllm_from_hf_manifest.resolve_vllm_jax_from_hf_manifest_builder("gemma3")


if __name__ == "__main__":
  absltest.main()
