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
"""Tests for axis-agnostic SSOT canonical Qwen3 layer primitives."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import qwen3_layers


def _bf16_bits(arr: jax.Array) -> np.ndarray:
  return np.asarray(arr.astype(jnp.bfloat16).view(jnp.uint16))


def _f32_bits(arr: jax.Array) -> np.ndarray:
  return np.asarray(arr.astype(jnp.float32).view(jnp.uint32))


class Qwen3LayersTest(absltest.TestCase):

  def _make_contract(self, *, d: int = 256, f: int = 512, v: int = 2048, tp: int = 1):
    return model_contracts.ModelContract(
        name=f"test_tp{tp}",
        tp_size=tp,
        hidden_size=d,
        intermediate_size=f,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=v,
        block_k=128,
    )

  def test_tunix_and_tpu_inference_axes_match_bitwise_tp2_dp2(self):
    """Tunix `('fsdp','tp')` and vLLM-TPU `('data','model')` agree bit-for-bit."""
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    tunix_mesh = Mesh(devices, ("fsdp", "tp"))
    vllm_mesh = Mesh(devices, ("data", "model"))

    tunix_axes = qwen3_layers.CanonicalAxisSpec.from_tunix_mesh(
        tunix_mesh, tp_axis="tp", data_axes=("fsdp",), ep_axes=("fsdp", "tp")
    )
    vllm_axes = qwen3_layers.CanonicalAxisSpec.from_tpu_inference_axes(
        vllm_mesh,
        tp_axes=("model",),
        data_axes=("data",),
        ep_axes=("data", "model"),
        vocab_axes=("model",),
    )

    m, d, f, qh, kh, hd, v = 8, 256, 512, 4, 2, 128, 2048
    contract = self._make_contract(d=d, f=f, v=v, tp=2)
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, 12)

    x = (jax.random.normal(keys[0], (m, d)) * 0.5).astype(jnp.bfloat16)
    in_norm_w = (1.0 + 0.1 * jax.random.normal(keys[1], (d,))).astype(jnp.bfloat16)
    wq = (jax.random.normal(keys[2], (d, qh, hd)) * 0.1).astype(jnp.bfloat16)
    wk = (jax.random.normal(keys[3], (d, kh, hd)) * 0.1).astype(jnp.bfloat16)
    wv = (jax.random.normal(keys[4], (d, kh, hd)) * 0.1).astype(jnp.bfloat16)
    q_norm_w = (1.0 + 0.1 * jax.random.normal(keys[5], (hd,))).astype(jnp.bfloat16)
    k_norm_w = (1.0 + 0.1 * jax.random.normal(keys[6], (hd,))).astype(jnp.bfloat16)
    wo = (jax.random.normal(keys[7], (qh, hd, d)) * 0.1).astype(jnp.bfloat16)
    post_norm_w = (1.0 + 0.1 * jax.random.normal(keys[8], (d,))).astype(jnp.bfloat16)
    wg = (jax.random.normal(keys[9], (d, f)) * 0.1).astype(jnp.bfloat16)
    wu = (jax.random.normal(keys[10], (d, f)) * 0.1).astype(jnp.bfloat16)
    wd = (jax.random.normal(keys[11], (f, d)) * 0.1).astype(jnp.bfloat16)
    w_lm = (jax.random.normal(jax.random.PRNGKey(99), (d, v)) * 0.1).astype(jnp.bfloat16)
    positions = jnp.arange(m, dtype=jnp.int32)
    tokens = jnp.arange(m, dtype=jnp.int32) % v

    def _run_layer(axes: qwen3_layers.CanonicalAxisSpec, row_ax: str, tp_ax: str):
      mesh = axes.mesh
      assert mesh is not None
      x_s = jax.device_put(x, NamedSharding(mesh, P(row_ax, None)))
      pos_s = jax.device_put(positions, NamedSharding(mesh, P(row_ax)))
      wq_s = jax.device_put(wq, NamedSharding(mesh, P(None, tp_ax, None)))
      wk_s = jax.device_put(wk, NamedSharding(mesh, P(None, tp_ax, None)))
      wv_s = jax.device_put(wv, NamedSharding(mesh, P(None, tp_ax, None)))
      wo_s = jax.device_put(wo, NamedSharding(mesh, P(tp_ax, None, None)))
      wg_s = jax.device_put(wg, NamedSharding(mesh, P(None, tp_ax)))
      wu_s = jax.device_put(wu, NamedSharding(mesh, P(None, tp_ax)))
      wd_s = jax.device_put(wd, NamedSharding(mesh, P(tp_ax, None)))
      wlm_s = jax.device_put(w_lm, NamedSharding(mesh, P(None, tp_ax)))

      q, k, _ = qwen3_layers.canon_qkv_proj_2d(
          x_s,
          wq_s,
          wk_s,
          wv_s,
          input_norm_w=in_norm_w,
          norm_eps=1e-6,
          contract=contract,
          axes=axes,
          interpret=True,
          sharded_rows=True,
      )
      q_rot, k_rot = qwen3_layers.canon_qk_norm_rope_2d(
          q,
          k,
          pos_s,
          q_norm_w,
          k_norm_w,
          norm_eps=1e-6,
          rope_theta=1_000_000.0,
          axes=axes,
          interpret=True,
          sharded_rows=True,
      )
      o = qwen3_layers.canon_o_proj_2d(
          q_rot,
          wo_s,
          contract=contract,
          axes=axes,
          interpret=True,
          sharded_rows=True,
      )
      res = qwen3_layers.canon_residual_add(o, x_s)
      mlp_out = qwen3_layers.canon_dense_mlp_2d(
          res,
          wg_s,
          wu_s,
          wd_s,
          post_norm_w=post_norm_w,
          norm_eps=1e-6,
          contract=contract,
          axes=axes,
          interpret=True,
          sharded_rows=True,
      )
      h_out = qwen3_layers.canon_residual_add(res, mlp_out)
      h_norm = qwen3_layers.canon_rmsnorm_2d(
          h_out,
          in_norm_w,
          norm_eps=1e-6,
          axes=axes,
          interpret=True,
          sharded_rows=True,
      )
      logits = qwen3_layers.canon_lm_head_2d(
          h_norm,
          wlm_s,
          endpoint="untied_lm_head",
          contract=contract,
          axes=axes,
          interpret=True,
          sharded_rows=True,
      )
      lsm = qwen3_layers.canon_log_softmax_2d(
          logits, axes=axes, interpret=True, sharded_rows=True
      )
      tok_s = jax.device_put(tokens, NamedSharding(mesh, P(row_ax)))
      tlp = qwen3_layers.canon_token_logprobs_2d(
          logits, tok_s, axes=axes, interpret=True, sharded_rows=True
      )
      return k_rot, h_out, logits, lsm, tlp

    t_k, t_h, t_logits, t_lsm, t_tlp = _run_layer(tunix_axes, "fsdp", "tp")
    v_k, v_h, v_logits, v_lsm, v_tlp = _run_layer(vllm_axes, "data", "model")

    np.testing.assert_array_equal(_bf16_bits(t_k), _bf16_bits(v_k))
    np.testing.assert_array_equal(_bf16_bits(t_h), _bf16_bits(v_h))
    np.testing.assert_array_equal(_bf16_bits(t_logits), _bf16_bits(v_logits))
    np.testing.assert_array_equal(_f32_bits(t_lsm), _f32_bits(v_lsm))
    np.testing.assert_array_equal(_f32_bits(t_tlp), _f32_bits(v_tlp))

    # Also verify log_softmax gathered matches token_logprobs bit-for-bit.
    gathered = jnp.take_along_axis(v_lsm, tokens[:, None], axis=-1)[:, 0]
    np.testing.assert_array_equal(_f32_bits(gathered), _f32_bits(v_tlp))

  def test_rejects_multi_axis_tp_fail_fast(self):
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    mesh = Mesh(devices, ("model", "expert"))
    axes = qwen3_layers.CanonicalAxisSpec.from_tpu_inference_axes(
        mesh,
        tp_axes=("model", "expert"),
        data_axes=(),
        ep_axes=("model", "expert"),
        vocab_axes=("model", "expert"),
    )
    with self.assertRaisesRegex(ValueError, "at most one non-trivial TP axis"):
      axes.resolve_tp_axis()

  def test_vocab_axis_excludes_data_axes_cleanly(self):
    """7D NEW_MODEL_DESIGN mesh where MLP_TENSOR includes attn_dp resolves cleanly."""
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    mesh = Mesh(devices, ("attn_dp", "model"))
    axes = qwen3_layers.CanonicalAxisSpec.from_tpu_inference_axes(
        mesh,
        tp_axes=("model",),
        data_axes=("attn_dp",),
        ep_axes=("attn_dp", "model"),
        vocab_axes=("attn_dp", "model"),
    )
    data_ax, dp_size = axes.resolve_data_axes()
    vocab_ax, vocab_tp = axes.resolve_vocab_axis(exclude=data_ax)
    self.assertEqual(data_ax, ("attn_dp",))
    self.assertEqual(dp_size, 2)
    self.assertEqual(vocab_ax, "model")
    self.assertEqual(vocab_tp, 2)


if __name__ == "__main__":
  absltest.main()
