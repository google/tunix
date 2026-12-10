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
"""Tests for fixed_lm_head (CPU, Pallas interpret mode)."""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import fixed_lm_head
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import test_utils

_HIDDEN = 512
_LOCAL_VOCAB = 1000
_LEARNER_M = 512


def setUpModule():
  test_utils.configure_cpu(num_devices=4)


class FixedLmHeadTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    patcher = mock.patch.dict(os.environ)
    patcher.start()
    self.addCleanup(patcher.stop)
    os.environ.pop(canonical_vjp.PLAIN_VJP_ENV, None)
    self.contract = model_contracts.get_contract("qwen8b")
    self.local_matmul = fixed_lm_head.canonical_local_matmul(
        self.contract, interpret=True
    )

  def _head(self, x, w):
    def run(a, b):
      return fixed_lm_head.fixed_m_lm_head_local(
          a,
          b,
          local_matmul=self.local_matmul,
      )

    return jax.jit(run)(x, w)

  @parameterized.parameters(1, 8, 16, 128)
  def test_request_bucket_rows_equal_the_fixed_program_rows(self, m):
    rng = np.random.default_rng(m)
    x = test_utils.random_bf16(rng, (256, _HIDDEN))
    w = test_utils.random_bf16(rng, (_HIDDEN, _LOCAL_VOCAB), scale=0.05)
    full = self._head(x, w)
    self.assertEqual(full.shape, (256, _LOCAL_VOCAB))
    test_utils.assert_bitwise_equal(self._head(x[:m], w), full[:m])

  @parameterized.parameters((1, 8), (4, 8), (8, 8), (32, 32), (128, 128))
  def test_small_decode_m_uses_adaptive_row_bucket_launch(self, m, expected_bm):
    rng = np.random.default_rng(50 + m)
    x = test_utils.random_bf16(rng, (m, _HIDDEN))
    w = test_utils.random_bf16(rng, (_HIDDEN, 1024), scale=0.05)
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      out = fixed_lm_head.fixed_m_lm_head_local(
          x, w, local_matmul=self.local_matmul
      )
    self.assertEqual(out.shape, (m, 1024))
    self.assertLen(spy.call_args_list, 1)
    call = spy.call_args_list[0]
    # Single wide launch: the row bucket, WIDE_DECODE_BLOCK_N columns and both
    # K=512 `BK` sub-blocks in one grid step.
    self.assertEqual(
        call.kwargs["name"], f"canon_matmul_bm{expected_bm}_bn1024_bk256_ks2"
    )
    self.assertEqual(tuple(call.kwargs["grid_spec"].grid), (1, 1, 1))
    self.assertTrue(call.kwargs["compiler_params"].shape_invariant_numerics)

  def test_wide_tiles_branches_and_validation(self):
    # Decode buckets (m <= fixed_m) use WIDE_DECODE_BLOCK_N=1024,
    # WIDE_K_STEPS=16.
    self.assertEqual(fixed_lm_head.wide_tiles(1, 4096), (8, 8, 1024, 16))
    self.assertEqual(fixed_lm_head.wide_tiles(256, 4096), (256, 256, 1024, 16))
    # 256 < m < 512 with default fixed_m=256, block_m=512: round_up(m, 256) ==
    # 512 does not save padded rows, so bm stays 512 (one row block, not two).
    self.assertEqual(fixed_lm_head.wide_tiles(300, 4096), (512, 512, 1152, 16))
    # When round_up(m, fixed_m) < block_m, step down to fixed_m.
    self.assertEqual(
        fixed_lm_head.wide_tiles(300, 4096, fixed_m=128, block_m=512),
        (384, 128, 1152, 16),
    )
    # Learner rows (m >= 512) use WIDE_BLOCK_N=1152, WIDE_K_STEPS=16.
    self.assertEqual(fixed_lm_head.wide_tiles(512, 4096), (512, 512, 1152, 16))
    self.assertEqual(
        fixed_lm_head.wide_tiles(1100, 4096), (1536, 512, 1152, 16)
    )
    # k_steps falls back to the largest divisor of k_blocks <= k_steps.
    self.assertEqual(fixed_lm_head.wide_tiles(512, 512), (512, 512, 1152, 2))
    self.assertEqual(fixed_lm_head.wide_tiles(512, 768), (512, 512, 1152, 3))
    self.assertEqual(fixed_lm_head.wide_tiles(512, 1024), (512, 512, 1152, 4))
    self.assertEqual(
        fixed_lm_head.wide_tiles(512, 1280, k_steps=4), (512, 512, 1152, 1)
    )
    self.assertEqual(
        fixed_lm_head.wide_tiles(512, 17 * 256), (512, 512, 1152, 1)
    )
    for bad in (
        {"m": 0},
        {"k": 0},
        {"fixed_m": 0},
        {"block_k": 0},
        {"block_m": 0},
        {"block_n": 0},
        {"decode_block_n": 0},
        {"k_steps": 0},
        {"k_steps": -2},
    ):
      kwargs = {"m": 8, "k": 512, **bad}
      with self.assertRaises(ValueError):
        fixed_lm_head.wide_tiles(**kwargs)

  def test_wide_learner_launch_uses_bm512_bn1152_ks4(self):
    rng = np.random.default_rng(61)
    x = test_utils.exact_bf16(rng, (512, 1024))
    w = test_utils.exact_bf16(rng, (1024, 1152))
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      out = fixed_lm_head.fixed_m_lm_head_local(
          x, w, local_matmul=self.local_matmul
      )
    self.assertEqual(out.shape, (512, 1152))
    self.assertLen(spy.call_args_list, 1)
    call = spy.call_args_list[0]
    self.assertEqual(call.kwargs["name"], "canon_matmul_bm512_bn1152_bk256_ks4")
    self.assertEqual(tuple(call.kwargs["grid_spec"].grid), (1, 1, 1))
    self.assertEqual(
        call.kwargs["compiler_params"].vmem_limit_bytes,
        48 * 1024 * 1024,
    )

  @parameterized.parameters("TPU v5 lite", "TPU v6 lite", "TPU v4")
  def test_unvalidated_devices_keep_default_vmem_tiles(self, device_kind):
    device = mock.Mock(device_kind=device_kind)
    with (
        mock.patch.object(jax, "devices", return_value=[device]),
        mock.patch.object(jax, "default_backend", return_value="tpu"),
    ):
      self.assertEqual(fixed_lm_head.wide_defaults(), (1024, 1024, 4, None))
      self.assertEqual(
          fixed_lm_head.wide_tiles(4096, 4096), (4096, 512, 1024, 4)
      )
      rng = np.random.default_rng(62)
      x = test_utils.exact_bf16(rng, (512, 1024))
      w = test_utils.exact_bf16(rng, (1024, 1024))
      with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
        fixed_lm_head.fixed_m_lm_head_local(
            x, w, local_matmul=self.local_matmul
        )
      self.assertLen(spy.call_args_list, 1)
      self.assertIsNone(
          spy.call_args_list[0].kwargs["compiler_params"].vmem_limit_bytes
      )
    # Validated TPU v5 / v5p chips enable the wide defaults and VMEM limit.
    want_wide_defaults = (
        fixed_lm_head.WIDE_BLOCK_N,
        fixed_lm_head.WIDE_DECODE_BLOCK_N,
        fixed_lm_head.WIDE_K_STEPS,
        fixed_lm_head.WIDE_VMEM_LIMIT_BYTES,
    )
    want_wide_tiles = (
        4096,
        512,
        fixed_lm_head.WIDE_BLOCK_N,
        fixed_lm_head.WIDE_K_STEPS,
    )
    for tpu_kind in ("TPU v5", "TPU v5p"):
      tpu_device = mock.Mock(device_kind=tpu_kind)
      with (
          mock.patch.object(jax, "devices", return_value=[tpu_device]),
          mock.patch.object(jax, "default_backend", return_value="tpu"),
      ):
        self.assertEqual(fixed_lm_head.wide_defaults(), want_wide_defaults)
        self.assertEqual(fixed_lm_head.wide_tiles(4096, 4096), want_wide_tiles)
    # CPU (Pallas interpret) uses the same wide defaults.
    self.assertEqual(fixed_lm_head.wide_defaults(), want_wide_defaults)
    self.assertEqual(fixed_lm_head.wide_tiles(4096, 4096), want_wide_tiles)

  @parameterized.parameters(8, 256, _LEARNER_M)
  def test_exact_operands_give_the_rounded_product(self, m):
    rng = np.random.default_rng(m + 1)
    x = test_utils.exact_bf16(rng, (m, _HIDDEN))
    w = test_utils.exact_bf16(rng, (_HIDDEN, _LOCAL_VOCAB))
    test_utils.assert_bitwise_equal(
        self._head(x, w), test_utils.exact_matmul_reference(x, w)
    )

  @parameterized.parameters(_LEARNER_M, 300)
  def test_learner_chunks_run_the_fixed_program(self, m):
    rng = np.random.default_rng(m + 9)
    # Exact operands avoid CPU-ISA-dependent 1-ULP dot reordering across
    # distinct `block_m` buckets in interpret mode.
    x = test_utils.exact_bf16(rng, (m, _HIDDEN))
    w = test_utils.exact_bf16(rng, (_HIDDEN, _LOCAL_VOCAB))
    out = self._head(x, w)
    self.assertEqual(out.shape, (m, _LOCAL_VOCAB))
    test_utils.assert_bitwise_equal(out[:256], self._head(x[:256], w))
    test_utils.assert_bitwise_equal(out[256:], self._head(x[256:], w))

  @parameterized.parameters(8, 200, 256, 300, _LEARNER_M, 1100)
  def test_single_launch_forward_is_bitwise_the_256_row_program(self, m):
    """One wide launch reproduces the fixed-BK 256-row program bitwise."""
    rng = np.random.default_rng(m + 77)
    x = test_utils.exact_bf16(rng, (m, _HIDDEN))
    w = test_utils.exact_bf16(rng, (_HIDDEN, _LOCAL_VOCAB))

    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      wide = self._head(x, w)
    self.assertLen(spy.call_args_list, 1)
    # Compare against the 256-row-chunked contract matmul (default BM=128,
    # BN=256, BK=256) to verify wide tiles do not alter forward bits.
    ref_chunks = [
        self.local_matmul(
            x[lo : lo + 256],
            w,
            block_m=128,
            block_n=256,
            block_k=fixed_lm_head.BK,
        )
        for lo in range(0, m, 256)
    ]
    test_utils.assert_bitwise_equal(wide, jnp.concatenate(ref_chunks, axis=0))

  def test_single_launch_vjp_is_one_plain_pullback(self):
    rng = np.random.default_rng(12)
    x = test_utils.random_bf16(rng, (_LEARNER_M + 44, _HIDDEN))
    w = test_utils.random_bf16(rng, (_HIDDEN, _LOCAL_VOCAB), scale=0.05)
    cot = test_utils.random_bf16(rng, (_LEARNER_M + 44, _LOCAL_VOCAB))

    def loss(a, b):
      out = fixed_lm_head.fixed_m_lm_head_local(
          a, b, local_matmul=self.local_matmul
      )
      return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32))

    grad_fn = jax.jit(jax.grad(loss, argnums=(0, 1)))
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      lowered = grad_fn.lower(x, w)
    hlo = lowered.as_text()
    dx, dw = lowered.compile()(x, w)
    # One forward Pallas launch and one plain pullback with no chunked scan.
    self.assertLen(spy.call_args_list, 1)
    self.assertNotIn("while(", hlo)
    self.assertNotIn("scan", hlo)
    # One plain-dot pullback over all rows: f32-accumulated dW in one dot
    # (the chunked path sums bf16 per-chunk partials).
    x64, w64, cot64 = (np.asarray(v, np.float64) for v in (x, w, cot))
    np.testing.assert_allclose(
        test_utils.as_f32(dx), cot64 @ w64.T, rtol=2e-2, atol=5e-2
    )
    np.testing.assert_allclose(
        test_utils.as_f32(dw), x64.T @ cot64, rtol=2e-2, atol=0.25
    )

  @parameterized.parameters(8, 256, 300)
  def test_transpose_rhs_head_is_bitwise_the_nn_head(self, m):
    """`W.T` (NT) kernel == `[K, N]` kernel: forward and both gradients."""
    rng = np.random.default_rng(m + 31)
    # Exact operands: the CPU dot behind interpret mode may order a tile's
    # products differently for the two operand layouts (the TPU kernel and
    # model fingerprints check the real kernel).
    x = test_utils.exact_bf16(rng, (m, _HIDDEN))
    w = test_utils.exact_bf16(rng, (_HIDDEN, _LOCAL_VOCAB))
    cot = test_utils.random_bf16(rng, (m, _LOCAL_VOCAB))
    nt_matmul = fixed_lm_head.canonical_local_matmul(
        self.contract, interpret=True, transpose_rhs=True
    )

    def run(local_matmul):
      def loss(a, b):
        out = fixed_lm_head.fixed_m_lm_head_local(
            a, b, local_matmul=local_matmul
        )
        return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

      with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
        (_, out), grads = jax.jit(
            jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
        )(x, w)
      names = [call.kwargs["name"] for call in spy.call_args_list]
      return out, grads, names

    out_nn, grads_nn, nn_names = run(self.local_matmul)
    out_nt, grads_nt, nt_names = run(nt_matmul)
    self.assertTrue(
        any(name.startswith("canon_matmul_bm") for name in nn_names), nn_names
    )
    self.assertFalse(
        any(name.startswith("canon_matmul_nt_bm") for name in nn_names),
        nn_names,
    )
    self.assertTrue(
        any(name.startswith("canon_matmul_nt_bm") for name in nt_names),
        nt_names,
    )
    test_utils.assert_bitwise_equal(out_nt, out_nn)
    for g_nt, g_nn in zip(grads_nt, grads_nn):
      test_utils.assert_bitwise_equal(g_nt, g_nn)

  @parameterized.parameters(8, 256, 4096)
  def test_real_qwen8b_tp4_head_traces_at_every_family(self, m):
    mesh = test_utils.cpu_mesh((4,), ("tp",))
    contract = model_contracts.find_contract(hidden_size=4096, tp_size=4)
    local_matmul = fixed_lm_head.canonical_local_matmul(
        contract, interpret=True
    )

    def head(x, w):
      return jax.shard_map(
          lambda a, b: fixed_lm_head.fixed_m_lm_head_local(
              a, b, local_matmul=local_matmul
          ),
          mesh=mesh,
          in_specs=(P(None, None), P(None, "tp")),
          out_specs=P(None, "tp"),
          check_vma=False,
      )(x, w)

    x = jax.ShapeDtypeStruct((m, 4096), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((4096, model_contracts.VOCAB_SIZE), jnp.bfloat16)
    out = jax.eval_shape(head, x, w)
    self.assertEqual(out.shape, (m, model_contracts.VOCAB_SIZE))
    self.assertEqual(out.dtype, jnp.bfloat16)
    if m == 4096:

      def loss(a, b):
        return jnp.sum(head(a, b).astype(jnp.float32))

      dx, dw = jax.eval_shape(jax.grad(loss, argnums=(0, 1)), x, w)
      self.assertEqual((dx.shape, dw.shape), (x.shape, w.shape))

  @parameterized.named_parameters(
      ("rank_3_input", (8, _HIDDEN, 1), (_HIDDEN, _LOCAL_VOCAB), jnp.bfloat16),
      ("k_mismatch", (8, 256), (_HIDDEN, _LOCAL_VOCAB), jnp.bfloat16),
      ("f32_input", (8, _HIDDEN), (_HIDDEN, _LOCAL_VOCAB), jnp.float32),
      ("empty_m", (0, _HIDDEN), (_HIDDEN, _LOCAL_VOCAB), jnp.bfloat16),
      ("empty_vocab", (8, _HIDDEN), (_HIDDEN, 0), jnp.bfloat16),
  )
  def test_rejects_invalid_operands(self, x_shape, w_shape, dtype):
    x = jnp.zeros(x_shape, dtype)
    w = jnp.zeros(w_shape, jnp.bfloat16)
    with self.assertRaises(ValueError):
      fixed_lm_head.fixed_m_lm_head_local(x, w, local_matmul=self.local_matmul)

  def test_custom_local_matmul_is_differentiated_when_m_exceeds_fixed_m(self):
    rng = np.random.default_rng(21)
    x = test_utils.random_bf16(rng, (_LEARNER_M, _HIDDEN))
    w = test_utils.random_bf16(rng, (_HIDDEN, _LOCAL_VOCAB), scale=0.05)

    def scaled_matmul(a, b, **kwargs):
      return (
          jnp.float32(2.0)
          * self.local_matmul(a, b, **kwargs).astype(jnp.float32)
      ).astype(jnp.bfloat16)

    def loss_custom(a, b):
      out = fixed_lm_head.fixed_m_lm_head_local(
          a, b, local_matmul=scaled_matmul
      )
      return jnp.sum(out.astype(jnp.float32))

    def loss_unscaled(a, b):
      out = fixed_lm_head.fixed_m_lm_head_local(
          a,
          b,
          local_matmul=self.local_matmul,
      )
      return jnp.sum(out.astype(jnp.float32))

    dx_custom, dw_custom = jax.jit(jax.grad(loss_custom, argnums=(0, 1)))(x, w)
    dx_base, dw_base = jax.jit(jax.grad(loss_unscaled, argnums=(0, 1)))(x, w)
    np.testing.assert_allclose(
        test_utils.as_f32(dx_custom),
        2.0 * test_utils.as_f32(dx_base),
        rtol=2e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        test_utils.as_f32(dw_custom),
        2.0 * test_utils.as_f32(dw_base),
        rtol=2e-2,
        atol=5e-2,
    )


if __name__ == "__main__":
  absltest.main()
