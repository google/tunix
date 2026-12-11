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
"""Tests for canonical_vjp (CPU, Pallas interpret mode)."""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import pallas_norm_matmul
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel import pallas_swiglu
from tunix.experimental.zero_tim_kernel import test_utils

_EPS = 1e-6


def setUpModule():
  test_utils.configure_cpu()


def _norm_vjp_reference(a, g):
  """The RMSNorm whose transpose the coats use."""
  return canonical_vjp.plain_rmsnorm(a, g, epsilon=_EPS)


def _rmsnorm_grads_f64(x, w, cotangent):
  """Analytic float64 `(dx, dw)` of `<x * rsqrt(mean(x^2) + eps) * w, c>`."""
  x = np.asarray(x, np.float64)
  w = np.asarray(w, np.float64)
  c = np.asarray(cotangent, np.float64)
  f = x.shape[-1]
  r = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + _EPS)
  g = c * w[None, :]
  dx = r * g - r**3 * x * np.sum(g * x, axis=-1, keepdims=True) / f
  dw = np.sum(c * x * r, axis=0)
  return dx, dw


def _grads(fn, cotangent, *args):
  """Gradients of <fn(*args), cotangent> with respect to every argument."""

  def loss(*operands):
    return jnp.sum(fn(*operands).astype(jnp.float32) * cotangent)

  return jax.grad(loss, argnums=tuple(range(len(args))))(*args)


class CanonicalReplicaTest(absltest.TestCase):

  def test_canonical_matmul_known_answer_with_k_padding(self):
    contract = model_contracts.get_contract("qwen4b")  # K 1216 -> 1280.
    rng = np.random.default_rng(0)
    x = test_utils.exact_bf16(rng, (16, 1216))
    y = test_utils.exact_bf16(rng, (1216, 256))
    test_utils.assert_bitwise_equal(
        canonical_vjp.canonical_matmul(x, y, contract=contract),
        test_utils.exact_matmul_reference(x, y),
    )

  def test_canonical_matmul_matches_the_pallas_forward_on_exact_data(self):
    contract = model_contracts.get_contract("qwen8b")
    rng = np.random.default_rng(1)
    x = test_utils.exact_bf16(rng, (8, 512))
    y = test_utils.exact_bf16(rng, (512, 512))
    test_utils.assert_bitwise_equal(
        canonical_vjp.canonical_matmul(x, y, contract=contract),
        padded_matmul.matmul(x, y, contract=contract, interpret=True),
    )

  def test_replicas_reject_bad_operands(self):
    contract = model_contracts.get_contract("qwen8b")
    with self.assertRaises(ValueError):
      canonical_vjp.canonical_matmul(
          jnp.zeros((8, 256), jnp.float32),
          jnp.zeros((256, 256), jnp.float32),
          contract=contract,
      )
    with self.assertRaises(ValueError):
      canonical_vjp.canonical_swiglu(
          jnp.zeros((8, 256), jnp.bfloat16), jnp.zeros((8, 128), jnp.bfloat16)
      )


class CoatTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    patcher = mock.patch.dict(os.environ)
    patcher.start()
    self.addCleanup(patcher.stop)
    os.environ.pop(canonical_vjp.PLAIN_VJP_ENV, None)
    self.contract = model_contracts.get_contract("qwen8b")
    rng = np.random.default_rng(2)
    self.x = test_utils.random_bf16(rng, (16, 512))
    self.gamma = test_utils.random_bf16(rng, (512,))
    self.y = test_utils.random_bf16(rng, (512, 256), scale=0.05)
    self.cotangent = jnp.asarray(rng.standard_normal((16, 256)), jnp.float32)

  def _pallas_forward(self, a, b):
    return padded_matmul.matmul(a, b, contract=self.contract, interpret=True)

  def test_plain_env_parsing(self):
    self.assertTrue(canonical_vjp.plain_matmul_vjp_enabled())
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = "0"
    self.assertFalse(canonical_vjp.plain_matmul_vjp_enabled())
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = "yes"
    with self.assertRaises(ValueError):
      canonical_vjp.plain_matmul_vjp_enabled()

  def test_matmul_primal_is_the_forward_verbatim(self):
    coat = canonical_vjp.matmul(
        self.x, self.y, forward=self._pallas_forward, contract=self.contract
    )
    test_utils.assert_bitwise_equal(coat, self._pallas_forward(self.x, self.y))

  def test_matmul_default_pullback_is_the_plain_dot_transpose(self):
    grads = _grads(
        lambda a, b: canonical_vjp.matmul(a, b, forward=self._pallas_forward),
        self.cotangent,
        self.x,
        self.y,
    )
    expected = _grads(
        canonical_vjp.plain_matmul, self.cotangent, self.x, self.y
    )
    for grad, want in zip(grads, expected):
      test_utils.assert_bitwise_equal(grad, want)

  def test_matmul_replica_pullback(self):
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = "0"
    grads = _grads(
        lambda a, b: canonical_vjp.matmul(
            a, b, forward=self._pallas_forward, contract=self.contract
        ),
        self.cotangent,
        self.x,
        self.y,
    )
    expected = _grads(
        lambda a, b: canonical_vjp.canonical_matmul(
            a, b, contract=self.contract
        ),
        self.cotangent,
        self.x,
        self.y,
    )
    for grad, want in zip(grads, expected):
      test_utils.assert_bitwise_equal(grad, want)
    # Both pullbacks compute the same gradient up to summation order.
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = "1"
    plain = _grads(
        lambda a, b: canonical_vjp.matmul(a, b, forward=self._pallas_forward),
        self.cotangent,
        self.x,
        self.y,
    )
    for grad, want in zip(plain, expected):
      np.testing.assert_allclose(
          test_utils.as_f32(grad),
          test_utils.as_f32(want),
          rtol=2e-2,
          atol=2e-2,
      )

  def test_replica_pullback_requires_a_contract(self):
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = "0"
    with self.assertRaisesRegex(ValueError, "contract"):
      _grads(
          lambda a, b: canonical_vjp.matmul(a, b, forward=self._pallas_forward),
          self.cotangent,
          self.x,
          self.y,
      )

  def test_swiglu_pullback_is_the_canonical_replica(self):
    rng = np.random.default_rng(3)
    gate = test_utils.random_bf16(rng, (16, 512), scale=3.0)
    up = test_utils.random_bf16(rng, (16, 512))
    cotangent = jnp.asarray(rng.standard_normal((16, 512)), jnp.float32)

    def forward(g, u):
      return pallas_swiglu.swiglu(g, u, interpret=True)

    coat = canonical_vjp.swiglu(gate, up, forward=forward)
    test_utils.assert_bitwise_equal(coat, forward(gate, up))
    grads = _grads(
        lambda g, u: canonical_vjp.swiglu(g, u, forward=forward),
        cotangent,
        gate,
        up,
    )
    expected = _grads(canonical_vjp.canonical_swiglu, cotangent, gate, up)
    for grad, want in zip(grads, expected):
      test_utils.assert_bitwise_equal(grad, want)

  def test_rmsnorm_pullback(self):
    cotangent = jnp.asarray(
        np.random.default_rng(4).standard_normal((16, 512)), jnp.float32
    )

    def forward(a, w):
      return pallas_rmsnorm.rmsnorm(a, w, epsilon=_EPS, interpret=True)

    def coat(a, w):
      return canonical_vjp.rmsnorm(a, w, epsilon=_EPS, forward=forward)

    # The primal (inference and training forward) is the kernel verbatim.
    test_utils.assert_bitwise_equal(
        coat(self.x, self.gamma), forward(self.x, self.gamma)
    )
    primal, _ = jax.vjp(coat, self.x, self.gamma)
    test_utils.assert_bitwise_equal(primal, forward(self.x, self.gamma))
    grads = _grads(coat, cotangent, self.x, self.gamma)
    expected = _grads(_norm_vjp_reference, cotangent, self.x, self.gamma)
    for grad, want in zip(grads, expected):
      test_utils.assert_bitwise_equal(grad, want)

  def test_plain_rmsnorm_pullback_matches_the_replica_and_float64(self):
    rng = np.random.default_rng(8)
    x = test_utils.random_bf16(rng, (64, 1024), scale=2.0)
    gamma = test_utils.random_bf16(rng, (1024,))
    # A bf16 cotangent, as the coats receive from a bf16 consumer.
    cotangent = test_utils.random_bf16(rng, (64, 1024))

    def forward(a, w):
      return pallas_rmsnorm.rmsnorm(a, w, epsilon=_EPS, interpret=True)

    _, plain_pullback = jax.vjp(
        lambda a, w: canonical_vjp.rmsnorm(
            a, w, epsilon=_EPS, forward=forward
        ),
        x,
        gamma,
    )
    plain = plain_pullback(cotangent)
    _, replica_pullback = jax.vjp(
        lambda a, w: pallas_rmsnorm.canonical_rmsnorm(a, w, epsilon=_EPS),
        x,
        gamma,
    )
    replica = replica_pullback(cotangent)
    want = _rmsnorm_grads_f64(x, gamma, cotangent)
    for got_plain, got_replica, ref in zip(plain, replica, want):
      self.assertEqual(got_plain.dtype, jnp.bfloat16)
      scale = float(np.max(np.abs(ref)))
      err_plain = float(np.max(np.abs(test_utils.as_f32(got_plain) - ref)))
      err_replica = float(np.max(np.abs(test_utils.as_f32(got_replica) - ref)))
      # bf16 output rounding of the gradient (2^-8 relative) dominates; the
      # plain pullback is as accurate as the replica it replaces.
      self.assertLess(err_plain / scale, 1e-2)
      self.assertLess(err_plain, 2.0 * err_replica + 1e-6 * scale)
      np.testing.assert_allclose(
          test_utils.as_f32(got_plain),
          test_utils.as_f32(got_replica),
          rtol=2e-2,
          atol=2e-2 * scale,
      )

  def test_rmsnorm_pullback_jaxpr_size_is_independent_of_feature_width(self):
    # Pin the core motivation of `plain_rmsnorm`: backward equation count stays
    # O(1) as feature width `F` grows (whereas differentiating the unrolled
    # `BF=128`-block `canonical_rmsnorm` scales linearly with `F / BF`).
    def _bwd_eqns(fn, *args):
      closed = jax.make_jaxpr(
          jax.grad(
              lambda *a: jnp.sum(fn(*a).astype(jnp.float32)),
              argnums=(0, 1),
          )
      )(*args)
      return len(closed.jaxpr.eqns)

    small_x = jax.ShapeDtypeStruct((16, 512), jnp.bfloat16)
    small_g = jax.ShapeDtypeStruct((512,), jnp.bfloat16)
    small_w = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16)
    large_x = jax.ShapeDtypeStruct((16, 4096), jnp.bfloat16)
    large_g = jax.ShapeDtypeStruct((4096,), jnp.bfloat16)
    large_w = jax.ShapeDtypeStruct((4096, 256), jnp.bfloat16)

    # Sanity check: the unrolled BF=128 replica grows linearly with F.
    replica_small = _bwd_eqns(
        lambda a, w: pallas_rmsnorm.canonical_rmsnorm(a, w, epsilon=_EPS),
        small_x,
        small_g,
    )
    replica_large = _bwd_eqns(
        lambda a, w: pallas_rmsnorm.canonical_rmsnorm(a, w, epsilon=_EPS),
        large_x,
        large_g,
    )
    self.assertGreater(replica_large - replica_small, 50)

    # Every norm coat's backward jaxpr size is independent of F.
    with mock.patch.dict(os.environ, {canonical_vjp.PLAIN_VJP_ENV: "1"}):
      self.assertEqual(
          _bwd_eqns(
              lambda a, w: canonical_vjp.rmsnorm(
                  a, w, epsilon=_EPS, forward=lambda a_, _: jnp.zeros_like(a_)
              ),
              small_x,
              small_g,
          ),
          _bwd_eqns(
              lambda a, w: canonical_vjp.rmsnorm(
                  a, w, epsilon=_EPS, forward=lambda a_, _: jnp.zeros_like(a_)
              ),
              large_x,
              large_g,
          ),
      )
      self.assertEqual(
          _bwd_eqns(
              lambda a, g, w: canonical_vjp.norm_matmul(
                  a,
                  g,
                  w,
                  epsilon=_EPS,
                  forward=lambda a_, _, w_: jnp.zeros(
                      (a_.shape[0], w_.shape[1]), jnp.bfloat16
                  ),
              ),
              small_x,
              small_g,
              small_w,
          ),
          _bwd_eqns(
              lambda a, g, w: canonical_vjp.norm_matmul(
                  a,
                  g,
                  w,
                  epsilon=_EPS,
                  forward=lambda a_, _, w_: jnp.zeros(
                      (a_.shape[0], w_.shape[1]), jnp.bfloat16
                  ),
              ),
              large_x,
              large_g,
              large_w,
          ),
      )
      self.assertEqual(
          _bwd_eqns(
              lambda a, g, w: canonical_vjp.fused_norm_matmul(
                  a,
                  g,
                  (w,),
                  norm_eps=_EPS,
                  contract=self.contract,
                  interpret=False,
              ),
              small_x,
              small_g,
              small_w,
          ),
          _bwd_eqns(
              lambda a, g, w: canonical_vjp.fused_norm_matmul(
                  a,
                  g,
                  (w,),
                  norm_eps=_EPS,
                  contract=self.contract,
                  interpret=False,
              ),
              large_x,
              large_g,
              large_w,
          ),
      )
      self.assertEqual(
          _bwd_eqns(
              lambda a, g, wg, wu: canonical_vjp.fused_gate_up_swiglu(
                  a,
                  wg,
                  wu,
                  gamma=g,
                  norm_eps=_EPS,
                  contract=self.contract,
                  interpret=False,
              ),
              small_x,
              small_g,
              small_w,
              small_w,
          ),
          _bwd_eqns(
              lambda a, g, wg, wu: canonical_vjp.fused_gate_up_swiglu(
                  a,
                  wg,
                  wu,
                  gamma=g,
                  norm_eps=_EPS,
                  contract=self.contract,
                  interpret=False,
              ),
              large_x,
              large_g,
              large_w,
              large_w,
          ),
      )

  @parameterized.parameters("1", "0")
  def test_norm_matmul_pullback(self, plain):
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = plain
    rng = np.random.default_rng(5)
    x = test_utils.random_bf16(rng, (128, 512))
    cotangent = jnp.asarray(rng.standard_normal((128, 256)), jnp.float32)

    def forward(a, g, b):
      return pallas_norm_matmul.norm_matmul(
          a, g, b, epsilon=_EPS, interpret=True
      )

    def coat(a, g, b):
      return canonical_vjp.norm_matmul(
          a, g, b, epsilon=_EPS, forward=forward, contract=self.contract
      )

    test_utils.assert_bitwise_equal(
        coat(x, self.gamma, self.y), forward(x, self.gamma, self.y)
    )

    def reference(a, g, b):
      normed = _norm_vjp_reference(a, g)
      if plain == "1":
        return canonical_vjp.plain_matmul(normed, b)
      return canonical_vjp.canonical_matmul(normed, b, contract=self.contract)

    grads = _grads(coat, cotangent, x, self.gamma, self.y)
    expected = _grads(reference, cotangent, x, self.gamma, self.y)
    for grad, want in zip(grads, expected):
      np.testing.assert_allclose(
          test_utils.as_f32(grad),
          test_utils.as_f32(want),
          rtol=1e-2,
          atol=1e-2,
      )

  @parameterized.parameters("1", "0")
  def test_fused_matmul_and_fused_norm_matmul(self, plain):
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = plain
    rng = np.random.default_rng(6)
    x = test_utils.random_bf16(rng, (12, 512))
    w1 = test_utils.random_bf16(rng, (512, 256), scale=0.05)
    w2 = test_utils.random_bf16(rng, (512, 128), scale=0.05)
    cot = jnp.asarray(rng.standard_normal((12, 384)), jnp.float32)

    out_fused = canonical_vjp.fused_matmul(
        x, (w1, w2), contract=self.contract, interpret=True
    )
    out_concat = padded_matmul.matmul(
        x,
        jnp.concatenate((w1, w2), axis=1),
        contract=self.contract,
        interpret=True,
    )
    test_utils.assert_bitwise_equal(out_fused, out_concat)

    def fused_mm_ref(a, b1, b2):
      w_cat = jnp.concatenate((b1, b2), axis=1)
      if plain == "1":
        return canonical_vjp.plain_matmul(a, w_cat)
      return canonical_vjp.canonical_matmul(a, w_cat, contract=self.contract)

    dx_mm, dw1_mm, dw2_mm = _grads(
        lambda a, b1, b2: canonical_vjp.fused_matmul(
            a, (b1, b2), contract=self.contract, interpret=True
        ),
        cot,
        x,
        w1,
        w2,
    )
    dx_mm_ref, dw1_mm_ref, dw2_mm_ref = _grads(fused_mm_ref, cot, x, w1, w2)
    test_utils.assert_bitwise_equal(dx_mm, dx_mm_ref)
    test_utils.assert_bitwise_equal(dw1_mm, dw1_mm_ref)
    test_utils.assert_bitwise_equal(dw2_mm, dw2_mm_ref)

    out_norm_fused = canonical_vjp.fused_norm_matmul(
        x,
        self.gamma,
        (w1, w2),
        norm_eps=_EPS,
        contract=self.contract,
        interpret=True,
    )
    normed = pallas_rmsnorm.rmsnorm(x, self.gamma, epsilon=_EPS, interpret=True)
    out_two_step = canonical_vjp.fused_matmul(
        normed, (w1, w2), contract=self.contract, interpret=True
    )
    test_utils.assert_bitwise_equal(out_norm_fused, out_two_step)

    def fused_norm_mm_ref(a, g, b1, b2):
      return fused_mm_ref(_norm_vjp_reference(a, g), b1, b2)

    dx, dg, dw1, dw2 = _grads(
        lambda a, g, b1, b2: canonical_vjp.fused_norm_matmul(
            a,
            g,
            (b1, b2),
            norm_eps=_EPS,
            contract=self.contract,
            interpret=True,
        ),
        cot,
        x,
        self.gamma,
        w1,
        w2,
    )
    dx_ref, dg_ref, dw1_ref, dw2_ref = _grads(
        fused_norm_mm_ref, cot, x, self.gamma, w1, w2
    )
    test_utils.assert_bitwise_equal(dx, dx_ref)
    test_utils.assert_bitwise_equal(dg, dg_ref)
    test_utils.assert_bitwise_equal(dw1, dw1_ref)
    test_utils.assert_bitwise_equal(dw2, dw2_ref)

  @parameterized.named_parameters(
      ("train_parts_plain", "1", 1024, (512, 256), "canon_norm_matmul_parts2_"),
      ("train_parts_canon", "0", 1024, (512, 256), "canon_norm_matmul_parts2_"),
      (
          "decode_parts_ng2_plain",
          "1",
          12,
          (512, 256),
          "canon_norm_matmul_parts2_bm16_bn384_ng2_",
      ),
      (
          "decode_parts_ng2_canon",
          "0",
          12,
          (512, 256),
          "canon_norm_matmul_parts2_bm16_bn384_ng2_",
      ),
      (
          "unaligned_fallback_plain",
          "1",
          12,
          (256, 128),
          "canon_norm_matmul_bm16_",
      ),
      (
          "unaligned_fallback_canon",
          "0",
          12,
          (256, 128),
          "canon_norm_matmul_bm16_",
      ),
      # n_total=768 == n_padded and n_groups=2, but 384 % (2 * 128) != 0,
      # exercising the per-part width alignment guard.
      (
          "part_alignment_fallback_plain",
          "1",
          12,
          (384, 384),
          "canon_norm_matmul_bm16_",
      ),
      (
          "part_alignment_fallback_canon",
          "0",
          12,
          (384, 384),
          "canon_norm_matmul_bm16_",
      ),
  )
  def test_fused_norm_matmul_split(self, plain, m, widths, want_kernel_prefix):
    os.environ[canonical_vjp.PLAIN_VJP_ENV] = plain
    rng = np.random.default_rng(16)
    x = test_utils.random_bf16(rng, (m, 512))
    w1 = test_utils.random_bf16(rng, (512, widths[0]), scale=0.05)
    w2 = test_utils.random_bf16(rng, (512, widths[1]), scale=0.05)
    cot = jnp.asarray(rng.standard_normal((m, sum(widths))), jnp.float32)

    def split(a, g, b1, b2):
      return jnp.concatenate(
          canonical_vjp.fused_norm_matmul_split(
              a,
              g,
              (b1, b2),
              norm_eps=_EPS,
              contract=self.contract,
              interpret=True,
          ),
          axis=1,
      )

    def fused(a, g, b1, b2):
      return canonical_vjp.fused_norm_matmul(
          a,
          g,
          (b1, b2),
          norm_eps=_EPS,
          contract=self.contract,
          interpret=True,
      )

    def part_ref(a, g, b1, b2):
      h = _norm_vjp_reference(a, g)
      return jnp.concatenate(
          (
              canonical_vjp.plain_matmul(h, b1),
              canonical_vjp.plain_matmul(h, b2),
          ),
          axis=1,
      )

    args = (x, self.gamma, w1, w2)
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      got_out = split(*args)
    self.assertLen(spy.call_args_list, 1)
    kernel_name = spy.call_args_list[0].kwargs["name"]
    self.assertTrue(
        kernel_name.startswith(want_kernel_prefix),
        f"{kernel_name!r} does not start with {want_kernel_prefix!r}",
    )
    if want_kernel_prefix == "canon_norm_matmul_parts2_":
      self.assertNotIn("_ng", kernel_name)
    test_utils.assert_bitwise_equal(got_out, fused(*args))
    with jax.checking_leaks():
      got = _grads(split, cot, *args)
      want = _grads(part_ref if plain == "1" else fused, cot, *args)
    for g_got, g_want in zip(got, want):
      test_utils.assert_bitwise_equal(g_got, g_want)

  def test_fused_norm_matmul_split_bk64_falls_back(self):
    # Custom block_k=64 (not a multiple of 128) must fall back to concatenated
    # norm_matmul rather than raising inside norm_matmul_parts.
    bk64_contract = model_contracts.ModelContract(
        name="test_bk64",
        block_m=128,
        block_n=256,
        block_k=64,
    )
    rng = np.random.default_rng(17)
    x = test_utils.random_bf16(rng, (16, 512))
    w1 = test_utils.random_bf16(rng, (512, 512), scale=0.05)
    w2 = test_utils.random_bf16(rng, (512, 256), scale=0.05)
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      outs = canonical_vjp.fused_norm_matmul_split(
          x,
          self.gamma,
          (w1, w2),
          norm_eps=_EPS,
          contract=bk64_contract,
          interpret=True,
      )
    self.assertLen(spy.call_args_list, 1)
    self.assertTrue(
        spy.call_args_list[0].kwargs["name"].startswith("canon_norm_matmul_bm")
    )
    want = canonical_vjp.fused_norm_matmul(
        x,
        self.gamma,
        (w1, w2),
        norm_eps=_EPS,
        contract=bk64_contract,
        interpret=True,
    )
    test_utils.assert_bitwise_equal(jnp.concatenate(outs, axis=1), want)

  def test_fused_ops_validate_inputs_and_wide_n_padding(self):
    qwen4b = model_contracts.get_contract("qwen4b")
    rng = np.random.default_rng(7)
    x = test_utils.random_bf16(rng, (16, 256))
    gamma = test_utils.random_bf16(rng, (256,))
    # 1216 + 1216 = 2432 triggers wide_n_tiles -> (2560, block_n=1280).
    w_gate = test_utils.random_bf16(rng, (256, 1216), scale=0.05)
    w_up = test_utils.random_bf16(rng, (256, 1216), scale=0.05)
    out_fused = canonical_vjp.fused_norm_matmul(
        x,
        gamma,
        (w_gate, w_up),
        norm_eps=_EPS,
        contract=qwen4b,
        interpret=True,
    )
    normed = pallas_rmsnorm.rmsnorm(x, gamma, epsilon=_EPS, interpret=True)
    out_two_step = canonical_vjp.fused_matmul(
        normed, (w_gate, w_up), contract=qwen4b, interpret=True
    )
    test_utils.assert_bitwise_equal(out_fused, out_two_step)

    with self.assertRaisesRegex(ValueError, "w_parts"):
      canonical_vjp.fused_matmul(x, (), contract=qwen4b, interpret=True)
    with self.assertRaisesRegex(ValueError, "w_parts"):
      canonical_vjp.fused_norm_matmul(
          x, gamma, (), norm_eps=_EPS, contract=qwen4b, interpret=True
      )
    with self.assertRaisesRegex(ValueError, "w_parts"):
      canonical_vjp.fused_matmul(
          x,
          (jnp.zeros((128, 128), jnp.bfloat16),),
          contract=qwen4b,
          interpret=True,
      )

  def test_fused_ops_forward_planned_tiles_and_vmem_limit(self):
    qwen8b = model_contracts.find_contract(hidden_size=4096, tp_size=4)
    v5p_vmem_limit = int(0.9 * (64 << 20))
    gamma = jax.ShapeDtypeStruct((4096,), jnp.bfloat16)

    def _trace(fn, *args):
      with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
        jax.eval_shape(fn, *args)
      self.assertLen(spy.call_args_list, 1)
      call = spy.call_args_list[0]
      self.assertTrue(call.kwargs["compiler_params"].shape_invariant_numerics)
      return (
          call.kwargs["name"],
          tuple(call.kwargs["grid_spec"].grid),
          call.kwargs["compiler_params"].vmem_limit_bytes,
      )

    # fused_norm_matmul train (M=4096, N=1536): BM=512, BN=512, GN=1536, KS=4.
    w_qkv = jax.ShapeDtypeStruct((4096, 1536), jnp.bfloat16)
    name, grid, vmem = _trace(
        lambda a, g, w: canonical_vjp.fused_norm_matmul(
            a, g, (w,), norm_eps=_EPS, contract=qwen8b, interpret=True
        ),
        jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16),
        gamma,
        w_qkv,
    )
    self.assertIn("_bm512_bn512_gn1536_bk256x4", name)
    self.assertEqual(grid, (8, 1, 4))
    self.assertEqual(vmem, v5p_vmem_limit)

    # fused_norm_matmul decode (M=8, N=1536): 2 megacore programs, default VMEM.
    name, grid, vmem = _trace(
        lambda a, g, w: canonical_vjp.fused_norm_matmul(
            a, g, (w,), norm_eps=_EPS, contract=qwen8b, interpret=True
        ),
        jax.ShapeDtypeStruct((8, 4096), jnp.bfloat16),
        gamma,
        w_qkv,
    )
    self.assertIn("_bm8_bn768_gn768_bk256x4", name)
    self.assertEqual(grid, (1, 2, 4))
    self.assertIsNone(vmem)

    # fused_norm_matmul_split Qwen3-8B TP=4 QKV (1024, 256, 256):
    # train (M=4096) raises scoped VMEM with n_groups=1; decode (M=8) uses
    # n_groups=2 across both TensorCores with default VMEM.
    w_q = jax.ShapeDtypeStruct((4096, 1024), jnp.bfloat16)
    w_kv = jax.ShapeDtypeStruct((4096, 256), jnp.bfloat16)
    name, grid, vmem = _trace(
        lambda a, g, wq, wk, wv: canonical_vjp.fused_norm_matmul_split(
            a, g, (wq, wk, wv), norm_eps=_EPS, contract=qwen8b, interpret=True
        ),
        jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16),
        gamma,
        w_q,
        w_kv,
        w_kv,
    )
    self.assertEqual(name, "canon_norm_matmul_parts3_bm512_bn512_bk256x4_f4096")
    self.assertEqual(grid, (8, 1, 4))
    self.assertEqual(vmem, v5p_vmem_limit)

    name, grid, vmem = _trace(
        lambda a, g, wq, wk, wv: canonical_vjp.fused_norm_matmul_split(
            a, g, (wq, wk, wv), norm_eps=_EPS, contract=qwen8b, interpret=True
        ),
        jax.ShapeDtypeStruct((8, 4096), jnp.bfloat16),
        gamma,
        w_q,
        w_kv,
        w_kv,
    )
    self.assertEqual(
        name, "canon_norm_matmul_parts3_bm8_bn768_ng2_bk256x4_f4096"
    )
    self.assertEqual(grid, (1, 2, 4))
    self.assertIsNone(vmem)

    # Non-default contract block_k=128 (qwen4b) is forwarded to
    # norm_matmul_parts rather than falling back to the kernel's bk=256 default.
    qwen4b = model_contracts.get_contract("qwen4b")
    gamma_4b = jax.ShapeDtypeStruct((2560,), jnp.bfloat16)
    w_q_4b = jax.ShapeDtypeStruct((2560, 1024), jnp.bfloat16)
    w_kv_4b = jax.ShapeDtypeStruct((2560, 256), jnp.bfloat16)
    name, grid, _ = _trace(
        lambda a, g, wq, wk, wv: canonical_vjp.fused_norm_matmul_split(
            a, g, (wq, wk, wv), norm_eps=_EPS, contract=qwen4b, interpret=True
        ),
        jax.ShapeDtypeStruct((4096, 2560), jnp.bfloat16),
        gamma_4b,
        w_q_4b,
        w_kv_4b,
        w_kv_4b,
    )
    self.assertEqual(
        name, "canon_norm_matmul_parts3_bm512_bn512_bk128x4_f2560"
    )
    self.assertEqual(grid, (8, 1, 5))

    # fused_gate_up_swiglu primal (emit=False, with norm): GN=3072 fits VMEM.
    x_train = jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)
    w_mlp = jax.ShapeDtypeStruct((4096, 3072), jnp.bfloat16)
    name, grid, vmem = _trace(
        lambda a, g, wg, wu: canonical_vjp.fused_gate_up_swiglu(
            a, wg, wu, gamma=g, norm_eps=_EPS, contract=qwen8b, interpret=True
        ),
        x_train,
        gamma,
        w_mlp,
        w_mlp,
    )
    self.assertIn("_norm_bm512_bn1024_gn3072_bk256x2", name)
    self.assertEqual(grid, (8, 1, 8))
    self.assertEqual(vmem, v5p_vmem_limit)

    # fused_gate_up_swiglu grad forward (emit=True, with norm): 3 outputs step
    # down to GN=1536 (BN=512, 2 column groups) so it stays within v5p VMEM.
    name, grid, vmem = _trace(
        jax.grad(
            lambda a, g, wg, wu: jnp.sum(
                canonical_vjp.fused_gate_up_swiglu(
                    a,
                    wg,
                    wu,
                    gamma=g,
                    norm_eps=_EPS,
                    contract=qwen8b,
                    interpret=True,
                ).astype(jnp.float32)
            ),
            argnums=(0, 1, 2, 3),
        ),
        x_train,
        gamma,
        w_mlp,
        w_mlp,
    )
    self.assertIn("_norm_bm512_bn512_gn1536_bk256x2", name)
    self.assertEqual(grid, (8, 2, 8))
    self.assertEqual(vmem, v5p_vmem_limit)

    # fused_gate_up_swiglu grad forward without norm: 3 outputs fit GN=3072.
    name, grid, vmem = _trace(
        jax.grad(
            lambda a, wg, wu: jnp.sum(
                canonical_vjp.fused_gate_up_swiglu(
                    a,
                    wg,
                    wu,
                    gamma=None,
                    norm_eps=_EPS,
                    contract=qwen8b,
                    interpret=True,
                ).astype(jnp.float32)
            ),
            argnums=(0, 1, 2),
        ),
        x_train,
        w_mlp,
        w_mlp,
    )
    self.assertIn("swiglu_bm512_bn1024_gn3072_bk256x2", name)
    self.assertEqual(grid, (8, 1, 8))
    self.assertEqual(vmem, v5p_vmem_limit)

    # Unvalidated TPU (`interpret=False` on TPU v4): `fused_tiles.plan` returns
    # `None`, so both fused ops keep contract tiles and `vmem_limit_bytes=None`.
    with mock.patch.object(
        jax, "devices", return_value=[mock.Mock(device_kind="TPU v4")]
    ):
      name, grid, vmem = _trace(
          lambda a, g, w: canonical_vjp.fused_norm_matmul(
              a, g, (w,), norm_eps=_EPS, contract=qwen8b, interpret=False
          ),
          x_train,
          gamma,
          w_qkv,
      )
      self.assertIn("_bm128_bn512_gn1536_bk256_f4096", name)
      self.assertEqual(grid, (32, 1, 16))
      self.assertIsNone(vmem)

      name, grid, vmem = _trace(
          lambda a, g, wg, wu: canonical_vjp.fused_gate_up_swiglu(
              a,
              wg,
              wu,
              gamma=g,
              norm_eps=_EPS,
              contract=qwen8b,
              interpret=False,
          ),
          x_train,
          gamma,
          w_mlp,
          w_mlp,
      )
      self.assertIn("_norm_bm128_bn1024_gn1024_bk256_k4096", name)
      self.assertEqual(grid, (32, 3, 16))
      self.assertIsNone(vmem)


if __name__ == "__main__":
  absltest.main()
