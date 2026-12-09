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
"""Tests for pallas_gate_up_swiglu (CPU, Pallas interpret mode)."""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import pallas_gate_up_swiglu
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import pallas_norm_matmul
from tunix.experimental.zero_tim_kernel import pallas_swiglu
from tunix.experimental.zero_tim_kernel import test_utils

_EPS = 1e-6


def setUpModule():
  test_utils.configure_cpu()


def _chain(x, w_gate, w_up, gamma, **tiles):
  """The three-kernel chain the fused kernel must reproduce."""
  w = jnp.concatenate([w_gate, w_up], axis=1)
  if gamma is None:
    gu = pallas_matmul.matmul(x, w, interpret=True, **tiles)
  else:
    gu = pallas_norm_matmul.norm_matmul(
        x, gamma, w, epsilon=_EPS, interpret=True, **tiles
    )
  f = int(w_gate.shape[1])
  gate, up = gu[:, :f], gu[:, f:]
  return pallas_swiglu.swiglu(gate, up, interpret=True), gate, up


class GateUpSwigluTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("matmul", False, 128, 512, 256),
      ("norm_matmul", True, 128, 512, 256),
      ("norm_matmul_wide", True, 256, 256, 1024),
  )
  def test_equals_three_kernel_chain_on_exact_operands(
      self, with_norm, m, k, f
  ):
    # Exact operands keep every K-block sum exact, so the column tiles of the
    # chain (`[W_gate | W_up]`, 2F columns) and of the fused kernel (F
    # columns per weight) cannot change a bit even in interpret mode.
    rng = np.random.default_rng(m + k + f)
    x = test_utils.exact_bf16(rng, (m, k))
    w_gate = test_utils.exact_bf16(rng, (k, f))
    w_up = test_utils.exact_bf16(rng, (k, f))
    gamma = jnp.ones((k,), jnp.bfloat16) if with_norm else None
    act, gate, up = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
        x,
        w_gate,
        w_up,
        gamma=gamma,
        epsilon=_EPS,
        interpret=True,
    )
    want_act, want_gate, want_up = _chain(x, w_gate, w_up, gamma)
    test_utils.assert_bitwise_equal(gate, want_gate)
    test_utils.assert_bitwise_equal(up, want_up)
    test_utils.assert_bitwise_equal(act, want_act)

  @parameterized.parameters(False, True)
  def test_emit_gate_up_does_not_change_the_activation(self, with_norm):
    rng = np.random.default_rng(7)
    x = test_utils.random_bf16(rng, (64, 512))
    w_gate = test_utils.random_bf16(rng, (512, 768), scale=0.05)
    w_up = test_utils.random_bf16(rng, (512, 768), scale=0.05)
    gamma = test_utils.random_bf16(rng, (512,)) if with_norm else None
    kwargs = dict(gamma=gamma, epsilon=_EPS, interpret=True, block_m=64)
    act = pallas_gate_up_swiglu.gate_up_swiglu(x, w_gate, w_up, **kwargs)
    act2, gate, up = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
        x, w_gate, w_up, **kwargs
    )
    test_utils.assert_bitwise_equal(act2, act)
    test_utils.assert_bitwise_equal(
        act, pallas_swiglu.canonical_swiglu(gate, up)
    )
    want_act, _, _ = _chain(x, w_gate, w_up, gamma, block_m=64)
    np.testing.assert_allclose(
        test_utils.as_f32(act),
        test_utils.as_f32(want_act),
        atol=2e-2,
        rtol=2e-2,
    )

  @parameterized.parameters(
      (False, 512, 1024, 3072, 2),
      (True, 512, 512, 1536, 2),
      (True, 8, 512, 1536, 4),
      (False, 256, 1536, 1536, 1),
  )
  def test_group_n_and_k_steps_are_bitwise_neutral(
      self, with_norm, block_m, block_n, group_n, k_steps
  ):
    # Exact operands (see above): the planned tiles of `fused_tiles` and the
    # pre-P3 tiles agree bit for bit; the TPU sweep checks random operands.
    rng = np.random.default_rng(block_m + group_n + k_steps)
    m = max(block_m, 8)
    x = test_utils.exact_bf16(rng, (m, 1024))
    w_gate = test_utils.exact_bf16(rng, (1024, 3072))
    w_up = test_utils.exact_bf16(rng, (1024, 3072))
    gamma = jnp.ones((1024,), jnp.bfloat16) if with_norm else None
    kwargs = dict(gamma=gamma, epsilon=_EPS, interpret=True)
    want = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
        x, w_gate, w_up, block_m=min(m, 128), **kwargs
    )
    got = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
        x,
        w_gate,
        w_up,
        block_m=block_m,
        block_n=block_n,
        group_n=group_n,
        k_steps=k_steps,
        vmem_limit_bytes=48 << 20,
        **kwargs,
    )
    for g, w in zip(got, want):
      test_utils.assert_bitwise_equal(g, w)

  def test_explicit_group_n_with_default_block_n_avoids_incompatible_promotion(
      self,
  ):
    rng = np.random.default_rng(17)
    x = test_utils.exact_bf16(rng, (8, 512))
    w_gate = test_utils.exact_bf16(rng, (512, 1536))
    w_up = test_utils.exact_bf16(rng, (512, 1536))
    want = pallas_gate_up_swiglu.gate_up_swiglu(
        x, w_gate, w_up, block_m=8, interpret=True
    )
    for group_n, expected_bn in ((768, 256), (1536, 512)):
      with mock.patch.object(
          pallas_gate_up_swiglu.pl,
          "pallas_call",
          wraps=pallas_gate_up_swiglu.pl.pallas_call,
      ) as spy:
        got = pallas_gate_up_swiglu.gate_up_swiglu(
            x, w_gate, w_up, block_m=8, group_n=group_n, interpret=True
        )
      self.assertLen(spy.call_args_list, 1)
      self.assertIn(
          f"_bn{expected_bn}_gn{group_n}_",
          spy.call_args_list[0].kwargs["name"],
      )
      test_utils.assert_bitwise_equal(got, want)

  def test_rows_are_batch_invariant(self):
    # Exact operands: in interpret mode the CPU dot's internal order may
    # depend on `M`; the TPU kernel is `M`-invariant by construction (the
    # model-level TPU tests check that on real hardware).
    rng = np.random.default_rng(3)
    x = test_utils.exact_bf16(rng, (128, 256))
    w_gate = test_utils.exact_bf16(rng, (256, 512))
    w_up = test_utils.exact_bf16(rng, (256, 512))
    gamma = jnp.ones((256,), jnp.bfloat16)
    full = pallas_gate_up_swiglu.gate_up_swiglu(
        x, w_gate, w_up, gamma=gamma, epsilon=_EPS, interpret=True
    )
    head = pallas_gate_up_swiglu.gate_up_swiglu(
        x[:8],
        w_gate,
        w_up,
        gamma=gamma,
        epsilon=_EPS,
        interpret=True,
        block_m=8,
    )
    test_utils.assert_bitwise_equal(head, full[:8])

  def test_column_groups_bound_vmem(self):
    rng = np.random.default_rng(5)
    x = test_utils.random_bf16(rng, (8, 256))
    w = test_utils.random_bf16(rng, (256, 6144), scale=0.05)
    grids = []
    names = []
    real_pallas_call = pallas_gate_up_swiglu.pl.pallas_call

    def spy(*args, **kwargs):
      grids.append(kwargs["grid_spec"].grid)
      names.append(kwargs["name"])
      return real_pallas_call(*args, **kwargs)

    with mock.patch.object(
        pallas_gate_up_swiglu.pl, "pallas_call", side_effect=spy
    ):
      act = pallas_gate_up_swiglu.gate_up_swiglu(
          x, w, w, interpret=True, block_m=8
      )
    self.assertEqual(jnp.shape(act), (8, 6144))
    # Two accumulators halve the `MAX_GROUP_N = 3072` cap to 1536, so with
    # `block_n` promoted to `1024`, `group_n = column_group_width(6144, 1024,
    # 1536) = 1024` (`6144 // 1024 = 6` column groups; an uncapped 3072 cap
    # would pick `group_n = 3072`, 2 groups).
    self.assertEqual(
        pallas_norm_matmul.column_group_width(
            6144, 512, pallas_norm_matmul.MAX_GROUP_N // 2
        ),
        1536,
    )
    self.assertEqual(grids, [(1, 6144 // 1024, 1)])
    self.assertIn("_gn1024_", names[0])

  @parameterized.parameters(False, True)
  def test_k_steps_preserves_ascending_subblock_order(self, with_norm):
    # Case 1 (k_steps=4, 1 slab): sub-blocks 0/1/2 = +0.5/+2^24/-2^24 catches a
    # reversed inner loop: ascending gives ((0.5 + 2^24) - 2^24) == 0.0,
    # descending gives ((-2^24 + 2^24) + 0.5) == 0.5.
    # Case 2 (k_steps=2, 2 slabs): sub-blocks 0/2/3 = +0.5/+2^24/-2^24 catches
    # a hoisted per-slab partial sum or merged slab dot: sequential accumulation
    # into `acc` gives ((0.5 + 2^24) - 2^24) == 0.0, whereas summing slab 1
    # first gives 0.5 + (2^24 - 2^24) == 0.5.
    x = jnp.ones((8, 1024), jnp.bfloat16)
    gamma = jnp.ones((1024,), jnp.bfloat16) if with_norm else None
    kwargs = dict(
        gamma=gamma,
        epsilon=_EPS,
        interpret=True,
        block_m=8,
        block_n=256,
        block_k=256,
        group_n=256,
    )
    for k_steps, pos_row, neg_row in ((4, 256, 512), (2, 512, 768)):
      with self.subTest(k_steps=k_steps):
        w = (
            jnp.zeros((1024, 256), jnp.bfloat16)
            .at[0, :]
            .set(jnp.bfloat16(0.5))
            .at[pos_row, :]
            .set(jnp.bfloat16(16777216.0))
            .at[neg_row, :]
            .set(jnp.bfloat16(-16777216.0))
        )
        ks1 = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
            x, w, w, k_steps=1, **kwargs
        )
        got_ks = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
            x, w, w, k_steps=k_steps, **kwargs
        )
        for got, want in zip(got_ks, ks1):
          test_utils.assert_bitwise_equal(got, want)
          np.testing.assert_array_equal(np.asarray(got, np.float32), 0.0)

  def test_rejects_bad_group_n_and_k_steps(self):
    x = jnp.zeros((8, 512), jnp.bfloat16)
    w = jnp.zeros((512, 1536), jnp.bfloat16)
    # (group_n, k_steps) with block_n=512, F=1536, K=512, block_k=256:
    # covers non-positive group_n, group_n % block_n != 0, F % group_n != 0,
    # non-positive k_steps, and K % (block_k * k_steps) != 0.
    for group_n, k_steps in (
        (0, 1),
        (-512, 1),
        (768, 1),
        (1024, 1),
        (None, 0),
        (None, -1),
        (None, 4),
    ):
      with self.assertRaises(ValueError, msg=f"{group_n=} {k_steps=}"):
        pallas_gate_up_swiglu.gate_up_swiglu(
            x,
            w,
            w,
            interpret=True,
            block_m=8,
            block_n=512,
            group_n=group_n,
            k_steps=k_steps,
        )

  @parameterized.named_parameters(
      ("rank", (128, 256, 1), (256, 256)),
      ("k_mismatch", (128, 128), (256, 256)),
      ("m_not_tiled", (100, 256), (256, 256)),
  )
  def test_rejects(self, x_shape, w_shape):
    with self.assertRaises(ValueError):
      pallas_gate_up_swiglu.gate_up_swiglu(
          jnp.zeros(x_shape, jnp.bfloat16),
          jnp.zeros(w_shape, jnp.bfloat16),
          jnp.zeros(w_shape, jnp.bfloat16),
          interpret=True,
      )


class FusedGateUpSwigluVjpTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.contract = model_contracts.find_contract(hidden_size=4096, tp_size=4)

  def _reference(self, x, gamma, w_gate, w_up):
    if gamma is None:
      gu = canonical_vjp.fused_matmul(
          x, (w_gate, w_up), contract=self.contract, interpret=True
      )
    else:
      gu = canonical_vjp.fused_norm_matmul(
          x,
          gamma,
          (w_gate, w_up),
          norm_eps=_EPS,
          contract=self.contract,
          interpret=True,
      )
    f = int(w_gate.shape[1])
    return canonical_vjp.swiglu(
        gu[:, :f],
        gu[:, f:],
        forward=lambda g, u: pallas_swiglu.swiglu(g, u, interpret=True),
    )

  @parameterized.named_parameters(
      ("matmul_m5_plain1", False, 5, "1"),
      ("matmul_m5_plain0", False, 5, "0"),
      ("norm_matmul_m5_plain1", True, 5, "1"),
      ("norm_matmul_m5_plain0", True, 5, "0"),
      ("norm_matmul_m130_plain1", True, 130, "1"),
      ("norm_matmul_m130_plain0", True, 130, "0"),
  )
  def test_forward_and_gradients_match_the_unfused_coats(
      self, with_norm, m, plain_vjp
  ):
    with mock.patch.dict(os.environ, {canonical_vjp.PLAIN_VJP_ENV: plain_vjp}):
      self._check_forward_and_gradients(with_norm, m)

  def _check_forward_and_gradients(self, with_norm, m):
    rng = np.random.default_rng(11 + m)
    x = test_utils.random_bf16(rng, (m, 512))
    w_gate = test_utils.random_bf16(rng, (512, 768), scale=0.05)
    w_up = test_utils.random_bf16(rng, (512, 768), scale=0.05)
    gamma = test_utils.random_bf16(rng, (512,)) if with_norm else None
    cot = test_utils.random_bf16(rng, (m, 768))

    def fused(x_, g_, wg_, wu_):
      return canonical_vjp.fused_gate_up_swiglu(
          x_,
          wg_,
          wu_,
          gamma=g_,
          norm_eps=_EPS,
          contract=self.contract,
          interpret=True,
      )

    def loss(fn, *args):
      return jnp.sum(fn(*args).astype(jnp.float32) * cot.astype(jnp.float32))

    out = fused(x, gamma, w_gate, w_up)
    ref = self._reference(x, gamma, w_gate, w_up)
    self.assertEqual(out.shape, (m, 768))
    np.testing.assert_allclose(
        test_utils.as_f32(out), test_utils.as_f32(ref), atol=2e-2, rtol=2e-2
    )
    # The training forward (fwd rule) is the inference forward, bit for bit.
    primal, _ = jax.vjp(fused, x, gamma, w_gate, w_up)
    test_utils.assert_bitwise_equal(primal, out)

    argnums = (0, 1, 2, 3) if with_norm else (0, 2, 3)
    got = jax.grad(lambda *a: loss(fused, *a), argnums=argnums)(
        x, gamma, w_gate, w_up
    )
    # Under `jax.checkpoint`, `optimize_remat=True` emits 1-output
    # `gate_up_swiglu` in outer forward and 3-output
    # `gate_up_swiglu_with_projections` once in remat backward (2 launches
    # total) with bitwise-identical gradients.
    remat_fused = jax.checkpoint(fused)
    remat_traced = jax.checkpoint(
        lambda x_, g_, wg_, wu_: canonical_vjp.fused_gate_up_swiglu(
            x_,
            wg_,
            wu_,
            gamma=g_,
            norm_eps=_EPS,
            contract=self.contract,
            interpret=False,
        )
    )
    closed = jax.make_jaxpr(
        jax.grad(lambda *a: loss(remat_traced, *a), argnums=argnums)
    )(x, gamma, w_gate, w_up)
    out_counts = []

    def _collect_pallas_calls(jaxpr):
      for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
          out_counts.append(len(eqn.outvars))
        for val in eqn.params.values():
          sub = getattr(val, "jaxpr", val)
          if hasattr(sub, "eqns"):
            _collect_pallas_calls(sub)

    _collect_pallas_calls(closed.jaxpr)
    self.assertEqual(out_counts, [1, 3])
    got_rc = jax.grad(lambda *a: loss(remat_fused, *a), argnums=argnums)(
        x, gamma, w_gate, w_up
    )
    want = jax.grad(lambda *a: loss(self._reference, *a), argnums=argnums)(
        x, gamma, w_gate, w_up
    )
    for g, r in zip(got, got_rc):
      test_utils.assert_bitwise_equal(g, r)
    for g, w in zip(got, want):
      self.assertEqual(g.shape, w.shape)
      g32, w32 = test_utils.as_f32(g), test_utils.as_f32(w)
      cos = float(
          (g32 * w32).sum() / (np.linalg.norm(g32) * np.linalg.norm(w32))
      )
      self.assertGreater(cos, 0.999)
      ratio = float(np.linalg.norm(g32) / np.linalg.norm(w32))
      self.assertAlmostEqual(ratio, 1.0, delta=0.02)

  def test_norm_prologue_pullback_uses_plain_rmsnorm_vjp(self):
    m = 12
    rng = np.random.default_rng(31)
    x = test_utils.random_bf16(rng, (m, 512), scale=2.0)
    gamma = test_utils.random_bf16(rng, (512,))
    w_gate = test_utils.random_bf16(rng, (512, 768), scale=0.05)
    w_up = test_utils.random_bf16(rng, (512, 768), scale=0.05)
    cot = test_utils.random_bf16(rng, (m, 768))

    def fused(x_, g_, wg_, wu_):
      return canonical_vjp.fused_gate_up_swiglu(
          x_,
          wg_,
          wu_,
          gamma=g_,
          norm_eps=_EPS,
          contract=self.contract,
          interpret=True,
      )

    def norm(a, g):
      return canonical_vjp.plain_rmsnorm(a, g, epsilon=_EPS)

    # The composed backward of the coat, written out: the kernel's own bf16
    # (gate, up) feed the SwiGLU pullback, the RMSNorm pullback is `norm`'s.
    _, gate, up = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
        jnp.pad(x, ((0, 16 - m), (0, 0))),
        w_gate,
        w_up,
        gamma=gamma,
        epsilon=_EPS,
        interpret=True,
        block_m=16,
        block_n=self.contract.block_n,
        block_k=self.contract.block_k,
    )
    gate, up = gate[:m], up[:m]
    _, swiglu_pullback = jax.vjp(canonical_vjp.canonical_swiglu, gate, up)
    d_gate, d_up = swiglu_pullback(cot)
    h, norm_pullback = jax.vjp(norm, x, gamma)
    dh_g, want_dwg = canonical_vjp.plain_matmul_pullback(h, w_gate, d_gate)
    dh_u, want_dwu = canonical_vjp.plain_matmul_pullback(h, w_up, d_up)
    dh = (dh_g.astype(jnp.float32) + dh_u.astype(jnp.float32)).astype(h.dtype)
    want_dx, want_dg = norm_pullback(dh)

    with mock.patch.dict(os.environ, {canonical_vjp.PLAIN_VJP_ENV: "1"}):
      out, pullback = jax.vjp(fused, x, gamma, w_gate, w_up)
      inference = fused(x, gamma, w_gate, w_up)
      got_grads = pullback(cot)
    test_utils.assert_bitwise_equal(out, inference)
    for got, want in zip(got_grads, (want_dx, want_dg, want_dwg, want_dwu)):
      test_utils.assert_bitwise_equal(got, want)


if __name__ == "__main__":
  absltest.main()
