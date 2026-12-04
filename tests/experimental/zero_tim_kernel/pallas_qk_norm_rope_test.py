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
"""Tests for pallas_qk_norm_rope (CPU, Pallas interpret mode)."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import pallas_qk_norm_rope
from tunix.experimental.zero_tim_kernel import test_utils

_EPS = 1e-6
_H = pallas_qk_norm_rope.HEAD_DIM


def setUpModule():
  test_utils.configure_cpu()


def _operands(seed: int, rows: int, qh: int, kh: int):
  rng = np.random.default_rng(seed)
  q = test_utils.random_bf16(rng, (rows, qh * _H))
  k = test_utils.random_bf16(rng, (rows, kh * _H))
  gq = test_utils.random_bf16(rng, (_H,))
  gk = test_utils.random_bf16(rng, (_H,))
  positions = jnp.asarray(rng.integers(0, 4096, size=(rows,)), jnp.int32)
  return q, k, gq, gk, positions


def _rope_f64(x: np.ndarray, positions: np.ndarray, theta: float):
  half = _H // 2
  fraction = 2 * np.arange(half, dtype=np.float64) / _H
  angle = positions[:, None, None].astype(np.float64) / (theta**fraction)
  sin, cos = np.sin(angle), np.cos(angle)
  x1, x2 = x[..., :half], x[..., half:]
  return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _bwd_f64(x, gamma, cos_full, sin_signed, ct):
  """f64 `(dx, dgamma)` of `rope(rmsnorm(x) * gamma)` for one tensor."""
  r = int(x.shape[0])
  x64 = np.asarray(x, np.float64).reshape(r, -1, _H)
  ct64 = np.asarray(ct, np.float64).reshape(r, -1, _H)
  g64 = np.asarray(gamma, np.float64)
  cos = np.asarray(cos_full, np.float64)[:, None, :]
  sin = np.asarray(sin_signed, np.float64)[:, None, :]
  inv = 1.0 / np.sqrt((x64 * x64).mean(-1, keepdims=True) + _EPS)
  n = x64 * inv
  dy = ct64 * cos + np.roll(ct64 * sin, _H // 2, axis=-1)
  dg = (dy * n).sum(axis=(0, 1))
  dn = dy * g64
  dx = inv * (dn - n * (dn * n).mean(-1, keepdims=True))
  return dx.reshape(r, -1), dg


class QkNormRopeTest(parameterized.TestCase):

  @parameterized.parameters((5, 4, 2), (64, 2, 2), (300, 16, 8))
  def test_kernel_equals_replica_bitwise(self, rows, qh, kh):
    q, k, gq, gk, pos = _operands(rows, rows, qh, kh)
    cos, sin = pallas_qk_norm_rope.rope_tables(pos)
    got = pallas_qk_norm_rope.qk_norm_rope(
        q, k, gq, gk, cos, sin, epsilon=_EPS, interpret=True
    )
    want = pallas_qk_norm_rope.reference_qk_norm_rope(
        q, k, gq, gk, cos, sin, epsilon=_EPS
    )
    for g, w in zip(got, want):
      self.assertEqual(g.dtype, jnp.bfloat16)
      test_utils.assert_bitwise_equal(g, w)

  def test_rows_are_independent_of_the_row_count(self):
    q, k, gq, gk, pos = _operands(1, 260, 4, 2)
    cos, sin = pallas_qk_norm_rope.rope_tables(pos)
    full = pallas_qk_norm_rope.qk_norm_rope(
        q, k, gq, gk, cos, sin, epsilon=_EPS, interpret=True
    )
    self.assertEqual(cos.dtype, jnp.bfloat16)
    cos1, sin1 = pallas_qk_norm_rope.rope_tables(pos[7:8])
    one = pallas_qk_norm_rope.qk_norm_rope(
        q[7:8], k[7:8], gq, gk, cos1, sin1, epsilon=_EPS, interpret=True
    )
    test_utils.assert_bitwise_equal(cos1, cos[7:8])
    test_utils.assert_bitwise_equal(sin1, sin[7:8])
    for f, o in zip(full, one):
      test_utils.assert_bitwise_equal(o, f[7:8])

  def test_matches_float64_norm_then_rope(self):
    q, k, gq, gk, pos = _operands(3, 16, 2, 2)
    cos, sin = pallas_qk_norm_rope.rope_tables(pos, table_dtype=jnp.float32)
    got_q, _ = pallas_qk_norm_rope.qk_norm_rope(
        q, k, gq, gk, cos, sin, epsilon=_EPS, interpret=True
    )
    x = np.asarray(q, np.float64).reshape(16, 2, _H)
    rms = np.sqrt((x * x).mean(-1, keepdims=True) + _EPS)
    normed = x / rms * np.asarray(gq, np.float64)
    want = _rope_f64(normed, np.asarray(pos), 1_000_000.0)
    np.testing.assert_allclose(
        test_utils.as_f32(got_q).reshape(16, 2, _H), want, atol=6e-2, rtol=2e-2
    )

  def test_vjp_is_the_replica_vjp(self):
    q, k, gq, gk, pos = _operands(9, 24, 4, 2)
    cos, sin = pallas_qk_norm_rope.rope_tables(pos)
    rng = np.random.default_rng(10)
    cq = test_utils.random_bf16(rng, q.shape)
    ck = test_utils.random_bf16(rng, k.shape)

    def loss(fn):
      def f(a, b, ga, gb):
        oq, ok = fn(a, b, ga, gb)
        return jnp.sum(
            oq.astype(jnp.float32) * cq.astype(jnp.float32)
        ) + jnp.sum(ok.astype(jnp.float32) * ck.astype(jnp.float32))

      return f

    fused = lambda a, b, ga, gb: pallas_qk_norm_rope.qk_norm_rope_vjp(
        a, b, ga, gb, pos, epsilon=_EPS, interpret=True
    )
    replica = lambda a, b, ga, gb: pallas_qk_norm_rope.reference_qk_norm_rope(
        a, b, ga, gb, cos, sin, epsilon=_EPS
    )
    primal, _ = jax.vjp(fused, q, k, gq, gk)
    for p_, w_ in zip(
        primal,
        pallas_qk_norm_rope.qk_norm_rope(
            q, k, gq, gk, cos, sin, epsilon=_EPS, interpret=True
        ),
    ):
      test_utils.assert_bitwise_equal(p_, w_)
    got = jax.grad(loss(fused), argnums=(0, 1, 2, 3))(q, k, gq, gk)
    want = jax.grad(loss(replica), argnums=(0, 1, 2, 3))(q, k, gq, gk)
    # The Pallas backward keeps the intermediate cotangent in f32 where JAX's
    # transpose of the replica rounds it to bf16 at the `astype(bf16)`
    # boundary, so the two agree to bf16 rounding on `dq` / `dk`; `dgamma`
    # (a cancelling sum over rows) is checked against an f64 evaluation of
    # the same formulas instead.
    for g, w in zip(got[:2], want[:2]):
      self.assertEqual(g.dtype, w.dtype)
      np.testing.assert_allclose(
          test_utils.as_f32(g), test_utils.as_f32(w), rtol=2e-2, atol=2e-2
      )
    for g, x, gamma, ct in (
        (got[2], q, gq, cq),
        (got[3], k, gk, ck),
    ):
      self.assertEqual(g.dtype, jnp.bfloat16)
      _, dg64 = _bwd_f64(x, gamma, cos, sin, ct)
      np.testing.assert_allclose(
          test_utils.as_f32(g), dg64, rtol=1e-2, atol=1e-2 * np.abs(dg64).max()
      )

  def test_bwd_rows_match_across_row_counts_and_f64(self):
    q, k, gq, gk, pos = _operands(21, 300, 4, 2)
    cos, sin = pallas_qk_norm_rope.rope_tables(pos)
    rng = np.random.default_rng(22)
    cq = test_utils.random_bf16(rng, q.shape)
    ck = test_utils.random_bf16(rng, k.shape)
    full = pallas_qk_norm_rope.qk_norm_rope_bwd(
        q, k, gq, gk, cos, sin, cq, ck, epsilon=_EPS, interpret=True
    )
    rows = slice(5, 13)
    cos1, sin1 = pallas_qk_norm_rope.rope_tables(pos[rows])
    part = pallas_qk_norm_rope.qk_norm_rope_bwd(
        q[rows],
        k[rows],
        gq,
        gk,
        cos1,
        sin1,
        cq[rows],
        ck[rows],
        epsilon=_EPS,
        interpret=True,
    )
    # Gradients have no bitwise contract (and the interpret-mode lane
    # reductions may associate differently per block shape): rows of the
    # 8-row and the 256-row program agree to bf16 rounding.
    for p_, f_ in zip(part[:2], full[:2]):
      np.testing.assert_allclose(
          test_utils.as_f32(p_),
          test_utils.as_f32(f_[rows]),
          rtol=1e-2,
          atol=1e-2,
      )
    for dx, dg, x, gamma, ct in (
        (full[0], full[2], q, gq, cq),
        (full[1], full[3], k, gk, ck),
    ):
      dx64, dg64 = _bwd_f64(x, gamma, cos, sin, ct)
      np.testing.assert_allclose(
          test_utils.as_f32(dx), dx64, rtol=2e-2, atol=2e-2
      )
      np.testing.assert_allclose(
          test_utils.as_f32(dg),
          dg64,
          rtol=1e-2,
          atol=1e-2 * np.abs(dg64).max(),
      )
    with self.assertRaises(ValueError):
      pallas_qk_norm_rope.qk_norm_rope_bwd(
          q,
          k,
          gq,
          gk,
          cos,
          sin,
          cq.astype(jnp.float32),
          ck,
          epsilon=_EPS,
          interpret=True,
      )

  def test_rejects_bad_operands(self):
    q, k, gq, gk, pos = _operands(2, 8, 2, 2)
    cos, sin = pallas_qk_norm_rope.rope_tables(pos)
    for bad in (
        dict(q=q[:, :100]),
        dict(k=k[:4]),
        dict(q_gamma=gq.astype(jnp.float32)),
        dict(cos_full=cos[:4]),
        dict(sin_signed=sin.astype(jnp.float16)),
    ):
      args = dict(
          q=q, k=k, q_gamma=gq, k_gamma=gk, cos_full=cos, sin_signed=sin
      )
      args.update(bad)
      with self.assertRaises(ValueError):
        pallas_qk_norm_rope.qk_norm_rope(**args, epsilon=_EPS, interpret=True)


if __name__ == "__main__":
  absltest.main()
