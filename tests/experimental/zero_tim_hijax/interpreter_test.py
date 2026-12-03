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
"""Hermetic CPU unit tests for the Zero-TIM jaxpr interpreter, rules, and utils."""

from __future__ import annotations

from unittest import mock

from absl.testing import absltest
import jax
from jax import core
from jax import lax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_hijax import intercept
from tunix.experimental.zero_tim_hijax import primitives
from tunix.experimental.zero_tim_hijax.utils import common


def _canonicalize_cpu(fn):
  """Runs `_build_canonical_jaxpr` on CPU without the TPU-only guard."""

  def wrapped(*args):
    closed = jax.make_jaxpr(fn)(*args)
    canon = intercept._build_canonical_jaxpr(closed.jaxpr, closed.consts)
    outs = core.eval_jaxpr(canon.jaxpr, canon.consts, *args)
    return outs[0] if len(outs) == 1 else tuple(outs)

  return wrapped


class CheckCanonicalTest(absltest.TestCase):

  def test_allows_elementwise_float_ops(self):
    fn = lambda x: jnp.exp(x * 2.0 + 1.0)
    x = jnp.array([0.5, -1.0, 2.0], dtype=jnp.float32)
    np.testing.assert_allclose(_canonicalize_cpu(fn)(x), fn(x), atol=1e-6)

  def test_allows_integer_order_sensitive_ops(self):
    fn = lambda x: jnp.prod(x, axis=-1)
    x = jnp.array([2, 3, 4], dtype=jnp.int32)
    np.testing.assert_array_equal(_canonicalize_cpu(fn)(x), fn(x))

  def test_rejects_float_order_sensitive_ops(self):
    fn = lambda x: jnp.prod(x, axis=-1)
    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    with self.assertRaisesRegex(NotImplementedError, 'reduce_prod'):
      _canonicalize_cpu(fn)(x)

  def test_rejects_complex_order_sensitive_ops(self):
    fn = lambda x: jnp.prod(x, axis=-1)
    x = jnp.array([1.0 + 2.0j, 3.0 - 1.0j], dtype=jnp.complex64)
    with self.assertRaisesRegex(NotImplementedError, 'reduce_prod'):
      _canonicalize_cpu(fn)(x)


class RulesTest(absltest.TestCase):

  def test_cond(self):
    fn = lambda pred, x: lax.cond(pred, lambda a: a + 1.0, lambda a: a * 2.0, x)
    x = jnp.array([3.0, 4.0], dtype=jnp.float32)
    np.testing.assert_allclose(
        _canonicalize_cpu(fn)(jnp.bool_(True), x), jnp.array([4.0, 5.0])
    )
    np.testing.assert_allclose(
        _canonicalize_cpu(fn)(jnp.bool_(False), x), jnp.array([6.0, 8.0])
    )

  def test_while_with_carry_and_closed_consts(self):
    def fn(limit, step, init):
      return lax.while_loop(
          lambda carry: carry < limit,
          lambda carry: carry + step,
          init,
      )

    out = _canonicalize_cpu(fn)(jnp.float32(10.0), jnp.float32(2.5), jnp.float32(0.0))
    np.testing.assert_allclose(out, jnp.float32(10.0))

  def test_scan(self):
    def fn(init, xs):
      return lax.scan(lambda c, x: (c + x, c + x), init, xs)

    init = jnp.float32(0.0)
    xs = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    carry, ys = _canonicalize_cpu(fn)(init, xs)
    np.testing.assert_allclose(carry, jnp.float32(6.0))
    np.testing.assert_allclose(ys, jnp.array([1.0, 3.0, 6.0]))

  def test_jit(self):
    inner = jax.jit(lambda x, y: (x + y) / 2.0)
    x = jnp.ones((2, 4), dtype=jnp.float32)
    y = jnp.full((2, 4), 2.0, dtype=jnp.float32)
    np.testing.assert_allclose(_canonicalize_cpu(inner)(x, y), inner(x, y))

  def test_custom_jvp_preserves_tangent_and_grad(self):
    @jax.custom_jvp
    def f(x):
      return x * x

    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (t,) = primals, tangents
      return f(x), t * 7.0

    x = jnp.array([3.0, -2.0], dtype=jnp.float32)
    t = jnp.array([1.0, 2.0], dtype=jnp.float32)
    canon_f = _canonicalize_cpu(f)
    p, dt = jax.jvp(canon_f, (x,), (t,))
    np.testing.assert_allclose(p, jnp.array([9.0, 4.0]))
    np.testing.assert_allclose(dt, jnp.array([7.0, 14.0]))
    np.testing.assert_allclose(
        jax.grad(lambda a: jnp.sum(canon_f(a)))(x), jnp.array([7.0, 7.0])
    )

  def test_custom_jvp_symbolic_zeros(self):
    @jax.custom_jvp
    def f(x, y):
      return x + y

    @f.defjvp
    def f_jvp(primals, tangents):
      x, y = primals
      tx, ty = tangents
      out_t = 5.0 * tx if type(tx).__name__ != 'SymbolicZero' else ty
      return f(x, y), out_t

    f.defjvp(f_jvp, symbolic_zeros=True)
    x = jnp.float32(2.0)
    y = jnp.float32(3.0)
    canon_f = _canonicalize_cpu(f)
    self.assertAlmostEqual(float(jax.grad(canon_f, argnums=0)(x, y)), 5.0)
    self.assertAlmostEqual(float(jax.grad(canon_f, argnums=1)(x, y)), 1.0)

  def test_custom_vjp_preserves_backward(self):
    @jax.custom_vjp
    def f(x):
      return x * x

    def f_fwd(x):
      return f(x), (x,)

    def f_bwd(res, g):
      del res
      return (g * 11.0,)

    f.defvjp(f_fwd, f_bwd)
    x = jnp.array([2.0, 3.0], dtype=jnp.float32)
    canon_f = _canonicalize_cpu(f)
    np.testing.assert_allclose(canon_f(x), jnp.array([4.0, 9.0]))
    np.testing.assert_allclose(
        jax.grad(lambda a: jnp.sum(canon_f(a)))(x), jnp.array([11.0, 11.0])
    )

  def test_custom_vjp_rejects_diff_through_closed_over_const(self):
    def outer(c, x):
      @jax.custom_vjp
      def f(a):
        return a * c

      f.defvjp(lambda a: (a * c, ()), lambda _, g: (g,))
      return jnp.sum(f(x))

    c = jnp.float32(3.0)
    x = jnp.array([1.0, 2.0], dtype=jnp.float32)
    canon_outer = _canonicalize_cpu(outer)
    with self.assertRaisesRegex(ValueError, 'closed-over'):
      jax.grad(canon_outer, argnums=0)(c, x)

  def test_remat(self):
    fn = jax.checkpoint(lambda x: jnp.sum(x * x, axis=-1))
    x = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    canon_fn = _canonicalize_cpu(fn)
    np.testing.assert_allclose(canon_fn(x), fn(x))
    np.testing.assert_allclose(
        jax.grad(lambda a: jnp.sum(canon_fn(a)))(x), 2.0 * x
    )

  def test_transpose_folded_into_dot(self):
    def fn(x, w):
      return x @ w.T

    seen_dns = []

    def fake_canon_dot(lhs, rhs, dimension_numbers, **kwargs):
      del kwargs
      seen_dns.append(dimension_numbers)
      return lax.dot_general(lhs, rhs, dimension_numbers)

    x = jnp.ones((2, 128), dtype=jnp.float32)
    w = jnp.arange(3 * 128, dtype=jnp.float32).reshape(3, 128)
    with mock.patch.object(primitives, 'canon_dot_general', fake_canon_dot):
      out = _canonicalize_cpu(fn)(x, w)
    # rhs contracting axis should be folded from 0 (on w.T) to 1 (on w).
    self.assertEqual(seen_dns, [(((1,), (1,)), ((), ()))])
    np.testing.assert_allclose(out, fn(x, w))


class CommonUtilsTest(absltest.TestCase):

  def test_fold_transpose_preserves_free_axis_order(self):
    src = common.TrackedVal(jnp.zeros((3, 128), dtype=jnp.float32))
    t = common.TrackedVal(jnp.zeros((128, 3), dtype=jnp.float32), (src, (1, 0)))
    folded, c, b = common.fold_transpose(t, contracting=(0,), batch=())
    self.assertIs(folded, src)
    self.assertEqual(c, (1,))
    self.assertEqual(b, ())

  def test_fold_transpose_skips_non_128_minor_axis(self):
    src = common.TrackedVal(jnp.zeros((3, 4), dtype=jnp.float32))
    t = common.TrackedVal(jnp.zeros((4, 3), dtype=jnp.float32), (src, (1, 0)))
    folded, c, b = common.fold_transpose(t, contracting=(0,), batch=())
    self.assertIs(folded, t)
    self.assertEqual(c, (0,))
    self.assertEqual(b, ())

  def test_fold_transpose_rejects_reordered_free_axes(self):
    src = common.TrackedVal(jnp.zeros((2, 3, 128), dtype=jnp.float32))
    t = common.TrackedVal(
        jnp.zeros((128, 3, 2), dtype=jnp.float32), (src, (2, 1, 0))
    )
    folded, c, b = common.fold_transpose(t, contracting=(0,), batch=())
    self.assertIs(folded, t)
    self.assertEqual(c, (0,))
    self.assertEqual(b, ())

  def test_reshape_transpose_of_merges_consecutive_runs(self):
    src = common.TrackedVal(jnp.zeros((2, 3, 4, 5), dtype=jnp.float32))
    t = common.TrackedVal(
        jnp.zeros((2, 5, 3, 4), dtype=jnp.float32), (src, (0, 3, 1, 2))
    )
    res = common.reshape_transpose_of(t, (2, 5, 12))
    self.assertIsNotNone(res)
    new_src, perm = res
    self.assertEqual(jax.typeof(new_src.val).shape, (2, 12, 5))
    self.assertEqual(perm, (0, 2, 1))

  def test_reshape_transpose_of_returns_none_for_non_consecutive(self):
    src = common.TrackedVal(jnp.zeros((2, 3, 4), dtype=jnp.float32))
    t = common.TrackedVal(
        jnp.zeros((2, 4, 3), dtype=jnp.float32), (src, (0, 2, 1))
    )
    self.assertIsNone(common.reshape_transpose_of(t, (2, 12)))

  def test_active_mesh_rejects_explicit_axis(self):
    mesh = jax.sharding.AbstractMesh(
        (1,), ('data',), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    with jax.sharding.use_abstract_mesh(mesh):
      with self.assertRaisesRegex(ValueError, 'Auto axes only'):
        common.active_mesh()


class SimplePrimitivesTest(absltest.TestCase):

  def test_canon_sum_arbitrary_axes_odd_length_and_grad(self):
    # Non-power-of-2 length (7) exercises odd-element carry halving in tree_sum.
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.standard_normal((8, 7, 5)), dtype=jnp.float32)
    canon = jax.jit(lambda a: primitives.canon_sum(a, axes=(1, 2)))
    # Bitwise batch invariance: same slice, different batch sizes.
    np.testing.assert_array_equal(canon(x[:2]), canon(x)[:2])
    np.testing.assert_allclose(canon(x), x.sum(axis=(1, 2)), atol=1e-5)
    # Canonical path must not lower to XLA's `reduce` instruction.
    self.assertNotIn('reduce(', canon.lower(x).as_text(dialect='hlo'))
    g = jax.jit(jax.grad(lambda a: canon(a).sum()))(x)
    np.testing.assert_allclose(g, jnp.ones_like(x), atol=0.0)

  def test_canon_sum_default_empty_complex_and_invalid_axes(self):
    x = jnp.arange(10, dtype=jnp.float32).reshape(2, 5)
    np.testing.assert_allclose(
        jax.jit(primitives.canon_sum)(x), x.sum(axis=-1), atol=1e-5
    )
    empty = jnp.zeros((2, 0, 3), dtype=jnp.float32)
    out_empty = jax.jit(lambda a: primitives.canon_sum(a, axes=(1,)))(empty)
    self.assertEqual(out_empty.shape, (2, 3))
    np.testing.assert_array_equal(out_empty, jnp.zeros((2, 3), jnp.float32))
    xc = jnp.array([[1.0 + 2.0j, 3.0 - 1.0j, 0.5 + 0.5j]], dtype=jnp.complex64)
    canon_c = jax.jit(lambda a: primitives.canon_sum(a, axes=(-1,)))
    np.testing.assert_allclose(canon_c(xc), xc.sum(axis=-1), atol=1e-6)
    self.assertNotIn('reduce(', canon_c.lower(xc).as_text(dialect='hlo'))
    with self.assertRaisesRegex(ValueError, 'out of bounds'):
      primitives.canon_sum(x, axes=(5,))
    with self.assertRaisesRegex(ValueError, 'duplicate axis'):
      primitives.canon_sum(x, axes=(1, -1))
    with self.assertRaisesRegex(ValueError, 'out of bounds'):
      primitives.canon_sum(jnp.float32(1.0), axes=(0,))

  def test_canon_sum_integer_passthrough(self):
    x = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)
    out = jax.jit(lambda a: primitives.canon_sum(a, axes=(1,)))(x)
    np.testing.assert_array_equal(out, x.sum(axis=1))

  def test_canon_cumsum_float_reverse_complex_and_int(self):
    rng = np.random.default_rng(43)
    xf = jnp.asarray(rng.standard_normal((8, 7)), dtype=jnp.float32)
    for rev in (False, True):
      canon = jax.jit(
          lambda a, r=rev: primitives.canon_cumsum(a, axis=-1, reverse=r)
      )
      np.testing.assert_array_equal(canon(xf[:2]), canon(xf)[:2])
      np.testing.assert_allclose(
          canon(xf), lax.cumsum(xf, axis=1, reverse=rev), atol=1e-5
      )
      self.assertNotIn('reduce-window', canon.lower(xf).as_text(dialect='hlo'))
    xi = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    np.testing.assert_array_equal(
        jax.jit(lambda a: primitives.canon_cumsum(a, axis=-1))(xi),
        jnp.cumsum(xi, axis=-1),
    )
    with self.assertRaisesRegex(ValueError, 'out of bounds'):
      primitives.canon_cumsum(xf, axis=5)

  def test_canon_div_barrier_only_for_inexact(self):
    xf = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    canon_f = jax.jit(lambda a: primitives.canon_div(a, 3.0))
    np.testing.assert_allclose(canon_f(xf), xf / jnp.float32(3.0), atol=1e-6)
    self.assertIn('opt-barrier', canon_f.lower(xf).as_text(dialect='hlo'))
    xi = jnp.array([6, 9, 12], dtype=jnp.int32)
    canon_i = jax.jit(lambda a: primitives.canon_div(a, 3))
    np.testing.assert_array_equal(canon_i(xi), lax.div(xi, jnp.int32(3)))
    self.assertNotIn('opt-barrier', canon_i.lower(xi).as_text(dialect='hlo'))

  def test_rules_dispatch_sum_cumsum_div(self):
    def fn(x):
      return jnp.sum(jnp.cumsum(x, axis=-1) / 3.0, axis=-1)

    x = jnp.arange(15, dtype=jnp.float32).reshape(3, 5)
    np.testing.assert_allclose(_canonicalize_cpu(fn)(x), fn(x), atol=1e-5)


if __name__ == '__main__':
  absltest.main()
