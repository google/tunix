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

import types
from unittest import mock

from absl.testing import absltest
import jax
from jax import core
from jax import lax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_hijax import intercept
from tunix.experimental.zero_tim_hijax import primitives
from tunix.experimental.zero_tim_hijax import rules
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
    folded, c, b = rules._fold_transpose(t, contracting=(0,), batch=())
    self.assertIs(folded, src)
    self.assertEqual(c, (1,))
    self.assertEqual(b, ())

  def test_fold_transpose_skips_non_128_minor_axis(self):
    src = common.TrackedVal(jnp.zeros((3, 4), dtype=jnp.float32))
    t = common.TrackedVal(jnp.zeros((4, 3), dtype=jnp.float32), (src, (1, 0)))
    folded, c, b = rules._fold_transpose(t, contracting=(0,), batch=())
    self.assertIs(folded, t)
    self.assertEqual(c, (0,))
    self.assertEqual(b, ())

  def test_fold_transpose_rejects_reordered_free_axes(self):
    src = common.TrackedVal(jnp.zeros((2, 3, 128), dtype=jnp.float32))
    t = common.TrackedVal(
        jnp.zeros((128, 3, 2), dtype=jnp.float32), (src, (2, 1, 0))
    )
    folded, c, b = rules._fold_transpose(t, contracting=(0,), batch=())
    self.assertIs(folded, t)
    self.assertEqual(c, (0,))
    self.assertEqual(b, ())

  def test_reshape_transpose_of_merges_consecutive_runs(self):
    src = common.TrackedVal(jnp.zeros((2, 3, 4, 5), dtype=jnp.float32))
    t = common.TrackedVal(
        jnp.zeros((2, 5, 3, 4), dtype=jnp.float32), (src, (0, 3, 1, 2))
    )
    res = rules._reshape_transpose_of(t, (2, 5, 12))
    self.assertIsNotNone(res)
    new_src, perm = res
    self.assertEqual(jax.typeof(new_src.val).shape, (2, 12, 5))
    self.assertEqual(perm, (0, 2, 1))

  def test_reshape_transpose_of_returns_none_for_non_consecutive(self):
    src = common.TrackedVal(jnp.zeros((2, 3, 4), dtype=jnp.float32))
    t = common.TrackedVal(
        jnp.zeros((2, 4, 3), dtype=jnp.float32), (src, (0, 2, 1))
    )
    self.assertIsNone(rules._reshape_transpose_of(t, (2, 12)))

  def test_active_mesh_rejects_explicit_axis(self):
    mesh = jax.sharding.AbstractMesh(
        (1,), ('data',), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    with jax.sharding.use_abstract_mesh(mesh):
      with self.assertRaisesRegex(ValueError, 'Auto axes only'):
        common.active_mesh()

  def test_shard_map_canonicalizes_body_and_rejects_reduce_scatter(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))
    p = jax.sharding.PartitionSpec('x')

    def fn_sum(a):
      return jax.shard_map(
          lambda x: jnp.sum(x, axis=-1) + lax.axis_index('x').astype(x.dtype),
          mesh=mesh,
          in_specs=p,
          out_specs=p,
      )(a)

    a = jnp.arange(8, dtype=jnp.float32).reshape(2, 4)
    closed = jax.make_jaxpr(fn_sum)(a)
    with mock.patch.object(
        primitives, 'canon_sum', wraps=primitives.canon_sum
    ) as mock_sum:
      canon = intercept._build_canonical_jaxpr(closed.jaxpr, closed.consts)
    mock_sum.assert_called_once()
    out = jax.core.eval_jaxpr(canon.jaxpr, canon.consts, a)
    np.testing.assert_allclose(out[0], fn_sum(a))

    # Size-1 mesh skips reduce_scatter in JAX, so test _check_canonical
    # directly on a reduce_scatter equation and on an unhandled sub-jaxpr op.
    dummy_out = types.SimpleNamespace(
        aval=jax.core.ShapedArray((4,), jnp.float32)
    )
    rs_eqn = types.SimpleNamespace(
        primitive=types.SimpleNamespace(name='reduce_scatter'),
        params={},
        outvars=[dummy_out],
    )
    with self.assertRaisesRegex(NotImplementedError, 'reduce_scatter'):
      intercept._check_canonical(rs_eqn)

    sub_eqn = types.SimpleNamespace(
        primitive=types.SimpleNamespace(name='unknown_higher_order'),
        params={'body': closed},
        outvars=[dummy_out],
    )
    with self.assertRaisesRegex(NotImplementedError, 'unknown_higher_order'):
      intercept._check_canonical(sub_eqn)

    # Opaque kernel primitives carrying sub-jaxprs (e.g. pallas_call) are allowed.
    pallas_eqn = types.SimpleNamespace(
        primitive=types.SimpleNamespace(name='pallas_call'),
        params={'jaxpr': closed.jaxpr},
        outvars=[dummy_out],
    )
    intercept._check_canonical(pallas_eqn)

  def test_active_mesh_returns_empty_for_manual_only_mesh(self):
    mesh = jax.sharding.AbstractMesh(
        (1,), ('x',), axis_types=(jax.sharding.AxisType.Manual,)
    )
    with jax.sharding.use_abstract_mesh(mesh):
      self.assertTrue(common.active_mesh().empty)

  def test_custom_vjp_converts_symbolic_zero_cotangent(self):
    @jax.custom_vjp
    def two_out(x):
      return x * 2.0, x * 3.0

    def fwd(x):
      return two_out(x), x

    def bwd(res, cts):
      del res
      g0, g1 = cts
      # Fails if SymbolicZero was not materialized into a concrete zero array.
      self.assertIsInstance(g1, jax.Array)
      return (g0 + g1,)

    two_out.defvjp(fwd, bwd)

    def loss(x):
      y0, _ = two_out(x)
      return jnp.sum(y0)

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    np.testing.assert_allclose(
        jax.grad(_canonicalize_cpu(loss))(x), jax.grad(loss)(x)
    )

  def test_canon_sum_default_axes_none(self):
    x = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
    np.testing.assert_allclose(primitives.canon_sum(x), jnp.sum(x, axis=-1))


if __name__ == '__main__':
  absltest.main()
