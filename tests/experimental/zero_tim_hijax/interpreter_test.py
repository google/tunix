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
from jax.experimental import hijax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_hijax import intercept
from tunix.experimental.zero_tim_hijax import primitives
from tunix.experimental.zero_tim_hijax import rules
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import sum_utils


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


def _collect_primitive_names(jaxpr) -> set[str]:
  """Collects primitive names recursively across sub-jaxprs and HiPrim expansions."""
  names: set[str] = set()
  for eqn in jaxpr.eqns:
    names.add(eqn.primitive.name)
    prim = eqn.params.get('_prim')
    if isinstance(prim, primitives._CanonSum):
      expanded = jax.make_jaxpr(prim.expand)(*(v.aval for v in eqn.invars))
      names |= _collect_primitive_names(expanded.jaxpr)
    for key in ('jaxpr', 'call_jaxpr', 'body_jaxpr', 'cond_jaxpr'):
      sub = eqn.params.get(key)
      sub_jp = getattr(sub, 'jaxpr', sub)
      if hasattr(sub_jp, 'eqns'):
        names |= _collect_primitive_names(sub_jp)
    for sub in eqn.params.get('branches', ()) or ():
      sub_jp = getattr(sub, 'jaxpr', sub)
      if hasattr(sub_jp, 'eqns'):
        names |= _collect_primitive_names(sub_jp)
  return names


class SimplePrimitivesTest(absltest.TestCase):

  def test_canon_sum_arbitrary_axes_odd_length_and_grad(self):
    # Non-power-of-2 length (7) exercises odd-element carry halving in tree_sum.
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.standard_normal((8, 7, 5)), dtype=jnp.float32)
    canon = jax.jit(lambda a: primitives.canon_sum(a, axes=(1, 2)))
    # Bitwise batch invariance: same slice, different batch sizes.
    np.testing.assert_array_equal(canon(x[:2]), canon(x)[:2])
    np.testing.assert_allclose(canon(x), x.sum(axis=(1, 2)), atol=1e-5)
    # Canonical path must expand _CanonSum without emitting `reduce_sum`.
    jaxpr = jax.make_jaxpr(lambda a: primitives.canon_sum(a, axes=(1, 2)))(x)
    prim_names = _collect_primitive_names(jaxpr.jaxpr)
    self.assertIn('add', prim_names)
    self.assertIn('optimization_barrier', prim_names)
    self.assertNotIn('reduce_sum', prim_names)
    g = jax.jit(jax.grad(lambda a: canon(a).sum()))(x)
    np.testing.assert_allclose(g, jnp.ones_like(x), atol=0.0)

  def test_canon_sum_jvp_transpose_and_vmap(self):
    x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
    t = jnp.ones_like(x) * 0.5
    fn = lambda a: primitives.canon_sum(a, axes=(2,))
    # JVP and jax.linearize with non-zero and symbolic-zero tangents.
    y, dy = jax.jit(lambda a, dt: jax.jvp(fn, (a,), (dt,)))(x, t)
    np.testing.assert_allclose(y, x.sum(axis=2), atol=1e-5)
    np.testing.assert_allclose(dy, t.sum(axis=2), atol=1e-5)
    y_lin, f_jvp = jax.linearize(fn, x)
    np.testing.assert_allclose(y_lin, x.sum(axis=2), atol=1e-5)
    np.testing.assert_allclose(f_jvp(t), t.sum(axis=2), atol=1e-5)
    # Direct hijax.Zero rule checks for jvp, vjp_bwd_retval, and transpose.
    prim = primitives._CanonSum(jax.typeof(x), axes=(2,))
    _, zero_dy = prim.jvp((x,), (hijax.Zero(prim.in_avals[0].to_tangent_aval()),))
    self.assertIsInstance(zero_dy, hijax.Zero)
    (zero_dx,) = prim.vjp_bwd_retval(
        (), hijax.Zero(prim.out_aval.to_ct_aval())
    )
    self.assertIsInstance(zero_dx, hijax.Zero)
    mock_accum = mock.Mock()
    prim.transpose(hijax.Zero(prim.out_aval.to_ct_aval()), mock_accum)
    mock_accum.accum.assert_not_called()
    # Linear transpose.
    (ct,) = jax.jit(lambda g: jax.linear_transpose(fn, x)(g))(y)
    np.testing.assert_allclose(
        ct, jnp.broadcast_to(y[:, :, None], x.shape), atol=1e-5
    )
    # vmap (mapped at in_axes=0, in_axes=2 with d > a, and unmapped).
    vmapped = jax.jit(jax.vmap(lambda a: primitives.canon_sum(a, axes=(1,))))(x)
    np.testing.assert_allclose(vmapped, x.sum(axis=2), atol=1e-5)
    vmapped_d2 = jax.jit(
        jax.vmap(lambda a: primitives.canon_sum(a, axes=(0,)), in_axes=2)
    )(x)
    np.testing.assert_allclose(vmapped_d2, x.sum(axis=0).T, atol=1e-5)
    unmapped = jax.jit(
        jax.vmap(
            lambda a, b: primitives.canon_sum(a, axes=(1,)) + b,
            in_axes=(None, 0),
        )
    )(x[0], jnp.ones((2, 3), dtype=jnp.float32))
    np.testing.assert_allclose(
        unmapped,
        jnp.broadcast_to(x[0].sum(axis=1)[None] + 1.0, (2, 3)),
        atol=1e-5,
    )
    # vmap preserves x_spec on _CanonSum.
    seen_specs = []
    orig_canon_sum = primitives.canon_sum

    def _spy(a, *, axes=None, x_spec=None, **kw):
      seen_specs.append(x_spec)
      return orig_canon_sum(a, axes=axes, x_spec=x_spec, **kw)

    with mock.patch.object(primitives, 'canon_sum', side_effect=_spy):
      jax.make_jaxpr(
          jax.vmap(
              lambda a: primitives._CanonSum(
                  jax.typeof(a), axes=(1,), x_spec=(None, 'tp')
              )(a)
          )
      )(x)
      jax.make_jaxpr(
          jax.vmap(
              lambda a: primitives._CanonSum(
                  jax.typeof(a), axes=(1,), x_spec=None
              )(a),
              spmd_axis_name='dp',
          )
      )(x)
    self.assertEqual(seen_specs, [(None, None, 'tp'), ('dp', None, None)])

  def test_canon_sum_default_empty_sharded_and_invalid_axes(self):
    x = jnp.arange(10, dtype=jnp.float32).reshape(2, 5)
    np.testing.assert_allclose(
        jax.jit(primitives.canon_sum)(x), x.sum(axis=-1), atol=1e-5
    )
    empty_red = jnp.zeros((2, 0, 3), dtype=jnp.float32)
    out_empty = jax.jit(lambda a: primitives.canon_sum(a, axes=(1,)))(empty_red)
    self.assertEqual(out_empty.shape, (2, 3))
    np.testing.assert_array_equal(out_empty, jnp.zeros((2, 3), jnp.float32))
    empty_batch = jnp.zeros((0, 128), dtype=jnp.float32)
    out_empty_batch = jax.jit(lambda a: primitives.canon_sum(a, axes=(-1,)))(
        empty_batch
    )
    self.assertEqual(out_empty_batch.shape, (0,))
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))
    out_shd = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    with mesh:
      with mock.patch.object(
          lax, 'with_sharding_constraint', wraps=lax.with_sharding_constraint
      ) as spy_wsc:
        sharded_out = jax.jit(
            lambda a: primitives.canon_sum(a, axes=(1,), out_sharding=out_shd)
        )(x)
      self.assertTrue(
          any(call.args[1] == out_shd for call in spy_wsc.call_args_list)
      )
    np.testing.assert_allclose(sharded_out, x.sum(axis=1), atol=1e-5)
    with self.assertRaisesRegex(ValueError, 'out of bounds'):
      primitives.canon_sum(x, axes=(5,))
    with self.assertRaisesRegex(ValueError, 'duplicate axis'):
      primitives.canon_sum(x, axes=(1, -1))
    with self.assertRaisesRegex(ValueError, 'out of bounds'):
      primitives.canon_sum(jnp.float32(1.0), axes=(0,))
    with self.assertRaisesRegex(ValueError, 'rank >= 1'):
      primitives.canon_sum(jnp.float32(1.0))

  def test_sharded_plan_and_abstract_mesh_tracing(self):
    mesh = jax.sharding.AbstractMesh(
        (2, 4),
        ('dp', 'tp'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    x_arr = jnp.zeros((4, 2, 1024), jnp.float32)
    with jax.sharding.use_abstract_mesh(mesh):
      # Preserves explicit `spec[1:]` instead of stealing 'dp' onto axis 0.
      in_spec, r_axes = sum_utils._resolve_sharded_plan(
          x_arr, 2, mesh, jax.sharding.PartitionSpec(None, 'dp', 'tp')
      )
      self.assertEqual(in_spec, jax.sharding.PartitionSpec(None, 'dp', 'tp'))
      self.assertEqual(r_axes, ('tp',))
      # Multi-device sharded reduction (s=4 > 1) traces through shard_map + all_gather.
      traced = jax.make_jaxpr(
          lambda a: sum_utils.fixed_order_sum(
              a, axes=(1,), x_spec=('dp', 'tp'), mesh=mesh
          )
      )(jax.ShapeDtypeStruct((4, 1024), jnp.float32))
      prim_names = _collect_primitive_names(traced.jaxpr)
      self.assertIn('shard_map', prim_names)
      self.assertIn('all_gather', prim_names)
      self.assertIn('optimization_barrier', prim_names)
      self.assertNotIn('reduce_sum', prim_names)
      # Unsharded reduced axis on a multi-device Auto mesh falls back to
      # `with_sharding_constraint` (no `shard_map`).
      traced_unsharded = jax.make_jaxpr(
          lambda a: sum_utils.fixed_order_sum(
              a, axes=(1,), x_spec=('dp', None), mesh=mesh
          )
      )(jax.ShapeDtypeStruct((4, 1024), jnp.float32))
      unsharded_prims = _collect_primitive_names(traced_unsharded.jaxpr)
      self.assertIn('sharding_constraint', unsharded_prims)
      self.assertNotIn('shard_map', unsharded_prims)
      self.assertNotIn('reduce_sum', unsharded_prims)
      sc_eqns = [
          e
          for e in traced_unsharded.jaxpr.eqns
          if e.primitive.name == 'sharding_constraint'
      ]
      self.assertLen(sc_eqns, 1)
      self.assertEqual(
          sc_eqns[0].params['sharding'].spec,
          jax.sharding.PartitionSpec(
              jax.sharding.PartitionSpec.UNCONSTRAINED, None
          ),
      )
      # Multi-axis reduction preserves sharding across cur_spec slicing (both
      # explicit x_spec and x_spec=None read via spec_from_val).
      traced_multi_explicit = jax.make_jaxpr(
          lambda a: sum_utils.fixed_order_sum(
              a, axes=(1, 2), x_spec=('dp', 'tp', None), mesh=mesh
          )
      )(jax.ShapeDtypeStruct((4, 1024, 8), jnp.float32))
      self.assertIn(
          'shard_map', _collect_primitive_names(traced_multi_explicit.jaxpr)
      )
      with mock.patch.object(
          sum_utils.sharding_utils,
          'spec_from_val',
          autospec=True,
          return_value=('dp', 'tp', None),
      ) as mock_spec:
        traced_multi_inferred = jax.make_jaxpr(
            lambda a: sum_utils.fixed_order_sum(a, axes=(1, 2), mesh=mesh)
        )(jax.ShapeDtypeStruct((4, 1024, 8), jnp.float32))
      mock_spec.assert_called_once()
      self.assertIn(
          'shard_map', _collect_primitive_names(traced_multi_inferred.jaxpr)
      )
      # Reducing a non-trailing axis slices cur_spec so trailing axes shift left.
      with mock.patch.object(
          sum_utils,
          '_resolve_sharded_plan',
          autospec=True,
          wraps=sum_utils._resolve_sharded_plan,
      ) as spy_plan:
        traced_multi_slice = jax.make_jaxpr(
            lambda a: sum_utils.fixed_order_sum(
                a, axes=(0, 1), x_spec=('tp', None, 'dp'), mesh=mesh
            )
        )(jax.ShapeDtypeStruct((1024, 1024, 8), jnp.float32))
      self.assertEqual(
          [call.args[3] for call in spy_plan.call_args_list],
          [('tp', None, 'dp'), ('tp', 'dp')],
      )
      self.assertIn(
          'shard_map', _collect_primitive_names(traced_multi_slice.jaxpr)
      )
      # x_spec=None reads sharding from val via sharding_utils.spec_from_val.
      sharded_val = jax.ShapeDtypeStruct(
          (4, 1024),
          jnp.float32,
          sharding=jax.sharding.NamedSharding(
              mesh, jax.sharding.PartitionSpec('dp', 'tp')
          ),
      )
      in_spec_none, r_axes_none = sum_utils._resolve_sharded_plan(
          sharded_val, 1, mesh, None
      )
      self.assertEqual(in_spec_none, jax.sharding.PartitionSpec('dp', 'tp'))
      self.assertEqual(r_axes_none, ('tp',))
    # MAX_SUM_BLOCKS=16 supports TP=16 on common vocab/hidden widths while
    # keeping smaller widths (1024) capped at 8 due to the 128-element minimum.
    self.assertEqual(sum_utils._sum_blocks(151_936), 16)
    self.assertEqual(sum_utils._sum_blocks(4096), 16)
    self.assertEqual(sum_utils._sum_blocks(1024), 8)
    # Mixed (Manual, Auto) mesh filters out Manual axes and traces end-to-end.
    mixed_mesh = jax.sharding.AbstractMesh(
        (2, 4),
        ('dp', 'tp'),
        axis_types=(jax.sharding.AxisType.Manual, jax.sharding.AxisType.Auto),
    )
    with jax.sharding.use_abstract_mesh(mixed_mesh):
      in_spec_m, r_axes_m = sum_utils._resolve_sharded_plan(
          x_arr, 2, mixed_mesh, jax.sharding.PartitionSpec('dp', None, 'tp')
      )
      self.assertEqual(in_spec_m, jax.sharding.PartitionSpec(None, None, 'tp'))
      self.assertEqual(r_axes_m, ('tp',))
      traced_mixed = jax.make_jaxpr(
          lambda a: sum_utils.fixed_order_sum(
              a, axes=(1,), x_spec=('dp', 'tp'), mesh=mixed_mesh
          )
      )(jax.ShapeDtypeStruct((4, 1024), jnp.float32))
      mixed_prims = _collect_primitive_names(traced_mixed.jaxpr)
      self.assertIn('shard_map', mixed_prims)
      self.assertIn('all_gather', mixed_prims)
      self.assertIn('optimization_barrier', mixed_prims)
      self.assertNotIn('reduce_sum', mixed_prims)
    # Mixed (Manual(2), Auto(1)) has auto_size == 1 despite mesh.size == 2:
    # skips both shard_map and sharding_constraint.
    manual_only_mesh = jax.sharding.AbstractMesh(
        (2, 1),
        ('dp', 'tp'),
        axis_types=(jax.sharding.AxisType.Manual, jax.sharding.AxisType.Auto),
    )
    with jax.sharding.use_abstract_mesh(manual_only_mesh):
      traced_manual = jax.make_jaxpr(
          lambda a: sum_utils.fixed_order_sum(
              a, axes=(1,), x_spec=('dp', 'tp'), mesh=manual_only_mesh
          )
      )(jax.ShapeDtypeStruct((4, 1024), jnp.float32))
      manual_prims = _collect_primitive_names(traced_manual.jaxpr)
      self.assertNotIn('shard_map', manual_prims)
      self.assertNotIn('sharding_constraint', manual_prims)
      self.assertIn('optimization_barrier', manual_prims)
      self.assertNotIn('reduce_sum', manual_prims)

  def test_pallas_reduce_2d_f32_interpret_all_branches(self):
    rng = np.random.default_rng(7)
    orig_pallas_call = sum_utils.pl.pallas_call
    seen_compiler_params = []

    def _interp_pallas_call(*args, **kwargs):
      seen_compiler_params.append(kwargs.get('compiler_params'))
      kwargs['interpret'] = True
      return orig_pallas_call(*args, **kwargs)

    with mock.patch.object(
        sum_utils.pl, 'pallas_call', side_effect=_interp_pallas_call
    ):
      # _kern_fast: block_len multiple of 128, fits in VMEM.
      x_fast = jnp.asarray(rng.standard_normal((5, 512)), dtype=jnp.float32)
      np.testing.assert_allclose(
          sum_utils._pallas_reduce_2d_f32(x_fast, num_blocks=2),
          x_fast.sum(axis=-1),
          atol=1e-4,
      )
      # _kern_1: block_len not a multiple of 128, single tile with padding.
      x_pad = jnp.asarray(rng.standard_normal((5, 300)), dtype=jnp.float32)
      np.testing.assert_allclose(
          sum_utils._pallas_reduce_2d_f32(x_pad, num_blocks=2),
          x_pad.sum(axis=-1),
          atol=1e-4,
      )
      # _kern_stream: block_len > _PALLAS_STREAM_TILE (2048), multi-tile stream.
      x_stream = jnp.asarray(rng.standard_normal((3, 2560)), dtype=jnp.float32)
      np.testing.assert_allclose(
          sum_utils._pallas_reduce_2d_f32(x_stream, num_blocks=1),
          x_stream.sum(axis=-1),
          atol=1e-3,
      )
    self.assertLen(seen_compiler_params, 3)
    for cp in seen_compiler_params:
      self.assertEqual(cp.allow_input_fusion, (False,))
      self.assertTrue(cp.shape_invariant_numerics)

  def test_canon_sum_integer_passthrough(self):
    x = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)
    fn = lambda a: primitives.canon_sum(a, axes=(-1,))
    np.testing.assert_array_equal(jax.jit(fn)(x), x.sum(axis=1))
    self.assertIn(
        'reduce_sum', {e.primitive.name for e in jax.make_jaxpr(fn)(x).jaxpr.eqns}
    )
    fn_none = lambda a: primitives.canon_sum(a, axes=(-1,), out_sharding=None)
    np.testing.assert_array_equal(jax.jit(fn_none)(x), x.sum(axis=1))
    empty_shd = jax.sharding.NamedSharding(
        jax.sharding.AbstractMesh((), ()), jax.sharding.PartitionSpec()
    )
    fn_empty = lambda a: primitives.canon_sum(
        a, axes=(-1,), out_sharding=empty_shd
    )
    empty_eqns = jax.make_jaxpr(fn_empty)(x).jaxpr.eqns
    self.assertEqual([e.primitive.name for e in empty_eqns], ['reduce_sum'])
    self.assertIsNone(empty_eqns[0].params['out_sharding'])
    np.testing.assert_array_equal(jax.jit(fn_empty)(x), x.sum(axis=1))
    np.testing.assert_array_equal(fn_empty(x), x.sum(axis=1))
    # Empty-mesh NamedSharding is also normalized to None on the float path
    # (eager and traced), avoiding a spurious `sharding_constraint`.
    xf = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    self.assertNotIn(
        'sharding_constraint',
        {e.primitive.name for e in jax.make_jaxpr(fn_empty)(xf).jaxpr.eqns},
    )
    np.testing.assert_allclose(fn_empty(xf), xf.sum(axis=1), atol=1e-5)
    np.testing.assert_array_equal(
        _canonicalize_cpu(lambda a: jnp.sum(a, axis=-1))(x), x.sum(axis=1)
    )
    x_i8 = jnp.array([[1, 2], [3, 4]], dtype=jnp.int8)
    out_i8 = jax.jit(lambda a: primitives.canon_sum(a, axes=(-1,)))(x_i8)
    self.assertEqual(out_i8.dtype, jnp.int8)
    np.testing.assert_array_equal(out_i8, jnp.array([3, 7], dtype=jnp.int8))
    with self.assertRaisesRegex(ValueError, 'rank >= 1'):
      primitives.canon_sum(jnp.int32(1))

  def test_canon_sum_integer_out_sharding_auto_and_non_named(self):
    x = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)
    auto_mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))
    auto_named = jax.sharding.NamedSharding(
        auto_mesh, jax.sharding.PartitionSpec('x')
    )
    auto_pspec = jax.sharding.PartitionSpec('x')
    with jax.set_mesh(auto_mesh):
      for out_shd, expected_shd in (
          (auto_named, auto_named),
          (
              auto_pspec,
              jax.sharding.NamedSharding(auto_mesh.abstract_mesh, auto_pspec),
          ),
      ):
        fn = lambda a, s=out_shd: primitives.canon_sum(
            a, axes=(-1,), out_sharding=s
        )
        eqns = jax.make_jaxpr(fn)(x).jaxpr.eqns
        self.assertEqual(
            [e.primitive.name for e in eqns],
            ['reduce_sum', 'sharding_constraint'],
        )
        self.assertIsNone(eqns[0].params['out_sharding'])
        self.assertEqual(eqns[1].params['sharding'], expected_shd)
        np.testing.assert_array_equal(jax.jit(fn)(x), x.sum(axis=1))

    # Multi-device Auto AbstractMesh verifies sharding_constraint lowering
    # and `jax.vmap` without passing PartitionSpec into `reduce_sum_p`.
    auto_abs_mesh = jax.sharding.AbstractMesh(
        (2,), ('x',), axis_types=(jax.sharding.AxisType.Auto,)
    )
    x_aval = jax.ShapeDtypeStruct((4, 6), jnp.int32)
    with jax.sharding.use_abstract_mesh(auto_abs_mesh):
      for out_shd in (
          jax.sharding.NamedSharding(auto_abs_mesh, auto_pspec),
          auto_pspec,
      ):
        fn = lambda a, s=out_shd: primitives.canon_sum(
            a, axes=(-1,), out_sharding=s
        )
        eqns = jax.make_jaxpr(fn)(x_aval).jaxpr.eqns
        self.assertEqual(
            [e.primitive.name for e in eqns],
            ['reduce_sum', 'sharding_constraint'],
        )
        self.assertIsNone(eqns[0].params['out_sharding'])
        self.assertEqual(
            eqns[1].params['sharding'],
            jax.sharding.NamedSharding(auto_abs_mesh, auto_pspec),
        )
        vmapped = jax.make_jaxpr(jax.vmap(fn))(
            jax.ShapeDtypeStruct((2, 4, 6), jnp.int32)
        ).jaxpr.eqns
        self.assertEqual(
            [e.primitive.name for e in vmapped],
            ['reduce_sum', 'sharding_constraint'],
        )

    # Non-NamedSharding Sharding routes through sharding_constraint and vmap.
    single_shd = jax.sharding.make_single_device_sharding(jax.devices()[0])
    fn_single = lambda a: primitives.canon_sum(
        a, axes=(-1,), out_sharding=single_shd
    )
    single_eqns = jax.make_jaxpr(fn_single)(x).jaxpr.eqns
    self.assertEqual(
        [e.primitive.name for e in single_eqns],
        ['reduce_sum', 'sharding_constraint'],
    )
    self.assertIsNone(single_eqns[0].params['out_sharding'])
    self.assertEqual(single_eqns[1].params['sharding'], single_shd)
    np.testing.assert_array_equal(jax.jit(fn_single)(x), x.sum(axis=1))
    xs = jnp.stack([x, x + 1])
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(fn_single))(xs), xs.sum(axis=-1)
    )

  def test_canon_cumsum_float_reverse_and_int(self):
    rng = np.random.default_rng(43)
    xf = jnp.asarray(rng.standard_normal((8, 7)), dtype=jnp.float32)
    for rev in (False, True):
      fn = lambda a, r=rev: primitives.canon_cumsum(a, axis=-1, reverse=r)
      canon = jax.jit(fn)
      np.testing.assert_array_equal(canon(xf[:2]), canon(xf)[:2])
      np.testing.assert_allclose(
          canon(xf), lax.cumsum(xf, axis=1, reverse=rev), atol=1e-5
      )
      self.assertNotIn(
          'cumsum', {e.primitive.name for e in jax.make_jaxpr(fn)(xf).jaxpr.eqns}
      )
    xi = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    fn_i = lambda a: primitives.canon_cumsum(a, axis=-1)
    np.testing.assert_array_equal(jax.jit(fn_i)(xi), jnp.cumsum(xi, axis=-1))
    self.assertIn(
        'cumsum', {e.primitive.name for e in jax.make_jaxpr(fn_i)(xi).jaxpr.eqns}
    )
    with self.assertRaisesRegex(ValueError, 'out of bounds'):
      primitives.canon_cumsum(xf, axis=5)

  def test_canon_div_barrier_only_for_inexact(self):
    xf = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    fn_f = lambda a: primitives.canon_div(a, 3.0)
    np.testing.assert_allclose(
        jax.jit(fn_f)(xf), xf / jnp.float32(3.0), atol=1e-6
    )
    self.assertIn(
        'optimization_barrier',
        {e.primitive.name for e in jax.make_jaxpr(fn_f)(xf).jaxpr.eqns},
    )
    xi = jnp.array([6, 9, 12], dtype=jnp.int32)
    fn_i = lambda a: primitives.canon_div(a, 3)
    np.testing.assert_array_equal(jax.jit(fn_i)(xi), lax.div(xi, jnp.int32(3)))
    self.assertNotIn(
        'optimization_barrier',
        {e.primitive.name for e in jax.make_jaxpr(fn_i)(xi).jaxpr.eqns},
    )

  def test_rules_dispatch_sum_cumsum_div(self):
    def fn(x):
      return jnp.sum(jnp.cumsum(x, axis=-1) / 3.0, axis=-1)

    x = jnp.arange(15, dtype=jnp.float32).reshape(3, 5)
    closed = jax.make_jaxpr(fn)(x)
    canon = intercept._build_canonical_jaxpr(closed.jaxpr, closed.consts)
    eqn_names = _collect_primitive_names(canon.jaxpr)
    self.assertNotIn('reduce_sum', eqn_names)
    self.assertNotIn('cumsum', eqn_names)
    self.assertIn('optimization_barrier', eqn_names)
    out = jax.core.eval_jaxpr(canon.jaxpr, canon.consts, x)
    np.testing.assert_allclose(out[0], fn(x), atol=1e-5)


if __name__ == '__main__':
  absltest.main()
