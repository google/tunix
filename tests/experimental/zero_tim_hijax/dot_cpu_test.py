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
"""Hermetic CPU unit tests for `canon_dot`."""

from __future__ import annotations

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax import numpy as jnp
from jax.experimental import hijax
from jax.sharding import AbstractMesh
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.experimental.zero_tim_hijax import canon_dot
from tunix.experimental.zero_tim_hijax import primitives


class CanonDotKernelCpuTest(parameterized.TestCase):

  @parameterized.parameters(
      (256, 8),
      (1536, 8),
      (2048, 8),
      (2112, 4),
      (704, 4),
      (32, 2),
      (16, 1),
      (12, None),
      (0, None),
  )
  def test_k_blocks(self, k: int, expected: int | None):
    self.assertEqual(canon_dot._k_blocks(k), expected)

  def test_block_n(self):
    self.assertEqual(canon_dot._block_n(128, 256), 128)
    self.assertEqual(canon_dot._block_n(1536, 256), 512)
    self.assertEqual(canon_dot._block_n(2048, 256), 2048)
    self.assertIsNone(canon_dot._block_n(128, 32768))
    # K-streaming loads one k_block = k // num_blocks per grid step.
    self.assertEqual(
        canon_dot._block_n(128, 32768, num_blocks=8), 128
    )
    self.assertEqual(canon_dot._block_n(2048, 1024), 2048)
    self.assertEqual(
        canon_dot._block_n(2048, 1024, w_nk=False, num_blocks=2), 2048
    )
    self.assertEqual(
        canon_dot._block_n(2048, 1024, w_nk=True, num_blocks=1), 2048
    )
    self.assertEqual(
        canon_dot._block_n(2048, 1024, w_nk=True, num_blocks=2), 2048
    )
    self.assertEqual(
        canon_dot._block_n(2048, 1008, w_nk=True, num_blocks=2), 2048
    )

  def test_block_n_aligns_to_mxu_column_size(self):
    tpu_info_256 = mock.Mock(
        mxu_column_size=256, vmem_capacity_bytes=32 << 20
    )
    with (
        mock.patch.object(jax, 'default_backend', return_value='tpu'),
        mock.patch.object(
            canon_dot.pltpu, 'get_tpu_info', return_value=tpu_info_256
        ),
    ):
      self.assertEqual(canon_dot._n_align(), 256)
      self.assertIsNone(canon_dot._block_n(128, 256))
      self.assertIsNone(canon_dot._block_n(384, 256))
      self.assertEqual(canon_dot._block_n(256, 256), 256)
      self.assertEqual(canon_dot._block_n(512, 256), 512)
      self.assertEqual(canon_dot._block_n(1536, 256), 512)
      # Large K (e.g. Qwen3-8B K=12288 on tp=1, or K=32768) fits via K-streaming.
      self.assertEqual(
          canon_dot._block_n(256, 12288, itemsize=4, num_blocks=8), 256
      )
      self.assertEqual(
          canon_dot._block_n(256, 32768, itemsize=2, num_blocks=8), 256
      )

    tpu_info_128 = mock.Mock(
        mxu_column_size=128, vmem_capacity_bytes=16 << 20
    )
    with (
        mock.patch.object(jax, 'default_backend', return_value='tpu'),
        mock.patch.object(
            canon_dot.pltpu, 'get_tpu_info', return_value=tpu_info_128
        ),
    ):
      self.assertEqual(canon_dot._n_align(), 128)
      self.assertEqual(canon_dot._block_n(128, 256), 128)
      self.assertEqual(canon_dot._block_n(384, 256), 128)

  def test_split_k_partials_sum_empty_batch_returns_zeros(self):
    x = jnp.zeros((2, 0, 128), jnp.bfloat16)
    w = jnp.zeros((1, 2, 128, 128), jnp.bfloat16)
    out = canon_dot._split_k_partials_sum(x, w, jnp.bfloat16, block_n=128)
    self.assertEqual(out.shape, (0, 128))
    self.assertEqual(out.dtype, jnp.bfloat16)
    # Zero contracting dimension returns zeros directly without Pallas,
    # preserving leading weight dims and out_dtype != x.dtype.
    out_k0 = canon_dot._local_dot(
        jnp.zeros((4, 0), jnp.bfloat16),
        jnp.zeros((3, 0, 8), jnp.bfloat16),
        jnp.float32,
    )
    self.assertEqual(out_k0.shape, (4, 3, 8))
    self.assertEqual(out_k0.dtype, jnp.float32)
    np.testing.assert_array_equal(out_k0, jnp.zeros((4, 3, 8), jnp.float32))
    out_k0_nk = canon_dot._local_dot(
        jnp.zeros((4, 0), jnp.bfloat16),
        jnp.zeros((8, 0), jnp.bfloat16),
        jnp.bfloat16,
        w_nk=True,
    )
    self.assertEqual(out_k0_nk.shape, (4, 8))
    np.testing.assert_array_equal(out_k0_nk, jnp.zeros((4, 8), jnp.bfloat16))

  def test_split_k_partials_sum_validation_errors(self):
    x = jnp.zeros((3, 16, 128), jnp.bfloat16)
    w = jnp.zeros((1, 3, 128, 128), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, 'power-of-two'):
      canon_dot._split_k_partials_sum(x, w, jnp.bfloat16, block_n=128)
    with self.assertRaisesRegex(ValueError, 'divide evenly'):
      canon_dot._split_k_partials_sum(
          jnp.zeros((16, 250), jnp.bfloat16),
          jnp.zeros((1, 128, 250), jnp.bfloat16),
          jnp.bfloat16,
          block_n=128,
          w_nk=True,
          num_splits=4,
      )
    with self.assertRaisesRegex(ValueError, 'leading dim'):
      canon_dot._split_k_partials_sum(
          jnp.zeros((16, 256), jnp.bfloat16),
          jnp.zeros((2, 128, 64), jnp.bfloat16),
          jnp.bfloat16,
          block_n=128,
          w_nk=True,
          num_splits=4,
      )


class CanonDotReduceCpuTest(absltest.TestCase):

  def test_hard_round_bf16_f32_and_rejects_f16(self):
    x = jnp.array([1.23456, -2.5], jnp.float32)
    np.testing.assert_array_equal(
        canon_dot._hard_round(x, jnp.bfloat16), x.astype(jnp.bfloat16)
    )
    np.testing.assert_array_equal(canon_dot._hard_round(x, jnp.float32), x)
    with self.assertRaisesRegex(ValueError, 'bf16'):
      canon_dot._hard_round(x, jnp.float16)

  def test_rounded_add_and_tree_sum(self):
    parts = [
        jnp.array([1.0, 2.0], jnp.bfloat16),
        jnp.array([3.0, 4.0], jnp.bfloat16),
        jnp.array([5.0, 6.0], jnp.bfloat16),
        jnp.array([7.0, 8.0], jnp.bfloat16),
    ]
    out = jax.jit(canon_dot._tree_sum)(parts)
    np.testing.assert_array_equal(out, jnp.array([16.0, 20.0], jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, 'power-of-two'):
      canon_dot._tree_sum(parts[:3])

  def test_ordered_sum_power_of_two_and_odd(self):
    # Non-power-of-two (3) exercises the left-fold branch.
    arr = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], jnp.bfloat16)
    out = jax.jit(canon_dot._ordered_sum)(arr)
    np.testing.assert_array_equal(out, jnp.array([9.0, 12.0], jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, 'partials'):
      canon_dot._ordered_sum(jnp.zeros((0, 2), jnp.bfloat16))


class CanonDotPlanCpuTest(absltest.TestCase):

  def test_plan_keeps_n_sharding_when_lane_aligned(self):
    mesh = AbstractMesh((4,), ('tp',), axis_types=(jax.sharding.AxisType.Auto,))
    # N=6144 over 4 chips -> 1536 per chip (multiple of 128), even though
    # 1536 is not a multiple of _block_n(6144, 1536)=2048.
    plan = canon_dot._plan(
        mesh, (64, 1536), (1536, 6144), P(None, None), P(None, 'tp'), w_nk=False
    )
    self.assertEqual(plan.k_axes, ())
    self.assertEqual(plan.w_free[1], ('tp',))
    x_sh, w_sh, out_sh = canon_dot._shardings(mesh, plan, ndim=2)
    self.assertEqual(x_sh.spec, P(None, None))
    self.assertEqual(w_sh.spec, P(None, 'tp'))
    self.assertEqual(out_sh.spec, P(None, 'tp'))

  def test_plan_fsdp_gathers_weight_k_when_rows_sharded_on_same_axis(self):
    mesh = AbstractMesh(
        (4, 2),
        ('fsdp', 'tp'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    plan = canon_dot._plan(
        mesh, (64, 1536), (1536, 1024), P('fsdp', None), P('fsdp', 'tp'), False
    )
    self.assertEqual(plan.k_axes, ())
    self.assertEqual(plan.m_axes, ('fsdp',))
    self.assertEqual(plan.w_free[1], ('tp',))

  def test_plan_splits_k_for_row_parallel_tp(self):
    mesh = AbstractMesh(
        (4, 2),
        ('fsdp', 'tp'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    plan = canon_dot._plan(
        mesh, (64, 1536), (1536, 1024), P('fsdp', 'tp'), P('tp', None), False
    )
    self.assertEqual(plan.k_axes, ('tp',))
    self.assertEqual(plan.m_axes, ('fsdp',))

  def test_plan_and_fallback_filter_manual_axes(self):
    mixed = AbstractMesh(
        (2, 4),
        ('dp', 'tp'),
        axis_types=(jax.sharding.AxisType.Manual, jax.sharding.AxisType.Auto),
    )
    plan = canon_dot._plan(
        mixed, (64, 1536), (1536, 1024), P('dp', 'tp'), P('tp', None), False
    )
    self.assertEqual(plan.m_axes, ())
    self.assertEqual(plan.k_axes, ('tp',))
    self.assertEqual(canon_dot._fallback_x_spec(mixed, 64), P(None, None))

  def test_explicit_all_none_lhs_spec_preserved_on_3d_lhs(self):
    mesh = AbstractMesh(
        (4, 2),
        ('fsdp', 'tp'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    seen_x_specs = []

    def fake_dot(
        x, w, *, out_dtype=None, w_nk=False, x_spec=None, w_spec=None
    ):
      del w_nk, w_spec
      seen_x_specs.append(x_spec)
      return jnp.dot(x, w).astype(out_dtype)

    x = jax.ShapeDtypeStruct((4, 8, 16), jnp.float32)
    w = jax.ShapeDtypeStruct((16, 8), jnp.float32)
    with (
        jax.sharding.use_abstract_mesh(mesh),
        mock.patch.object(
            canon_dot, '_dot_2d', autospec=True, side_effect=fake_dot
        ),
    ):
      jax.make_jaxpr(
          lambda a, b: primitives.canon_dot_general(
              a,
              b,
              (((2,), (0,)), ((), ())),
              lhs_spec=(None, None, None),
          )
      )(x, w)
    self.assertEqual(seen_x_specs, [(None, None)])


class CanonDotDispatchCpuTest(absltest.TestCase):

  def test_error_paths(self):
    x = jnp.zeros((8, 256), jnp.bfloat16)
    w_bad_k = jnp.zeros((128, 128), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, 'Contraction dim mismatch'):
      canon_dot._dot_2d(x, w_bad_k)

    # Batched float dot (not a weighted sum) raises NotImplementedError.
    with self.assertRaisesRegex(NotImplementedError, 'batched dot_general'):
      primitives.canon_dot_general(
          jnp.zeros((2, 4, 8), jnp.float32),
          jnp.zeros((2, 8, 4), jnp.float32),
          (((2,), (1,)), ((0,), (0,))),
      )

    # Batched weights under vmap raise NotImplementedError.
    with self.assertRaisesRegex(NotImplementedError, 'batched over its weight'):
      jax.vmap(canon_dot._dot_2d, in_axes=(0, 0))(
          jnp.zeros((2, 8, 256), jnp.bfloat16),
          jnp.zeros((2, 256, 128), jnp.bfloat16),
      )

  def test_rank1_rhs_dispatches_as_2d_column(self):
    seen = []

    def fake_dot(
        x, w, *, out_dtype=None, w_nk=False, x_spec=None, w_spec=None
    ):
      del x_spec, w_spec
      seen.append((x.shape, w.shape, out_dtype, w_nk))
      return jnp.dot(x, w).astype(out_dtype)

    x = jnp.ones((4, 16), jnp.float32)
    v = jnp.ones((16,), jnp.float32)
    with mock.patch.object(
        canon_dot, '_dot_2d', autospec=True, side_effect=fake_dot
    ):
      out = primitives.canon_dot_general(x, v, (((1,), (0,)), ((), ())))
    self.assertEqual(out.shape, (4,))
    self.assertEqual(seen, [((4, 16), (16, 1), jnp.dtype(jnp.float32), False)])

  def test_mixed_dtype_promotes_out_dtype(self):
    seen = []

    def fake_dot(
        x, w, *, out_dtype=None, w_nk=False, x_spec=None, w_spec=None
    ):
      del w_nk, x_spec, w_spec
      seen.append(out_dtype)
      return jnp.dot(x, w).astype(out_dtype)

    x = jnp.ones((4, 16), jnp.bfloat16)
    w = jnp.ones((16, 8), jnp.float32)
    with mock.patch.object(
        canon_dot, '_dot_2d', autospec=True, side_effect=fake_dot
    ):
      out = primitives.canon_dot_general(x, w, (((1,), (0,)), ((), ())))
    self.assertEqual(out.dtype, jnp.float32)
    self.assertEqual(seen, [jnp.dtype(jnp.float32)])

  def test_mixed_fp8_promotion_in_impl_bwd_and_jvp(self):
    seen = []

    def fake_sharded_dot(x, w, out_dtype, *, w_nk=False, **_):
      seen.append((x.dtype, w.dtype, jnp.dtype(out_dtype), w_nk))
      return jnp.dot(x.astype(jnp.float32), w.astype(jnp.float32)).astype(
          out_dtype
      )

    x_fp8 = jnp.ones((4, 16), jnp.float8_e4m3fn)
    w_bf16 = jnp.ones((16, 8), jnp.bfloat16)
    w_f32 = jnp.ones((16, 8), jnp.float32)
    w_e5m2 = jnp.ones((16, 8), jnp.float8_e5m2)
    with mock.patch.object(
        canon_dot, '_sharded_dot', autospec=True, side_effect=fake_sharded_dot
    ):
      out_bf16 = primitives.canon_dot_general(
          x_fp8, w_bf16, (((1,), (0,)), ((), ()))
      )
      out_f32 = primitives.canon_dot_general(
          x_fp8, w_f32, (((1,), (0,)), ((), ()))
      )
      out_e5m2 = primitives.canon_dot_general(
          x_fp8, w_e5m2, (((1,), (0,)), ((), ()))
      )
      # JVP with mixed f32/fp8 and bf16 output should promote to f32 (not bf16).
      jvp_fn = lambda a, b, da, db: jax.jvp(
          lambda u, v: primitives.canon_dot_general(
              u, v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.bfloat16
          ),
          (a, b),
          (da, db),
      )
      _, dy = jvp_fn(x_fp8, w_f32, jnp.ones_like(x_fp8), jnp.ones_like(w_f32))
      jvp_jaxpr = jax.make_jaxpr(jvp_fn)(
          x_fp8, w_f32, jnp.ones_like(x_fp8), jnp.ones_like(w_f32)
      )
      dot_eqns = [
          e for e in jvp_jaxpr.jaxpr.eqns if e.primitive.name == 'dot_general'
      ]
      self.assertNotEmpty(dot_eqns)
      for eqn in dot_eqns:
        avals = [v.aval for v in eqn.invars]
        self.assertTrue(all(isinstance(a, jax.core.ShapedArray) for a in avals))
        self.assertEqual(
            [a.dtype for a in avals if isinstance(a, jax.core.ShapedArray)],
            [jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)],
        )
    self.assertEqual(out_bf16.dtype, jnp.bfloat16)
    self.assertEqual(out_f32.dtype, jnp.float32)
    self.assertEqual(out_e5m2.dtype, jnp.bfloat16)
    self.assertEqual(dy.dtype, jnp.bfloat16)
    self.assertEqual(
        seen[:3],
        [
            (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16), False),
            (jnp.dtype(jnp.float32), jnp.dtype(jnp.float32), jnp.dtype(jnp.float32), False),
            (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16), False),
        ],
    )

  def test_dot_bwd_handles_hijax_zero_and_mixed_f32_fp8(self):
    x_fp8 = jnp.ones((4, 16), jnp.float8_e4m3fn)
    w_f32 = jnp.ones((16, 8), jnp.float32)
    zero_g = hijax.Zero(jax.core.ShapedArray((4, 8), jnp.bfloat16))
    prim = canon_dot._CanonDot(
        jax.typeof(x_fp8),
        jax.typeof(w_f32),
        out_dtype=jnp.bfloat16,
        w_nk=False,
    )
    dx0, dw0 = prim.vjp_bwd_retval((x_fp8, w_f32), zero_g)
    self.assertIsInstance(dx0, hijax.Zero)
    self.assertIsInstance(dw0, hijax.Zero)
    g = jnp.ones((4, 8), jnp.bfloat16)
    dx, dw = prim.vjp_bwd_retval((x_fp8, w_f32), g)
    assert isinstance(dx, jax.Array) and isinstance(dw, jax.Array)
    self.assertEqual(dx.dtype, jnp.float8_e4m3fn)
    self.assertEqual(dw.dtype, jnp.float32)
    bwd_jaxpr = jax.make_jaxpr(
        lambda a, b, grad: prim.vjp_bwd_retval((a, b), grad)
    )(x_fp8, w_f32, g)
    dot_eqns = [
        e for e in bwd_jaxpr.jaxpr.eqns if e.primitive.name == 'dot_general'
    ]
    self.assertLen(dot_eqns, 2)
    for eqn in dot_eqns:
      avals = [v.aval for v in eqn.invars]
      self.assertTrue(all(isinstance(a, jax.core.ShapedArray) for a in avals))
      self.assertEqual(
          [a.dtype for a in avals if isinstance(a, jax.core.ShapedArray)],
          [jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)],
      )
    # float32 upstream grad with bf16 inputs must not downcast g to bf16.
    x_bf16 = jnp.ones((4, 16), jnp.bfloat16)
    w_bf16 = jnp.ones((16, 8), jnp.bfloat16)
    g_f32 = jnp.ones((4, 8), jnp.float32)
    prim_bf16 = canon_dot._CanonDot(
        jax.typeof(x_bf16),
        jax.typeof(w_bf16),
        out_dtype=jnp.float32,
        w_nk=False,
    )
    bf16_bwd_jaxpr = jax.make_jaxpr(
        lambda a, b, grad: prim_bf16.vjp_bwd_retval((a, b), grad)
    )(x_bf16, w_bf16, g_f32)
    bf16_dot_eqns = [
        e for e in bf16_bwd_jaxpr.jaxpr.eqns if e.primitive.name == 'dot_general'
    ]
    self.assertLen(bf16_dot_eqns, 2)
    for eqn in bf16_dot_eqns:
      self.assertEqual(
          [v.aval.dtype for v in eqn.invars if isinstance(v.aval, jax.core.ShapedArray)],
          [jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)],
      )

  def test_canon_dot_vmap_preserves_specs(self):
    seen_specs = []
    seen_meshes = []
    orig_dot_2d = canon_dot._dot_2d

    def _spy(
        x, w, *, out_dtype=None, w_nk=False, x_spec=None, w_spec=None, mesh=None
    ):
      seen_specs.append((x_spec, w_spec))
      seen_meshes.append(mesh)
      return orig_dot_2d(
          x,
          w,
          out_dtype=out_dtype,
          w_nk=w_nk,
          x_spec=x_spec,
          w_spec=w_spec,
          mesh=mesh,
      )

    mesh = AbstractMesh(
        (2, 2),
        ('dp', 'tp'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    x = jnp.ones((2, 4, 16), jnp.float32)
    w = jnp.ones((16, 8), jnp.float32)
    with mock.patch.object(canon_dot, '_dot_2d', autospec=True, side_effect=_spy):
      with jax.sharding.use_abstract_mesh(mesh):
        prim_with_mesh = canon_dot._CanonDot(
            jax.core.ShapedArray((4, 16), jnp.float32),
            jax.typeof(w),
            out_dtype=jnp.float32,
            x_spec=(None, None),
            w_spec=(None, 'tp'),
        )
      # Outside the originating mesh context, vmap still forwards self.mesh.
      jax.make_jaxpr(jax.vmap(lambda a: prim_with_mesh(a, w)))(x)
      jax.make_jaxpr(
          jax.vmap(
              lambda a: canon_dot._CanonDot(
                  jax.typeof(a),
                  jax.typeof(w),
                  out_dtype=jnp.float32,
                  x_spec=None,
                  w_spec=(None, 'tp'),
              )(a, w),
              spmd_axis_name='dp',
          )
      )(x)
    self.assertEqual(
        seen_specs,
        [((None, None), (None, 'tp')), (('dp', None), (None, 'tp'))],
    )
    self.assertEqual(seen_meshes, [mesh, None])

  def test_canon_dot_captures_mesh_for_jit_without_outer_mesh(self):
    mesh = AbstractMesh(
        (2, 4),
        ('fsdp', 'tp'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    x = jnp.ones((4, 256), jnp.bfloat16)
    w = jnp.ones((256, 128), jnp.bfloat16)
    with jax.sharding.use_abstract_mesh(mesh):
      prim = canon_dot._CanonDot(
          jax.typeof(x),
          jax.typeof(w),
          out_dtype=jnp.bfloat16,
          x_spec=(None, None),
          w_spec=(None, 'tp'),
      )
    with mock.patch.object(
        canon_dot,
        '_local_dot',
        autospec=True,
        side_effect=lambda a, b, dt, **kw: jnp.dot(a, b).astype(dt),
    ):
      traced = jax.make_jaxpr(prim.expand)(x, w)
    self.assertIn('shard_map', {e.primitive.name for e in traced.jaxpr.eqns})
    # Explicit mesh kwarg on _CanonDot.__init__ is retained outside any mesh.
    prim_explicit = canon_dot._CanonDot(
        jax.typeof(x), jax.typeof(w), out_dtype=jnp.bfloat16, mesh=mesh
    )
    self.assertEqual(prim_explicit.mesh, mesh)

  def test_jvp_zero_tangents_and_out_dtype_promotion(self):
    x = jnp.ones((4, 16), jnp.bfloat16)
    w = jnp.ones((16, 8), jnp.bfloat16)
    tx = jnp.ones_like(x)
    tw = jnp.ones_like(w)
    prim = canon_dot._CanonDot(
        jax.typeof(x), jax.typeof(w), out_dtype=jnp.float32, w_nk=False
    )
    zero_x = hijax.Zero(jax.typeof(x).to_tangent_aval())
    zero_w = hijax.Zero(jax.typeof(w).to_tangent_aval())
    with mock.patch.object(
        canon_dot,
        '_sharded_dot',
        autospec=True,
        side_effect=lambda a, b, dt, **kw: jnp.dot(a, b).astype(dt),
    ):
      _, dy_both_zero = prim.jvp((x, w), (zero_x, zero_w))
      self.assertIsInstance(dy_both_zero, hijax.Zero)
      _, dy_x_only = prim.jvp((x, w), (tx, zero_w))
      _, dy_w_only = prim.jvp((x, w), (zero_x, tw))
      assert isinstance(dy_x_only, jax.Array) and isinstance(dy_w_only, jax.Array)
      np.testing.assert_allclose(
          dy_x_only, jnp.dot(tx.astype(jnp.float32), w.astype(jnp.float32))
      )
      np.testing.assert_allclose(
          dy_w_only, jnp.dot(x.astype(jnp.float32), tw.astype(jnp.float32))
      )
      jvp_jaxpr = jax.make_jaxpr(
          lambda a, b, da: prim.jvp((a, b), (da, zero_w))
      )(x, w, tx)
    dot_eqns = [
        e for e in jvp_jaxpr.jaxpr.eqns if e.primitive.name == 'dot_general'
    ]
    self.assertLen(dot_eqns, 1)
    for eqn in dot_eqns:
      self.assertEqual(
          [v.aval.dtype for v in eqn.invars if isinstance(v.aval, jax.core.ShapedArray)],
          [jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)],
      )

  def test_swapped_raw_spec_unconstrained_and_int_fallback(self):
    # UNCONSTRAINED-only spec maps to None so fallback/default specs run.
    self.assertIsNone(
        canon_dot._preserve_explicit_spec(
            P(P.UNCONSTRAINED, P.UNCONSTRAINED), 2
        )
    )
    self.assertEqual(
        canon_dot._preserve_explicit_spec(P('dp', P.UNCONSTRAINED), 2),
        ('dp', None),
    )
    self.assertEqual(canon_dot._preserve_explicit_spec(P(), 2), (None, None))
    self.assertEqual(
        canon_dot._preserve_explicit_spec(P('dp'), 3), ('dp', None, None)
    )
    mesh = AbstractMesh(
        (2, 2),
        ('dp', 'tp'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    self.assertEqual(
        canon_dot._preserve_explicit_spec(
            jax.sharding.NamedSharding(mesh, P(None, None)), 2
        ),
        (None, None),
    )
    # Swapped operand call preserves explicit all-None rhs_spec on activation.
    seen_x_specs = []
    orig_dot_2d = canon_dot._dot_2d

    def _spy_dot_2d(
        x, w, *, out_dtype=None, w_nk=False, x_spec=None, w_spec=None, mesh=None
    ):
      seen_x_specs.append(x_spec)
      return orig_dot_2d(
          x,
          w,
          out_dtype=out_dtype,
          w_nk=w_nk,
          x_spec=x_spec,
          w_spec=w_spec,
          mesh=mesh,
      )

    w_lhs = jnp.ones((16, 8), jnp.float32)
    x_rhs = jnp.ones((2, 4, 16), jnp.float32)
    with mock.patch.object(
        canon_dot, '_dot_2d', autospec=True, side_effect=_spy_dot_2d
    ):
      jax.make_jaxpr(
          lambda a, b: canon_dot.canon_dot_general(
              a, b, (((0,), (2,)), ((), ())), rhs_spec=(None, None, None)
          )
      )(w_lhs, x_rhs)
    self.assertEqual(seen_x_specs, [(None, None)])
    # Exact integer fallback canonicalizes precision and list dimension_numbers.
    a_i = jnp.arange(6, dtype=jnp.int32).reshape(2, 3)
    b_i = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)
    out_i = canon_dot.canon_dot_general(
        a_i, b_i, (([1], [0]), ([], [])), precision='high'
    )
    np.testing.assert_array_equal(out_i, a_i @ b_i)
    # Non-default precision on floating-point contractions fails fast.
    a_f = jnp.ones((2, 4), jnp.bfloat16)
    b_f = jnp.ones((4, 2), jnp.bfloat16)
    with self.assertRaisesRegex(NotImplementedError, 'default precision'):
      canon_dot.canon_dot_general(
          a_f, b_f, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
      )
    with self.assertRaisesRegex(NotImplementedError, 'default precision'):
      canon_dot.canon_dot_general(
          a_f,
          b_f,
          (((1,), (0,)), ((), ())),
          precision=(lax.Precision.DEFAULT, lax.Precision.HIGH),
      )

  def test_canon_dot_grad_and_jvp_match_native_for_w_nk_and_3d_weight(self):
    rng = np.random.default_rng(123)
    x = jnp.asarray(rng.standard_normal((4, 16)), jnp.float32)
    w_nk = jnp.asarray(rng.standard_normal((8, 16)), jnp.float32)
    w_3d = jnp.asarray(rng.standard_normal((3, 16, 8)), jnp.float32)
    tx = jnp.asarray(rng.standard_normal(x.shape), jnp.float32)
    tw_nk = jnp.asarray(rng.standard_normal(w_nk.shape), jnp.float32)
    tw_3d = jnp.asarray(rng.standard_normal(w_3d.shape), jnp.float32)

    def fake_sharded_dot(
        a, b, out_dtype, *, w_nk=False, x_spec=None, w_spec=None, mesh=None
    ):
      del x_spec, w_spec, mesh
      dn = (((1,), (1,)), ((), ())) if w_nk else (((1,), (b.ndim - 2,)), ((), ()))
      return lax.dot_general(a, b, dn, preferred_element_type=jnp.float32).astype(
          out_dtype
      )

    with mock.patch.object(
        canon_dot, '_sharded_dot', autospec=True, side_effect=fake_sharded_dot
    ):
      # w_nk=True: VJP and JVP.
      ref_nk = lambda a, b: lax.dot_general(
          a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
      )
      can_nk = lambda a, b: primitives.canon_dot_general(
          a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
      )
      gx, gw = jax.grad(lambda a, b: can_nk(a, b).sum(), argnums=(0, 1))(x, w_nk)
      rgx, rgw = jax.grad(lambda a, b: ref_nk(a, b).sum(), argnums=(0, 1))(x, w_nk)
      np.testing.assert_allclose(gx, rgx, atol=1e-5)
      np.testing.assert_allclose(gw, rgw, atol=1e-5)
      y, dy = jax.jvp(can_nk, (x, w_nk), (tx, tw_nk))
      ry, rdy = jax.jvp(ref_nk, (x, w_nk), (tx, tw_nk))
      np.testing.assert_allclose(y, ry, atol=1e-5)
      np.testing.assert_allclose(dy, rdy, atol=1e-5)

      # 3-D weight [*L, K, N]: VJP and JVP.
      ref_3d = lambda a, b: lax.dot_general(
          a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
      )
      can_3d = lambda a, b: primitives.canon_dot_general(
          a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
      )
      gx3, gw3 = jax.grad(lambda a, b: can_3d(a, b).sum(), argnums=(0, 1))(x, w_3d)
      rgx3, rgw3 = jax.grad(lambda a, b: ref_3d(a, b).sum(), argnums=(0, 1))(x, w_3d)
      np.testing.assert_allclose(gx3, rgx3, atol=1e-5)
      np.testing.assert_allclose(gw3, rgw3, atol=1e-5)
      y3, dy3 = jax.jvp(can_3d, (x, w_3d), (tx, tw_3d))
      ry3, rdy3 = jax.jvp(ref_3d, (x, w_3d), (tx, tw_3d))
      np.testing.assert_allclose(y3, ry3, atol=1e-5)
      np.testing.assert_allclose(dy3, rdy3, atol=1e-5)

  def test_rejects_unsupported_out_dtype_and_non_float_inexact(self):
    x_fp8 = jnp.ones((4, 16), jnp.float8_e4m3fn)
    w_fp8 = jnp.ones((16, 8), jnp.float8_e4m3fn)
    with self.assertRaisesRegex(ValueError, 'bfloat16 or >= 32-bit float'):
      primitives.canon_dot_general(x_fp8, w_fp8, (((1,), (0,)), ((), ())))
    with self.assertRaisesRegex(ValueError, 'bfloat16 or >= 32-bit float'):
      primitives.canon_dot_general(
          jnp.ones((4, 16), jnp.float16),
          jnp.ones((16, 8), jnp.float16),
          (((1,), (0,)), ((), ())),
      )
    with self.assertRaisesRegex(NotImplementedError, 'floating-point or exact'):
      primitives.canon_dot_general(
          jnp.ones((4, 16), jnp.bfloat16),
          jnp.ones((16, 8), jnp.int8),
          (((1,), (0,)), ((), ())),
          preferred_element_type=jnp.bfloat16,
      )
    with self.assertRaisesRegex(NotImplementedError, 'floating-point or exact'):
      primitives.canon_dot_general(
          jnp.ones((4, 16), jnp.int8),
          jnp.ones((16, 8), jnp.int8),
          (((1,), (0,)), ((), ())),
          preferred_element_type=jnp.bfloat16,
      )
    with self.assertRaisesRegex(NotImplementedError, 'floating-point or exact'):
      primitives.canon_dot_general(
          jnp.ones((4, 16), jnp.complex64),
          jnp.ones((16, 8), jnp.complex64),
          (((1,), (0,)), ((), ())),
      )
    # Exact integer dot passes through.
    xi = jnp.ones((4, 16), jnp.int32)
    wi = jnp.ones((16, 8), jnp.int32)
    np.testing.assert_array_equal(
        primitives.canon_dot_general(xi, wi, (((1,), (0,)), ((), ()))),
        xi @ wi,
    )

  def test_out_sharding_propagated_and_fp8_k_block_16_upcasts(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))
    out_shd = jax.sharding.NamedSharding(mesh, P('x', None))
    x = jnp.ones((4, 16), jnp.float32)
    w = jnp.ones((16, 8), jnp.float32)
    with (
        mesh,
        mock.patch.object(
            canon_dot,
            '_dot_2d',
            autospec=True,
            side_effect=lambda a, b, *, out_dtype=None, w_nk=False, **_: (
                jnp.dot(a, b).astype(out_dtype)
            ),
        ),
        mock.patch.object(
            lax, 'with_sharding_constraint', wraps=lax.with_sharding_constraint
        ) as spy_wsc,
    ):
      out = jax.jit(
          lambda a, b: primitives.canon_dot_general(
              a, b, (((1,), (0,)), ((), ())), out_sharding=out_shd
          )
      )(x, w)
    self.assertEqual(out.shape, (4, 8))
    self.assertTrue(
        any(call.args[1] == out_shd for call in spy_wsc.call_args_list)
    )

    seen_dtypes = []

    def fake_pallas(*args, **kwargs):
      del args, kwargs
      def _call(x_in, w_in):
        seen_dtypes.append((x_in.dtype, w_in.dtype))
        return jnp.zeros((x_in.shape[1], 128), jnp.bfloat16)
      return _call

    with (
        mock.patch.object(
            canon_dot, '_has_native_fp8', autospec=True, return_value=True
        ),
        mock.patch.object(
            canon_dot.pl, 'pallas_call', autospec=True, side_effect=fake_pallas
        ),
    ):
      canon_dot._split_k_partials_sum(
          jnp.zeros((1, 16, 16), jnp.float8_e4m3fn),
          jnp.zeros((1, 1, 16, 128), jnp.float8_e4m3fn),
          jnp.bfloat16,
          block_n=128,
      )
      # Mixed (bf16, fp8) with k_block=16 must also upcast to bf16.
      canon_dot._split_k_partials_sum(
          jnp.zeros((1, 16, 16), jnp.bfloat16),
          jnp.zeros((1, 1, 16, 128), jnp.float8_e4m3fn),
          jnp.bfloat16,
          block_n=128,
      )
    self.assertEqual(
        seen_dtypes,
        [
            (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)),
            (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)),
        ],
    )

  def test_local_dot_downcasts_wider_weight_and_streams_k(self):
    seen = []

    def fake_pallas(*args, **kwargs):
      del args
      seen.append(kwargs)
      def _call(x_in, w_in):
        seen.append((x_in.dtype, w_in.dtype, x_in.shape, w_in.shape))
        return jnp.zeros((x_in.shape[0], 256), jnp.bfloat16)
      return _call

    tpu_info_256 = mock.Mock(
        mxu_column_size=256, vmem_capacity_bytes=32 << 20
    )
    with (
        mock.patch.object(jax, 'default_backend', return_value='tpu'),
        mock.patch.object(
            canon_dot.pltpu, 'get_tpu_info', return_value=tpu_info_256
        ),
        mock.patch.object(
            canon_dot.pl, 'pallas_call', autospec=True, side_effect=fake_pallas
        ),
    ):
      out = canon_dot._local_dot(
          jnp.zeros((16, 12288), jnp.bfloat16),
          jnp.zeros((12288, 64), jnp.float32),
          jnp.bfloat16,
          num_blocks=8,
      )
    self.assertEqual(out.shape, (16, 64))
    grid_spec = seen[0]['grid_spec']
    self.assertEqual(grid_spec.grid[-1], 8)
    self.assertEqual(len(grid_spec.scratch_shapes), 4)
    self.assertEqual(seen[1][0], jnp.dtype(jnp.bfloat16))
    self.assertEqual(seen[1][1], jnp.dtype(jnp.bfloat16))


if __name__ == '__main__':
  absltest.main()
