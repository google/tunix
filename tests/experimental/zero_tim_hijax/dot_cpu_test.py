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
"""Hermetic CPU unit tests for dot_utils, reduce_utils, sharded_dot, and CanonDot."""

from __future__ import annotations

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
from jax.sharding import AbstractMesh
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.experimental.zero_tim_hijax import primitives
from tunix.experimental.zero_tim_hijax.utils import dot_utils
from tunix.experimental.zero_tim_hijax.utils import reduce_utils
from tunix.experimental.zero_tim_hijax.utils import sharded_dot


class DotUtilsCpuTest(parameterized.TestCase):

  @parameterized.parameters(
      (256, 8),
      (1536, 8),
      (2048, 8),
      (2112, 4),
      (704, 4),
      (32, 2),
      (16, 1),
      (12, None),
  )
  def test_k_blocks(self, k: int, expected: int | None):
    self.assertEqual(dot_utils.k_blocks(k), expected)

  def test_global_block_n(self):
    self.assertEqual(dot_utils.global_block_n(128, 256), 128)
    self.assertEqual(dot_utils.global_block_n(1536, 256), 512)
    self.assertEqual(dot_utils.global_block_n(2048, 256), 2048)

  def test_split_k_partials_sum_empty_batch_returns_zeros(self):
    x = jnp.zeros((2, 0, 128), jnp.bfloat16)
    w = jnp.zeros((1, 2, 128, 128), jnp.bfloat16)
    out = dot_utils.split_k_partials_sum(x, w, jnp.bfloat16, block_n=128)
    self.assertEqual(out.shape, (0, 128))
    self.assertEqual(out.dtype, jnp.bfloat16)

  def test_split_k_partials_sum_rejects_non_power_of_two(self):
    x = jnp.zeros((3, 16, 128), jnp.bfloat16)
    w = jnp.zeros((1, 3, 128, 128), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, 'power-of-two'):
      dot_utils.split_k_partials_sum(x, w, jnp.bfloat16, block_n=128)


class ReduceUtilsCpuTest(absltest.TestCase):

  def test_hard_round_bf16_f32_and_rejects_f16(self):
    x = jnp.array([1.23456, -2.5], jnp.float32)
    np.testing.assert_array_equal(
        reduce_utils.hard_round(x, jnp.bfloat16), x.astype(jnp.bfloat16)
    )
    np.testing.assert_array_equal(reduce_utils.hard_round(x, jnp.float32), x)
    with self.assertRaisesRegex(ValueError, 'bf16'):
      reduce_utils.hard_round(x, jnp.float16)

  def test_rounded_add_and_tree_sum(self):
    parts = [
        jnp.array([1.0, 2.0], jnp.bfloat16),
        jnp.array([3.0, 4.0], jnp.bfloat16),
        jnp.array([5.0, 6.0], jnp.bfloat16),
        jnp.array([7.0, 8.0], jnp.bfloat16),
    ]
    out = jax.jit(reduce_utils.tree_sum)(parts)
    np.testing.assert_array_equal(out, jnp.array([16.0, 20.0], jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, 'power-of-two'):
      reduce_utils.tree_sum(parts[:3])

  def test_ordered_sum_power_of_two_and_odd(self):
    # Non-power-of-two (3) exercises the left-fold branch.
    arr = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], jnp.bfloat16)
    out = jax.jit(reduce_utils.ordered_sum)(arr)
    np.testing.assert_array_equal(out, jnp.array([9.0, 12.0], jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, 'partials'):
      reduce_utils.ordered_sum(jnp.zeros((0, 2), jnp.bfloat16))


class ShardedDotPlanCpuTest(absltest.TestCase):

  def test_plan_keeps_n_sharding_when_lane_aligned(self):
    mesh = AbstractMesh((4,), ('tp',))
    # N=6144 over 4 chips -> 1536 per chip (multiple of 128), even though
    # 1536 is not a multiple of global_block_n(6144, 1536)=2048.
    plan = sharded_dot._plan(
        mesh, (64, 1536), (1536, 6144), P(None, None), P(None, 'tp'), w_nk=False
    )
    self.assertEqual(plan.k_axes, ())
    self.assertEqual(plan.w_free[1], ('tp',))
    x_sh, w_sh, out_sh = sharded_dot._shardings(mesh, plan, ndim=2)
    self.assertEqual(x_sh.spec, P(None, None))
    self.assertEqual(w_sh.spec, P(None, 'tp'))
    self.assertEqual(out_sh.spec, P(None, 'tp'))

  def test_plan_fsdp_gathers_weight_k_when_rows_sharded_on_same_axis(self):
    mesh = AbstractMesh((4, 2), ('fsdp', 'tp'))
    plan = sharded_dot._plan(
        mesh, (64, 1536), (1536, 1024), P('fsdp', None), P('fsdp', 'tp'), False
    )
    self.assertEqual(plan.k_axes, ())
    self.assertEqual(plan.m_axes, ('fsdp',))
    self.assertEqual(plan.w_free[1], ('tp',))

  def test_plan_splits_k_for_row_parallel_tp(self):
    mesh = AbstractMesh((4, 2), ('fsdp', 'tp'))
    plan = sharded_dot._plan(
        mesh, (64, 1536), (1536, 1024), P('fsdp', 'tp'), P('tp', None), False
    )
    self.assertEqual(plan.k_axes, ('tp',))
    self.assertEqual(plan.m_axes, ('fsdp',))


class CanonDotDispatchCpuTest(absltest.TestCase):

  def test_error_paths(self):
    x = jnp.zeros((8, 256), jnp.bfloat16)
    w_bad_k = jnp.zeros((128, 128), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, 'Contraction dim mismatch'):
      primitives.canon_dot(x, w_bad_k)

    # Batched float dot (not a weighted sum) raises NotImplementedError.
    with self.assertRaisesRegex(NotImplementedError, 'batched dot_general'):
      primitives.canon_dot_general(
          jnp.zeros((2, 4, 8), jnp.float32),
          jnp.zeros((2, 8, 4), jnp.float32),
          (((2,), (1,)), ((0,), (0,))),
      )

    # Batched weights under vmap raise NotImplementedError.
    with self.assertRaisesRegex(NotImplementedError, 'batched over its weight'):
      jax.vmap(primitives.canon_dot, in_axes=(0, 0))(
          jnp.zeros((2, 8, 256), jnp.bfloat16),
          jnp.zeros((2, 256, 128), jnp.bfloat16),
      )

  def test_rank1_rhs_dispatches_as_2d_column(self):
    seen = []

    def fake_dot(x, w, *, out_dtype=None, w_nk=False):
      seen.append((x.shape, w.shape, out_dtype, w_nk))
      return jnp.dot(x, w).astype(out_dtype)

    x = jnp.ones((4, 16), jnp.float32)
    v = jnp.ones((16,), jnp.float32)
    with mock.patch.object(primitives, 'canon_dot', fake_dot):
      out = primitives.canon_dot_general(x, v, (((1,), (0,)), ((), ())))
    self.assertEqual(out.shape, (4,))
    self.assertEqual(seen, [((4, 16), (16, 1), jnp.dtype(jnp.float32), False)])

  def test_mixed_dtype_promotes_out_dtype(self):
    seen = []

    def fake_dot(x, w, *, out_dtype=None, w_nk=False):
      seen.append(out_dtype)
      return jnp.dot(x, w).astype(out_dtype)

    x = jnp.ones((4, 16), jnp.bfloat16)
    w = jnp.ones((16, 8), jnp.float32)
    with mock.patch.object(primitives, 'canon_dot', fake_dot):
      out = primitives.canon_dot_general(x, w, (((1,), (0,)), ((), ())))
    self.assertEqual(out.dtype, jnp.float32)
    self.assertEqual(seen, [jnp.dtype(jnp.float32)])


if __name__ == '__main__':
  absltest.main()
