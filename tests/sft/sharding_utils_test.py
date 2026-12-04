# Copyright 2025 Google LLC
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

import os
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from tunix.sft import checkpoint_manager
from tunix.sft import sharding_utils
from tunix.utils import sharding_utils as core_sharding_utils

# CPU environment setup to simulate multi device env. A device count set by
# the caller wins: CI's SFT step forces 4 devices.
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=8')


class ShardingUtilsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='happy_path',
          batch_size=8,
          expected_pspec=shd.PartitionSpec(*('fsdp',)),
      ),
      dict(
          testcase_name='not_evenly_divisible',
          batch_size=9,
          expected_pspec=shd.PartitionSpec(),
      ),
      dict(
          testcase_name='not_enough_size',
          batch_size=7,
          expected_pspec=shd.PartitionSpec(),
      ),
  )
  def test_simple_reshard(self, batch_size, expected_pspec):
    device_cnt = jax.device_count()
    mesh = shd.Mesh(
        np.array(jax.devices()).reshape(device_cnt, 1),
        axis_names=('fsdp', 'tp'),
    )
    x = jnp.ones((batch_size, 4, 8))
    self.assertIsInstance(x.sharding, shd.SingleDeviceSharding)
    with mesh:
      x_sharded = sharding_utils.shard_input(x, ('fsdp',))
    assert isinstance(x_sharded.sharding, shd.NamedSharding)
    self.assertEqual(x_sharded.sharding.mesh, mesh)
    self.assertEqual(x_sharded.sharding.spec, expected_pspec)

  def test_reshard_across_meshes(self):
    device_cnt = jax.device_count()
    split_idx = device_cnt // 2
    mesh1 = shd.Mesh(
        np.array(jax.devices()[:split_idx]).reshape(1, split_idx),
        axis_names=('fsdp', 'tp'),
    )
    mesh2 = shd.Mesh(
        np.array(jax.devices()[split_idx:]).reshape(split_idx, 1),
        axis_names=('fsdp', 'tp'),
    )
    pspec = shd.PartitionSpec(*('tp',))
    x = jnp.ones((device_cnt, 4, 8))
    sharding = shd.NamedSharding(mesh1, pspec)
    x_sharded = jax.device_put(x, sharding)
    assert isinstance(x_sharded.sharding, shd.NamedSharding)
    self.assertEqual(x_sharded.sharding.mesh, mesh1)
    self.assertEqual(x_sharded.sharding.spec, pspec)

    with mesh2:
      x_resharded = sharding_utils.shard_input(x_sharded, ('fsdp',))
    assert isinstance(x_resharded.sharding, shd.NamedSharding)
    self.assertEqual(x_resharded.sharding.mesh, mesh2)
    self.assertEqual(
        x_resharded.sharding.spec,
        shd.PartitionSpec(*('fsdp',)),
    )
    self.assertEqual(
        x_resharded.addressable_data(0).shape, (device_cnt / split_idx, 4, 8)
    )

  def test_reshard_same_mesh_different_pspec(self):
    device_cnt = jax.device_count()
    mesh = shd.Mesh(
        np.array(jax.devices()).reshape(1, device_cnt),
        axis_names=('fsdp', 'tp'),
    )
    pspec1 = shd.PartitionSpec(*('tp',))
    pspec2 = shd.PartitionSpec(*('fsdp',))
    x = jnp.ones((device_cnt, 4, 8))
    sharding = shd.NamedSharding(mesh, pspec1)
    x_sharded = jax.device_put(x, sharding)
    assert isinstance(x_sharded.sharding, shd.NamedSharding)
    self.assertEqual(x_sharded.sharding.mesh, mesh)
    self.assertEqual(x_sharded.sharding.spec, pspec1)

    with mesh:
      x_resharded = sharding_utils.shard_input(x_sharded, ('fsdp',))
    assert isinstance(x_resharded.sharding, shd.NamedSharding)
    self.assertEqual(x_resharded.sharding.mesh, mesh)
    self.assertEqual(x_resharded.sharding.spec, pspec2)

  def test_noop_on_already_sharded_input(self):
    device_cnt = jax.device_count()
    mesh = shd.Mesh(
        np.array(jax.devices()).reshape(1, device_cnt),
        axis_names=('fsdp', 'tp'),
    )
    pspec = shd.PartitionSpec('fsdp')
    x = jnp.ones((device_cnt, 4, 8))
    sharding = shd.NamedSharding(mesh, pspec)
    x_sharded = jax.device_put(x, sharding)
    with mesh:
      x_resharded = sharding_utils.shard_input(x_sharded, ('fsdp',))
    self.assertIs(x_sharded, x_resharded)

    # If resharding happened, a new obj will be created
    with mesh:
      x_resharded = sharding_utils.shard_input(x_sharded, ('tp',))
    self.assertIsNot(x_sharded, x_resharded)

  def test_get_sharding_replicates_unknown_mesh_axis(self):
    device_cnt = jax.device_count()
    mesh = shd.Mesh(
        np.array(jax.devices()).reshape(device_cnt, 1),
        axis_names=('fsdp', 'tp'),
    )
    x = jnp.ones((device_cnt, 4, 8))
    sharding = sharding_utils.get_sharding(
        x, mesh, shd.PartitionSpec('norm')
    )
    self.assertEqual(sharding.mesh, mesh)
    self.assertEqual(sharding.spec, shd.PartitionSpec())

  @mock.patch('tunix.sft.sharding_utils.jax.make_array_from_process_local_data')
  def test_global_array_noop(self, mock_make_array):
    mock_make_array.side_effect = ValueError(
        "device_put's first argument must be a fully addressable array, but got value with devices {TpuDevice(id=0..."
    )
    device_cnt = jax.device_count()
    mesh = shd.Mesh(
        np.array(jax.devices()).reshape(1, device_cnt),
        axis_names=('fsdp', 'tp'),
    )

    x = mock.MagicMock(spec=jax.Array)
    x.is_fully_addressable = False
    x.ndim = 3

    with mesh:
      x_resharded = sharding_utils.shard_input(x, ('fsdp',))

    self.assertIs(x, x_resharded)
    mock_make_array.assert_not_called()

  def test_place_array_on_target_local_and_noop(self):
    self.assertIs(
        sharding_utils.place_array_on_target,
        core_sharding_utils.place_array_on_target,
    )
    self.assertIs(
        sharding_utils.place_arrays_on_targets,
        core_sharding_utils.place_arrays_on_targets,
    )
    device_cnt = jax.device_count()
    mesh = shd.Mesh(
        np.array(jax.devices()).reshape(device_cnt, 1),
        axis_names=('fsdp', 'tp'),
    )
    sharding = shd.NamedSharding(mesh, shd.PartitionSpec('fsdp'))
    host_arr = np.ones((device_cnt, 4), dtype=np.float32)
    placed = sharding_utils.place_array_on_target(host_arr, sharding)
    self.assertEqual(placed.sharding, sharding)
    self.assertIs(
        sharding_utils.place_array_on_target(placed, sharding), placed
    )

  @mock.patch('tunix.utils.sharding_utils.jax.make_array_from_callback')
  def test_place_array_on_target_multihost_and_non_addressable_guard(
      self, mock_from_callback
  ):
    sentinel = jnp.ones((4, 4), dtype=jnp.float32)
    mock_from_callback.return_value = sentinel

    multihost_sharding = mock.MagicMock(spec=shd.NamedSharding)
    multihost_sharding.is_fully_addressable = False

    host_arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = sharding_utils.place_array_on_target(host_arr, multihost_sharding)
    self.assertIs(out, sentinel)
    mock_from_callback.assert_called_once()
    shape_arg, sharding_arg, cb_arg = mock_from_callback.call_args[0]
    self.assertEqual(shape_arg, (4, 4))
    self.assertIs(sharding_arg, multihost_sharding)
    np.testing.assert_array_equal(
        cb_arg((slice(0, 2), slice(None))), host_arr[:2]
    )

    non_addressable_arr = mock.MagicMock(spec=jax.Array)
    non_addressable_arr.sharding = mock.MagicMock(spec=shd.NamedSharding)
    non_addressable_arr.is_fully_addressable = False
    with self.assertRaisesRegex(
        ValueError, 'Cannot re-place a non-fully-addressable'
    ):
      sharding_utils.place_array_on_target(
          non_addressable_arr, multihost_sharding
      )

  @mock.patch('tunix.utils.sharding_utils.jax.make_array_from_callback')
  @mock.patch('tunix.utils.sharding_utils.shd.NamedSharding')
  @mock.patch('tunix.utils.sharding_utils.jax.devices')
  def test_utils_shard_eager_multihost_uses_callback(
      self, mock_devices, mock_named_sharding, mock_from_callback
  ):
    fake_gpu = mock.MagicMock()
    fake_gpu.platform = 'gpu'
    mock_devices.return_value = [fake_gpu]
    multihost_sharding = mock.MagicMock(spec=shd.Sharding)
    multihost_sharding.is_fully_addressable = False
    mock_named_sharding.return_value = multihost_sharding
    sentinel = jnp.ones((8, 4), dtype=jnp.float32)
    mock_from_callback.return_value = sentinel

    device_cnt = len(jax.local_devices())
    mesh = shd.Mesh(
        np.array(jax.local_devices()).reshape(device_cnt, 1),
        axis_names=('fsdp', 'tp'),
    )
    host_arr = np.arange(32, dtype=np.float32).reshape(8, 4)
    with mesh:
      out = core_sharding_utils.shard(host_arr, ('fsdp', None), eager=True)
    self.assertIs(out, sentinel)
    mock_from_callback.assert_called_once()

    already_sharded = mock.MagicMock(spec=jax.Array)
    already_sharded.sharding = multihost_sharding
    already_sharded.is_fully_addressable = False
    with mesh:
      self.assertIs(
          core_sharding_utils.shard(
              already_sharded, ('fsdp', None), eager=True
          ),
          already_sharded,
      )

    mismatched_non_addressable = mock.MagicMock(spec=jax.Array)
    mismatched_non_addressable.sharding = mock.MagicMock(spec=shd.Sharding)
    mismatched_non_addressable.is_fully_addressable = False
    with mesh, self.assertRaisesRegex(
        ValueError, 'Cannot re-place a non-fully-addressable'
    ):
      core_sharding_utils.shard(
          mismatched_non_addressable, ('fsdp', None), eager=True
      )

  @mock.patch(
      'tunix.sft.checkpoint_manager.sharding_utils.place_array_on_target'
  )
  @mock.patch(
      'tunix.sft.checkpoint_manager.ocp_utils.fully_replicated_host_local_array_to_global_array'
  )
  def test_convert_host_local_array_uses_place_array_on_target_fallback(
      self, mock_ocp_to_global, mock_place
  ):
    mock_ocp_to_global.side_effect = ValueError('non-contiguous devices')
    sentinel = jnp.ones((4,), dtype=jnp.float32)
    mock_place.return_value = sentinel

    local_arr = jax.device_put(
        np.ones((4,), dtype=np.float32), jax.local_devices()[0]
    )
    out = checkpoint_manager._convert_host_local_array(local_arr)
    self.assertIs(out, sentinel)
    mock_place.assert_called_once()

  def test_place_arrays_on_targets_batches_local_and_handles_multihost(self):
    self.assertEqual(sharding_utils.place_arrays_on_targets([], []), [])
    with self.assertRaisesRegex(ValueError, 'Length mismatch'):
      sharding_utils.place_arrays_on_targets(
          [np.ones((2,), dtype=np.float32)], []
      )

    local_dev = jax.local_devices()[0]
    arrs = [
        np.arange(4, dtype=np.float32),
        np.arange(6, dtype=np.float32).reshape(2, 3),
    ]
    with mock.patch.object(
        jax, 'device_put', wraps=jax.device_put
    ) as mock_device_put:
      placed = sharding_utils.place_arrays_on_targets(
          arrs, [local_dev, local_dev]
      )
    self.assertEqual(mock_device_put.call_count, 1)
    for out, expected in zip(placed, arrs, strict=True):
      np.testing.assert_array_equal(out, expected)

    multihost_sharding = mock.MagicMock(spec=shd.NamedSharding)
    multihost_sharding.is_fully_addressable = False
    with (
        mock.patch.object(
            jax, 'device_put', wraps=jax.device_put
        ) as mock_device_put,
        mock.patch.object(
            jax,
            'make_array_from_callback',
            side_effect=lambda shape, s, cb: jnp.asarray(
                cb(tuple(slice(0, d) for d in shape))
            ),
        ) as mock_from_callback,
    ):
      placed_mh = sharding_utils.place_arrays_on_targets(
          arrs, [multihost_sharding, multihost_sharding]
      )
    mock_device_put.assert_not_called()
    self.assertEqual(mock_from_callback.call_count, 2)
    for out, expected in zip(placed_mh, arrs, strict=True):
      np.testing.assert_array_equal(out, expected)


class GetShardingTest(parameterized.TestCase):
  """`get_sharding`: compound mesh axes and `leading_dim_factor`."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest('needs 4 devices')
    # 4 devices, as in CI: the compound axis ('dp', 'fsdp') has 4 shards
    # while dp and fsdp have 2 each; tp has 1.
    self.mesh = shd.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2, 1), ('dp', 'fsdp', 'tp')
    )

  @parameterized.product(
      rows=[1, 2, 3, 4, 6, 8],
      pspec=[
          shd.PartitionSpec('fsdp'),
          shd.PartitionSpec(('dp', 'fsdp')),
          shd.PartitionSpec(('dp', 'fsdp'), 'tp'),
          shd.PartitionSpec(None, 'tp'),
          shd.PartitionSpec('fsdp', None, 'tp'),
          shd.PartitionSpec('norm'),
          shd.PartitionSpec(),
      ],
  )
  def test_by_default_shards_exactly_what_jax_can_place(self, rows, pspec):
    # leading_dim_factor=1: `pspec` if JAX can place the array with it,
    # otherwise replicated, never an error.
    x = np.ones((rows, 2))
    try:
      jax.device_put(x, shd.NamedSharding(self.mesh, pspec))
      want = pspec
    except ValueError:
      want = shd.PartitionSpec()
    self.assertEqual(
        sharding_utils.get_sharding(x, self.mesh, pspec).spec, want
    )

  def test_compound_axis_is_judged_by_the_product_of_its_sizes(self):
    pspec = shd.PartitionSpec(('dp', 'fsdp'))
    two_rows = np.ones((2, 3))
    # 2 rows divide dp=2 and fsdp=2 but not the 4 shards of ('dp', 'fsdp'):
    # JAX rejects that sharding, so it is replicated.
    with self.assertRaises(ValueError):
      jax.device_put(two_rows, shd.NamedSharding(self.mesh, pspec))
    self.assertEqual(
        sharding_utils.get_sharding(two_rows, self.mesh, pspec).spec,
        shd.PartitionSpec(),
    )
    self.assertEqual(
        sharding_utils.get_sharding(np.ones((4, 3)), self.mesh, pspec).spec,
        pspec,
    )
    # Process-local rows: 2 rows x 2 processes fill the 4 shards.
    self.assertEqual(
        sharding_utils.get_sharding(
            two_rows, self.mesh, pspec, leading_dim_factor=2
        ).spec,
        pspec,
    )
    with self.assertRaisesRegex(
        ValueError, r'axis 0 of size 2 is not divisible by 4'
    ):
      sharding_utils.get_sharding(
          np.ones((1, 3)), self.mesh, pspec, leading_dim_factor=2
      )

  def test_factor_judges_axis_0_by_its_global_size(self):
    pspec = shd.PartitionSpec('fsdp')
    mesh = shd.Mesh(np.array(jax.devices()[:4]).reshape(4, 1), ('fsdp', 'tp'))
    local = np.ones((2, 5))
    # 2 local rows alone do not divide fsdp=4: replicated, as on main.
    self.assertEqual(
        sharding_utils.get_sharding(local, mesh, pspec).spec,
        shd.PartitionSpec(),
    )
    # 2 local rows x 2 processes do; 3 x 2 do not.
    self.assertEqual(
        sharding_utils.get_sharding(
            local, mesh, pspec, leading_dim_factor=2
        ).spec,
        pspec,
    )
    with self.assertRaisesRegex(ValueError, 'must not be replicated'):
      sharding_utils.get_sharding(
          np.ones((3, 5)), mesh, pspec, leading_dim_factor=2
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='later_axis_does_not_divide',
          shape=(2, 3),
          pspec=shd.PartitionSpec('dp', 'fsdp'),
          stock=shd.PartitionSpec(),
          reason='axis 1 of size 3 is not divisible by 2',
      ),
      dict(
          testcase_name='axis_0_not_sharded',
          shape=(2, 2),
          pspec=shd.PartitionSpec(None, 'tp'),
          stock=shd.PartitionSpec(None, 'tp'),
          reason='axis 0 is not sharded',
      ),
      dict(
          testcase_name='empty_spec',
          shape=(2, 2),
          pspec=shd.PartitionSpec(),
          stock=shd.PartitionSpec(),
          reason='axis 0 is not sharded',
      ),
      dict(
          testcase_name='missing_mesh_axis',
          shape=(2, 2),
          pspec=shd.PartitionSpec('norm'),
          stock=shd.PartitionSpec(),
          reason="the mesh has no axis 'norm'",
      ),
      dict(
          testcase_name='too_few_axes',
          shape=(4,),
          pspec=shd.PartitionSpec('fsdp', 'tp'),
          stock=shd.PartitionSpec(),
          reason='fewer than 2 axes',
      ),
  )
  def test_factor_above_1_never_replicates_rows(
      self, shape, pspec, stock, reason
  ):
    x = np.ones(shape)
    self.assertEqual(
        sharding_utils.get_sharding(x, self.mesh, pspec).spec, stock
    )
    with self.assertRaisesRegex(ValueError, reason):
      sharding_utils.get_sharding(x, self.mesh, pspec, leading_dim_factor=2)

  def test_rank_0_is_replicated_with_any_factor(self):
    for factor in (1, 2):
      sharding = sharding_utils.get_sharding(
          np.float32(0.5),
          self.mesh,
          shd.PartitionSpec('fsdp'),
          leading_dim_factor=factor,
      )
      self.assertEqual(sharding.spec, shd.PartitionSpec())

  def test_factor_must_be_positive(self):
    x = np.ones((4, 2))
    with self.assertRaisesRegex(ValueError, 'must be positive'):
      sharding_utils.get_sharding(
          x, self.mesh, shd.PartitionSpec('fsdp'), leading_dim_factor=0
      )
    with self.mesh, self.assertRaisesRegex(ValueError, 'must be positive'):
      sharding_utils.shard_input(x, ('fsdp',), leading_dim_factor=0)


class ShardInputLeadingDimFactorTest(absltest.TestCase):
  """`shard_input(..., leading_dim_factor=...)` (one real process)."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest('needs 4 devices')
    self.mesh = shd.Mesh(
        np.array(jax.devices()[:4]).reshape(4, 1), ('fsdp', 'tp')
    )

  def test_factor_above_1_passes_the_global_shape(self):
    batch = {'rows': np.ones((2, 3)), 'scalar': np.float32(0.5)}
    with (
        self.mesh,
        mock.patch.object(
            sharding_utils.jax, 'make_array_from_process_local_data'
        ) as make_array,
    ):
      sharding_utils.shard_input(batch, ('fsdp',), leading_dim_factor=2)
    rows_call, scalar_call = make_array.call_args_list
    sharding, local, global_shape = rows_call.args
    self.assertEqual(sharding.spec, shd.PartitionSpec('fsdp'))
    self.assertIs(local, batch['rows'])
    self.assertEqual(global_shape, (4, 3))
    # A scalar has no rows: replicated, with its own shape.
    self.assertEqual(scalar_call.args[0].spec, shd.PartitionSpec())
    self.assertLen(scalar_call.args, 2)

  def test_default_factor_keeps_the_stock_call(self):
    x = np.ones((2, 3))
    with (
        self.mesh,
        mock.patch.object(
            sharding_utils.jax, 'make_array_from_process_local_data'
        ) as make_array,
    ):
      sharding_utils.shard_input(x, ('fsdp',))
    (sharding, local), kwargs = make_array.call_args
    # 2 rows do not divide fsdp=4: replicated, as on main.
    self.assertEqual(sharding.spec, shd.PartitionSpec())
    self.assertIs(local, x)
    self.assertEqual(kwargs, {})

  def test_factor_above_1_raises_instead_of_replicating(self):
    with (
        self.mesh,
        mock.patch.object(
            sharding_utils.jax, 'make_array_from_process_local_data'
        ) as make_array,
    ):
      with self.assertRaisesRegex(ValueError, 'axis 0 of size 6'):
        sharding_utils.shard_input(
            np.ones((3, 2)), ('fsdp',), leading_dim_factor=2
        )
    make_array.assert_not_called()

  def test_without_a_mesh(self):
    x = np.ones((4, 3))
    self.assertIs(sharding_utils.shard_input(x, ('fsdp',)), x)
    with self.assertRaisesRegex(ValueError, 'needs an active mesh'):
      sharding_utils.shard_input(x, ('fsdp',), leading_dim_factor=2)


if __name__ == '__main__':
  absltest.main()
