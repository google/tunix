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

"""Tests for `tunix.utils.reshard`."""

import os
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax import sharding
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np
from tunix.tests import multiprocess_test_utils
from tunix.tests import test_common as tc
from tunix.utils import reshard

import multiprocessing

_NUM_PROCESSES = 2

os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'


class ReshardTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.num_cpus = 4
    tc.safe_set_n_cpu_devices(self.num_cpus)
    self.device_count = jax.device_count()

  def test_reshard_pytree_with_prng_key_fry(self):
    tp_size = 2 if self.device_count >= 2 else 1
    fsdp_size = self.device_count // tp_size
    mesh = sharding.Mesh(
        np.array(jax.devices()[: (fsdp_size * tp_size)]).reshape(
            fsdp_size, tp_size
        ),
        ('fsdp', 'tp'),
    )

    source_tree = {
        'weight': jnp.ones((fsdp_size, tp_size), dtype=jnp.bfloat16),
        'key': jax.random.key(42),
    }
    target_shardings = {
        'weight': sharding.NamedSharding(
            mesh, sharding.PartitionSpec('fsdp', 'tp')
        ),
        'key': sharding.NamedSharding(mesh, sharding.PartitionSpec()),
    }
    resharded = reshard.reshard_pytree(
        source_tree, target_shardings, cache_plan=False
    )
    self.assertEqual(resharded['weight'].shape, (fsdp_size, tp_size))
    self.assertEqual(str(resharded['weight'].dtype), 'bfloat16')
    self.assertTrue(
        jax.dtypes.issubdtype(resharded['key'].dtype, jax.dtypes.prng_key)
    )
    self.assertEqual(
        jax.random.key_impl(resharded['key']),
        jax.random.key_impl(source_tree['key']),
    )

  def test_get_shardings_on_mesh_replicates_missing_axes(self):
    devices = np.array(jax.devices()[:4])
    actor_mesh = sharding.Mesh(devices.reshape(2, 2), ('fsdp', 'tp'))
    rollout_mesh = sharding.Mesh(devices.reshape(2, 2), ('dp', 'tp'))

    def _param(spec, actor_spec):
      value = jax.device_put(
          jnp.ones((4, 4)),
          sharding.NamedSharding(
              actor_mesh, sharding.PartitionSpec(*actor_spec)
          ),
      )
      return nnx.Param(value, out_sharding=spec)

    class _Model(nnx.Module):

      def __init__(self):
        self.a_replicated = _param((None, None), (None, None))
        self.b_dp_fsdp = _param((('dp', 'fsdp'), None), ('fsdp', None))
        self.c_fsdp_tp = _param(('fsdp', 'tp'), ('fsdp', 'tp'))

    memory_kind = jax.devices()[0].default_memory().kind
    shardings = reshard.get_shardings_on_mesh(
        nnx.state(_Model()), rollout_mesh, memory_kind
    )

    def _on_rollout(*spec):
      return sharding.NamedSharding(
          rollout_mesh, sharding.PartitionSpec(*spec), memory_kind=memory_kind
      )

    self.assertEqual(
        jax.tree.leaves(shardings),
        [
            _on_rollout(None, None),
            _on_rollout('dp', None),
            _on_rollout(None, 'tp'),
        ],
    )

  def test_delete_unaliased_keeps_shared_buffers(self):
    deleted = jnp.ones((4,)) + 1
    kept = jnp.ones((4,)) + 2
    already_deleted = jnp.ones((4,)) + 3
    already_deleted.delete()

    reshard.delete_unaliased(
        {'deleted': deleted, 'kept': kept, 'already': already_deleted},
        keep={'kept': kept},
    )

    self.assertTrue(deleted.is_deleted())
    self.assertFalse(kept.is_deleted())
    self.assertTrue(already_deleted.is_deleted())

  def test_delete_unaliased_handles_non_pjrt_backend_error(self):
    arr = jnp.ones((4,)) + 1

    class _FakeData:

      def __init__(self, msg: str):
        self._msg = msg

      def unsafe_buffer_pointer(self):
        raise jax.errors.JaxRuntimeError(self._msg)

    class _FakeArray:

      def __init__(self, msg: str):
        self.addressable_shards = [mock.Mock(data=_FakeData(msg))]
        self.deleted = False

      def is_deleted(self) -> bool:
        return self.deleted

      def delete(self) -> None:
        self.deleted = True

    ifrt_arr = _FakeArray('UNIMPLEMENTED: PjRt-compatible backend only')
    reshard.delete_unaliased({'x': arr}, keep={'k': ifrt_arr})
    self.assertFalse(arr.is_deleted())

    other_arr = _FakeArray('INTERNAL: unexpected backend failure')
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, 'unexpected backend failure'
    ):
      reshard.delete_unaliased({'x': arr}, keep={'k': other_arr})
    self.assertFalse(arr.is_deleted())

  def test_reshard_in_place_frees_source(self):
    mesh = sharding.Mesh(
        np.array(jax.devices()[:2]).reshape(2, 1), ('fsdp', 'tp')
    )
    src = jax.device_put(
        jnp.arange(8.0).reshape(4, 2),
        sharding.NamedSharding(mesh, sharding.PartitionSpec('fsdp')),
    )
    expected = np.asarray(src)
    replicated = sharding.NamedSharding(mesh, sharding.PartitionSpec())

    resharded = reshard.reshard_in_place({'w': src}, {'w': replicated})

    self.assertTrue(src.is_deleted())
    self.assertEqual(resharded['w'].sharding, replicated)
    np.testing.assert_array_equal(np.asarray(resharded['w']), expected)


# name: (shape, dtype, source spec, target spec). The targets mix replicated
# layouts (assembled from the gathered buffers) and sharded ones (sliced by a
# local jit). Every dim divides the mesh axis sizes used below (4, 2 or 1).
_LEAVES = {
    'a_embed': ((16, 8), np.float32, ('data', 'model'), (None, 'tp')),
    'b_norm': ((8,), np.float32, ('model',), ()),
    'c_kernel': (
        (4, 8, 8),
        jnp.bfloat16,
        (None, 'data', 'model'),
        (None, None, 'tp'),
    ),
    'd_bias': ((8,), jnp.bfloat16, (), ()),
    'e_step': ((16,), np.int32, (('data', 'model'),), ('tp',)),
}


def _named(mesh, *spec) -> sharding.NamedSharding:
  return sharding.NamedSharding(mesh, sharding.PartitionSpec(*spec))


def _tree(src_mesh, dst_mesh, names=tuple(_LEAVES)):
  """Source leaves over `src_mesh`, target shardings over `dst_mesh`."""
  rng = np.random.default_rng(0)
  source, target, values = {}, {}, {}
  for name in names:
    shape, dtype, src_spec, dst_spec = _LEAVES[name]
    if np.issubdtype(dtype, np.integer):
      value = rng.integers(-1000, 1000, shape).astype(dtype)
    else:
      value = rng.standard_normal(shape).astype(dtype)
    source[name] = jax.make_array_from_callback(
        shape, _named(src_mesh, *src_spec), lambda index, v=value: v[index]
    )
    target[name] = _named(dst_mesh, *dst_spec)
    values[name] = value
  return source, target, values


def _bridged_transfers(x, target) -> bool:
  """`_mc_transfers` for the leaves of one process.

  They are fully addressable, so `_mc_transfers` never moves them; this moves
  every leaf that changes devices, as a leaf that spans processes would be.

  Args:
    x: A source leaf.
    target: Its target sharding.
  """
  return (
      isinstance(x, jax.Array)
      and isinstance(target, sharding.Sharding)
      and isinstance(x.sharding, sharding.NamedSharding)
      and target.device_set != x.sharding.device_set
  )


def _spanning(src_sharding, dtype=np.dtype(np.float32)):
  """A stand-in for a source leaf that spans processes."""
  leaf = mock.MagicMock(spec=jax.Array)
  leaf.dtype = dtype
  leaf.is_fully_addressable = False
  leaf.sharding = src_sharding
  return leaf


def _global_sharding(devices):
  """A stand-in for a target sharding that spans processes."""
  target = mock.MagicMock(spec=sharding.Sharding)
  target.is_fully_addressable = False
  target.device_set = set(devices)
  return target


def _device(process_index):
  device = mock.MagicMock()
  device.process_index = process_index
  return device


def _buffers(x) -> dict[jax.Device, int]:
  return {
      s.device: s.data.unsafe_buffer_pointer() for s in x.addressable_shards
  }


class _MultiControllerTestCase(parameterized.TestCase):
  """A source mesh, a target mesh on a strict subset of its devices."""

  def setUp(self):
    super().setUp()
    devices = jax.devices()
    if len(devices) < 2:
      self.skipTest('needs at least 2 devices')
    # Every dim of `_LEAVES` divides 4, 2 and 1.
    half = next(h for h in (4, 2, 1) if 2 * h <= len(devices))
    self.src_mesh = sharding.Mesh(
        np.asarray(devices[: 2 * half]).reshape(2, half), ('data', 'model')
    )
    self.dst_mesh = sharding.Mesh(np.asarray(devices[:half]), ('tp',))
    self.enter_context(
        mock.patch.dict(
            reshard._MC_STATE, {'barrier_done': False, 'logged': False}
        )
    )

  def tree(self, names=tuple(_LEAVES)):
    return _tree(self.src_mesh, self.dst_mesh, names)

  def assert_placed(self, got, target, values):
    for name, value in values.items():
      with self.subTest(name=name):
        self.assertEqual(got[name].sharding, target[name])
        self.assertEqual(got[name].dtype, value.dtype)
        for shard in got[name].addressable_shards:
          self.assertEqual(
              np.asarray(shard.data).tobytes(), value[shard.index].tobytes()
          )


class MultiControllerRoutingTest(_MultiControllerTestCase):

  def test_single_process_keeps_the_stock_reshard_functions(self):
    reshard_fn = reshard._get_reshard_fn_jax_device_put(donate=True)
    self.assertIs(reshard_fn.func, jax.device_put)
    self.assertEqual(reshard_fn.keywords, {'donate': True})

  def test_get_reshard_fn_four_arg_wrapper_compatibility(self):
    source, target, values = self.tree()

    def _four_arg_wrapper(
        cache_resharding_plans: bool,
        donate: bool,
        use_experimental_pre_reshard: bool,
        get_reshard_fns=None,  # pylint: disable=unused-argument
    ):
      return reshard._get_reshard_fn_jax_device_put(
          cache_resharding_plans=cache_resharding_plans,
          donate=donate,
          use_experimental_pre_reshard=use_experimental_pre_reshard,
      )

    with mock.patch.object(reshard, '_get_reshard_fn', _four_arg_wrapper):
      got = reshard.reshard_pytree(source, target, cache_plan=False)
    self.assert_placed(got, target, values)

  def test_leaf_spanning_processes_onto_local_devices_is_routed(self):
    leaf = _spanning(_named(self.src_mesh, 'data'))
    dst = _named(self.dst_mesh)
    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            reshard,
            '_multicontroller_reshard',
            autospec=True,
            return_value={'w': 'mc'},
        ) as run_mc,
        mock.patch.object(
            reshard, '_multicontroller_pre_reshard_barrier', autospec=True
        ) as run_barrier,
        mock.patch.object(
            jax, 'device_put', autospec=True, return_value='stock'
        ) as run_device_put,
    ):
      reshard_fn = reshard._get_reshard_fn_jax_device_put(
          donate=True, pre_reshard_barrier=False
      )
      self.assertEqual(reshard_fn({'w': leaf}, {'w': dst}), {'w': 'mc'})
      run_mc.assert_called_once_with({'w': leaf}, {'w': dst}, donate=True)
      run_barrier.assert_not_called()
      run_device_put.assert_not_called()

      # Fully addressable leaves only: delegates straight to jax.device_put.
      run_mc.reset_mock()
      reshard._MC_STATE['logged'] = False
      source, target, _ = self.tree()
      self.assertEqual(reshard_fn(source, target), 'stock')
      run_mc.assert_not_called()
      run_barrier.assert_not_called()
      self.assertFalse(reshard._MC_STATE['logged'])
      run_device_put.assert_called_once_with(source, target, donate=True)

      # Tree mismatch: delegates to jax.device_put (which raises on mismatch).
      run_device_put.reset_mock()
      self.assertEqual(reshard_fn({'w': leaf}, [dst]), 'stock')
      run_mc.assert_not_called()
      run_device_put.assert_called_once_with({'w': leaf}, [dst], donate=True)

    self.assertFalse(hasattr(reshard, '_env_flag'))
    self.assertFalse(hasattr(reshard, '_use_multicontroller_reshard'))

  def test_which_leaves_take_the_multicontroller_transfer(self):
    src = _named(self.src_mesh, 'data')
    src_devices = [_device(0), _device(1)]
    src_global = mock.MagicMock(spec=sharding.NamedSharding)
    src_global.device_set = set(src_devices)
    other_devices = [_device(0), _device(1)]
    single = sharding.SingleDeviceSharding(jax.devices()[0])
    cases = [
        ('process-local target', _spanning(src), _named(self.dst_mesh), True),
        ('fully addressable leaf', jnp.zeros(8), _named(self.dst_mesh), False),
        ('not an array', np.zeros(8), _named(self.dst_mesh), False),
        ('not a sharding', _spanning(src), None, False),
        ('source not named', _spanning(single), _named(self.dst_mesh), False),
        (
            'extended dtype',
            _spanning(src, jax.random.key(0).dtype),
            _named(self.dst_mesh),
            False,
        ),
        (
            'same devices, device_put reshards',
            _spanning(src_global),
            _global_sharding(src_devices),
            False,
        ),
        (
            'other devices of the same processes',
            _spanning(src_global),
            _global_sharding(other_devices),
            True,
        ),
        (
            'devices of another process',
            _spanning(src_global),
            _global_sharding([_device(0), _device(2)]),
            False,
        ),
        (
            'empty target device set',
            _spanning(src_global),
            _global_sharding([]),
            False,
        ),
    ]
    for name, x, target, want in cases:
      with self.subTest(name):
        self.assertEqual(reshard._mc_transfers(x, target), want)

  def test_fully_addressable_target_on_disjoint_process_is_not_transferred(
      self,
  ):
    src_global = mock.MagicMock(spec=sharding.NamedSharding)
    src_global.device_set = {_device(0), _device(1)}
    x = _spanning(src_global)

    def _local_sharding(proc_id):
      target = mock.MagicMock(spec=sharding.Sharding)
      target.is_fully_addressable = True
      target.device_set = {_device(proc_id)}
      return target

    # Process 2 holds no source devices, so it must return False uniformly
    # instead of entering `_multicontroller_pre_reshard_barrier()` alone.
    self.assertFalse(reshard._mc_transfers(x, _local_sharding(2)))
    # Host-local targets on processes that hold source devices still transfer.
    self.assertTrue(reshard._mc_transfers(x, _local_sharding(0)))
    self.assertTrue(reshard._mc_transfers(x, _local_sharding(1)))

  @parameterized.parameters(True, False)
  def test_reshard_pytree_passes_pre_reshard_barrier(self, barrier):
    source, target, values = self.tree()
    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(reshard, '_mc_transfers', _bridged_transfers),
        mock.patch.object(
            multihost_utils,
            'process_allgather',
            autospec=True,
            side_effect=lambda x: np.stack([x, x], axis=0),
        ),
        mock.patch.object(
            reshard, '_multicontroller_pre_reshard_barrier', autospec=True
        ) as run_barrier,
    ):
      got = reshard.reshard_pytree(source, target, pre_reshard_barrier=barrier)
    self.assertEqual(run_barrier.call_count, int(barrier))
    self.assertTrue(reshard._MC_STATE['logged'])
    self.assert_placed(got, target, values)


class MultiControllerTransferTest(_MultiControllerTestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(reshard, '_mc_transfers', _bridged_transfers)
    )
    self.gathers = []  # (number of leaves, replica buffers) per gather.
    gather_fn = reshard._mc_gather_fn

    def recording_gather_fn(mesh):
      gather = gather_fn(mesh)

      def recording_gather(*leaves):
        self.events.append('gather')
        reps = gather(*leaves)
        self.gathers.append((len(leaves), [_buffers(r) for r in reps]))
        self.replicas.extend(weakref.ref(r) for r in reps)
        return reps

      return recording_gather

    self.events = []
    self.replicas = []
    self.enter_context(
        mock.patch.object(reshard, '_mc_gather_fn', recording_gather_fn)
    )

  def test_places_every_leaf_bit_exactly(self):
    source, target, values = self.tree()
    got = reshard._multicontroller_reshard(source, target, donate=False)
    self.assert_placed(got, target, values)
    for x in source.values():
      self.assertFalse(x.is_deleted())

  def test_one_jitted_gather_per_chunk_and_no_wait_per_leaf(self):
    source, target, values = self.tree()
    block = jax.block_until_ready
    waits = []

    def recording_block(x):
      self.events.append('wait')
      waits.append(x)
      return block(x)

    with mock.patch.object(jax, 'block_until_ready', recording_block):
      got = reshard._multicontroller_reshard(source, target, donate=False)
      # One gather for the five leaves, and nothing waited for.
      self.assertEqual([n for n, _ in self.gathers], [5])
      self.assertEqual(self.events, ['gather'])
      self.assert_placed(got, target, values)
      # A 1 KiB budget: two chunks, one wait between their gathers.
      self.events.clear()
      self.gathers.clear()
      with mock.patch.object(reshard, '_MC_CHUNK_BYTES', 1024):
        got = reshard._multicontroller_reshard(source, target, donate=False)
    self.assertEqual([n for n, _ in self.gathers], [2, 3])
    self.assertEqual(self.events, ['gather', 'wait', 'gather'])
    self.assert_placed(got, target, values)

  def test_each_chunk_is_released_before_the_next_gather(self):
    source, target, values = self.tree()
    alive_at_gather = []
    gather_fn = reshard._mc_gather_fn

    def checking_gather_fn(mesh):
      gather = gather_fn(mesh)

      def checking_gather(*leaves):
        alive_at_gather.append(sum(r() is not None for r in self.replicas))
        return gather(*leaves)

      return checking_gather

    with (
        mock.patch.object(reshard, '_MC_CHUNK_BYTES', 1024),
        mock.patch.object(reshard, '_mc_gather_fn', checking_gather_fn),
    ):
      got = reshard._multicontroller_reshard(source, target, donate=False)
    # The first chunk's replicas are gone when the second one is gathered.
    self.assertEqual(alive_at_gather, [0, 0])
    self.assert_placed(got, target, values)

  def test_replicated_targets_reuse_the_gathered_buffers(self):
    source, target, values = self.tree()
    with mock.patch.object(
        reshard, '_mc_slice_fn', wraps=reshard._mc_slice_fn
    ) as slice_fn:
      got = reshard._multicontroller_reshard(source, target, donate=False)
    self.assert_placed(got, target, values)
    ((_, replica_buffers),) = self.gathers
    sharded = set()
    for i, name in enumerate(_LEAVES):
      if not target[name].is_fully_replicated:
        sharded.add(target[name])
        continue
      # Every device keeps its own replica: no copy, no device-0 scatter.
      with self.subTest(name=name):
        buffers = _buffers(got[name])
        self.assertEqual(buffers, {d: replica_buffers[i][d] for d in buffers})
    # One local slice per sharded target sharding, not one per leaf.
    self.assertCountEqual(
        [call.args[0] for call in slice_fn.call_args_list], sharded
    )

  def test_targets_on_other_devices_get_copies_of_a_local_replica(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    half = 4 if len(devices) >= 8 else 2
    src_mesh = sharding.Mesh(
        np.asarray(devices[:half]).reshape(1, half), ('data', 'model')
    )
    dst_mesh = sharding.Mesh(np.asarray(devices[half : 2 * half]), ('tp',))
    source, target, values = _tree(src_mesh, dst_mesh)
    got = reshard._multicontroller_reshard(source, target, donate=False)
    self.assert_placed(got, target, values)
    ((_, replica_buffers),) = self.gathers
    replica_pointers = {
        b for buffers in replica_buffers for b in buffers.values()
    }
    for name in _LEAVES:
      # The target devices hold no replica: their shards are new buffers.
      self.assertFalse(set(_buffers(got[name]).values()) & replica_pointers)

  def test_donated_sources_are_deleted_once_placed(self):
    source, target, values = self.tree()
    # The same array twice, in two chunks: it is deleted after the last.
    source['f_tied'] = source['a_embed']
    target['f_tied'] = target['a_embed']
    values['f_tied'] = values['a_embed']
    with mock.patch.object(reshard, '_MC_CHUNK_BYTES', 1024):
      got = reshard._multicontroller_reshard(source, target, donate=True)
    self.assert_placed(got, target, values)
    for name, x in source.items():
      with self.subTest(name=name):
        self.assertTrue(x.is_deleted())

  def test_donation_keeps_the_buffers_of_earlier_chunks(self):
    # A gather may forward a leaf that is already replicated over its mesh, so
    # a replicated target can reuse the source's own buffers. The same source
    # read again by a later chunk must not be deleted under that output.
    source, target, values = self.tree(('d_bias',))
    source['f_tied'] = source['d_bias']
    target['f_tied'] = _named(self.dst_mesh, 'tp')
    values['f_tied'] = values['d_bias']

    def forwarding_gather_fn(mesh):
      del mesh
      return lambda *leaves: leaves  # Already replicated: nothing to copy.

    with (
        mock.patch.object(reshard, '_mc_gather_fn', forwarding_gather_fn),
        mock.patch.object(reshard, '_MC_CHUNK_BYTES', 1),
    ):
      got = reshard._multicontroller_reshard(source, target, donate=True)
    self.assert_placed(got, target, values)
    # The chunk-0 output holds the source's buffers, so the source stays.
    self.assertEqual(
        _buffers(got['d_bias']),
        {
            d: p
            for d, p in _buffers(source['d_bias']).items()
            if d in _buffers(got['d_bias'])
        },
    )
    self.assertFalse(source['d_bias'].is_deleted())

  def test_other_leaves_move_with_device_put(self):
    source, target, values = self.tree(('a_embed', 'b_norm'))
    # Already on the target devices, and a host array.
    source['g_local'] = jax.device_put(
        np.arange(4, dtype=np.float32), _named(self.dst_mesh)
    )
    target['g_local'] = _named(self.dst_mesh, 'tp')
    values['g_local'] = np.arange(4, dtype=np.float32)
    source['h_host'] = np.ones((2,), np.int32)
    target['h_host'] = _named(self.dst_mesh)
    values['h_host'] = np.ones((2,), np.int32)
    got = reshard._multicontroller_reshard(source, target, donate=False)
    self.assertEqual([n for n, _ in self.gathers], [2])
    self.assert_placed(got, target, values)


class MultiControllerChunksTest(absltest.TestCase):

  def test_chunks_split_at_the_byte_cap_and_group_by_mesh(self):
    devices = np.asarray(jax.devices()[:1])
    mesh_a = sharding.Mesh(devices, ('x',))
    mesh_b = sharding.Mesh(devices, ('y',))

    def leaf(size, mesh):
      return jax.device_put(np.zeros(size // 4, np.float32), _named(mesh))

    leaves = [leaf(256, mesh_a) for _ in range(5)]
    leaves += [leaf(256, mesh_b), leaf(2048, mesh_a), leaf(256, mesh_b)]
    leaves += [leaf(256, mesh_a)]
    # Four 256-byte leaves fill a 1 KiB chunk, a leaf over the cap is a chunk
    # of its own, and each source mesh gets its own chunks.
    self.assertEqual(
        reshard._mc_chunks(leaves, 1024),
        [[0, 1, 2, 3], [4], [6], [8], [5, 7]],
    )
    self.assertEqual(
        reshard._mc_chunks(leaves, reshard._MC_CHUNK_BYTES),
        [[0, 1, 2, 3, 4, 6, 8], [5, 7]],
    )


class MultiControllerDirectPathTest(_MultiControllerTestCase):
  """Single-process coverage for direct host-grouped path and shared donation."""

  def test_partition_moved_empty_runs_no_collectives(self):
    with mock.patch.object(
        multihost_utils, 'process_allgather', autospec=True
    ) as allgather:
      direct, fallback = reshard._mc_partition_moved([], [], [])
    self.assertEqual((direct, fallback), ([], []))
    allgather.assert_not_called()

  def test_partition_moved_direct_host_axis_collision(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    p0_devs = devices[:2]
    p1_devs = devices[2:4]
    local_mesh = sharding.Mesh(np.asarray(p0_devs), ('_mc_host',))
    target_ok = _named(local_mesh, '_mc_host')

    src_shd = mock.MagicMock(spec=sharding.NamedSharding)
    src_shd.addressable_devices = set(p0_devs)
    src_shd.device_set = set(devices[:4])
    src_shd.memory_kind = target_ok.memory_kind
    leaves = [_spanning(src_shd)]
    targets = [target_ok]

    p1_ids = [int(d.id) for d in p1_devs]
    calls = []

    def fake_allgather(arr):
      arr = np.asarray(arr)
      calls.append((arr.shape, arr.dtype))
      peer = arr.copy()
      peer[0, 3:5] = p1_ids
      return np.stack([arr, peer], axis=0)

    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            multihost_utils,
            'process_allgather',
            autospec=True,
            side_effect=fake_allgather,
        ),
    ):
      direct, fallback = reshard._mc_partition_moved([0], leaves, targets)

    self.assertEqual(calls, [((1, 3 + jax.local_device_count()), np.int32)])
    self.assertEqual(fallback, [])
    self.assertLen(direct, 1)
    idx, gshd = direct[0]
    self.assertEqual(idx, 0)
    self.assertEqual(gshd.mesh.axis_names, ('__mc_host', '_mc_host'))
    self.assertEqual(gshd.mesh.devices.shape, (2, 2))
    self.assertEqual(gshd.spec, target_ok.spec)
    self.assertEqual(gshd.memory_kind, target_ok.memory_kind)

  @parameterized.named_parameters(
      ('alt_to_default', True),
      ('default_to_alt', False),
  )
  def test_partition_moved_cross_memory_kind_falls_back(self, src_is_alt):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    p0_devs = devices[:2]
    default_mem = p0_devs[0].default_memory().kind
    alt_mem = 'pinned_host' if default_mem != 'pinned_host' else 'unpinned_host'
    src_mem, dst_mem = (
        (alt_mem, default_mem) if src_is_alt else (default_mem, alt_mem)
    )
    # Permuted local device order combined with cross-memory-kind transfer.
    local_mesh = sharding.Mesh(np.asarray([p0_devs[1], p0_devs[0]]), ('tp',))
    local_target = sharding.NamedSharding(
        local_mesh, sharding.PartitionSpec('tp'), memory_kind=dst_mem
    )

    src_shd = mock.MagicMock(spec=sharding.NamedSharding)
    src_shd.addressable_devices = set(p0_devs)
    src_shd.device_set = set(devices[:4])
    src_shd.memory_kind = src_mem

    def fake_allgather(arr):
      arr = np.asarray(arr)
      self.assertEqual(arr.dtype, np.int32)
      self.assertEqual(arr.shape, (1, 3 + jax.local_device_count()))
      self.assertEqual(arr[0, 0], 0)
      return np.stack([arr, arr], axis=0)

    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            multihost_utils,
            'process_allgather',
            autospec=True,
            side_effect=fake_allgather,
        ) as allgather,
    ):
      direct, fallback = reshard._mc_partition_moved(
          [0], [_spanning(src_shd)], [local_target]
      )

    self.assertEqual(direct, [])
    self.assertEqual(fallback, [0])
    self.assertEqual(allgather.call_count, 1)

  @parameterized.named_parameters(
      ('asymmetric_eligibility', 'ineligible'),
      ('different_shape', 'shape'),
      ('different_axis_names', 'axes'),
      ('different_spec', 'spec'),
      ('different_memory_kind', 'memory_kind'),
      ('different_digest_upper_32_bits', 'digest_hi'),
  )
  def test_partition_moved_disagreement_falls_back(self, mismatch):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    p0_devs = devices[:2]
    local_mesh = sharding.Mesh(np.asarray(p0_devs).reshape(1, 2), ('dp', 'tp'))
    local_target = _named(local_mesh, None, 'tp')

    src_shd = mock.MagicMock(spec=sharding.NamedSharding)
    src_shd.addressable_devices = set(p0_devs)
    src_shd.device_set = set(devices[:4])
    src_shd.memory_kind = local_target.memory_kind

    if mismatch == 'ineligible':
      peer_row = [0, 0, 0]
    elif mismatch == 'shape':
      peer_mesh = sharding.Mesh(np.asarray(p0_devs).reshape(2, 1), ('dp', 'tp'))
      peer_row = [1, *reshard._mc_layout_digest(_named(peer_mesh, None, 'tp'))]
    elif mismatch == 'axes':
      peer_mesh = sharding.Mesh(np.asarray(p0_devs).reshape(1, 2), ('x', 'y'))
      peer_row = [1, *reshard._mc_layout_digest(_named(peer_mesh, None, 'y'))]
    elif mismatch == 'spec':
      peer_row = [1, *reshard._mc_layout_digest(_named(local_mesh, 'dp', None))]
    elif mismatch == 'digest_hi':
      self.assertFalse(jax.config.jax_enable_x64)
      lo, hi = reshard._mc_layout_digest(local_target)
      peer_row = [1, lo, hi ^ 1]
    else:
      alt_mem = (
          'pinned_host'
          if local_target.memory_kind != 'pinned_host'
          else 'unpinned_host'
      )
      peer_shd = sharding.NamedSharding(
          local_mesh, local_target.spec, memory_kind=alt_mem
      )
      peer_row = [1, *reshard._mc_layout_digest(peer_shd)]

    def fake_allgather(arr):
      arr = np.asarray(arr)
      self.assertEqual(arr.dtype, np.int32)
      self.assertEqual(arr.shape, (1, 3 + jax.local_device_count()))
      peer = np.zeros_like(arr)
      peer[0, :3] = peer_row
      return np.stack([arr, peer], axis=0)

    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            multihost_utils,
            'process_allgather',
            autospec=True,
            side_effect=fake_allgather,
        ) as allgather,
    ):
      direct, fallback = reshard._mc_partition_moved(
          [0], [_spanning(src_shd)], [local_target]
      )

    self.assertEqual(direct, [])
    self.assertEqual(fallback, [0])
    self.assertEqual(allgather.call_count, 1)

  @parameterized.named_parameters(
      ('explicit_target', 'target'),
      ('explicit_source', 'source'),
      ('reduced_target', 'reduced'),
  )
  def test_partition_moved_non_auto_mesh_falls_back(self, case):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    p0_devs = devices[:2]
    auto_mesh = sharding.Mesh(np.asarray(p0_devs).reshape(1, 2), ('dp', 'tp'))
    explicit_mesh = sharding.Mesh(
        np.asarray(p0_devs).reshape(1, 2),
        ('dp', 'tp'),
        axis_types=(sharding.AxisType.Explicit,) * 2,
    )
    if case == 'reduced':
      local_target = sharding.NamedSharding(
          explicit_mesh, sharding.PartitionSpec(None, None, reduced={'tp'})
      )
    else:
      local_target = _named(
          explicit_mesh if case == 'target' else auto_mesh, None, 'tp'
      )
    src_shd = mock.MagicMock(spec=sharding.NamedSharding)
    src_shd.mesh = explicit_mesh if case == 'source' else auto_mesh
    src_shd.addressable_devices = set(p0_devs)
    src_shd.device_set = set(devices[:4])
    src_shd.memory_kind = local_target.memory_kind

    def fake_allgather(arr):
      arr = np.asarray(arr)
      self.assertEqual(arr.shape, (1, 3 + jax.local_device_count()))
      self.assertEqual(arr[0, 0], 0)
      return np.stack([arr, arr], axis=0)

    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            multihost_utils,
            'process_allgather',
            autospec=True,
            side_effect=fake_allgather,
        ) as allgather,
    ):
      direct, fallback = reshard._mc_partition_moved(
          [0], [_spanning(src_shd)], [local_target]
      )

    self.assertEqual(direct, [])
    self.assertEqual(fallback, [0])
    self.assertEqual(allgather.call_count, 1)

  def test_explicit_targets_are_placed_bit_exactly_by_the_fallback(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    explicit_types = (sharding.AxisType.Explicit,) * 2
    explicit_mesh = sharding.Mesh(
        np.asarray(devices[:2]).reshape(1, 2),
        ('dp', 'tp'),
        axis_types=explicit_types,
    )
    explicit_mesh_4 = sharding.Mesh(
        np.asarray(devices[:4]).reshape(2, 2),
        ('dp', 'tp'),
        axis_types=explicit_types,
    )
    target = {
        'plain': sharding.NamedSharding(
            explicit_mesh, sharding.PartitionSpec(None, 'tp')
        ),
        'reduced': sharding.NamedSharding(
            explicit_mesh, sharding.PartitionSpec(None, None, reduced={'tp'})
        ),
        'sharded_reduced': sharding.NamedSharding(
            explicit_mesh_4, sharding.PartitionSpec('dp', None, reduced={'tp'})
        ),
    }
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    src_mesh_2 = sharding.Mesh(
        np.asarray(devices[:2]).reshape(1, 2), ('data', 'model')
    )
    source = {
        'plain': jax.device_put(
            expected, _named(self.src_mesh, 'data', 'model')
        ),
        'reduced': jax.device_put(
            expected, _named(self.src_mesh, 'data', 'model')
        ),
        'sharded_reduced': jax.device_put(
            expected, _named(src_mesh_2, 'data', 'model')
        ),
    }
    with (
        mock.patch.object(reshard, '_mc_transfers', _bridged_transfers),
        mock.patch.object(
            reshard, '_mc_run_direct', wraps=reshard._mc_run_direct
        ) as run_direct,
    ):
      got = reshard._multicontroller_reshard(source, target, donate=False)
    self.assertEqual(run_direct.call_args.args[0], [])
    for name in target:
      with self.subTest(name):
        self.assertEqual(got[name].sharding, target[name])
        np.testing.assert_array_equal(np.asarray(got[name]), expected)

  def test_unwrap_local_preserves_values_and_buffers_zero_copy(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    gmesh = sharding.Mesh(
        np.asarray(devices[:4]).reshape(2, 2), ('_mc_host', 'tp')
    )
    local_mesh = sharding.Mesh(np.asarray(devices[:2]), ('tp',))
    dst = _named(local_mesh, 'tp')
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    y = jax.device_put(expected, _named(gmesh, 'tp'))

    out = reshard._mc_unwrap_local(y, dst)
    self.assertEqual(out.sharding, dst)
    np.testing.assert_array_equal(np.asarray(out), expected)
    y_bufs = _buffers(y)
    self.assertEqual(
        _buffers(out), {d: y_bufs[d] for d in dst.addressable_devices}
    )

  @parameterized.parameters(False, True)
  def test_run_direct_places_and_releases_donated_sources(self, donate):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest('needs at least 4 devices')
    gmesh = sharding.Mesh(
        np.asarray(devices[:4]).reshape(2, 2), ('_mc_host', 'tp')
    )
    local_mesh = sharding.Mesh(np.asarray(devices[:2]), ('tp',))
    x0 = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4),
        _named(self.src_mesh, 'data', 'model'),
    )
    x1 = jax.device_put(
        np.arange(8, dtype=np.float32),
        _named(self.src_mesh, 'model'),
    )
    leaves = [x0, x1]
    targets = [_named(local_mesh, 'tp'), _named(local_mesh)]
    direct = [(0, _named(gmesh, 'tp')), (1, _named(gmesh))]
    outs: list[Any] = [None, None]
    remaining = reshard.collections.Counter(id(x) for x in leaves)

    with mock.patch.object(reshard, '_MC_CHUNK_BYTES', 1):
      reshard._mc_run_direct(
          direct, leaves, targets, outs, remaining, donate=donate
      )

    self.assertEqual(outs[0].sharding, targets[0])
    self.assertEqual(outs[1].sharding, targets[1])
    np.testing.assert_array_equal(
        np.asarray(outs[0]), np.arange(16, dtype=np.float32).reshape(4, 4)
    )
    np.testing.assert_array_equal(
        np.asarray(outs[1]), np.arange(8, dtype=np.float32)
    )
    self.assertEqual(x0.is_deleted(), donate)
    self.assertEqual(x1.is_deleted(), donate)

  def test_shared_source_across_non_moved_and_moved_targets_is_freed(self):
    source, target, values = self.tree(('a_embed',))
    # Shared between a non-moved target (replicated on same devices, no shard
    # buffer aliasing) and a moved target.
    source['same_dev'] = source['a_embed']
    target['same_dev'] = _named(self.src_mesh)
    values['same_dev'] = values['a_embed']
    # Shared between two non-moved targets (both change shard shape).
    shared_local = jax.device_put(
        np.arange(8, dtype=np.float32).reshape(2, 4),
        _named(self.src_mesh, 'data', 'model'),
    )
    source['local_a'] = shared_local
    target['local_a'] = _named(self.src_mesh, None, 'model')
    values['local_a'] = np.arange(8, dtype=np.float32).reshape(2, 4)
    source['local_b'] = shared_local
    target['local_b'] = _named(self.src_mesh)
    values['local_b'] = values['local_a']

    with mock.patch.object(reshard, '_mc_transfers', _bridged_transfers):
      got = reshard._multicontroller_reshard(source, target, donate=True)
    self.assert_placed(got, target, values)
    self.assertTrue(source['a_embed'].is_deleted())
    self.assertTrue(shared_local.is_deleted())


class MultiControllerCacheTest(absltest.TestCase):

  def test_jitted_transfers_are_cached_with_a_bound(self):
    self.assertFalse(hasattr(reshard, '_MC_REPLICATE_FNS'))
    devices = np.asarray(jax.devices()[:1])
    for cached in (
        reshard._mc_gather_fn,
        reshard._mc_slice_fn,
        reshard._make_host_grouped_mesh,
    ):
      self.assertEqual(cached.cache_info().maxsize, reshard._MC_CACHE_SIZE)
    meshes = [
        sharding.Mesh(devices, (f'axis{i}',))
        for i in range(reshard._MC_CACHE_SIZE + 8)
    ]
    for mesh in meshes:
      reshard._mc_gather_fn(mesh)
      reshard._mc_slice_fn(_named(mesh))
    for cached in (reshard._mc_gather_fn, reshard._mc_slice_fn):
      self.assertLessEqual(cached.cache_info().currsize, reshard._MC_CACHE_SIZE)
    self.assertIs(
        reshard._mc_gather_fn(meshes[-1]), reshard._mc_gather_fn(meshes[-1])
    )

    reshard._make_host_grouped_mesh.cache_clear()
    dev_id = int(devices[0].id)
    for i in range(reshard._MC_CACHE_SIZE + 8):
      reshard._make_host_grouped_mesh((dev_id,), (1, 1), (f'axis{i}',))
    self.assertLessEqual(
        reshard._make_host_grouped_mesh.cache_info().currsize,
        reshard._MC_CACHE_SIZE,
    )
    last_key = (
        (dev_id,),
        (1, 1),
        (f'axis{reshard._MC_CACHE_SIZE + 7}',),
    )
    self.assertIs(
        reshard._make_host_grouped_mesh(*last_key),
        reshard._make_host_grouped_mesh(*last_key),
    )


class MultiControllerBarrierTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.dict(
            reshard._MC_STATE, {'barrier_done': False, 'logged': False}
        )
    )
    self.enter_context(mock.patch.object(jax, 'process_count', return_value=2))
    self.sync = self.enter_context(
        mock.patch.object(multihost_utils, 'sync_global_devices')
    )
    self.enter_context(
        mock.patch.object(
            multihost_utils,
            'process_allgather',
            autospec=True,
            return_value=np.asarray([[0], [1]], np.int32),
        )
    )

  def test_barrier_is_done_only_after_it_succeeds(self):
    self.sync.side_effect = jax.errors.JaxRuntimeError('continuator halted')
    with self.assertRaisesRegex(RuntimeError, 'pre-reshard barrier failed'):
      reshard._multicontroller_pre_reshard_barrier()
    self.assertFalse(reshard._MC_STATE['barrier_done'])
    # The next publish runs the barrier again instead of skipping it.
    self.sync.side_effect = None
    self.sync.reset_mock()
    reshard._multicontroller_pre_reshard_barrier()
    self.assertTrue(reshard._MC_STATE['barrier_done'])
    self.assertEqual(
        [c.args[0] for c in self.sync.call_args_list],
        ['tunix_mc_pre_reshard', 'tunix_mc_pre_reshard_done'],
    )
    self.sync.reset_mock()
    reshard._multicontroller_pre_reshard_barrier()
    self.sync.assert_not_called()

  def test_reshard_fn_runs_the_barrier_when_asked(self):
    def get(barrier):
      return reshard._get_reshard_fn_jax_device_put(
          cache_resharding_plans=True,
          donate=False,
          use_experimental_pre_reshard=False,
          pre_reshard_barrier=barrier,
      )

    mesh = sharding.Mesh(np.asarray(jax.devices()[:2]), ('data',))
    leaf = _spanning(_named(mesh, 'data'))
    dst = _named(sharding.Mesh(np.asarray(jax.devices()[:1]), ('tp',)))
    with mock.patch.object(
        reshard, '_multicontroller_reshard', lambda x, s, donate: x
    ):
      get(False)({'w': leaf}, {'w': dst})
      self.sync.assert_not_called()
      self.assertFalse(reshard._MC_STATE['barrier_done'])
      self.assertTrue(reshard._MC_STATE['logged'])
      get(True)({'w': leaf}, {'w': dst})
      self.assertTrue(reshard._MC_STATE['barrier_done'])
      self.assertEqual(self.sync.call_count, 2)
      get(True)({'w': leaf}, {'w': dst})
      self.assertEqual(self.sync.call_count, 2)


def _run_publish_child(process_id: int) -> dict[str, Any]:
  """One process of the 2-process publish job of `TwoProcessPublishTest`."""
  del process_id  # Both processes publish the same tree.
  devices = np.asarray(jax.devices()).reshape(_NUM_PROCESSES, -1)
  local = jax.local_devices()
  # The trainer: every device of both processes; the engine: this process's.
  src_mesh = sharding.Mesh(devices, ('data', 'model'))
  dst_mesh = sharding.Mesh(np.asarray(local), ('tp',))
  source, target, values = _tree(src_mesh, dst_mesh)
  # On half of the local devices: replicas there, slices of their own.
  sub_mesh = sharding.Mesh(np.asarray(local[2:]), ('tp',))
  for name in ('a_embed', 'b_norm'):
    source[f'sub_{name}'] = source[name]
    target[f'sub_{name}'] = _named(sub_mesh, *_LEAVES[name][3])
    values[f'sub_{name}'] = values[name]
  # From local devices 0-1 to local devices 2-3 of both processes: a global
  # target on other devices, which `jax.device_put` refuses.
  src_b = sharding.Mesh(devices[:, :2], ('data', 'model'))
  dst_b = sharding.Mesh(devices[:, 2:], ('data', 'model'))
  values['b_global'] = np.arange(32, dtype=np.float32).reshape(4, 8)
  source['b_global'] = jax.make_array_from_callback(
      (4, 8), _named(src_b, 'data'), lambda i: values['b_global'][i]
  )
  target['b_global'] = _named(dst_b, 'data', 'model')
  # Same devices, another layout: `jax.device_put` moves it.
  values['same_devices'] = values['a_embed']
  source['same_devices'] = source['a_embed']
  target['same_devices'] = _named(src_mesh, 'model', 'data')
  # Fully addressable: `jax.device_put` moves it.
  values['local'] = np.arange(6, dtype=np.float32)
  source['local'] = jax.device_put(values['local'], local[0])
  target['local'] = _named(dst_mesh)

  results = {
      'transfers': sorted(
          name
          for name in source
          if reshard._mc_transfers(source[name], target[name])
      ),
  }
  # Leaves per gather, and the replica buffers of every gathered source.
  gathers, replicas = [], {}
  gather_fn = reshard._mc_gather_fn

  def recording_gather_fn(mesh):
    gather = gather_fn(mesh)

    def recording_gather(*leaves):
      reps = gather(*leaves)
      gathers.append(len(leaves))
      for leaf, rep in zip(leaves, reps):
        replicas.setdefault(id(leaf), []).append(_buffers(rep))
      return reps

    return recording_gather

  def zero_copy(got, name):
    """Whether every local shard of `got[name]` is a gathered replica."""
    buffers = _buffers(got[name])
    return any(
        all(rep.get(d) == b for d, b in buffers.items())
        for rep in replicas.get(id(source[name]), [])
    )

  def placed(got):
    """Leaves whose local shards, sharding or dtype are wrong."""
    wrong = []
    for name, value in values.items():
      x = got[name]
      if x.sharding != target[name] or x.dtype != value.dtype:
        wrong.append(name)
      elif any(
          np.asarray(s.data).tobytes() != value[s.index].tobytes()
          for s in x.addressable_shards
      ):
        wrong.append(name)
    return wrong

  sync = multihost_utils.sync_global_devices
  with (
      mock.patch.object(reshard, '_mc_gather_fn', recording_gather_fn),
      mock.patch.object(reshard, '_MC_CHUNK_BYTES', 1024),
      mock.patch.object(
          multihost_utils, 'sync_global_devices', wraps=sync
      ) as syncs,
  ):
    # The CPU weight sync forbids host transfers (`RLCluster.sync_weights`).
    with (
        jax.transfer_guard_device_to_host('disallow_explicit'),
        jax.transfer_guard_host_to_device('disallow_explicit'),
    ):
      got = reshard.reshard_pytree(source, target)
      jax.block_until_ready(got)
    results['wrong'] = placed(got)
    results['gathers'] = list(gathers)
    results['barrier_done'] = reshard._MC_STATE['barrier_done']
    results['logged'] = reshard._MC_STATE['logged']
    results['barrier_syncs'] = syncs.call_count
    results['zero_copy'] = sorted(
        name
        for name in values
        if target[name].is_fully_addressable
        and target[name].is_fully_replicated
        and zero_copy(got, name)
    )
    # A second publish with donate_input=True, tying a_embed (direct),
    # sub_a_embed (fallback), and same_devices (non-moved device_put) to the
    # exact same source buffer: no second barrier, no premature deletion before
    # all consumers finish, and freed afterward.
    copies = {name: x * 1 for name, x in source.items()}
    copies['sub_a_embed'] = copies['a_embed']
    copies['same_devices'] = copies['a_embed']
    with (
        jax.transfer_guard_device_to_host('disallow_explicit'),
        jax.transfer_guard_host_to_device('disallow_explicit'),
    ):
      got = reshard.reshard_pytree(copies, target, donate_input=True)
      jax.block_until_ready(got)
    results['donated_wrong'] = placed(got)
    results['donated_alive'] = sorted(
        name
        for name in copies
        if reshard._mc_transfers(source[name], target[name])
        and not copies[name].is_deleted()
    )
    results['barrier_syncs_after'] = syncs.call_count
  return results


def _run_edge_cases_child(process_id: int) -> dict[str, Any]:
  """2-process coverage for ring reorder, 0-D scalar, host-axis collision, and asymmetric meshes."""
  devices = np.asarray(jax.devices()).reshape(_NUM_PROCESSES, -1)
  local = jax.local_devices()
  src_mesh = sharding.Mesh(devices, ('data', 'model'))

  gathers = []
  gather_fn = reshard._mc_gather_fn

  def recording_gather_fn(mesh):
    gather = gather_fn(mesh)

    def recording_gather(*leaves):
      gathers.append(len(leaves))
      return gather(*leaves)

    return recording_gather

  def check_tree(got, target, values):
    wrong = []
    for name, value in values.items():
      x = got[name]
      if x.sharding != target[name] or x.dtype != value.dtype:
        wrong.append(name)
      elif any(
          np.asarray(s.data).tobytes() != value[s.index].tobytes()
          for s in x.addressable_shards
      ):
        wrong.append(name)
    return wrong

  results: dict[str, Any] = {}
  with mock.patch.object(reshard, '_mc_gather_fn', recording_gather_fn):
    # 1. Permuted local device order (ring-style) takes direct path (0 gathers).
    ring_mesh = sharding.Mesh(
        np.asarray([local[0], local[3], local[1], local[2]]), ('tp',)
    )
    src, dst, vals = _tree(src_mesh, ring_mesh)
    with (
        jax.transfer_guard_device_to_host('disallow_explicit'),
        jax.transfer_guard_host_to_device('disallow_explicit'),
    ):
      got = reshard.reshard_pytree(src, dst)
      jax.block_until_ready(got)
    results['ring_wrong'] = check_tree(got, dst, vals)
    results['ring_gathers'] = list(gathers)

    # 2. 0-D scalar leaf + local mesh axis named '_mc_host' takes direct path.
    gathers.clear()
    colliding_mesh = sharding.Mesh(np.asarray(local), ('_mc_host',))
    scalar_val = np.asarray(3.25, dtype=np.float32)
    vec_val = np.arange(8, dtype=np.float32)
    src_col = {
        'scalar': jax.make_array_from_callback(
            (), _named(src_mesh), lambda idx: scalar_val[idx]
        ),
        'vec': jax.make_array_from_callback(
            (8,), _named(src_mesh, 'model'), lambda idx: vec_val[idx]
        ),
    }
    dst_col = {
        'scalar': _named(colliding_mesh),
        'vec': _named(colliding_mesh, '_mc_host'),
    }
    vals_col = {'scalar': scalar_val, 'vec': vec_val}
    with (
        jax.transfer_guard_device_to_host('disallow_explicit'),
        jax.transfer_guard_host_to_device('disallow_explicit'),
    ):
      got_col = reshard.reshard_pytree(src_col, dst_col)
      jax.block_until_ready(got_col)
    results['collision_wrong'] = check_tree(got_col, dst_col, vals_col)
    results['collision_gathers'] = list(gathers)

    # 3. Asymmetric host local_mesh shapes ((1, 4) vs (2, 2)) fall back cleanly.
    gathers.clear()
    if process_id == 0:
      asym_mesh = sharding.Mesh(np.asarray(local).reshape(1, 4), ('dp', 'tp'))
    else:
      asym_mesh = sharding.Mesh(np.asarray(local).reshape(2, 2), ('dp', 'tp'))
    src_a, dst_a, vals_a = _tree(src_mesh, asym_mesh, ('a_embed', 'b_norm'))
    with (
        jax.transfer_guard_device_to_host('disallow_explicit'),
        jax.transfer_guard_host_to_device('disallow_explicit'),
    ):
      got_a = reshard.reshard_pytree(src_a, dst_a)
      jax.block_until_ready(got_a)
    results['asym_wrong'] = check_tree(got_a, dst_a, vals_a)
    results['asym_gathers'] = list(gathers)

    # 4. Same local mesh shape/axes but different target PartitionSpec across
    # hosts falls back cleanly instead of passing mismatched specs.
    gathers.clear()
    same_mesh = sharding.Mesh(np.asarray(local), ('tp',))
    src_s, dst_s, vals_s = _tree(src_mesh, same_mesh, ('a_embed',))
    if process_id == 1:
      dst_s['a_embed'] = _named(same_mesh, 'tp', None)
    with (
        jax.transfer_guard_device_to_host('disallow_explicit'),
        jax.transfer_guard_host_to_device('disallow_explicit'),
    ):
      got_s = reshard.reshard_pytree(src_s, dst_s)
      jax.block_until_ready(got_s)
    results['spec_wrong'] = check_tree(got_s, dst_s, vals_s)
    results['spec_gathers'] = list(gathers)

    # 5. Cross-memory-kind transfer with permuted local device order routes to
    # fallback instead of global device_put.
    gathers.clear()
    default_mem = local[0].default_memory().kind
    alt_mem = 'pinned_host' if default_mem != 'pinned_host' else 'unpinned_host'
    mem_val = np.arange(128, dtype=np.float32).reshape(16, 8)
    src_mem_shd = sharding.NamedSharding(
        src_mesh, sharding.PartitionSpec('data', 'model'), memory_kind=alt_mem
    )
    src_m = {
        'a_embed': jax.make_array_from_callback(
            mem_val.shape, src_mem_shd, lambda idx: mem_val[idx]
        )
    }
    dst_m = {
        'a_embed': sharding.NamedSharding(
            ring_mesh,
            sharding.PartitionSpec(None, 'tp'),
            memory_kind=default_mem,
        )
    }
    got_m = reshard.reshard_pytree(src_m, dst_m)
    jax.block_until_ready(got_m)
    results['mem_wrong'] = check_tree(got_m, dst_m, {'a_embed': mem_val})
    results['mem_gathers'] = list(gathers)

  return results


@absltest.skipIf(
    not multiprocess_test_utils.forkserver_available(),
    'the 2-process job requires the forkserver start method',
)
class TwoProcessPublishTest(absltest.TestCase):
  """The real multi-controller path: source leaves span two processes."""

  def test_publish_to_host_local_devices(self):
    results = multiprocess_test_utils.run_jax_processes(
        _run_publish_child, num_processes=_NUM_PROCESSES, num_cpu_devices=4
    )
    moved = sorted([*_LEAVES, 'sub_a_embed', 'sub_b_norm', 'b_global'])
    for process_id, result in enumerate(results):
      with self.subTest(process_id=process_id):
        self.assertEqual(result['transfers'], moved)
        self.assertEqual(result['wrong'], [])
        # `_LEAVES` use the direct global path (0 gathers); only `b_global`
        # (1 on src_b) and `sub_a_embed`, `sub_b_norm` (2 on src_mesh) gather.
        self.assertEqual(result['gathers'], [1, 2])
        # Replicated fallback target keeps the gathered buffers.
        self.assertEqual(result['zero_copy'], ['sub_b_norm'])
        # The barrier ran once, before the first publish, and succeeded.
        self.assertTrue(result['barrier_done'])
        self.assertTrue(result['logged'])
        self.assertEqual(result['barrier_syncs'], 2)
        self.assertEqual(result['barrier_syncs_after'], 2)
        self.assertEqual(result['donated_wrong'], [])
        self.assertEqual(result['donated_alive'], [])

  def test_direct_path_edge_cases(self):
    results = multiprocess_test_utils.run_jax_processes(
        _run_edge_cases_child, num_processes=_NUM_PROCESSES, num_cpu_devices=4
    )
    for process_id, result in enumerate(results):
      with self.subTest(process_id=process_id):
        self.assertEqual(result['ring_wrong'], [])
        self.assertEqual(result['ring_gathers'], [])
        self.assertEqual(result['collision_wrong'], [])
        self.assertEqual(result['collision_gathers'], [])
        self.assertEqual(result['asym_wrong'], [])
        self.assertEqual(result['asym_gathers'], [2])
        self.assertEqual(result['spec_wrong'], [])
        self.assertEqual(result['spec_gathers'], [1])
        self.assertEqual(result['mem_wrong'], [])
        self.assertEqual(result['mem_gathers'], [1])


if __name__ == '__main__':
  absltest.main()
