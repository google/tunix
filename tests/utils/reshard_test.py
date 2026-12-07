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

  def test_pathways_tpu_v4_on_device_jit_reshard_and_plan_cache(self):
    reshard._PATHWAYS_JIT_RESHARD_CACHE.clear()
    mesh = sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ('fsdp', 'tp')
    )
    src = jax.device_put(
        jnp.arange(16.0, dtype=jnp.bfloat16).reshape(4, 4),
        sharding.NamedSharding(mesh, sharding.PartitionSpec('fsdp', None)),
    )
    dst_sharding = {
        'w': sharding.NamedSharding(mesh, sharding.PartitionSpec(None, 'tp'))
    }
    fake_v4_dev = mock.Mock(device_kind='TPU v4')
    with mock.patch.dict(os.environ, {'JAX_PLATFORMS': 'proxy'}, clear=False):
      with mock.patch.object(jax, 'devices', return_value=[fake_v4_dev]):
        self.assertTrue(reshard._use_on_device_jit_reshard())
        fn = reshard._get_reshard_fn_pathwaysutils(
            cache_resharding_plans=True,
            donate=False,
            use_experimental_pre_reshard=True,
        )
    out1 = fn({'w': src}, dst_sharding)
    self.assertEqual(len(reshard._PATHWAYS_JIT_RESHARD_CACHE), 1)
    # Rebuilding an equivalent sharding pytree must hit the same cached plan.
    dst_sharding_2 = {
        'w': sharding.NamedSharding(mesh, sharding.PartitionSpec(None, 'tp'))
    }
    out2 = fn({'w': src}, dst_sharding_2)
    self.assertEqual(len(reshard._PATHWAYS_JIT_RESHARD_CACHE), 1)
    self.assertEqual(out2['w'].sharding, dst_sharding['w'])
    np.testing.assert_array_equal(np.asarray(out1['w']), np.asarray(src))
    np.testing.assert_array_equal(np.asarray(out2['w']), np.asarray(src))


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
    source, target, _ = self.tree()
    self.assertFalse(reshard._use_multicontroller_reshard(source, target))

  def test_leaf_spanning_processes_onto_local_devices_is_routed(self):
    leaf = _spanning(_named(self.src_mesh, 'data'))
    with mock.patch.object(jax, 'process_count', return_value=2):
      self.assertTrue(
          reshard._use_multicontroller_reshard(
              {'w': leaf}, {'w': _named(self.dst_mesh)}
          )
      )
      with mock.patch.object(
          reshard.env_utils, 'is_pathways_initialized', return_value=True
      ):
        self.assertFalse(
            reshard._use_multicontroller_reshard(
                {'w': leaf}, {'w': _named(self.dst_mesh)}
            )
        )
      # Fully addressable leaves only: the stock path.
      source, target, _ = self.tree()
      self.assertFalse(reshard._use_multicontroller_reshard(source, target))
    self.assertFalse(hasattr(reshard, '_env_flag'))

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

  def test_get_reshard_fn_routes_structurally(self):
    source, target, _ = self.tree()
    with mock.patch.object(
        reshard, '_get_reshard_fn_multicontroller', autospec=True
    ) as get_mc:
      with mock.patch.object(
          reshard, '_use_multicontroller_reshard', return_value=True
      ):
        reshard_fn = reshard._get_reshard_fn(
            cache_resharding_plans=True,
            donate=True,
            use_experimental_pre_reshard=False,
            get_reshard_fns=[reshard._get_reshard_fn_jax_device_put],
            source=source,
            target=target,
            pre_reshard_barrier=False,
        )
      self.assertIs(reshard_fn, get_mc.return_value)
      get_mc.assert_called_once_with(
          cache_resharding_plans=True,
          donate=True,
          use_experimental_pre_reshard=False,
          pre_reshard_barrier=False,
      )
      get_mc.reset_mock()
      reshard_fn = reshard._get_reshard_fn(
          cache_resharding_plans=True,
          donate=False,
          use_experimental_pre_reshard=False,
          get_reshard_fns=[reshard._get_reshard_fn_jax_device_put],
          source=source,
          target=target,
      )
      get_mc.assert_not_called()
      self.assertIs(reshard_fn.func, jax.device_put)

  @parameterized.parameters(True, False)
  def test_reshard_pytree_passes_pre_reshard_barrier(self, barrier):
    source, target, values = self.tree()
    with (
        mock.patch.object(
            reshard, '_use_multicontroller_reshard', return_value=True
        ),
        mock.patch.object(reshard, '_mc_transfers', _bridged_transfers),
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


class MultiControllerCacheTest(absltest.TestCase):

  def test_jitted_transfers_are_cached_with_a_bound(self):
    self.assertFalse(hasattr(reshard, '_MC_REPLICATE_FNS'))
    devices = np.asarray(jax.devices()[:1])
    for cached in (reshard._mc_gather_fn, reshard._mc_slice_fn):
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
      return reshard._get_reshard_fn_multicontroller(
          cache_resharding_plans=True,
          donate=False,
          use_experimental_pre_reshard=False,
          pre_reshard_barrier=barrier,
      )

    with mock.patch.object(
        reshard, '_multicontroller_reshard', lambda x, s, donate: x
    ):
      get(False)({}, {})
      self.sync.assert_not_called()
      self.assertFalse(reshard._MC_STATE['barrier_done'])
      self.assertTrue(reshard._MC_STATE['logged'])
      get(True)({}, {})
      self.assertTrue(reshard._MC_STATE['barrier_done'])
      self.assertEqual(self.sync.call_count, 2)
      get(True)({}, {})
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
      'routed': reshard._use_multicontroller_reshard(source, target),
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
    # A second publish, donating copies of the sources: no second barrier.
    copies = {name: x * 1 for name, x in source.items()}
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
        # Chosen from the layout alone: no environment flag is set.
        self.assertTrue(result['routed'])
        self.assertEqual(result['transfers'], moved)
        self.assertEqual(result['wrong'], [])
        # Chunks of 1 KiB per source mesh, one jitted gather each.
        self.assertEqual(result['gathers'], [2, 3, 2, 1])
        # Replicated host-local targets keep the gathered buffers.
        self.assertEqual(
            result['zero_copy'], ['b_norm', 'd_bias', 'sub_b_norm']
        )
        # The barrier ran once, before the first publish, and succeeded.
        self.assertTrue(result['barrier_done'])
        self.assertTrue(result['logged'])
        self.assertEqual(result['barrier_syncs'], 2)
        self.assertEqual(result['barrier_syncs_after'], 2)
        self.assertEqual(result['donated_wrong'], [])
        self.assertEqual(result['donated_alive'], [])


if __name__ == '__main__':
  absltest.main()
