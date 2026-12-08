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

"""Tests for multi-host gather and broadcast helpers in sharding_utils."""

import gc
import json
import os
from unittest import mock

from absl.testing import absltest
import jax
from jax import sharding
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np
from tunix.utils import sharding_utils

if '--xla_force_host_platform_device_count' not in os.environ.get(
    'XLA_FLAGS', ''
):
  jax.config.update('jax_num_cpu_devices', 4)


def _sharded_mock() -> mock.Mock:
  arr = mock.Mock(spec=jax.Array)
  arr.is_fully_addressable = False
  return arr


class MultihostGatherTest(absltest.TestCase):

  def test_gather_tensor_to_host_single_controller_and_multihost_modes(self):
    arr_jax = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
    arr_np = np.arange(4, dtype=np.int32)
    with mock.patch.object(
        jax, 'process_count', return_value=1
    ), mock.patch.object(multihost_utils, 'process_allgather') as mock_ag:
      np.testing.assert_array_equal(
          sharding_utils.gather_tensor_to_host(arr_jax), np.asarray(arr_jax)
      )
      np.testing.assert_array_equal(
          sharding_utils.gather_tensor_to_host(arr_np), arr_np
      )
      mock_ag.assert_not_called()

    sharded = _sharded_mock()
    gathered_val = np.full((2, 3), 7.0, dtype=np.float32)
    with mock.patch.object(
        jax, 'process_count', return_value=2
    ), mock.patch.object(
        multihost_utils, 'process_allgather', return_value=gathered_val
    ) as mock_ag, mock.patch.object(
        jax, 'device_get', wraps=jax.device_get
    ) as mock_dg:
      out_sharded = sharding_utils.gather_tensor_to_host(sharded)
      np.testing.assert_array_equal(out_sharded, gathered_val)
      mock_ag.assert_called_once_with(sharded, tiled=True)
      mock_dg.assert_not_called()

      out_local_jax = sharding_utils.gather_tensor_to_host(arr_jax)
      out_local_np = sharding_utils.gather_tensor_to_host(arr_np)
      np.testing.assert_array_equal(out_local_jax, np.asarray(arr_jax))
      np.testing.assert_array_equal(out_local_np, arr_np)
      mock_ag.assert_called_once()

  def test_gather_tensors_to_host0_materializes_only_on_host0(self):
    sharded = _sharded_mock()
    local = np.arange(3, dtype=np.float32)
    gathered = np.ones((2,), np.float32)
    tensors = {'z': sharded, 'a': local}
    with mock.patch.object(
        jax, 'process_count', return_value=2
    ), mock.patch.object(
        multihost_utils, 'process_allgather', return_value=gathered
    ) as mock_ag:
      host0 = sharding_utils.gather_tensors_to_host0(tensors, is_host0=True)
      self.assertEqual(list(host0), ['a', 'z'])
      np.testing.assert_array_equal(host0['a'], local)
      np.testing.assert_array_equal(host0['z'], gathered)

      mock_ag.reset_mock()
      with mock.patch.object(jax, 'device_get') as mock_dg:
        worker = sharding_utils.gather_tensors_to_host0(tensors, is_host0=False)
      self.assertEqual(worker, {})
      mock_ag.assert_called_once_with(sharded, tiled=True)
      mock_dg.assert_not_called()


class BroadcastHost0JsonTest(absltest.TestCase):

  def test_single_process_round_trips_without_collectives(self):
    payload = {'paths': ['a', 'b'], 'checksums': {'w': 1.5}}
    with mock.patch.object(multihost_utils, 'broadcast_one_to_all') as mock_bc:
      self.assertEqual(sharding_utils.broadcast_host0_json(payload), payload)
    mock_bc.assert_not_called()

  def test_multiprocess_worker_receives_host0_payload(self):
    payload = {'error': 'OSError: disk full'}
    buf = np.frombuffer(json.dumps(payload).encode('utf-8'), dtype=np.uint8)
    replies = iter([np.int32(buf.size), buf])
    sources = []

    def fake_broadcast(x, is_source):
      sources.append((is_source, np.asarray(x).shape))
      return next(replies)

    with mock.patch.object(
        jax, 'process_count', return_value=2
    ), mock.patch.object(
        jax, 'process_index', return_value=1
    ), mock.patch.object(
        multihost_utils, 'broadcast_one_to_all', side_effect=fake_broadcast
    ):
      self.assertEqual(sharding_utils.broadcast_host0_json({'x': 1}), payload)
    self.assertEqual(sources, [(False, ()), (False, (buf.size,))])


class LiveArraysHbmUsageBytesTest(absltest.TestCase):

  def test_computes_usage_without_disassembly_and_dedups_cached_shards(self):
    devices = jax.devices()[:2]
    self.assertLen(devices, 2)
    mesh = sharding.Mesh(np.array(devices), ('fsdp',))
    sharded = jax.device_put(
        jnp.arange(16, dtype=jnp.float32).reshape(4, 4),
        sharding.NamedSharding(mesh, sharding.PartitionSpec('fsdp')),
    )  # 64 bytes total -> 32 bytes per device
    replicated = jax.device_put(
        jnp.arange(4, dtype=jnp.bfloat16),
        sharding.NamedSharding(mesh, sharding.PartitionSpec()),
    )  # 8 bytes per device
    empty = jax.device_put(
        jnp.zeros((0, 4), dtype=jnp.float32),
        sharding.NamedSharding(mesh, sharding.PartitionSpec('fsdp')),
    )  # 0 bytes (exercises `if total_elems else 0`)
    scalar = jax.device_put(jnp.array(1.0, dtype=jnp.float32), devices[0])  # 4B
    deleted = jax.device_put(jnp.ones((4,), dtype=jnp.float32), devices[0])
    deleted.delete()
    host_offloaded = mock.Mock(spec=jax.Array)
    host_offloaded.is_deleted.return_value = False
    host_offloaded.sharding = mock.Mock(
        memory_kind='pinned_host', addressable_devices={devices[0]}
    )
    host_offloaded.shape = (1024,)
    host_offloaded.dtype = np.dtype(np.float32)

    self.assertNotIn('addressable_shards', sharded.__dict__)
    self.assertNotIn('addressable_shards', replicated.__dict__)
    gc.collect()
    live_before = len(jax.live_arrays())

    with mock.patch.object(
        jax,
        'live_arrays',
        return_value=[
            sharded,
            replicated,
            empty,
            scalar,
            deleted,
            host_offloaded,
        ],
    ):
      usage = sharding_utils.live_arrays_hbm_usage_bytes(devices)

    self.assertEqual(usage, {devices[0]: 44, devices[1]: 40})
    self.assertNotIn('addressable_shards', sharded.__dict__)
    self.assertNotIn('addressable_shards', replicated.__dict__)
    self.assertLen(jax.live_arrays(), live_before)

    # Pre-disassembled multi-device child shards cached in
    # `__dict__['addressable_shards']` must not be double-counted alongside
    # their parent array, while single-device arrays (whose `addressable_shards`
    # property does not populate `__dict__`) remain counted once.
    disassembled_shards = [s.data for s in sharded.addressable_shards]
    _ = scalar.addressable_shards
    self.assertNotIn('addressable_shards', scalar.__dict__)
    self.assertIn('addressable_shards', sharded.__dict__)
    with mock.patch.object(
        jax,
        'live_arrays',
        return_value=[*disassembled_shards, sharded, scalar],
    ):
      usage_disassembled = sharding_utils.live_arrays_hbm_usage_bytes(devices)
    self.assertEqual(usage_disassembled, {devices[0]: 36, devices[1]: 32})


if __name__ == '__main__':
  absltest.main()
