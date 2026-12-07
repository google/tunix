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
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tunix.tests import test_common as tc
from tunix.utils import reshard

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


if __name__ == '__main__':
  absltest.main()
