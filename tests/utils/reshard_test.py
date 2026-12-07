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

import gc
import os
import sys
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tunix.tests import test_common as tc
from tunix.utils import reshard

os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'


class ReshardTest(parameterized.TestCase):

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
    mesh = sharding.Mesh(
        np.array(jax.devices()[:2]).reshape(2, 1), ('fsdp', 'tp')
    )
    spec = sharding.NamedSharding(mesh, sharding.PartitionSpec('fsdp'))
    deleted = jax.device_put(jnp.arange(8.0).reshape(4, 2) + 1, spec)
    # Populate cached single-device shard handles on `deleted` to verify
    # `_delete_array_and_cached_shards` frees both the shards and parent.
    cached_shards = deleted.addressable_shards
    kept = jax.device_put(jnp.arange(8.0).reshape(4, 2) + 2, spec)
    # Real 2-device array triggers JAX's `__dict__['addressable_shards']` cache,
    # unlike a 1-device array.
    self.assertNotIn('addressable_shards', kept.__dict__)

    # Simulate a donated array (`is_deleted() == True`) to ensure
    # `_delete_array_and_cached_shards` still invokes `delete()`
    # unconditionally.
    class _DonatedArray:

      def __init__(self):
        self.delete_calls = 0

      def is_deleted(self) -> bool:
        return True

      def delete(self) -> None:
        self.delete_calls += 1

    donated_like = _DonatedArray()

    self.assertTrue(
        reshard.delete_unaliased(
            {'deleted': deleted, 'kept': kept, 'donated': donated_like},
            keep={'kept': kept},
        )
    )

    self.assertTrue(deleted.is_deleted())
    self.assertNotIn('addressable_shards', deleted.__dict__)
    for shard in cached_shards:
      self.assertTrue(shard.data.is_deleted())
    self.assertFalse(kept.is_deleted())
    self.assertEqual(donated_like.delete_calls, 1)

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
    self.assertFalse(reshard.delete_unaliased({'x': arr}, keep={'k': ifrt_arr}))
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
    sharded = sharding.NamedSharding(mesh, sharding.PartitionSpec('fsdp'))
    replicated = sharding.NamedSharding(mesh, sharding.PartitionSpec())
    src_diff = jax.device_put(jnp.arange(8.0).reshape(4, 2), sharded)
    src_same = jax.device_put(jnp.arange(4.0), replicated)
    expected_diff = np.asarray(src_diff)
    expected_same = np.asarray(src_same)

    with mock.patch.object(
        reshard, 'reshard_pytree', wraps=reshard.reshard_pytree
    ) as spy_reshard:
      resharded = reshard.reshard_in_place(
          {'diff': src_diff, 'same': src_same},
          {'diff': replicated, 'same': replicated},
      )

    spy_reshard.assert_called_once()
    self.assertTrue(spy_reshard.call_args.kwargs['donate_input'])
    # Equivalent-sharding leaf is returned directly without resharding.
    self.assertLen(spy_reshard.call_args.args[0], 1)
    self.assertIs(resharded['same'], src_same)
    self.assertFalse(src_same.is_deleted())
    self.assertTrue(src_diff.is_deleted())
    self.assertEqual(resharded['diff'].sharding, replicated)
    np.testing.assert_array_equal(np.asarray(resharded['diff']), expected_diff)
    np.testing.assert_array_equal(np.asarray(resharded['same']), expected_same)

  def test_reshard_in_place_rejects_mismatched_pytree_structure(self):
    mesh = sharding.Mesh(
        np.array(jax.devices()[:2]).reshape(2, 1), ('fsdp', 'tp')
    )
    replicated = sharding.NamedSharding(mesh, sharding.PartitionSpec())
    src = jax.device_put(jnp.arange(4.0), replicated)
    with self.assertRaisesRegex(ValueError, 'same structure'):
      reshard.reshard_in_place({'a': src}, {'b': replicated})

  def test_reshard_in_place_on_pathways_skips_probe_and_protects_aliased(self):
    devices = np.array(jax.devices()[:2]).reshape(2, 1)
    mesh_a = sharding.Mesh(devices, ('fsdp', 'tp'))
    mesh_b = sharding.Mesh(devices, ('dp', 'tp'))
    sharded_spec = sharding.NamedSharding(
        mesh_a, sharding.PartitionSpec('fsdp')
    )
    rep_a = sharding.NamedSharding(mesh_a, sharding.PartitionSpec())
    rep_b = sharding.NamedSharding(mesh_b, sharding.PartitionSpec())
    src_diff = jax.device_put(jnp.arange(8.0).reshape(4, 2), sharded_spec)
    src_same = jax.device_put(jnp.arange(4.0), rep_a)
    expected_diff = np.asarray(src_diff)
    expected_same = np.asarray(src_same)

    # Simulate a donated Pathways IFRT proxy array (physical sharding changed):
    # `is_deleted()` is True after reshard, yet `delete()` must still run
    # unconditionally to drop `PyArray_Storage::py_arrays` and send
    # `DestructArray`.
    class _DonatedShard:

      def __init__(self):
        self.delete_calls = 0

      def delete(self) -> None:
        self.delete_calls += 1

    class _DonatedProxyArray:

      def __init__(self, spec, ndim, shard_data):
        self.sharding = spec
        self.ndim = ndim
        self.delete_calls = 0
        self.__dict__['addressable_shards'] = [mock.Mock(data=shard_data)]

      def is_deleted(self) -> bool:
        return True

      def delete(self) -> None:
        self.delete_calls += 1

    # Simulate a physically equivalent cross-mesh leaf (`rep_a` -> `rep_b` on
    # the same devices): Pathways' no-op reshard returns a distinct Python
    # wrapper aliasing the same underlying server buffer.
    class _AliasedProxyArray:

      def __init__(self, spec, ndim, buffer_alive):
        self.sharding = spec
        self.ndim = ndim
        self.buffer_alive = buffer_alive
        self.delete_calls = 0

      def is_deleted(self) -> bool:
        return not self.buffer_alive[0]

      def delete(self) -> None:
        self.delete_calls += 1
        self.buffer_alive[0] = False

    cached_shard_data = _DonatedShard()
    donated_src = _DonatedProxyArray(
        sharded_spec, src_diff.ndim, cached_shard_data
    )
    shared_buffer_alive = [True]
    alias_src = _AliasedProxyArray(rep_a, 1, shared_buffer_alive)
    alias_dst = _AliasedProxyArray(rep_b, 1, shared_buffer_alive)

    dst_real = jax.device_put(jnp.array(expected_diff), rep_a)
    gc.collect()
    live_before = len(jax.live_arrays())

    def _fake_reshard(source, target, **_kw):
      # `jax.tree.flatten` sorts dict keys alphabetically: `'alias'` < `'diff'`.
      self.assertEqual(source, [alias_src, donated_src])
      self.assertEqual(target, [rep_b, rep_a])
      return [alias_dst, dst_real]

    with (
        mock.patch.object(
            reshard, '_is_non_pjrt_runtime', autospec=True, return_value=True
        ),
        mock.patch.object(
            reshard, 'delete_unaliased', autospec=True
        ) as mock_delete_unaliased,
        mock.patch.object(
            reshard, 'reshard_pytree', autospec=True, side_effect=_fake_reshard
        ) as mock_reshard_pytree,
    ):
      resharded = reshard.reshard_in_place(
          {'diff': donated_src, 'alias': alias_src, 'same': src_same},
          {'diff': rep_a, 'alias': rep_b, 'same': rep_a},
      )

    self.assertTrue(mock_reshard_pytree.call_args.kwargs['donate_input'])
    mock_delete_unaliased.assert_not_called()
    # Destination array must not be disassembled into single-device shards.
    self.assertNotIn('addressable_shards', dst_real.__dict__)
    self.assertLen(jax.live_arrays(), live_before)
    # Physically changed donated source gets unconditional `delete()` + cached
    # shard cleanup.
    self.assertEqual(donated_src.delete_calls, 1)
    self.assertEqual(cached_shard_data.delete_calls, 1)
    self.assertNotIn('addressable_shards', donated_src.__dict__)
    # Physically equivalent cross-mesh leaf (`is_equivalent_to == True`) must
    # NOT delete `alias_src`, keeping the aliased server buffer alive for
    # `alias_dst`.
    self.assertIs(resharded['alias'], alias_dst)
    self.assertEqual(alias_src.delete_calls, 0)
    self.assertTrue(shared_buffer_alive[0])
    self.assertFalse(alias_dst.is_deleted())
    # Exact same sharding & mesh leaf is returned directly without copying.
    self.assertIs(resharded['same'], src_same)
    self.assertFalse(src_same.is_deleted())
    np.testing.assert_array_equal(np.asarray(resharded['diff']), expected_diff)
    np.testing.assert_array_equal(np.asarray(resharded['same']), expected_same)

  def test_has_same_sharding_and_mesh_single_device_sharding(self):
    dev0, dev1 = jax.devices()[:2]
    sd0 = sharding.SingleDeviceSharding(dev0)
    sd0_copy = sharding.SingleDeviceSharding(dev0)
    sd1 = sharding.SingleDeviceSharding(dev1)
    named0 = sharding.NamedSharding(
        sharding.Mesh(np.array([dev0]), ('x',)), sharding.PartitionSpec()
    )
    self.assertTrue(reshard._has_same_sharding_and_mesh(sd0, sd0_copy, 1))
    self.assertFalse(reshard._has_same_sharding_and_mesh(sd0, sd1, 1))
    self.assertFalse(reshard._has_same_sharding_and_mesh(sd0, named0, 1))

  def test_get_reshard_fn_pathwaysutils_checks_jax_config_platforms(self):
    fake_pkg = types.ModuleType('pathwaysutils')
    fake_exp = types.ModuleType('pathwaysutils.experimental')
    fake_reshard_mod = types.ModuleType('pathwaysutils.experimental.reshard')
    fake_exp.reshard = fake_reshard_mod
    fake_pkg.experimental = fake_exp
    modules_patch = {
        'pathwaysutils': fake_pkg,
        'pathwaysutils.experimental': fake_exp,
        'pathwaysutils.experimental.reshard': fake_reshard_mod,
    }
    with (
        mock.patch.dict(sys.modules, modules_patch),
        mock.patch.dict(os.environ, {}, clear=False),
    ):
      os.environ.pop('JAX_PLATFORMS', None)
      with mock.patch.object(
          type(jax.config),
          'jax_platforms',
          new_callable=mock.PropertyMock,
          return_value='proxy',
      ):
        fn = reshard._get_reshard_fn_pathwaysutils(
            cache_resharding_plans=True,
            donate=True,
            use_experimental_pre_reshard=False,
        )
        self.assertTrue(callable(fn))
      with mock.patch.object(
          type(jax.config),
          'jax_platforms',
          new_callable=mock.PropertyMock,
          return_value='',
      ):
        with self.assertRaisesRegex(EnvironmentError, 'Pathways proxy'):
          reshard._get_reshard_fn_pathwaysutils(
              cache_resharding_plans=True,
              donate=True,
              use_experimental_pre_reshard=False,
          )

  def test_reshard_in_place_adopts_target_mesh_for_same_device_replicated_leaf(
      self,
  ):
    devices = np.array(jax.devices()[:2]).reshape(2, 1)
    src_mesh = sharding.Mesh(devices, ('fsdp', 'tp'))
    dst_mesh = sharding.Mesh(devices, ('dp', 'tp'))
    src_spec = sharding.NamedSharding(src_mesh, sharding.PartitionSpec())
    dst_spec = sharding.NamedSharding(dst_mesh, sharding.PartitionSpec())
    # `is_equivalent_to` ignores `mesh.axis_names`, so `reshard_in_place` must
    # still reshard so the returned leaf adopts `dst_mesh`.
    self.assertTrue(src_spec.is_equivalent_to(dst_spec, 1))
    src_leaf = jax.device_put(jnp.arange(4.0), src_spec)
    expected = np.asarray(src_leaf)

    resharded = reshard.reshard_in_place({'norm': src_leaf}, {'norm': dst_spec})

    self.assertEqual(resharded['norm'].sharding, dst_spec)
    self.assertEqual(resharded['norm'].sharding.mesh, dst_mesh)
    np.testing.assert_array_equal(np.asarray(resharded['norm']), expected)

  @parameterized.named_parameters(
      ('proxy_pathways', 'proxy/pathways', True),
      ('proxy_pjrt_ifrt', 'proxy/pjrt_ifrt', True),
      ('pathways', 'pathways', True),
      ('pjrt_ifrt', 'pjrt_ifrt', False),
  )
  def test_is_non_pjrt_runtime_matches_runtime_type(
      self, runtime_type, expected
  ):
    fake_dev = mock.Mock(client=mock.Mock(runtime_type=runtime_type))
    fake_arr = mock.Mock(sharding=mock.Mock(addressable_devices={fake_dev}))
    self.assertEqual(reshard._is_non_pjrt_runtime([fake_arr]), expected)

  def test_is_non_pjrt_runtime_handles_real_cpu_and_empty_devices(self):
    mesh = sharding.Mesh(
        np.array(jax.devices()[:2]).reshape(2, 1), ('fsdp', 'tp')
    )
    arr = jax.device_put(
        jnp.arange(4.0), sharding.NamedSharding(mesh, sharding.PartitionSpec())
    )
    empty_arr = mock.Mock(sharding=mock.Mock(addressable_devices=set()))
    self.assertFalse(reshard._is_non_pjrt_runtime([empty_arr, arr]))

  def test_reshard_in_place_returns_source_when_all_leaves_unchanged(self):
    mesh = sharding.Mesh(
        np.array(jax.devices()[:2]).reshape(2, 1), ('fsdp', 'tp')
    )
    spec = sharding.NamedSharding(mesh, sharding.PartitionSpec('fsdp'))
    source = {'w': jax.device_put(jnp.arange(4.0), spec)}
    with mock.patch.object(
        reshard, 'reshard_pytree', autospec=True
    ) as mock_reshard_pytree:
      result = reshard.reshard_in_place(source, {'w': spec})
    self.assertIs(result, source)
    mock_reshard_pytree.assert_not_called()

  def test_reshard_in_place_falls_back_when_delete_unaliased_returns_false(
      self,
  ):
    devices = np.array(jax.devices()[:2]).reshape(2, 1)
    mesh_a = sharding.Mesh(devices, ('fsdp', 'tp'))
    mesh_b = sharding.Mesh(devices, ('dp', 'tp'))
    sharded_a = sharding.NamedSharding(mesh_a, sharding.PartitionSpec('fsdp'))
    rep_a = sharding.NamedSharding(mesh_a, sharding.PartitionSpec())
    rep_b = sharding.NamedSharding(mesh_b, sharding.PartitionSpec())
    src_diff = jax.device_put(jnp.arange(4.0), sharded_a)
    src_alias = jax.device_put(jnp.arange(4.0), rep_a)
    dst_diff = jax.device_put(jnp.arange(4.0), rep_a)
    dst_alias = jax.device_put(jnp.arange(4.0), rep_b)

    with (
        mock.patch.object(
            reshard, '_is_non_pjrt_runtime', autospec=True, return_value=False
        ),
        mock.patch.object(
            reshard, 'delete_unaliased', autospec=True, return_value=False
        ) as mock_delete_unaliased,
        mock.patch.object(
            reshard,
            'reshard_pytree',
            autospec=True,
            return_value=[dst_alias, dst_diff],
        ),
    ):
      result = reshard.reshard_in_place(
          {'alias': src_alias, 'diff': src_diff},
          {'alias': rep_b, 'diff': rep_a},
      )

    mock_delete_unaliased.assert_called_once_with(
        [src_alias, src_diff], keep=[dst_alias, dst_diff]
    )
    self.assertTrue(src_diff.is_deleted())
    self.assertFalse(src_alias.is_deleted())
    self.assertIs(result['alias'], dst_alias)
    self.assertIs(result['diff'], dst_diff)


if __name__ == '__main__':
  absltest.main()
