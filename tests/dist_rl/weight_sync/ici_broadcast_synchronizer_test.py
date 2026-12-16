# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit and integration tests for `IciBroadcastSynchronizer`."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
from tunix.common import configs
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.weight_sync import ici_broadcast_synchronizer
from tunix.dist_rl.weight_sync import raiden_weight_sync_delegate
from tunix.dist_rl.weight_sync import weight_sync_coordinator
from tunix.dist_rl.weight_sync import weight_utils


def _make_sharded_array(
    host_value: np.ndarray,
    mesh: Mesh,
    spec: P,
    *,
    non_leader_fill: float | None = None,
    replicated_axes: tuple[str, ...] = (),
) -> jax.Array:
  """Creates a sharded `jax.Array`, optionally poisoning non-leader DP ranks."""
  sharding = NamedSharding(mesh, spec)
  index_map = sharding.devices_indices_map(host_value.shape)
  rep_axis_indices = [mesh.axis_names.index(ax) for ax in replicated_axes]
  shards = []
  for dev in sharding.addressable_devices:
    coords = np.argwhere(mesh.devices == dev)[0]
    is_leader = all(coords[i] == 0 for i in rep_axis_indices)
    idx = index_map[dev]
    if is_leader or non_leader_fill is None:
      shard_np = host_value[idx]
    else:
      shard_np = np.full(
          host_value[idx].shape, non_leader_fill, dtype=host_value.dtype
      )
    shards.append(jax.device_put(jnp.asarray(shard_np), dev))
  return jax.make_array_from_single_device_arrays(
      host_value.shape, sharding, shards
  )


def _assert_all_shards_equal(
    test_case: unittest.TestCase, arr: jax.Array, expected: np.ndarray
) -> None:
  """Verifies every addressable shard of `arr` matches `expected` bit-exact."""
  for shard in arr.addressable_shards:
    actual = np.asarray(shard.data)
    want = np.asarray(expected[shard.index], dtype=actual.dtype)
    np.testing.assert_array_equal(actual, want)


class _FakeInnerSynchronizer:
  """Simulates a `RaidenSynchronizer` bound to DP-rank-0 arrays.

  Tracks bind/rebind counts (verifying listeners stay alive across rebinds) and
  stages per-round weight updates into its bound `arrays` on `h2d()`.
  """

  def __init__(self, job_name: str = "rollout", *, is_proxy: bool = False):
    self.job_name = job_name
    self._is_proxy = is_proxy
    self.names: list[str] = []
    self.arrays: list[jax.Array] = []
    self.bind_calls: int = 0
    self.h2d_calls: int = 0
    self.h2d_uuids: list[int | None] = []
    self.applied_samplers: list[object] = []
    self.abort_calls: int = 0
    self.next_round_values: dict[str, np.ndarray] = {}
    self.listener_port: int = 41234

  @property
  def bound(self) -> bool:
    return bool(self.names)

  def bind(self, state):
    self.bind_calls += 1
    self.names, self.arrays = weight_utils.filter_bindable(
        *weight_utils.flatten_weights(state), allow_proxy=False
    )

  def h2d(self, sync_request=None, *, uuid=None):
    del sync_request
    self.h2d_calls += 1
    self.h2d_uuids.append(uuid)
    if not self.next_round_values:
      return
    updated = []
    for name, arr in zip(self.names, self.arrays, strict=True):
      key = weight_utils.param_key(name)
      if key in self.next_round_values:
        val = self.next_round_values[key]
        index_map = arr.sharding.devices_indices_map(arr.shape)
        shards = [
            jax.device_put(
                jnp.asarray(val[index_map[d]], dtype=arr.dtype), d
            )
            for d in arr.sharding.addressable_devices
        ]
        updated.append(
            jax.make_array_from_single_device_arrays(
                arr.shape, arr.sharding, shards
            )
        )
      else:
        updated.append(arr)
    self.arrays = updated

  def apply_to_sampler(self, sampler):
    self.applied_samplers.append(sampler)

  def abort(self, sync_request=None):
    del sync_request
    self.abort_calls += 1

  def work_unit_metadata(self):
    mesh = self.arrays[0].sharding.mesh if self.arrays else None
    return {
        "unit": self.job_name,
        "port": self.listener_port,
        "num_shards": len(self.arrays[0].addressable_shards) if self.arrays else 0,
        "mesh_shape": tuple(int(mesh.shape[a]) for a in mesh.axis_names)
        if mesh is not None
        else (),
        "variables": [weight_utils.param_key(n) for n in self.names],
    }

  def metrics(self):
    return {"h2d_calls": self.h2d_calls}

  def checksums(self, sample: int = 3):
    return weight_utils.compute_checksums(self.names, self.arrays, sample=sample)


class _MockSampler:
  """Minimal sampler implementing `transformer_state`, `refresh_state_leaves`, and `config`."""

  def __init__(self, state, *, auto_h2d: bool = True):
    self.transformer_state = state
    self.model_runner = None
    self.config = configs.RolloutConfig(
        weight_sync_mode="raiden",
        weight_sync_auto_h2d=auto_h2d,
        rollout_vllm_free_kv_cache_during_weight_sync=False,
    )
    self.refresh_calls = 0
    self.reset_prefix_cache_calls = 0

  def reset_prefix_cache(self):
    self.reset_prefix_cache_calls += 1

  def delete_cache(self):
    pass

  def reinitialize_cache(self):
    pass

  def refresh_state_leaves(self):
    self.refresh_calls += 1


class IciBroadcastSynchronizerTest(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    super().setUp()
    self.devices = jax.devices()
    if len(self.devices) < 8:
      self.skipTest(
          f"Requires >= 8 JAX devices (got {len(self.devices)}); run with"
          ' XLA_FLAGS="--xla_force_host_platform_device_count=8".'
      )

  def test_detect_and_broadcast_2d_mesh_multi_round_bit_exact(self):
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    w0_init = np.arange(32, dtype=np.float32).reshape(4, 8)
    b0_init = np.arange(8, dtype=np.float32)
    state = nnx.State({
        "layers": {
            "0": {
                "kernel": nnx.Param(
                    _make_sharded_array(
                        w0_init,
                        mesh,
                        P(None, "model"),
                        non_leader_fill=np.nan,
                        replicated_axes=("data",),
                    )
                ),
                "bias": nnx.Param(
                    _make_sharded_array(
                        b0_init,
                        mesh,
                        P(None,),
                        non_leader_fill=-999.0,
                        replicated_axes=("data",),
                    )
                ),
            }
        }
    })
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-dp4-tp2")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    sync.bind(state)
    self.assertTrue(sync.bound)
    self.assertFalse(sync.passthrough)
    self.assertEqual(sync.replicated_axes, ("data",))
    self.assertEqual(inner.bind_calls, 1)
    # Inner only binds DP-rank-0 shards: 2 shards instead of 8!
    meta = sync.work_unit_metadata()
    self.assertEqual(meta["num_shards"], 2)
    self.assertEqual(meta["mesh_shape"], (2,))
    self.assertCountEqual(
        meta["variables"], ["layers.0.kernel", "layers.0.bias"]
    )

    def _assert_zero_copy_dp0_aliasing():
      dp0_devs = set(sync._dp0_mesh.devices.flat)
      for full_arr, dp0_arr in zip(
          sync._full_arrays, sync._dp0_arrays, strict=True
      ):
        full_ptrs = {
            s.device: s.data.unsafe_buffer_pointer()
            for s in full_arr.addressable_shards
            if s.device in dp0_devs
        }
        dp0_ptrs = {
            s.device: s.data.unsafe_buffer_pointer()
            for s in dp0_arr.addressable_shards
        }
        self.assertEqual(full_ptrs, dp0_ptrs)

    _assert_zero_copy_dp0_aliasing()

    # Round 1: new weights written to DP-rank-0 propagate bit-exact to all 4 DP ranks.
    w0_r1 = (np.arange(32, dtype=np.float32).reshape(4, 8) + 100.0)
    b0_r1 = np.arange(8, dtype=np.float32) + 50.0
    inner.next_round_values = {
        "layers.0.kernel": w0_r1,
        "layers.0.bias": b0_r1,
    }
    sync.h2d()
    # Checksums before apply_to_sampler reflect the post-broadcast weights.
    cs_r1 = sync.checksums()
    self.assertAlmostEqual(
        cs_r1["__grand_total__"],
        float(np.sum(np.abs(w0_r1)) + np.sum(np.abs(b0_r1))),
        places=4,
    )

    sync.apply_to_sampler(sampler)
    # Inner was rebound to new DP-rank-0 buffers (listener port unchanged).
    self.assertEqual(inner.bind_calls, 2)
    self.assertEqual(sync.work_unit_metadata()["port"], 41234)
    _assert_zero_copy_dp0_aliasing()
    _assert_all_shards_equal(
        self, sampler.transformer_state["layers"]["0"]["kernel"].get_value(), w0_r1
    )
    _assert_all_shards_equal(
        self, sampler.transformer_state["layers"]["0"]["bias"].get_value(), b0_r1
    )

    # Round 2: verifies no stale/deleted buffer bug after rebind!
    w0_r2 = (np.arange(32, dtype=np.float32).reshape(4, 8) * -2.5)
    b0_r2 = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
    inner.next_round_values = {
        "layers.0.kernel": w0_r2,
        "layers.0.bias": b0_r2,
    }
    sync.h2d()
    sync.apply_to_sampler(sampler)
    self.assertEqual(inner.bind_calls, 3)
    _assert_all_shards_equal(
        self, sampler.transformer_state["layers"]["0"]["kernel"].get_value(), w0_r2
    )
    _assert_all_shards_equal(
        self, sampler.transformer_state["layers"]["0"]["bias"].get_value(), b0_r2
    )

  def test_3d_mesh_moe_attn_dp_sharded_only_data_replicated(self):
    mesh = Mesh(
        np.array(self.devices[:8]).reshape(2, 2, 2),
        ("data", "attn_dp", "model"),
    )
    dense_init = np.ones((4, 4), dtype=np.float32)
    moe_init = np.arange(32, dtype=np.float32).reshape(4, 8)
    state = {
        "dense": _make_sharded_array(
            dense_init,
            mesh,
            P(None, "model"),
            non_leader_fill=np.nan,
            replicated_axes=("data",),
        ),
        "moe_experts": _make_sharded_array(
            moe_init,
            mesh,
            P("attn_dp", "model"),
            non_leader_fill=np.nan,
            replicated_axes=("data",),
        ),
    }
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-moe")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    sync.bind(state)
    # `attn_dp` is sharded by `moe_experts`, so only `data` is replicated.
    self.assertEqual(sync.replicated_axes, ("data",))
    meta = sync.work_unit_metadata()
    self.assertEqual(meta["num_shards"], 4)  # (attn_dp=2, model=2)
    self.assertEqual(meta["mesh_shape"], (2, 2))

    dense_r1 = np.arange(16, dtype=np.float32).reshape(4, 4) + 7.0
    moe_r1 = np.arange(32, dtype=np.float32).reshape(4, 8) * 3.0
    inner.next_round_values = {"dense": dense_r1, "moe_experts": moe_r1}
    sync.h2d()
    sync.apply_to_sampler(sampler)
    _assert_all_shards_equal(self, sampler.transformer_state["dense"], dense_r1)
    _assert_all_shards_equal(
        self, sampler.transformer_state["moe_experts"], moe_r1
    )

  def test_3d_mesh_multiple_replicated_axes(self):
    mesh = Mesh(
        np.array(self.devices[:8]).reshape(2, 2, 2),
        ("data", "attn_dp", "model"),
    )
    w_init = np.zeros((4, 4), dtype=np.float32)
    state = {
        "w": _make_sharded_array(
            w_init,
            mesh,
            P(None, "model"),
            non_leader_fill=np.nan,
            replicated_axes=("data", "attn_dp"),
        )
    }
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-multi-rep")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    sync.bind(state)
    self.assertEqual(sync.replicated_axes, ("data", "attn_dp"))
    self.assertEqual(sync.work_unit_metadata()["num_shards"], 2)  # model=2 only

    w_r1 = np.arange(16, dtype=np.float32).reshape(4, 4) + 11.0
    inner.next_round_values = {"w": w_r1}
    sync.h2d()
    sync.apply_to_sampler(sampler)
    _assert_all_shards_equal(self, sampler.transformer_state["w"], w_r1)

  def test_pure_1d_dp_mesh_all_axes_replicated(self):
    mesh = Mesh(np.array(self.devices[:4]), ("data",))
    w_init = np.zeros((4, 4), dtype=np.float32)
    state = {
        "w": _make_sharded_array(
            w_init,
            mesh,
            P(None, None),
            non_leader_fill=np.nan,
            replicated_axes=("data",),
        )
    }
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-1d-dp")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    sync.bind(state)
    self.assertEqual(sync.replicated_axes, ("data",))
    self.assertEqual(sync.work_unit_metadata()["num_shards"], 1)

    w_r1 = np.arange(16, dtype=np.float32).reshape(4, 4) + 3.0
    inner.next_round_values = {"w": w_r1}
    sync.h2d()
    sync.apply_to_sampler(sampler)
    _assert_all_shards_equal(self, sampler.transformer_state["w"], w_r1)

  def test_chunking_and_mixed_dtypes_shapes(self):
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    # Shard sizes: bf16 (4x4 -> 4x2 = 16B), f32 (8x4 -> 8x2 = 64B),
    # f16 (2x4x4 -> 2x4x2 = 32B), f32 1D (8 -> 32B).
    # With max_chunk_bytes=64, this forces multiple chunks.
    w_bf16 = jnp.asarray(np.arange(16).reshape(4, 4) * 0.5, dtype=jnp.bfloat16)
    w_f32 = np.arange(32, dtype=np.float32).reshape(8, 4)
    w_f16 = np.arange(32, dtype=np.float16).reshape(2, 4, 4)
    b_f32 = np.arange(8, dtype=np.float32)

    state = {
        "w_bf16": jax.device_put(w_bf16, NamedSharding(mesh, P(None, "model"))),
        "w_f32": _make_sharded_array(w_f32, mesh, P(None, "model")),
        "w_f16": _make_sharded_array(w_f16, mesh, P(None, None, "model")),
        "b_f32": _make_sharded_array(b_f32, mesh, P(None,)),
    }
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-chunked")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(
        inner, max_chunk_bytes=64
    )

    sync.bind(state)
    self.assertGreater(len(sync._chunks), 1)

    r1_bf16 = np.asarray(
        jnp.asarray(np.arange(16).reshape(4, 4) + 2.0, dtype=jnp.bfloat16)
    )
    r1_f32 = np.arange(32, dtype=np.float32).reshape(8, 4) + 10.0
    r1_f16 = (np.arange(32, dtype=np.float16).reshape(2, 4, 4) - 5.0)
    r1_b = np.arange(8, dtype=np.float32) + 1.5
    inner.next_round_values = {
        "w_bf16": r1_bf16,
        "w_f32": r1_f32,
        "w_f16": r1_f16,
        "b_f32": r1_b,
    }
    sync.h2d()
    sync.apply_to_sampler(sampler)

    _assert_all_shards_equal(
        self, sampler.transformer_state["w_bf16"], r1_bf16
    )
    _assert_all_shards_equal(self, sampler.transformer_state["w_f32"], r1_f32)
    _assert_all_shards_equal(self, sampler.transformer_state["w_f16"], r1_f16)
    _assert_all_shards_equal(self, sampler.transformer_state["b_f32"], r1_b)

  def test_passthrough_when_dp_equals_one(self):
    mesh = Mesh(np.array(self.devices[:8]).reshape(1, 8), ("data", "model"))
    state = {
        "w": _make_sharded_array(
            np.arange(64, dtype=np.float32).reshape(8, 8),
            mesh,
            P(None, "model"),
        )
    }
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-dp1")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    sync.bind(state)
    self.assertTrue(sync.passthrough)
    self.assertTrue(sync.bound)
    self.assertEqual(sync.replicated_axes, ())
    self.assertEqual(inner.bind_calls, 1)
    self.assertEqual(sync.work_unit_metadata()["num_shards"], 8)

    sync.h2d(uuid=7)
    self.assertEqual(inner.h2d_calls, 1)
    self.assertEqual(inner.h2d_uuids, [7])
    sync.apply_to_sampler(sampler)
    self.assertEqual(inner.applied_samplers, [sampler])
    sync.abort()
    self.assertEqual(inner.abort_calls, 1)
    self.assertEqual(sync.metrics(), {"h2d_calls": 1})

  async def test_multihost_non_leader_host_skips_inner_and_returns_empty_metadata(
      self,
  ):
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    w_init = np.arange(16, dtype=np.float32).reshape(4, 4)
    state = {
        "w": _make_sharded_array(
            w_init,
            mesh,
            P(None, "model"),
            non_leader_fill=np.nan,
            replicated_axes=("data",),
        )
    }
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-non-leader")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    with mock.patch.object(
        ici_broadcast_synchronizer, "_alias_dp0_state", return_value=None
    ):
      delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
          synchronizer=sync
      )
      await delegate.bind_weight_sync(state=state, sampler=sampler)
      self.assertTrue(sync.bound)
      self.assertEqual(inner.bind_calls, 0)
      self.assertEqual(sync.work_unit_metadata(), [])
      # Delegate flattens empty list -> `[]` (not `[[]]`).
      self.assertEqual(await delegate.get_weight_sync_metadata(), [])
      self.assertEqual(sync.metrics(), {})

      req = datatypes.WeightSyncRequest(
          policy_version=1, extra_config={"req_id": "r1"}
      )
      await delegate.pre_weight_sync(req)
      await delegate.weight_sync(req)
      self.assertEqual(inner.h2d_calls, 0)
      await delegate.post_weight_sync(req)
      self.assertEqual(inner.bind_calls, 0)
      # Collective still broadcast DP-rank-0 values to all ranks!
      _assert_all_shards_equal(self, sampler.transformer_state["w"], w_init)

  def test_abort_clears_pending_buffers_and_delegates(self):
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    w_init = np.arange(16, dtype=np.float32).reshape(4, 4)
    state = {"w": _make_sharded_array(w_init, mesh, P(None, "model"))}
    inner = _FakeInnerSynchronizer("rollout-abort")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    sync.bind(state)
    inner.next_round_values = {"w": w_init + 5.0}
    sync.h2d()
    self.assertIsNotNone(sync._pending_arrays)
    pending = sync._pending_arrays
    sync.abort()
    self.assertIsNone(sync._pending_arrays)
    self.assertTrue(all(a.is_deleted() for a in pending))
    self.assertEqual(inner.abort_calls, 1)

  async def test_delegate_integration_two_rounds_with_verify_weights(self):
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    w_init = np.zeros((4, 4), dtype=np.float32)
    state = nnx.State({
        "decoder": {
            "w": nnx.Param(
                _make_sharded_array(
                    w_init,
                    mesh,
                    P(None, "model"),
                    non_leader_fill=np.nan,
                    replicated_axes=("data",),
                )
            )
        }
    })
    sampler = _MockSampler(state, auto_h2d=False)
    inner = _FakeInnerSynchronizer("rollout-delegate")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        auto_h2d=False, synchronizer=sync
    )

    await delegate.bind_weight_sync(state=state, sampler=sampler)
    md = await delegate.get_weight_sync_metadata()
    self.assertEqual(len(md), 1)
    self.assertEqual(md[0]["num_shards"], 2)

    with mock.patch.dict(os.environ, {"VERIFY_WEIGHTS": "true"}):
      for step, offset in ((1, 10.0), (2, 42.0)):
        target = np.arange(16, dtype=np.float32).reshape(4, 4) + offset
        inner.next_round_values = {"decoder.w": target}
        req = datatypes.WeightSyncRequest(
            policy_version=step,
            extra_config={"req_id": f"r{step}", "uuid": step},
        )
        await delegate.pre_weight_sync(req)
        version = await delegate.weight_sync(req)
        self.assertEqual(version, step)
        await delegate.post_weight_sync(req)
        self.assertEqual(sampler.refresh_calls, step)
        _assert_all_shards_equal(
            self,
            sampler.transformer_state["decoder"]["w"].get_value(),
            target,
        )

    self.assertEqual(inner.h2d_uuids, [1, 2])
    self.assertEqual(inner.bind_calls, 3)

  def test_delegate_and_config_validation(self):
    with mock.patch.object(
        raiden_weight_sync_delegate.raiden_synchronizer,
        "RaidenSynchronizer",
        lambda **kwargs: _FakeInnerSynchronizer(kwargs["job_name"]),
    ):
      delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
          server_id="rollout-ici",
          intra_slice_ici_broadcast=True,
      )
      self.assertIsInstance(
          delegate._synchronizers[0],
          ici_broadcast_synchronizer.IciBroadcastSynchronizer,
      )
      self.assertEqual(delegate._synchronizers[0].job_name, "rollout-ici")

    with self.assertRaisesRegex(TypeError, "intra_slice_ici_broadcast"):
      raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
          intra_slice_ici_broadcast="true",  # type: ignore[arg-type]
      )

    with self.assertRaisesRegex(
        ValueError, "weight_sync_intra_slice_ici_broadcast=True requires"
    ):
      configs.RolloutConfig(
          weight_sync_mode="none",
          weight_sync_intra_slice_ici_broadcast=True,
      )

    with self.assertRaisesRegex(ValueError, "max_chunk_bytes"):
      ici_broadcast_synchronizer.IciBroadcastSynchronizer(
          _FakeInnerSynchronizer(), max_chunk_bytes=0
      )

  def test_proxy_pathways_mode_two_rounds_without_rebinding_inner(self):
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    w0_init = np.arange(32, dtype=np.float32).reshape(4, 8)
    b0_init = np.arange(8, dtype=np.float32)
    state = nnx.State({
        "layers": {
            "0": {
                "kernel": nnx.Param(
                    _make_sharded_array(
                        w0_init,
                        mesh,
                        P(None, "model"),
                        non_leader_fill=np.nan,
                        replicated_axes=("data",),
                    )
                ),
                "bias": nnx.Param(
                    _make_sharded_array(
                        b0_init,
                        mesh,
                        P(None,),
                        non_leader_fill=-999.0,
                        replicated_axes=("data",),
                    )
                ),
            }
        }
    })
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-pathways", is_proxy=True)
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(
        inner, max_chunk_bytes=64
    )

    sync.bind(state)
    self.assertTrue(sync.bound)
    self.assertFalse(sync.passthrough)
    self.assertEqual(sync.replicated_axes, ("data",))
    self.assertEqual(inner.bind_calls, 1)
    self.assertEqual(sync.work_unit_metadata()["num_shards"], 2)
    self.assertEqual(sync.work_unit_metadata()["mesh_shape"], (2,))

    for offset in (100.0, -25.0):
      w0_next = np.arange(32, dtype=np.float32).reshape(4, 8) + offset
      b0_next = np.arange(8, dtype=np.float32) + offset
      inner.next_round_values = {
          "layers.0.kernel": w0_next,
          "layers.0.bias": b0_next,
      }
      sync.h2d()
      sync.apply_to_sampler(sampler)
      # Proxy mode must NOT re-call inner.bind() so FFI listener ports stay
      # stable across rounds.
      self.assertEqual(inner.bind_calls, 1)
      _assert_all_shards_equal(
          self,
          sampler.transformer_state["layers"]["0"]["kernel"].get_value(),
          w0_next,
      )
      _assert_all_shards_equal(
          self,
          sampler.transformer_state["layers"]["0"]["bias"].get_value(),
          b0_next,
      )

  def test_build_multiprocess_global_mesh_preserves_local_permutation(self):
    # Simulate 4 processes x 2 devices/host using our 8 CPU devices, with a
    # reversed local permutation [1, 0] to verify per-host ordering alignment.
    devs = list(self.devices[:8])

    class _FakeDev:

      def __init__(self, real_dev, proc_idx, hw_id):
        self._real = real_dev
        self.process_index = proc_idx
        self.local_hardware_id = hw_id
        self.id = real_dev.id

      def __hash__(self):
        return hash(self._real)

      def __eq__(self, other):
        return isinstance(other, _FakeDev) and self._real == other._real

    fake_devs = [_FakeDev(d, i // 2, i % 2) for i, d in enumerate(devs)]
    # Local mesh on process 2 has reversed hardware order [hw1, hw0].
    local_mesh = mock.MagicMock(spec=Mesh)
    local_mesh.size = 2
    local_mesh.axis_names = ("model",)
    local_mesh.devices = np.array([fake_devs[5], fake_devs[4]], dtype=object)

    with (
        mock.patch.object(jax, "process_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=2),
        mock.patch.object(jax, "device_count", return_value=8),
        mock.patch.object(jax, "devices", return_value=fake_devs),
        mock.patch.object(
            jax, "local_devices", return_value=[fake_devs[4], fake_devs[5]]
        ),
        mock.patch.object(
            jax.sharding, "Mesh", side_effect=lambda d, names: (d, names)
        ),
    ):
      result = ici_broadcast_synchronizer._build_multiprocess_global_mesh(
          local_mesh
      )
      self.assertIsNotNone(result)
      (global_devs, axis_names), slice_axis = result
      self.assertEqual(slice_axis, "slice_dp")
      self.assertEqual(axis_names, ("slice_dp", "model"))
      self.assertEqual(global_devs.shape, (4, 2))
      # Every process row must have [hw1, hw0] order matching local_mesh.
      for p in range(4):
        self.assertEqual(
            [d.local_hardware_id for d in global_devs[p]], [1, 0]
        )
        self.assertEqual(
            [d.process_index for d in global_devs[p]], [p, p]
        )

  def test_multiprocess_local_mesh_leader_and_follower_lifecycle(self):
    # Test multi-process local-mesh mode on leader (process_index=0) and
    # follower (process_index=1) by mocking `_build_multiprocess_global_mesh`
    # and `_wrap_local_to_global` / `_unwrap_global_to_local` onto our 8-device
    # mesh.
    local_mesh = Mesh(np.array(self.devices[:2]), ("model",))
    w_init = np.arange(16, dtype=np.float32).reshape(4, 4)

    for proc_idx in (0, 1):
      with self.subTest(process_index=proc_idx):
        state = {"w": _make_sharded_array(w_init, local_mesh, P(None, "model"))}
        sampler = _MockSampler(state)
        inner = _FakeInnerSynchronizer(f"rollout-p{proc_idx}")
        sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

        # Use a 1-row (slice_dp=1, model=2) global mesh on single-host CPU so
        # `jax.shard_map` runs the real collective end-to-end.
        sim_global_mesh = Mesh(
            np.array(self.devices[:2]).reshape(1, 2), ("slice_dp", "model")
        )
        with (
            mock.patch.object(
                ici_broadcast_synchronizer,
                "_build_multiprocess_global_mesh",
                return_value=(sim_global_mesh, "slice_dp"),
            ),
            mock.patch.object(jax, "process_index", return_value=proc_idx),
            mock.patch.object(jax, "process_count", return_value=4),
        ):
          sync.bind(state)
          self.assertTrue(sync.bound)
          self.assertFalse(sync.passthrough)
          self.assertTrue(sync._is_multiprocess_local)
          if proc_idx == 0:
            self.assertEqual(inner.bind_calls, 1)
            self.assertEqual(sync.work_unit_metadata()["num_shards"], 2)
            w_r1 = w_init + 20.0
            inner.next_round_values = {"w": w_r1}
            sync.h2d()
            self.assertEqual(inner.h2d_calls, 1)
            sync.apply_to_sampler(sampler)
            self.assertEqual(inner.bind_calls, 2)
            _assert_all_shards_equal(self, sampler.transformer_state["w"], w_r1)
          else:
            self.assertEqual(inner.bind_calls, 0)
            self.assertEqual(sync.work_unit_metadata(), [])
            self.assertEqual(sync.metrics(), {})
            sync.h2d()
            self.assertEqual(inner.h2d_calls, 0)
            sync.apply_to_sampler(sampler)
            self.assertEqual(inner.bind_calls, 0)
            _assert_all_shards_equal(
                self, sampler.transformer_state["w"], w_init
            )

  def test_preserves_numeric_layer_order_for_raiden_layer_idx(self):
    # Regression test: `jax.tree_util.tree_leaves_with_path(dict)` sorts string
    # keys lexicographically (`layers.10.*` before `layers.2.*`), which
    # scrambles Raiden's `layer_idx` order vs numerically-indexed `nnx.State`.
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    # List-indexed layers: numeric order is 0, 2, 10 (NOT 0, 10, 2).
    state = nnx.State({
        "layers": {
            0: {"w": nnx.Param(_make_sharded_array(np.zeros((2, 4), np.float32), mesh, P(None, "model")))},
            2: {"w": nnx.Param(_make_sharded_array(np.zeros((4, 4), np.float32), mesh, P(None, "model")))},
            10: {"w": nnx.Param(_make_sharded_array(np.zeros((8, 4), np.float32), mesh, P(None, "model")))},
        }
    })
    expected_keys = ["layers.0.w", "layers.2.w", "layers.10.w"]
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-order")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    sync.bind(state)
    self.assertEqual(
        [weight_utils.param_key(n) for n in inner.names], expected_keys
    )
    self.assertEqual([a.shape for a in inner.arrays], [(2, 4), (4, 4), (8, 4)])

    # Verify order is also preserved after Round 1 h2d + apply_to_sampler rebind.
    r1_vals = {
        "layers.0.w": np.ones((2, 4), np.float32) * 1.0,
        "layers.2.w": np.ones((4, 4), np.float32) * 2.0,
        "layers.10.w": np.ones((8, 4), np.float32) * 10.0,
    }
    inner.next_round_values = r1_vals
    sync.h2d()
    sync.apply_to_sampler(sampler)
    self.assertEqual(
        [weight_utils.param_key(n) for n in inner.names], expected_keys
    )
    self.assertEqual([a.shape for a in inner.arrays], [(2, 4), (4, 4), (8, 4)])
    for idx, key in ((0, "layers.0.w"), (2, "layers.2.w"), (10, "layers.10.w")):
      _assert_all_shards_equal(
          self, sampler.transformer_state["layers"][idx]["w"].get_value(), r1_vals[key]
      )

  def test_h2d_frees_old_chunk_buffers_immediately_to_bound_peak_hbm(self):
    # Verifies that old chunk buffers are deleted during `h2d()` (bounding peak
    # extra HBM to 1 chunk rather than 2x model weights) and that
    # `apply_to_sampler()` handles already-deleted old buffers idempotently.
    mesh = Mesh(np.array(self.devices[:8]).reshape(4, 2), ("data", "model"))
    w0 = _make_sharded_array(np.ones((4, 4), np.float32), mesh, P(None, "model"))
    w1 = _make_sharded_array(np.ones((4, 4), np.float32) * 2.0, mesh, P(None, "model"))
    state = {"w0": w0, "w1": w1}
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-hbm")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(
        inner, max_chunk_bytes=32
    )
    sync.bind(state)
    self.assertEqual(len(sync._chunks), 2)

    r1 = {
        "w0": np.ones((4, 4), np.float32) * 10.0,
        "w1": np.ones((4, 4), np.float32) * 20.0,
    }
    inner.next_round_values = r1
    sync.h2d()
    # Old buffers are already freed before `apply_to_sampler()` runs.
    self.assertTrue(w0.is_deleted())
    self.assertTrue(w1.is_deleted())
    self.assertTrue(all(not a.is_deleted() for a in sync._pending_arrays))

    # `apply_to_sampler()` installs new buffers and is idempotent on deleted olds.
    sync.apply_to_sampler(sampler)
    _assert_all_shards_equal(self, sampler.transformer_state["w0"], r1["w0"])
    _assert_all_shards_equal(self, sampler.transformer_state["w1"], r1["w1"])

  def test_multiprocess_leader_inplace_keeps_bound_buffers_and_frees_collective_out(
      self,
  ):
    # On McJAX host 0 (`is_dp0_host=True`), C++ `WeightSynchronizer` holds
    # native PJRT refs to the bound `source_local` buffers. Verify host 0 keeps
    # `source_local` in-place, deletes the redundant `chunk_out_global` buffers
    # immediately, and skips redundant `inner.bind()` in `apply_to_sampler()`.
    local_mesh = Mesh(np.array(self.devices[:2]), ("model",))
    sim_global_mesh = Mesh(
        np.array(self.devices[:2]).reshape(1, 2), ("slice_dp", "model")
    )
    w_init = np.arange(16, dtype=np.float32).reshape(4, 4)
    w_arr = _make_sharded_array(w_init, local_mesh, P(None, "model"))
    state = {"w": w_arr}
    sampler = _MockSampler(state)
    inner = _FakeInnerSynchronizer("rollout-p0-inplace")
    sync = ici_broadcast_synchronizer.IciBroadcastSynchronizer(inner)

    captured_outputs: list[jax.Array] = []

    with (
        mock.patch.object(
            ici_broadcast_synchronizer,
            "_build_multiprocess_global_mesh",
            return_value=(sim_global_mesh, "slice_dp"),
        ),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(jax, "process_count", return_value=4),
    ):
      sync.bind(state)
      orig_fn = sync._chunk_fns[0]

      def _recording_fn(chunk_in):
        out = orig_fn(chunk_in)
        captured_outputs.extend(out)
        return out

      sync._chunk_fns[0] = _recording_fn

      # Simulate native in-place `inner.h2d()` (does not replace `inner.arrays`).
      inner.next_round_values = {}
      sync.h2d()
      self.assertEqual(len(captured_outputs), 1)
      # Redundant collective output on host 0 was freed immediately.
      self.assertTrue(captured_outputs[0].is_deleted())
      # Host 0 kept its already-bound buffer live and intact.
      self.assertFalse(w_arr.is_deleted())
      self.assertIs(sync._pending_arrays[0], w_arr)

      sync.apply_to_sampler(sampler)
      # No redundant `inner.bind()` when buffers stayed in-place.
      self.assertEqual(inner.bind_calls, 1)
      self.assertIs(sampler.transformer_state["w"], w_arr)
      self.assertFalse(w_arr.is_deleted())

  def test_complete_ici_slice_gating_defers_partial_joining_slice_and_promotes(
      self,
  ):
    def _entry(wid: str, slice_id: str | None = None, slice_size: int | None = None):
      res = {}
      if slice_id is not None:
        res["ici_slice_id"] = slice_id
        res["ici_slice_size"] = slice_size
      info = datatypes.WorkerInfo(
          worker_id=wid,
          roles=frozenset({datatypes.Role.ROLLOUT.value}),
          resources=res,
      )
      return (info, mock.MagicMock(name=wid))

    # Slice 0 is complete (4/4 ACTIVE); Slice 1 is partially joining (2/4).
    slice0 = [_entry(f"roll-0-p{i}", "roll-0", 4) for i in range(4)]
    slice1_partial = [_entry(f"roll-1-p{i}", "roll-1", 4) for i in range(2)]
    filtered = weight_sync_coordinator._filter_complete_ici_slices(
        slice0 + slice1_partial
    )
    self.assertEqual(
        [info.worker_id for info, _ in filtered],
        [f"roll-0-p{i}" for i in range(4)],
    )

    # Once p2 and p3 join, Slice 1 is complete (4/4) and joins the sync round.
    slice1_rest = [_entry(f"roll-1-p{i}", "roll-1", 4) for i in range(2, 4)]
    filtered_full = weight_sync_coordinator._filter_complete_ici_slices(
        slice0 + slice1_partial + slice1_rest
    )
    self.assertEqual(
        [info.worker_id for info, _ in filtered_full],
        [f"roll-0-p{i}" for i in range(4)] + [f"roll-1-p{i}" for i in range(4)],
    )

  def test_complete_ici_slice_gating_excludes_degraded_slice_on_single_pod_failure(
      self,
  ):
    def _entry(wid: str, slice_id: str, slice_size: int):
      info = datatypes.WorkerInfo(
          worker_id=wid,
          roles=frozenset({datatypes.Role.ROLLOUT.value}),
          resources={"ici_slice_id": slice_id, "ici_slice_size": slice_size},
      )
      return (info, mock.MagicMock(name=wid))

    # Slice 0 healthy (4/4), Slice 1 lost p2 mid-run (3/4).
    targets = [
        *(_entry(f"roll-0-p{i}", "roll-0", 4) for i in range(4)),
        *(_entry(f"roll-1-p{i}", "roll-1", 4) for i in (0, 1, 3)),
    ]
    filtered = weight_sync_coordinator._filter_complete_ici_slices(targets)
    self.assertEqual(
        [info.worker_id for info, _ in filtered],
        [f"roll-0-p{i}" for i in range(4)],
    )

  def test_complete_ici_slice_gating_passthrough_for_single_host_and_pathways(
      self,
  ):
    targets = [
        (
            datatypes.WorkerInfo(
                worker_id=f"roll-{i}",
                roles=frozenset({datatypes.Role.ROLLOUT.value}),
                resources={},
            ),
            mock.MagicMock(name=f"roll-{i}"),
        )
        for i in range(3)
    ]
    filtered = weight_sync_coordinator._filter_complete_ici_slices(targets)
    self.assertEqual(
        [info.worker_id for info, _ in filtered], ["roll-0", "roll-1", "roll-2"]
    )


if __name__ == "__main__":
  absltest.main()
