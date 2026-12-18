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

"""Tests for RaidenSynchronizer."""

import dataclasses
import os
import socket
import struct
import types
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.weight_sync import raiden_synchronizer
from tunix.rl.weight_sync import weight_utils

jax.config.update("jax_num_cpu_devices", 8)


def _fp4_from_nibbles(nibbles):
  """A float4_e2m1fn array holding exactly these 4-bit codes."""
  return jnp.asarray(
      np.asarray(nibbles, np.uint8).view(jnp.dtype(jnp.float4_e2m1fn))
  )


def _host_bytes(arr):
  """Raw bytes (4-bit codes for float4) of `arr`, read on the host."""
  raw = np.asarray(arr).view(np.uint8)
  if jnp.dtype(arr.dtype) == jnp.dtype(jnp.float4_e2m1fn):
    return raw & 0xF
  return raw


class _FakeWeightSynchronizer:
  """Records ctor kwargs and calls in place of the native wheel object."""

  def __init__(self, arrays, **kwargs):
    self.arrays = list(arrays)
    self.kwargs = dict(kwargs)
    self.local_port = 12345
    self.listener_port = 23456
    self.num_shards = 2
    self.bound_with = None
    self.d2h_calls = 0
    self.h2d_calls = 0
    self.wait_uuids = []
    self.call_order = []

  def d2h(self):
    self.d2h_calls += 1

  def wait_for_transfer_completion(self, uuid=None):
    self.wait_uuids.append(uuid)
    self.call_order.append(("wait", uuid))

  def h2d(self):
    self.h2d_calls += 1
    self.call_order.append(("h2d", None))

  def bind_weights(self, arrays):
    arrays = list(arrays)
    if not arrays:
      raise RuntimeError(
          "Bind weights failed: Empty layer buffers provided to BindWeights"
      )
    self.bound_with = arrays

  def get_metrics(self):
    return {"total_tiled_bytes": 0}

  def get_local_endpoints(self):
    # Like the native layer: one endpoint serves every shard, named by the
    # explicit global indices when the caller passed them.
    shards = self.kwargs.get("global_shard_indices") or range(self.num_shards)
    return [
        {"endpoint": f"127.0.0.1:{self.local_port}", "shards": list(shards)}
    ]


class _FakeWsLib:

  def __init__(self):
    self.instances = []

  def WeightSynchronizer(self, arrays, **kwargs):  # pylint: disable=invalid-name
    ws = _FakeWeightSynchronizer(arrays, **kwargs)
    self.instances.append(ws)
    return ws


class _NoDevicesArray:
  """Array-like leaf without .devices(); must be dropped by the census."""

  shape = (2,)
  dtype = np.dtype(np.float32)
  ndim = 1


class _ProxyDevice:
  platform = "proxy"


class _PathwaysDevice:
  platform = "pathways"


class _ProxyArray:
  """Array-like leaf living on a proxy device; must be dropped."""

  shape = (2,)
  dtype = np.dtype(np.float32)
  ndim = 1

  def devices(self):
    return {_ProxyDevice()}

  def block_until_ready(self):
    return self


class _PathwaysArray:
  """Array-like leaf living on a Pathways device."""

  shape = (2,)
  dtype = np.dtype(np.float32)
  ndim = 1

  def devices(self):
    return {_PathwaysDevice()}

  def block_until_ready(self):
    return self


class _TpuDevice:
  platform = "tpu"


class _FakeBindableArray:
  """Array-like leaf that looks bindable without needing a TPU runtime."""

  def __init__(self, shape=(2,), dtype=np.float32):
    self.shape = shape
    self.dtype = np.dtype(dtype)
    self.ndim = len(shape)

  def devices(self):
    return {_TpuDevice()}

  def block_until_ready(self):
    return self


class _FakeSocket:

  def __init__(self, result):
    self._result = result
    self.closed = False

  def connect(self, probe):
    del probe
    if isinstance(self._result, Exception):
      raise self._result

  def getsockname(self):
    return (self._result, 0)

  def close(self):
    self.closed = True


class LocalIpTest(absltest.TestCase):

  def _patch_sockets(self, *results):
    made = []

    def factory(family, kind):
      del family, kind
      sock = _FakeSocket(results[len(made)])
      made.append(sock)
      return sock

    patcher = mock.patch.object(
        raiden_synchronizer.socket, "socket", factory
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    return made

  def test_returns_the_ipv4_address(self):
    made = self._patch_sockets("10.0.0.7")
    self.assertEqual(raiden_synchronizer.local_ip(), "10.0.0.7")
    self.assertTrue(made[0].closed)

  def test_brackets_an_ipv6_address(self):
    self._patch_sockets(OSError("no ipv4"), "fe80::1")
    self.assertEqual(raiden_synchronizer.local_ip(), "[fe80::1]")

  def test_falls_back_to_localhost(self):
    made = self._patch_sockets(OSError("no ipv4"), OSError("no ipv6"))
    self.assertEqual(raiden_synchronizer.local_ip(), "localhost")
    self.assertLen(made, 2)


class RaidenSynchronizerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._orig_ws_lib = raiden_synchronizer._ws_lib
    self.ws_lib = _FakeWsLib()
    raiden_synchronizer._ws_lib = self.ws_lib

  def tearDown(self):
    raiden_synchronizer._ws_lib = self._orig_ws_lib
    super().tearDown()

  def _state(self):
    return {
        "w1": jnp.ones((2, 4), jnp.float32),
        "w2": jnp.arange(3, dtype=jnp.float32),
    }

  def _flat_vllm_state(self) -> dict[str, jax.Array]:
    # Hash-table fixtures use float32 so _bindable does not mask the segment
    # filter (real hash_indices_table buffers are int32).
    return {
        "vllm_model.model.embed_tokens.weight": jnp.zeros((4, 2), jnp.float32),
        "vllm_model.lm_head.weight": jnp.zeros((4, 2), jnp.float32),
        "vllm_model.model.layers.0.cache_proj.weight": jnp.zeros(
            (2, 2), jnp.float32
        ),
        "vllm_model.model.layers.3.self_attn.rotary_emb.cos_sin_cache": (
            jnp.full((8, 4), 3.0, dtype=jnp.float32)
        ),
        "vllm_model.model.layers.0.hash_indices_table": jnp.ones(
            (4,), dtype=jnp.float32
        ),
        "vllm_model.model.layers.0.routed_experts.tpu_hash_indices_table": (
            jnp.ones((4, 2), dtype=jnp.float32)
        ),
    }

  def test_ctor_passes_safety_kwargs(self):
    sync = raiden_synchronizer.RaidenSynchronizer("rollout", self._state())
    ws = self.ws_lib.instances[0]
    self.assertIs(ws.kwargs["unsafe_skip_buffer_lock"], True)
    self.assertIs(ws.kwargs["auto_h2d"], False)
    self.assertEqual(ws.kwargs["parallelism"], 4)
    self.assertEqual(ws.kwargs["local_port"], 0)
    self.assertEqual(ws.kwargs["listener_port"], 0)
    self.assertEqual(ws.arrays, sync.arrays)

  def test_census_drops_leaves_without_devices(self):
    names, arrays = raiden_synchronizer._filter_bindable(
        ["good", "bad"], [jnp.ones((2,)), _NoDevicesArray()]
    )
    self.assertEqual(names, ["good"])
    self.assertLen(arrays, 1)

  def test_census_drops_non_cpu_tpu_platforms(self):
    names, _ = raiden_synchronizer._filter_bindable(
        ["good", "proxy"], [_FakeBindableArray(), _ProxyArray()]
    )
    self.assertEqual(names, ["good"])

  def test_census_keeps_proxy_platforms_for_ffi(self):
    names, _ = raiden_synchronizer._filter_bindable(
        ["good", "proxy", "pathways"],
        [_FakeBindableArray(), _ProxyArray(), _PathwaysArray()],
        allow_proxy=True,
    )
    self.assertEqual(names, ["good", "proxy", "pathways"])

  def test_census_keeps_bfloat16_weights(self):
    names, _ = raiden_synchronizer._filter_bindable(
        ["w"], [_FakeBindableArray(dtype=jnp.bfloat16)]
    )
    self.assertEqual(names, ["w"])

  def test_census_drops_extended_dtype_key_arrays(self):
    key = jax.random.key(0)
    names, _ = raiden_synchronizer._filter_bindable(
        ["good", "key"], [jnp.ones((2,)), key]
    )
    self.assertEqual(names, ["good"])

  def test_checksums_grand_total(self):
    sync = raiden_synchronizer.RaidenSynchronizer("rollout", self._state())
    sums = sync.checksums()
    self.assertEqual(sums["__grand_total__"], 8.0 + 3.0)
    self.assertEqual(sums["__tensor_count__"], 2)
    self.assertEqual(sums["__element_count__"], 11)
    self.assertLen(
        sums, 5
    )  # two sampled tensors + grand total + tensor/element counts

  def test_checksums_count_every_tensor_not_just_the_sample(self):
    """Verifies counts cover every tensor even when sampled.

    `sample` caps the per-tensor entries, so the counts are what tells the
    two sides they compared the same set of weights.
    """
    sync = raiden_synchronizer.RaidenSynchronizer("rollout", self._state())
    sums = sync.checksums(sample=1)
    self.assertEqual(sums["__tensor_count__"], 2)
    self.assertEqual(sums["__element_count__"], 2 * 4 + 3)

  def test_checksums_empty_arrays(self):
    sync = raiden_synchronizer.RaidenSynchronizer("rollout")
    self.assertEqual(
        sync.checksums(),
        {
            "__grand_total__": 0.0,
            "__tensor_count__": 0,
            "__element_count__": 0,
        },
    )

  def test_checksums_handles_distinct_shardings(self):
    dev = jax.devices()[0]
    single_sharding = jax.sharding.make_single_device_sharding(dev)
    mesh_sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.array([dev]), ("x",)),
        jax.sharding.PartitionSpec("x"),
    )
    a = jax.device_put(jnp.array([-2.0, 3.0], dtype=jnp.bfloat16), single_sharding)
    b = jax.device_put(jnp.array([4.0, -1.0], dtype=jnp.float32), mesh_sharding)

    sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", {"a": a, "b": b}
    )
    sums = sync.checksums(sample=2)
    self.assertAlmostEqual(sums["['a']"], 5.0, places=3)
    self.assertAlmostEqual(sums["['b']"], 5.0, places=5)
    self.assertAlmostEqual(sums["__grand_total__"], 10.0, places=3)
    self.assertEqual(sums["__tensor_count__"], 2)
    self.assertEqual(sums["__element_count__"], 4)

  def test_patch_raiden_worker_sync_patches_checksums(self):
    class _FakeRaidenWorkerSync:
      _patched_by_tunix = False

      def __init__(self):
        self._sync = None
        self.names = ["a", "b"]
        self.arrays = [
            jnp.array([-2.0, 3.0], dtype=jnp.float32),
            jnp.array([4.0], dtype=jnp.float32),
        ]

    fake_mod = mock.MagicMock(RaidenWorkerSync=_FakeRaidenWorkerSync)
    with (
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "tpu"}),
        mock.patch.object(
            raiden_synchronizer, "_lazy_import_module", return_value=fake_mod
        ),
    ):
      raiden_synchronizer.patch_raiden_worker_sync()

    worker_sync = _FakeRaidenWorkerSync()
    sums = worker_sync.checksums(sample=1)
    self.assertEqual(sums["a"], 5.0)
    self.assertNotIn("b", sums)
    self.assertEqual(sums["__grand_total__"], 9.0)
    self.assertEqual(sums["__tensor_count__"], 2)
    self.assertEqual(sums["__element_count__"], 3)

  def test_patched_checksums_unpack_destination_4bit_views(self):
    # The layout tpu-inference#4060's RaidenWorkerSync binds: a float8 view
    # per 4-bit leaf, listed as (index, write_back, dtype, shape).
    # (+0, -0) packs to 0x80, the carrier's NaN.
    w4 = jnp.array([[6.0, -6.0], [0.0, -0.0]], jnp.float32).astype(
        jnp.float4_e2m1fn
    )
    packed = raiden_synchronizer._pack_4bit(w4)
    self.assertTrue(np.isnan(np.asarray(packed, np.float32)).any())

    class _FakeRaidenWorkerSync:
      _patched_by_tunix = False

      def __init__(self):
        self._sync = None
        self.names = ["a", "w4"]
        self.arrays = [jnp.array([-2.0, 3.0], dtype=jnp.float32), packed]
        self._packed_4bit = [(1, lambda arr: None, w4.dtype, w4.shape)]

    fake_mod = mock.MagicMock(RaidenWorkerSync=_FakeRaidenWorkerSync)
    with (
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "tpu"}),
        mock.patch.object(
            raiden_synchronizer, "_lazy_import_module", return_value=fake_mod
        ),
    ):
      raiden_synchronizer.patch_raiden_worker_sync()

    sums = _FakeRaidenWorkerSync().checksums()
    self.assertEqual(sums["w4"], 12.0)
    self.assertEqual(sums["__grand_total__"], 17.0)
    self.assertEqual(sums["__element_count__"], 2 + 4)
    # Same totals as the source publishing the same leaves.
    source = raiden_synchronizer.RaidenSynchronizer(
        "trainer", {"a": jnp.array([-2.0, 3.0], jnp.float32), "w4": w4}
    )
    source_sums = source.checksums()
    for key in ("__grand_total__", "__tensor_count__", "__element_count__"):
      self.assertEqual(sums[key], source_sums[key])

  def test_work_unit_metadata_shards_and_addresses(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._state(), bind_ip="1.2.3.4"
    )
    md = sync.work_unit_metadata()
    self.assertEqual(md.unit.job_name, "rollout")
    self.assertEqual(md.shards, ("1.2.3.4:12345",) * 2)
    self.assertEqual(md.control_plane_rpc_address, "1.2.3.4:23456")
    self.assertLen(md.variables, 2)
    self.assertEqual([v.layer_idx for v in md.variables], [0, 1])
    for v in md.variables:
      # Single-device arrays: every dim replicated, single-axis specs only.
      self.assertTrue(all(m == 1 for m in v.mesh_shape))
      self.assertTrue(all("," not in s for s in v.sharding_spec))

  def test_tensor_metadata_clamps_overlong_spec(self):
    class _WideSpecSharding:
      spec = ("tp", "fsdp", "extra")

    class _Arr:
      shape = (8,)
      ndim = 1
      dtype = np.dtype(np.float32)
      sharding = _WideSpecSharding()

    md = raiden_synchronizer._tensor_metadata("w", _Arr(), 0)
    self.assertEqual(md.sharding_spec, ("tp",))
    self.assertLen(md.mesh_shape, 1)

  def test_work_unit_metadata_reports_the_array_mesh(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )
    arr = jax.device_put(jnp.ones((2, 4), jnp.float32), sharding)
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", {"w": arr})
    md = sync.work_unit_metadata()
    self.assertEqual(md.mesh_axes, ("data",))
    self.assertEqual(md.mesh_shape, (1,))

  def test_work_unit_metadata_falls_back_without_a_mesh(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._state())
    md = sync.work_unit_metadata()
    self.assertEqual(md.mesh_axes, ("fsdp",))
    self.assertEqual(md.mesh_shape, (1,))

  def test_work_unit_metadata_without_wheel(self):
    raiden_synchronizer._ws_lib = None
    sync = raiden_synchronizer.RaidenSynchronizer("rollout", self._state())
    self.assertFalse(sync.active)
    md = sync.work_unit_metadata()
    self.assertEqual(md.shards, ())

  def test_bind_filters_on_rebind(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._state())
    ws = self.ws_lib.instances[0]
    sync.bind({"w1": jnp.zeros((2, 2)), "poison": _ProxyArray()})
    self.assertEqual(sync.names, ["['w1']"])
    self.assertLen(ws.bound_with, 1)

  def test_bind_creates_once_then_rebinds(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._state())
    ws = self.ws_lib.instances[0]
    sync.bind({"w1": jnp.zeros((2, 2))})
    self.assertLen(self.ws_lib.instances, 1)
    self.assertLen(ws.bound_with, 1)

  def _fp4_state(self):
    values = jnp.array(
        [[0.5, -1.0, 1.5, 2.0], [-3.0, 4.0, -6.0, 0.0]], jnp.float32
    )
    return {
        "w": jnp.arange(3, dtype=jnp.float32),
        "w4": values.astype(jnp.float4_e2m1fn),
    }

  def test_source_publishes_4bit_leaves_as_float8_views(self):
    state = self._fp4_state()
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", state)
    by_name = dict(zip(sync.names, sync.arrays))
    packed = by_name["['w4']"]
    self.assertEqual(packed.dtype, jnp.float8_e4m3fnuz)
    self.assertEqual(packed.shape, (2, 2))
    # Same bytes: unpacking restores the 4-bit leaf exactly.
    np.testing.assert_array_equal(
        np.asarray(
            weight_utils.unpack_4bit(packed, jnp.float4_e2m1fn),
            np.float32,
        ),
        np.asarray(state["w4"], np.float32),
    )
    # Other leaves are untouched, and the native synchronizer binds the views.
    self.assertEqual(by_name["['w']"].dtype, jnp.float32)
    self.assertEqual(self.ws_lib.instances[0].arrays, sync.arrays)

  def test_source_metadata_reports_the_packed_layout(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._fp4_state())
    variables = {v.name: v for v in sync.work_unit_metadata().variables}
    self.assertEqual(variables["w4"].shape, (2, 2))
    self.assertEqual(variables["w4"].item_size, 1)
    self.assertEqual(variables["w"].shape, (3,))

  def test_source_checksums_use_logical_4bit_values(self):
    state = self._fp4_state()
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", state)
    sums = sync.checksums()
    expected = 3.0 + float(np.abs(np.asarray(state["w4"], np.float32)).sum())
    self.assertEqual(sums["__grand_total__"], expected)
    self.assertEqual(sums["__element_count__"], 3 + 8)

  def test_rebind_repacks_4bit_leaves(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._fp4_state())
    sync.bind({"w4": jnp.ones((4, 2), jnp.float4_e2m1fn)})
    self.assertEqual(sync.arrays[0].dtype, jnp.float8_e4m3fnuz)
    self.assertEqual(sync.arrays[0].shape, (4, 1))
    self.assertEqual(sync.checksums()["__grand_total__"], 8.0)

  def test_release_buffers_clears_4bit_views(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._fp4_state())
    self.assertEqual(sync.release_buffers(), 2)
    self.assertEmpty(sync._packed_4bit)
    self.assertEqual(
        sync.checksums(),
        {
            "__grand_total__": 0.0,
            "__tensor_count__": 0,
            "__element_count__": 0,
        },
    )
    sync.bind({"w": jnp.ones((2,), jnp.float32)})
    self.assertEqual(sync.checksums()["__grand_total__"], 2.0)

  def test_failed_rebind_drops_stale_4bit_views(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._fp4_state())
    with mock.patch.object(
        raiden_synchronizer, "_filter_bindable", side_effect=ValueError("bad")
    ):
      with self.assertRaises(ValueError):
        sync.bind(self._fp4_state())
    self.assertFalse(sync.bound)
    self.assertEmpty(sync._packed_4bit)
    self.assertEqual(sync.checksums()["__tensor_count__"], 0)

  def test_failed_pack_leaves_the_synchronizer_unbound(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._fp4_state())
    state = {
        "a4": jnp.ones((2, 2), jnp.float4_e2m1fn),
        "b4": jnp.ones((2, 2), jnp.float4_e2m1fn),
    }
    first = raiden_synchronizer._pack_4bit(state["a4"])
    with mock.patch.object(
        raiden_synchronizer,
        "_pack_4bit",
        side_effect=[first, RuntimeError("pack failed")],
    ):
      with self.assertRaisesRegex(RuntimeError, "pack failed"):
        sync.bind(state)
    self.assertFalse(sync.bound)
    self.assertEmpty(sync.names)
    self.assertEmpty(sync._packed_4bit)
    self.assertEqual(sync.checksums()["__tensor_count__"], 0)
    sync.bind(state)
    self.assertEqual(sync.checksums()["__grand_total__"], 8.0)

  def test_rebind_without_4bit_leaves_drops_the_packed_indexes(self):
    # `_fp4_state` has the 4-bit leaf at index 1; the new state's index 1 is a
    # plain float32 leaf that must not be read as a byte view.
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._fp4_state())
    self.assertEqual(list(sync._packed_4bit), [1])
    sync.bind({
        "a": jnp.ones((2,), jnp.float32),
        "b": jnp.full((3,), -2.0, jnp.float32),
    })
    self.assertEmpty(sync._packed_4bit)
    sums = sync.checksums()
    self.assertEqual(sums["__grand_total__"], 8.0)
    self.assertEqual(sums["__element_count__"], 5)

  def test_packed_4bit_views_are_ready_before_binding(self):
    # The native layer may read the device buffers without waiting for
    # pending JAX work (unsafe_skip_buffer_lock=True), so the packed views
    # must be computed before WeightSynchronizer receives them.
    log = []
    real_ready = raiden_synchronizer.jax.block_until_ready
    real_ws = self.ws_lib.WeightSynchronizer

    def ready(x):
      log.append(("ready", list(x) if isinstance(x, (list, tuple)) else [x]))
      return real_ready(x)

    def weight_synchronizer(arrays, **kwargs):
      log.append(("bind", list(arrays)))
      return real_ws(arrays, **kwargs)

    for name, state in (("4bit", self._fp4_state()), ("plain", self._state())):
      log.clear()
      with (
          self.subTest(state=name),
          mock.patch.object(
              raiden_synchronizer.jax, "block_until_ready", side_effect=ready
          ),
          mock.patch.object(
              self.ws_lib, "WeightSynchronizer", side_effect=weight_synchronizer
          ),
      ):
        sync = raiden_synchronizer.RaidenSynchronizer("trainer", state)
        events = [event for event, _ in log]
        self.assertEqual(events.count("bind"), 1)
        bound = log[events.index("bind")][1]
        self.assertTrue(all(a is b for a, b in zip(bound, sync.arrays)))
        readies = [arrays for event, arrays in log if event == "ready"]
        # filter_bindable syncs every leaf once, before packing.
        self.assertTrue(events.index("ready") < events.index("bind"))
        if name == "plain":
          self.assertEmpty(sync._packed_4bit)
          self.assertLen(readies, 1)
          continue
        views = [sync.arrays[i] for i in sync._packed_4bit]
        self.assertNotEmpty(views)
        self.assertLen(readies, 2)
        # The second sync covers exactly the packed views, before binding.
        self.assertLen(readies[1], len(views))
        self.assertTrue(all(a is b for a, b in zip(readies[1], views)))
        self.assertEqual(events, ["ready", "ready", "bind"])

  def test_4bit_byte_round_trip_through_nan_float8_bytes(self):
    # 6 is 0x7, -6 is 0xF and -0 is 0x8 in float4_e2m1fn, first element in
    # the low nibble. float8_e4m3fnuz reads only 0x80 as NaN; 0xFF (-240) is
    # the float8_e4m3fn NaN that TPU relayouts canonicalized to 0x7F.
    w4 = jnp.array(
        [[6.0, -6.0], [-6.0, 6.0], [-6.0, -6.0], [0.0, -0.0]], jnp.float32
    ).astype(jnp.float4_e2m1fn)
    packed = raiden_synchronizer._pack_4bit(w4)
    np.testing.assert_array_equal(
        _host_bytes(packed).ravel(), np.array([0xF7, 0x7F, 0xFF, 0x80])
    )
    self.assertEqual(np.isnan(np.asarray(packed, np.float32)).sum(), 1)
    np.testing.assert_array_equal(
        _host_bytes(weight_utils.unpack_4bit(packed, w4.dtype)),
        _host_bytes(w4),
    )
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", {"w4": w4})
    self.assertEqual(sync.checksums()["__grand_total__"], 36.0)

  def test_pack_unpack_is_bit_exact_for_every_byte(self):
    # Compared as raw bytes on the host: values and abs-sums cannot see a
    # sign flip such as 0xFF -> 0x7F. (16, 32) and (128, 2048) needed a
    # relayout when packed on TPU v7x, which turned float8_e4m3fn's 0xFF into
    # 0x7F; (2, 4, 8) flipped on v6e.
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    carrier = raiden_synchronizer._FOUR_BIT_CARRIER_DTYPE
    for shape in ((2, 4, 8), (16, 32), (128, 2048)):
      # Descending, so even the smallest shape holds 0xFF; the larger ones
      # hold all 256 bytes.
      want = np.resize(
          np.arange(255, -1, -1, dtype=np.uint8),
          shape[:-1] + (shape[-1] // 2,),
      )
      nibbles = np.stack([want & 0xF, want >> 4], -1).reshape(shape)
      w4 = _fp4_from_nibbles(nibbles)
      for path, arr in (
          ("single", w4),
          ("named", jax.device_put(w4, replicated)),
      ):
        with self.subTest(shape=shape, path=path):
          packed = raiden_synchronizer._pack_4bit(arr)
          self.assertEqual(packed.dtype, carrier)
          np.testing.assert_array_equal(_host_bytes(packed), want)
          np.testing.assert_array_equal(
              _host_bytes(weight_utils.unpack_4bit(packed, w4.dtype)),
              nibbles,
          )
      with self.subTest(shape=shape, path="unpack"):
        landed = jnp.asarray(want.view(jnp.dtype(carrier)))
        np.testing.assert_array_equal(
            _host_bytes(weight_utils.unpack_4bit(landed, w4.dtype)), nibbles
        )
        self.assertEqual(
            float(weight_utils._fused_unpacked_l1_sum(landed, w4.dtype)),
            float(np.abs(np.asarray(w4, np.float32)).sum()),
        )

  def test_packed_bytes_survive_layout_changing_copies(self):
    # Packing alone may or may not need a relayout, depending on the chip,
    # shape and jit; these ops do on TPU v7x, where they turned
    # float8_e4m3fn's NaN byte 0xFF into 0x7F. Compared on the host.
    reshape = jax.jit(lambda x: x.reshape(-1))
    drop_first = jax.jit(lambda x: x[..., 1:])
    for shape in ((16, 32), (64, 512)):
      # Descending bytes rotated by 2, so 0xFF, 0x7F and 0x80 sit away from
      # column 0 and survive the slice below in both shapes.
      want = np.resize(
          np.roll(np.arange(255, -1, -1, dtype=np.uint8), 2),
          shape[:-1] + (shape[-1] // 2,),
      )
      self.assertTrue(np.isin([0xFF, 0x7F, 0x80], want[..., 1:]).all())
      nibbles = np.stack([want & 0xF, want >> 4], -1).reshape(shape)
      packed = raiden_synchronizer._pack_4bit(_fp4_from_nibbles(nibbles))
      twice = jnp.concatenate([packed, packed], axis=-1)
      for op, got, expected in (
          ("jit reshape", reshape(packed), want.reshape(-1)),
          ("jit slice", drop_first(packed), want[..., 1:]),
          ("concatenate", twice, np.concatenate([want, want], -1)),
      ):
        with self.subTest(shape=shape, op=op):
          np.testing.assert_array_equal(_host_bytes(got), expected)
      with self.subTest(shape=shape, op="unpack after concatenate"):
        np.testing.assert_array_equal(
            _host_bytes(weight_utils.unpack_4bit(twice, jnp.float4_e2m1fn)),
            np.concatenate([nibbles, nibbles], -1),
        )

  def test_4bit_packing_checks_the_local_shard_width(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]), ("x",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(None, "x")
    )
    values = jnp.tile(
        jnp.array([0.5, -1.0, 1.5, -2.0, 3.0, -4.0, 6.0, 0.0], jnp.float32),
        (2, 2),
    )
    # Global width 8 is even, but each of the 8 shards is 1 wide.
    narrow = jax.device_put(values[:, :8].astype(jnp.float4_e2m1fn), sharding)
    self.assertFalse(raiden_synchronizer._is_packable_4bit(narrow))
    # Width 16 gives each shard one byte pair.
    wide = jax.device_put(values.astype(jnp.float4_e2m1fn), sharding)
    self.assertTrue(raiden_synchronizer._is_packable_4bit(wide))

    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer", {"narrow": narrow, "wide": wide}
    )
    by_name = dict(zip(sync.names, sync.arrays))
    self.assertEqual(by_name["['narrow']"].dtype, jnp.float4_e2m1fn)
    packed = by_name["['wide']"]
    self.assertEqual(packed.dtype, jnp.float8_e4m3fnuz)
    self.assertEqual(packed.shape, (2, 8))
    self.assertEqual(packed.sharding, sharding)
    # Every device keeps the bytes of the shard it owned.
    for shard, orig in zip(packed.addressable_shards, wide.addressable_shards):
      self.assertEqual(shard.device, orig.device)
      np.testing.assert_array_equal(
          weight_utils.unpack_4bit(shard.data, wide.dtype), orig.data
      )
    np.testing.assert_array_equal(
        weight_utils.unpack_4bit(packed, wide.dtype), wide
    )
    self.assertEqual(
        sync.checksums(sample=None),
        weight_utils.compute_checksums(sync.names, [narrow, wide], sample=None),
    )

  def test_destination_keeps_4bit_leaves(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._fp4_state(), is_destination=True
    )
    by_name = dict(zip(sync.names, sync.arrays))
    self.assertEqual(by_name["['w4']"].dtype, jnp.float4_e2m1fn)
    self.assertEqual(by_name["['w4']"].shape, (2, 4))

  def test_odd_last_dim_4bit_leaf_is_not_packed(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer", {"w4": jnp.ones((2, 3), jnp.float4_e2m1fn)}
    )
    self.assertEqual(sync.arrays[0].dtype, jnp.float4_e2m1fn)

  def test_pack_4bit_keeps_named_sharding(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("data")
    )
    arr = jax.device_put(jnp.ones((2, 4), jnp.float4_e2m1fn), sharding)
    packed = raiden_synchronizer._pack_4bit(arr)
    self.assertEqual(packed.sharding, sharding)
    self.assertEqual(packed.shape, (2, 2))

  def test_deferred_bind(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    self.assertFalse(sync.bound)
    self.assertEmpty(self.ws_lib.instances)
    sync.bind(self._state())
    self.assertTrue(sync.bound)
    self.assertLen(self.ws_lib.instances, 1)

  def test_calls_before_bind_raise(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    with self.assertRaisesRegex(RuntimeError, "bind"):
      sync.d2h()
    with self.assertRaisesRegex(RuntimeError, "bind"):
      sync.h2d()

  def test_worker_index_stamps_replica_id(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._state(), worker_index=3
    )
    self.assertEqual(sync.work_unit_metadata().unit.job_replica_id, "3")
    base = raiden_synchronizer.RaidenSynchronizer("rollout", self._state())
    self.assertEqual(base.work_unit_metadata().unit.job_replica_id, "")

  def test_defaults_to_ffi_under_proxy(self):
    with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    self.assertTrue(sync._is_proxy)

  def test_enables_ffi_from_raiden_use_ffi_env(self):
    with mock.patch.dict(
        "os.environ",
        {"RAIDEN_USE_FFI": "  ", "USE_RAIDEN_FFI": "1"},
        clear=True,
    ):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    self.assertTrue(sync._is_proxy)

  def test_raiden_use_ffi_zero_overrides_proxy_env(self):
    with mock.patch.dict(
        "os.environ",
        {"RAIDEN_USE_FFI": "0", "JAX_PLATFORMS": "proxy,cpu"},
        clear=True,
    ):
      sync = raiden_synchronizer.RaidenSynchronizer("rollout")
    self.assertFalse(sync._is_proxy)

  def test_enables_ffi_from_jax_config_pathways(self):
    prev = jax.config.jax_platforms
    self.addCleanup(jax.config.update, "jax_platforms", prev)
    jax.config.update("jax_platforms", "pathways")
    with mock.patch.dict("os.environ", {}, clear=True):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    self.assertTrue(sync._is_proxy)

  def test_rejects_invalid_raiden_use_ffi_env(self):
    with mock.patch.dict("os.environ", {"RAIDEN_USE_FFI": "maybe"}, clear=True):
      with self.assertRaisesRegex(ValueError, "Unsupported RAIDEN_USE_FFI"):
        raiden_synchronizer.RaidenSynchronizer("trainer")

  def test_defaults_to_non_ffi_without_proxy(self):
    prev = jax.config.jax_platforms
    self.addCleanup(jax.config.update, "jax_platforms", prev)
    jax.config.update("jax_platforms", None)
    with mock.patch.dict("os.environ", {}, clear=True):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    self.assertFalse(sync._is_proxy)

  def test_ffi_h2d_blocks_until_ready(self):
    sync = raiden_synchronizer.RaidenSynchronizer("rollout")

    class _ReadyArray:

      def __init__(self):
        self.ready_calls = 0

      def block_until_ready(self):
        self.ready_calls += 1
        return self

    ready = _ReadyArray()
    sync._ffi_mesh = object()
    with mock.patch.object(
        raiden_synchronizer, "_raiden_ffi", autospec=True
    ) as ffi:
      ffi.multi_h2d.return_value = [ready]
      sync._ffi_h2d()
      ffi.multi_h2d.assert_called_once_with([], mesh=sync._ffi_mesh)
    self.assertEqual(ready.ready_calls, 1)

  def test_ffi_source_routes_through_d2h_init(self):
    with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
      with mock.patch.object(
          sync, "_init_ffi_transport", autospec=True
      ) as init_ffi:
        sync.bind(self._state())
        init_ffi.assert_not_called()
        sync.d2h()
    init_ffi.assert_called_once_with(is_d2h=True, delta_generations=None)

  def test_ffi_destination_init_runs_at_bind(self):
    with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
      sync = raiden_synchronizer.RaidenSynchronizer("rollout", auto_h2d=True)
      with mock.patch.object(
          sync, "_init_ffi_transport", autospec=True
      ) as init_ffi:
        sync.bind(self._state())
    init_ffi.assert_called_once_with(is_d2h=False)

  def test_ffi_destination_h2d_routes_through_multi_h2d(self):
    with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
      sync = raiden_synchronizer.RaidenSynchronizer("rollout", auto_h2d=True)
      sync.names, sync.arrays = raiden_synchronizer.flatten_weights(
          self._state()
      )
      with mock.patch.object(sync, "_ffi_h2d", autospec=True) as ffi_h2d:
        sync.h2d()
    ffi_h2d.assert_called_once_with()

  def test_ffi_compute_on_compat_accepts_out_memory_spaces(self):
    from jax.experimental import compute_on  # pytype: disable=import-error  pylint: disable=g-import-not-at-top,unused-import
    compute_on_mod = getattr(raiden_synchronizer.jax, "_src").compute_on
    original = compute_on_mod.compute_on
    self.addCleanup(setattr, compute_on_mod, "compute_on", original)

    raiden_synchronizer._ensure_ffi_compute_on_compat()

    decorator = compute_on_mod.compute_on(
        compute_type="device_host",
        out_memory_spaces=jax.memory.Space.Device,
    )
    self.assertTrue(callable(decorator))

  def test_proxy_multi_listener_control_addr(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    sync._is_proxy = True
    sync._ips = ["10.0.0.1:8000", "10.0.0.2:8000"]
    sync._control_addr = "10.0.0.1:9001,10.0.0.2:9002"
    metadata = sync.work_unit_metadata()
    self.assertEqual(
        metadata.control_plane_rpc_address, "10.0.0.1:9001,10.0.0.2:9002"
    )

  def test_devices_per_host_groups_by_task_id(self):
    def _dev(task_id):
      # Pathways: one client process drives every worker, so process_index is
      # 0 on every proxy device and only task_id separates the hosts.
      return mock.Mock(task_id=task_id, process_index=0, slice_index=None)

    with mock.patch.dict("os.environ", {}, clear=True):
      # 8 devices over 2 hosts -> 4 per host, despite a single process_index.
      devices = [_dev(t) for t in (0, 0, 0, 0, 1, 1, 1, 1)]
      self.assertEqual(raiden_synchronizer._devices_per_host(devices), 4)

      # Single host.
      self.assertEqual(raiden_synchronizer._devices_per_host([_dev(0)] * 8), 8)

      # Ragged slice: prefer the smaller count, never overstate num_shards.
      ragged = [_dev(0), _dev(0), _dev(0), _dev(1)]
      self.assertEqual(raiden_synchronizer._devices_per_host(ragged), 1)

      # No task_id at all -> assume one host.
      self.assertEqual(
          raiden_synchronizer._devices_per_host([object(), object()]), 2
      )

  def test_devices_per_host_proxy_defaults(self):
    ffi_mod = raiden_synchronizer._get_raiden_ffi()
    self.assertIsNotNone(ffi_mod)
    with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
      mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
      sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
      arr = jax.device_put(jnp.ones((2, 4), jnp.float32), sharding)
      sync.arrays = [arr]

      fake_eps = ffi_mod.SyncEndpoints(
          hosts=(
              ffi_mod.HostEndpoints(
                  host_index=0,
                  control_address="10.128.0.1:9000",
                  shards=(
                      ffi_mod.ShardEndpoint(
                          mesh_index=0,
                          device=mesh.devices.flat[0],
                          data_address="10.0.0.1:8000",
                      ),
                  ),
              ),
          )
      )
      with mock.patch.object(
          raiden_synchronizer, "_raiden_ffi", autospec=True
      ) as ffi:
        ffi.ENDPOINTS_API_VERSION = 1
        ffi.start_weight_synchronizer.return_value = fake_eps
        # One device on one task_id -> one shard per host.
        sync._init_ffi_transport(is_d2h=True)
        ffi.start_weight_synchronizer.assert_called_once_with(
            sync.arrays,
            mesh,
            d2h=True,
            parallelism=sync._parallelism,
            listener_port=0,
            num_shards=1,
        )
      md = sync.work_unit_metadata()
      self.assertEqual(md.shards, ("10.0.0.1:8000",))
      self.assertEqual(md.control_plane_rpc_address, "10.128.0.1:9000")

  def test_ffi_rejects_incompatible_endpoints_api_version(self):
    with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
      mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
      sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
      sync.arrays = [jax.device_put(jnp.ones((2, 4), jnp.float32), sharding)]
      with mock.patch.object(
          raiden_synchronizer, "_raiden_ffi", autospec=True
      ) as ffi:
        ffi.ENDPOINTS_API_VERSION = None
        with self.assertRaisesRegex(
            RuntimeError,
            r"ENDPOINTS_API_VERSION=None.*scripts/install_raiden\.sh",
        ):
          sync._init_ffi_transport(is_d2h=True)

  def test_ffi_endpoints_api_version_and_multihost_contract(self):
    ffi_mod = raiden_synchronizer._get_raiden_ffi()
    self.assertIsNotNone(ffi_mod)
    self.assertEqual(ffi_mod.ENDPOINTS_API_VERSION, 1)

    def _ip_words(ip: str) -> list[int]:
      packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
      return list(struct.unpack("<4i", packed))

    # 8 devices across 2 hosts (4 shards/host) on a 7-axis mesh matching
    # tpu-inference's rollout mesh rank, with 2D and 1D weights (rank < mesh
    # rank, regression-testing b/557061810 through the real shard_map in
    # init_weight_synchronizer and init_weight_synchronizer_and_d2h).
    axis_names = (
        "data",
        "attn_dp",
        "attn_dp_expert",
        "expert",
        "model",
        "dcp",
        "pcp",
    )
    devices = np.array(jax.devices()[:8]).reshape(2, 1, 1, 1, 4, 1, 1)
    mesh = jax.sharding.Mesh(devices, axis_names)
    w0 = jax.device_put(
        jnp.ones((4, 8), jnp.bfloat16),
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("data", "model")
        ),
    )
    w1 = jax.device_put(
        jnp.ones((8,), jnp.bfloat16),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("model")),
    )
    state = {"w0": w0, "w1": w1}

    rows = []
    for host in range(2):
      for slot in range(4):
        data_ip = f"10.0.{host}.{2 if slot < 2 else 4}"
        ctrl_ip = f"10.128.{host}.5"
        m = host * 4 + slot
        rows.append(
            _ip_words(data_ip) + [8000 + m, 39000 + host] + _ip_words(ctrl_ip)
        )
    ws_rows = jnp.asarray(rows, dtype=jnp.int32)  # shape (8, 10)

    ffi_calls = []
    # Packed shard descriptor from weight_synchronizer_ffi._prepare_shard_info:
    # [shard_idx, local_slot, host_idx, global_mesh_idx, numa_0..numa_{n-1}].
    num_shards_per_host = 4
    descriptor_width = 4 + num_shards_per_host
    global_mesh_idx_col = 3

    def _fake_ffi_call(target_name, result_type, **_):
      def _call(*args, **kwargs):
        ffi_calls.append((target_name, kwargs))
        if isinstance(result_type, tuple):
          return tuple(
              jnp.full(t.shape, 7.0, dtype=t.dtype) for t in result_type
          )
        s_idx = next(
            a
            for a in args
            if a.dtype == jnp.int32 and a.shape[-1] == descriptor_width
        )
        global_mesh_idx = jnp.reshape(s_idx, (-1,))[global_mesh_idx_col]
        return ws_rows[global_mesh_idx].reshape(result_type.shape)

      return _call

    expected_shards = (
        "10.0.0.2:8000",
        "10.0.0.2:8001",
        "10.0.0.4:8002",
        "10.0.0.4:8003",
        "10.0.1.2:8004",
        "10.0.1.2:8005",
        "10.0.1.4:8006",
        "10.0.1.4:8007",
    )
    expected_control = "10.128.0.5:39000,10.128.1.5:39001"

    with (
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}),
        mock.patch.object(
            raiden_synchronizer, "_devices_per_host", return_value=4
        ),
        mock.patch.object(
            ffi_mod.compute_on,
            "compute_on",
            side_effect=lambda *a, **kw: (lambda f: f),
        ),
        mock.patch.object(jax.ffi, "ffi_call", side_effect=_fake_ffi_call),
    ):
      # 1. Source (trainer): bind() defers FFI init until d2h(), which traces
      # start_weight_synchronizer -> init_weight_synchronizer_and_d2h's real
      # shard_map over the 7-axis mesh.
      trainer = raiden_synchronizer.RaidenSynchronizer("trainer", parallelism=6)
      trainer.bind(state)
      self.assertEmpty(ffi_calls)
      trainer.d2h()
      trainer_md = trainer.work_unit_metadata()
      self.assertEqual(trainer_md.shards, expected_shards)
      self.assertEqual(trainer_md.control_plane_rpc_address, expected_control)
      self.assertEqual(trainer_md.mesh_shape, (2, 1, 1, 1, 4, 1, 1))
      self.assertEqual(trainer_md.mesh_axes, axis_names)

      # 2. Destination (rollout): auto_h2d=True runs FFI init at bind() via
      # start_weight_synchronizer -> init_weight_synchronizer's real shard_map
      # over the 7-axis mesh, and h2d() traces multi_h2d's real shard_map.
      rollout = raiden_synchronizer.RaidenSynchronizer(
          "rollout", auto_h2d=True, parallelism=6
      )
      rollout.bind(state)
      rollout_md = rollout.work_unit_metadata()
      self.assertEqual(rollout_md.shards, expected_shards)
      self.assertEqual(rollout_md.control_plane_rpc_address, expected_control)
      rollout.h2d()
      for arr in rollout.arrays:
        np.testing.assert_array_equal(np.asarray(arr), 7.0)

    self.assertEqual(
        [name for name, _ in ffi_calls],
        [
            "init_weight_synchronizer_and_d2h",
            "init_weight_synchronizer",
            "ws_multi_h2d",
        ],
    )
    for _, kwargs in ffi_calls[:2]:
      self.assertEqual(int(kwargs["parallelism"]), 6)
      self.assertEqual(int(kwargs["num_layers"]), 2)
      self.assertEqual(int(kwargs["listener_port"]), 0)
      self.assertEqual(int(kwargs["num_shards"]), 4)

  def test_devices_per_host_pathways_logical_task(self):
    class FakePathwaysDevice:

      def __init__(self, logical_task, slice_id=0):
        self.slice_index = slice_id
        self.process_index = 0
        self._logical_task = logical_task
        self._slice_id = slice_id

      def __repr__(self):
        return (
            "device(0,TPU,coords=[0,0,0],logical_task="
            f"{self._logical_task},slice={self._slice_id})"
        )

    with mock.patch.object(
        raiden_synchronizer.mesh.topology,
        "is_pathways_backend_used",
        return_value=True,
    ):
      # TPU v4/v5p: 4 devices per host across 2 hosts
      v5p_devices = [FakePathwaysDevice(t) for t in (0, 0, 0, 0, 1, 1, 1, 1)]
      self.assertEqual(raiden_synchronizer._devices_per_host(v5p_devices), 4)

      # TPU v7x: 8 devices per host across 2 hosts
      v7x_devices = [FakePathwaysDevice(t) for t in [0] * 8 + [1] * 8]
      self.assertEqual(raiden_synchronizer._devices_per_host(v7x_devices), 8)

  def test_derive_ffi_host_slots_groups_interleaved_pathways_hosts(self):
    class FakePathwaysDevice:

      def __init__(self, dev_id, logical_task, slice_id=0):
        self.id = dev_id
        self.slice_index = slice_id
        self.process_index = 0
        self._logical_task = logical_task
        self._slice_id = slice_id

      def __repr__(self):
        return (
            f"device({self.id},TPU,coords=[0,0,0],logical_task="
            f"{self._logical_task},slice={self._slice_id})"
        )

    # Interleaved 2-host mesh (4 shards/host): [H0, H1, H0, H1, H0, H1, H0, H1]
    interleaved = np.array(
        [FakePathwaysDevice(i, i % 2) for i in range(8)], dtype=object
    ).reshape(4, 2)
    with mock.patch.object(
        raiden_synchronizer.mesh.topology,
        "is_pathways_backend_used",
        return_value=True,
    ):
      host_indices, local_slots = raiden_synchronizer._derive_ffi_host_slots(
          interleaved, 4
      )
    np.testing.assert_array_equal(
        host_indices, np.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        local_slots, np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int32)
    )

  def test_derive_ffi_host_slots_fallback_chunking_and_validation(self):
    dev_arr = np.array([object() for _ in range(8)], dtype=object).reshape(4, 2)
    with mock.patch.object(
        raiden_synchronizer.mesh, "device_host_key", return_value=None
    ):
      with self.assertLogs(level="WARNING") as cm:
        hi, ls = raiden_synchronizer._derive_ffi_host_slots(dev_arr, 4)
      self.assertTrue(
          any("falling back to contiguous" in msg for msg in cm.output)
      )
      np.testing.assert_array_equal(
          hi, np.array([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=np.int32)
      )
      np.testing.assert_array_equal(
          ls, np.array([[0, 1], [2, 3], [0, 1], [2, 3]], dtype=np.int32)
      )

    # Ragged 4+2 mesh with num_shards=2 chunks host 0 into two 2-device
    # submanagers while keeping host 1 in its own 2-device submanager.
    ragged_arr = np.array([object() for _ in range(6)], dtype=object).reshape(
        3, 2
    )
    ragged_keys = {
        dev: (0, 0 if idx < 4 else 1)
        for idx, dev in enumerate(ragged_arr.flat)
    }
    with mock.patch.object(
        raiden_synchronizer.mesh,
        "device_host_key",
        side_effect=lambda d: ragged_keys[d],
    ):
      r_hi, r_ls = raiden_synchronizer._derive_ffi_host_slots(ragged_arr, 2)
    np.testing.assert_array_equal(
        r_hi, np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        r_ls, np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int32)
    )

    with self.assertRaisesRegex(ValueError, "num_shards must be positive"):
      raiden_synchronizer._derive_ffi_host_slots(dev_arr, 0)

    with self.assertRaisesRegex(ValueError, "not a multiple of num_shards"):
      raiden_synchronizer._derive_ffi_host_slots(dev_arr, 3)

    unbalanced_keys = {
        dev: (0, 0 if idx < 5 else 1) for idx, dev in enumerate(dev_arr.flat)
    }
    with mock.patch.object(
        raiden_synchronizer.mesh,
        "device_host_key",
        side_effect=lambda d: unbalanced_keys[d],
    ):
      with self.assertRaisesRegex(
          ValueError, "expected num_shards=4"
      ):
        raiden_synchronizer._derive_ffi_host_slots(dev_arr, 4)

  def test_patch_ffi_host_slots_descriptor_columns_and_restore(self):
    ffi_mod = raiden_synchronizer._get_raiden_ffi()
    self.assertIsNotNone(ffi_mod)

    devices = np.array(jax.devices()[:8]).reshape(4, 2)
    mesh = jax.sharding.Mesh(devices, ("fsdp", "context"))
    hi = np.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.int32)
    ls = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int32)

    orig_derive = ffi_mod._derive_host_slots
    orig_prepare = ffi_mod._prepare_shard_info
    with raiden_synchronizer._patch_ffi_host_slots(ffi_mod, hi, ls):
      desc_arr = ffi_mod._prepare_shard_info(
          ffi_mod._default_shard_idx(mesh), mesh, 4
      )
      prepacked_arr = ffi_mod._prepare_shard_info(desc_arr, mesh, 4)
    self.assertIs(ffi_mod._derive_host_slots, orig_derive)
    self.assertIs(ffi_mod._prepare_shard_info, orig_prepare)

    self.assertTrue(
        desc_arr.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec("fsdp", "context", None)
            ),
            desc_arr.ndim,
        )
    )
    self.assertEqual(desc_arr.dtype, jnp.int32)
    desc = np.asarray(desc_arr)
    self.assertEqual(desc.shape, (4, 2, 8))
    np.testing.assert_array_equal(
        desc[..., 0], np.arange(8, dtype=np.int32).reshape(4, 2)
    )
    np.testing.assert_array_equal(desc[..., 1], ls)
    np.testing.assert_array_equal(desc[..., 2], hi)
    np.testing.assert_array_equal(desc[..., 3], hi * 4 + ls)
    np.testing.assert_array_equal(np.asarray(prepacked_arr), desc)

    with self.assertRaisesRegex(RuntimeError, "boom"):
      with raiden_synchronizer._patch_ffi_host_slots(ffi_mod, hi, ls):
        raise RuntimeError("boom")
    self.assertIs(ffi_mod._derive_host_slots, orig_derive)
    self.assertIs(ffi_mod._prepare_shard_info, orig_prepare)

  def test_ffi_task_id_only_devices_contiguous_and_interleaved(self):
    ffi_mod = raiden_synchronizer._get_raiden_ffi()
    self.assertIsNotNone(ffi_mod)

    def _ip_words(ip: str) -> list[int]:
      packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
      return list(struct.unpack("<4i", packed))

    rows = []
    for host in range(2):
      for slot in range(4):
        hm_idx = host * 4 + slot
        rows.append(
            _ip_words(f"10.0.{host}.2")
            + [8000 + hm_idx, 39000 + host]
            + _ip_words(f"10.128.{host}.5")
        )
    ws_rows = jnp.asarray(rows, dtype=jnp.int32)

    def _fake_ffi_call(target_name, result_type, **_):
      del target_name

      def _call(*args, **_):
        s_idx = next(
            a for a in args if a.dtype == jnp.int32 and a.shape[-1] == 8
        )
        global_mesh_idx = jnp.reshape(s_idx, (-1,))[3]
        return ws_rows[global_mesh_idx].reshape(result_type.shape)

      return _call

    devices = np.array(jax.devices()[:8]).reshape(4, 2)
    mesh = jax.sharding.Mesh(devices, ("fsdp", "context"))
    w = jax.device_put(
        jnp.ones((8, 4), jnp.bfloat16),
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("fsdp", "context")
        ),
    )

    # 1. Direct helper verification on task_id-bearing device objects, both
    # when device_host_key is None and when single-controller Pathways devices
    # report a single process_index (0) across multiple task_ids (0, 1).
    fake_contig = np.array(
        [
            types.SimpleNamespace(id=idx, task_id=(0 if idx < 4 else 1))
            for idx in range(8)
        ],
        dtype=object,
    ).reshape(4, 2)
    fake_interleaved = np.array(
        [
            types.SimpleNamespace(id=idx, task_id=(idx % 2))
            for idx in range(8)
        ],
        dtype=object,
    ).reshape(4, 2)
    for host_key_return in (None, 0):
      with mock.patch.object(
          raiden_synchronizer.mesh,
          "device_host_key",
          return_value=host_key_return,
      ):
        self.assertEqual(
            raiden_synchronizer._resolve_device_host_keys(
                list(fake_contig.flat)
            ),
            [0, 0, 0, 0, 1, 1, 1, 1],
        )
        self.assertEqual(
            raiden_synchronizer._devices_per_host(list(fake_contig.flat)), 4
        )
        contig_hosts, contig_slots = (
            raiden_synchronizer._derive_ffi_host_slots(fake_contig, 4)
        )
        np.testing.assert_array_equal(
            contig_hosts,
            np.array([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            contig_slots,
            np.array([[0, 1], [2, 3], [0, 1], [2, 3]], dtype=np.int32),
        )

        self.assertEqual(
            raiden_synchronizer._resolve_device_host_keys(
                list(fake_interleaved.flat)
            ),
            [0, 1, 0, 1, 0, 1, 0, 1],
        )
        self.assertEqual(
            raiden_synchronizer._devices_per_host(list(fake_interleaved.flat)),
            4,
        )
        interleaved_hosts, interleaved_slots = (
            raiden_synchronizer._derive_ffi_host_slots(fake_interleaved, 4)
        )
        np.testing.assert_array_equal(
            interleaved_hosts,
            np.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            interleaved_slots,
            np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int32),
        )

    # 2. End-to-end RaidenSynchronizer bind/d2h with contiguous task keys
    # (0,0,0,0,1,1,1,1): takes the unpatched path without raising.
    contiguous_tasks = {
        dev: (0 if idx < 4 else 1) for idx, dev in enumerate(devices.flat)
    }
    with (
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}),
        mock.patch.object(
            raiden_synchronizer,
            "_resolve_device_host_keys",
            side_effect=lambda devs: [contiguous_tasks[d] for d in devs],
        ),
        mock.patch.object(
            raiden_synchronizer,
            "_patch_ffi_host_slots",
            wraps=raiden_synchronizer._patch_ffi_host_slots,
        ) as patch_spy,
        mock.patch.object(
            ffi_mod.compute_on,
            "compute_on",
            side_effect=lambda *a, **kw: (lambda f: f),
        ),
        mock.patch.object(jax.ffi, "ffi_call", side_effect=_fake_ffi_call),
    ):
      sync_contig = raiden_synchronizer.RaidenSynchronizer("trainer")
      sync_contig.bind({"w": w})
      sync_contig.d2h()
      patch_spy.assert_not_called()
      self.assertIsNone(sync_contig._ffi_devices)
      self.assertEqual(
          sync_contig.work_unit_metadata().variables[0].global_shard_indices,
          tuple(range(8)),
      )

    # 3. End-to-end RaidenSynchronizer bind/d2h with interleaved task keys
    # (0,1,0,1,0,1,0,1): groups by host key via the patched path.
    interleaved_tasks = {
        dev: (idx % 2) for idx, dev in enumerate(devices.flat)
    }
    with (
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}),
        mock.patch.object(
            raiden_synchronizer,
            "_resolve_device_host_keys",
            side_effect=lambda devs: [interleaved_tasks[d] for d in devs],
        ),
        mock.patch.object(
            raiden_synchronizer,
            "_patch_ffi_host_slots",
            wraps=raiden_synchronizer._patch_ffi_host_slots,
        ) as patch_spy,
        mock.patch.object(
            ffi_mod.compute_on,
            "compute_on",
            side_effect=lambda *a, **kw: (lambda f: f),
        ),
        mock.patch.object(jax.ffi, "ffi_call", side_effect=_fake_ffi_call),
    ):
      sync_interleaved = raiden_synchronizer.RaidenSynchronizer("trainer")
      sync_interleaved.bind({"w": w})
      sync_interleaved.d2h()
      patch_spy.assert_called_once()
      self.assertEqual(
          sync_interleaved.work_unit_metadata()
          .variables[0]
          .global_shard_indices,
          (0, 2, 4, 6, 1, 3, 5, 7),
      )

  def test_ffi_non_contiguous_mesh_orders_shards_and_global_indices_by_host(
      self,
  ):
    ffi_mod = raiden_synchronizer._get_raiden_ffi()
    self.assertIsNotNone(ffi_mod)

    def _ip_words(ip: str) -> list[int]:
      packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
      return list(struct.unpack("<4i", packed))

    # 8 devices reshaped to (4, 2) where flat order interleaves hosts 0 and 1:
    # flat_idx 0,2,4,6 belong to host 0; flat_idx 1,3,5,7 belong to host 1.
    devices = np.array(jax.devices()[:8]).reshape(4, 2)
    mesh = jax.sharding.Mesh(devices, ("fsdp", "context"))
    w = jax.device_put(
        jnp.ones((8, 4), jnp.bfloat16),
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("fsdp", "context")
        ),
    )
    host_for_dev = {
        dev: (flat_idx % 2) for flat_idx, dev in enumerate(devices.flat)
    }

    # Indexed by host-major global_mesh_idx = host_idx * 4 + local_slot.
    rows = []
    for host in range(2):
      for slot in range(4):
        data_ip = f"10.0.{host}.2"
        ctrl_ip = f"10.128.{host}.5"
        hm_idx = host * 4 + slot
        rows.append(
            _ip_words(data_ip)
            + [8000 + hm_idx, 39000 + host]
            + _ip_words(ctrl_ip)
        )
    ws_rows = jnp.asarray(rows, dtype=jnp.int32)

    descriptor_width = 4 + 4

    def _fake_ffi_call(target_name, result_type, **_):
      del target_name

      def _call(*args, **_):
        s_idx = next(
            a
            for a in args
            if a.dtype == jnp.int32 and a.shape[-1] == descriptor_width
        )
        vec = jnp.reshape(s_idx, (-1,))
        global_mesh_idx = vec[3]
        return ws_rows[global_mesh_idx].reshape(result_type.shape)

      return _call

    with (
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}),
        mock.patch.object(
            raiden_synchronizer, "_devices_per_host", return_value=4
        ),
        mock.patch.object(
            raiden_synchronizer.mesh,
            "device_host_key",
            side_effect=lambda d: (0, host_for_dev[d]),
        ),
        mock.patch.object(
            ffi_mod.compute_on,
            "compute_on",
            side_effect=lambda *a, **kw: (lambda f: f),
        ),
        mock.patch.object(jax.ffi, "ffi_call", side_effect=_fake_ffi_call),
    ):
      trainer = raiden_synchronizer.RaidenSynchronizer("trainer")
      trainer.bind({"w": w})
      trainer.d2h()
      md = trainer.work_unit_metadata()

    # Host 0 owns flat mesh indices (0, 2, 4, 6); Host 1 owns (1, 3, 5, 7).
    self.assertEqual(
        md.shards,
        (
            "10.0.0.2:8000",
            "10.0.0.2:8001",
            "10.0.0.2:8002",
            "10.0.0.2:8003",
            "10.0.1.2:8004",
            "10.0.1.2:8005",
            "10.0.1.2:8006",
            "10.0.1.2:8007",
        ),
    )
    self.assertEqual(
        md.control_plane_rpc_address, "10.128.0.5:39000,10.128.1.5:39001"
    )
    self.assertEqual(
        md.variables[0].global_shard_indices, (0, 2, 4, 6, 1, 3, 5, 7)
    )

  def test_metadata_transport_mode_follows_platform(self):
    fake_wheel = mock.MagicMock()
    with mock.patch.object(
        raiden_synchronizer, "_get_raiden_ffi", return_value=fake_wheel
    ):
      # Pathways is FFI, everything else is the native TCP transport.
      with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
        meta_ffi = raiden_synchronizer.RaidenSynchronizer(
            "trainer"
        ).work_unit_metadata()
      self.assertEqual(meta_ffi.transport_mode, "ffi")
      self.assertTrue(meta_ffi.use_ffi)

      with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "cpu"}):
        meta_tcp = raiden_synchronizer.RaidenSynchronizer(
            "trainer"
        ).work_unit_metadata()
      self.assertEqual(meta_tcp.transport_mode, "tcp")
      self.assertFalse(meta_tcp.use_ffi)

  def test_work_unit_metadata_non_empty_shards(self):
    fake_wheel = mock.MagicMock()
    with mock.patch.object(
        raiden_synchronizer, "_get_raiden_ffi", return_value=fake_wheel
    ):
      # Proxy: shards come from the FFI endpoints gathered in d2h().
      with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}):
        sync_ffi = raiden_synchronizer.RaidenSynchronizer("trainer")
      sync_ffi._ips = ["10.0.0.1:8000"]
      sync_ffi._control_addr = "10.0.0.1:9000"
      meta_ffi = sync_ffi.work_unit_metadata()
      self.assertEqual(meta_ffi.shards, ("10.0.0.1:8000",))
      self.assertEqual(meta_ffi.control_plane_rpc_address, "10.0.0.1:9000")

      # Non-proxy: shards come from the native synchronizer's ports.
      with mock.patch.dict("os.environ", {"JAX_PLATFORMS": "cpu"}):
        sync_tcp = raiden_synchronizer.RaidenSynchronizer("trainer")
      sync_tcp._sync = mock.MagicMock()
      sync_tcp._sync.local_port = 8001
      sync_tcp._sync.listener_port = 9001
      sync_tcp._sync.num_shards = 1
      meta_tcp = sync_tcp.work_unit_metadata()
      self.assertEqual(meta_tcp.shards, (f"{sync_tcp.ip}:8001",))
      self.assertEqual(
          meta_tcp.control_plane_rpc_address, f"{sync_tcp.ip}:9001"
      )

  def test_apply_to_runner_success(self):
    sync = raiden_synchronizer.RaidenSynchronizer("rollout")
    sync.names = [
        "['layers_0']['mlp']['down_proj']['weight']",
        "['embed_tokens']['weight']",
    ]
    arr1 = np.ones((4, 4), dtype=np.float32)
    arr2 = np.ones((8, 4), dtype=np.float32)
    sync.arrays = [arr1, arr2]

    class _Runner:

      def __init__(self, state):
        self.state = state
        self.state_leaves = tuple(jax.tree_util.tree_leaves(state))

    runner_state = {
        "model": {
            "layers": [{
                "mlp": {
                    "down_proj": {"weight": np.zeros((4, 4), dtype=np.float32)}
                }
            }],
            "embed_tokens": {"weight": np.zeros((8, 4), dtype=np.float32)},
        }
    }
    runner = _Runner(runner_state)
    sync.apply_to_runner(runner)
    self.assertIs(
        runner.state["model"]["layers"][0]["mlp"]["down_proj"]["weight"], arr1
    )
    self.assertIs(runner.state["model"]["embed_tokens"]["weight"], arr2)

  def test_apply_to_runner_shape_mismatch_raises(self):
    sync = raiden_synchronizer.RaidenSynchronizer("rollout")
    sync.names = ["w1"]
    sync.arrays = [np.ones((4, 4), dtype=np.float32)]

    class _Runner:

      def __init__(self, state):
        self.state = state
        self.state_leaves = tuple(jax.tree_util.tree_leaves(state))

    runner = _Runner({"w1": np.zeros((2, 2), dtype=np.float32)})
    with self.assertRaisesRegex(ValueError, "Shape mismatch"):
      sync.apply_to_runner(runner)

  def test_apply_to_runner_unmatched_raises(self):
    sync = raiden_synchronizer.RaidenSynchronizer("rollout")
    sync.names = ["w1", "w2"]
    sync.arrays = [
        np.ones((2,), dtype=np.float32),
        np.ones((2,), dtype=np.float32),
    ]

    class _Runner:

      def __init__(self, state):
        self.state = state
        self.state_leaves = tuple(jax.tree_util.tree_leaves(state))

    runner = _Runner({"w1": np.zeros((2,), dtype=np.float32)})
    with self.assertRaisesRegex(
        RuntimeError, "Not all synchronizer arrays were matched"
    ):
      sync.apply_to_runner(runner)

  def test_apply_to_runner_keeps_legacy_out_of_place_contract(self):
    """Raiden rebuilds `state` and keeps `state_leaves` a tuple, never mutates."""
    sync = raiden_synchronizer.RaidenSynchronizer("rollout")
    new_w = np.ones((2,), dtype=np.float16)
    sync.names = ["w1"]
    sync.arrays = [new_w]

    class _Runner:

      def __init__(self, state):
        self.state = state
        self.state_leaves = tuple(jax.tree_util.tree_leaves(state))

    old_w = np.zeros((2,), dtype=np.float32)
    original_state = {"w1": old_w}
    runner = _Runner(original_state)
    # A dtype difference is not rejected on the Raiden path.
    sync.apply_to_runner(runner)

    self.assertIsNot(runner.state, original_state)
    self.assertIs(original_state["w1"], old_w)
    self.assertIs(runner.state["w1"], new_w)
    self.assertIsInstance(runner.state_leaves, tuple)
    self.assertEqual(runner.state_leaves, (new_w,))

  def test_explicit_global_shard_indices_and_multi_numa_endpoints(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("data")
    )
    arr = jax.device_put(jnp.ones((2, 4), jnp.float32), sharding)
    sync = raiden_synchronizer.RaidenSynchronizer("rollout", {"w": arr})
    ws = self.ws_lib.instances[0]
    self.assertEqual(ws.kwargs["global_shard_indices"], [0])
    md = sync.work_unit_metadata()
    self.assertEqual(md.variables[0].global_shard_indices, (0,))

    # Simulate Host 1 with 4 local shards (global indices [4, 5, 6, 7])
    # and 2 NUMA NICs.
    sync._global_shard_indices = [4, 5, 6, 7]
    ws.num_shards = 4
    ws.get_local_endpoints = lambda: [
        {"endpoint": "10.0.1.1:40001", "shards": [4, 5]},
        {"endpoint": "10.0.1.2:40002", "shards": [6, 7]},
    ]
    md_host1 = sync.work_unit_metadata()
    self.assertEqual(
        md_host1.shards,
        (
            "10.0.1.1:40001",
            "10.0.1.1:40001",
            "10.0.1.2:40002",
            "10.0.1.2:40002",
        ),
    )

  def test_multi_host_interleaved_torus_uses_host_major_cpp_indices(self):
    # 2x4 TPU torus layout where Host 0 owns flat mesh positions [0, 1, 4, 5]
    # and Host 1 owns [2, 3, 6, 7]. Native WeightSynchronizer must receive
    # host-major global_shard_indices ([0, 1, 2, 3] and [4, 5, 6, 7]) to match
    # controller-dispatched schedule keys, while TensorMetadata preserves the
    # logical interleaved slice indices for ReshardPlanner.
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:8]).reshape(2, 4), ("fsdp", "tp")
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("fsdp", "tp")
    )
    full_arr = jax.device_put(jnp.ones((16, 16), jnp.float32), sharding)
    all_shards = list(full_arr.addressable_shards)

    class _LocalHostArray:

      def __init__(self, owned_positions):
        self.addressable_shards = [all_shards[i] for i in owned_positions]
        self.sharding = full_arr.sharding
        self.shape = full_arr.shape
        self.dtype = full_arr.dtype
        self.ndim = full_arr.ndim

      def devices(self):
        return full_arr.devices()

      def block_until_ready(self):
        return self

    host_cases = (
        (0, (0, 1, 4, 5), [0, 1, 2, 3], ""),
        (1, (2, 3, 6, 7), [4, 5, 6, 7], "1"),
    )
    for proc_idx, owned, expected_cpp_indices, expected_rep_id in host_cases:
      with (
          self.subTest(process_index=proc_idx),
          mock.patch.object(jax, "process_count", return_value=2),
          mock.patch.object(jax, "process_index", return_value=proc_idx),
      ):
        host_arr = _LocalHostArray(owned)
        sync = raiden_synchronizer.RaidenSynchronizer(
            "trainer", {"w": host_arr}, worker_index=proc_idx
        )
        ws = self.ws_lib.instances[-1]
        self.assertEqual(
            ws.kwargs["global_shard_indices"], expected_cpp_indices
        )
        ws.num_shards = 4
        ws.get_local_endpoints = lambda idx=expected_cpp_indices: [
            {"endpoint": "10.0.1.1:40001", "shards": idx[:2]},
            {"endpoint": "10.0.1.2:40002", "shards": idx[2:]},
        ]
        md = sync.work_unit_metadata()
        self.assertEqual(md.unit.job_replica_id, expected_rep_id)
        self.assertEqual(md.variables[0].global_shard_indices, owned)
        self.assertEqual(
            md.shards,
            (
                "10.0.1.1:40001",
                "10.0.1.1:40001",
                "10.0.1.2:40002",
                "10.0.1.2:40002",
            ),
        )

    # Single-host replicated rollout worker with worker_index > 0 keeps local
    # zero-based indices.
    single_mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("tp",))
    single_arr = jax.device_put(
        jnp.ones((4, 4), jnp.float32),
        jax.sharding.NamedSharding(
            single_mesh, jax.sharding.PartitionSpec("tp")
        ),
    )
    single_sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", {"w": single_arr}, worker_index=3
    )
    self.assertEqual(
        self.ws_lib.instances[-1].kwargs["global_shard_indices"], [0, 1]
    )
    self.assertEqual(single_sync.work_unit_metadata().unit.job_replica_id, "3")

    # Host-local mesh under jax.process_count() > 1 keeps local mesh indices
    # rather than shifting by jax.process_index() * len(shards).
    with (
        mock.patch.object(jax, "process_count", return_value=2),
        mock.patch.object(jax, "process_index", return_value=1),
    ):
      raiden_synchronizer.RaidenSynchronizer(
          "trainer", {"w": single_arr}, worker_index=1
      )
    self.assertEqual(
        self.ws_lib.instances[-1].kwargs["global_shard_indices"], [0, 1]
    )

    # Destination synchronizers are not stitched, so even on a multi-host mesh
    # they keep mesh-position indices instead of host-major indices.
    with (
        mock.patch.object(jax, "process_count", return_value=2),
        mock.patch.object(jax, "process_index", return_value=1),
    ):
      dst_arr = _LocalHostArray((2, 3, 6, 7))
      raiden_synchronizer.RaidenSynchronizer(
          "rollout",
          {"w": dst_arr},
          worker_index=1,
          is_destination=True,
      )
    self.assertEqual(
        self.ws_lib.instances[-1].kwargs["global_shard_indices"],
        [2, 3, 6, 7],
    )

  def test_empty_addressable_shards_passes_empty_global_shard_indices(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("tp",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("tp")
    )
    full_arr = jax.device_put(jnp.ones((4, 4), jnp.float32), sharding)

    class _EmptyHostArray:

      def __init__(self):
        self.addressable_shards = []
        self.sharding = full_arr.sharding
        self.shape = full_arr.shape
        self.dtype = full_arr.dtype
        self.ndim = full_arr.ndim

      def devices(self):
        return full_arr.devices()

      def block_until_ready(self):
        return self

    raiden_synchronizer.RaidenSynchronizer("trainer", {"w": _EmptyHostArray()})
    self.assertEqual(
        self.ws_lib.instances[-1].kwargs["global_shard_indices"], []
    )

  def test_routable_address_replaces_wildcard_and_loopback_hosts(self):
    for endpoint, expected in (
        (":40001", "10.0.0.9:40001"),
        ("0.0.0.0:40001", "10.0.0.9:40001"),
        ("127.0.0.1:40001", "10.0.0.9:40001"),
        ("10.0.1.1:40001", "10.0.1.1:40001"),
        ("[::1]:40001", "[::1]:40001"),
        ("", ""),
    ):
      with self.subTest(endpoint=endpoint):
        self.assertEqual(
            raiden_synchronizer._routable_address(endpoint, "10.0.0.9"),
            expected,
        )

  def test_shards_no_endpoint_reports_use_the_default_port(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._state(), bind_ip="1.2.3.4"
    )
    sync._global_shard_indices = [3, 7]
    ws = self.ws_lib.instances[0]
    ws.get_local_endpoints = lambda: [
        {"endpoint": "10.0.1.1:40001", "shards": [7]}
    ]
    self.assertEqual(
        sync.work_unit_metadata().shards, ("1.2.3.4:12345", "10.0.1.1:40001")
    )

  def test_d2h_accepts_sync_request_and_release_buffers_rebind_cycle(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._state())
    ws = self.ws_lib.instances[0]
    expected_count = len(sync.arrays)
    self.assertGreater(expected_count, 0)
    self.assertTrue(sync.bound)

    sync.d2h(sync_request={"round_id": 7})
    self.assertEqual(ws.d2h_calls, 1)

    released = sync.release_buffers()
    self.assertEqual(released, expected_count)
    self.assertEmpty(sync.names)
    self.assertEmpty(sync.arrays)
    self.assertIsNone(ws.bound_with)
    self.assertFalse(sync.bound)
    self.assertEqual(sync.release_buffers(), 0)

    with self.assertRaisesRegex(RuntimeError, "bind\\(\\) must run before d2h"):
      sync.d2h()

    # Legacy MaxText a2cf3bc8b cycle: release_buffers -> bind -> d2h.
    sync.bind(self._state())
    self.assertTrue(sync.bound)
    self.assertLen(ws.bound_with, expected_count)
    sync.d2h(sync_request={"round_id": 8})
    self.assertEqual(ws.d2h_calls, 2)

  def test_raiden_synchronizer_does_not_expose_legacy_factory(self):
    self.assertFalse(
        hasattr(raiden_synchronizer, "create_weight_synchronizer")
    )

  def test_raiden_synchronizer_round_lifecycle_hooks_are_no_ops(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._state())
    arrays = list(sync.arrays)
    sync.h2d(sync_request={"round_id": 1})
    sync.apply_to_sampler(None)
    sync.abort(sync_request={"round_id": 1})
    sync.close()
    self.assertTrue(sync.bound)
    self.assertEqual(sync.arrays, arrays)

  def test_release_drops_staged_arrays_and_keeps_the_transport(self):
    sync = raiden_synchronizer.RaidenSynchronizer("trainer", self._state())
    ws = self.ws_lib.instances[0]
    sync.d2h()
    sync.release(sync_request={"round_id": 1})
    self.assertFalse(sync.bound)
    self.assertEmpty(sync.arrays)
    self.assertEmpty(sync.names)

    sync.bind(self._state())
    sync.d2h()
    self.assertLen(self.ws_lib.instances, 1)
    self.assertLen(ws.bound_with, 2)
    self.assertEqual(ws.d2h_calls, 2)

  def test_ffi_release_drops_staged_arrays_and_reinits_next_round(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    started = []

    def _start(arrays, array_mesh, **kwargs):
      del array_mesh, kwargs
      # Keeps shapes only, so the staged arrays stay collectable.
      started.append([a.shape for a in arrays])
      return mock.Mock(
          hosts=(object(),),
          single_unit_registration=lambda: (["10.0.0.1:8000"], "10.0.0.1:9"),
      )

    ffi = types.SimpleNamespace(
        ENDPOINTS_API_VERSION=1, start_weight_synchronizer=_start
    )
    with mock.patch.object(
        raiden_synchronizer, "_use_ffi_transport", return_value=True
    ), mock.patch.object(raiden_synchronizer, "_raiden_ffi", ffi, create=True):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
      staged = jax.device_put(jnp.ones((2, 4), jnp.float32), sharding)
      sync.bind({"w": staged})
      sync.d2h()
      staged_ref = weakref.ref(staged)
      del staged

      sync.release(sync_request={"round_id": 1})

      self.assertFalse(sync.bound)
      self.assertIsNone(staged_ref())
      with self.assertRaisesRegex(RuntimeError, r"bind\(\) must run"):
        sync.d2h()
      sync.bind({"w": jax.device_put(jnp.ones((3, 4), jnp.float32), sharding)})
      sync.d2h()
    self.assertEqual(started, [[(2, 4)], [(3, 4)]])
    self.assertEqual(sync.work_unit_metadata().shards, ("10.0.0.1:8000",))

  def test_global_shard_indices_proxy_shards_use_mesh_devices(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("data",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("data")
    )
    proxy_shard = mock.Mock()
    proxy_shard.device.platform = "proxy"
    proxy_arr = mock.Mock(shape=(8, 2), addressable_shards=[proxy_shard])
    self.assertEqual(
        raiden_synchronizer._global_shard_indices(proxy_arr, sharding),
        (0, 1, 2, 3),
    )

  def test_global_shard_indices_raises_when_explicit_device_missing(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("data",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("data")
    )
    arr = jax.device_put(jnp.ones((4, 2), jnp.float32), sharding)
    other_dev = jax.devices()[3]
    with self.assertRaisesRegex(ValueError, "missing from array sharding"):
      raiden_synchronizer._global_shard_indices(
          arr, sharding, devices=[mesh.devices.flat[0], other_dev]
      )

  def test_bind_flat_vllm_dict_drops_inference_only_buffers(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._flat_vllm_state()
    )
    self.assertEqual(
        sync.names,
        [
            "['vllm_model.lm_head.weight']",
            "['vllm_model.model.embed_tokens.weight']",
            "['vllm_model.model.layers.0.cache_proj.weight']",
        ],
    )

  def test_resolve_device_host_keys_uses_logical_task_id(self):
    # Single-controller Pathways IFRT: every device reports `process_index` 0,
    # and only `logical_task_id` tells the hosts of a slice apart.
    fake_devices = [
        types.SimpleNamespace(
            id=idx,
            platform="tpu",
            process_index=0,
            slice_index=idx // 4,
            logical_task_id=(idx % 2),
        )
        for idx in range(8)
    ]
    with mock.patch.object(
        raiden_synchronizer.mesh,
        "device_host_key",
        return_value=(0, 0),
    ):
      self.assertEqual(
          raiden_synchronizer._resolve_device_host_keys(fake_devices),
          [(idx // 4, idx % 2) for idx in range(8)],
      )

  def test_work_unit_metadata_use_ffi_skips_addressable_shards(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("data",))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("data")
    )

    class _NoDisassembleArray:
      shape = (8, 2)
      ndim = 2
      dtype = np.dtype(np.float32)

      def __init__(self, arr_sharding):
        self.sharding = arr_sharding

      @property
      def addressable_shards(self):
        raise AssertionError(
            "addressable_shards must not be accessed when use_ffi=True"
        )

    with mock.patch.dict(
        "os.environ", {"RAIDEN_USE_FFI": "1"}, clear=True
    ):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    sync.names = ["w"]
    sync.arrays = [_NoDisassembleArray(sharding)]
    sync._ips = [f"10.0.0.1:{5000 + i}" for i in range(4)]
    sync._control_addr = "10.0.0.1:6000"
    meta = sync.work_unit_metadata()
    self.assertEqual(meta.variables[0].global_shard_indices, (0, 1, 2, 3))
    self.assertIs(meta.auto_h2d, False)

  def test_auto_h2d_and_is_destination_validation(self):
    for bad in (1, 0, "false", None):
      with self.subTest(auto_h2d=bad):
        with self.assertRaisesRegex(TypeError, "auto_h2d must be a bool"):
          raiden_synchronizer.RaidenSynchronizer("rollout", auto_h2d=bad)
    for bad in (1, 0, "true"):
      with self.subTest(is_destination=bad):
        with self.assertRaisesRegex(
            TypeError, "is_destination must be a bool or None"
        ):
          raiden_synchronizer.RaidenSynchronizer("rollout", is_destination=bad)

  def test_work_unit_metadata_reports_auto_h2d_for_tcp_and_ffi(self):
    sync_auto = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._state(), auto_h2d=True
    )
    self.assertIs(sync_auto.work_unit_metadata().auto_h2d, True)

    sync_deferred = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._state(), auto_h2d=False, is_destination=True
    )
    self.assertIs(sync_deferred.work_unit_metadata().auto_h2d, False)

    fake_wheel = mock.MagicMock()
    with (
        mock.patch.object(
            raiden_synchronizer, "_get_raiden_ffi", return_value=fake_wheel
        ),
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}),
    ):
      sync_ffi = raiden_synchronizer.RaidenSynchronizer(
          "rollout", auto_h2d=True
      )
    self.assertIs(sync_ffi.work_unit_metadata().auto_h2d, False)

  def test_deferred_h2d_waits_for_uuid_before_h2d_and_validates_uuid(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._state(), auto_h2d=False, is_destination=True
    )
    ws = self.ws_lib.instances[0]
    self.assertIs(ws.kwargs["auto_h2d"], False)

    sync.h2d(uuid=7)
    self.assertEqual(ws.call_order, [("wait", 7), ("h2d", None)])

    with self.assertRaisesRegex(
        ValueError, "requires a positive transfer uuid"
    ):
      sync.h2d()
    for bad_uuid in (0, -1, True, "7"):
      with self.subTest(bad_uuid=bad_uuid):
        with self.assertRaisesRegex(ValueError, "positive int"):
          sync.h2d(uuid=bad_uuid)

    sync_auto = raiden_synchronizer.RaidenSynchronizer(
        "rollout", self._state(), auto_h2d=True
    )
    ws_auto = self.ws_lib.instances[1]
    sync_auto.h2d()
    self.assertEqual(ws_auto.call_order, [("h2d", None)])
    sync_auto.h2d(uuid=11)
    self.assertEqual(
        ws_auto.call_order, [("h2d", None), ("wait", 11), ("h2d", None)]
    )

    # Validation still fails fast even when native _sync is unavailable.
    sync._sync = None
    with self.assertRaisesRegex(
        ValueError, "requires a positive transfer uuid"
    ):
      sync.h2d()
    with self.assertRaisesRegex(ValueError, "positive int"):
      sync.h2d(uuid=0)

    # Invalid uuid is also rejected before dispatching on the FFI/proxy path.
    with (
        mock.patch.object(
            raiden_synchronizer,
            "_get_raiden_ffi",
            return_value=mock.MagicMock(),
        ),
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}),
    ):
      sync_ffi = raiden_synchronizer.RaidenSynchronizer(
          "rollout", auto_h2d=False, is_destination=True
      )
      with mock.patch.object(sync_ffi, "_init_ffi_transport"):
        sync_ffi.bind(self._state())
      with self.assertRaisesRegex(ValueError, "positive int"):
        sync_ffi.h2d(uuid=0)

  def test_ffi_destination_binds_with_is_destination_when_auto_h2d_false(self):
    fake_wheel = mock.MagicMock()
    with (
        mock.patch.object(
            raiden_synchronizer, "_get_raiden_ffi", return_value=fake_wheel
        ),
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"}),
    ):
      dst = raiden_synchronizer.RaidenSynchronizer(
          "rollout", auto_h2d=False, is_destination=True
      )
      src = raiden_synchronizer.RaidenSynchronizer(
          "trainer", auto_h2d=False, is_destination=False
      )
      with mock.patch.object(dst, "_init_ffi_transport") as mock_dst_init:
        dst.bind(self._state())
      mock_dst_init.assert_called_once_with(is_d2h=False)

      with mock.patch.object(src, "_init_ffi_transport") as mock_src_init:
        src.bind(self._state())
      mock_src_init.assert_not_called()

  def test_h2d_mutates_in_place_is_true(self):
    self.assertIs(
        raiden_synchronizer.RaidenSynchronizer.h2d_mutates_in_place, True
    )


class MakePatchCapacityFnTest(parameterized.TestCase):
  """Tests JAX-native `make_patch_capacity_fn` selection and validation."""

  def setUp(self):
    super().setUp()
    self.mesh_2 = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("x",))
    self.sharded = jax.sharding.NamedSharding(
        self.mesh_2, jax.sharding.PartitionSpec("x", None)
    )
    self.replicated = jax.sharding.NamedSharding(
        self.mesh_2, jax.sharding.PartitionSpec()
    )

  def _arr(self, shape, dtype, sharding=None):
    return jax.device_put(
        jnp.zeros(shape, dtype=dtype), sharding or self.sharded
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="fp8_e4m3fn",
          dtype=jnp.float8_e4m3fn,
          expected=4,
      ),
      dict(
          testcase_name="fp8_e5m2",
          dtype=jnp.float8_e5m2,
          expected=4,
      ),
      dict(
          testcase_name="fp8_e4m3fnuz",
          dtype=jnp.float8_e4m3fnuz,
          expected=4,
      ),
      dict(
          testcase_name="int8",
          dtype=jnp.int8,
          expected=4,
      ),
      dict(
          testcase_name="bool_rejected",
          dtype=jnp.bool_,
          expected=0,
      ),
      dict(
          testcase_name="float4_e2m1fn_sub_byte_rejected",
          dtype=jnp.float4_e2m1fn,
          expected=0,
      ),
      dict(
          testcase_name="int4_sub_byte_rejected",
          dtype=jnp.int4,
          expected=0,
      ),
      dict(
          testcase_name="uint4_sub_byte_rejected",
          dtype=jnp.uint4,
          expected=0,
      ),
      dict(
          testcase_name="int2_sub_byte_rejected",
          dtype=jnp.int2,
          expected=0,
      ),
      dict(
          testcase_name="uint2_sub_byte_rejected",
          dtype=jnp.uint2,
          expected=0,
      ),
      dict(
          testcase_name="bfloat16_disabled_by_default",
          dtype=jnp.bfloat16,
          expected=0,
      ),
      dict(
          testcase_name="float32_rejected",
          dtype=jnp.float32,
          expected=0,
      ),
      dict(
          testcase_name="float0_rejected",
          dtype=jax.dtypes.float0,
          expected=0,
      ),
  )
  def test_dtype_selection_and_sub_byte_rejection(self, dtype, expected):
    fn = raiden_synchronizer.make_patch_capacity_fn(
        capacity_fraction=0.25, min_tensor_bytes=16
    )
    # (8, 4) sharded over 2 devices -> shard (4, 4) = 16 elems, 25% = 4.
    self.assertEqual(fn("w", self._arr((8, 4), dtype)), expected)

  def test_respects_min_tensor_bytes_and_bf16_settings(self):
    fn = raiden_synchronizer.make_patch_capacity_fn(
        capacity_fraction=0.1,
        min_tensor_bytes=32,
        bf16_capacity_fraction=0.25,
        bf16_min_tensor_bytes=64,
    )
    # 8-bit: (4, 4) = 16 B < 32 B -> 0; (8, 4) = 32 B >= 32 B -> ceil(1.6) = 2.
    self.assertEqual(fn("small_fp8", self._arr((4, 4), jnp.float8_e4m3fn)), 0)
    self.assertEqual(fn("big_fp8", self._arr((8, 4), jnp.float8_e4m3fn)), 2)
    # 16-bit floating: (4, 4) = 32 B < 64 B -> 0; (8, 4) = 64 B -> 16*0.25 = 4.
    self.assertEqual(fn("small_bf16", self._arr((4, 4), jnp.bfloat16)), 0)
    self.assertEqual(fn("big_bf16", self._arr((8, 4), jnp.bfloat16)), 4)
    self.assertEqual(fn("big_fp16", self._arr((8, 4), jnp.float16)), 4)
    # 16-bit integer stays dense even when bf16_capacity_fraction > 0.
    self.assertEqual(fn("big_int16", self._arr((8, 4), jnp.int16)), 0)

  def test_indivisible_sharding_and_empty_shape_return_zero(self):
    fn = raiden_synchronizer.make_patch_capacity_fn(
        capacity_fraction=0.5, min_tensor_bytes=0
    )
    # Shape (5, 4) on 2-device NamedSharding triggers JAX's IndivisibleError
    # (a ValueError) inside `shard_shape()`.
    indivisible = jax.ShapeDtypeStruct(
        (5, 4), jnp.float8_e4m3fn, sharding=self.sharded
    )
    self.assertEqual(fn("uneven", indivisible), 0)
    empty = jax.ShapeDtypeStruct(
        (0, 4), jnp.float8_e4m3fn, sharding=self.replicated
    )
    self.assertEqual(fn("empty", empty), 0)
    scalar = jax.ShapeDtypeStruct(
        (), jnp.float8_e4m3fn, sharding=self.replicated
    )
    self.assertEqual(fn("scalar", scalar), 0)

  def test_clamps_capacity_to_min_one(self):
    tiny_fn = raiden_synchronizer.make_patch_capacity_fn(
        capacity_fraction=1e-9, min_tensor_bytes=0
    )
    self.assertEqual(
        tiny_fn("w", self._arr((8, 4), jnp.float8_e4m3fn)), 1
    )

  def test_accepts_unit_capacity_fractions(self):
    unit_fn = raiden_synchronizer.make_patch_capacity_fn(
        capacity_fraction=1.0,
        min_tensor_bytes=0,
        bf16_capacity_fraction=1.0,
        bf16_min_tensor_bytes=0,
    )
    # (8, 4) sharded over 2 devices -> shard (4, 4) = 16 elements.
    self.assertEqual(unit_fn("fp8", self._arr((8, 4), jnp.float8_e4m3fn)), 16)
    self.assertEqual(unit_fn("bf16", self._arr((8, 4), jnp.bfloat16)), 16)

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_fraction",
          kwargs=dict(capacity_fraction=0.0),
          pattern="capacity_fraction",
      ),
      dict(
          testcase_name="negative_fraction",
          kwargs=dict(capacity_fraction=-0.1),
          pattern="capacity_fraction",
      ),
      dict(
          testcase_name="gt_one_fraction",
          kwargs=dict(capacity_fraction=1.5),
          pattern="capacity_fraction",
      ),
      dict(
          testcase_name="nan_fraction",
          kwargs=dict(capacity_fraction=float("nan")),
          pattern="capacity_fraction",
      ),
      dict(
          testcase_name="inf_fraction",
          kwargs=dict(capacity_fraction=float("inf")),
          pattern="capacity_fraction",
      ),
      dict(
          testcase_name="bool_fraction",
          kwargs=dict(capacity_fraction=True),
          pattern="capacity_fraction",
      ),
      dict(
          testcase_name="negative_min_bytes",
          kwargs=dict(capacity_fraction=0.1, min_tensor_bytes=-1),
          pattern="min_tensor_bytes",
      ),
      dict(
          testcase_name="bool_min_bytes",
          kwargs=dict(capacity_fraction=0.1, min_tensor_bytes=True),
          pattern="min_tensor_bytes",
      ),
      dict(
          testcase_name="negative_bf16_fraction",
          kwargs=dict(capacity_fraction=0.1, bf16_capacity_fraction=-0.1),
          pattern="bf16_capacity_fraction",
      ),
      dict(
          testcase_name="gt_one_bf16_fraction",
          kwargs=dict(capacity_fraction=0.1, bf16_capacity_fraction=1.1),
          pattern="bf16_capacity_fraction",
      ),
      dict(
          testcase_name="bool_bf16_fraction",
          kwargs=dict(capacity_fraction=0.1, bf16_capacity_fraction=False),
          pattern="bf16_capacity_fraction",
      ),
      dict(
          testcase_name="negative_bf16_min_bytes",
          kwargs=dict(capacity_fraction=0.1, bf16_min_tensor_bytes=-1),
          pattern="bf16_min_tensor_bytes",
      ),
      dict(
          testcase_name="bool_bf16_min_bytes",
          kwargs=dict(capacity_fraction=0.1, bf16_min_tensor_bytes=False),
          pattern="bf16_min_tensor_bytes",
      ),
  )
  def test_rejects_invalid_arguments(self, kwargs, pattern):
    with self.assertRaisesRegex(ValueError, pattern):
      raiden_synchronizer.make_patch_capacity_fn(**kwargs)


@dataclasses.dataclass(frozen=True)
class _FakePatchLayerInfo:
  weight_layer_index: int
  patch_layer_index: int
  capacity: int
  segment_words: int


@dataclasses.dataclass(frozen=True)
class _FakeDeltaStatus:
  device_statuses: tuple[str, ...]
  changed_elements: tuple[int, ...] = ()
  max_segment_changed: tuple[int, ...] = ()

  @property
  def round_status(self) -> str:
    order = ("OK", "OVERFLOW", "NO_BASE")
    return max(self.device_statuses, key=order.index, default="OK")


class _FakeDeltaEndpoints:
  """Endpoints of a delta-encoding start: the real ones plus `delta`."""

  def __init__(self, endpoints, delta):
    self._endpoints = endpoints
    self.hosts = endpoints.hosts
    self.delta = delta

  def single_unit_registration(self):
    return self._endpoints.single_unit_registration()


class DeltaSourceTest(parameterized.TestCase):
  """A source that delta-encodes over the FFI transport.

  The FFI module is a plain stand-in: the pinned OSS tpu_sync wheel may predate
  the delta kwargs of `start_weight_synchronizer` and `patch_layer_infos`, so
  the real module cannot be the spec.
  """

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.dict("os.environ", {"JAX_PLATFORMS": "proxy,cpu"})
    )
    self.mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec()
    )
    self.state = {
        "a_dense": jax.device_put(jnp.ones((2, 4), jnp.float32), sharding),
        "b_moe": jax.device_put(jnp.ones((4, 8), jnp.float8_e4m3fn), sharding),
    }
    real_ffi = raiden_synchronizer._get_raiden_ffi()
    self.real_ffi = real_ffi
    self.ffi = mock.NonCallableMock(
        spec_set=[
            "ENDPOINTS_API_VERSION",
            "start_weight_synchronizer",
            "patch_layer_infos",
        ]
    )
    self.ffi.ENDPOINTS_API_VERSION = 1
    self.ffi.patch_layer_infos.return_value = (
        _FakePatchLayerInfo(
            weight_layer_index=1,
            patch_layer_index=2,
            capacity=10,
            segment_words=27,
        ),
    )
    self.endpoints = real_ffi.SyncEndpoints(
        hosts=(
            real_ffi.HostEndpoints(
                host_index=0,
                control_address="10.128.0.1:9000",
                shards=(
                    real_ffi.ShardEndpoint(
                        mesh_index=0,
                        device=self.mesh.devices.flat[0],
                        data_address="10.0.0.1:8000",
                    ),
                ),
            ),
        )
    )
    self.enter_context(
        mock.patch.object(raiden_synchronizer, "_raiden_ffi", self.ffi)
    )

  def _start_returns(
      self,
      *device_statuses,
      changed_elements=(),
      max_segment_changed=(),
  ):
    self.ffi.start_weight_synchronizer.return_value = _FakeDeltaEndpoints(
        self.endpoints,
        _FakeDeltaStatus(
            device_statuses=device_statuses,
            changed_elements=tuple(changed_elements),
            max_segment_changed=tuple(max_segment_changed),
        ),
    )

  def _request(self, base, uuid):
    return datatypes.WeightSyncRequest(
        policy_version=1,
        extra_config={"uuid": uuid, "delta_base_generation": base},
    )

  def _source(self):
    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer",
        patch_capacity_fn=lambda name, arr: 10 if name.endswith("moe") else 0,
    )
    sync.bind(self.state)
    return sync

  def test_d2h_passes_capacities_and_generations_to_the_encoder(self):
    self._start_returns("OK")
    sync = self._source()

    sync.d2h(self._request(base=41, uuid=42))

    self.ffi.start_weight_synchronizer.assert_called_once_with(
        sync.arrays,
        self.mesh,
        d2h=True,
        parallelism=4,
        listener_port=0,
        num_shards=1,
        patch_capacities=[0, 10],
        base_generation=41,
        new_generation=42,
    )
    self.ffi.patch_layer_infos.assert_called_once_with(
        sync.arrays, self.mesh, [0, 10]
    )

  def test_round_without_a_base_passes_none(self):
    self._start_returns("NO_BASE")
    sync = self._source()

    sync.d2h(self._request(base=None, uuid=42))

    kwargs = self.ffi.start_weight_synchronizer.call_args.kwargs
    self.assertIsNone(kwargs["base_generation"])
    self.assertEqual(kwargs["new_generation"], 42)

  def test_metadata_publishes_patch_variables_with_explicit_capacity(self):
    self._start_returns("OK")
    sync = self._source()
    sync.d2h(self._request(base=41, uuid=42))

    metadata = sync.work_unit_metadata()

    self.assertEqual(
        [(v.layer_idx, v.name) for v in metadata.variables],
        [(0, "a_dense"), (1, "b_moe"), (2, "b_moe#delta_patch")],
    )
    weight, patch = metadata.variables[1], metadata.variables[2]
    self.assertIsNone(weight.patch_capacity)
    self.assertEqual(patch.patch_capacity, 10)
    self.assertEqual(patch.shape, (1, 1, 27))
    self.assertEqual(patch.mesh_shape, (1, 1, 1))
    self.assertEqual(patch.layout, (2, 1, 0))
    self.assertEqual(patch.item_size, 4)
    self.assertEqual(patch.sharding_spec, ("", "", ""))
    self.assertEqual(patch.global_shard_indices, weight.global_shard_indices)

  def test_multidevice_sharded_patch_variable_preserves_mesh_and_shard_indices(
      self,
  ):
    mesh_2 = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("tp",))
    sharded = jax.sharding.NamedSharding(
        mesh_2, jax.sharding.PartitionSpec("tp", None)
    )
    replicated = jax.sharding.NamedSharding(
        mesh_2, jax.sharding.PartitionSpec()
    )
    state_2 = {
        "a_dense": jax.device_put(jnp.ones((4,), jnp.float32), replicated),
        "b_moe": jax.device_put(jnp.ones((8, 4), jnp.float8_e4m3fn), sharded),
    }
    endpoints_2 = self.real_ffi.SyncEndpoints(
        hosts=(
            self.real_ffi.HostEndpoints(
                host_index=0,
                control_address="10.128.0.1:9000",
                shards=(
                    self.real_ffi.ShardEndpoint(
                        mesh_index=0,
                        device=mesh_2.devices.flat[0],
                        data_address="10.0.0.1:8000",
                    ),
                    self.real_ffi.ShardEndpoint(
                        mesh_index=1,
                        device=mesh_2.devices.flat[1],
                        data_address="10.0.0.1:8001",
                    ),
                ),
            ),
        )
    )
    self.ffi.start_weight_synchronizer.return_value = _FakeDeltaEndpoints(
        endpoints_2, _FakeDeltaStatus(device_statuses=("OK", "OK"))
    )
    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer",
        state_2,
        patch_capacity_fn=lambda name, arr: 10 if name.endswith("moe") else 0,
    )
    sync.d2h(self._request(base=41, uuid=42))

    metadata = sync.work_unit_metadata()
    weight, patch = metadata.variables[1], metadata.variables[2]
    self.assertEqual(metadata.delta_device_statuses, ("ok", "ok"))
    self.assertEqual(patch.name, "b_moe#delta_patch")
    self.assertEqual(patch.shape, (2, 1, 27))
    self.assertEqual(patch.mesh_shape, (2, 1, 1))
    self.assertEqual(patch.layout, (2, 1, 0))
    self.assertEqual(patch.sharding_spec, ("tp", "", ""))
    self.assertEqual(patch.global_shard_indices, (0, 1))
    self.assertEqual(patch.global_shard_indices, weight.global_shard_indices)
    self.assertEqual(patch.patch_capacity, 10)

  def test_all_zero_capacity_delta_d2h_publishes_no_patches_and_logs_zero_fill(
      self,
  ):
    self._start_returns("OK", changed_elements=(0,), max_segment_changed=(0,))
    self.ffi.patch_layer_infos.return_value = ()
    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer",
        self.state,
        patch_capacity_fn=lambda name, arr: 0,
    )

    with self.assertLogs(level="INFO") as logs:
      sync.d2h(self._request(base=1, uuid=2))

    self.assertEqual(
        self.ffi.start_weight_synchronizer.call_args.kwargs["patch_capacities"],
        [0, 0],
    )
    metadata = sync.work_unit_metadata()
    self.assertEqual([v.name for v in metadata.variables], ["a_dense", "b_moe"])
    self.assertEqual(metadata.delta_device_statuses, ("ok",))
    self.assertTrue(
        any(
            "max_segment_changed=0/0 (0.000)"
            " layers(delta=0 fp8=0 bf16=0 dense=2)"
            in msg
            for msg in logs.output
        ),
        logs.output,
    )

  def test_failed_d2h_and_endpoint_validation_leave_no_stale_delta_state(self):
    self._start_returns("OK")
    sync = self._source()
    sync.d2h(self._request(base=41, uuid=42))
    self.assertEqual(sync.work_unit_metadata().delta_device_statuses, ("ok",))
    self.assertLen(sync.work_unit_metadata().variables, 3)

    # Endpoint extraction failure must clear prior delta state and skip
    # `patch_layer_infos`.
    self.ffi.patch_layer_infos.reset_mock()
    bad_endpoints = mock.Mock()
    bad_endpoints.single_unit_registration.side_effect = RuntimeError(
        "bad endpoint"
    )
    self.ffi.start_weight_synchronizer.return_value = bad_endpoints
    with self.assertRaisesRegex(RuntimeError, "bad endpoint"):
      sync.d2h(self._request(base=42, uuid=43))

    self.ffi.patch_layer_infos.assert_not_called()
    metadata = sync.work_unit_metadata()
    self.assertEqual(metadata.delta_device_statuses, ())
    self.assertEqual([v.name for v in metadata.variables], ["a_dense", "b_moe"])

    # Succeed again, then fail inside `start_weight_synchronizer`: prior delta
    # state must still be cleared.
    self._start_returns("OK")
    sync.d2h(self._request(base=43, uuid=44))
    self.assertEqual(sync.work_unit_metadata().delta_device_statuses, ("ok",))

    self.ffi.start_weight_synchronizer.side_effect = RuntimeError("ffi failed")
    with self.assertRaisesRegex(RuntimeError, "ffi failed"):
      sync.d2h(self._request(base=44, uuid=45))
    metadata = sync.work_unit_metadata()
    self.assertEqual(metadata.delta_device_statuses, ())
    self.assertEqual([v.name for v in metadata.variables], ["a_dense", "b_moe"])

  def test_delta_d2h_real_ffi_contract(self):
    if self.real_ffi is None or not hasattr(self.real_ffi, "patch_layer_infos"):
      self.skipTest(
          "Installed tpu_sync wheel predates FFI delta encoding"
          " (weight_synchronizer_ffi.patch_layer_infos)"
      )

    def _ip_words(ip: str) -> list[int]:
      packed = b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip)
      return list(struct.unpack("<4i", packed))

    mesh_2 = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("tp",))
    sharded = jax.sharding.NamedSharding(
        mesh_2, jax.sharding.PartitionSpec("tp", None)
    )
    replicated = jax.sharding.NamedSharding(
        mesh_2, jax.sharding.PartitionSpec()
    )
    state_2 = {
        "a_dense": jax.device_put(jnp.ones((4,), jnp.float32), replicated),
        "b_fp8": jax.device_put(jnp.ones((8, 8), jnp.float8_e4m3fn), sharded),
    }

    rows = [
        _ip_words("10.0.0.1")
        + [8000 + i, 9000]
        + _ip_words("10.128.0.1")
        + [0, 7, 0, 5, 0, 0]
        for i in range(2)
    ]
    ws_rows = jnp.asarray(rows, dtype=jnp.int32)
    called_targets = []

    def _fake_ffi_call(target_name, result_type, **_):
      called_targets.append(target_name)

      def _call(*args, **_):
        s_idx = args[0]
        global_mesh_idx = jnp.reshape(s_idx, (-1,))[3]
        return ws_rows[global_mesh_idx].reshape(result_type.shape)

      return _call

    with (
        mock.patch.dict(
            "os.environ",
            {
                "JAX_PLATFORMS": "proxy,cpu",
                "RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER": "0",
            },
        ),
        mock.patch.object(raiden_synchronizer, "_raiden_ffi", self.real_ffi),
        mock.patch.object(
            self.real_ffi.compute_on,
            "compute_on",
            side_effect=lambda *a, **kw: (lambda f: f),
        ),
        mock.patch.object(jax.ffi, "ffi_call", side_effect=_fake_ffi_call),
    ):
      cap_fn = raiden_synchronizer.make_patch_capacity_fn(
          capacity_fraction=0.25, min_tensor_bytes=16
      )
      sync = raiden_synchronizer.RaidenSynchronizer(
          "trainer", state_2, patch_capacity_fn=cap_fn
      )
      sync.d2h(self._request(base=41, uuid=42))
      expected_infos = self.real_ffi.patch_layer_infos(
          sync.arrays, mesh_2, [0, 8]
      )
      metadata = sync.work_unit_metadata()

    self.assertEqual(called_targets, ["init_weight_synchronizer_and_d2h_delta"])
    self.assertEqual(metadata.shards, ("10.0.0.1:8000", "10.0.0.1:8001"))
    self.assertEqual(metadata.control_plane_rpc_address, "10.128.0.1:9000")
    self.assertEqual(metadata.delta_device_statuses, ("ok", "ok"))
    self.assertEqual(
        [(v.layer_idx, v.name) for v in metadata.variables],
        [(0, "a_dense"), (1, "b_fp8"), (2, "b_fp8#delta_patch")],
    )
    self.assertLen(expected_infos, 1)
    patch = metadata.variables[2]
    self.assertEqual(patch.patch_capacity, 8)
    self.assertEqual(patch.shape, (2, 1, expected_infos[0].segment_words))
    self.assertEqual(patch.mesh_shape, (2, 1, 1))
    self.assertEqual(patch.sharding_spec, ("tp", "", ""))
    self.assertEqual(patch.global_shard_indices, (0, 1))

  def test_metadata_reports_device_statuses_in_policy_form(self):
    self._start_returns("OVERFLOW")
    sync = self._source()
    sync.d2h(self._request(base=41, uuid=42))

    self.assertEqual(
        sync.work_unit_metadata().delta_device_statuses, ("overflow",)
    )

  def test_d2h_logs_delta_observability_on_ok_and_overflow_rounds(self):
    sync = self._source()

    self._start_returns(
        "OK", "OK", changed_elements=(3, 5), max_segment_changed=(2, 4)
    )
    with self.assertLogs(level="INFO") as ok_logs:
      sync.d2h(self._request(base=41, uuid=42))
    self.assertTrue(
        any(
            "raiden delta d2h: base=41 new=42 round_status=ok"
            " devices(ok=2 overflow=0 no_base=0)"
            " changed_elements=8 max_segment_changed=4/10 (0.400)"
            " layers(delta=1"
            in msg
            for msg in ok_logs.output
        ),
        ok_logs.output,
    )

    self._start_returns(
        "OK",
        "OVERFLOW",
        changed_elements=(3, 15),
        max_segment_changed=(3, 12),
    )
    with self.assertLogs(level="INFO") as ovf_logs:
      sync.d2h(self._request(base=42, uuid=43))
    self.assertTrue(
        any(
            "raiden delta d2h: base=42 new=43 round_status=overflow"
            " devices(ok=1 overflow=1 no_base=0)"
            " changed_elements=18 max_segment_changed=12/10 (1.200)"
            " layers(delta=1"
            in msg
            for msg in ovf_logs.output
        ),
        ovf_logs.output,
    )

  def test_d2h_logs_heterogeneous_fp8_and_bf16_layer_counts_and_cap_range(self):
    sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec()
    )
    fp8 = jax.device_put(jnp.zeros((8, 8), dtype=jnp.float8_e4m3fn), sharding)
    bf16 = jax.device_put(jnp.zeros((8, 8), dtype=jnp.bfloat16), sharding)
    dense_bf16 = jax.device_put(jnp.zeros((4, 4), dtype=jnp.bfloat16), sharding)
    dense = jax.device_put(jnp.zeros((4,), dtype=jnp.float32), sharding)
    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer",
        {
            "a_fp8": fp8,
            "b_bf16": bf16,
            "c_scale": dense,
            "d_dense_bf16": dense_bf16,
        },
        patch_capacity_fn=lambda name, arr: (
            20
            if name == "a_fp8"
            else (5 if name == "b_bf16" else 0)
        ),
    )
    self._start_returns("OK", changed_elements=(9,), max_segment_changed=(4,))
    with self.assertLogs(level="INFO") as logs:
      sync.d2h(self._request(base=1, uuid=2))
    self.assertTrue(
        any(
            "layers(delta=2 fp8=1 bf16=1 dense=2) cap_range=[5..20]" in msg
            for msg in logs.output
        ),
        logs.output,
    )

  def test_rebind_clears_the_previous_rounds_statuses_and_patches(self):
    self._start_returns("OK")
    sync = self._source()
    sync.d2h(self._request(base=41, uuid=42))

    sync.bind(self.state)
    metadata = sync.work_unit_metadata()

    self.assertEqual(metadata.delta_device_statuses, ())
    self.assertEqual(
        [v.name for v in metadata.variables], ["a_dense", "b_moe"]
    )

  def test_release_clears_delta_state_and_allows_clean_rebind_cycle(self):
    self._start_returns("OK")
    sync = self._source()
    sync.d2h(self._request(base=41, uuid=42))

    sync.release(self._request(base=41, uuid=42))

    self.assertFalse(sync.bound)
    released_meta = sync.work_unit_metadata()
    self.assertEmpty(released_meta.variables)
    self.assertEqual(released_meta.delta_device_statuses, ())

    sync.bind(self.state)
    sync.d2h(self._request(base=42, uuid=43))
    self.assertEqual(
        [v.name for v in sync.work_unit_metadata().variables],
        ["a_dense", "b_moe", "b_moe#delta_patch"],
    )

  def test_bind_stays_unbound_when_patch_capacity_fn_raises(self):
    def _boom(name, arr):
      del name, arr
      raise RuntimeError("capacity callback failed")

    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer", patch_capacity_fn=_boom
    )
    with self.assertRaisesRegex(RuntimeError, "capacity callback failed"):
      sync.bind(self.state)
    self.assertFalse(sync.bound)
    self.assertEmpty(sync.arrays)

  def test_4bit_packable_gets_8bit_capacity_while_unpackable_stays_dense(self):
    sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec()
    )
    packable = jax.device_put(
        jnp.zeros((4, 8), dtype=jnp.float4_e2m1fn), sharding
    )
    unpackable = jax.device_put(
        jnp.zeros((4, 3), dtype=jnp.float4_e2m1fn), sharding
    )
    cap_fn = raiden_synchronizer.make_patch_capacity_fn(
        capacity_fraction=0.25, min_tensor_bytes=0
    )
    sync = raiden_synchronizer.RaidenSynchronizer(
        "trainer", patch_capacity_fn=cap_fn
    )
    sync.bind({"a_packable": packable, "b_unpackable": unpackable})
    self._start_returns("OK")
    sync.d2h(self._request(base=None, uuid=1))
    # a_packable became float8_e4m3fnuz (4, 4) = 16 elems -> ceil(16*0.25) = 4.
    # b_unpackable stayed float4_e2m1fn (4-bit) -> capacity 0.
    self.assertEqual(
        self.ffi.start_weight_synchronizer.call_args.kwargs["patch_capacities"],
        [4, 0],
    )

  def test_d2h_without_the_request_is_rejected(self):
    sync = self._source()

    with self.assertRaisesRegex(ValueError, "needs the round's request"):
      sync.d2h()

    self.ffi.start_weight_synchronizer.assert_not_called()

  def test_request_from_a_coordinator_without_delta_is_rejected(self):
    sync = self._source()
    request = datatypes.WeightSyncRequest(
        policy_version=1, extra_config={"uuid": 42}
    )

    with self.assertRaises(KeyError):
      sync.d2h(request)

  def test_delta_needs_the_ffi_transport(self):
    with mock.patch.dict("os.environ", {"RAIDEN_USE_FFI": "false"}):
      with self.assertRaisesRegex(ValueError, "FFI"):
        raiden_synchronizer.RaidenSynchronizer(
            "trainer", patch_capacity_fn=lambda name, arr: 10
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="auto_h2d_true",
          kwargs=dict(auto_h2d=True),
      ),
      dict(
          testcase_name="deferred_h2d_destination",
          kwargs=dict(auto_h2d=False, is_destination=True),
      ),
  )
  def test_delta_is_rejected_on_a_destination(self, kwargs):
    with self.assertRaisesRegex(ValueError, "is_destination=True"):
      raiden_synchronizer.RaidenSynchronizer(
          "rollout",
          patch_capacity_fn=lambda name, arr: 10,
          **kwargs,
      )

  def test_non_callable_patch_capacity_fn_is_rejected(self):
    with self.assertRaisesRegex(TypeError, "callable"):
      raiden_synchronizer.RaidenSynchronizer(
          "trainer",
          patch_capacity_fn=123,  # type: ignore[arg-type]
      )

  def test_without_a_capacity_fn_nothing_changes(self):
    self.ffi.start_weight_synchronizer.return_value = self.endpoints
    sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    sync.bind(self.state)

    sync.d2h()

    self.ffi.start_weight_synchronizer.assert_called_once_with(
        sync.arrays,
        self.mesh,
        d2h=True,
        parallelism=4,
        listener_port=0,
        num_shards=1,
    )
    self.ffi.patch_layer_infos.assert_not_called()
    metadata = sync.work_unit_metadata()
    self.assertEqual(metadata.delta_device_statuses, ())
    self.assertLen(metadata.variables, 2)

  def test_dense_bf16_manifest_logged_once_when_env_enabled(self):
    sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec()
    )
    mixed_state = {
        "base": {
            "decoder": {
                "layers_0": {
                    "gdn": {
                        "in_proj_qkvz": {
                            "kernel": jax.device_put(
                                jnp.ones((4, 8), dtype=jnp.bfloat16),
                                sharding,
                            ),
                        },
                        "out_proj": {
                            "kernel": jax.device_put(
                                jnp.ones((4, 8), dtype=jnp.bfloat16),
                                sharding,
                            ),
                        },
                    },
                    "moe": {
                        "routed_experts": {
                            "wi": jax.device_put(
                                jnp.ones((4, 8), dtype=jnp.float8_e4m3fn),
                                sharding,
                            ),
                            "wo_scale": jax.device_put(
                                jnp.ones((4, 8), dtype=jnp.float32),
                                sharding,
                            ),
                        },
                    },
                },
            },
        },
    }
    cap_fn = lambda name, arr: (
        4
        if arr.dtype == jnp.float8_e4m3fn or name.endswith("out_proj.kernel")
        else 0
    )

    with (
        mock.patch.dict("os.environ", {"RAIDEN_LOG_DENSE_BF16_STATS": "1"}),
        self.assertLogs(level="INFO") as logs,
    ):
      sync = raiden_synchronizer.RaidenSynchronizer(
          "trainer", patch_capacity_fn=cap_fn
      )
      sync.bind(mixed_state)
      # Second bind must NOT re-emit the one-time manifest.
      sync.bind(mixed_state)

    manifest_msgs = [
        msg for msg in logs.output if "DENSE_BF16_MANIFEST" in msg
    ]
    self.assertLen(manifest_msgs, 1)
    self.assertIn("job=trainer count=1", manifest_msgs[0])
    self.assertIn(
        "decoder.layers.0.gdn.in_proj_qkvz.kernel:4x8:4x8",
        manifest_msgs[0],
    )
    self.assertNotIn("out_proj.kernel", manifest_msgs[0])
    self.assertNotIn("wo_scale", manifest_msgs[0])
    self.assertNotIn("routed_experts.wi", manifest_msgs[0])

  def test_dense_bf16_manifest_skips_destinations_and_empty_binds(self):
    sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec()
    )
    bf16_state = {
        "w": jax.device_put(jnp.ones((4, 8), dtype=jnp.bfloat16), sharding)
    }
    with (
        mock.patch.dict("os.environ", {"RAIDEN_LOG_DENSE_BF16_STATS": "1"}),
        self.assertLogs(level="INFO") as logs,
    ):
      dst = raiden_synchronizer.RaidenSynchronizer(
          "rollout", auto_h2d=False, is_destination=True
      )
      with mock.patch.object(dst, "_init_ffi_transport"):
        dst.bind(bf16_state)

      src = raiden_synchronizer.RaidenSynchronizer("trainer")
      src.bind({})
      self.assertFalse(src._dense_bf16_manifest_logged)
      src.bind(bf16_state)

    manifest_msgs = [
        msg for msg in logs.output if "DENSE_BF16_MANIFEST" in msg
    ]
    self.assertLen(manifest_msgs, 1)
    self.assertIn("job=trainer count=1", manifest_msgs[0])
    self.assertNotIn("job=rollout", manifest_msgs[0])

  def test_dense_bf16_manifest_silent_when_env_unset(self):
    sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec()
    )
    bf16_state = {
        "w": jax.device_put(jnp.ones((4, 8), dtype=jnp.bfloat16), sharding)
    }
    env = dict(os.environ)
    env.pop("RAIDEN_LOG_DENSE_BF16_STATS", None)
    with (
        mock.patch.dict("os.environ", env, clear=True),
        self.assertLogs(level="INFO") as logs,
    ):
      sync = raiden_synchronizer.RaidenSynchronizer("trainer")
      sync.bind(bf16_state)

    manifest_msgs = [
        msg for msg in logs.output if "DENSE_BF16_MANIFEST" in msg
    ]
    self.assertEmpty(manifest_msgs)


if __name__ == "__main__":
  absltest.main()
