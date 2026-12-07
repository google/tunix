# Copyright 2026 The Tunix Authors.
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

"""Unit tests for utils."""

import math
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.common import configs as common_configs
from tunix.common import datatypes
from tunix.experimental.generate import configs
from tunix.experimental.generate import request as request_lib
from tunix.experimental.generate import utils

# Sharding tests need up to 4 devices.
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

_GIB = 1 << 30


class _FakeDevice:

  def __init__(
      self,
      stats: dict[str, int] | None = None,
      *,
      device_kind: str = "CPU",
      raise_on_stats: bool = False,
  ):
    self._stats = stats
    self.device_kind = device_kind
    self._raise_on_stats = raise_on_stats

  def memory_stats(self) -> dict[str, int] | None:
    if self._raise_on_stats:
      raise jax.errors.JaxRuntimeError("memory_stats not implemented")
    return self._stats


def _create_mesh(
    shape: tuple[int, ...] = (2, 2),
    axis_names: tuple[str, ...] = ("dp", "tp"),
) -> jax.sharding.Mesh:
  devices = jax.devices()[: math.prod(shape)]
  return jax.sharding.Mesh(np.array(devices).reshape(shape), axis_names)


class UtilsTest(parameterized.TestCase):

  @parameterized.parameters(
      (0, 4, 0),
      (1, 4, 1),
      (4, 4, 1),
      (5, 4, 2),
      (8, 4, 2),
      (7, 1, 7),
  )
  def test_cdiv(self, a, b, expected):
    self.assertEqual(utils.cdiv(a, b), expected)

  @parameterized.parameters(
      (jnp.float32, 1),
      (jnp.bfloat16, 2),
      (jnp.int8, 4),
      (jnp.int4, 8),
  )
  def test_get_dtype_packing(self, dtype, expected):
    self.assertEqual(utils.get_dtype_packing(dtype), expected)

  @parameterized.parameters(
      (0, 1),
      (1, 1),
      (2, 2),
      (3, 4),
      (4, 4),
      (5, 8),
  )
  def test_next_power_of_2(self, x, expected):
    self.assertEqual(utils.next_power_of_2(x), expected)

  def test_jit_scatter_last_column(self):
    target = jnp.zeros((5,), dtype=jnp.int32)
    source = jnp.array([[10, 11], [20, 21], [30, 31]], dtype=jnp.int32)
    target_idxs = jnp.array([3, 5, 1], dtype=jnp.int32)
    result = utils.jit_scatter_last_column(target, source, target_idxs)
    np.testing.assert_array_equal(result, [0, 31, 0, 11, 0])


def _compute_page_limits(
    config, caches, mesh_shape=(1,), axis_names=("tp",)
):
  """Computes the page limits of `caches` under a mesh of the given shape."""
  with jax.set_mesh(_create_mesh(mesh_shape, axis_names)):
    element_shapes = {
        g: utils.derive_kv_geometry(config, g.num_kv_heads, g.head_dim)
        for g in caches.values()
    }
    return utils.compute_page_limits(
        config, caches, element_shapes, utils.derive_cache_sharding()
    )


class CacheSizingTest(parameterized.TestCase):

  def test_derive_kv_geometry_without_active_mesh_raises(self):
    cfg = configs.CacheConfig(
        max_device_size_gib=1.0,
        dtype=jnp.bfloat16,
        page_size=16,
    )
    with self.assertRaisesRegex(ValueError, r"An active JAX mesh is required"):
      utils.derive_kv_geometry(cfg, num_kv_heads=8, head_dim=64)

  def test_derive_kv_geometry(self):
    cfg = configs.CacheConfig(
        max_device_size_gib=1.0,
        dtype=jnp.bfloat16,
        page_size=16,
    )
    with jax.set_mesh(_create_mesh()):
      element_shape = utils.derive_kv_geometry(cfg, num_kv_heads=8, head_dim=64)
    self.assertEqual(element_shape, (8, 2, 64))

  def test_derive_kv_geometry_pads_kv_heads_to_tp_size(self):
    cfg = configs.CacheConfig(
        max_device_size_gib=1.0,
        dtype=jnp.bfloat16,
        page_size=16,
    )
    with jax.set_mesh(_create_mesh()):
      element_shape = utils.derive_kv_geometry(cfg, num_kv_heads=1, head_dim=64)
    self.assertEqual(element_shape, (2, 2, 64))

  def test_derive_kv_geometry_invalid_tp_divisibility_raises(self):
    cfg = configs.CacheConfig(
        max_device_size_gib=1.0,
        dtype=jnp.bfloat16,
        page_size=16,
    )
    with jax.set_mesh(_create_mesh((4,), ("tp",))):
      with self.assertRaisesRegex(
          ValueError, r"tp_size \(4\) must be divisible"
      ):
        utils.derive_kv_geometry(cfg, num_kv_heads=3, head_dim=64)
      with self.assertRaisesRegex(
          ValueError, r"num_kv_heads \(6\) must be divisible"
      ):
        utils.derive_kv_geometry(cfg, num_kv_heads=6, head_dim=64)

  def test_derive_kv_geometry_invalid_kv_packing_divisibility_raises(self):
    cfg = configs.CacheConfig(
        max_device_size_gib=1.0,
        dtype=jnp.int8,
        page_size=16,
    )
    with jax.set_mesh(_create_mesh()):
      with self.assertRaisesRegex(
          ValueError,
          r"2 \* \(num_kv_heads // tp_size\) \(2\) must be divisible by "
          r"kv_packing \(4\)\.",
      ):
        utils.derive_kv_geometry(cfg, num_kv_heads=2, head_dim=64)

  @parameterized.named_parameters(
      dict(
          testcase_name="dp_and_tp",
          shape=(2, 2),
          axis_names=("dp", "tp"),
          dp_axis=("dp",),
          tp_axis="tp",
      ),
      dict(
          testcase_name="dp_only",
          shape=(2,),
          axis_names=("dp",),
          dp_axis=("dp",),
          tp_axis=None,
      ),
      dict(
          testcase_name="fsdp_and_dp",
          shape=(2, 2),
          axis_names=("fsdp", "dp"),
          dp_axis=("fsdp", "dp"),
          tp_axis=None,
      ),
      dict(
          testcase_name="tp_only",
          shape=(2,),
          axis_names=("tp",),
          dp_axis=None,
          tp_axis="tp",
      ),
      dict(
          testcase_name="single_dp_replica",
          shape=(1,),
          axis_names=("dp",),
          dp_axis=None,
          tp_axis=None,
      ),
  )
  def test_derive_cache_sharding(self, shape, axis_names, dp_axis, tp_axis):
    mesh = _create_mesh(shape, axis_names)
    with jax.set_mesh(mesh):
      sharding = utils.derive_cache_sharding()
    self.assertEqual(
        sharding,
        jax.sharding.NamedSharding(
            mesh,
            jax.sharding.PartitionSpec(dp_axis, None, tp_axis, None, None),
        ),
    )

  def test_derive_cache_sharding_without_active_mesh_raises(self):
    with self.assertRaisesRegex(ValueError, r"An active JAX mesh is required"):
      utils.derive_cache_sharding()

  # One page of a 16 KV head, 64 head dim cache is 16 tokens * (16 * 64) * 2
  # bytes = 32 KiB. A sliding window does not change a cache's page size.
  _FULL = datatypes.CacheGeometry(num_kv_heads=8, head_dim=64)
  _SLIDING = datatypes.CacheGeometry(
      num_kv_heads=8, head_dim=64, window_size=64
  )
  _PAGE_BYTES_32K = 32 * 1024

  def _limits(
      self,
      mesh_shape=(1,),
      axis_names=("tp",),
      *,
      caches,
      max_device_bytes,
      max_host_bytes=0,
      max_window_pages=None,
  ):
    config = configs.CacheConfig(
        max_device_size_gib=max_device_bytes / _GIB,
        max_host_size_gib=max_host_bytes / _GIB,
        dtype=jnp.bfloat16,
        page_size=16,
        max_window_pages=max_window_pages,
    )
    return _compute_page_limits(config, caches, mesh_shape, axis_names)

  def test_compute_page_limits(self):
    limits = self._limits(
        caches={f"cache_{i}": self._FULL for i in range(4)},
        max_device_bytes=1024 * 1024,
        max_host_bytes=512 * 1024,
    )
    self.assertEqual(limits, {self._FULL: (8, 4)})

  def test_compute_page_limits_no_caches_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"cache_geometries must not be empty\."
    ):
      self._limits(caches={}, max_device_bytes=1024 * 1024)

  # The budget fits 8 unsharded pages on a device, and 16 pages sharded over
  # TP. DP places one page of each group of dp_size on every device.
  @parameterized.named_parameters(
      dict(
          testcase_name="single_device",
          shape=(1,),
          axis_names=("tp",),
          expected_device_pages=8,
          expected_device_pages_one_byte_short=7,
      ),
      dict(
          testcase_name="dp_only",
          shape=(2,),
          axis_names=("dp",),
          expected_device_pages=16,
          expected_device_pages_one_byte_short=14,
      ),
      dict(
          testcase_name="tp_only",
          shape=(2,),
          axis_names=("tp",),
          expected_device_pages=16,
          expected_device_pages_one_byte_short=15,
      ),
      dict(
          testcase_name="dp_and_tp",
          shape=(2, 2),
          axis_names=("dp", "tp"),
          expected_device_pages=32,
          expected_device_pages_one_byte_short=30,
      ),
  )
  def test_compute_page_limits_budget_boundary(
      self,
      shape,
      axis_names,
      expected_device_pages,
      expected_device_pages_one_byte_short,
  ):
    for budget_offset, expected_device, expected_host in (
        (0, expected_device_pages, 3),
        (-1, expected_device_pages_one_byte_short, 2),
        (-0.2, expected_device_pages_one_byte_short, 2),
    ):
      with self.subTest(budget_offset=budget_offset):
        limits = self._limits(
            shape,
            axis_names,
            caches={"cache_0": self._FULL},
            max_device_bytes=8 * self._PAGE_BYTES_32K + budget_offset,
            max_host_bytes=3 * self._PAGE_BYTES_32K + budget_offset,
        )
        self.assertEqual(
            limits, {self._FULL: (expected_device, expected_host)}
        )

  def test_compute_page_limits_heterogeneous_geometry(self):
    # Every cache gets the same page count, so the larger caches take a larger
    # share of the bytes: 3 * (2 * 32 KiB + 2 * 8 KiB) fits 3 pages each.
    small = datatypes.CacheGeometry(num_kv_heads=4, head_dim=32)
    limits = self._limits(
        caches={"a": self._FULL, "b": self._FULL, "c": small, "d": small},
        max_device_bytes=3 * (65536 + 16384),
    )
    self.assertEqual(limits, {self._FULL: (3, 0), small: (3, 0)})

  def test_compute_page_limits_is_multiple_of_dp_size(self):
    # Axis 0 of the pool is partitioned over dp, so a count that isn't a
    # multiple of dp_size would fail allocation with IndivisibleError. One page
    # is 1 KiB, so each of the 4 devices holds 37 pages.
    geometry = datatypes.CacheGeometry(num_kv_heads=2, head_dim=8)
    limits = self._limits(
        (4,), ("dp",), caches={"cache_0": geometry}, max_device_bytes=37 * 1024
    )
    self.assertEqual(limits, {geometry: (4 * 37, 0)})

  def test_compute_page_limits_gives_the_rest_to_uncapped_caches(self):
    # The equal split is 10 device and 6 host pages each; the sliding cache is
    # capped at 4 device pages, so the full cache gets the other 16 device
    # pages, while host pages stay split equally.
    limits = self._limits(
        caches={"full": self._FULL, "sliding": self._SLIDING},
        max_device_bytes=20 * self._PAGE_BYTES_32K,
        max_host_bytes=12 * self._PAGE_BYTES_32K,
        max_window_pages={64: 4},
    )
    self.assertEqual(limits, {self._FULL: (16, 6), self._SLIDING: (4, 6)})

  def test_compute_page_limits_rounds_caps_down_to_dp_size(self):
    limits = self._limits(
        (2,),
        ("dp",),
        caches={"full": self._FULL, "sliding": self._SLIDING},
        max_device_bytes=20 * self._PAGE_BYTES_32K,
        max_window_pages={64: 3},
    )
    # Each device holds one page of every pair of pages, so 40 pages fit. The
    # sliding cache rounds its 3-page cap down to 2, leaving 38 to the full one.
    self.assertEqual(limits, {self._FULL: (38, 0), self._SLIDING: (2, 0)})

  def test_compute_page_limits_cap_at_or_above_the_equal_split_is_unused(self):
    for cap in (10, 11):
      with self.subTest(cap=cap):
        limits = self._limits(
            caches={"full": self._FULL, "sliding": self._SLIDING},
            max_device_bytes=20 * self._PAGE_BYTES_32K,
            max_window_pages={64: cap},
        )
        self.assertEqual(
            limits, {self._FULL: (10, 0), self._SLIDING: (10, 0)}
        )

  def test_compute_page_limits_caps_every_geometry(self):
    # With every cache capped, nothing takes the rest of the budget.
    other_sliding = datatypes.CacheGeometry(
        num_kv_heads=8, head_dim=64, window_size=32
    )
    limits = self._limits(
        caches={"sliding": self._SLIDING, "other_sliding": other_sliding},
        max_device_bytes=20 * self._PAGE_BYTES_32K,
        max_window_pages={64: 4, 32: 6},
    )
    self.assertEqual(limits, {self._SLIDING: (4, 0), other_sliding: (6, 0)})

  def test_compute_page_limits_only_redistributes_to_uncapped_geometries(self):
    # Equal split across 3 identical-cost caches is 10 pages each (30 total).
    # Window 32 is capped at 2 (freeing 8 pages), window 64 stays at the equal
    # split (min(10, 12) = 10), and only the uncapped full cache gets the freed
    # pages (18 total).
    small_window = datatypes.CacheGeometry(
        num_kv_heads=8, head_dim=64, window_size=32
    )
    limits = self._limits(
        caches={
            "full": self._FULL,
            "sliding_64": self._SLIDING,
            "sliding_32": small_window,
        },
        max_device_bytes=30 * self._PAGE_BYTES_32K,
        max_window_pages={32: 2, 64: 12},
    )
    self.assertEqual(
        limits,
        {self._FULL: (18, 0), self._SLIDING: (10, 0), small_window: (2, 0)},
    )

  def test_max_window_pages_per_seq_covers_a_full_prefill(self):
    config = configs.SchedulerConfig(
        max_num_batched_tokens=64,
        max_num_seqs=4,
        max_chunked_prefill_length=24,
        num_scheduler_steps=2,
    )
    # A 16-token prefill plus 1 extra decode slot past a 32-token window spans
    # 49 slots (13 pages of 4, crossing the 48-slot boundary), plus one page for
    # a window starting mid-page.
    self.assertEqual(utils.max_window_pages_per_seq(config, 32, 4), 14)

  def test_max_window_pages_per_seq_covers_in_flight_decodes(self):
    config = configs.SchedulerConfig(
        max_num_batched_tokens=64,
        max_num_seqs=4,
        max_chunked_prefill_length=2,
        num_scheduler_steps=5,
    )
    # 5 decode slots past 5 in-flight tokens, less the one the window ends on,
    # past an 8-token window: 17 slots (5 pages of 4, vs 4 pages for the prefill
    # arm's 14 slots), plus one.
    self.assertEqual(utils.max_window_pages_per_seq(config, 8, 4), 6)

  @parameterized.parameters(0.0, -0.1, 1.5)
  def test_resolve_max_device_size_gib_invalid_hbm_utilization_raises(
      self, hbm_utilization
  ):
    with self.assertRaisesRegex(
        ValueError, "rollout_vanilla_v2_hbm_utilization"
    ):
      utils.resolve_max_device_size_gib(hbm_utilization, _create_mesh())

  def test_resolve_max_device_size_gib_takes_min_across_devices(self):
    mesh = _create_mesh((1,), ("tp",))
    with mock.patch.object(
        jax.sharding.Mesh,
        "local_devices",
        new_callable=mock.PropertyMock,
        return_value=[
            _FakeDevice({"bytes_limit": 1000, "bytes_in_use": 100}),
            _FakeDevice({"bytes_limit": 1000, "bytes_in_use": 300}),
        ],
    ):
      size_gib = utils.resolve_max_device_size_gib(0.5, mesh)
    self.assertEqual(size_gib, (500 - 300) / _GIB)

  def test_resolve_max_device_size_gib_insufficient_hbm_raises(self):
    mesh = _create_mesh((1,), ("tp",))
    with mock.patch.object(
        jax.sharding.Mesh,
        "local_devices",
        new_callable=mock.PropertyMock,
        return_value=[_FakeDevice({"bytes_limit": 1000, "bytes_in_use": 600})],
    ):
      with self.assertRaisesRegex(ValueError, "Insufficient HBM"):
        utils.resolve_max_device_size_gib(0.5, mesh)

  def test_resolve_max_device_size_gib_missing_memory_stats_raises(self):
    mesh = _create_mesh((1,), ("tp",))
    with mock.patch.object(
        jax.sharding.Mesh,
        "local_devices",
        new_callable=mock.PropertyMock,
        return_value=[_FakeDevice(None)],
    ):
      with self.assertRaisesRegex(ValueError, "memory_stats"):
        utils.resolve_max_device_size_gib(0.5, mesh)

  def test_resolve_max_device_size_gib_fixed_size_checks_utilization_headroom(
      self,
  ):
    mesh = _create_mesh((1,), ("tp",))
    devices = [
        _FakeDevice({"bytes_limit": 4 * _GIB, "bytes_in_use": 1 * _GIB}),
        _FakeDevice({"bytes_limit": 4 * _GIB, "bytes_in_use": 2 * _GIB}),
    ]
    with mock.patch.object(
        jax.sharding.Mesh,
        "local_devices",
        new_callable=mock.PropertyMock,
        return_value=devices,
    ):
      # Headroom is int(4 GiB * 0.75) - in use: 2 GiB and 1 GiB.
      self.assertEqual(
          utils.resolve_max_device_size_gib(0.75, mesh, fixed_size_gib=1.0),
          1.0,
      )
      # 1.5 GiB fits in free HBM (2 GiB) but not in the utilization headroom.
      with self.assertRaisesRegex(
          ValueError,
          "rollout_vanilla_v2_device_size_gib=1.5.*"
          "rollout_vanilla_v2_hbm_utilization=0.75",
      ):
        utils.resolve_max_device_size_gib(0.75, mesh, fixed_size_gib=1.5)

  @parameterized.parameters(
      -1.0, float("inf"), float("nan"), True, False, np.True_, "4"
  )
  def test_resolve_max_device_size_gib_invalid_fixed_size_raises(self, value):
    with self.assertRaisesRegex(
        ValueError, "rollout_vanilla_v2_device_size_gib"
    ):
      utils.resolve_max_device_size_gib(
          0.5, _create_mesh(), fixed_size_gib=value
      )

  def test_resolve_max_device_size_gib_fixed_size_validates_utilization(self):
    with self.assertRaisesRegex(
        ValueError, "rollout_vanilla_v2_hbm_utilization"
    ):
      utils.resolve_max_device_size_gib(
          1.5, _create_mesh(), fixed_size_gib=1.0
      )

  @parameterized.parameters(
      ("TPU v5p", 95),
      ("TPU v5", 95),
      ("TPU v5e", 16),
      ("TPU v5 lite", 16),
      ("TPU v6e", 32),
      ("TPU v6 lite", 32),
      ("TPU v4", 32),
      ("TPU7x", 96),
      ("TPU v7", 96),
      ("TPU8x", 144),
      ("TPU v8i", 144),
  )
  def test_device_hbm_limit_bytes_returns_tpu_capacity(
      self, device_kind, expected_gib
  ):
    device = _FakeDevice(device_kind=device_kind)
    self.assertEqual(
        utils._device_hbm_limit_bytes(device),
        expected_gib * _GIB,
    )

  def test_device_hbm_limit_bytes_rejects_non_tpu_and_unknown_tpu(self):
    with self.assertRaisesRegex(ValueError, "unsupported device_kind"):
      utils._device_hbm_limit_bytes(_FakeDevice(device_kind="CPU"))
    with self.assertRaisesRegex(ValueError, "Unknown TPU device_kind"):
      utils._device_hbm_limit_bytes(_FakeDevice(device_kind="TPU v99"))

  @parameterized.parameters(True, False)
  def test_resolve_max_device_size_gib_falls_back_to_live_arrays(
      self, raise_on_stats
  ):
    mesh = _create_mesh((1,), ("tp",))
    device = _FakeDevice(
        stats=None, device_kind="TPU v6e", raise_on_stats=raise_on_stats
    )
    fake_data = mock.Mock(device=device, nbytes=4 * _GIB)
    fake_shard = mock.Mock(data=fake_data)
    fake_live_array = mock.Mock(
        is_deleted=lambda: False, addressable_shards=[fake_shard, fake_shard]
    )
    deleted_array = mock.Mock(
        is_deleted=lambda: True, addressable_shards=[fake_shard]
    )
    with (
        mock.patch.object(
            jax.sharding.Mesh,
            "local_devices",
            new_callable=mock.PropertyMock,
            return_value=[device],
        ),
        mock.patch.object(
            jax, "live_arrays", return_value=[fake_live_array, deleted_array]
        ),
    ):
      size_gib = utils.resolve_max_device_size_gib(0.5, mesh)
    # 0.5 * 32 GiB - 4 GiB (deduplicated across shards sharing buf_id) = 12 GiB.
    self.assertEqual(size_gib, 12.0)


class ConfigAndSamplingParamsTest(parameterized.TestCase):

  # Both geometries have 8 KiB pages: 16 tokens * (2 KV heads * 128 head dim)
  # * 2 bytes.
  _PAGE_BYTES = 16 * 2 * 128 * 2
  _FULL = datatypes.CacheGeometry(num_kv_heads=1, head_dim=128)
  _SLIDING = datatypes.CacheGeometry(
      num_kv_heads=1, head_dim=128, window_size=128
  )

  def _to_cache_config(
      self, rollout_config, mesh, geometries, max_device_size_gib=8.0
  ):
    scheduler_config = utils.to_scheduler_config(rollout_config, geometries)
    with mock.patch.object(
        utils,
        "resolve_max_device_size_gib",
        return_value=max_device_size_gib,
    ):
      return utils.to_cache_config(
          rollout_config, scheduler_config, jnp.bfloat16, mesh, geometries
      )

  def test_to_cache_config_wires_host_size_gib(self):
    cache_config = self._to_cache_config(
        common_configs.RolloutConfig(rollout_vanilla_v2_host_size_gib=2.5),
        _create_mesh((1,), ("tp",)),
        {"layer": self._FULL},
    )

    self.assertEqual(cache_config.max_device_size_gib, 8.0)
    self.assertEqual(cache_config.max_host_size_gib, 2.5)
    self.assertEqual(cache_config.dtype, jnp.bfloat16)
    self.assertIsNone(cache_config.max_window_pages)

  def test_to_cache_config_passes_fixed_device_size(self):
    mesh = _create_mesh((1,), ("tp",))
    geometries = {"layer": self._FULL}
    rollout_config = common_configs.RolloutConfig(
        rollout_vanilla_v2_device_size_gib=5.25
    )
    scheduler_config = utils.to_scheduler_config(rollout_config, geometries)
    with mock.patch.object(
        utils, "resolve_max_device_size_gib", return_value=5.25
    ) as resolve:
      cache_config = utils.to_cache_config(
          rollout_config, scheduler_config, jnp.bfloat16, mesh, geometries
      )

    resolve.assert_called_once_with(
        rollout_config.rollout_vanilla_v2_hbm_utilization,
        mesh,
        fixed_size_gib=5.25,
    )
    self.assertEqual(cache_config.max_device_size_gib, 5.25)

  @parameterized.parameters(-1.0, float("inf"), float("nan"), True, "4")
  def test_rollout_config_rejects_invalid_device_size_gib(self, value):
    with self.assertRaisesRegex(
        ValueError, "rollout_vanilla_v2_device_size_gib"
    ):
      common_configs.RolloutConfig(rollout_vanilla_v2_device_size_gib=value)

  @parameterized.parameters(2, np.float32(2.0), np.int64(2))
  def test_rollout_config_normalizes_device_size_gib_to_float(self, value):
    config = common_configs.RolloutConfig(
        rollout_vanilla_v2_device_size_gib=value
    )
    self.assertIs(type(config.rollout_vanilla_v2_device_size_gib), float)
    self.assertEqual(config.rollout_vanilla_v2_device_size_gib, 2.0)

  def test_to_cache_config_splits_host_size_gib_across_dp_ranks(self):
    cache_config = self._to_cache_config(
        common_configs.RolloutConfig(rollout_vanilla_v2_host_size_gib=10.0),
        _create_mesh((4, 1), ("dp", "tp")),
        {"layer": self._FULL},
    )

    self.assertEqual(cache_config.max_device_size_gib, 8.0)
    self.assertEqual(cache_config.max_host_size_gib, 2.5)

  # With 4 running sequences, a 64-token prefill past the 128-token window
  # spans 12 pages, plus one, so the sliding cache needs 4 * 13 = 52.
  _SLIDING_PAGES = 4 * 13

  def _sliding_window_limits(self, num_equal_split_pages):
    """Returns the page limits for an equal split of `num_equal_split_pages`."""
    rollout_config = common_configs.RolloutConfig(
        rollout_vanilla_v2_use_full_kv_cache_for_sliding_window=False,
        rollout_vanilla_v2_max_num_seqs=4,
        rollout_vanilla_v2_chunked_prefill_length=64,
        rollout_vanilla_v2_max_num_batched_tokens=64,
        rollout_vanilla_v2_host_size_gib=10 * 2 * self._PAGE_BYTES / _GIB,
    )
    geometries = {"full": self._FULL, "sliding": self._SLIDING}
    mesh = _create_mesh((1,), ("tp",))
    cache_config = self._to_cache_config(
        rollout_config,
        mesh,
        geometries,
        max_device_size_gib=num_equal_split_pages * 2 * self._PAGE_BYTES / _GIB,
    )
    self.assertEqual(
        cache_config.max_window_pages, {128: self._SLIDING_PAGES}
    )
    return _compute_page_limits(cache_config, geometries)

  def test_to_cache_config_small_cache_keeps_the_equal_split(self):
    # Up to the 52 pages the windows need, capping the sliding cache would
    # leave the full cache no more than the equal split.
    for num_equal_split_pages in (1, 40, self._SLIDING_PAGES):
      with self.subTest(num_equal_split_pages=num_equal_split_pages):
        equal_split = (num_equal_split_pages, 10)
        self.assertEqual(
            self._sliding_window_limits(num_equal_split_pages),
            {self._FULL: equal_split, self._SLIDING: equal_split},
        )

  def test_to_cache_config_large_cache_gives_sliding_windows_what_they_need(
      self,
  ):
    for num_equal_split_pages in (self._SLIDING_PAGES + 1, 1000):
      with self.subTest(num_equal_split_pages=num_equal_split_pages):
        # The sliding cache gets only the device pages its windows need, the
        # full cache gets the rest of the device budget, and host pages stay
        # split equally.
        self.assertEqual(
            self._sliding_window_limits(num_equal_split_pages),
            {
                self._FULL: (
                    2 * num_equal_split_pages - self._SLIDING_PAGES,
                    10,
                ),
                self._SLIDING: (self._SLIDING_PAGES, 10),
            },
        )

  def test_to_scheduler_config_truncates_chunked_prefill_to_sliding_window(self):
    rollout_config = common_configs.RolloutConfig(
        rollout_vanilla_v2_chunked_prefill_length=32
    )
    geometries = {
        "full": datatypes.CacheGeometry(num_kv_heads=1, head_dim=1),
        "sliding": datatypes.CacheGeometry(
            num_kv_heads=1, head_dim=1, window_size=12
        ),
    }

    scheduler_config = utils.to_scheduler_config(rollout_config, geometries)

    self.assertEqual(scheduler_config.max_chunked_prefill_length, 8)

  def test_verify_sampling_params_top_k_over_max_top_k_raises(self):
    rollout_config = common_configs.RolloutConfig(top_k=4)
    utils.verify_sampling_params(
        "fits",
        request_lib.SamplingParams(max_tokens=8, top_k=4),
        rollout_config,
    )

    with self.assertRaisesRegex(ValueError, "max_top_k"):
      utils.verify_sampling_params(
          "0",
          request_lib.SamplingParams(max_tokens=8, top_k=5),
          rollout_config,
      )

  def test_verify_sampling_params_any_top_k_allowed_without_max_top_k(self):
    rollout_config = common_configs.RolloutConfig(top_k=None)
    utils.verify_sampling_params(
        "0",
        request_lib.SamplingParams(max_tokens=8, top_k=1000),
        rollout_config,
    )

  @parameterized.named_parameters(
      ("zero_max_tokens", dict(max_tokens=0), "max_tokens"),
      (
          "negative_temperature",
          dict(max_tokens=8, temperature=-0.1),
          "temperature",
      ),
      ("zero_top_p", dict(max_tokens=8, top_p=0.0), "top_p"),
      ("top_p_over_one", dict(max_tokens=8, top_p=1.5), "top_p"),
      ("beam_size", dict(max_tokens=8, beam_size=2), "beam_size"),
      (
          "routed_experts",
          dict(max_tokens=8, return_routed_experts=True),
          "routed_experts",
      ),
      (
          "routed_experts_prompt_start",
          dict(max_tokens=8, routed_experts_prompt_start=1),
          "routed_experts_prompt_start",
      ),
      ("logprobs", dict(max_tokens=8, return_logprobs=True), "return_logprobs"),
      ("logits", dict(max_tokens=8, return_logits=True), "return_logits"),
  )
  def test_verify_sampling_params_unsupported_raises(
      self, sampling_kwargs, message
  ):
    with self.assertRaisesRegex(ValueError, message):
      utils.verify_sampling_params(
          "0",
          request_lib.SamplingParams(**sampling_kwargs),
          common_configs.RolloutConfig(),
      )

  def test_verify_sampling_params_must_match_configured_outputs(self):
    rollout_config = common_configs.RolloutConfig(
        return_logprobs=True, return_logits=True
    )
    utils.verify_sampling_params(
        "fits",
        request_lib.SamplingParams(
            max_tokens=8, return_logprobs=True, return_logits=True
        ),
        rollout_config,
    )

    with self.assertRaisesRegex(ValueError, "return_logprobs"):
      utils.verify_sampling_params(
          "0",
          request_lib.SamplingParams(max_tokens=8, return_logits=True),
          rollout_config,
      )

  @parameterized.named_parameters(
      ("some", True, 7, 7),
      ("vocab_size", True, 16, 16),
      ("every_token", True, -1, 16),
      ("none", True, 0, 0),
      ("none_without_return_logprobs", False, 0, 0),
  )
  def test_to_model_runner_config_resolves_num_top_logprobs(
      self, return_logprobs, num_top_logprobs, expected
  ):
    rollout_config = common_configs.RolloutConfig(
        return_logprobs=return_logprobs,
        rollout_vanilla_v2_num_top_logprobs=num_top_logprobs,
    )

    config = utils.to_model_runner_config(
        rollout_config,
        jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",)),
        16,
    )

    self.assertEqual(config.num_top_logprobs, expected)

  @parameterized.named_parameters(("some", 7), ("every_token", -1))
  def test_to_model_runner_config_top_logprobs_without_return_logprobs_raises(
      self, num_top_logprobs
  ):
    rollout_config = common_configs.RolloutConfig(
        rollout_vanilla_v2_num_top_logprobs=num_top_logprobs
    )

    with self.assertRaisesRegex(ValueError, "requires return_logprobs"):
      utils.to_model_runner_config(
          rollout_config,
          jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",)),
          16,
      )

  def test_to_model_runner_config_top_logprobs_above_vocab_size_raises(self):
    rollout_config = common_configs.RolloutConfig(
        return_logprobs=True, rollout_vanilla_v2_num_top_logprobs=17
    )

    with self.assertRaisesRegex(ValueError, "vocabulary size"):
      utils.to_model_runner_config(
          rollout_config,
          jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",)),
          16,
      )


class DPRanksTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="dp_and_tp",
          shape=(2, 2),
          axis_names=("dp", "tp"),
          expected_device_ids=((0, 1), (2, 3)),
      ),
      # A rank's devices run along "tp", wherever it is in the mesh.
      dict(
          testcase_name="tp_first",
          shape=(2, 2),
          axis_names=("tp", "dp"),
          expected_device_ids=((0, 2), (1, 3)),
      ),
      # The DP axes ("dp" and "fsdp") index the ranks, in mesh order.
      dict(
          testcase_name="two_dp_axes",
          shape=(2, 2),
          axis_names=("dp", "fsdp"),
          expected_device_ids=((0,), (1,), (2,), (3,)),
      ),
      dict(
          testcase_name="tp_only",
          shape=(4,),
          axis_names=("tp",),
          expected_device_ids=((0, 1, 2, 3),),
      ),
  )
  def test_dp_ranks(self, shape, axis_names, expected_device_ids):
    devices = jax.devices()
    ranks = utils.dp_ranks(_create_mesh(shape, axis_names))

    self.assertEqual(
        tuple(tuple(r.devices.flat) for r in ranks),
        tuple(tuple(devices[i] for i in ids) for ids in expected_device_ids),
    )
    for r in ranks:
      self.assertEqual(r.axis_names, ("tp",))

  def test_stitch_and_split_physical_pages_single_rank(self):
    mesh = _create_mesh((1,), ("tp",))
    pages = {"layer_0": jnp.zeros((2, 4, 2, 1, 8), dtype=jnp.float32)}
    stitched = utils.stitch_physical_pages(mesh, [pages])
    np.testing.assert_array_equal(stitched["layer_0"], pages["layer_0"])
    (split_rank,) = utils.split_physical_pages(stitched, [pages])
    np.testing.assert_array_equal(split_rank["layer_0"], pages["layer_0"])

  def test_stitch_and_split_physical_pages_multiple_ranks(self):
    mesh = _create_mesh((2,), ("dp",))
    rank_pages = []
    for r, rank_mesh in enumerate(utils.dp_ranks(mesh)):
      sharding = jax.sharding.NamedSharding(
          rank_mesh,
          jax.sharding.PartitionSpec(),
      )
      arr = jax.device_put(
          jnp.full((2, 4, 2, 1, 8), r + 1, dtype=jnp.float32), sharding
      )
      rank_pages.append({"layer_0": arr})

    stitched = utils.stitch_physical_pages(mesh, rank_pages)
    self.assertEqual(stitched["layer_0"].shape, (4, 4, 2, 1, 8))
    np.testing.assert_array_equal(stitched["layer_0"][:2], 1.0)
    np.testing.assert_array_equal(stitched["layer_0"][2:], 2.0)

    split_ranks = utils.split_physical_pages(stitched, rank_pages)
    self.assertLen(split_ranks, 2)
    for r, (split_rank, orig_rank) in enumerate(
        zip(split_ranks, rank_pages)
    ):
      self.assertEqual(
          split_rank["layer_0"].shape, orig_rank["layer_0"].shape
      )
      self.assertEqual(
          split_rank["layer_0"].sharding, orig_rank["layer_0"].sharding
      )
      np.testing.assert_array_equal(split_rank["layer_0"], r + 1)
if __name__ == "__main__":
  absltest.main()
