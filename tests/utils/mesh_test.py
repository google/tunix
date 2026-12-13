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

import typing
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from tunix.common import configs
from tunix.utils import mesh


class MeshUtilsTest(absltest.TestCase):

  def test_device_host_key_prefers_slice_and_process_metadata(self):
    class FakeDevice:

      def __init__(self):
        self.slice_index = 4
        self.process_index = 7

    self.assertEqual(mesh.device_host_key(FakeDevice()), (4, 7))

  def test_device_host_key_uses_process_index_without_slice_index(self):
    class FakeDevice:

      def __init__(self):
        self.process_index = 9

    self.assertEqual(mesh.device_host_key(FakeDevice()), (None, 9))

  def test_device_host_key_ignores_task_id_attribute(self):
    class FakeDevice:

      def __init__(self):
        self.slice_index = 4
        self.process_index = 7
        self.task_id = 9  # Must be ignored; only process_index identifies host.

    self.assertEqual(mesh.device_host_key(FakeDevice()), (4, 7))

  def test_device_host_key_parses_slice_from_attr_logical_task_from_repr(self):
    class FakeDevice:

      def __init__(self):
        self.slice_index = 4  # Keep it different from repr on purpose
        self.process_index = 0
        self.task_id = 0

      def __repr__(self):
        return (
            "device(0,TPU_DEVICE,coords=[0,0,0,0],logical_task=11,"
            "slice=3,default_mem=device,mem_spaces=3)"
        )

    with mock.patch.object(
        mesh.topology, "_is_pathways_backend_used", return_value=True
    ):
      self.assertEqual(mesh.device_host_key(FakeDevice()), (4, 11))

  def test_device_host_key_returns_none_without_task_metadata(self):
    class FakeDevice:
      pass

    self.assertIsNone(mesh.device_host_key(FakeDevice()))

  def test_device_slice_id_uses_slice_index_only(self):
    class SliceIndexDevice:

      def __init__(self):
        self.slice_index = 4

    self.assertEqual(mesh.device_slice_id(SliceIndexDevice()), 4)
    self.assertIsNone(mesh.device_slice_id(object()))

  def test_normalize_allocation_policy_validates_and_uppercases(self):
    self.assertEqual(mesh.normalize_allocation_policy(None), "COMPACT")
    self.assertEqual(mesh.normalize_allocation_policy("compact"), "COMPACT")
    self.assertEqual(
        mesh.normalize_allocation_policy("performance"), "PERFORMANCE"
    )
    with self.assertRaisesRegex(ValueError, "allocation_policy must be one of"):
      mesh.normalize_allocation_policy("bogus")

  def test_group_devices_by_slice_preserves_first_seen_order(self):
    class FakeDevice:

      def __init__(self, device_id, slice_index):
        self.id = device_id
        self.slice_index = slice_index

    grouped = mesh.group_devices_by_slice([
        FakeDevice(0, 2),
        FakeDevice(1, 2),
        FakeDevice(2, 1),
        FakeDevice(3, 1),
    ])

    self.assertEqual(
        [[device.id for device in group] for group in grouped], [[0, 1], [2, 3]]  # pyrefly: ignore[not-iterable]
    )

  def test_group_devices_by_slice_treats_missing_metadata_as_one_slice(self):
    class FakeDevice:

      def __init__(self, device_id):
        self.id = device_id

    grouped = mesh.group_devices_by_slice([
        FakeDevice(0),
        FakeDevice(1),
    ])

    self.assertEqual(
        [[device.id for device in group] for group in grouped], [[0, 1]]  # pyrefly: ignore[not-iterable]
    )

  def test_partition_devices_by_host_groups_and_sorts_by_slice_then_host(self):
    class FakeDevice:

      def __init__(self, device_id, slice_index, process_index):
        self.id = device_id
        self.slice_index = slice_index
        self.process_index = process_index

    groups = mesh._partition_devices_by_host([
        FakeDevice(3, 1, 1),
        FakeDevice(2, 1, 0),
        FakeDevice(1, 0, 1),
        FakeDevice(0, 0, 0),
    ])

    self.assertEqual(
        [[device.id for device in group] for group in groups],  # pyrefly: ignore[not-iterable]
        [[0], [1], [2], [3]],
    )

  def test_partition_devices_by_host_returns_none_without_metadata(self):
    class FakeDevice:
      pass

    self.assertIsNone(mesh._partition_devices_by_host([FakeDevice()]))

  def test_candidate_uses_whole_chips_requires_all_cores(self):
    class FakeDevice:

      def __init__(self, device_id, coords, core_on_chip):
        self.id = device_id
        self.coords = coords
        self.core_on_chip = core_on_chip

    topology = mesh.get_coord_topology([
        FakeDevice(0, (0, 0, 0), 0),
        FakeDevice(1, (0, 0, 0), 1),
        FakeDevice(2, (1, 0, 0), 0),
        FakeDevice(3, (1, 0, 0), 1),
    ])

    self.assertFalse(
        mesh.candidate_uses_whole_chips(
            topology,  # pyrefly: ignore[bad-argument-type]
            [(0, 0, 0, 0), (1, 0, 0, 0)],
        )
    )
    self.assertTrue(
        mesh.candidate_uses_whole_chips(
            topology,  # pyrefly: ignore[bad-argument-type]
            [(0, 0, 0, 0), (0, 0, 0, 1), (1, 0, 0, 0), (1, 0, 0, 1)],
        )
    )

  def test_candidate_uses_whole_chips_ignores_plain_coords_without_core_axis(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords

    topology = mesh.get_coord_topology([
        FakeDevice(0, (0, 0, 0)),
        FakeDevice(1, (0, 0, 1)),
    ])

    self.assertTrue(
        mesh.candidate_uses_whole_chips(
            topology,  # pyrefly: ignore[bad-argument-type]
            [(0, 0, 0)],
        )
    )

  def test_infer_core_on_chip_count_counts_cores_per_chip(self):
    class FakeDevice:

      def __init__(self, coords, core_on_chip):
        self.coords = coords
        self.core_on_chip = core_on_chip

    # Two chips, each exposing cores 0 and 1 -> 2 cores per chip.
    devices = [
        FakeDevice((0, 0, 0), 0),
        FakeDevice((0, 0, 0), 1),
        FakeDevice((1, 0, 0), 0),
        FakeDevice((1, 0, 0), 1),
    ]
    self.assertEqual(mesh.infer_core_on_chip_count(devices), 2)

  def test_infer_core_on_chip_count_returns_one_for_single_core(self):
    class FakeDevice:

      def __init__(self, coords):
        self.coords = coords
        self.core_on_chip = 0

    self.assertEqual(mesh.infer_core_on_chip_count([FakeDevice((0, 0, 0))]), 1)

  def test_infer_core_on_chip_count_returns_none_without_core_metadata(self):
    class FakeDevice:

      def __init__(self, coords):
        self.coords = coords

    self.assertIsNone(mesh.infer_core_on_chip_count([FakeDevice((0, 0, 0))]))

  def test_get_coord_topology_builds_bounding_box(self):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords

    fake_devices = [
        FakeDevice(0, (2, 1, 0)),
        FakeDevice(1, (3, 1, 0)),
        FakeDevice(2, (2, 2, 0)),
        FakeDevice(3, (3, 2, 0)),
    ]

    topology = mesh.get_coord_topology(fake_devices)

    self.assertIsNotNone(topology)
    self.assertEqual(topology.num_dims, 3)
    self.assertEqual(topology.max_shape, (2, 2, 1))
    self.assertEqual(
        topology.all_coords, ((2, 1, 0), (3, 1, 0), (2, 2, 0), (3, 2, 0))
    )

  def test_get_coord_topology_rejects_duplicate_coords(self):
    class FakeDevice:

      def __init__(self, coords):
        self.coords = coords

    fake_devices = [FakeDevice((0, 0, 0)), FakeDevice((0, 0, 0))]

    self.assertIsNone(mesh.get_coord_topology(fake_devices))

  def test_get_coord_topology_uses_core_on_chip_to_disambiguate_devices(self):
    class FakeDevice:

      def __init__(self, coords, core_on_chip):
        self.coords = coords
        self.core_on_chip = core_on_chip

    fake_devices = [
        FakeDevice((0, 0, 0), 0),
        FakeDevice((0, 0, 0), 1),
    ]

    topology = mesh.get_coord_topology(fake_devices)

    self.assertIsNotNone(topology)
    self.assertEqual(topology.all_coords, ((0, 0, 0, 0), (0, 0, 0, 1)))
    self.assertTrue(topology.has_core_on_chip_dimension)

  def test_get_coord_topology_marks_plain_coords_without_core_axis(self):
    class FakeDevice:

      def __init__(self, coords):
        self.coords = coords

    topology = mesh.get_coord_topology(
        [FakeDevice((0, 0, 0)), FakeDevice((0, 0, 1))]
    )

    self.assertIsNotNone(topology)
    self.assertFalse(topology.has_core_on_chip_dimension)

  def test_get_coord_topology_rejects_empty_device_list(self):
    self.assertIsNone(mesh.get_coord_topology([]))

  def test_get_coord_topology_rejects_mismatched_coord_dimensions(self):
    class FakeDevice:

      def __init__(self, coords):
        self.coords = coords

    fake_devices = [FakeDevice((0, 0, 0)), FakeDevice((0, 0, 0, 1))]

    self.assertIsNone(mesh.get_coord_topology(fake_devices))

  def test_summarize_devices_for_logging_includes_id_coords_and_host(self):
    class FakeDevice:

      def __init__(self, device_id, coords, process_index, slice_index):
        self.id = device_id
        self.coords = coords
        self.process_index = process_index
        self.slice_index = slice_index

    self.assertEqual(
        mesh.summarize_devices_for_logging([FakeDevice(11, (1, 2, 0), 5, 6)]),
        [{"id": 11, "coords": (1, 2, 0), "host": (6, 5)}],
    )

  def test_summarize_devices_for_logging_debug_includes_raw_core_on_chip(self):
    class FakeDevice:

      def __init__(self):
        self.id = 11
        self.coords = (1, 2, 0)
        self.core_on_chip = 1
        self.process_index = 5
        self.slice_index = 7

    self.assertEqual(
        mesh.summarize_devices_for_logging([FakeDevice()], debug=True),
        [{"id": 11, "coords": (1, 2, 0), "core_on_chip": 1, "host": (7, 5)}],
    )

  def test_summarize_devices_for_logging_respects_limit(self):
    class FakeDevice:

      def __init__(self, device_id):
        self.id = device_id
        self.coords = (device_id, 0, 0)

    summaries = mesh.summarize_devices_for_logging(
        [FakeDevice(0), FakeDevice(1), FakeDevice(2)], limit=2
    )
    self.assertEqual([s["id"] for s in summaries], [0, 1])

  def test_allocate_named_mesh_device_slices_ignores_host_groups_when_coord_allocation_fails(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, process_index, coords, core_on_chip):
        self.id = device_id
        self.process_index = process_index
        self.coords = coords
        self.core_on_chip = core_on_chip
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for process_index, z in ((0, 0), (1, 1)):
      for x in range(2):
        for y in range(2):
          for core_on_chip in (0, 1):
            fake_devices.append(
                FakeDevice(device_id, process_index, (x, y, z), core_on_chip)
            )
            device_id += 1

    with self.assertRaisesRegex(
        ValueError,
        "coord-based allocation could not construct a valid box",
    ):
      with mock.patch.object(
          mesh, "_allocate_devices_by_coords", return_value=(None, None)
      ):
        mesh.allocate_named_mesh_device_slices(
            [("actor", 8)],
            devices=fake_devices,
        )

  def test_divisors_returns_sorted_unique_factors(self):
    self.assertEqual(mesh._divisors(12), [1, 2, 3, 4, 6, 12])

  def test_enumerate_box_shapes_returns_shapes_with_requested_volume(self):
    self.assertEqual(
        mesh._enumerate_box_shapes(4, (4, 2, 2)),
        [(1, 2, 2), (2, 1, 2), (2, 2, 1), (4, 1, 1)],
    )

  def test_coord_box_score_prefers_more_compact_shapes(self):
    compact_score = mesh._coord_box_score((0, 0, 0), (2, 2, 1))
    stretched_score = mesh._coord_box_score((0, 0, 0), (1, 4, 1))

    self.assertLess(compact_score, stretched_score)

  def test_split_coord_region_returns_x_y_z_remainders(self):
    region = mesh.CoordRegion((0, 0, 0), (16, 16, 16))

    self.assertEqual(
        mesh._split_coord_region(region, (0, 0, 0), (4, 4, 8)),
        (
            mesh.CoordRegion((4, 0, 0), (12, 16, 16)),
            mesh.CoordRegion((0, 4, 0), (4, 12, 16)),
            mesh.CoordRegion((0, 0, 8), (4, 4, 8)),
        ),
    )

  def test_coord_box_score_prioritizes_x_then_y_then_z_start_order(self):
    first = mesh._coord_box_score((0, 0, 0, 0), (2, 1, 1, 2))
    next_in_x = mesh._coord_box_score((2, 0, 0, 0), (2, 1, 1, 2))
    next_in_y = mesh._coord_box_score((0, 1, 0, 0), (2, 1, 1, 2))
    next_in_z = mesh._coord_box_score((0, 0, 1, 0), (2, 1, 1, 2))

    self.assertLess(first, next_in_x)
    self.assertLess(next_in_x, next_in_y)
    self.assertLess(next_in_y, next_in_z)

  def test_split_coord_region_accounts_for_non_origin_allocated_start(self):
    region = mesh.CoordRegion((0, 0, 0), (16, 16, 16))

    self.assertEqual(
        mesh._split_coord_region(region, (4, 4, 4), (4, 4, 8)),
        (
            mesh.CoordRegion((0, 0, 0), (4, 16, 16)),
            mesh.CoordRegion((8, 0, 0), (8, 16, 16)),
            mesh.CoordRegion((4, 0, 0), (4, 4, 16)),
            mesh.CoordRegion((4, 8, 0), (4, 8, 16)),
            mesh.CoordRegion((4, 4, 0), (4, 4, 4)),
            mesh.CoordRegion((4, 4, 12), (4, 4, 4)),
        ),
    )

  def test_device_mesh_coords_appends_core_on_chip_when_present(self):
    class FakeDevice:

      def __init__(self):
        self.coords = (1, 2, 0)
        self.core_on_chip = 1

    self.assertEqual(
        mesh.device_mesh_coords(FakeDevice()),
        (1, 2, 0, 1),
    )

  def test_device_mesh_coords_returns_none_without_coords(self):
    class FakeDevice:
      pass

    self.assertIsNone(mesh.device_mesh_coords(FakeDevice()))

  def test_allocate_devices_by_coords_supports_edge_family_3d_coords_with_trailing_singleton(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords, process_index):
        self.id = device_id
        self.coords = coords
        self.process_index = process_index
        self.core_on_chip = 0
        self.device_kind = "TPU v5 lite"

    fake_devices = []
    device_id = 0
    for y in range(4):
      for x in range(4):
        fake_devices.append(FakeDevice(device_id, (x, y, 0), 0))
        device_id += 1

    allocated, _ = mesh._allocate_devices_by_coords(fake_devices, 8)

    self.assertEqual(
        [device.id for device in allocated], [0, 1, 4, 5, 8, 9, 12, 13]  # pyrefly: ignore[not-iterable]
    )

  def test_allocate_devices_by_coords_supports_edge_family_2d_subslice(self):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.process_index = 0
        self.slice_index = 0
        self.device_kind = "TPU v5e"

    fake_devices = [
        FakeDevice(0, (0, 0)),
        FakeDevice(1, (1, 0)),
        FakeDevice(2, (0, 1)),
        FakeDevice(3, (1, 1)),
    ]

    allocated, _ = mesh._allocate_devices_by_coords(fake_devices, 2)

    self.assertEqual([device.id for device in allocated], [0, 1])  # pyrefly: ignore[not-iterable]

  def test_allocate_named_mesh_device_slices_prefers_coord_boxes(self):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords

    fake_devices = [
        FakeDevice(0, (0, 0, 0, 0)),
        FakeDevice(1, (0, 0, 0, 1)),
        FakeDevice(2, (1, 0, 0, 0)),
        FakeDevice(3, (1, 0, 0, 1)),
        FakeDevice(4, (2, 0, 0, 0)),
        FakeDevice(5, (2, 0, 0, 1)),
        FakeDevice(6, (3, 0, 0, 0)),
        FakeDevice(7, (3, 0, 0, 1)),
        FakeDevice(8, (0, 1, 0, 0)),
        FakeDevice(9, (0, 1, 0, 1)),
        FakeDevice(10, (1, 1, 0, 0)),
        FakeDevice(11, (1, 1, 0, 1)),
        FakeDevice(12, (2, 1, 0, 0)),
        FakeDevice(13, (2, 1, 0, 1)),
        FakeDevice(14, (3, 1, 0, 0)),
        FakeDevice(15, (3, 1, 0, 1)),
    ]

    allocated = mesh.allocate_named_mesh_device_slices(
        [("actor", 8)],
        devices=fake_devices,
    )

    self.assertEqual(
        [device.id for device in allocated["actor"]],
        [0, 1, 8, 9, 2, 3, 10, 11],
    )

  def test_allocate_devices_by_coords_uses_core_on_chip_dimension(self):
    class FakeDevice:

      def __init__(self, device_id, coords, core_on_chip):
        self.id = device_id
        self.coords = coords
        self.core_on_chip = core_on_chip
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(4):
      for y in range(4):
        for z in range(2):
          for core_on_chip in (0, 1):
            fake_devices.append(FakeDevice(device_id, (x, y, z), core_on_chip))
            device_id += 1

    allocated, _ = mesh._allocate_devices_by_coords(fake_devices, 8)

    self.assertEqual(
        [device.id for device in allocated],  # pyrefly: ignore[not-iterable]
        [0, 1, 4, 5, 16, 17, 20, 21],
    )

  def test_allocate_devices_by_coords_returns_none_without_coord_topology(self):
    class FakeDevice:

      def __init__(self, process_index):
        self.process_index = process_index

    self.assertEqual(
        mesh._allocate_devices_by_coords([FakeDevice(0), FakeDevice(0)], 2),
        (None, None),
    )

  def test_find_best_candidate_coords_does_not_fallback_when_candidate_shapes_empty(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords

    fake_devices = [
        FakeDevice(0, (0, 0, 0)),
        FakeDevice(1, (1, 0, 0)),
        FakeDevice(2, (0, 1, 0)),
        FakeDevice(3, (1, 1, 0)),
    ]

    coord_topology = mesh.get_coord_topology(fake_devices)

    self.assertIsNotNone(coord_topology)
    self.assertIsNone(
        mesh.find_best_candidate_coords(
            coord_topology,
            4,
            candidate_shapes=[],
        )
    )

  def test_allocate_devices_by_coords_rejects_unsupported_generic_fish_box(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(4):
      for y in range(4):
        for z in range(8):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    allocated, _ = mesh._allocate_devices_by_coords(fake_devices, 48)

    self.assertIsNone(allocated)

  def test_allocate_devices_by_coords_returns_best_contiguous_box(self):
    class FakeDevice:

      def __init__(self, device_id, coords, process_index):
        self.id = device_id
        self.coords = coords
        self.process_index = process_index

    fake_devices = [
        FakeDevice(0, (0, 0, 0), 0),
        FakeDevice(1, (1, 0, 0), 0),
        FakeDevice(2, (0, 1, 0), 0),
        FakeDevice(3, (1, 1, 0), 0),
        FakeDevice(4, (2, 0, 0), 1),
        FakeDevice(5, (3, 0, 0), 1),
        FakeDevice(6, (2, 1, 0), 1),
        FakeDevice(7, (3, 1, 0), 1),
    ]

    allocated, _ = mesh._allocate_devices_by_coords(fake_devices, 4)

    self.assertEqual([device.id for device in allocated], [0, 1, 2, 3])  # pyrefly: ignore[not-iterable]

  def test_allocate_devices_by_coords_prefers_more_cubical_supported_shape(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(4):
      for y in range(8):
        for z in range(16):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    allocated, _ = mesh._allocate_devices_by_coords(fake_devices, 256)

    allocated_coords = [device.coords for device in allocated]  # pyrefly: ignore[not-iterable]
    mins = tuple(
        min(coords[dim] for coords in allocated_coords) for dim in range(3)
    )
    maxs = tuple(
        max(coords[dim] for coords in allocated_coords) for dim in range(3)
    )

    self.assertLen(allocated, 256)
    self.assertEqual(mins, (0, 0, 0))
    self.assertEqual(maxs, (3, 7, 7))

  def test_allocate_devices_by_coords_compact_policy_prefers_simpler_remainder(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(16):
      for y in range(16):
        for z in range(16):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    allocated, _ = mesh._allocate_devices_by_coords(
        fake_devices,
        512,
        allocation_policy="COMPACT",
    )

    allocated_coords = [device.coords for device in allocated]  # pyrefly: ignore[not-iterable]
    mins = tuple(
        min(coords[dim] for coords in allocated_coords) for dim in range(3)
    )
    maxs = tuple(
        max(coords[dim] for coords in allocated_coords) for dim in range(3)
    )

    self.assertLen(allocated, 512)
    self.assertEqual(mins, (0, 0, 0))
    self.assertEqual(maxs, (3, 7, 15))

  def test_allocate_devices_tracks_remaining_coord_regions(self):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(16):
      for y in range(16):
        for z in range(16):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    allocated, next_state = mesh.allocate_devices(
        128,
        devices=fake_devices,
        return_state=True,
    )

    allocated_coords = [device.coords for device in allocated]

    self.assertEqual(
        next_state.remaining_coord_regions_by_slice,
        {
            None: (
                mesh.CoordRegion((4, 0, 0), (12, 16, 16)),
                mesh.CoordRegion((0, 4, 0), (4, 12, 16)),
                mesh.CoordRegion((0, 0, 8), (4, 4, 8)),
            )
        },
    )
    self.assertEqual(
        (
            tuple(
                min(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
            tuple(
                max(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
        ),
        ((0, 0, 0), (3, 3, 7)),
    )

  def test_allocate_devices_small_tpu7_request_stays_within_one_host(self):
    class FakeDevice:

      def __init__(self, device_id, coords, core_on_chip, process_index):
        self.id = device_id
        self.coords = coords
        self.core_on_chip = core_on_chip
        self.process_index = process_index
        self.slice_index = 0
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for z in range(4):
      for y in range(4):
        for x in range(4):
          process_index = x // 2 + 2 * (y // 2) + 4 * z
          for core_on_chip in (0, 1):
            fake_devices.append(
                FakeDevice(device_id, (x, y, z), core_on_chip, process_index)
            )
            device_id += 1

    actor_devices, next_state = mesh.allocate_devices(
        4,
        devices=fake_devices,
        mesh_name="actor_model_config",
        return_state=True,
    )

    self.assertEqual([device.id for device in actor_devices], [0, 1, 2, 3])
    self.assertEqual(
        next_state.remaining_coord_regions_by_slice[0][0],  # pyrefly: ignore[unsupported-operation]
        mesh.CoordRegion((0, 1, 0, 0), (2, 1, 1, 2)),
    )

    rollout_devices, next_state = mesh.allocate_devices(
        4,
        allocation_state=next_state,
        mesh_name="rollout_model_config",
        return_state=True,
    )

    self.assertEqual([device.id for device in rollout_devices], [8, 9, 10, 11])
    self.assertNotIn(
        mesh.CoordRegion((0, 1, 0, 0), (2, 1, 1, 2)),
        next_state.remaining_coord_regions_by_slice[0],  # pyrefly: ignore[unsupported-operation]
    )

  def test_allocate_devices_prefers_smallest_remaining_coord_region_first(self):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(16):
      for y in range(16):
        for z in range(16):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    _, next_state = mesh.allocate_devices(
        128,
        devices=fake_devices,
        return_state=True,
    )
    allocated = mesh.allocate_devices(128, allocation_state=next_state)

    allocated_coords = [device.coords for device in allocated]
    self.assertEqual(
        (
            tuple(
                min(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
            tuple(
                max(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
        ),
        ((0, 0, 8), (3, 3, 15)),
    )

  def test_allocate_devices_matches_required_count_to_smallest_fitting_remaining_region(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(16):
      for y in range(16):
        for z in range(16):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    _, next_state = mesh.allocate_devices(
        128,
        devices=fake_devices,
        return_state=True,
    )
    allocated = mesh.allocate_devices(576, allocation_state=next_state)

    allocated_coords = [device.coords for device in allocated]
    self.assertEqual(
        (
            tuple(
                min(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
            tuple(
                max(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
        ),
        ((0, 4, 0), (3, 15, 11)),
    )

  def test_allocate_devices_performance_policy_prefers_more_cubical_shape(self):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(16):
      for y in range(16):
        for z in range(16):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    _, next_state = mesh.allocate_devices(
        128,
        devices=fake_devices,
        allocation_policy="PERFORMANCE",
        return_state=True,
    )
    allocated = mesh.allocate_devices(512, allocation_state=next_state)

    allocated_coords = [device.coords for device in allocated]
    self.assertEqual(
        (
            tuple(
                min(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
            tuple(
                max(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
        ),
        ((4, 0, 0), (11, 7, 7)),
    )

  def test_allocate_devices_compact_policy_prefers_smallest_fitting_region(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, coords):
        self.id = device_id
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = []
    device_id = 0
    for x in range(16):
      for y in range(16):
        for z in range(16):
          fake_devices.append(FakeDevice(device_id, (x, y, z)))
          device_id += 1

    _, next_state = mesh.allocate_devices(
        128,
        devices=fake_devices,
        allocation_policy="COMPACT",
        return_state=True,
    )
    allocated = mesh.allocate_devices(512, allocation_state=next_state)

    allocated_coords = [device.coords for device in allocated]
    self.assertEqual(
        (
            tuple(
                min(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
            tuple(
                max(coords[dim] for coords in allocated_coords)
                for dim in range(3)
            ),
        ),
        ((0, 4, 0), (3, 11, 15)),
    )

  def test_allocate_devices_rejects_mismatched_policy_for_existing_state(self):
    fake_devices = [object(), object()]

    with mock.patch.object(
        mesh,
        "_allocate_devices_by_coords",
        return_value=([fake_devices[0]], None),
    ):
      _, state = mesh.allocate_devices(
          1,
          devices=fake_devices,
          allocation_policy="COMPACT",
          return_state=True,
      )

    with self.assertRaisesRegex(
        ValueError,
        "allocation_policy must match allocation_state.allocation_policy",
    ):
      mesh.allocate_devices(
          1,
          allocation_state=state,
          allocation_policy="PERFORMANCE",
      )

  def test_allocate_devices_allocates_single_mesh(self):
    fake_devices = [object(), object()]

    with mock.patch.object(
        mesh,
        "_allocate_devices_by_coords",
        return_value=(fake_devices, None),
    ) as allocate_mock:
      allocated = mesh.allocate_devices(2, devices=fake_devices)

    allocate_mock.assert_called_once_with(
        fake_devices,
        2,
        None,
        "COMPACT",
    )
    self.assertIs(allocated, fake_devices)

  def test_allocate_devices_prefers_coords_over_host_groups(self):
    class FakeDevice:

      def __init__(self, device_id, coords, process_index):
        self.id = device_id
        self.coords = coords
        self.process_index = process_index
        self.device_kind = "TPU v7"

    fake_devices = [
        FakeDevice(0, (0, 0, 0), 0),
        FakeDevice(1, (1, 0, 0), 0),
        FakeDevice(2, (0, 1, 0), 0),
        FakeDevice(3, (1, 1, 0), 0),
        FakeDevice(4, (2, 0, 0), 1),
        FakeDevice(5, (3, 0, 0), 1),
        FakeDevice(6, (2, 1, 0), 1),
        FakeDevice(7, (3, 1, 0), 1),
    ]

    allocated = mesh.allocate_devices(4, devices=fake_devices)

    self.assertEqual([device.id for device in allocated], [0, 2, 1, 3])

  def test_allocate_devices_returns_updated_state_for_incremental_use(self):
    fake_devices = [object(), object(), object()]

    with mock.patch.object(
        mesh,
        "_allocate_devices_by_coords",
        side_effect=[(fake_devices[:1], None), (fake_devices[1:], None)],
    ):
      assigned_devices, next_state = mesh.allocate_devices(
          1,
          devices=fake_devices,
          return_state=True,
      )
      remaining_devices = list(next_state.remaining_devices)
      assigned_devices_2, final_state = mesh.allocate_devices(
          2,
          allocation_state=next_state,
          return_state=True,
      )

    self.assertEqual(assigned_devices, fake_devices[:1])
    self.assertEqual(remaining_devices, fake_devices[1:])
    self.assertEqual(assigned_devices_2, fake_devices[1:])
    self.assertEqual(list(final_state.remaining_devices), [])
    self.assertEqual(final_state.used_device_count, 3)

  def test_allocate_devices_raises_when_incremental_state_is_exhausted(self):
    allocation_state = mesh.DeviceAllocationState(
        remaining_devices=(),
        total_device_count=0,
    )

    with self.assertRaisesRegex(ValueError, "but only 0 remain available"):
      mesh.allocate_devices(1, allocation_state=allocation_state)

  def test_allocate_devices_rejects_devices_and_state_together(self):
    fake_devices = [object()]
    allocation_state = mesh.DeviceAllocationState(
        remaining_devices=tuple(fake_devices),
        total_device_count=1,
    )

    with self.assertRaisesRegex(
        ValueError,
        "Pass either devices or allocation_state to allocate_devices, not both",
    ):
      mesh.allocate_devices(
          1,
          devices=fake_devices,
          allocation_state=allocation_state,
      )

  def test_allocate_devices_prefers_single_slice_before_cross_slice(self):
    class FakeDevice:

      def __init__(self, device_id, slice_index, coords):
        self.id = device_id
        self.slice_index = slice_index
        self.coords = coords

    fake_devices = [
        FakeDevice(0, 0, (0, 0, 0)),
        FakeDevice(1, 0, (1, 0, 0)),
        FakeDevice(2, 0, (2, 0, 0)),
        FakeDevice(3, 0, (3, 0, 0)),
        FakeDevice(4, 1, (4, 0, 0)),
        FakeDevice(5, 1, (5, 0, 0)),
        FakeDevice(6, 1, (6, 0, 0)),
        FakeDevice(7, 1, (7, 0, 0)),
    ]

    allocated = mesh.allocate_devices(4, devices=fake_devices)

    self.assertEqual([device.id for device in allocated], [0, 1, 2, 3])

  def test_allocate_devices_prefers_single_slice_before_other_slices(self):
    class FakeDevice:

      def __init__(self, device_id, slice_index, process_index, coords):
        self.id = device_id
        self.slice_index = slice_index
        self.process_index = process_index
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = [
        FakeDevice(0, 0, 0, (0, 0, 0)),
        FakeDevice(1, 0, 0, (1, 0, 0)),
        FakeDevice(2, 0, 0, (0, 1, 0)),
        FakeDevice(3, 0, 0, (1, 1, 0)),
        FakeDevice(4, 1, 1, (2, 0, 0)),
        FakeDevice(5, 1, 1, (3, 0, 0)),
        FakeDevice(6, 1, 1, (2, 1, 0)),
        FakeDevice(7, 1, 1, (3, 1, 0)),
    ]

    allocated = mesh.allocate_devices(2, devices=fake_devices)

    self.assertEqual([device.id for device in allocated], [0, 1])

  def test_allocate_devices_raises_when_cross_slice_request_needs_partial_slice(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, slice_index, coords):
        self.id = device_id
        self.slice_index = slice_index
        self.coords = coords

    fake_devices = [
        FakeDevice(0, 0, (0, 0, 0)),
        FakeDevice(1, 0, (2, 0, 0)),
        FakeDevice(2, 0, (4, 0, 0)),
        FakeDevice(3, 0, (6, 0, 0)),
        FakeDevice(4, 1, (1, 0, 0)),
        FakeDevice(5, 1, (3, 0, 0)),
        FakeDevice(6, 1, (5, 0, 0)),
        FakeDevice(7, 1, (7, 0, 0)),
    ]

    with self.assertRaisesRegex(
        ValueError,
        "cross-slice allocation only supports whole slices",
    ):
      mesh.allocate_devices(6, devices=fake_devices)

  def test_allocate_devices_consumes_whole_slices_in_order_when_cross_slice(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, slice_index, coords):
        self.id = device_id
        self.slice_index = slice_index
        self.coords = coords

    fake_devices = [
        FakeDevice(0, 0, (0, 0, 0)),
        FakeDevice(1, 0, (2, 0, 0)),
        FakeDevice(2, 0, (4, 0, 0)),
        FakeDevice(3, 0, (6, 0, 0)),
        FakeDevice(4, 1, (1, 0, 0)),
        FakeDevice(5, 1, (3, 0, 0)),
        FakeDevice(6, 1, (5, 0, 0)),
        FakeDevice(7, 1, (7, 0, 0)),
    ]

    allocated = mesh.allocate_devices(8, devices=fake_devices)

    self.assertEqual(
        [device.id for device in allocated], [0, 1, 2, 3, 4, 5, 6, 7]
    )

  def test_allocate_devices_skips_partial_slice_for_cross_slice_request(self):
    class FakeDevice:

      def __init__(self, device_id, slice_index, coords):
        self.id = device_id
        self.slice_index = slice_index
        self.coords = coords

    fake_devices = [
        FakeDevice(0, 0, (0, 0, 0)),
        FakeDevice(1, 0, (1, 0, 0)),
        FakeDevice(2, 0, (2, 0, 0)),
        FakeDevice(3, 0, (3, 0, 0)),
        FakeDevice(4, 1, (4, 0, 0)),
        FakeDevice(5, 1, (5, 0, 0)),
        FakeDevice(6, 1, (6, 0, 0)),
        FakeDevice(7, 1, (7, 0, 0)),
        FakeDevice(8, 2, (8, 0, 0)),
        FakeDevice(9, 2, (9, 0, 0)),
        FakeDevice(10, 2, (10, 0, 0)),
        FakeDevice(11, 2, (11, 0, 0)),
    ]

    assigned_devices, next_state = mesh.allocate_devices(
        2,
        devices=fake_devices,
        return_state=True,
    )
    self.assertEqual([device.id for device in assigned_devices], [0, 1])

    allocated = mesh.allocate_devices(8, allocation_state=next_state)

    self.assertEqual(
        [device.id for device in allocated], [4, 5, 6, 7, 8, 9, 10, 11]
    )

  def test_allocate_named_mesh_device_slices_calls_allocate_devices_in_loop(
      self,
  ):
    fake_devices = [object(), object(), object()]
    state_0 = mesh.DeviceAllocationState(
        remaining_devices=tuple(fake_devices),
        total_device_count=3,
        used_device_count=0,
    )
    state_1 = mesh.DeviceAllocationState(
        remaining_devices=tuple(fake_devices[1:]),
        total_device_count=3,
        used_device_count=1,
    )
    state_2 = mesh.DeviceAllocationState(
        remaining_devices=(),
        total_device_count=3,
        used_device_count=3,
    )

    with mock.patch.object(
        mesh,
        "allocate_devices",
        side_effect=[
            ([fake_devices[0]], state_1),
            ([fake_devices[1], fake_devices[2]], state_2),
        ],
    ) as allocate_mock, mock.patch.object(
        mesh,
        "_create_device_allocation_state",
        return_value=state_0,
    ) as state_mock, mock.patch.object(
        mesh.logging,
        "warning",
    ) as warning_mock:
      allocated = mesh.allocate_named_mesh_device_slices(
          [("mesh1", 1), ("mesh2", 2)],
          devices=fake_devices,
      )

    state_mock.assert_called_once_with(
        fake_devices,
        allocation_policy="COMPACT",
    )
    self.assertEqual(allocate_mock.call_count, 2)
    self.assertEqual(
        allocate_mock.call_args_list,
        [
            mock.call(
                1,
                mesh_name="mesh1",
                allocation_state=state_0,
                return_state=True,
            ),
            mock.call(
                2,
                mesh_name="mesh2",
                allocation_state=state_1,
                return_state=True,
            ),
        ],
    )
    warning_mock.assert_not_called()
    self.assertEqual(
        allocated,
        {
            "mesh1": [fake_devices[0]],
            "mesh2": [fake_devices[1], fake_devices[2]],
        },
    )

  @mock.patch.object(jax, "device_count")
  def test_create_mesh_uses_jax_make_mesh_without_assigned_devices(
      self, mock_device_count_fn
  ):
    mock_device_count_fn.return_value = 4
    expected_mesh = object()

    with mock.patch.object(
        jax, "make_mesh", return_value=expected_mesh
    ) as make_mesh_mock:
      created_mesh = mesh.create_mesh((2, 2), ("x", "y"))

    make_mesh_mock.assert_called_once_with(
        (2, 2),
        ("x", "y"),
        axis_types=(jax.sharding.AxisType.Auto,) * 2,
    )
    self.assertIs(created_mesh, expected_mesh)

  def test_create_mesh_uses_assigned_devices(self):
    assigned_devices = ["d0", "d1", "d2", "d3"]

    class FakeMesh:

      def __init__(self, devices, axis_names, axis_types=None):
        self.devices = devices
        self.axis_names = axis_names
        self.axis_types = axis_types

    with mock.patch.object(jax.sharding, "Mesh", side_effect=FakeMesh):
      created_mesh = mesh.create_mesh(
          (2, 2),
          ("x", "y"),
          devices=assigned_devices,
      )

    self.assertEqual(created_mesh.devices.shape, (2, 2))
    self.assertEqual(
        created_mesh.devices.flatten().tolist(),
        assigned_devices,
    )
    self.assertEqual(created_mesh.axis_names, ("x", "y"))

  def test_create_mesh_raises_assigned_device_count_mismatch(self):
    with self.assertRaises(ValueError) as exc:
      mesh.create_mesh(
          (2, 2),
          ("x", "y"),
          devices=["d0", "d1", "d2", "d3", "d4"],
      )

    self.assertIn("but was assigned 5", str(exc.exception))
    self.assertIn("axis_names=('x', 'y')", str(exc.exception))
    self.assertIn("assigned_device_sample", str(exc.exception))

  def test_allocate_named_mesh_device_slices_uses_jax_devices_by_default(self):
    class FakeDevice:

      def __init__(self, device_id):
        self.id = device_id
        self.coords = (device_id, 0, 0)

    fake_devices = [FakeDevice(0), FakeDevice(1)]

    with mock.patch.object(mesh.jax, "devices", return_value=fake_devices):
      allocated = mesh.allocate_named_mesh_device_slices([("trainer", 2)])

    self.assertEqual([device.id for device in allocated["trainer"]], [0, 1])

  def test_allocate_named_mesh_device_slices_raises_when_coord_allocation_fails(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id, process_index, coords):
        self.id = device_id
        self.process_index = process_index
        self.coords = coords
        self.device_kind = "TPU v7"

    fake_devices = [
        FakeDevice(0, 0, (0, 0, 0)),
        FakeDevice(1, 0, (1, 0, 0)),
        FakeDevice(2, 0, (0, 1, 0)),
        FakeDevice(3, 0, (1, 1, 0)),
        FakeDevice(4, 1, (0, 0, 1)),
        FakeDevice(5, 1, (1, 0, 1)),
        FakeDevice(6, 1, (0, 1, 1)),
        FakeDevice(7, 1, (1, 1, 1)),
    ]

    with self.assertRaisesRegex(
        ValueError,
        "coord-based allocation could not construct a valid box",
    ):
      with mock.patch.object(
          mesh, "_allocate_devices_by_coords", return_value=(None, None)
      ):
        mesh.allocate_named_mesh_device_slices(
            [("trainer", 4), ("rollout", 4)],
            devices=fake_devices,
        )

  def test_allocate_named_mesh_device_slices_raises_when_not_enough_devices(
      self,
  ):
    class FakeDevice:

      def __init__(self, device_id):
        self.id = device_id

    fake_devices = [FakeDevice(0), FakeDevice(1)]

    with self.assertRaisesRegex(ValueError, "but only 2 remain available"):
      mesh.allocate_named_mesh_device_slices(
          [("trainer", 3)],
          devices=fake_devices,
      )


class _FakeTpuDevice:
  """Hashable stand-in for a TPU device with physical coords."""

  platform = "tpu"

  def __init__(
      self,
      device_id,
      coords,
      core_on_chip=0,
      process_index=0,
      device_kind="TPU v5 lite",
  ):
    self.id = device_id
    self.coords = coords
    self.core_on_chip = core_on_chip
    self.process_index = process_index
    self.device_kind = device_kind

  def __repr__(self):
    return (
        f"_FakeTpuDevice(id={self.id}, coords={self.coords},"
        f" core={self.core_on_chip}, process={self.process_index})"
    )


def _chip_box(
    nx,
    ny,
    nz=1,
    *,
    cores=1,
    device_kind="TPU v5 lite",
    process_index=0,
    two_d_coords=False,
):
  """Fake devices on an nx x ny x nz chip box, ids in x-minor order."""
  devices = []
  for z in range(nz):
    for y in range(ny):
      for x in range(nx):
        for core in range(cores):
          devices.append(
              _FakeTpuDevice(
                  len(devices),
                  (x, y) if two_d_coords else (x, y, z),
                  core,
                  process_index,
                  device_kind,
              )
          )
  return devices


def _ids(devices):
  return [device.id for device in devices]


def _mesh_from(devices, shape, axis_names=("data", "model")):
  return jax.sharding.Mesh(np.array(devices).reshape(shape), axis_names)


class _IciRingAssertions:
  """Checks ring properties independently of `tunix.utils.mesh`."""

  def assert_closed_ici_ring(self, devices):
    """Asserts each chip's cores are adjacent and every chip step is 1 hop."""
    chips = []
    for device in devices:
      chip = tuple(device.coords)
      if not chips or chips[-1] != chip:
        chips.append(chip)
    self.assertLen(set(chips), len(chips), f"cores split up: {chips}")  # pyrefly: ignore[missing-attribute]
    if len(chips) > 1:
      for a, b in zip(chips, chips[1:] + chips[:1]):
        hops = sum(abs(p - q) for p, q in zip(a, b))
        self.assertEqual(hops, 1, f"{a} -> {b} is {hops} hops in {chips}")  # pyrefly: ignore[missing-attribute]

  def assert_rows_are_closed_ici_rings(self, created_mesh):
    rows = created_mesh.devices.reshape(-1, created_mesh.devices.shape[-1])
    for row in rows:
      self.assert_closed_ici_ring(list(row))


class Build2dChipHamiltonianCycleTest(parameterized.TestCase):

  @parameterized.parameters(
      (1, 1),
      (1, 2),
      (2, 1),
      (2, 2),
      (2, 4),
      (4, 2),
      (4, 4),
      (2, 6),
      (3, 4),
      (4, 3),
      (6, 6),
  )
  def test_cycle_visits_every_chip_once_in_one_hop_steps(self, n0, n1):
    cycle = mesh._build_2d_chip_hamiltonian_cycle(n0, n1)

    self.assertEqual(cycle[0], (0, 0))
    self.assertCountEqual(
        cycle, [(r0, r1) for r0 in range(n0) for r1 in range(n1)]
    )
    if len(cycle) > 1:
      # Every step, including the wrap-around back to (0, 0), is one hop.
      for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1, (a, b))

  def test_small_cycles(self):
    self.assertEqual(mesh._build_2d_chip_hamiltonian_cycle(1, 1), [(0, 0)])
    self.assertEqual(
        mesh._build_2d_chip_hamiltonian_cycle(1, 2), [(0, 0), (0, 1)]
    )
    self.assertEqual(
        mesh._build_2d_chip_hamiltonian_cycle(2, 1), [(0, 0), (1, 0)]
    )
    self.assertEqual(
        mesh._build_2d_chip_hamiltonian_cycle(2, 2),
        [(0, 0), (0, 1), (1, 1), (1, 0)],
    )
    self.assertEqual(
        mesh._build_2d_chip_hamiltonian_cycle(4, 2),
        [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 0), (2, 0), (1, 0)],
    )

  def test_odd_by_even_grid_is_the_transposed_cycle(self):
    self.assertEqual(
        mesh._build_2d_chip_hamiltonian_cycle(3, 4),
        [(r, c) for c, r in mesh._build_2d_chip_hamiltonian_cycle(4, 3)],
    )

  @parameterized.parameters((1, 4), (4, 1), (3, 1), (1, 3), (3, 3), (3, 5))
  def test_grids_without_a_cycle_are_rejected(self, n0, n1):
    with self.assertRaisesRegex(ValueError, "no closed 1-hop cycle"):
      mesh._build_2d_chip_hamiltonian_cycle(n0, n1)

  @parameterized.parameters((0, 2), (2, 0), (-1, 1))
  def test_sides_below_one_are_rejected(self, n0, n1):
    with self.assertRaisesRegex(ValueError, "at least 1"):
      mesh._build_2d_chip_hamiltonian_cycle(n0, n1)


class OrderDevicesIciRingTest(_IciRingAssertions, parameterized.TestCase):

  @parameterized.parameters(
      (1, 1),
      (1, 2),
      (2, 1),
      (2, 2),
      (2, 4),
      (4, 2),
      (4, 4),
      (2, 6),
      (4, 3),
      (3, 4),
  )
  def test_x_y_faces_get_a_closed_ring(self, nx, ny):
    devices = _chip_box(nx, ny)

    ordered = mesh.order_devices_ici_ring(devices)

    # The same device objects come back, each once.
    self.assertCountEqual(map(id, ordered), map(id, devices))
    self.assert_closed_ici_ring(ordered)

  def test_2x2_face_matches_the_jax_tray_ring(self):
    # Ids 0 1 (y=0) / 2 3 (y=1): (0,0) (1,0) (1,1) (0,1), the order of jax's
    # built-in 2x2 tray ring.
    ordered = mesh.order_devices_ici_ring(_chip_box(2, 2))

    self.assertEqual(_ids(ordered), [0, 1, 3, 2])

  def test_2x4_face_closes_the_ring(self):
    # Ids are 2y + x. Id order ends at (1, 3), three hops from (0, 0); the
    # ring snakes along y and ends at (0, 1).
    ordered = mesh.order_devices_ici_ring(_chip_box(2, 4))

    self.assertEqual(_ids(ordered), [0, 1, 3, 5, 7, 6, 4, 2])
    self.assert_closed_ici_ring(ordered)

  def test_4x2_face_matches_the_jax_v5e_tray_ring(self):
    ordered = mesh.order_devices_ici_ring(_chip_box(4, 2))

    self.assertEqual(_ids(ordered), [0, 1, 2, 3, 7, 6, 5, 4])

  @parameterized.named_parameters(
      ("x_y", (2, 4, 1)),
      ("x_z", (2, 1, 4)),
      ("y_z", (1, 2, 4)),
      ("x_z_long_x", (4, 1, 2)),
      ("y_z_long_y", (1, 4, 2)),
  )
  def test_every_2d_face_gets_a_closed_ring(self, shape):
    devices = _chip_box(*shape)

    ordered = mesh.order_devices_ici_ring(devices)

    self.assertCountEqual(_ids(ordered), _ids(devices))
    self.assert_closed_ici_ring(ordered)
    # The ring stays on the face: the coord of the size-1 axis never moves.
    flat_axis = shape.index(1)
    self.assertLen({device.coords[flat_axis] for device in ordered}, 1)

  def test_dual_core_2x2x1_keeps_cores_together_and_alternates_them(self):
    devices = _chip_box(2, 2, cores=2, device_kind="TPU v5p")

    ordered = mesh.order_devices_ici_ring(devices)

    self.assert_closed_ici_ring(ordered)
    # Chips (0,0) (1,0) (1,1) (0,1) hold ids 0-1, 2-3, 6-7, 4-5; every other
    # chip lists its cores in reverse.
    self.assertEqual(_ids(ordered), [0, 1, 3, 2, 6, 7, 5, 4])
    self.assertEqual(
        [device.core_on_chip for device in ordered], [0, 1, 1, 0, 0, 1, 1, 0]
    )

  def test_offset_face(self):
    devices = _chip_box(2, 2)
    for device in devices:
      device.coords = (device.coords[0] + 2, device.coords[1] + 4, 3)

    self.assertEqual(_ids(mesh.order_devices_ici_ring(devices)), [0, 1, 3, 2])

  def test_2d_runtime_coords(self):
    devices = _chip_box(2, 4, two_d_coords=True)

    ordered = mesh.order_devices_ici_ring(devices)

    self.assertEqual(_ids(ordered), [0, 1, 3, 5, 7, 6, 4, 2])

  def test_input_order_does_not_change_the_ring(self):
    devices = _chip_box(2, 4, cores=2)

    self.assertEqual(
        _ids(mesh.order_devices_ici_ring(devices[::-1])),
        _ids(mesh.order_devices_ici_ring(devices)),
    )

  def test_3d_chip_boxes_are_rejected(self):
    cube = _chip_box(2, 2, 2)
    # One device off the z=0 face also makes the box 3D.
    face_plus_one = _chip_box(2, 2) + [_FakeTpuDevice(9, (0, 0, 1))]
    for devices in (cube, face_plus_one):
      with self.assertRaisesRegex(ValueError, "3D chip box"):
        mesh.order_devices_ici_ring(devices)

  def test_missing_chip_is_rejected(self):
    with self.assertRaisesRegex(
        ValueError, r"chips \[\(1, 1, 0\)\] are missing"
    ):
      mesh.order_devices_ici_ring(_chip_box(2, 2)[:3])

  def test_mixed_core_counts_are_rejected(self):
    with self.assertRaisesRegex(ValueError, "same number of cores"):
      mesh.order_devices_ici_ring(_chip_box(2, 2, cores=2)[:-1])

  def test_devices_without_coords_are_rejected(self):
    class NoCoordsDevice:

      def __init__(self, device_id):
        self.id = device_id

    with self.assertRaisesRegex(ValueError, "distinct coords"):
      mesh.order_devices_ici_ring([NoCoordsDevice(0), NoCoordsDevice(1)])

  @parameterized.parameters((3, 3), (1, 4), (4, 1), (3, 1))
  def test_faces_without_a_ring_are_rejected(self, nx, ny):
    with self.assertRaisesRegex(ValueError, "no closed 1-hop cycle"):
      mesh.order_devices_ici_ring(_chip_box(nx, ny))


class CreateMeshDeviceOrderTest(_IciRingAssertions, absltest.TestCase):

  def test_ici_ring_gives_each_dp_row_its_own_closed_ring(self):
    # 4x2 face, ids 4y + x. Cutting the face's 8-chip ring into two rows of
    # 4 leaves two open 1x4 lines; ici_ring allocates one 2x2 box per row.
    devices = _chip_box(4, 2)
    full_ring = mesh.order_devices_ici_ring(devices)
    for half in (full_ring[:4], full_ring[4:]):
      first, last = half[0].coords, half[-1].coords
      self.assertEqual(sum(abs(a - b) for a, b in zip(first, last)), 3)

    created = mesh.create_mesh(
        (2, 4), ("data", "model"), devices=devices, device_order="ici_ring"
    )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 5, 4], [2, 3, 7, 6]])
    self.assertEqual(created.axis_names, ("data", "model"))
    self.assert_rows_are_closed_ici_rings(created)
    rows = [set(_ids(row)) for row in created.devices]
    self.assertEmpty(rows[0] & rows[1])

  def test_ici_ring_rows_on_a_2x4_face(self):
    created = mesh.create_mesh(
        (2, 4),
        ("data", "model"),
        devices=_chip_box(2, 4),
        device_order="ici_ring",
    )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 3, 2], [4, 5, 7, 6]])

  def test_ici_ring_dual_core_rows_hold_whole_chips(self):
    devices = _chip_box(2, 2, cores=2, device_kind="TPU v5p")

    created = mesh.create_mesh(
        (2, 4), ("data", "model"), devices=devices, device_order="ici_ring"
    )

    # Row 0: chips (0,0) and (1,0); row 1: chips (0,1) and (1,1).
    self.assertEqual(created.device_ids.tolist(), [[0, 1, 3, 2], [4, 5, 7, 6]])
    self.assert_rows_are_closed_ici_rings(created)

  def test_ici_ring_with_one_row_orders_the_whole_pool(self):
    created = mesh.create_mesh(
        (1, 8),
        ("data", "model"),
        devices=_chip_box(2, 4),
        device_order="ici_ring",
    )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 3, 5, 7, 6, 4, 2]])

  def test_ici_ring_rejects_a_face_without_a_ring(self):
    with self.assertRaisesRegex(ValueError, "no closed 1-hop cycle"):
      mesh.create_mesh(
          (1, 9),
          ("data", "model"),
          devices=_chip_box(3, 3),
          device_order="ici_ring",
      )

  def test_ici_ring_rejects_rows_without_a_contiguous_box(self):
    # On an 8x1 line no row of 4 chips is a supported box with a ring.
    with self.assertRaisesRegex(ValueError, "contiguous whole-chip boxes"):
      mesh.create_mesh(
          (2, 4),
          ("data", "model"),
          devices=_chip_box(8, 1),
          device_order="ici_ring",
      )

  def test_ici_ring_without_devices_allocates_from_jax_devices(self):
    with mock.patch.object(
        jax, "devices", return_value=_chip_box(4, 2)
    ), mock.patch.object(jax, "device_count", return_value=8):
      created = mesh.create_mesh(
          (1, 4), ("data", "model"), device_order="ici_ring"
      )

    # A 2x2 box, not the first four devices (a 1x4 line).
    self.assertEqual(created.device_ids.tolist(), [[0, 1, 5, 4]])

  def test_preserve_is_the_default(self):
    devices = _chip_box(2, 2)

    default = mesh.create_mesh((1, 4), ("data", "model"), devices=devices)
    explicit = mesh.create_mesh(
        (1, 4), ("data", "model"), devices=devices, device_order="preserve"
    )

    self.assertEqual(default.device_ids.tolist(), [[0, 1, 2, 3]])
    self.assertEqual(explicit.device_ids.tolist(), [[0, 1, 2, 3]])

  def test_unknown_device_order_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "device_order must be one of"):
      mesh.create_mesh(
          (1, 4),
          ("data", "model"),
          devices=_chip_box(2, 2),
          device_order="snake",  # pyrefly: ignore[bad-argument-type]
      )

  def test_auto_without_devices_is_jax_make_mesh(self):
    expected_mesh = object()
    with mock.patch.object(
        jax, "device_count", return_value=4
    ), mock.patch.object(
        jax, "make_mesh", return_value=expected_mesh
    ) as make_mesh_mock:
      created = mesh.create_mesh((2, 2), ("x", "y"), device_order="auto")

    make_mesh_mock.assert_called_once_with(
        (2, 2), ("x", "y"), axis_types=(jax.sharding.AxisType.Auto,) * 2
    )
    self.assertIs(created, expected_mesh)

  def test_auto_keeps_a_jax_layout_whose_rows_are_rings(self):
    devices = _chip_box(2, 2)
    jax_layout = _mesh_from([devices[i] for i in (0, 1, 3, 2)], (1, 4))

    with mock.patch.object(
        jax, "make_mesh", return_value=jax_layout
    ) as make_mesh_mock:
      created = mesh.create_mesh(
          (1, 4), ("data", "model"), devices=devices, device_order="auto"
      )

    self.assertIs(created, jax_layout)
    make_mesh_mock.assert_called_once_with(
        (1, 4),
        ("data", "model"),
        axis_types=(jax.sharding.AxisType.Auto,) * 2,
        devices=devices,
    )

  def test_auto_replaces_a_jax_layout_whose_rows_are_not_rings(self):
    # jax lays a dual-core v5p 2x2x1 face out as chips (0,0) (0,1) (1,0)
    # (1,1): the (0,1) -> (1,0) step is a diagonal.
    devices = _chip_box(2, 2, cores=2, device_kind="TPU v5p")
    by_chip_core = {(d.coords[:2], d.core_on_chip): d for d in devices}
    jax_order = [
        by_chip_core[(chip, core)]
        for chip in ((0, 0), (0, 1), (1, 0), (1, 1))
        for core in (0, 1)
    ]
    jax_layout = _mesh_from(jax_order, (1, 8))

    with mock.patch.object(jax, "make_mesh", return_value=jax_layout):
      created = mesh.create_mesh(
          (1, 8), ("data", "model"), devices=devices, device_order="auto"
      )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 3, 2, 6, 7, 5, 4]])

  def test_auto_replaces_jax_rows_that_are_open_paths(self):
    # One 8-chip ring of a 4x2 face cut into two rows (what jax gives for
    # (2, 4)): each row is an open 1x4 line.
    devices = _chip_box(4, 2)
    jax_layout = _mesh_from(
        [devices[i] for i in (0, 1, 2, 3, 7, 6, 5, 4)], (2, 4)
    )

    with mock.patch.object(jax, "make_mesh", return_value=jax_layout):
      created = mesh.create_mesh(
          (2, 4), ("data", "model"), devices=devices, device_order="auto"
      )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 5, 4], [2, 3, 7, 6]])

  def test_auto_rejects_jax_rows_that_split_chips(self):
    # Each row takes one core of every chip of a dual-core 1x2 face.
    devices = _chip_box(2, 1, cores=2, device_kind="TPU v5p")
    jax_layout = _mesh_from([devices[i] for i in (0, 2, 1, 3)], (2, 2))

    with mock.patch.object(jax, "make_mesh", return_value=jax_layout):
      created = mesh.create_mesh(
          (2, 2), ("data", "model"), devices=devices, device_order="auto"
      )

    self.assertEqual(created.device_ids.tolist(), [[0, 1], [2, 3]])

  def test_auto_uses_the_ring_when_jax_make_mesh_fails(self):
    with mock.patch.object(
        jax, "make_mesh", side_effect=NotImplementedError("no assignment")
    ):
      created = mesh.create_mesh(
          (1, 4),
          ("data", "model"),
          devices=_chip_box(2, 2),
          device_order="auto",
      )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 3, 2]])

  def test_auto_keeps_the_jax_layout_when_no_ring_exists(self):
    devices = _chip_box(2, 2, 2)
    jax_layout = _mesh_from(devices, (1, 8))

    with mock.patch.object(jax, "make_mesh", return_value=jax_layout):
      created = mesh.create_mesh(
          (1, 8), ("data", "model"), devices=devices, device_order="auto"
      )

    self.assertIs(created, jax_layout)

  def test_auto_falls_back_to_a_plain_reshape(self):
    devices = _chip_box(2, 2, 2)

    with mock.patch.object(jax, "make_mesh", side_effect=ValueError("no")):
      created = mesh.create_mesh(
          (1, 8), ("data", "model"), devices=devices, device_order="auto"
      )

    self.assertEqual(created.device_ids.tolist(), [list(range(8))])
    self.assertEqual(created.axis_types, (jax.sharding.AxisType.Auto,) * 2)

  def test_auto_keeps_the_jax_layout_for_devices_without_coords(self):
    class CpuLikeDevice:

      def __init__(self, device_id):
        self.id = device_id

    devices = [CpuLikeDevice(i) for i in range(4)]
    jax_layout = _mesh_from(devices, (2, 2))

    with mock.patch.object(jax, "make_mesh", return_value=jax_layout):
      created = mesh.create_mesh(
          (2, 2), ("data", "model"), devices=devices, device_order="auto"
      )

    self.assertIs(created, jax_layout)

  def test_auto_with_the_real_jax_make_mesh(self):
    for name, devices, shape in (
        (
            "v5p_dual_core_2x2x1",
            _chip_box(2, 2, cores=2, device_kind="TPU v5p"),
            (1, 8),
        ),
        ("v5e_4x2_two_rows", _chip_box(4, 2), (2, 4)),
        ("v5e_2x2", _chip_box(2, 2), (1, 4)),
    ):
      with self.subTest(name):
        created = mesh.create_mesh(
            shape, ("data", "model"), devices=devices, device_order="auto"
        )
        self.assert_rows_are_closed_ici_rings(created)


class CreateHostLocalMeshTest(_IciRingAssertions, absltest.TestCase):

  def test_keeps_the_source_mesh_subslice(self):
    # 8 local devices on a 4x2 face. The rollout mesh holds the 2x2 box at
    # x=2..3 (ids 2 3 6 7); the trainer holds the rest.
    local_devices = _chip_box(4, 2)
    rollout_mesh = _mesh_from(
        [local_devices[i] for i in (2, 3, 6, 7)], (1, 4), ("fsdp", "tp")
    )

    with mock.patch.object(
        jax, "local_devices", return_value=local_devices
    ), mock.patch.object(jax, "process_index", return_value=0):
      created = mesh.create_host_local_mesh(
          (1, 4), ("data", "model"), source_mesh=rollout_mesh
      )

    self.assertCountEqual(_ids(created.devices.flat), [2, 3, 6, 7])
    self.assert_rows_are_closed_ici_rings(created)

  def test_takes_this_process_devices_from_a_multi_process_mesh(self):
    host0 = _chip_box(2, 2, process_index=0)
    host1 = [
        _FakeTpuDevice(4 + d.id, (d.coords[0] + 2, d.coords[1], 0), 0, 1)
        for d in _chip_box(2, 2)
    ]
    rollout_mesh = _mesh_from(host0 + host1, (2, 4), ("fsdp", "tp"))

    for process_index, expected in ((0, [[0, 1, 3, 2]]), (1, [[4, 5, 7, 6]])):
      with self.subTest(process_index=process_index), mock.patch.object(
          jax, "process_index", return_value=process_index
      ):
        created = mesh.create_host_local_mesh(
            (1, 4),
            ("data", "model"),
            source_mesh=rollout_mesh,
            device_order="ici_ring",
        )
        self.assertEqual(created.device_ids.tolist(), expected)

  def test_allocates_a_box_instead_of_a_prefix(self):
    # The first 4 devices of a 4x2 face are a 1x4 line without a ring; the
    # allocator picks the 2x2 box ids 0 1 4 5.
    with mock.patch.object(jax, "local_devices", return_value=_chip_box(4, 2)):
      created = mesh.create_host_local_mesh(
          (1, 4), ("data", "model"), device_order="ici_ring"
      )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 5, 4]])

  def test_takes_a_prefix_of_a_pool_without_coords(self):
    # CPU (and GPU) devices have no coords to allocate a whole-chip box from.
    # 8 local CPU devices: the rollout mesh holds ids 4..7, the trainer the
    # rest. An engine with tp=2, dp=1 takes the first 2 rollout devices.
    class CpuLikeDevice:
      platform = "cpu"
      device_kind = "cpu"

      def __init__(self, device_id):
        self.id = device_id
        self.process_index = 0

    local_devices = [CpuLikeDevice(i) for i in range(8)]
    rollout_mesh = _mesh_from(local_devices[4:], (1, 4), ("fsdp", "tp"))

    for device_order in ("auto", "preserve"):
      with self.subTest(device_order=device_order), mock.patch.object(
          jax, "local_devices", return_value=local_devices
      ), mock.patch.object(
          jax, "process_index", return_value=0
      ), mock.patch.object(
          mesh.logging, "info"
      ) as info_mock:
        created = mesh.create_host_local_mesh(
            (1, 2),
            ("data", "model"),
            source_mesh=rollout_mesh,
            device_order=device_order,
        )

        self.assertEqual(created.device_ids.tolist(), [[4, 5]])
        messages = [c.args[0] % c.args[1:] for c in info_mock.call_args_list]
        self.assertTrue(any("no coords" in m for m in messages), messages)

  def test_dp2_tp4_over_all_local_devices(self):
    with mock.patch.object(jax, "local_devices", return_value=_chip_box(4, 2)):
      created = mesh.create_host_local_mesh(
          (2, 4), ("data", "model"), device_order="ici_ring"
      )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 5, 4], [2, 3, 7, 6]])

  def test_devices_take_precedence_over_the_source_mesh(self):
    devices = _chip_box(2, 2)
    # Devices without a process_index count as local.
    del devices[0].process_index
    other_mesh = _mesh_from(_chip_box(4, 2), (1, 8))

    with mock.patch.object(jax, "process_index", return_value=0):
      created = mesh.create_host_local_mesh(
          (1, 4),
          ("data", "model"),
          source_mesh=other_mesh,
          devices=devices,
          device_order="ici_ring",
      )

    self.assertEqual(created.device_ids.tolist(), [[0, 1, 3, 2]])
    self.assertTrue(all(d in devices for d in created.devices.flat))

  def test_default_device_order_is_auto(self):
    devices = _chip_box(2, 2)
    with mock.patch.object(
        mesh, "create_mesh", wraps=mesh.create_mesh
    ) as create_mesh_mock:
      mesh.create_host_local_mesh((1, 4), ("data", "model"), devices=devices)

    create_mesh_mock.assert_called_once_with(
        (1, 4), ("data", "model"), devices=devices, device_order="auto"
    )

  def test_rejects_devices_of_other_processes(self):
    devices = _chip_box(2, 2) + [_FakeTpuDevice(4, (2, 0, 0), 0, 1)]

    with mock.patch.object(jax, "process_index", return_value=0):
      with self.assertRaisesRegex(ValueError, "other processes"):
        mesh.create_host_local_mesh((1, 4), ("data", "model"), devices=devices)

  def test_rejects_a_source_mesh_without_local_devices(self):
    rollout_mesh = _mesh_from(_chip_box(2, 2, process_index=1), (1, 4))

    with mock.patch.object(jax, "process_index", return_value=0):
      with self.assertRaisesRegex(ValueError, "no devices of process 0"):
        mesh.create_host_local_mesh(
            (1, 4), ("data", "model"), source_mesh=rollout_mesh
        )

  def test_rejects_a_mesh_larger_than_the_pool(self):
    with self.assertRaisesRegex(ValueError, "needs 8 devices"):
      mesh.create_host_local_mesh(
          (2, 4), ("data", "model"), devices=_chip_box(2, 2)
      )

  def test_rejects_an_unknown_allocation_policy(self):
    with self.assertRaisesRegex(ValueError, "allocation_policy"):
      mesh.create_host_local_mesh(
          (1, 4),
          ("data", "model"),
          devices=_chip_box(2, 2),
          allocation_policy="bogus",
      )

  def test_host_local_device_orders_matches_device_order_literal(self):
    self.assertEqual(
        configs._HOST_LOCAL_DEVICE_ORDERS, typing.get_args(mesh.DeviceOrder)
    )


if __name__ == "__main__":
  absltest.main()
