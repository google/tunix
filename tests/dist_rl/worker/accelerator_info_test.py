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

from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.worker import accelerator_info


def _tpu_records(
    device_kind: str,
    *,
    num_chips: int,
    devices_per_chip: int,
    with_coords: bool = True,
    with_core_on_chip: bool = True,
    slice_index: int = 0,
) -> list[accelerator_info.DeviceRecord]:
  records: list[accelerator_info.DeviceRecord] = []
  dev_id = 0
  for chip_idx in range(num_chips):
    for core_idx in range(devices_per_chip):
      records.append(
          accelerator_info.DeviceRecord(
              platform="tpu",
              device_kind=device_kind,
              slice_index=slice_index if with_coords else None,
              coords=(chip_idx, 0, 0) if with_coords else None,
              core_on_chip=core_idx if with_core_on_chip else None,
              device_id=dev_id,
          )
      )
      dev_id += 1
  return records


class AcceleratorInfoHelperTest(parameterized.TestCase):

  def test_v5p_megacore_and_two_core_distinguished_by_coords(self):
    megacore = accelerator_info.accelerator_info_from_device_records(
        _tpu_records("TPU v5", num_chips=8, devices_per_chip=1),
        pool_id="worker:t0",
        expected_accelerator="tpu",
    )
    self.assertEqual(
        megacore,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v5p",
            num_chips=8,
            num_devices=8,
            devices_per_chip=1,
            pool_id="worker:t0",
        ),
    )

    two_core = accelerator_info.accelerator_info_from_device_records(
        _tpu_records("TPU v5", num_chips=8, devices_per_chip=2),
        pool_id="worker:t0",
        expected_accelerator="tpu",
    )
    self.assertEqual(
        two_core,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v5p",
            num_chips=8,
            num_devices=16,
            devices_per_chip=2,
            pool_id="worker:t0",
        ),
    )

  def test_proxy_devices_without_coords_fixed_family_vs_ambiguous_v5p(self):
    v7x_proxy = accelerator_info.accelerator_info_from_device_records(
        _tpu_records(
            "TPU7x",
            num_chips=4,
            devices_per_chip=2,
            with_coords=False,
            with_core_on_chip=False,
        ),
        pool_id="worker:t0",
        expected_accelerator="tpu",
    )
    self.assertEqual(v7x_proxy.num_chips, 4)
    self.assertEqual(v7x_proxy.devices_per_chip, 2)

    v5p_proxy_no_attrs = _tpu_records(
        "TPU v5",
        num_chips=8,
        devices_per_chip=1,
        with_coords=False,
        with_core_on_chip=False,
    )
    with self.assertRaisesRegex(ValueError, "mode-configurable"):
      accelerator_info.accelerator_info_from_device_records(
          v5p_proxy_no_attrs,
          pool_id="worker:t0",
          expected_accelerator="tpu",
      )

    v5p_explicit = accelerator_info.accelerator_info_from_device_records(
        v5p_proxy_no_attrs,
        pool_id="worker:t0",
        expected_accelerator="tpu",
        explicit_devices_per_chip=1,
    )
    self.assertEqual(v5p_explicit.num_chips, 8)
    self.assertEqual(v5p_explicit.devices_per_chip, 1)

  def test_pathways_silent_cpu_fallback_fails_fast(self):
    cpu_records = [
        accelerator_info.DeviceRecord(
            platform="cpu", device_kind="cpu", device_id=0
        )
    ]
    with self.assertRaisesRegex(ValueError, "silent fallback to CPU"):
      accelerator_info.accelerator_info_from_device_records(
          cpu_records,
          pool_id="worker:t0",
          expected_accelerator="tpu",
      )

  def test_multi_dp_collective_rpc_deduplicates_physical_chips(self):
    rank0 = _tpu_records("TPU7x", num_chips=4, devices_per_chip=2)
    rank1 = _tpu_records("TPU7x", num_chips=4, devices_per_chip=2)
    info = accelerator_info.accelerator_info_from_device_records(
        rank0 + rank1,
        pool_id="worker:rollout-0",
        expected_accelerator="tpu",
        deduplicate=True,
    )
    self.assertEqual(info.num_chips, 4)
    self.assertEqual(info.num_devices, 8)
    self.assertEqual(info.devices_per_chip, 2)

  def test_multi_slice_same_coords_different_slice_index_not_collapsed(self):
    s0 = _tpu_records(
        "TPU v6 lite", num_chips=4, devices_per_chip=1, slice_index=0
    )
    s1 = _tpu_records(
        "TPU v6 lite", num_chips=4, devices_per_chip=1, slice_index=1
    )
    info = accelerator_info.accelerator_info_from_device_records(
        s0 + s1,
        pool_id="worker:rollout-0",
        deduplicate=True,
    )
    self.assertEqual(info.num_chips, 8)
    self.assertEqual(info.num_devices, 8)

  @parameterized.named_parameters(
      dict(
          testcase_name="disaggregated",
          kwargs=dict(worker_id="trainer-0", placement="disaggregated"),
          expected="worker:trainer-0",
      ),
      dict(
          testcase_name="colocated_local_sorted_tpu_chips",
          kwargs=dict(
              worker_id="rollout-0",
              placement="colocated",
              hostname="tpu-host-1",
              environ={"TPU_VISIBLE_CHIPS": "3,1,2,0"},
          ),
          expected="colocated:tpu-host-1:0,1,2,3",
      ),
      dict(
          testcase_name="colocated_local_no_mask",
          kwargs=dict(
              worker_id="trainer-0",
              placement="colocated",
              hostname="gpu-host-2",
              environ={},
          ),
          expected="colocated:gpu-host-2:all",
      ),
      dict(
          testcase_name="colocated_pathways",
          kwargs=dict(
              worker_id="trainer-0",
              placement="colocated",
              backend_target="grpc://pw-rm:29000",
          ),
          expected="colocated:pathways:grpc://pw-rm:29000",
      ),
  )
  def test_resolve_pool_id(self, kwargs, expected):
    self.assertEqual(accelerator_info.resolve_pool_id(**kwargs), expected)

  def test_accelerator_info_from_torch_env(self):
    gf = accelerator_info.accelerator_info_from_torch_env(
        worker_id="trainer-0",
        world_size=8,
        device_type="tpu",
        accelerator_family="v7x",
        devices_per_chip=2,
    )
    self.assertEqual(gf.num_chips, 4)
    self.assertEqual(gf.num_devices, 8)
    self.assertEqual(gf.family, "v7x")

    gke_v6e = accelerator_info.accelerator_info_from_torch_env(
        worker_id="trainer-0",
        world_size=4,
        device_type="tpu",
        accelerator_type="tpu-v6e-slice",
    )
    self.assertEqual(gke_v6e.num_chips, 4)
    self.assertEqual(gke_v6e.devices_per_chip, 1)

    with self.assertRaisesRegex(ValueError, "Mode-configurable"):
      accelerator_info.accelerator_info_from_torch_env(
          worker_id="trainer-0",
          world_size=8,
          device_type="tpu",
          accelerator_type="tpu-v5p-slice",
      )

    cpu = accelerator_info.accelerator_info_from_torch_env(
        worker_id="trainer-0", world_size=2, device_type="cpu"
    )
    self.assertEqual(cpu.num_chips, 0)
    self.assertEqual(cpu.num_devices, 2)

  def test_device_record_wire_round_trip_and_vllm_extension(self):
    rec = accelerator_info.DeviceRecord(
        platform="tpu",
        device_kind="TPU7x",
        slice_index=1,
        coords=(0, 1, 2),
        core_on_chip=1,
        device_id=7,
    )
    wire = rec.to_wire_dict()
    self.assertEqual(accelerator_info.device_record_from_wire(wire), rec)
    self.assertIs(accelerator_info.device_record_from_wire(rec), rec)
    with self.assertRaises(TypeError):
      accelerator_info.device_record_from_wire(cast(Any, "bad"))

    ext = accelerator_info.VllmAcceleratorInfoExtension()
    wire_records = ext.tunix_get_accelerator_device_records()
    self.assertNotEmpty(wire_records)
    parsed = [accelerator_info.device_record_from_wire(r) for r in wire_records]
    self.assertTrue(all(r.platform for r in parsed))


if __name__ == "__main__":
  absltest.main()
