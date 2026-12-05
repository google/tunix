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

import importlib
import sys
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import execution_target
from tunix.dist_rl.worker import accelerator_info


def _tpu_records(
    device_kind: str,
    *,
    num_chips: int,
    devices_per_chip: int,
    with_coords: bool = True,
    with_core_on_chip: bool = True,
    slice_index: int = 0,
    hostname: str = "tpu-host-0",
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
              hostname=hostname,
          )
      )
      dev_id += 1
  return records


class AcceleratorInfoHelperTest(parameterized.TestCase):

  def test_v5p_megacore_and_two_core_distinguished_by_coords(self):
    megacore = accelerator_info.accelerator_info_from_device_records(
        _tpu_records("TPU v5", num_chips=8, devices_per_chip=1),
        pool_id="worker:t0",
        expected_accelerator=execution_target.Accelerator.TPU,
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
        expected_accelerator=execution_target.Accelerator.TPU,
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
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertIsNotNone(v7x_proxy)
    if v7x_proxy is None:
      return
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
          expected_accelerator=execution_target.Accelerator.TPU,
      )

  def test_pathways_silent_cpu_fallback_fails_fast(self):
    cpu_records = [
        accelerator_info.DeviceRecord(
            platform="cpu", device_kind="cpu", device_id=0, hostname="host-0"
        )
    ]
    with self.assertRaisesRegex(ValueError, "silent fallback to CPU"):
      accelerator_info.accelerator_info_from_device_records(
          cpu_records,
          pool_id="worker:t0",
          expected_accelerator=execution_target.Accelerator.TPU,
      )

  def test_multi_dp_collective_rpc_deduplicates_physical_chips(self):
    rank0 = _tpu_records("TPU7x", num_chips=4, devices_per_chip=2)
    rank1 = _tpu_records("TPU7x", num_chips=4, devices_per_chip=2)
    info = accelerator_info.accelerator_info_from_device_records(
        rank0 + rank1,
        pool_id="worker:rollout-0",
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertIsNotNone(info)
    if info is None:
      return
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
    )
    self.assertIsNotNone(info)
    if info is None:
      return
    self.assertEqual(info.num_chips, 8)
    self.assertEqual(info.num_devices, 8)

  def test_multihost_gpu_dedup_preserves_distinct_hosts_and_collapses_same_host(
      self,
  ):
    host0 = [
        accelerator_info.DeviceRecord(
            platform="gpu",
            device_kind="NVIDIA H100 80GB HBM3",
            device_id=idx,
            hostname="gpu-host-0",
        )
        for idx in range(8)
    ]
    host1 = [
        accelerator_info.DeviceRecord(
            platform="gpu",
            device_kind="NVIDIA H100 80GB HBM3",
            device_id=idx,
            hostname="gpu-host-1",
        )
        for idx in range(8)
    ]
    info = accelerator_info.accelerator_info_from_device_records(
        host0 + host1 + host0,
        pool_id="worker:rollout-0",
        expected_accelerator=execution_target.Accelerator.GPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="gpu",
            family="h100",
            num_chips=16,
            num_devices=16,
            devices_per_chip=1,
            pool_id="worker:rollout-0",
        ),
    )

  @parameterized.named_parameters(
      dict(testcase_name="same_slice_conflict", slice_b=0),
      dict(testcase_name="distinct_slices", slice_b=1),
  )
  def test_heterogeneous_families_rejected(self, slice_b: int):
    # Both same-coord contradictory records and distinct-slice mixed families
    # must fail fast rather than silently dropping one family during dedup.
    mixed = _tpu_records(
        "TPU v5", num_chips=2, devices_per_chip=1, slice_index=0
    ) + _tpu_records(
        "TPU v6 lite", num_chips=2, devices_per_chip=1, slice_index=slice_b
    )
    with self.assertRaisesRegex(ValueError, "Heterogeneous accelerator"):
      accelerator_info.accelerator_info_from_device_records(
          mixed,
          pool_id="worker:t0",
          expected_accelerator=execution_target.Accelerator.TPU,
      )

  def test_unlisted_gpu_warns_and_reports_unknown_family(self):
    l40s = [
        accelerator_info.DeviceRecord(
            platform="gpu",
            device_kind="NVIDIA L40S",
            device_id=idx,
            hostname="gpu-host-0",
        )
        for idx in range(4)
    ]
    with self.assertLogs(level="WARNING") as logs:
      info = accelerator_info.accelerator_info_from_device_records(
          l40s,
          pool_id="worker:rollout-0",
          expected_accelerator=execution_target.Accelerator.GPU,
      )
    self.assertTrue(any("Unlisted gpu" in m for m in logs.output))
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="gpu",
            family=datatypes.UNKNOWN_ACCELERATOR_FAMILY,
            num_chips=4,
            num_devices=4,
            devices_per_chip=1,
            pool_id="worker:rollout-0",
        ),
    )

  def test_unlisted_tpu_uses_coords_or_omits_info_with_warning(self):
    with_coords = _tpu_records("TPU v9", num_chips=4, devices_per_chip=2)
    with self.assertLogs(level="WARNING") as logs:
      info = accelerator_info.accelerator_info_from_device_records(
          with_coords,
          pool_id="worker:t0",
          expected_accelerator=execution_target.Accelerator.TPU,
      )
    self.assertTrue(any("Unlisted tpu" in m for m in logs.output))
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family=datatypes.UNKNOWN_ACCELERATOR_FAMILY,
            num_chips=4,
            num_devices=8,
            devices_per_chip=2,
            pool_id="worker:t0",
        ),
    )

    without_topology = _tpu_records(
        "TPU v9",
        num_chips=4,
        devices_per_chip=2,
        with_coords=False,
        with_core_on_chip=False,
    )
    with self.assertLogs(level="WARNING") as logs:
      omitted = accelerator_info.accelerator_info_from_device_records(
          without_topology,
          pool_id="worker:t0",
          expected_accelerator=execution_target.Accelerator.TPU,
      )
    self.assertIsNone(omitted)
    self.assertTrue(any("omitting AcceleratorInfo" in m for m in logs.output))

  @parameterized.named_parameters(
      dict(
          testcase_name="disaggregated",
          kwargs=dict(
              worker_id="trainer-0",
              placement=execution_target.Placement.DISAGGREGATED,
          ),
          expected="worker:trainer-0",
      ),
      dict(
          testcase_name="colocated_local_sorted_tpu_chips",
          kwargs=dict(
              worker_id="rollout-0",
              placement=execution_target.Placement.COLOCATED,
              hostname="tpu-host-1",
              environ={"TPU_VISIBLE_CHIPS": "3,1,2,0"},
          ),
          expected="colocated:tpu-host-1:0,1,2,3",
      ),
      dict(
          testcase_name="colocated_local_sorted_cuda_devices",
          kwargs=dict(
              worker_id="rollout-0",
              placement=execution_target.Placement.COLOCATED,
              hostname="gpu-host-1",
              environ={"CUDA_VISIBLE_DEVICES": "3,1,0,2"},
          ),
          expected="colocated:gpu-host-1:0,1,2,3",
      ),
      dict(
          testcase_name="colocated_local_no_mask",
          kwargs=dict(
              worker_id="trainer-0",
              placement=execution_target.Placement.COLOCATED,
              hostname="gpu-host-2",
              environ={},
          ),
          expected="colocated:gpu-host-2:all",
      ),
      dict(
          testcase_name="colocated_pathways",
          kwargs=dict(
              worker_id="trainer-0",
              placement=execution_target.Placement.COLOCATED,
              backend_target="grpc://pw-rm:29000",
          ),
          expected="colocated:pathways:grpc://pw-rm:29000",
      ),
  )
  def test_resolve_pool_id(self, kwargs, expected):
    self.assertEqual(accelerator_info.resolve_pool_id(**kwargs), expected)

  def test_device_record_wire_round_trip_and_vllm_extension_symbol(self):
    rec = accelerator_info.DeviceRecord(
        platform="tpu",
        device_kind="TPU7x",
        slice_index=1,
        coords=(0, 1, 2),
        core_on_chip=1,
        device_id=7,
        hostname="tpu-host-3",
    )
    wire = rec.to_wire_dict()
    self.assertEqual(accelerator_info.device_record_from_wire(wire), rec)
    rec_with_dpc = accelerator_info.DeviceRecord(
        platform="tpu",
        device_kind="TPU v5",
        devices_per_chip=2,
        device_id="pid:42",
        hostname="tpu-host-3",
    )
    wire_with_dpc = rec_with_dpc.to_wire_dict()
    self.assertEqual(wire_with_dpc["devices_per_chip"], 2)
    self.assertEqual(
        accelerator_info.device_record_from_wire(wire_with_dpc), rec_with_dpc
    )
    with self.assertRaises(TypeError):
      accelerator_info.device_record_from_wire(cast(Any, "bad"))
    with self.assertRaises(KeyError):
      accelerator_info.device_record_from_wire({"platform": "cpu"})

    module_name, cls_name = accelerator_info.VLLM_WORKER_EXTENSION_CLS.rsplit(
        ".", 1
    )
    ext_cls = getattr(importlib.import_module(module_name), cls_name)
    self.assertIs(ext_cls, accelerator_info.VllmAcceleratorInfoExtension)
    self.assertTrue(hasattr(ext_cls, accelerator_info.VLLM_DEVICE_RECORDS_RPC))

  def test_vllm_extension_cuda_hint_probes_torch_without_importing_jax(self):
    fake_platforms = types.SimpleNamespace(
        current_platform=types.SimpleNamespace(
            is_cuda_alike=lambda: True,
            is_tpu=lambda: False,
            is_cpu=lambda: False,
        )
    )
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_properties=lambda idx: types.SimpleNamespace(
                uuid=f"GPU-UUID-{idx}", pci_bus_id=None
            ),
            get_device_name=lambda idx: "NVIDIA H100 80GB HBM3",
        )
    )

    def _fake_import(name: str):
      if name == "vllm.platforms":
        return fake_platforms
      if name == "torch":
        return fake_torch
      if name == "jax":
        raise AssertionError("CUDA vLLM worker must not import jax")
      raise ImportError(name)

    with (
        mock.patch.object(
            accelerator_info.importlib,
            "import_module",
            side_effect=_fake_import,
        ),
        mock.patch.object(
            accelerator_info.socket, "gethostname", return_value="gpu-node-7"
        ),
    ):
      ext = accelerator_info.VllmAcceleratorInfoExtension()
      wire_records = ext.tunix_get_accelerator_device_records()

    parsed = [accelerator_info.device_record_from_wire(r) for r in wire_records]
    self.assertEqual(
        parsed,
        [
            accelerator_info.DeviceRecord(
                platform="gpu",
                device_kind="NVIDIA H100 80GB HBM3",
                device_id="uuid:GPU-UUID-0",
                hostname="gpu-node-7",
            ),
            accelerator_info.DeviceRecord(
                platform="gpu",
                device_kind="NVIDIA H100 80GB HBM3",
                device_id="uuid:GPU-UUID-1",
                hostname="gpu-node-7",
            ),
        ],
    )

  def test_vllm_extension_tpu_hint_probes_jax_local_devices(self):
    fake_platforms = types.SimpleNamespace(
        current_platform=types.SimpleNamespace(
            is_cuda_alike=lambda: False,
            is_tpu=lambda: False,
            is_cpu=lambda: False,
            device_type="tpu",
        )
    )
    fake_torch = types.SimpleNamespace(
        tpu=types.SimpleNamespace(is_initialized=lambda: False)
    )
    fake_jax = types.SimpleNamespace(
        devices=lambda: (_ for _ in ()).throw(
            AssertionError("must use local_devices(), not global devices()")
        ),
        local_devices=lambda: [
            types.SimpleNamespace(
                platform="tpu",
                device_kind="TPU7x",
                slice_index=0,
                coords=(0, 0, 0),
                core_on_chip=0,
                id=0,
            ),
            types.SimpleNamespace(
                platform="tpu",
                device_kind="TPU7x",
                slice_index=0,
                coords=(0, 0, 0),
                core_on_chip=1,
                id=1,
            ),
        ],
    )

    def _fake_import(name: str):
      if name == "vllm.platforms":
        return fake_platforms
      if name == "torch":
        return fake_torch
      if name == "jax":
        return fake_jax
      raise ImportError(name)

    with (
        mock.patch.object(
            accelerator_info.importlib,
            "import_module",
            side_effect=_fake_import,
        ),
        mock.patch.object(
            accelerator_info.socket, "gethostname", return_value="tpu-node-0"
        ),
    ):
      ext = accelerator_info.VllmAcceleratorInfoExtension()
      wire_records = ext.tunix_get_accelerator_device_records()

    parsed = [accelerator_info.device_record_from_wire(r) for r in wire_records]
    info = accelerator_info.accelerator_info_from_device_records(
        parsed,
        pool_id="worker:r0",
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v7x",
            num_chips=1,
            num_devices=2,
            devices_per_chip=2,
            pool_id="worker:r0",
        ),
    )

  def test_vllm_extension_torchtpu_oot_platform_probes_torch_tpu_without_jax(
      self,
  ):
    fake_platforms = types.SimpleNamespace(
        current_platform=types.SimpleNamespace(
            is_cuda_alike=lambda: False,
            is_tpu=lambda: False,
            is_cpu=lambda: False,
            device_type="tpu",
        )
    )

    def _strict_internal_device_count():
      raise RuntimeError(
          "torch.tpu.device_count() is internal on PyTorch >= 2.11"
      )

    fake_torch = types.SimpleNamespace(
        accelerator=types.SimpleNamespace(device_count=lambda: 8),
        tpu=types.SimpleNamespace(
            is_initialized=lambda: True,
            device_count=_strict_internal_device_count,
            get_device_properties=lambda: types.SimpleNamespace(
                name="TPU v7", devices_per_chip=2
            ),
        ),
    )

    def _fake_import(name: str):
      if name == "vllm.platforms":
        return fake_platforms
      if name == "torch":
        return fake_torch
      if name == "jax":
        raise AssertionError("TorchTPU vLLM worker must not import jax")
      raise ImportError(name)

    ext = accelerator_info.VllmAcceleratorInfoExtension()
    per_worker = []
    for pid in (1001, 1002, 1003, 1004):
      with (
          mock.patch.object(
              accelerator_info.importlib,
              "import_module",
              side_effect=_fake_import,
          ),
          mock.patch.object(
              accelerator_info.socket, "gethostname", return_value="tpu-host-0"
          ),
          mock.patch.object(accelerator_info.os, "getpid", return_value=pid),
      ):
        worker_records = ext.tunix_get_accelerator_device_records()
        # Each initialized TorchTPU process binds one PJRT device, never
        # looping over host-visible `device_count()`.
        self.assertLen(worker_records, 1)
        per_worker.append(worker_records)

    records = accelerator_info.device_records_from_rpc_results(per_worker)
    info = accelerator_info.accelerator_info_from_device_records(
        records,
        pool_id="worker:r_torchtpu",
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v7x",
            num_chips=2,
            num_devices=4,
            devices_per_chip=2,
            pool_id="worker:r_torchtpu",
        ),
    )

    # Single-device (`TP=1`) worker on a multi-chip host must still emit one
    # record rather than all host-visible devices.
    fake_torch_tp1 = types.SimpleNamespace(
        accelerator=types.SimpleNamespace(device_count=lambda: 4),
        tpu=types.SimpleNamespace(
            is_initialized=lambda: True,
            device_count=_strict_internal_device_count,
            get_device_properties=lambda: types.SimpleNamespace(
                name="TPU v6e", devices_per_chip=1
            ),
        ),
    )

    def _fake_import_tp1(name: str):
      if name == "vllm.platforms":
        return fake_platforms
      if name == "torch":
        return fake_torch_tp1
      if name == "jax":
        raise AssertionError("TorchTPU vLLM worker must not import jax")
      raise ImportError(name)

    with (
        mock.patch.object(
            accelerator_info.importlib,
            "import_module",
            side_effect=_fake_import_tp1,
        ),
        mock.patch.object(
            accelerator_info.socket, "gethostname", return_value="tpu-host-1"
        ),
        mock.patch.object(accelerator_info.os, "getpid", return_value=2001),
    ):
      tp1_wire = ext.tunix_get_accelerator_device_records()
    self.assertLen(tp1_wire, 1)
    tp1_info = accelerator_info.accelerator_info_from_device_records(
        accelerator_info.device_records_from_rpc_results([tp1_wire]),
        pool_id="worker:r_torchtpu_tp1",
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertEqual(
        tp1_info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v6e",
            num_chips=1,
            num_devices=1,
            devices_per_chip=1,
            pool_id="worker:r_torchtpu_tp1",
        ),
    )

  def test_multihost_jax_gpu_probe_uses_local_devices_without_host_inflation(
      self,
  ):
    host_local = {
        "gpu-host-0": [
            types.SimpleNamespace(
                platform="gpu", device_kind="NVIDIA H100 80GB HBM3", id=0
            ),
            types.SimpleNamespace(
                platform="gpu", device_kind="NVIDIA H100 80GB HBM3", id=1
            ),
        ],
        "gpu-host-1": [
            types.SimpleNamespace(
                platform="gpu", device_kind="NVIDIA H100 80GB HBM3", id=2
            ),
            types.SimpleNamespace(
                platform="gpu", device_kind="NVIDIA H100 80GB HBM3", id=3
            ),
        ],
    }
    all_global = host_local["gpu-host-0"] + host_local["gpu-host-1"]
    collected = []
    for host, local_devs in host_local.items():
      fake_jax = types.SimpleNamespace(
          devices=lambda devs=all_global: devs,
          local_devices=lambda devs=local_devs: devs,
      )

      def _fake_import(name: str, jax_mod=fake_jax):
        if name == "jax":
          return jax_mod
        raise ImportError(name)

      with (
          mock.patch.object(
              accelerator_info.importlib,
              "import_module",
              side_effect=_fake_import,
          ),
          mock.patch.object(
              accelerator_info.socket, "gethostname", return_value=host
          ),
      ):
        collected.extend(
            accelerator_info.probe_local_device_records(platform_hint=None)
        )

    info = accelerator_info.accelerator_info_from_device_records(
        collected,
        pool_id="worker:jax_gpu",
        expected_accelerator=execution_target.Accelerator.GPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="gpu",
            family="h100",
            num_chips=4,
            num_devices=4,
            devices_per_chip=1,
            pool_id="worker:jax_gpu",
        ),
    )

  def test_core_on_chip_only_counts_and_rejects_indivisible(self):
    # Records with `core_on_chip` but without `coords`.
    valid = _tpu_records(
        "TPU v5",
        num_chips=2,
        devices_per_chip=2,
        with_coords=False,
        with_core_on_chip=True,
    )
    info = accelerator_info.accelerator_info_from_device_records(
        valid,
        pool_id="worker:v5p",
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v5p",
            num_chips=2,
            num_devices=4,
            devices_per_chip=2,
            pool_id="worker:v5p",
        ),
    )

    indivisible = valid[:-1]
    with self.assertRaisesRegex(ValueError, "not divisible by"):
      accelerator_info.accelerator_info_from_device_records(
          indivisible,
          pool_id="worker:v5p",
          expected_accelerator=execution_target.Accelerator.TPU,
      )

  def test_coords_without_core_on_chip_deduplicates_by_coords_and_device_id(
      self,
  ):
    rank0 = [
        accelerator_info.DeviceRecord(
            platform="tpu",
            device_kind="TPU7x",
            slice_index=0,
            coords=(0, 0, 0),
            core_on_chip=None,
            device_id=0,
            hostname="tpu-host-a",
        ),
        accelerator_info.DeviceRecord(
            platform="tpu",
            device_kind="TPU7x",
            slice_index=0,
            coords=(0, 0, 0),
            core_on_chip=None,
            device_id=1,
            hostname="tpu-host-a",
        ),
    ]
    # Different hostname ensures the fallback `id` key (which includes hostname)
    # cannot deduplicate these records; only the `coords_id` key matches.
    rank1 = [
        accelerator_info.DeviceRecord(
            platform="tpu",
            device_kind="TPU7x",
            slice_index=0,
            coords=(0, 0, 0),
            core_on_chip=None,
            device_id=0,
            hostname="tpu-host-b",
        ),
        accelerator_info.DeviceRecord(
            platform="tpu",
            device_kind="TPU7x",
            slice_index=0,
            coords=(0, 0, 0),
            core_on_chip=None,
            device_id=1,
            hostname="tpu-host-b",
        ),
    ]
    info = accelerator_info.accelerator_info_from_device_records(
        rank0 + rank1,
        pool_id="worker:v7x",
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v7x",
            num_chips=1,
            num_devices=2,
            devices_per_chip=2,
            pool_id="worker:v7x",
        ),
    )

  def test_devices_per_chip_branch_resolves_mode_configurable_and_rejects_conflict(
      self,
  ):
    # `v5p` has fixed_devices_per_chip=None, so omitting coords/core_on_chip
    # relies exclusively on `DeviceRecord.devices_per_chip`.
    records = [
        accelerator_info.DeviceRecord(
            platform="tpu",
            device_kind="TPU v5",
            devices_per_chip=2,
            device_id=f"pid:{pid}",
            hostname="tpu-host-0",
        )
        for pid in (100, 101, 102, 103)
    ]
    info = accelerator_info.accelerator_info_from_device_records(
        records,
        pool_id="worker:v5p_dpc",
        expected_accelerator=execution_target.Accelerator.TPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v5p",
            num_chips=2,
            num_devices=4,
            devices_per_chip=2,
            pool_id="worker:v5p_dpc",
        ),
    )

    conflicting = [
        accelerator_info.DeviceRecord(
            platform="tpu",
            device_kind="TPU v5",
            devices_per_chip=1,
            device_id="pid:100",
            hostname="tpu-host-0",
        ),
        accelerator_info.DeviceRecord(
            platform="tpu",
            device_kind="TPU v5",
            devices_per_chip=2,
            device_id="pid:101",
            hostname="tpu-host-0",
        ),
    ]
    with self.assertRaisesRegex(ValueError, "Conflicting devices_per_chip"):
      accelerator_info.accelerator_info_from_device_records(
          conflicting,
          pool_id="worker:v5p_conflict",
          expected_accelerator=execution_target.Accelerator.TPU,
      )

  def test_accelerator_info_resolver_caches_after_first_resolution(self):
    jax_resolver = accelerator_info.AcceleratorInfoResolver(
        "trainer-0", expected_accelerator=execution_target.Accelerator.TPU
    )
    first_devices = [
        types.SimpleNamespace(
            platform="tpu",
            device_kind="TPU v6 lite",
            slice_index=0,
            coords=(i, 0, 0),
            core_on_chip=0,
            id=i,
        )
        for i in range(4)
    ]
    first_info = jax_resolver.resolve_from_jax(first_devices)
    self.assertTrue(jax_resolver.resolved)
    self.assertIsNotNone(first_info)
    assert first_info is not None
    self.assertEqual(first_info.num_chips, 4)
    # Second call returns cached info without re-evaluating bad inputs.
    second_info = jax_resolver.resolve_from_jax(
        [types.SimpleNamespace(platform="cpu", device_kind="cpu", id=0)]
    )
    self.assertIs(second_info, first_info)

    rpc_resolver = accelerator_info.AcceleratorInfoResolver(
        "rollout-0", expected_accelerator=execution_target.Accelerator.GPU
    )
    first_rpc = [[
        accelerator_info.DeviceRecord(
            platform="gpu",
            device_kind="NVIDIA H100 80GB HBM3",
            device_id="uuid:GPU-0",
            hostname="gpu-0",
        ).to_wire_dict()
    ]]
    first_rpc_info = rpc_resolver.resolve_from_rpc_results(first_rpc)
    self.assertTrue(rpc_resolver.resolved)
    self.assertIs(
        rpc_resolver.resolve_from_rpc_results([[{"invalid": True}]]),
        first_rpc_info,
    )

  def test_vllm_extension_gpu_worker_reports_only_ranks_held_device(self):
    fake_platforms = types.SimpleNamespace(
        current_platform=types.SimpleNamespace(
            is_cuda_alike=lambda: True,
            is_tpu=lambda: False,
            is_cpu=lambda: False,
        )
    )
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 8,  # 8 GPUs visible on host, TP=2 holds 2.
            get_device_properties=lambda idx: types.SimpleNamespace(
                uuid=f"GPU-UUID-{idx}", pci_bus_id=None
            ),
            get_device_name=lambda idx: "NVIDIA H100 80GB HBM3",
        )
    )

    def _fake_import(name: str):
      if name == "vllm.platforms":
        return fake_platforms
      if name == "torch":
        return fake_torch
      raise ImportError(name)

    per_rank = []
    for rank_idx in (0, 1):
      ext = accelerator_info.VllmAcceleratorInfoExtension()
      ext.device = types.SimpleNamespace(type="cuda", index=rank_idx)  # pyrefly: ignore[missing-attribute]
      with (
          mock.patch.object(
              accelerator_info.importlib,
              "import_module",
              side_effect=_fake_import,
          ),
          mock.patch.object(
              accelerator_info.socket, "gethostname", return_value="gpu-node-0"
          ),
      ):
        per_rank.append(ext.tunix_get_accelerator_device_records())

    records = accelerator_info.device_records_from_rpc_results(per_rank)
    info = accelerator_info.accelerator_info_from_device_records(
        records,
        pool_id="worker:r_tp2",
        expected_accelerator=execution_target.Accelerator.GPU,
    )
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="gpu",
            family="h100",
            num_chips=2,
            num_devices=2,
            devices_per_chip=1,
            pool_id="worker:r_tp2",
        ),
    )

  @parameterized.named_parameters(
      dict(testcase_name="gpu_hint_missing_devices", platform_hint="gpu"),
      dict(testcase_name="tpu_hint_missing_devices", platform_hint="tpu"),
  )
  def test_probe_local_device_records_fails_fast_on_non_cpu_hint_without_hw(
      self, platform_hint: str
  ):
    def _missing_import(name: str):
      raise ImportError(name)

    with mock.patch.object(
        accelerator_info.importlib,
        "import_module",
        side_effect=_missing_import,
    ):
      with self.assertRaisesRegex(RuntimeError, "no local"):
        accelerator_info.probe_local_device_records(platform_hint=platform_hint)

  def test_probe_local_device_records_without_hint_falls_back_to_cuda_and_cpu(
      self,
  ):
    fake_torch_cuda = types.SimpleNamespace(
        tpu=None,
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda idx: types.SimpleNamespace(
                uuid="GPU-FALLBACK-0", pci_bus_id=None
            ),
            get_device_name=lambda idx: "NVIDIA H100 80GB HBM3",
        ),
    )

    def _cuda_only_import(name: str):
      if name == "torch":
        return fake_torch_cuda
      raise ImportError(name)

    with (
        mock.patch.object(
            accelerator_info.importlib,
            "import_module",
            side_effect=_cuda_only_import,
        ),
        mock.patch.object(
            accelerator_info.socket, "gethostname", return_value="h0"
        ),
    ):
      recs = accelerator_info.probe_local_device_records(platform_hint=None)
    self.assertLen(recs, 1)
    self.assertEqual(recs[0].platform, "gpu")
    self.assertEqual(recs[0].device_id, "uuid:GPU-FALLBACK-0")

    with (
        mock.patch.object(
            accelerator_info.importlib,
            "import_module",
            side_effect=ImportError("unavailable"),
        ),
        mock.patch.object(
            accelerator_info.socket, "gethostname", return_value="h0"
        ),
    ):
      cpu_recs = accelerator_info.probe_local_device_records(platform_hint=None)
    self.assertEqual(
        cpu_recs,
        [
            accelerator_info.DeviceRecord(
                platform="cpu", device_kind="cpu", device_id=0, hostname="h0"
            )
        ],
    )

  def test_module_has_no_top_level_ml_runtime_imports(self):
    # Re-import `accelerator_info` and its local Tunix dependencies from scratch
    # with ML runtimes blocked in `sys.modules`. Clear parent-package attributes
    # as well as `sys.modules` entries so `from <pkg> import <mod>` actually
    # re-executes every dependency, then restore both on exit to preserve class
    # identity for subsequent tests.
    roots = (
        "jax",
        "flax",
        "optax",
        "torch",
        "jaxtyping",
        "vllm",
        "pathwaysutils",
        "tpu_sync",
    )
    prefixes = tuple(f"{r}." for r in roots)
    blocked = dict.fromkeys(
        (*roots, *(k for k in sys.modules if k.startswith(prefixes))),
        None,
    )
    fresh_modules = (
        ("tunix.common", "accelerator_specs"),
        ("tunix.dist_rl.common", "datatypes"),
        ("tunix.dist_rl.common", "execution_target"),
        ("tunix.dist_rl.worker", "accelerator_info"),
    )
    originals = {
        f"{parent}.{attr}": sys.modules[f"{parent}.{attr}"]
        for parent, attr in fresh_modules
    }
    try:
      with mock.patch.dict(sys.modules, blocked):
        for parent_name, attr in fresh_modules:
          sys.modules.pop(f"{parent_name}.{attr}", None)
          parent = sys.modules[parent_name]
          if hasattr(parent, attr):
            delattr(parent, attr)
        fresh = importlib.import_module("tunix.dist_rl.worker.accelerator_info")
        self.assertIsNotNone(fresh.AcceleratorInfoResolver)
        for full_name, orig_mod in originals.items():
          self.assertIn(full_name, sys.modules)
          self.assertIsNot(sys.modules[full_name], orig_mod)
    finally:
      for parent_name, attr in fresh_modules:
        setattr(
            sys.modules[parent_name],
            attr,
            originals[f"{parent_name}.{attr}"],
        )
    for parent_name, attr in fresh_modules:
      self.assertIs(
          getattr(sys.modules[parent_name], attr),
          originals[f"{parent_name}.{attr}"],
      )


if __name__ == "__main__":
  absltest.main()
