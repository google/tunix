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

from absl.testing import absltest
from absl.testing import parameterized
from tunix.common import accelerator_specs


class AcceleratorSpecsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="jax_v5_lite",
          device_kind="TPU v5 lite",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="slice_v5_lite_podslice",
          device_kind="tpu-v5-lite-podslice",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="v5litepod_8",
          device_kind="v5litepod-8",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="v5litepod_16",
          device_kind="v5litepod-16",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="tpu_v5e",
          device_kind="TPU v5e",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="v5e8",
          device_kind="v5e8",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="v5e1_upper",
          device_kind="V5E1",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="tpuv5e4",
          device_kind="tpuv5e4",
          expected_family="v5e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="jax_v5p",
          device_kind="TPU v5",
          expected_family="v5p",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=None,
      ),
      dict(
          testcase_name="v5p_8",
          device_kind="v5p-8",
          expected_family="v5p",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=None,
      ),
      dict(
          testcase_name="slice_v5p",
          device_kind="tpu-v5p-slice",
          expected_family="v5p",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=None,
      ),
      dict(
          testcase_name="jax_v6e",
          device_kind="TPU v6 lite",
          expected_family="v6e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="v6e_8",
          device_kind="v6e-8",
          expected_family="v6e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="slice_v6ea",
          device_kind="tpu-v6ea-slice",
          expected_family="v6e",
          expected_kind="tpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="tpu7x",
          device_kind="TPU7x",
          expected_family="v7x",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=2,
      ),
      dict(
          testcase_name="tpu7x_8",
          device_kind="tpu7x-8",
          expected_family="v7x",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=2,
      ),
      dict(
          testcase_name="jax_v7",
          device_kind="TPU v7",
          expected_family="v7x",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=2,
      ),
      dict(
          testcase_name="tpu_v7x_slice",
          device_kind="tpu-v7x-slice",
          expected_family="v7x",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=2,
      ),
      dict(
          testcase_name="jax_v4",
          device_kind="TPU v4",
          expected_family="v4",
          expected_kind="tpu",
          expected_tc=2,
          expected_fixed_dpc=None,
      ),
      dict(
          testcase_name="nvidia_h200",
          device_kind="NVIDIA H200",
          expected_family="h200",
          expected_kind="gpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="nvidia_h100",
          device_kind="NVIDIA H100 80GB HBM3",
          expected_family="h100",
          expected_kind="gpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="nvidia_a100",
          device_kind="NVIDIA A100-SXM4-40GB",
          expected_family="a100",
          expected_kind="gpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="nvidia_l4",
          device_kind="NVIDIA L4",
          expected_family="l4",
          expected_kind="gpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="nvidia_gb200",
          device_kind="NVIDIA GB200",
          expected_family="b200",
          expected_kind="gpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="nvidia_b200",
          device_kind="NVIDIA B200",
          expected_family="b200",
          expected_kind="gpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="cpu",
          device_kind="cpu",
          expected_family="cpu",
          expected_kind="cpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
      dict(
          testcase_name="tfrt_cpu",
          device_kind="TFRT_CPU_0",
          expected_family="cpu",
          expected_kind="cpu",
          expected_tc=1,
          expected_fixed_dpc=1,
      ),
  )
  def test_find_spec_from_device_kind(
      self,
      device_kind: str,
      expected_family: str,
      expected_kind: str,
      expected_tc: int,
      expected_fixed_dpc: int | None,
  ):
    spec = accelerator_specs.find_spec_from_device_kind(device_kind)
    self.assertIsNotNone(spec)
    assert spec is not None
    self.assertEqual(spec.family, expected_family)
    self.assertEqual(spec.accelerator_kind, expected_kind)
    self.assertEqual(spec.tensorcores_per_chip, expected_tc)
    self.assertEqual(spec.fixed_devices_per_chip, expected_fixed_dpc)

  @parameterized.named_parameters(
      dict(testcase_name="empty", device_kind=""),
      dict(testcase_name="whitespace", device_kind="   "),
      dict(testcase_name="nvidia_l40s", device_kind="NVIDIA L40S"),
      dict(testcase_name="nvidia_l40", device_kind="NVIDIA L40"),
      dict(testcase_name="generic_gpu", device_kind="gpu"),
      dict(testcase_name="unlisted_tpu_v3", device_kind="TPU v3"),
      dict(testcase_name="unlisted_tpu_v4_lite", device_kind="TPU v4 lite"),
      dict(testcase_name="unlisted_tpu_v4lite_compact", device_kind="v4lite-8"),
      dict(testcase_name="unlisted_tpu_v4e", device_kind="TPU v4e"),
      dict(testcase_name="unknown", device_kind="Quantum-9000"),
  )
  def test_find_spec_from_device_kind_returns_none_for_unknown(
      self, device_kind: str
  ):
    self.assertIsNone(accelerator_specs.find_spec_from_device_kind(device_kind))

  def test_spec_for_family_rejects_unknown_and_raw_strings(self):
    self.assertEqual(accelerator_specs.spec_for_family("v5p").family, "v5p")
    with self.assertRaisesRegex(ValueError, "Unknown accelerator family"):
      accelerator_specs.spec_for_family("TPU v5")


if __name__ == "__main__":
  absltest.main()
