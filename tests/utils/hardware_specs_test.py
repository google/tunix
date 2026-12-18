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
from tunix.utils import hardware_specs


class HardwareSpecsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("v7x_jax", "TPU7x", 2307.0),
      ("v7x_slice", "tpu7x:2x2x4", 2307.0),
      ("v7x_hyphen", "tpu-v7x-slice", 2307.0),
      ("v7x_legacy", "TPU v7", 2307.0),
      ("v6e", "TPU v6e", 918.0),
      ("v6_litepod", "v6litepod-8", 918.0),
      ("v6e_compact", "tpuv6e:2x4", 918.0),
      ("v5e_lite", "TPU v5 lite", 197.0),
      ("v5e_compact", "tpuv5e:4x4", 197.0),
      ("v5e_podslice_hyphen", "tpu-v5-lite-podslice", 197.0),
      ("v5e_podslice_underscore", "tpu-v5-lite_podslice", 197.0),
      ("v5e_litepod_hyphen", "tpu-v5-litepod", 197.0),
      ("v5e_litepod_space", "TPU v5 litepod", 197.0),
      ("v5e_litepod_prefix", "v5litepod-8", 197.0),
      ("v5e_underscore", "tpu_v5_lite", 197.0),
      ("v5p", "TPU v5", 459.0),
      ("v5_compact", "tpuv5:4x4x4", 459.0),
      ("v5p_compact", "tpuv5p:2x2x2", 459.0),
      ("v4", "TPU v4", 275.0),
      ("v4_compact", "tpuv4:2x2x1", 275.0),
      ("b200", "NVIDIA B200", 2250.0),
      ("gb200", "NVIDIA GB200", 2250.0),
      ("h200", "NVIDIA H200", 989.0),
      ("gh200", "NVIDIA GH200 480GB", 989.0),
      ("h100", "NVIDIA H100", 989.0),
      ("a100", "NVIDIA A100", 312.0),
      ("l4", "NVIDIA L4", 121.0),
      ("direct_family_key", "v6e", 918.0),
      ("reject_l40s", "NVIDIA L40S", None),
      ("reject_v7e", "TPU v7e", None),
      ("reject_tpu7l", "TPU7l", None),
      ("reject_bare_7x", "7x", None),
      ("reject_v4_lite", "TPU v4 lite", None),
      ("reject_v4_litepod", "TPU v4 litepod", None),
      ("reject_v4_litepod_hyphen", "tpu-v4-litepod", None),
      ("reject_v4_lite_compact", "tpuv4lite", None),
      ("reject_cpu", "cpu", None),
      ("reject_none", None, None),
  )
  def test_peak_bf16_tflops_per_chip(self, device_kind, expected):
    self.assertEqual(
        hardware_specs.peak_bf16_tflops_per_chip(device_kind), expected
    )

  def test_peak_bf16_tflops_by_family_is_immutable(self):
    with self.assertRaises(TypeError):
      hardware_specs.PEAK_BF16_TFLOPS_BY_FAMILY["v4"] = 0.0  # type: ignore[index]


if __name__ == "__main__":
  absltest.main()
