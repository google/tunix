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

"""Zero-ML-dependency accelerator peak BF16 TFLOP/s fallback specs.

Shared by both JAX (`tunix/utils/topology.py`) and PyTorch/TorchTitan
(`tunix/experimental/torchtitan/worker.py`) trainers without pulling JAX or
PyTorch into each other's dependency graphs.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
import types

# Published dense bf16 peak TFLOP/s per physical chip by normalized family.
PEAK_BF16_TFLOPS_BY_FAMILY: Mapping[str, float] = types.MappingProxyType({
    "v4": 275.0,
    "v5e": 197.0,
    "v5p": 459.0,
    "v6e": 918.0,
    "v7x": 2307.0,
    "b200": 2250.0,
    "h200": 989.0,
    "h100": 989.0,
    "a100": 312.0,
    "l4": 121.0,
})

# Separators (whitespace, `_`, `-`) are collapsed to `-` before matching, so
# alphanumeric boundary matchers match names like "v5litepod-8",
# "tpu-v5-lite_podslice", "tpu_v5_lite", "tpuv5:4x4x4", "tpuv5e:4x4",
# "tpuv6e:2x4", "TPU7x", "tpu7x:2x2x4", and "NVIDIA GH200 480GB" while
# rejecting "NVIDIA L40S" as "l4" and "TPU v4 lite" / "tpu-v4-litepod" as "v4".
# More specific variants (v5 lite / v5e) MUST precede broader prefixes (v5).
_B_START = r"(?<![a-z0-9])"
_TPU_START = r"(?<![a-z0-9])(?:tpu)?"
_B_END = r"(?![a-z0-9])"
_SEP_RE = re.compile(r"[\s_-]+")
_DEVICE_KIND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"{_B_START}(?:tpu-?v?|v)7x?{_B_END}"), "v7x"),
    (re.compile(rf"{_TPU_START}v6(?:-?lite(?:pod)?|e)?{_B_END}"), "v6e"),
    (re.compile(rf"{_TPU_START}v5(?:-?lite(?:pod)?|e){_B_END}"), "v5e"),
    (re.compile(rf"{_TPU_START}v5p?{_B_END}"), "v5p"),
    (re.compile(rf"{_TPU_START}v4{_B_END}(?!-lite)"), "v4"),
    (re.compile(rf"{_B_START}g?b200{_B_END}"), "b200"),
    (re.compile(rf"{_B_START}g?h200{_B_END}"), "h200"),
    (re.compile(rf"{_B_START}h100{_B_END}"), "h100"),
    (re.compile(rf"{_B_START}a100{_B_END}"), "a100"),
    (re.compile(rf"{_B_START}l4{_B_END}"), "l4"),
)


def normalize_device_kind(device_kind: str | None) -> str | None:
  """Maps a raw accelerator kind or slice name to a normalized family key."""
  if not device_kind:
    return None
  normalized = _SEP_RE.sub("-", device_kind.lower())
  for pattern, family in _DEVICE_KIND_PATTERNS:
    if pattern.search(normalized):
      return family
  return None


def peak_bf16_tflops_per_chip(
    device_kind_or_family: str | None,
) -> float | None:
  """Returns published dense bf16 peak TFLOP/s per physical chip, or None."""
  family = normalize_device_kind(device_kind_or_family)
  return PEAK_BF16_TFLOPS_BY_FAMILY[family] if family is not None else None
