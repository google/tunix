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

"""Zero-dependency canonical accelerator family specs for Tunix.

Provides a single pure-Python source of truth mapping raw runtime device strings
(for example `jax.Device.device_kind`, TPU slice aliases, or GPU product names)
to canonical accelerator families, physical TensorCores per chip, and mode-safe
runtime devices-per-chip bounds.

Keeping this module dependency-free (`deps = []`) allows both JAX-free
orchestrator packages and JAX/PyTorch/vLLM workers to share one specification.
"""

from collections.abc import Mapping
import dataclasses
import re
import types
from typing import Literal

AcceleratorKind = Literal["tpu", "gpu", "cpu"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class AcceleratorSpec:
  """Static hardware specification for one canonical accelerator family.

  Attributes:
    family: Canonical lowercase family name (e.g. `"v7x"`, `"v5p"`, `"h100"`).
    accelerator_kind: Coarse hardware category (`"tpu"`, `"gpu"`, or `"cpu"`).
    tensorcores_per_chip: Physical TensorCores per chip (2 on v4/v5p/v7x; 1 on
      v5e/v6e, GPUs, and CPU). Distinct from runtime `devices_per_chip` because
      megacore exposes 1 JAX device per chip.
    fixed_devices_per_chip: Runtime devices per chip when unambiguous across
      execution modes (`1` for v5e/v6e/GPU/CPU, `2` for v7x), or `None` for
      families whose runtime devices-per-chip depends on megacore mode (`v4`,
      `v5p`).
  """

  family: str
  accelerator_kind: AcceleratorKind
  tensorcores_per_chip: int
  fixed_devices_per_chip: int | None


_SPECS: tuple[AcceleratorSpec, ...] = (
    AcceleratorSpec(
        family="v4",
        accelerator_kind="tpu",
        tensorcores_per_chip=2,
        fixed_devices_per_chip=None,
    ),
    AcceleratorSpec(
        family="v5e",
        accelerator_kind="tpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
    AcceleratorSpec(
        family="v5p",
        accelerator_kind="tpu",
        tensorcores_per_chip=2,
        fixed_devices_per_chip=None,
    ),
    AcceleratorSpec(
        family="v6e",
        accelerator_kind="tpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
    AcceleratorSpec(
        family="v7x",
        accelerator_kind="tpu",
        tensorcores_per_chip=2,
        fixed_devices_per_chip=2,
    ),
    AcceleratorSpec(
        family="b200",
        accelerator_kind="gpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
    AcceleratorSpec(
        family="h200",
        accelerator_kind="gpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
    AcceleratorSpec(
        family="h100",
        accelerator_kind="gpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
    AcceleratorSpec(
        family="a100",
        accelerator_kind="gpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
    AcceleratorSpec(
        family="l4",
        accelerator_kind="gpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
    AcceleratorSpec(
        family="cpu",
        accelerator_kind="cpu",
        tensorcores_per_chip=1,
        fixed_devices_per_chip=1,
    ),
)

SPECS_BY_FAMILY: Mapping[str, AcceleratorSpec] = types.MappingProxyType(
    {spec.family: spec for spec in _SPECS}
)

_SEPARATOR_RE = re.compile(r"[-_]+")

# Ordered pattern rules after lowercasing and collapsing `-`/`_` to spaces.
# More specific rules (`v5 lite`/`v5lite`/`v5e`) MUST precede `v5` (which JAX
# reports for TPU v5p). Whole-token matching on `l4` avoids misclassifying L40S.
_DEVICE_KIND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"v5\s*lite|v5e(?![0-9])"), "v5e"),
    (re.compile(r"v5(?![0-9])"), "v5p"),
    (re.compile(r"v6(?![0-9])"), "v6e"),
    (re.compile(r"tpu7x|v7(?![0-9])"), "v7x"),
    (re.compile(r"v4(?![0-9])"), "v4"),
    (re.compile(r"b200(?![0-9])"), "b200"),
    (re.compile(r"h200(?![0-9])"), "h200"),
    (re.compile(r"h100(?![0-9])"), "h100"),
    (re.compile(r"a100(?![0-9])"), "a100"),
    (re.compile(r"(?<![a-z0-9])l4(?![a-z0-9])"), "l4"),
    (re.compile(r"(?<![a-z0-9])cpu(?![a-z0-9])"), "cpu"),
)


def spec_for_family(family: str) -> AcceleratorSpec:
  """Returns the `AcceleratorSpec` for a canonical family name.

  Args:
    family: Canonical lowercase family name (for example `"v5p"` or `"h100"`).

  Returns:
    Matching `AcceleratorSpec`.

  Raises:
    ValueError: If `family` is unknown.
  """
  spec = SPECS_BY_FAMILY.get(family)
  if spec is None:
    raise ValueError(
        f"Unknown accelerator family {family!r}; expected one of"
        f" {sorted(SPECS_BY_FAMILY)}."
    )
  return spec


def find_spec_from_device_kind(device_kind: str) -> AcceleratorSpec | None:
  """Resolves a raw runtime `device_kind` or TPU type string, or returns `None`.

  Args:
    device_kind: Raw runtime string such as `"TPU v5 lite"`, `"TPU v5"`,
      `"TPU7x"`, `"tpu-v6e-slice"`, `"NVIDIA H100 80GB HBM3"`, or `"cpu"`.

  Returns:
    Matching `AcceleratorSpec`, or `None` if `device_kind` is empty or unlisted.
  """
  normalized = _SEPARATOR_RE.sub(" ", device_kind.strip().lower())
  if not normalized:
    return None
  if normalized in SPECS_BY_FAMILY:
    return SPECS_BY_FAMILY[normalized]
  for pattern, family in _DEVICE_KIND_PATTERNS:
    if pattern.search(normalized):
      return SPECS_BY_FAMILY[family]
  return None


def spec_from_device_kind(device_kind: str) -> AcceleratorSpec:
  """Resolves a raw runtime `device_kind` or TPU type string to its spec.

  Args:
    device_kind: Raw runtime string such as `"TPU v5 lite"`, `"TPU v5"`,
      `"TPU7x"`, `"tpu-v6e-slice"`, `"NVIDIA H100 80GB HBM3"`, or `"cpu"`.

  Returns:
    Matching `AcceleratorSpec`.

  Raises:
    ValueError: If `device_kind` is empty or does not match any supported
      accelerator family.
  """
  if not device_kind.strip():
    raise ValueError("device_kind must be a non-empty string.")
  spec = find_spec_from_device_kind(device_kind)
  if spec is None:
    raise ValueError(
        f"Unsupported accelerator device_kind {device_kind!r}; cannot resolve"
        f" to a known family in {sorted(SPECS_BY_FAMILY)}."
    )
  return spec
