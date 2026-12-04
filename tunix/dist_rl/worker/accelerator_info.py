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

"""Runtime accelerator hardware discovery and pool-ID helpers for workers.

Kept free of top-level JAX/PyTorch imports so pure-Python workers, mock doubles,
and TorchTitan workers can share the same canonical chip-counting and `pool_id`
derivation logic without pulling JAX into non-JAX targets.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import importlib
import os
import socket
from typing import Any

from tunix.common import accelerator_specs
from tunix.dist_rl.common import datatypes

VLLM_WORKER_EXTENSION_CLS = (
    "tunix.dist_rl.worker.accelerator_info.VllmAcceleratorInfoExtension"
)
VLLM_DEVICE_RECORDS_RPC = "tunix_get_accelerator_device_records"


@dataclasses.dataclass(frozen=True, kw_only=True)
class DeviceRecord:
  """Backend-neutral snapshot of one logical device visible to a worker.

  Attributes:
    platform: Raw runtime platform string (`"tpu"`, `"gpu"`, `"cuda"`, `"cpu"`).
    device_kind: Raw runtime device kind string (e.g. `"TPU v5"`, `"TPU v5
      lite"`, `"TPU7x"`, `"NVIDIA H100 80GB HBM3"`, `"cpu"`).
    slice_index: Optional TPU slice index (`jax.Device.slice_index`).
    coords: Optional physical chip coordinate tuple (`jax.Device.coords`).
    core_on_chip: Optional core index within the physical chip
      (`jax.Device.core_on_chip`).
    device_id: Optional device identifier (`jax.Device.id`, GPU PCI bus ID, or
      rank index) used to deduplicate collective RPC results when coordinates
      are unavailable.
  """

  platform: str
  device_kind: str
  slice_index: int | None = None
  coords: tuple[int, ...] | None = None
  core_on_chip: int | None = None
  device_id: int | str | None = None

  def to_wire_dict(self) -> dict[str, Any]:
    """Serializes to msgpack/JSON-safe primitives for vLLM collective_rpc."""
    return {
        "platform": self.platform,
        "device_kind": self.device_kind,
        "slice_index": self.slice_index,
        "coords": list(self.coords) if self.coords is not None else None,
        "core_on_chip": self.core_on_chip,
        "device_id": self.device_id,
    }


def device_record_from_wire(
    raw: DeviceRecord | Mapping[str, Any],
) -> DeviceRecord:
  """Converts a `DeviceRecord` or wire dict from `collective_rpc`."""
  if isinstance(raw, DeviceRecord):
    return raw
  if not isinstance(raw, Mapping):
    raise TypeError(
        f"Expected DeviceRecord or mapping from collective_rpc, got {raw!r}."
    )
  raw_coords = raw.get("coords")
  coords = tuple(int(c) for c in raw_coords) if raw_coords is not None else None
  raw_slice = raw.get("slice_index")
  raw_core = raw.get("core_on_chip")
  return DeviceRecord(
      platform=str(raw["platform"]),
      device_kind=str(raw["device_kind"]),
      slice_index=int(raw_slice) if raw_slice is not None else None,
      coords=coords,
      core_on_chip=int(raw_core) if raw_core is not None else None,
      device_id=raw.get("device_id"),
  )


def device_records_from_rpc_results(
    per_worker: Sequence[Sequence[DeviceRecord | Mapping[str, Any]]],
) -> list[DeviceRecord]:
  """Flattens per-worker `collective_rpc` payloads into `DeviceRecord`s."""
  records: list[DeviceRecord] = []
  for worker_recs in per_worker:
    for rec in worker_recs:
      records.append(device_record_from_wire(rec))
  return records


def probe_local_device_records() -> list[DeviceRecord]:
  """Probes local JAX TPU/GPU, PyTorch CUDA, or CPU devices lazily."""
  jax_devices: list[Any] = []
  try:
    jax_mod = importlib.import_module("jax")
    jax_devices = list(jax_mod.devices())
    if jax_devices and any(
        str(d.platform).lower() != "cpu" for d in jax_devices
    ):
      return [device_record_from_jax_device(d) for d in jax_devices]
  except ImportError:
    pass

  try:
    torch_mod = importlib.import_module("torch")
    if torch_mod.cuda.is_available() and torch_mod.cuda.device_count() > 0:
      records: list[DeviceRecord] = []
      for idx in range(torch_mod.cuda.device_count()):
        props = torch_mod.cuda.get_device_properties(idx)
        # External PyTorch device properties may omit `pci_bus_id`.
        pci_id = getattr(props, "pci_bus_id", None)
        records.append(
            DeviceRecord(
                platform="gpu",
                device_kind=str(torch_mod.cuda.get_device_name(idx)),
                device_id=str(pci_id) if pci_id is not None else idx,
            )
        )
      return records
  except ImportError:
    pass

  if jax_devices:
    return [device_record_from_jax_device(d) for d in jax_devices]
  return [DeviceRecord(platform="cpu", device_kind="cpu", device_id=0)]


class VllmAcceleratorInfoExtension:
  """vLLM worker extension exposing wire-safe local accelerator device records."""

  def tunix_get_accelerator_device_records(self) -> list[dict[str, Any]]:
    """Returns msgpack-safe device record dicts for this vLLM worker process."""
    return [rec.to_wire_dict() for rec in probe_local_device_records()]


def worker_pool_id(worker_id: str, *, pool_id: str | None = None) -> str:
  """Returns `pool_id` when given, else the default disaggregated `pool_id`."""
  if pool_id is not None:
    return pool_id
  if not worker_id or not worker_id.strip():
    raise ValueError(f"worker_id must be non-empty, got {worker_id!r}.")
  return f"worker:{worker_id}"


def resolve_pool_id(
    *,
    worker_id: str,
    placement: str = "disaggregated",
    backend_target: str | None = None,
    hostname: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
  """Derives a deterministic `pool_id` for disaggregated or colocated runs.

  In `disaggregated` placement, each worker owns an exclusive slice and gets
  `"worker:<worker_id>"`. In `colocated` placement, co-resident worker processes
  that bind to the same visible device mask (or Pathways backend target) derive
  the exact same `pool_id` independently with zero cross-process coordination.

  Args:
    worker_id: Worker identifier.
    placement: Placement mode (`"disaggregated"` or `"colocated"`).
    backend_target: Optional Pathways backend target address when running
      colocated Pathways clients.
    hostname: Optional hostname override (defaults to `socket.gethostname()`).
    environ: Optional environment mapping override (defaults to `os.environ`).

  Returns:
    Deterministic non-empty `pool_id` string.

  Raises:
    ValueError: If `placement` is unsupported or `worker_id` is empty.
  """
  mode = placement.strip().lower()
  if mode == "disaggregated":
    return worker_pool_id(worker_id)
  if mode != "colocated":
    raise ValueError(
        f"Unsupported placement {placement!r}; expected 'disaggregated' or"
        " 'colocated'."
    )
  if backend_target is not None and backend_target.strip():
    return f"colocated:pathways:{backend_target.strip()}"
  env = os.environ if environ is None else environ
  host = hostname if hostname is not None else socket.gethostname()
  raw_mask = env.get("TPU_VISIBLE_CHIPS") or env.get("CUDA_VISIBLE_DEVICES")
  if raw_mask and raw_mask.strip():
    tokens = sorted(tok.strip() for tok in raw_mask.split(",") if tok.strip())
    mask_part = ",".join(tokens) if tokens else "all"
  else:
    mask_part = "all"
  return f"colocated:{host}:{mask_part}"


def cpu_accelerator_info(
    worker_id: str,
    *,
    num_devices: int = 1,
    pool_id: str | None = None,
) -> datatypes.AcceleratorInfo:
  """Builds a canonical CPU `AcceleratorInfo` with `num_chips=0`."""
  return datatypes.AcceleratorInfo(
      accelerator_kind="cpu",
      family="cpu",
      num_chips=0,
      num_devices=num_devices,
      devices_per_chip=1,
      pool_id=pool_id if pool_id is not None else worker_pool_id(worker_id),
  )


def _normalize_platform(platform: str) -> str:
  low = platform.strip().lower()
  if low in ("cuda", "rocm", "gpu"):
    return "gpu"
  if low in ("tpu", "cpu"):
    return low
  raise ValueError(
      f"Unsupported accelerator platform {platform!r}; expected 'tpu', 'gpu',"
      " or 'cpu'."
  )


def _deduplicate_records(
    records: Sequence[DeviceRecord],
) -> list[DeviceRecord]:
  """Deduplicates device records returned by multi-rank collective RPCs."""
  seen: set[Any] = set()
  unique: list[DeviceRecord] = []
  for rec in records:
    if rec.coords is not None and rec.core_on_chip is not None:
      key: Any = (
          "coords_core",
          rec.slice_index or 0,
          rec.coords,
          rec.core_on_chip,
      )
    elif rec.coords is not None:
      key = ("coords_id", rec.slice_index or 0, rec.coords, rec.device_id)
    elif rec.device_id is not None:
      key = ("id", rec.device_id)
    else:
      unique.append(rec)
      continue
    if key not in seen:
      seen.add(key)
      unique.append(rec)
  return unique


def _resolve_chips_and_dpc(
    active_records: Sequence[DeviceRecord],
    spec: accelerator_specs.AcceleratorSpec,
    explicit_devices_per_chip: int | None,
) -> tuple[int, int]:
  """Computes `(num_chips, devices_per_chip)` from coords, cores, or family spec."""
  num_devices = len(active_records)
  if all(rec.coords is not None for rec in active_records):
    num_chips = len(
        {(rec.slice_index or 0, rec.coords) for rec in active_records}
    )
    if num_devices % num_chips != 0:
      raise ValueError(
          f"Non-uniform devices per chip: {num_devices} devices across"
          f" {num_chips} unique physical chip coordinates."
      )
    return num_chips, num_devices // num_chips

  if all(rec.core_on_chip is not None for rec in active_records):
    devices_per_chip = len({rec.core_on_chip for rec in active_records})
  elif spec.fixed_devices_per_chip is not None:
    devices_per_chip = spec.fixed_devices_per_chip
  elif explicit_devices_per_chip is not None:
    devices_per_chip = explicit_devices_per_chip
  else:
    raise ValueError(
        "Cannot determine runtime devices_per_chip for mode-configurable"
        f" family {spec.family!r}: devices omit both coords and core_on_chip,"
        " and no explicit_devices_per_chip override was provided."
    )
  if devices_per_chip <= 0 or num_devices % devices_per_chip != 0:
    raise ValueError(
        f"Device count {num_devices} is not divisible by"
        f" devices_per_chip={devices_per_chip} for family {spec.family!r}."
    )
  return num_devices // devices_per_chip, devices_per_chip


def accelerator_info_from_device_records(
    records: Sequence[DeviceRecord],
    *,
    pool_id: str,
    expected_accelerator: str | None = None,
    explicit_devices_per_chip: int | None = None,
    deduplicate: bool = False,
) -> datatypes.AcceleratorInfo:
  """Builds a validated `AcceleratorInfo` from runtime `DeviceRecord`s.

  Deduplicates physical chip coordinates `(slice_index, coords)` before falling
  back to `core_on_chip` or fixed-mode family specs. Fails fast on Pathways CPU
  fallback (`expected_accelerator` mismatch) and on mode-ambiguous families
  (`v4`, `v5p`) when neither coordinates, `core_on_chip`, nor
  `explicit_devices_per_chip` is available.

  Args:
    records: Non-empty sequence of logical devices held by the worker process.
    pool_id: Deterministic `pool_id` for this worker's physical chip pool.
    expected_accelerator: Optional expected accelerator kind (`"tpu"`, `"gpu"`,
      or `"cpu"`). Raises `ValueError` on mismatch.
    explicit_devices_per_chip: Optional explicit runtime devices-per-chip
      override for mode-configurable families (`v4`, `v5p`) when runtime
      coordinates are absent.
    deduplicate: Whether to deduplicate repeated device entries across
      collective RPC results.

  Returns:
    Validated `datatypes.AcceleratorInfo`.

  Raises:
    ValueError: If `records` is empty, heterogeneous, mismatches
      `expected_accelerator`, or has ambiguous mode-configurable topology.
  """
  if not records:
    raise ValueError("Cannot derive AcceleratorInfo from an empty device list.")
  active_records = (
      _deduplicate_records(records) if deduplicate else list(records)
  )
  platforms = {_normalize_platform(rec.platform) for rec in active_records}
  if len(platforms) != 1:
    raise ValueError(
        f"Heterogeneous device platforms in one worker: {sorted(platforms)}."
    )
  platform = next(iter(platforms))
  if expected_accelerator is not None and platform != _normalize_platform(
      expected_accelerator
  ):
    raise ValueError(
        f"Observed accelerator platform {platform!r} does not match expected"
        f" target {_normalize_platform(expected_accelerator)!r} (possible"
        " silent fallback to CPU)."
    )
  if platform == "cpu":
    return datatypes.AcceleratorInfo(
        accelerator_kind="cpu",
        family="cpu",
        num_chips=0,
        num_devices=len(active_records),
        devices_per_chip=1,
        pool_id=pool_id,
    )

  spec = accelerator_specs.spec_from_device_kind(active_records[0].device_kind)
  if spec.accelerator_kind != platform:
    raise ValueError(
        f"Device kind {active_records[0].device_kind!r} resolves to"
        f" {spec.accelerator_kind!r}, which conflicts with platform"
        f" {platform!r}."
    )
  num_chips, devices_per_chip = _resolve_chips_and_dpc(
      active_records, spec, explicit_devices_per_chip
  )
  return datatypes.AcceleratorInfo(
      accelerator_kind=spec.accelerator_kind,
      family=spec.family,
      num_chips=num_chips,
      num_devices=len(active_records),
      devices_per_chip=devices_per_chip,
      pool_id=pool_id,
  )


def device_record_from_jax_device(device: Any) -> DeviceRecord:
  """Extracts a serializable `DeviceRecord` from a `jax.Device` object."""
  # External `jax.Device` proxy/CPU implementations omit optional TPU
  # topology attributes (`slice_index`, `coords`, `core_on_chip`).
  raw_coords = getattr(device, "coords", None)
  coords = tuple(int(c) for c in raw_coords) if raw_coords is not None else None
  raw_slice = getattr(device, "slice_index", None)
  raw_core = getattr(device, "core_on_chip", None)
  raw_id = getattr(device, "id", None)
  return DeviceRecord(
      platform=str(device.platform),
      device_kind=str(device.device_kind),
      slice_index=int(raw_slice) if raw_slice is not None else None,
      coords=coords,
      core_on_chip=int(raw_core) if raw_core is not None else None,
      device_id=int(raw_id) if raw_id is not None else None,
  )


def accelerator_info_from_jax_devices(
    devices: Sequence[Any],
    *,
    pool_id: str,
    expected_accelerator: str | None = None,
    explicit_devices_per_chip: int | None = None,
    deduplicate: bool = False,
) -> datatypes.AcceleratorInfo:
  """Builds `AcceleratorInfo` directly from a sequence of `jax.Device`s."""
  return accelerator_info_from_device_records(
      [device_record_from_jax_device(d) for d in devices],
      pool_id=pool_id,
      expected_accelerator=expected_accelerator,
      explicit_devices_per_chip=explicit_devices_per_chip,
      deduplicate=deduplicate,
  )


def accelerator_info_from_torch_env(
    *,
    worker_id: str,
    world_size: int,
    device_type: str,
    accelerator_family: str | None = None,
    accelerator_type: str | None = None,
    devices_per_chip: int | None = None,
    pool_id: str | None = None,
) -> datatypes.AcceleratorInfo:
  """Builds `AcceleratorInfo` for PyTorch/TorchTitan workers without JAX.

  Args:
    worker_id: Worker identifier (used for default `pool_id`).
    world_size: Total number of logical ranks (`WORLD_SIZE`).
    device_type: PyTorch device type (`"tpu"`, `"cuda"`, `"gpu"`, or `"cpu"`).
    accelerator_family: Optional canonical family passed by the cluster
      launcher.
    accelerator_type: Optional raw accelerator type string (e.g.
      `TPU_ACCELERATOR_TYPE` on GKE or cloud runtimes).
    devices_per_chip: Optional explicit runtime devices per chip. Required for
      mode-configurable families (`v4`, `v5p`).
    pool_id: Optional explicit `pool_id`.

  Returns:
    Validated `datatypes.AcceleratorInfo`.

  Raises:
    ValueError: If `world_size < 1`, accelerator type is missing/ambiguous, or
      `world_size` is not divisible by `devices_per_chip`.
  """
  if isinstance(world_size, bool) or world_size < 1:
    raise ValueError(f"world_size must be a positive int, got {world_size!r}.")
  resolved_pool = pool_id if pool_id is not None else worker_pool_id(worker_id)
  platform = _normalize_platform(device_type)
  if platform == "cpu":
    return cpu_accelerator_info(
        worker_id, num_devices=world_size, pool_id=resolved_pool
    )
  if accelerator_family is not None:
    spec = accelerator_specs.spec_for_family(accelerator_family)
  elif accelerator_type is not None:
    spec = accelerator_specs.spec_from_device_kind(accelerator_type)
  else:
    raise ValueError(
        "Non-CPU TorchTitan worker requires accelerator_family or"
        " accelerator_type to report physical chip counts."
    )
  if spec.accelerator_kind != platform:
    raise ValueError(
        f"TorchTitan accelerator family {spec.family!r}"
        f" ({spec.accelerator_kind!r}) conflicts with device_type"
        f" {device_type!r}."
    )
  resolved_dpc = (
      devices_per_chip
      if devices_per_chip is not None
      else spec.fixed_devices_per_chip
  )
  if resolved_dpc is None:
    raise ValueError(
        f"Mode-configurable TorchTitan family {spec.family!r} requires"
        " explicit devices_per_chip."
    )
  if resolved_dpc < 1 or world_size % resolved_dpc != 0:
    raise ValueError(
        f"TorchTitan world_size={world_size} is not divisible by"
        f" devices_per_chip={resolved_dpc}."
    )
  return datatypes.AcceleratorInfo(
      accelerator_kind=spec.accelerator_kind,
      family=spec.family,
      num_chips=world_size // resolved_dpc,
      num_devices=world_size,
      devices_per_chip=resolved_dpc,
      pool_id=resolved_pool,
  )
