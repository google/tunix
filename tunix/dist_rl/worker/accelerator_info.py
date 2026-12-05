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

Kept free of top-level JAX/PyTorch/vLLM imports so pure-Python workers and
launchers share one canonical chip-counting and `pool_id` derivation path
without pulling ML runtimes into non-ML targets.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import importlib
import os
import socket
from typing import Any

from absl import logging
from tunix.common import accelerator_specs
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import execution_target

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
    devices_per_chip: Optional runtime logical devices per physical chip
      reported directly by backends without chip coordinates (for example
      `torch.tpu.get_device_properties().devices_per_chip`).
    device_id: Optional device identifier (`jax.Device.id`, GPU UUID/PCI bus ID,
      or local rank index) used to deduplicate collective RPC results when
      coordinates are unavailable.
    hostname: Optional host name where this device resides, used to keep
      coordinate-less GPU/CPU IDs distinct across multi-host deployments.
  """

  platform: str
  device_kind: str
  slice_index: int | None = None
  coords: tuple[int, ...] | None = None
  core_on_chip: int | None = None
  devices_per_chip: int | None = None
  device_id: int | str | None = None
  hostname: str | None = None

  def to_wire_dict(self) -> dict[str, Any]:
    """Serializes to msgpack/JSON-safe primitives for vLLM collective_rpc."""
    return {
        "platform": self.platform,
        "device_kind": self.device_kind,
        "slice_index": self.slice_index,
        "coords": list(self.coords) if self.coords is not None else None,
        "core_on_chip": self.core_on_chip,
        "devices_per_chip": self.devices_per_chip,
        "device_id": self.device_id,
        "hostname": self.hostname,
    }


def device_record_from_wire(raw: Mapping[str, Any]) -> DeviceRecord:
  """Converts a wire dict from `collective_rpc` into a `DeviceRecord`."""
  if not isinstance(raw, Mapping):
    raise TypeError(
        f"Expected mapping from collective_rpc, got {type(raw).__name__}."
    )
  raw_coords = raw["coords"]
  coords = tuple(int(c) for c in raw_coords) if raw_coords is not None else None
  raw_slice = raw["slice_index"]
  raw_core = raw["core_on_chip"]
  raw_dpc = raw.get("devices_per_chip")
  raw_host = raw["hostname"]
  return DeviceRecord(
      platform=str(raw["platform"]),
      device_kind=str(raw["device_kind"]),
      slice_index=int(raw_slice) if raw_slice is not None else None,
      coords=coords,
      core_on_chip=int(raw_core) if raw_core is not None else None,
      devices_per_chip=int(raw_dpc) if raw_dpc is not None else None,
      device_id=raw["device_id"],
      hostname=str(raw_host) if raw_host is not None else None,
  )


def device_records_from_rpc_results(
    per_worker: Sequence[Sequence[Mapping[str, Any]]],
) -> list[DeviceRecord]:
  """Flattens per-worker `collective_rpc` payloads into `DeviceRecord`s."""
  records: list[DeviceRecord] = []
  for worker_recs in per_worker:
    for rec in worker_recs:
      records.append(device_record_from_wire(rec))
  return records


def _vllm_platform_hint() -> str | None:
  """Returns `'gpu'`, `'tpu'`, `'cpu'`, or `None` from vLLM's active platform."""
  try:
    platforms_mod = importlib.import_module("vllm.platforms")
  except ImportError:
    return None
  current = platforms_mod.current_platform
  if current.is_cuda_alike():
    return "gpu"
  # Out-of-tree `TpuPlatform` (`vllm-torchtpu` / `tpu_inference`) uses
  # `PlatformEnum.OOT` with `device_type="tpu"`, where `is_tpu()` is False.
  if current.is_tpu() or getattr(current, "device_type", None) == "tpu":
    return "tpu"
  if current.is_cpu():
    return "cpu"
  return None


def _probe_torch_tpu_records(hostname: str) -> list[DeviceRecord] | None:
  """Probes active PyTorch TPU (`torch_tpu`) devices without importing JAX."""
  try:
    torch_mod = importlib.import_module("torch")
  except ImportError:
    return None
  # Only probe `torch.tpu` when TorchTPU actually owns the initialized TPU
  # runtime, so JAX `tpu_inference` workers with `torch_tpu` installed still
  # fall through to JAX chip coordinates.
  tpu_mod = getattr(torch_mod, "tpu", None)
  is_init = getattr(tpu_mod, "is_initialized", None)
  if tpu_mod is None or not callable(is_init) or not is_init():
    return None
  # Each initialized TorchTPU process binds one PJRT device; do not call
  # `torch.tpu.device_count()`, which raises on PyTorch >= 2.11 strict internal
  # API guards and reports all visible host devices when WORLD_SIZE <= 1.
  props = tpu_mod.get_device_properties()
  device_kind = str(props.name).strip()
  dpc = int(props.devices_per_chip)
  return [
      DeviceRecord(
          platform="tpu",
          device_kind=device_kind,
          devices_per_chip=dpc,
          device_id=f"pid:{os.getpid()}",
          hostname=hostname,
      )
  ]


def _probe_torch_cuda_records(
    hostname: str, *, device_indices: Sequence[int] | None = None
) -> list[DeviceRecord] | None:
  """Probes local PyTorch CUDA/ROCm GPUs without importing JAX."""
  try:
    torch_mod = importlib.import_module("torch")
  except ImportError:
    return None
  if not torch_mod.cuda.is_available() or torch_mod.cuda.device_count() <= 0:
    return None
  indices = (
      list(device_indices)
      if device_indices is not None
      else list(range(torch_mod.cuda.device_count()))
  )
  if not indices:
    return None
  records: list[DeviceRecord] = []
  visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
  for idx in indices:
    props = torch_mod.cuda.get_device_properties(idx)
    # External PyTorch device properties vary across builds/versions.
    uuid_val = getattr(props, "uuid", None)
    pci_id = getattr(props, "pci_bus_id", None)
    if uuid_val is not None:
      dev_id: int | str = f"uuid:{uuid_val}"
    elif pci_id is not None:
      dev_id = f"pci:{pci_id}"
    else:
      dev_id = f"vis:{visible}:{idx}" if visible else idx
    records.append(
        DeviceRecord(
            platform="gpu",
            device_kind=str(torch_mod.cuda.get_device_name(idx)),
            device_id=dev_id,
            hostname=hostname,
        )
    )
  return records


def _probe_jax_records(hostname: str) -> list[DeviceRecord] | None:
  """Probes local JAX devices lazily."""
  try:
    jax_mod = importlib.import_module("jax")
  except ImportError:
    return None
  jax_devices = list(jax_mod.local_devices())
  if not jax_devices:
    return None
  return [
      device_record_from_jax_device(d, hostname=hostname) for d in jax_devices
  ]


def probe_local_device_records(
    *,
    platform_hint: str | None = None,
    cuda_device_indices: Sequence[int] | None = None,
) -> list[DeviceRecord]:
  """Probes local accelerator devices without cross-initializing runtimes.

  When `platform_hint` (from `vllm.platforms.current_platform`) identifies a
  CUDA/ROCm or CPU worker, avoids importing JAX so a PyTorch GPU worker never
  starts a competing JAX GPU client. When `torch.tpu` is already initialized
  (`vllm-torchtpu`), probes `torch.tpu` before importing JAX. Fails fast if a
  non-CPU `platform_hint` (`"gpu"` or `"tpu"`) yields no matching hardware,
  rather than fabricating a CPU record.

  Args:
    platform_hint: Optional platform hint (`"gpu"`, `"tpu"`, `"cpu"`).
    cuda_device_indices: Optional CUDA device indices owned by this worker rank
      (avoids counting unheld visible GPUs when `CUDA_VISIBLE_DEVICES` is
      unset).

  Returns:
    Non-empty list of local `DeviceRecord`s stamped with `hostname`.

  Raises:
    RuntimeError: If `platform_hint` is `"gpu"` or `"tpu"` and no local devices
      for that platform are detected.
  """
  hostname = socket.gethostname()
  if platform_hint == "cpu":
    return [
        DeviceRecord(
            platform="cpu", device_kind="cpu", device_id=0, hostname=hostname
        )
    ]
  if platform_hint == "gpu":
    cuda_records = _probe_torch_cuda_records(
        hostname, device_indices=cuda_device_indices
    )
    if cuda_records:
      return cuda_records
    raise RuntimeError(
        "vLLM reported GPU platform, but no local CUDA/ROCm GPU devices were"
        " detected."
    )
  if platform_hint in (None, "tpu"):
    torch_tpu_records = _probe_torch_tpu_records(hostname)
    if torch_tpu_records:
      return torch_tpu_records
    jax_records = _probe_jax_records(hostname)
    if jax_records and any(r.platform.lower() != "cpu" for r in jax_records):
      return jax_records
    if platform_hint == "tpu":
      raise RuntimeError(
          "vLLM reported TPU platform, but no local TPU devices were detected"
          " via torch.tpu or JAX."
      )
    cuda_records = _probe_torch_cuda_records(
        hostname, device_indices=cuda_device_indices
    )
    if cuda_records:
      return cuda_records
    if jax_records:
      return jax_records
  return [
      DeviceRecord(
          platform="cpu", device_kind="cpu", device_id=0, hostname=hostname
      )
  ]


class VllmAcceleratorInfoExtension:
  """vLLM worker extension exposing wire-safe local accelerator device records."""

  def tunix_get_accelerator_device_records(self) -> list[dict[str, Any]]:
    """Returns msgpack-safe device record dicts for this vLLM worker process."""
    platform_hint = _vllm_platform_hint()
    cuda_device_indices: tuple[int, ...] | None = None
    # vLLM GPU workers bind `self.device` (`cuda:<local_idx>`); report only the
    # GPU held by this rank so TP < visible_gpus does not overcount unheld GPUs.
    worker_device = getattr(self, "device", None)
    worker_device_index = getattr(worker_device, "index", None)
    if (
        platform_hint == "gpu"
        and getattr(worker_device, "type", None) == "cuda"
        and isinstance(worker_device_index, int)
    ):
      cuda_device_indices = (worker_device_index,)
    records = probe_local_device_records(
        platform_hint=platform_hint,
        cuda_device_indices=cuda_device_indices,
    )
    return [rec.to_wire_dict() for rec in records]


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
    placement: execution_target.Placement = (
        execution_target.Placement.DISAGGREGATED
    ),
    backend_target: str | None = None,
    hostname: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
  """Derives a deterministic `pool_id` for disaggregated or colocated runs.

  In `Placement.DISAGGREGATED`, each worker owns an exclusive slice and gets
  `"worker:<worker_id>"`. In `Placement.COLOCATED`, co-resident worker processes
  binding to the same visible device mask (single-host `local.sh`) or Pathways
  backend target (multi-host Pathways slices) derive the exact same `pool_id`
  independently with zero cross-process coordination. Non-Pathways multi-host
  colocated placement is not supported in `dist_rl`.

  Args:
    worker_id: Worker identifier.
    placement: Cluster placement enum (`DISAGGREGATED` or `COLOCATED`).
    backend_target: Optional Pathways backend target address when running
      colocated Pathways clients.
    hostname: Optional hostname override (defaults to `socket.gethostname()`).
    environ: Optional environment mapping override (defaults to `os.environ`).

  Returns:
    Deterministic non-empty `pool_id` string.
  """
  if placement is execution_target.Placement.DISAGGREGATED:
    return worker_pool_id(worker_id)
  if placement is not execution_target.Placement.COLOCATED:
    raise ValueError(
        f"Unsupported placement {placement!r}; expected"
        " execution_target.Placement."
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


def _normalize_platform(platform: str) -> accelerator_specs.AcceleratorKind:
  low = platform.strip().lower()
  if low in ("cuda", "rocm", "gpu"):
    return "gpu"
  if low == "tpu":
    return "tpu"
  if low == "cpu":
    return "cpu"
  raise ValueError(
      f"Unsupported accelerator platform {platform!r}; expected 'tpu', 'gpu',"
      " or 'cpu'."
  )


def _deduplicate_records(
    records: Sequence[DeviceRecord],
) -> list[DeviceRecord]:
  """Deduplicates device records returned by multi-rank collective RPCs."""
  seen: set[tuple[Any, ...]] = set()
  unique: list[DeviceRecord] = []
  for rec in records:
    if rec.coords is not None and rec.core_on_chip is not None:
      key: tuple[Any, ...] = (
          "coords_core",
          rec.platform,
          rec.device_kind,
          rec.slice_index or 0,
          rec.coords,
          rec.core_on_chip,
      )
    elif rec.coords is not None:
      key = (
          "coords_id",
          rec.platform,
          rec.device_kind,
          rec.slice_index or 0,
          rec.coords,
          rec.device_id,
      )
    elif rec.device_id is not None:
      key = ("id", rec.platform, rec.device_kind, rec.hostname, rec.device_id)
    else:
      unique.append(rec)
      continue
    if key not in seen:
      seen.add(key)
      unique.append(rec)
  return unique


def _resolve_family_and_spec(
    active_records: Sequence[DeviceRecord],
    platform: accelerator_specs.AcceleratorKind,
) -> tuple[str, accelerator_specs.AcceleratorSpec | None]:
  """Checks family homogeneity across all records and resolves optional spec."""
  families: set[str] = set()
  matched_spec: accelerator_specs.AcceleratorSpec | None = None
  for rec in active_records:
    spec = accelerator_specs.find_spec_from_device_kind(rec.device_kind)
    if spec is None:
      families.add(datatypes.UNKNOWN_ACCELERATOR_FAMILY)
      continue
    if spec.accelerator_kind != platform:
      raise ValueError(
          f"Device kind {rec.device_kind!r} resolves to"
          f" {spec.accelerator_kind!r}, which conflicts with platform"
          f" {platform!r}."
      )
    families.add(spec.family)
    matched_spec = spec
  if len(families) != 1:
    raise ValueError(
        f"Heterogeneous accelerator families in one worker: {sorted(families)}."
    )
  family = next(iter(families))
  if family == datatypes.UNKNOWN_ACCELERATOR_FAMILY:
    logging.warning(
        "Unlisted %s device_kind %r; reporting family=%r without blocking"
        " bring-up.",
        platform,
        active_records[0].device_kind,
        datatypes.UNKNOWN_ACCELERATOR_FAMILY,
    )
    return family, None
  return family, matched_spec


def _resolve_chips_and_dpc(
    active_records: Sequence[DeviceRecord],
    platform: accelerator_specs.AcceleratorKind,
    spec: accelerator_specs.AcceleratorSpec | None,
) -> tuple[int, int] | None:
  """Computes `(num_chips, devices_per_chip)`, or `None` if unlisted TPU lacks topology."""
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
  elif all(rec.devices_per_chip is not None for rec in active_records):
    dpcs = {
        rec.devices_per_chip
        for rec in active_records
        if rec.devices_per_chip is not None
    }
    if len(dpcs) != 1:
      raise ValueError(
          f"Conflicting devices_per_chip across devices: {sorted(dpcs)}."
      )
    devices_per_chip = next(iter(dpcs))
  elif spec is not None and spec.fixed_devices_per_chip is not None:
    devices_per_chip = spec.fixed_devices_per_chip
  elif spec is None and platform == "gpu":
    devices_per_chip = 1
  elif spec is None:
    logging.warning(
        "Unlisted TPU device_kind %r omits both coords and core_on_chip;"
        " omitting AcceleratorInfo rather than blocking bring-up.",
        active_records[0].device_kind,
    )
    return None
  else:
    raise ValueError(
        "Cannot determine runtime devices_per_chip for mode-configurable"
        f" family {spec.family!r}: devices omit both coords and core_on_chip."
    )
  if devices_per_chip <= 0 or num_devices % devices_per_chip != 0:
    raise ValueError(
        f"Device count {num_devices} is not divisible by"
        f" devices_per_chip={devices_per_chip}."
    )
  return num_devices // devices_per_chip, devices_per_chip


def accelerator_info_from_device_records(
    records: Sequence[DeviceRecord],
    *,
    pool_id: str,
    expected_accelerator: execution_target.Accelerator | None = None,
) -> datatypes.AcceleratorInfo | None:
  """Builds a validated `AcceleratorInfo` from runtime `DeviceRecord`s.

  Always deduplicates multi-rank records, checks platform and family
  homogeneity, and fails fast on `expected_accelerator` mismatch (silent CPU
  fallback) or ambiguous known `v4`/`v5p` mode. For unlisted GPU/TPU SKUs,
  logs a warning and reports `family="unknown"` using runtime coordinates or
  GPU 1:1 counting (returning `None` only if an unlisted TPU exposes neither
  coordinates nor `core_on_chip`).

  Args:
    records: Non-empty sequence of logical devices held by the worker process.
    pool_id: Deterministic `pool_id` for this worker's physical chip pool.
    expected_accelerator: Optional expected `execution_target.Accelerator`
      (`TPU` or `GPU`). Raises `ValueError` on mismatch.

  Returns:
    Validated `datatypes.AcceleratorInfo`, or `None` if an unlisted TPU omits
    all coordinate and core-on-chip metadata.

  Raises:
    ValueError: If `records` is empty, heterogeneous, mismatches
      `expected_accelerator`, or has ambiguous mode-configurable topology.
  """
  if not records:
    raise ValueError("Cannot derive AcceleratorInfo from an empty device list.")
  active_records = _deduplicate_records(records)
  platforms = {_normalize_platform(rec.platform) for rec in active_records}
  if len(platforms) != 1:
    raise ValueError(
        f"Heterogeneous device platforms in one worker: {sorted(platforms)}."
    )
  platform = next(iter(platforms))
  if (
      expected_accelerator is not None
      and platform != expected_accelerator.value
  ):
    raise ValueError(
        f"Observed accelerator platform {platform!r} does not match expected"
        f" target {expected_accelerator.value!r} (possible silent fallback to"
        " CPU)."
    )
  if platform == "cpu":
    return datatypes.AcceleratorInfo.cpu(
        pool_id, num_devices=len(active_records)
    )

  family, spec = _resolve_family_and_spec(active_records, platform)
  resolved = _resolve_chips_and_dpc(active_records, platform, spec)
  if resolved is None:
    return None
  num_chips, devices_per_chip = resolved
  return datatypes.AcceleratorInfo(
      accelerator_kind=platform,
      family=family,
      num_chips=num_chips,
      num_devices=len(active_records),
      devices_per_chip=devices_per_chip,
      pool_id=pool_id,
  )


def device_record_from_jax_device(
    device: Any, *, hostname: str | None = None
) -> DeviceRecord:
  """Extracts a serializable `DeviceRecord` from a `jax.Device` object."""
  # External `jax.Device` objects expose `coords`, `slice_index`, and
  # `core_on_chip` on TPU/Pathways backends, but omit them on CPU/GPU devices.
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
      hostname=hostname,
  )


def from_jax_devices(
    devices: Sequence[Any],
    *,
    pool_id: str,
    expected_accelerator: execution_target.Accelerator | None = None,
) -> datatypes.AcceleratorInfo | None:
  """Shared helper building `AcceleratorInfo` from `jax.devices()`."""
  host = socket.gethostname()
  return accelerator_info_from_device_records(
      [device_record_from_jax_device(d, hostname=host) for d in devices],
      pool_id=pool_id,
      expected_accelerator=expected_accelerator,
  )


class AcceleratorInfoResolver:
  """Resolves and caches `AcceleratorInfo` once per worker or sampler."""

  def __init__(
      self,
      worker_id: str,
      *,
      pool_id: str | None = None,
      expected_accelerator: execution_target.Accelerator | None = None,
  ) -> None:
    self.pool_id = worker_pool_id(worker_id, pool_id=pool_id)
    self.expected_accelerator = expected_accelerator
    self._info: datatypes.AcceleratorInfo | None = None
    self._resolved = False

  @property
  def info(self) -> datatypes.AcceleratorInfo | None:
    return self._info

  @property
  def resolved(self) -> bool:
    return self._resolved

  def resolve_from_jax(
      self, devices: Sequence[Any]
  ) -> datatypes.AcceleratorInfo | None:
    """Resolves once from `jax.devices()` and caches the result."""
    if not self._resolved:
      self._info = from_jax_devices(
          devices,
          pool_id=self.pool_id,
          expected_accelerator=self.expected_accelerator,
      )
      self._resolved = True
    return self._info

  def resolve_from_rpc_results(
      self, per_worker: Sequence[Sequence[Mapping[str, Any]]]
  ) -> datatypes.AcceleratorInfo | None:
    """Resolves once from vLLM `collective_rpc` payloads and caches it."""
    if not self._resolved:
      records = device_records_from_rpc_results(per_worker)
      self._info = accelerator_info_from_device_records(
          records,
          pool_id=self.pool_id,
          expected_accelerator=self.expected_accelerator,
      )
      self._resolved = True
    return self._info

  def metadata_from_jax(
      self, devices: Sequence[Any]
  ) -> dict[str, datatypes.AcceleratorInfo]:
    """Returns `{ACCELERATOR_INFO_METADATA_KEY: info}` or `{}` if omitted."""
    info = self.resolve_from_jax(devices)
    if info is None:
      return {}
    return {datatypes.ACCELERATOR_INFO_METADATA_KEY: info}
