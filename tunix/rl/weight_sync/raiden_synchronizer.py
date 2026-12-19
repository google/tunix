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

"""Binds one host's weights to the raiden transport and exports its metadata."""

from __future__ import annotations

import collections
import contextlib
import functools
import inspect
import math
import os
import socket
import threading
from typing import Any, Callable, List, Optional, Protocol, Sequence, Tuple

from absl import logging
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl.common import env_utils
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_utils
from tunix.utils import mesh

# Serializes FFI transport initialization across threads because
# `_patch_ffi_host_slots` temporarily swaps module-level helpers on
# `raiden_ffi`.
_FFI_INIT_LOCK = threading.Lock()


def _log_rss(tag: str) -> None:
  """Logs process peak RSS (GB) -- pinpoints which bind() stage spikes host

  memory, since ru_maxrss is a high-water mark that only grows.

  Off by default; enable with --v=1. `resource` is imported lazily because it
  is Unix-only.
  """
  if not logging.vlog_is_on(1):
    return
  import resource  # pylint: disable=g-import-not-at-top

  rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
  logging.vlog(
      1, "raiden bind rss checkpoint [%s]: %.1f GB (peak)", tag, rss_gb
  )


_lazy_modules: dict[str, Any] = {}


def _lazy_import_module(module_path: str) -> Any:
  """Imports a module lazily by path, caching the result."""
  if module_path not in _lazy_modules:
    try:
      import importlib  # pylint: disable=g-import-not-at-top

      _lazy_modules[module_path] = importlib.import_module(module_path)
    except ImportError:
      _lazy_modules[module_path] = None
  return _lazy_modules[module_path]


def _get_ws_lib() -> Any:
  """Imports tpu_sync weight_synchronizer lazily to prevent early C++ library symbol collisions."""
  if "_ws_lib" in globals():
    return globals()["_ws_lib"]
  mod = _lazy_import_module(
      "tpu_sync.api.jax.weight_synchronizer"
  )
  return mod


def _get_raiden_ffi() -> Any:
  """Imports tpu_sync weight_synchronizer_ffi lazily to avoid loading XLA runtime early."""
  if "_raiden_ffi" in globals():
    return globals()["_raiden_ffi"]
  mod = _lazy_import_module(
      "tpu_sync.frameworks.jax.weight_synchronizer_ffi"
  )
  return mod


def __getattr__(name: str) -> Any:
  if name == "_raiden_ffi":
    return _get_raiden_ffi()
  if name == "_ws_lib":
    return _get_ws_lib()
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _ensure_ffi_compute_on_compat() -> None:
  """Bridges TPU-sync wheels that call the newer compute_on decorator API."""
  compute_on_mod = getattr(jax, "_src", None)
  if compute_on_mod is None:
    return
  compute_on_mod = getattr(compute_on_mod, "compute_on", None)
  if compute_on_mod is None:
    return

  try:
    params = inspect.signature(compute_on_mod.compute_on).parameters
  except (TypeError, ValueError):
    params = {}
  if "out_memory_spaces" in params:
    return

  compute_on2 = getattr(compute_on_mod, "compute_on2", None)
  if compute_on2 is None:
    raise RuntimeError(
        "Installed JAX lacks compute_on compatibility required by the TPU-sync"
        " FFI wheel."
    )

  compute_on_mod.compute_on = compute_on2
  # The wheel does `from jax.experimental import compute_on` and then calls
  # `compute_on.compute_on(...)`. jax.experimental.compute_on binds the name at
  # import time, so patching jax._src alone leaves the caller on the old
  # two-arg version and the decorator dies with
  #   TypeError: compute_on() got an unexpected keyword argument 'out_memory_spaces'
  try:
    from jax.experimental import compute_on as _public_compute_on

    _public_compute_on.compute_on = compute_on2
  except ImportError:
    pass
  logging.warning(
      "Patched jax._src.compute_on.compute_on (and jax.experimental."
      "compute_on) to compute_on2 for TPU-sync FFI compatibility."
  )


def local_ip() -> str:
  for family, probe in (
      (socket.AF_INET, ("8.8.8.8", 80)),
      (socket.AF_INET6, ("2001:4860:4860::8888", 80)),
  ):
    try:
      s = socket.socket(family, socket.SOCK_DGRAM)
      try:
        s.connect(probe)
        ip = s.getsockname()[0]
      finally:
        s.close()
      return f"[{ip}]" if ":" in ip else ip
    except OSError:
      continue
  return "localhost"


flatten_weights = weight_utils.flatten_weights
_param_key = weight_utils.param_key
_bindable = weight_utils.is_bindable
_is_kv_cache = weight_utils.is_kv_cache
_filter_bindable = weight_utils.filter_bindable


def _resolve_device_host_keys(devices: Sequence[Any]) -> List[Any]:
  """Returns per-device host grouping keys with consistent precedence.

  Chooses whichever of `mesh.device_host_key`, `task_id`, or
  `(slice_index, logical_task_id)` distinguishes the most physical hosts.
  Single-controller Pathways IFRT TPU devices expose `logical_task_id` as a
  structured device attribute while reporting `process_index == 0`, so
  checking it directly avoids relying solely on `mesh.device_host_key`'s
  `repr()` parsing (which is gated on `is_pathways_backend_used()`).

  Args:
    devices: Sequence of JAX device objects to group by physical host.

  Returns:
    A list of host grouping keys aligned with `devices`.
  """
  host_keys = [mesh.device_host_key(d) for d in devices]
  task_keys = [mesh.device_attr(d, "task_id") for d in devices]
  logical_task_keys = []
  for d in devices:
    tid = mesh.device_attr(d, "logical_task_id")
    if isinstance(tid, int) and not isinstance(tid, bool):
      logical_task_keys.append((mesh.device_slice_id(d), tid))
    else:
      logical_task_keys.append(None)
  return max(
      (host_keys, task_keys, logical_task_keys),
      key=lambda ks: len({k for k in ks if k is not None}),
  )


def _devices_per_host(devices: List[Any]) -> int:
  """Devices sharing one physical host, i.e. Raiden's `num_shards`.

  The native layer derives `submanager_idx = shard_idx / num_shards` and
  `slot = shard_idx % num_shards`, so this must be the real per-host device
  count. Overstate it and every host allocates staging for the whole slice but
  fills only its own share, leaving the rest of its SetGlobalShardIndices at
  -1 -- the transfer then completes green while delivering only the shards one
  host happened to own.

  Groups by host key (resolving Pathways `logical_task`, `task_id`, or
  `process_index` via `_resolve_device_host_keys`).
  """
  per_host = collections.Counter(
      k for k in _resolve_device_host_keys(devices) if k is not None
  )

  if not per_host:
    logging.warning(
        "no host or task metadata on any of %d device(s); assuming a single"
        " host",
        len(devices),
    )
    return len(devices)
  counts = set(per_host.values())
  if len(counts) > 1:
    # No right answer for a ragged slice; understating only wastes staging,
    # overstating drops another host's shards.
    logging.warning(
        "uneven devices per host %s; using the smallest (%d)",
        dict(per_host),
        min(counts),
    )
    return min(counts)
  return counts.pop()


def _derive_ffi_host_slots(
    devices: np.ndarray,
    num_shards: int,
) -> Tuple[np.ndarray, np.ndarray]:
  """Derives per-device (host_idx, local_slot), grouping by physical host.

  Under single-controller Pathways (`proxy` platform), every device reports
  `process_index == 0`, and split-physical-axis meshes (e.g. a 4x4x4 v5p slice
  reshaped to `(fsdp=32, context=2)`) interleave devices from different
  physical hosts in `mesh.devices.flat`. Grouping by
  `_resolve_device_host_keys` ensures all devices on a physical host join that
  host's `WeightSynchronizerBase` instance (`submanager_idx = host_idx`,
  `local_slot in 0..num_shards-1`) regardless of mesh axis ordering.

  Args:
    devices: NumPy object array of JAX devices from `mesh.devices`.
    num_shards: Number of TPU devices per physical host.

  Returns:
    A tuple `(host_indices, local_slots)` of `int32` NumPy arrays with the same
    shape as `devices`.
  """
  if num_shards <= 0:
    raise ValueError(f"num_shards must be positive, got {num_shards}")
  flat_devices = list(devices.flat)
  num_devices = len(flat_devices)
  if num_devices % num_shards != 0:
    raise ValueError(
        f"Mesh has {num_devices} devices, which is not a multiple of"
        f" num_shards={num_shards}."
    )
  if num_devices <= num_shards:
    flat_indices = np.arange(num_devices, dtype=np.int32)
    return (
        (flat_indices // num_shards).reshape(devices.shape),
        (flat_indices % num_shards).reshape(devices.shape),
    )
  raw_keys = _resolve_device_host_keys(flat_devices)
  keys: list[Any] = [k for k in raw_keys if k is not None]
  if len(keys) != num_devices or len(set(keys)) <= 1:
    logging.warning(
        "No distinct per-host metadata across %d mesh devices"
        " (num_shards=%d); falling back to contiguous host-slot assignment.",
        num_devices,
        num_shards,
    )
    flat_indices = np.arange(num_devices, dtype=np.int32)
    return (
        (flat_indices // num_shards).reshape(devices.shape),
        (flat_indices % num_shards).reshape(devices.shape),
    )
  per_host_seen: collections.Counter[Any] = collections.Counter()
  submanager_id_map: dict[Tuple[Any, int], int] = {}
  next_slot: dict[int, int] = {}
  host_indices = np.empty(num_devices, dtype=np.int32)
  local_slots = np.empty(num_devices, dtype=np.int32)
  for flat_idx, key in enumerate(keys):
    ordinal = per_host_seen[key]
    per_host_seen[key] = ordinal + 1
    sub_key = (key, ordinal // num_shards)
    if sub_key not in submanager_id_map:
      host_id = len(submanager_id_map)
      submanager_id_map[sub_key] = host_id
      next_slot[host_id] = 0
    host_id = submanager_id_map[sub_key]
    slot = next_slot[host_id]
    host_indices[flat_idx] = host_id
    local_slots[flat_idx] = slot
    next_slot[host_id] = slot + 1
  for sub_key, host_id in submanager_id_map.items():
    count = next_slot[host_id]
    if count != num_shards:
      raise ValueError(
          f"Host {sub_key[0]!r} submanager {host_id} owns {count} mesh"
          f" devices, expected num_shards={num_shards}."
      )
  return (
      host_indices.reshape(devices.shape),
      local_slots.reshape(devices.shape),
  )


class _RaidenFfiModule(Protocol):
  """Structural protocol for the `raiden_jax.ffi` module."""

  _derive_host_slots: Callable[
      [np.ndarray, int], Tuple[np.ndarray, np.ndarray]
  ]
  _prepare_shard_info: Callable[
      [jax.Array, jax.sharding.Mesh, int], jax.Array
  ]


# TODO(tunix-dev): Remove `_patch_ffi_host_slots` once the pinned
# `tpu_sync_jax` wheel in `oss/scripts/install_raiden.sh` accepts explicit
# `host_slots` in `start_weight_synchronizer`.
@contextlib.contextmanager
def _patch_ffi_host_slots(
    raiden_ffi: _RaidenFfiModule,
    host_indices: np.ndarray,
    local_slots: np.ndarray,
):
  """Patches `raiden_ffi` so non-contiguous Pathways meshes group by host."""
  orig_derive = raiden_ffi._derive_host_slots  # pylint: disable=protected-access
  orig_prepare = raiden_ffi._prepare_shard_info  # pylint: disable=protected-access

  def _derive_fixed(
      devices: np.ndarray, num_shards: int
  ) -> Tuple[np.ndarray, np.ndarray]:
    del devices, num_shards
    return host_indices, local_slots

  def _prepare_host_major_shard_info(
      shard_idx: jax.Array,
      array_mesh: jax.sharding.Mesh,
      num_shards: int,
  ) -> jax.Array:
    info = orig_prepare(shard_idx, array_mesh, num_shards)
    if shard_idx.ndim > len(array_mesh.axis_names) and shard_idx.shape[-1] >= 3:
      return info
    # Assign host-major global_mesh_idx = host_idx * num_shards + local_slot in
    # column 3 while keeping column 0 (`shard_idx`) as the flat mesh index.
    return info.at[..., 3].set(
        info[..., 2] * jnp.int32(num_shards) + info[..., 1]
    )

  raiden_ffi._derive_host_slots = _derive_fixed  # pylint: disable=protected-access
  raiden_ffi._prepare_shard_info = _prepare_host_major_shard_info  # pylint: disable=protected-access
  try:
    yield
  finally:
    raiden_ffi._derive_host_slots = orig_derive  # pylint: disable=protected-access
    raiden_ffi._prepare_shard_info = orig_prepare  # pylint: disable=protected-access


_compute_global_shard_index = weight_utils.compute_global_shard_index
_global_shard_indices = weight_utils.global_shard_indices
_tensor_metadata = weight_utils.tensor_metadata


def _compute_mesh_global_shard_indices(
    arrays: List[Any], array_mesh: Optional[Any]
) -> Optional[List[int]]:
  """Global index of each local device, in addressable-shard order.

  Mirrors the default the native `WeightSynchronizer` derives. Passing it
  explicitly makes `get_local_endpoints()` name shards by these indices.

  Args:
    arrays: The bound arrays.
    array_mesh: The mesh the arrays are sharded over, if any.

  Returns:
    The indices, or None when the leaves carry no shards.
  """
  if not arrays or not hasattr(arrays[0], "addressable_shards"):
    return None
  shards = arrays[0].addressable_shards
  if hasattr(array_mesh, "devices"):
    position = {d: i for i, d in enumerate(array_mesh.devices.flat)}
    if shards and all(s.device in position for s in shards):
      return [position[s.device] for s in shards]
  offset = (
      jax.process_index() * len(jax.local_devices())
      if jax.process_count() > 1
      else 0
  )
  return [offset + i for i in range(len(shards))]


# 4-bit leaves (e.g. FP4 MoE expert weights) are packed two per byte on TPU,
# but `dtype.itemsize` reports one byte per element, so Raiden would size and
# stride them as if unpacked. A source publishes them as float8 views with half
# the last dimension (same bytes), the layout tpu-inference's RaidenWorkerSync
# binds on the destination. Only floating dtypes are bound (see
# `weight_utils.is_bindable`), so int4/uint4 never reach here.
_FOUR_BIT_DTYPES = frozenset({"float4_e2m1fn"})
# The carrier must keep every byte pattern bit-exact. Not float8_e4m3fn: XLA
# TPU relayout copies of it canonicalize its NaN byte 0xFF to 0x7F, flipping
# the sign of the high nibble (an FP4 (-6, -6) pair is sent as (-6, +6)).
# float8_e4m3fnuz has a single NaN, 0x80, so canonicalizing it is a no-op.
# tpu-inference's RaidenWorkerSync binds the same carrier.
_FOUR_BIT_CARRIER_DTYPE = jnp.float8_e4m3fnuz


def _is_packable_4bit(arr: jax.Array) -> bool:
  """True for a 4-bit array whose shards can be split into byte pairs.

  The check is on each shard's last dimension, not the global one: a pair
  must not straddle two devices, or a shard's bytes would not cover whole
  values.

  Args:
    arr: A bound leaf (rank >= 1, see `weight_utils.is_bindable`).

  Returns:
    Whether `_pack_4bit` can publish `arr` as a float8 view.
  """
  if arr.dtype.name not in _FOUR_BIT_DTYPES:
    return False
  return arr.sharding.shard_shape(arr.shape)[-1] % 2 == 0


def _pack_4bit_impl(arr: jax.Array) -> jax.Array:
  pairs = arr.reshape(arr.shape[:-1] + (arr.shape[-1] // 2, 2))
  return jax.lax.bitcast_convert_type(pairs, _FOUR_BIT_CARRIER_DTYPE)


@functools.lru_cache(maxsize=128)
def _pack_4bit_fn(
    sharding: jax.sharding.Sharding,
) -> Callable[[jax.Array], jax.Array]:
  # One executable per output sharding; jit caches the shapes. Keeping the
  # input sharding keeps every shard's bytes on the device that owned them.
  return jax.jit(_pack_4bit_impl, out_shardings=sharding)


def _pack_4bit(arr: jax.Array) -> jax.Array:
  """Reinterprets a 4-bit array as float8 bytes, halving its last dimension.

  `weight_utils.unpack_4bit` is the inverse.

  Args:
    arr: A 4-bit array that passes `_is_packable_4bit`.

  Returns:
    The float8 view, with `arr`'s sharding.
  """
  return _pack_4bit_fn(arr.sharding)(arr)


def _routable_address(endpoint: str, ip: str) -> str:
  """Replaces a wildcard or loopback host in `endpoint` with `ip`."""
  host, sep, port = endpoint.partition(":")
  if sep and host in ("", "0.0.0.0", "127.0.0.1"):
    return f"{ip}:{port}"
  return endpoint


def _use_ffi_transport() -> bool:
  """Returns whether Raiden should use the XLA FFI (Pathways/proxy) transport."""
  for env_key in ("RAIDEN_USE_FFI", "USE_RAIDEN_FFI"):
    if env_key in os.environ and os.environ[env_key].strip():
      return env_utils.parse_env_bool(env_key, strict=True)
  return mesh.topology.is_pathways_backend_used()


class _PatchLayerInfo(Protocol):
  """Structural contract for `tpu_raiden` `PatchLayerInfo`."""

  @property
  def weight_layer_index(self) -> int: ...

  @property
  def patch_layer_index(self) -> int: ...

  @property
  def capacity(self) -> int: ...

  @property
  def segment_words(self) -> int: ...


class _DeltaSyncStatus(Protocol):
  """Structural contract for `tpu_raiden` `DeltaSyncStatus` (`eps.delta`)."""

  @property
  def round_status(self) -> str: ...

  @property
  def device_statuses(self) -> Sequence[str]: ...

  @property
  def changed_elements(self) -> Sequence[int]: ...

  @property
  def max_segment_changed(self) -> Sequence[int]: ...


def _select_patch_capacity(
    name: str,
    arr: jax.Array,
    *,
    capacity_fraction: float,
    min_tensor_bytes: int,
    bf16_capacity_fraction: float,
    bf16_min_tensor_bytes: int,
) -> int:
  """Computes per-shard delta patch capacity for `arr`, or 0 if sent dense."""
  del name
  try:
    bits = int(jax.dtypes.itemsize_bits(arr.dtype))
  except ValueError:
    return 0
  if bits == 8 and not jnp.issubdtype(arr.dtype, jnp.bool_):
    itemsize = 1
    fraction = capacity_fraction
    threshold_bytes = min_tensor_bytes
  elif (
      bits == 16
      and bf16_capacity_fraction > 0.0
      and jnp.issubdtype(arr.dtype, jnp.floating)
  ):
    itemsize = 2
    fraction = bf16_capacity_fraction
    threshold_bytes = bf16_min_tensor_bytes
  else:
    return 0
  global_shape = arr.shape
  if not global_shape or math.prod(global_shape) * itemsize < threshold_bytes:
    return 0
  try:
    shard_shape = arr.sharding.shard_shape(global_shape)
  except ValueError:
    return 0
  if any(s <= 0 for s in shard_shape):
    return 0
  shard_elements = math.prod(shard_shape)
  return max(1, math.ceil(shard_elements * fraction))


def make_patch_capacity_fn(
    *,
    capacity_fraction: float,
    min_tensor_bytes: int = 16 * 1024 * 1024,
    bf16_capacity_fraction: float = 0.0,
    bf16_min_tensor_bytes: int = 16 * 1024 * 1024,
) -> Callable[[str, jax.Array], int]:
  """Returns a `patch_capacity_fn` for `RaidenSynchronizer`.

  Selects 8-bit numeric tensors whose global byte size is at least
  `min_tensor_bytes` and, when `bf16_capacity_fraction > 0`, 16-bit floating
  (BF16/FP16) tensors whose global byte size is at least
  `bf16_min_tensor_bytes`. Sub-byte dtypes (such as `float4_e2m1fn`, `int4`,
  `int2`) and arrays with uneven shard splits return 0 (sent dense every round).
  Each selected tensor's per-shard patch capacity is
  `max(1, ceil(shard_elements * fraction))`; segment size bounds are enforced by
  `tpu_raiden` when staging.

  Args:
    capacity_fraction: Fraction of a shard's elements an 8-bit patch can hold,
      in `(0, 1]`.
    min_tensor_bytes: Minimum global byte size for an 8-bit weight (`>= 0`).
    bf16_capacity_fraction: Fraction of a shard's elements a 16-bit floating
      patch can hold, in `[0, 1]`. Zero disables 16-bit delta encoding.
    bf16_min_tensor_bytes: Minimum global byte size for a 16-bit weight
      (`>= 0`).

  Returns:
    A `(name, arr) -> capacity` callable suitable for `RaidenSynchronizer`.
  """
  for value, name, allow_zero in (
      (capacity_fraction, "capacity_fraction", False),
      (bf16_capacity_fraction, "bf16_capacity_fraction", True),
  ):
    bound = "[0, 1]" if allow_zero else "(0, 1]"
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
      raise ValueError(f"{name} must be in {bound}, got {value!r}")
    fraction = float(value)
    if fraction > 1.0 or (fraction < 0.0 if allow_zero else fraction <= 0.0):
      raise ValueError(f"{name} must be in {bound}, got {value!r}")
  for value, name in (
      (min_tensor_bytes, "min_tensor_bytes"),
      (bf16_min_tensor_bytes, "bf16_min_tensor_bytes"),
  ):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
      raise ValueError(f"{name} must be a non-negative int, got {value!r}")
  return functools.partial(
      _select_patch_capacity,
      capacity_fraction=float(capacity_fraction),
      min_tensor_bytes=min_tensor_bytes,
      bf16_capacity_fraction=float(bf16_capacity_fraction),
      bf16_min_tensor_bytes=bf16_min_tensor_bytes,
  )


class RaidenSynchronizer:
  """One host's weights on the raiden transport, plus its registration metadata.

  Used by both the trainer and the sampler. Construct with a state to bind
  right away, or leave it out and call `bind` when the weights exist; every
  later `bind` rebinds the same transport. Without the tpu_sync wheel the
  metadata carries no shard addresses, so the handler refuses registration.

  Delta weight sync: a source constructed with `patch_capacity_fn` also
  delta-encodes its weights during `d2h`. It then publishes one `#delta_patch`
  variable per delta-encoded weight (carrying `TensorMetadata.patch_capacity`)
  and the per-device statuses reported by the encoder, and `d2h` must receive
  the round's request. This requires a source on the FFI transport.
  """

  stages_native_weights: bool = False
  h2d_mutates_in_place: bool = True

  def __init__(
      self,
      job_name: str,
      state: Any = None,
      *,
      worker_index: int = 0,
      auto_h2d: bool = False,
      is_destination: Optional[bool] = None,
      parallelism: int = 4,
      bind_ip: Optional[str] = None,
      patch_capacity_fn: Optional[Callable[[str, jax.Array], int]] = None,
  ):
    """Initializes the synchronizer.

    Args:
      job_name: Job name of the work unit this host publishes.
      state: Weights to bind right away, or None to bind later.
      worker_index: Index of this host within the job.
      auto_h2d: Whether received weights are copied to the device as they
        arrive.
      is_destination: Whether this host receives weights. Defaults to `auto_h2d`
        when None.
      parallelism: Number of transfer streams.
      bind_ip: Address to publish instead of this host's default address.
      patch_capacity_fn: None leaves delta weight sync off. Otherwise called at
        every `bind` with each bound array's canonical name and array, returning
        the number of changed elements one shard's patch can hold, or 0 for an
        array sent whole. Must return the same values every round.
    """
    if not isinstance(auto_h2d, bool):
      raise TypeError(f"auto_h2d must be a bool, got {auto_h2d!r}")
    if is_destination is not None and not isinstance(is_destination, bool):
      raise TypeError(
          f"is_destination must be a bool or None, got {is_destination!r}"
      )
    if patch_capacity_fn is not None and not callable(patch_capacity_fn):
      raise TypeError(
          f"{job_name}: patch_capacity_fn must be callable or None, got"
          f" {patch_capacity_fn!r}"
      )
    is_proxy = _use_ffi_transport()
    # FFI (Pathways/proxy) initializes destination listeners at bind() and
    # source listeners at d2h(). Keep destination role separate from `auto_h2d`
    # so deferred-H2D destinations (`auto_h2d=False`) still initialize at bind.
    resolved_is_destination = (
        auto_h2d if is_destination is None else is_destination
    )
    if patch_capacity_fn is not None and (
        resolved_is_destination or not is_proxy
    ):
      raise ValueError(
          f"{job_name}: delta weight sync encodes on a source over the FFI"
          f" transport; got is_destination={resolved_is_destination},"
          f" ffi={is_proxy}"
      )
    self.job_name = job_name
    self.worker_index = worker_index
    self.names: List[str] = []
    self.arrays: List[Any] = []
    self.ip = bind_ip or local_ip()
    self._auto_h2d = auto_h2d
    self._is_destination = resolved_is_destination
    self._is_proxy = is_proxy
    self._parallelism = parallelism
    self._sync: Any = None
    self._ips: List[str] = []
    self._control_addr: str = ""
    self._ffi_mesh: Any = None
    self._ffi_devices: Optional[Tuple[jax.Device, ...]] = None
    self._global_shard_indices: Optional[List[int]] = None
    # index into self.arrays -> model dtype, for each 4-bit leaf a source
    # publishes as a float8 view.
    self._packed_4bit: dict[int, jax.typing.DTypeLike] = {}
    self._patch_capacity_fn = patch_capacity_fn
    # Per bound array, in order; None while delta weight sync is off or unbound.
    self._patch_capacities: Optional[List[int]] = None
    # Set by a delta-encoding `d2h` and cleared by `bind`/`release_buffers`, so
    # they always describe the weights currently staged.
    self._patch_infos: Tuple[_PatchLayerInfo, ...] = ()
    self._delta_device_statuses: Tuple[str, ...] = ()
    self._dense_bf16_manifest_logged: bool = False
    if state is not None:
      self.bind(state)

  @property
  def bound(self) -> bool:
    return bool(self.names)

  @property
  def active(self) -> bool:
    # Under FFI there is no native `_sync` and `_ips` fill only in d2h(), so
    # bound arrays are the only pre-d2h signal. MaxText gates d2h() on this.
    if self._is_proxy:
      return self.bound
    return self._sync is not None or bool(self._ips)

  def _record_delta_d2h(
      self,
      patch_infos: Sequence[_PatchLayerInfo],
      delta: _DeltaSyncStatus,
      patch_capacities: Sequence[int],
      base_generation: Optional[int],
      new_generation: int,
  ) -> None:
    """Records delta patch infos/statuses and logs round delta statistics."""
    self._patch_infos = tuple(patch_infos)
    # The encoder reports upper-case names; the manifest carries
    # `delta_round_policy.SenderStatus` values.
    self._delta_device_statuses = tuple(
        status.lower() for status in delta.device_statuses
    )
    statuses = self._delta_device_statuses
    max_seg_changed = max(delta.max_segment_changed, default=0)
    pos_caps = [cap for cap in patch_capacities if cap > 0]
    min_cap = min(pos_caps, default=0)
    max_cap = max(pos_caps, default=0)
    fp8_delta = 0
    bf16_delta = 0
    for arr, cap in zip(self.arrays, patch_capacities, strict=True):
      if cap <= 0:
        continue
      bits = int(jax.dtypes.itemsize_bits(arr.dtype))
      if bits == 8:
        fp8_delta += 1
      elif bits == 16:
        bf16_delta += 1
    dense_layers = len(self.arrays) - len(pos_caps)
    cap_note = (
        f" cap_range=[{min_cap}..{max_cap}]" if min_cap != max_cap else ""
    )
    logging.info(
        "raiden delta d2h: base=%s new=%s round_status=%s"
        " devices(ok=%d overflow=%d no_base=%d)"
        " changed_elements=%d max_segment_changed=%d/%d (%.3f)"
        " layers(delta=%d fp8=%d bf16=%d dense=%d)%s",
        base_generation,
        new_generation,
        delta.round_status.lower(),
        statuses.count("ok"),
        statuses.count("overflow"),
        statuses.count("no_base"),
        sum(delta.changed_elements),
        max_seg_changed,
        max_cap,
        (max_seg_changed / max_cap) if max_cap > 0 else 0.0,
        len(pos_caps),
        fp8_delta,
        bf16_delta,
        dense_layers,
        cap_note,
    )

  def _log_dense_bf16_manifest(self) -> None:
    """Logs a one-time manifest of BF16 layers staying on the dense path."""
    if (
        self._is_destination
        or not self.arrays
        or self._dense_bf16_manifest_logged
        or os.environ.get("RAIDEN_LOG_DENSE_BF16_STATS") != "1"
    ):
      return
    entries: list[str] = []
    caps = self._patch_capacities
    for i, (name, arr) in enumerate(zip(self.names, self.arrays)):
      if caps is not None and caps[i] > 0:
        continue
      if arr.dtype != jnp.bfloat16:
        continue
      shape = tuple(int(d) for d in arr.shape)
      try:
        shard_shape = tuple(int(d) for d in arr.sharding.shard_shape(shape))
      except ValueError:
        shard_shape = shape
      entries.append(
          f"{i}:{_param_key(name)}:{'x'.join(map(str, shape))}:"
          f"{'x'.join(map(str, shard_shape))}"
      )
    logging.info(
        "DENSE_BF16_MANIFEST job=%s count=%d entries=%s",
        self.job_name,
        len(entries),
        ",".join(entries),
    )
    self._dense_bf16_manifest_logged = True

  def _init_ffi_transport(
      self,
      *,
      is_d2h: bool,
      delta_generations: Optional[Tuple[Optional[int], int]] = None,
  ) -> None:
    """Starts or reuses the FFI synchronizer, staging the weights if `is_d2h`.

    Args:
      is_d2h: Whether to copy the bound weights to host staging.
      delta_generations: None when delta weight sync is off. Otherwise the
        `(base, new)` generations of this round: the weights are delta-encoded
        against `base` (None when there is no base) and staged as `new`.

    Raises:
      RuntimeError: If arrays are not bound, the FFI module is unavailable or
        incompatible, or reported host shards do not match the derived layout.
      ValueError: If bound arrays do not use `NamedSharding`.
    """
    if not self.arrays:
      raise RuntimeError(
          f"{self.job_name}: bind() must stage arrays before FFI init"
      )
    raiden_ffi = _get_raiden_ffi()
    if raiden_ffi is None:
      raise RuntimeError(
          "weight_synchronizer_ffi is not available for FFI weight sync."
      )
    api_version = getattr(raiden_ffi, "ENDPOINTS_API_VERSION", None)
    if api_version != 1:
      raise RuntimeError(
          "Incompatible tpu_sync weight_synchronizer_ffi"
          f" (ENDPOINTS_API_VERSION={api_version!r}, expected 1); reinstall"
          " via scripts/install_raiden.sh."
      )

    _ensure_ffi_compute_on_compat()
    sharding = self.arrays[0].sharding
    if not isinstance(sharding, jax.sharding.NamedSharding):
      raise ValueError(
          "Arrays must use NamedSharding for FFI weight sync, got"
          f" {type(sharding).__name__}."
      )
    array_mesh = sharding.mesh

    src_devices = list(array_mesh.devices.flat)
    devices_per_host = _devices_per_host(src_devices)
    # Loud on purpose: a wrong value here is silent, and costs exactly the
    # shards of every host but one.
    logging.warning(
        "raiden ffi: %d device(s), devices_per_host=%d (task_id=%s)",
        len(src_devices),
        devices_per_host,
        sorted({getattr(d, "task_id", None) for d in src_devices}, key=str),
    )

    logging.info(
        "Initializing Pathways weight synchronizer via FFI (d2h=%s, %d layers,"
        " %d devices/host)",
        is_d2h,
        len(self.arrays),
        devices_per_host,
    )
    host_indices, local_slots = _derive_ffi_host_slots(
        array_mesh.devices, devices_per_host
    )
    is_contiguous = host_indices.reshape(-1).tolist() == [
        i // devices_per_host for i in range(len(src_devices))
    ]
    patch_ctx = (
        contextlib.nullcontext()
        if is_contiguous
        else _patch_ffi_host_slots(raiden_ffi, host_indices, local_slots)
    )
    delta_kwargs: dict[str, Any] = {}
    delta_round: Optional[Tuple[Sequence[int], Optional[int], int]] = None
    if delta_generations is not None:
      if self._patch_capacities is None:
        raise RuntimeError(
            f"{self.job_name}: delta FFI init requires bound patch capacities"
        )
      # Clear the prior round's delta state before starting a new round so a
      # failure during start, endpoint validation, or patch-info lookup cannot
      # leave stale patch variables or device statuses behind.
      self._patch_infos = ()
      self._delta_device_statuses = ()
      base_generation, new_generation = delta_generations
      delta_round = (self._patch_capacities, base_generation, new_generation)
      delta_kwargs = dict(
          patch_capacities=self._patch_capacities,
          base_generation=base_generation,
          new_generation=new_generation,
      )
    with _FFI_INIT_LOCK, patch_ctx:
      d2h_chunk_size = int(os.environ.get("RAIDEN_FFI_D2H_CHUNK_SIZE", "256"))
      if (
          is_d2h
          and delta_generations is None
          and d2h_chunk_size > 0
          and len(self.arrays) > d2h_chunk_size
          and hasattr(raiden_ffi, "multi_d2h")
      ):
        slice_byte_sizes = raiden_ffi._default_slice_byte_sizes(
            self.arrays, array_mesh
        )
        eps = raiden_ffi.start_weight_synchronizer(
            [self.arrays[0]],
            array_mesh,
            d2h=False,
            slice_byte_sizes=slice_byte_sizes,
            parallelism=self._parallelism,
            num_layers=len(self.arrays),
            listener_port=0,
            num_shards=devices_per_host,
        )
        for start_idx in range(0, len(self.arrays), d2h_chunk_size):
          chunk = self.arrays[start_idx : start_idx + d2h_chunk_size]
          status = raiden_ffi.multi_d2h(
              chunk, mesh=array_mesh, start_layer_idx=start_idx
          )
          jax.block_until_ready(status)
      else:
        eps = raiden_ffi.start_weight_synchronizer(
            self.arrays,
            array_mesh,
            d2h=is_d2h,
            parallelism=self._parallelism,
            listener_port=0,
            num_shards=devices_per_host,
            **delta_kwargs,
        )
    if is_contiguous:
      ips, control_addr = eps.single_unit_registration()
      ffi_devices: Optional[Tuple[jax.Device, ...]] = None
    else:
      ips_list: list[str] = []
      ffi_devices_list: list[jax.Device] = []
      for host in eps.hosts:
        if len(host.shards) != devices_per_host:
          raise RuntimeError(
              f"Host {host.host_index} reported {len(host.shards)} shards,"
              f" expected {devices_per_host}."
          )
        for slot_idx, s in enumerate(host.shards):
          expected_host = int(host_indices.flat[s.mesh_index])
          expected_slot = int(local_slots.flat[s.mesh_index])
          if expected_host != host.host_index or expected_slot != slot_idx:
            raise RuntimeError(
                f"Host {host.host_index} slot {slot_idx} shard"
                f" (mesh_index={s.mesh_index}) misaligned with derived"
                f" host={expected_host}, slot={expected_slot}."
            )
          ips_list.append(s.data_address)
          ffi_devices_list.append(s.device)
      ips = ips_list
      control_addr = ",".join(h.control_address for h in eps.hosts)
      ffi_devices = tuple(ffi_devices_list)
    if delta_round is not None:
      patch_capacities, base_generation, new_generation = delta_round
      patch_infos = raiden_ffi.patch_layer_infos(
          self.arrays, array_mesh, patch_capacities
      )
      self._record_delta_d2h(
          patch_infos,
          eps.delta,
          patch_capacities,
          base_generation,
          new_generation,
      )
    self._ips = list(ips)
    self._control_addr = control_addr
    self._ffi_devices = ffi_devices
    logging.warning(
        "raiden ffi endpoints: %d shard(s) across %d host(s) for %d mesh"
        " device(s); mesh ids=%s; endpoints=%s; control=%s",
        len(self._ips),
        len(eps.hosts),
        len(src_devices),
        [d.id for d in src_devices],
        self._ips,
        self._control_addr,
    )
    self._ffi_mesh = array_mesh

  def _ffi_h2d(self) -> None:
    raiden_ffi = _get_raiden_ffi()
    if raiden_ffi is None:
      raise RuntimeError(
          "weight_synchronizer_ffi is not available for FFI weight sync."
      )
    if self._ffi_mesh is None:
      raise RuntimeError(f"{self.job_name}: bind() must run before h2d()")
    self.arrays = list(
        raiden_ffi.multi_h2d(self.arrays, mesh=self._ffi_mesh)
    )
    jax.block_until_ready(self.arrays)

  def _pack_4bit_sources(self) -> None:
    """Replaces each bound 4-bit leaf with its float8 view (see `_pack_4bit`)."""
    for idx, arr in enumerate(self.arrays):
      if _is_packable_4bit(arr):
        packed = _pack_4bit(arr)
        self._packed_4bit[idx] = arr.dtype
        self.arrays[idx] = packed
      elif arr.dtype.name in _FOUR_BIT_DTYPES:
        logging.warning(
            "%s cannot publish 4-bit leaf %s (shape %s, sharding %s) as a"
            " float8 view: a shard's last dimension is odd",
            self.job_name,
            self.names[idx],
            arr.shape,
            arr.sharding,
        )
    if self._packed_4bit:
      jax.block_until_ready([self.arrays[i] for i in self._packed_4bit])
      logging.info(
          "%s publishing %d 4-bit weight arrays as %s byte views",
          self.job_name,
          len(self._packed_4bit),
          jnp.dtype(_FOUR_BIT_CARRIER_DTYPE).name,
      )

  def bind(self, state: Any) -> None:
    """Binds this host's weights, or rebinds them after a training step."""
    _log_rss("bind:start")
    # Clear previous buffers before staging to avoid holding duplicate weight
    # copies in host memory during rebinds.
    self.names = []
    self.arrays = []
    self._packed_4bit = {}
    self._patch_capacities = None
    self._patch_infos = ()
    self._delta_device_statuses = ()
    self.names, self.arrays = _filter_bindable(
        # Proxy arrays are bindable only under FFI, which binds them in place;
        # a non-Pathways process should not be seeing them at all.
        *flatten_weights(state),
        allow_proxy=self._is_proxy,
    )
    del state
    if not self._is_destination:
      try:
        self._pack_4bit_sources()
        if self._patch_capacity_fn is not None:
          self._patch_capacities = [
              self._patch_capacity_fn(_param_key(name), arr)
              for name, arr in zip(self.names, self.arrays)
          ]
      except Exception:
        # Stay unbound rather than keep a half-packed or half-configured set.
        self.names, self.arrays, self._packed_4bit = [], [], {}
        self._patch_capacities = None
        raise
    self._log_dense_bf16_manifest()
    _log_rss("bind:after_flatten")
    array_mesh = None
    for arr in self.arrays:
      array_mesh = getattr(getattr(arr, "sharding", None), "mesh", None)
      if array_mesh is not None:
        break
    logging.info(
        "%s bind prepared %d arrays (proxy_runtime=%s)",
        self.job_name,
        len(self.arrays),
        self._is_proxy,
    )
    if self._is_proxy:
      self._ips = []
      self._control_addr = ""
      self._ffi_devices = None
      if self._is_destination:
        self._init_ffi_transport(is_d2h=False)
        logging.info(
            "%s FFI destination transport ready: shards=%s control=%s",
            self.job_name,
            self._ips,
            self._control_addr,
        )
      return
    ws_lib = _get_ws_lib()
    if ws_lib is None:
      return
    if self._sync is None:
      logging.info(
          "%s creating native WeightSynchronizer for %d arrays",
          self.job_name,
          len(self.arrays),
      )
      # Fixed for the synchronizer's lifetime; rebinds keep the same devices.
      self._global_shard_indices = _compute_mesh_global_shard_indices(
          self.arrays, array_mesh
      )
      self._sync = ws_lib.WeightSynchronizer(
          self.arrays,
          local_port=0,
          parallelism=self._parallelism,
          # Rebinding deadlocks on the retained usage holds otherwise; the
          # caller keeps Python references to the bound arrays regardless.
          unsafe_skip_buffer_lock=True,
          listener_port=0,
          bind_ip=None,
          auto_h2d=self._auto_h2d,
          global_shard_indices=self._global_shard_indices,
      )
      logging.info(
          "%s native WeightSynchronizer ready: data_port=%s listener_port=%s"
          " num_shards=%s",
          self.job_name,
          getattr(self._sync, "local_port", None),
          getattr(self._sync, "listener_port", None),
          getattr(self._sync, "num_shards", None),
      )
      _log_rss("bind:after_native_construct")
    else:
      logging.info("%s rebinding %d arrays", self.job_name, len(self.arrays))
      self._sync.bind_weights(self.arrays)
      _log_rss("bind:after_native_rebind")

  def _require_sync(self, op: str) -> Any:
    if self._sync is None and not self._is_proxy:
      if not self.bound:
        raise RuntimeError(f"{self.job_name}: bind() must run before {op}")
      raise RuntimeError(
          f"{self.job_name}: tpu_sync native weight_synchronizer library "
          "(_ws_lib) could not be loaded."
      )
    return self._sync

  def d2h(self, sync_request: Any = None) -> None:
    """Copies bound device weights to host staging buffers.

    Args:
      sync_request: The round's `WeightSyncRequest`. Required when delta weight
        sync is on, to read the round's generations from its `extra_config`;
        ignored otherwise.

    Raises:
      RuntimeError: If weights have not been bound via `bind()`.
      ValueError: If delta weight sync is on and `sync_request` is missing.
    """
    if not self.bound:
      raise RuntimeError(f"{self.job_name}: bind() must run before d2h()")
    delta_generations = None
    if self._patch_capacity_fn is not None:
      if sync_request is None:
        raise ValueError(
            f"{self.job_name}: delta weight sync needs the round's request in"
            " d2h() to know which generation to diff against"
        )
      delta_generations = (
          sync_request.extra_config[weight_sync.BASE_GENERATION_KEY],
          sync_request.extra_config["uuid"],
      )
    if self._is_proxy:
      try:
        self._init_ffi_transport(
            is_d2h=True, delta_generations=delta_generations
        )
        logging.info(
            "FFI D2H complete. Shards: %s, Control plane: %s",
            self._ips,
            self._control_addr,
        )
        return
      except Exception:
        logging.exception(
            "FFI D2H failed for %s with %d staged arrays",
            self.job_name,
            len(self.arrays),
        )
        raise

    self._require_sync("d2h()").d2h()

  def release_buffers(self) -> int:
    """Releases staged device-array references held on this synchronizer.

    Host staging buffers and listener endpoints remain intact; `bind()` must be
    called again before the next `d2h()` or `h2d()`.

    Returns:
      The number of staged array references released.
    """
    count = len(self.arrays)
    self.names = []
    self.arrays = []
    # Indexes into the arrays just released.
    self._packed_4bit = {}
    self._patch_capacities = None
    self._patch_infos = ()
    self._delta_device_statuses = ()
    # Do not call `self._sync.bind_weights([])`: the native JAX nanobind wrapper
    # rejects empty buffer lists with InvalidArgumentError, while `self.bound`
    # (`bool(self.arrays)`) already blocks `d2h()`/`h2d()` until `bind()` runs.
    return count

  def h2d(
      self,
      sync_request: Any = None,
      *,
      uuid: Optional[int] = None,
  ) -> None:
    """Copies staged host weights to device memory and blocks until ready.

    Args:
      sync_request: Accepted for compatibility with legacy callers and ignored.
      uuid: Optional positive Raiden transfer generation. Required for deferred
        H2D destinations (`is_destination=True, auto_h2d=False`) on the TCP
        transport so host staging completes for this exact round before `h2d()`
        reads host buffers.

    Raises:
      RuntimeError: If `bind()` has not been called.
      ValueError: If `uuid` is invalid or missing on a deferred-H2D destination.
    """
    del sync_request
    if not self.bound:
      raise RuntimeError(f"{self.job_name}: bind() must run before h2d()")
    if uuid is not None and (
        isinstance(uuid, bool) or not isinstance(uuid, int) or uuid <= 0
    ):
      raise ValueError(
          f"{self.job_name}: transfer uuid must be a positive int, got {uuid!r}"
      )
    if self._is_proxy:
      self._ffi_h2d()
      return
    if self._is_destination and not self._auto_h2d and uuid is None:
      raise ValueError(
          f"{self.job_name}: h2d() with auto_h2d=False requires a positive"
          " transfer uuid"
      )
    if self._sync is None:
      return
    if uuid is not None:
      self._sync.wait_for_transfer_completion(uuid)
    self._sync.h2d()
    jax.block_until_ready(self.arrays)

  # Deliberately not routed through `weight_utils.apply_to_runner`: that helper
  # mutates `nnx.Variable`s and flat dicts in place and rejects dtype
  # mismatches, while Raiden keeps its legacy contract of rebuilding
  # `runner.state` from the positionally replaced `runner.state_leaves`.
  # TODO(tunix-dev): drop this once bind() records the runner's leaf identity so
  # h2d() writes back in place, making the name matching below unnecessary.
  def apply_to_runner(self, runner: Any) -> None:
    """Applies updated arrays after H2D to the runner's state_leaves and state."""
    if runner is None or not self.arrays:
      return
    if not hasattr(runner, "state_leaves") or runner.state_leaves is None:
      raise ValueError(
          f"{self.job_name}: runner does not have a valid 'state_leaves'"
          " attribute."
      )
    if not hasattr(runner, "state") or runner.state is None:
      raise ValueError(
          f"{self.job_name}: runner does not have a valid 'state' attribute."
      )

    new_leaves = list(runner.state_leaves)
    runner_leaves_with_path = list(
        jax.tree_util.tree_leaves_with_path(runner.state)
    )
    if len(new_leaves) != len(runner_leaves_with_path):
      raise RuntimeError(
          f"{self.job_name}: runner.state_leaves length ({len(new_leaves)})"
          " does not match runner.state leaves count"
          f" ({len(runner_leaves_with_path)})."
      )

    key_to_entries: dict[str, List[Any]] = collections.defaultdict(list)
    for idx, (name, arr) in enumerate(zip(self.names, self.arrays)):
      key_to_entries[_param_key(name)].append((idx, name, arr))

    matched_indices = set()

    def _claim(key: str):
      """First unapplied array whose key equals, or is a suffix of, `key`."""
      for entry in key_to_entries.get(key, ()):
        if entry[0] not in matched_indices:
          return entry
      # A runner path may carry a wrapper prefix the bound name lacks; match on
      # a whole-segment suffix so `a.b.w` still finds `b.w`, never `ab.w`.
      for candidate, entries in key_to_entries.items():
        if not key.endswith("." + candidate):
          continue
        for entry in entries:
          if entry[0] not in matched_indices:
            return entry
      return None

    for i, (path, leaf) in enumerate(runner_leaves_with_path):
      p_str = jax.tree_util.keystr(path)
      entry = _claim(_param_key(p_str))

      if entry is not None:
        idx, orig_name, arr = entry
        leaf_arr = getattr(leaf, "value", leaf)
        if hasattr(leaf_arr, "shape") and leaf_arr.shape != arr.shape:
          raise ValueError(
              f"Shape mismatch for parameter '{orig_name}' (runner path"
              f" '{p_str}'): runner shape {leaf_arr.shape} vs synchronizer"
              f" shape {arr.shape}"
          )
        new_leaves[i] = arr
        matched_indices.add(idx)

    if len(matched_indices) != len(self.arrays):
      unmatched = [
          self.names[j]
          for j in range(len(self.arrays))
          if j not in matched_indices
      ]
      raise RuntimeError(
          f"{self.job_name}: Not all synchronizer arrays were matched in"
          f" runner.state! Matched {len(matched_indices)} of {len(self.arrays)}"
          f" arrays. Unmatched {len(unmatched)} parameters, e.g.:"
          f" {unmatched[:10]}"
      )

    runner.state_leaves = tuple(new_leaves)
    runner.state = jax.tree_util.tree_unflatten(
        jax.tree_util.tree_structure(runner.state), new_leaves
    )
    logging.info(
        "%s apply_to_runner: successfully applied %d arrays to runner state and"
        " state_leaves (total runner leaves: %d).",
        self.job_name,
        len(matched_indices),
        len(new_leaves),
    )

  def apply_to_sampler(self, sampler: Any) -> None:
    """No-op, preserving the legacy Raiden destination contract.

    With the TCP transport, native `h2d()` writes into the bound buffers in
    place, so the sampler already holds the new weights. With the FFI (proxy)
    transport, `_ffi_h2d()` replaces `self.arrays` out of place; those arrays
    reach a runner only through an explicit `apply_to_runner()` call, exactly as
    before this hook existed.

    Args:
      sampler: Unused.
    """
    del sampler

  def release(self, sync_request: Any = None) -> None:
    """Drops the source's staged device arrays once the round is transferred.

    The coordinator calls this after the round's transfer completes. Without
    it the bound arrays, on the trainer a converted or dtype-cast copy of the
    model, stay alive until the next `bind()` and pin that copy in HBM across
    the training steps in between. On the TCP (McJAX) transport, host staging
    buffers and listener endpoints persist and the next round's `bind()`
    rebinds the same transport; on FFI (Pathways), `bind()` resets transport
    metadata and the next `d2h()` re-initializes the FFI transport.

    On FFI (Pathways), `release()` drops the staged JAX array references,
    freeing the HBM copy when no native direct-buffer hold is active; under
    `RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER=1` (the Pathways default), the
    zero-copy native handler can retain raw-buffer references until the next
    `d2h()`. On the TCP (McJAX) transport the native synchronizer still holds
    the raw buffers until the next `bind_weights()`, so only the Python
    references are dropped there.

    Args:
      sync_request: The round's request. Unused.
    """
    del sync_request
    # TODO(b/594146886): Wire tpu_raiden's `unbind_weights()` on TCP once the
    # pinned OSS wheel in `install_raiden.sh` includes it, so release frees the
    # HBM copy on McJAX too.
    self.release_buffers()

  def abort(self, sync_request: Any = None) -> None:
    """No-op per-round destination abort for Raiden."""
    del sync_request

  def close(self) -> None:
    """No-op, so Raiden keeps its existing buffer lifetime on shutdown."""

  def work_unit_metadata_all(self) -> List[weight_sync.WorkUnitMetadata]:
    """Returns work unit metadata for registration.

    In proxy/FFI mode, control_plane_rpc_address contains comma-separated
    per-host control addresses. The coordinator registers a single work unit and
    the Raiden controller broadcasts to all hosts in parallel.
    """
    return [self.work_unit_metadata()]

  def metrics(self) -> dict[str, Any]:
    return self._sync.get_metrics() if self._sync else {}

  def checksums(self, sample: int | None = 3) -> dict[str, float | int]:
    """Per-tensor float32 abs-sums for cross-process verification.

    Args:
      sample: How many leading tensors (canonical param_key order) to report
        individually, or None to report every tensor.

    Returns:
      The sampled per-tensor sums plus `__grand_total__`, `__tensor_count__`,
      and `__element_count__` over every bound tensor. 4-bit leaves published
      as float8 views are summed in their logical (unpacked) form, so the
      totals compare with a destination that unpacks them.
    """
    return weight_utils.compute_checksums(
        self.names, self.arrays, sample=sample, packed_4bit=self._packed_4bit
    )

  def _shard_addresses(self) -> Tuple[str, ...]:
    """Data-plane address of each local shard.

    Raiden's weight synchronizer reports one endpoint, its bound data NIC, for
    every shard; a multi-NUMA host may report one per NUMA node. Shards no
    endpoint covers use the default port.

    Returns:
      One `host:port` per local shard, in shard order; empty before the native
      synchronizer exists.
    """
    if self._sync is None:
      return ()
    num_shards = self._sync.num_shards
    # Endpoints name shards by the global indices passed at construction, or
    # by local index when Raiden derived them itself.
    local_index = {g: i for i, g in enumerate(self._global_shard_indices or ())}
    shards = [""] * num_shards
    for endpoint in self._sync.get_local_endpoints():
      address = _routable_address(endpoint["endpoint"], self.ip)
      for shard in endpoint["shards"]:
        i = local_index.get(int(shard), int(shard))
        if 0 <= i < num_shards:
          shards[i] = address
    default = f"{self.ip}:{self._sync.local_port}"
    return tuple(s or default for s in shards)

  def work_unit_metadata(self) -> weight_sync.WorkUnitMetadata:
    mesh = None
    for arr in self.arrays:
      mesh = getattr(getattr(arr, "sharding", None), "mesh", None)
      if mesh is not None:
        break
    if mesh is None:
      mesh_axes, mesh_shape = ("fsdp",), (1,)
    else:
      # Advertise the same mesh the shards were built on.
      mesh_axes = tuple(mesh.axis_names)
      mesh_shape = tuple(int(mesh.shape[a]) for a in mesh.axis_names)
    # Publish the canonical key, not the raw keystr: the controller pairs
    # variables by EXACT name, and the two sides root the same tree
    # differently (trainer `['base'][...]` vs rollout `['model'][...]`, plus
    # the nnx `.value` leaf). `_param_key` already normalises both away, so
    # canonicalising here is what makes the manifests line up.
    variables = tuple(
        _tensor_metadata(
            _param_key(name),
            arr,
            idx,
            devices=self._ffi_devices,
            use_ffi=self._is_proxy,
        )
        for idx, (name, arr) in enumerate(zip(self.names, self.arrays))
    )
    # Patch variables follow every weight, so weight indices never move.
    variables += tuple(
        weight_sync.patch_tensor_metadata(
            variables[info.weight_layer_index],
            segment_words=info.segment_words,
            layer_idx=info.patch_layer_index,
            patch_capacity=info.capacity,
        )
        for info in self._patch_infos
    )
    if self._is_proxy:
      shards = tuple(self._ips)
      control_addr = self._control_addr
    else:
      control_addr = (
          f"{self.ip}:{self._sync.listener_port}"
          if self._sync and self._sync.listener_port
          else ""
      )
      shards = self._shard_addresses()
    # Index 0 keeps the default replica id "": transfer callers construct
    # WorkUnitId(job_name=...) without a replica, and registration lookups
    # must match it for single-replica units.
    unit = weight_sync.WorkUnitId(
        job_name=self.job_name,
        job_replica_id=str(self.worker_index) if self.worker_index else "",
    )
    return weight_sync.WorkUnitMetadata(
        unit=unit,
        shards=shards,
        control_plane_rpc_address=control_addr,
        mesh_shape=mesh_shape,
        variables=variables,
        mesh_axes=mesh_axes or None,
        transport_mode="ffi" if self._is_proxy else "tcp",
        use_ffi=self._is_proxy,
        auto_h2d=False if self._is_proxy else self._auto_h2d,
        delta_device_statuses=self._delta_device_statuses,
    )


def patch_raiden_worker_sync() -> None:
  """Monkey-patches tpu_inference.rl.raiden_worker_sync.RaidenWorkerSync to delegate apply_to_runner."""
  if os.environ.get("JAX_PLATFORMS") == "cpu":
    return
  # Resolved through importlib, like the other optional deps in this module, so
  # static dependency analysis does not try to follow tpu-inference -- it is not
  # a declared dependency and is absent in many environments.
  rws = _lazy_import_module("tpu_inference.rl.raiden_worker_sync")
  if rws is None:
    logging.debug("tpu_inference not available to patch")
    return
  try:
    if getattr(rws.RaidenWorkerSync, "_patched_by_tunix", False):
      return
    orig_apply = getattr(rws.RaidenWorkerSync, "apply_to_runner", None)

    def _patched_apply_to_runner(self, runner: Any) -> None:
      if self._sync is not None and hasattr(self._sync, "apply_to_runner"):
        self._sync.apply_to_runner(runner)
        return
      if orig_apply is not None:
        orig_apply(self, runner)

    def _patched_checksums(
        self, sample: int | None = 3
    ) -> dict[str, float | int]:
      if self._sync is not None and hasattr(self._sync, "checksums"):
        return self._sync.checksums(sample=sample)
      # tpu-inference binds 4-bit leaves as float8 byte views and lists them
      # in `_packed_4bit` as (index, write_back, dtype, shape)
      # (vllm-project/tpu-inference#4060). Sum those as their 4-bit values:
      # the raw bytes can read as float8 NaN. Older versions have no such
      # attribute and bind no views.
      packed_4bit = {
          idx: dtype for idx, _, dtype, _ in getattr(self, "_packed_4bit", ())
      }
      return weight_utils.compute_checksums(
          self.names, self.arrays, sample=sample, packed_4bit=packed_4bit
      )

    rws.RaidenWorkerSync.apply_to_runner = _patched_apply_to_runner
    rws.RaidenWorkerSync.checksums = _patched_checksums
    rws.RaidenWorkerSync._patched_by_tunix = True
    logging.info(
        "Successfully patched RaidenWorkerSync.apply_to_runner with Tunix"
        " delegation."
    )
  except AttributeError as e:
    logging.debug("tpu_inference not available to patch: %s", e)
