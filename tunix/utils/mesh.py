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

"""Shared mesh device allocation helpers.

Typical usage:

  allocations = allocate_named_mesh_device_slices([
      ("actor", 8),
      ("rollout", 4),
  ], allocation_policy="COMPACT")

The keys are arbitrary mesh names chosen by the caller. The integer is the
number of devices that mesh should receive.

Supported allocation policies:

* ``COMPACT``: pack meshes into the smallest fitting remaining coord region.
* ``PERFORMANCE``: prefer more cubical supported extracted shapes.

`create_mesh` and `create_host_local_mesh` can also lay devices out along
closed one-hop ICI rings (see `order_devices_ici_ring`), one ring per row of
the last mesh axis.
"""

import collections
import dataclasses
import math
from typing import Any, Literal, Sequence, get_args, overload

from absl import logging
import jax
import numpy as np
from tunix.utils import topology

MeshRequirement = tuple[str, int]
# How `create_mesh` lays devices out on the mesh; see its docstring.
DeviceOrder = Literal["preserve", "auto", "ici_ring"]
_DEVICE_ORDERS: tuple[str, ...] = get_args(DeviceOrder)
_COMPACT_ALLOCATION_POLICY = "COMPACT"
_PERFORMANCE_ALLOCATION_POLICY = "PERFORMANCE"
_SUPPORTED_ALLOCATION_POLICIES = {
    _COMPACT_ALLOCATION_POLICY,
    _PERFORMANCE_ALLOCATION_POLICY,
}


def create_mesh(
    axis_shapes: tuple[int, ...],
    axis_names: tuple[str, ...],
    devices: Sequence[Any] | None = None,
    *,
    device_order: DeviceOrder = "preserve",
) -> jax.sharding.Mesh:
  """Builds a JAX mesh from parsed axis metadata.

  Args:
    axis_shapes: Mesh dimension sizes such as ``(2, 4)``.
    axis_names: Mesh axis names such as ``("data", "model")``.
    devices: Optional explicit device assignment. When omitted, Tunix uses the
      default JAX device set.
    device_order: How the devices are laid out. The last mesh axis is taken to
      be the most communication-heavy one (e.g. tensor parallelism), so each row
      along it is one ring group.  * ``"preserve"`` (default): ``devices`` are
      reshaped in the given order; without ``devices`` this is
      ``jax.make_mesh``. * ``"auto"``: ``jax.make_mesh`` over ``devices``. When
      its rows are not closed one-hop ICI rings of whole chips (e.g. a dual-core
      v5p 2x2x1 face, or several rows on one chip face), the ``"ici_ring"``
      layout is used if the devices allow it; otherwise the ``jax.make_mesh``
      layout, or a plain reshape if ``jax.make_mesh`` failed. Without
      ``devices`` this is ``jax.make_mesh``. * ``"ici_ring"``: splits the
      devices into one contiguous whole-chip box per row (`allocate_devices`)
      and orders each box along its own closed one-hop ring
      (`order_devices_ici_ring`). Without ``devices``, the devices are allocated
      from ``jax.devices()``.

  Returns:
    A ``jax.sharding.Mesh`` with the requested logical shape.

  Raises:
    ValueError: If the axis metadata is inconsistent, the requested mesh
      shape does not match the available device count, ``device_order`` is
      unknown, or ``"ici_ring"`` cannot give every row a closed ring.

  Example:
    Build a 2x4 mesh over a topology-aware device slice::

        devices = allocate_devices(8, mesh_name="actor")
        mesh = create_mesh((2, 4), ("data", "model"), devices=devices)
        # mesh.shape == OrderedDict([("data", 2), ("model", 4)])

    With ``devices`` omitted, the full default JAX device set is used and must
    match ``prod(axis_shapes)``.
  """
  if device_order not in _DEVICE_ORDERS:
    raise ValueError(
        f"device_order must be one of {_DEVICE_ORDERS}, got {device_order!r}."
    )
  if len(axis_shapes) != len(axis_names):
    raise ValueError(
        f"mesh.shape {axis_shapes} and mesh.axis_names {axis_names} "
        "must have the same length "
        f"(got {len(axis_shapes)} shapes and {len(axis_names)} names)."
    )

  num_devices = len(devices) if devices is not None else jax.device_count()
  required_devices = int(np.prod(axis_shapes))
  if required_devices > num_devices:
    assigned_device_sample = (
        summarize_devices_for_logging(list(devices), limit=8)
        if devices is not None
        else None
    )
    raise ValueError(
        f"Mesh shape {axis_shapes} requires {required_devices} devices, "
        f"but found {num_devices}. axis_names={axis_names}. "
        f"assigned_device_sample={assigned_device_sample}."
    )
  if devices is not None:
    if required_devices != num_devices:
      assigned_device_sample = summarize_devices_for_logging(
          list(devices), limit=8
      )
      raise ValueError(
          f"Mesh shape {axis_shapes} requires {required_devices} devices, "
          f"but was assigned {num_devices}. axis_names={axis_names}. "
          f"assigned_device_sample={assigned_device_sample}."
      )
    if device_order == "ici_ring":
      return _create_ici_ring_mesh(axis_shapes, axis_names, devices)
    if device_order == "auto":
      return _create_auto_ordered_mesh(axis_shapes, axis_names, devices)
    return jax.sharding.Mesh(
        np.array(list(devices)).reshape(axis_shapes),
        axis_names,
        axis_types=(jax.sharding.AxisType.Auto,) * len(axis_names),
    )
  if device_order == "ici_ring":
    return _create_ici_ring_mesh(axis_shapes, axis_names)
  return jax.make_mesh(
      axis_shapes,
      axis_names,
      axis_types=(jax.sharding.AxisType.Auto,) * len(axis_names),
  )


def create_host_local_mesh(
    axis_shapes: tuple[int, ...],
    axis_names: tuple[str, ...],
    *,
    source_mesh: jax.sharding.Mesh | None = None,
    devices: Sequence[Any] | None = None,
    device_order: DeviceOrder = "auto",
    allocation_policy: str | None = None,
) -> jax.sharding.Mesh:
  """Creates a mesh over this process's devices, keeping host subslices.

  Under multi-controller JAX each process can run its own engine on its own
  devices (host-local rollout). The candidate pool is, in priority order:

  1. ``devices``, which must all belong to this process;
  2. this process's devices in ``source_mesh``, so a mesh that holds only part
     of the host (e.g. 4 of 8 devices, the rest being the trainer's) stays
     within that part;
  3. ``jax.local_devices()``.

  When the mesh needs fewer devices than the pool holds, a contiguous
  whole-chip box is allocated from the pool (`allocate_devices`) instead of
  taking a prefix. Devices without coords (e.g. CPU or GPU devices) cannot
  be allocated that way, so the first devices of such a pool are taken, in
  order. `create_mesh` then lays the selection out with ``device_order``.

  Args:
    axis_shapes: Mesh dimension sizes such as ``(1, 4)``.
    axis_names: Mesh axis names such as ``("data", "model")``.
    source_mesh: Optional mesh to take this process's devices from, e.g. the
      caller's rollout mesh.
    devices: Optional explicit pool of this process's devices; takes precedence
      over ``source_mesh``. Devices without a ``process_index`` count as local.
    device_order: Layout mode passed to `create_mesh`.
    allocation_policy: Policy for allocating a box from a larger pool; None
      selects the default (``COMPACT``).

  Returns:
    A ``jax.sharding.Mesh`` that holds only devices of this process.

  Raises:
    ValueError: If ``devices`` holds a device of another process,
      ``source_mesh`` holds no device of this process, the pool is smaller
      than the mesh, or the devices cannot be allocated or laid out.

  Example:
    Keep a rollout engine inside its 4-device share of an 8-device host::

        mesh = create_host_local_mesh(
            (1, 4), ("data", "model"), source_mesh=rollout_mesh
        )
  """
  allocation_policy = normalize_allocation_policy(allocation_policy)
  process_index = jax.process_index()
  if devices is not None:
    pool = list(devices)
    remote_devices = [
        device
        for device in pool
        if device_attr(device, "process_index") not in (None, process_index)
    ]
    if remote_devices:
      raise ValueError(
          "create_host_local_mesh got devices of other processes than"
          f" process {process_index}:"
          f" {summarize_devices_for_logging(remote_devices, limit=8)}."
      )
    pool_source = "devices"
  elif source_mesh is not None:
    pool = [
        device
        for device in source_mesh.devices.flat
        if device_attr(device, "process_index") == process_index
    ]
    if not pool:
      raise ValueError(
          f"source_mesh with shape {dict(source_mesh.shape)} holds no devices"
          f" of process {process_index}."
      )
    pool_source = "source_mesh"
  else:
    pool = list(jax.local_devices())
    pool_source = "jax.local_devices()"

  required_devices = math.prod(axis_shapes)
  if required_devices > len(pool):
    raise ValueError(
        f"Host-local mesh {axis_shapes} needs {required_devices} devices, but"
        f" process {process_index} has {len(pool)} in its pool (from"
        f" {pool_source})."
    )
  if required_devices < len(pool):
    if get_coord_topology(pool) is None:
      logging.info(
          "Host-local mesh %s takes the first %d of the %d devices from %s,"
          " in order: the devices have no coords (e.g. CPU or GPU devices),"
          " so no whole-chip box can be allocated.",
          axis_shapes,
          required_devices,
          len(pool),
          pool_source,
      )
      pool = pool[:required_devices]
    else:
      pool = allocate_devices(
          required_devices,
          devices=pool,
          mesh_name="host_local_mesh",
          allocation_policy=allocation_policy,
      )
  return create_mesh(
      axis_shapes, axis_names, devices=pool, device_order=device_order
  )


@dataclasses.dataclass(frozen=True)
class CoordTopology:
  """Normalized coord metadata for a device pool.

  Attributes:
    coord_to_device: Mapping from physical coords to device objects.
    all_coords: Normalized coord tuples for all devices.
    num_dims: Number of coord dimensions.
    min_coords: Minimum coord on each axis for the device pool.
    max_shape: Bounding-box shape of the device pool.
    chip_coord_to_coords: Mapping of physical chip coordinates to their logical
      device coordinates.
    has_core_on_chip_dimension: Whether physical chips host multiple cores.
  """

  coord_to_device: dict[tuple[int, ...], Any]
  all_coords: tuple[tuple[int, ...], ...]
  num_dims: int
  min_coords: tuple[int, ...]
  max_shape: tuple[int, ...]
  chip_coord_to_coords: dict[tuple[int, ...], tuple[tuple[int, ...], ...]]
  has_core_on_chip_dimension: bool


@dataclasses.dataclass(frozen=True)
class CoordRegion:
  """Axis-aligned coord region tracked across sequential allocations."""

  start: tuple[int, ...]
  shape: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class DeviceAllocationState:
  """Tracks the remaining device pool across sequential mesh allocations.

  This state object exists so `allocate_devices()` can be the lowest-level
  public API while still supporting multi-mesh allocation. Callers that only
  need one mesh can pass `devices=` directly to `allocate_devices()`. Callers
  that need multiple meshes can create state once and repeatedly allocate from
  it, which is exactly what `allocate_named_mesh_device_slices()` does.

  Attributes:
    remaining_devices: Flat view of devices that have not yet been assigned.
    total_device_count: Size of the original device pool.
    allocation_policy: Compact packing vs performance-oriented cubical packing.
    remaining_coord_regions_by_slice: Remaining coord regions keyed by slice id.
      When slice metadata is absent, the key is `None`.
    full_devices_per_slice: Original per-slice capacity keyed by slice id. This
      lets later allocations tell whether a remaining slice is still whole or
      has already been partially consumed.
    used_device_count: Number of devices already assigned.
  """

  remaining_devices: tuple[Any, ...]
  total_device_count: int
  allocation_policy: str = _COMPACT_ALLOCATION_POLICY
  remaining_coord_regions_by_slice: (
      dict[Any, tuple[CoordRegion, ...]] | None
  ) = None
  full_devices_per_slice: dict[Any, int] | None = None
  used_device_count: int = 0


def _normalize_allocation_policy(allocation_policy: str | None) -> str:
  """Validates and normalizes the requested allocation policy."""
  normalized_policy = (
      _COMPACT_ALLOCATION_POLICY
      if allocation_policy is None
      else allocation_policy.upper()
  )
  if normalized_policy not in _SUPPORTED_ALLOCATION_POLICIES:
    raise ValueError(
        "allocation_policy must be one of "
        f"{sorted(_SUPPORTED_ALLOCATION_POLICIES)}, got {allocation_policy!r}."
    )
  return normalized_policy


def normalize_allocation_policy(allocation_policy: str | None) -> str:
  """Validates and normalizes a user-facing mesh allocation policy.

  Args:
    allocation_policy: Policy name provided by a caller or config. ``None``
      selects the default policy.

  Returns:
    The normalized policy string.

  Raises:
    ValueError: If the policy is unsupported.
  """
  return _normalize_allocation_policy(allocation_policy)


def device_attr(device: Any, attr_name: str) -> Any:
  """Returns a raw device attribute, calling it first if JAX exposes it lazily.

  Args:
    device: A JAX device or test double.
    attr_name: Attribute name such as "coords" or "process_index".

  Returns:
    The attribute value, or None if the attribute does not exist.
  """
  return topology._device_attr(device, attr_name)  # pylint: disable=protected-access


def device_host_key(device: Any) -> tuple[Any, ...] | None:
  """Returns a stable host grouping key for topology-aware allocation.

  Args:
    device: A JAX device or test double.

  Returns:
    A ``(slice_id, task)`` tuple, where ``task`` is the host within the slice
    (``process_index``, or ``logical_task`` parsed from the repr on Pathways)
    and ``slice_id`` may be None when no slice metadata is exposed. Returns None
    when the device exposes no task metadata at all.
  """
  return topology._device_host_key(device)  # pylint: disable=protected-access


def device_slice_id(device: Any) -> Any:
  """Returns the slice identifier when the runtime exposes one.

  This is intentionally narrower than `device_host_key()`: it captures only the
  slice boundary, not the host/task within that slice. Slice-aware allocation
  uses this to prefer satisfying a mesh from one slice before spilling into the
  next slice.

  Args:
    device: A JAX device or test double.

  Returns:
    The slice identifier, or None if the device exposes no slice metadata.
  """
  return device_attr(device, "slice_index")


def device_mesh_coords(device: Any) -> tuple[int, ...] | None:
  """Returns physical mesh coordinates for topology-aware allocation.

  Args:
    device: A JAX device or test double.

  Returns:
    A tuple like (x, y, z) or (x, y, z, core) when the runtime exposes device
    coordinates, otherwise None.
  """
  coords = device_attr(device, "coords")
  if coords is None:
    return None

  coords = tuple(coords)
  if not coords:
    return None

  normalized_coords = tuple(int(coord) for coord in coords)
  core_on_chip = device_attr(device, "core_on_chip")
  if core_on_chip is None:
    return normalized_coords
  return normalized_coords + (int(core_on_chip),)


def infer_core_on_chip_count(devices: Sequence[Any]) -> int | None:
  """Returns the number of logical cores per physical chip, or None.

  TPUs may pack several logical devices (cores) onto one physical chip. The pool
  is homogeneous with contiguous core indices, so the cores-per-chip count is
  the span of ``core_on_chip`` across all devices: ``max - min + 1``.

  Args:
    devices: Devices to inspect.

  Returns:
    The cores-per-chip count, or None when no device exposes ``core_on_chip``.
  """
  min_core = None
  max_core = None
  for device in devices:
    core_on_chip = device_attr(device, "core_on_chip")
    if core_on_chip is None:
      continue
    core_on_chip = int(core_on_chip)
    min_core = core_on_chip if min_core is None else min(min_core, core_on_chip)
    max_core = core_on_chip if max_core is None else max(max_core, core_on_chip)

  if min_core is None:
    return None
  return max_core - min_core + 1  # pyrefly: ignore[unsupported-operation]


def summarize_devices_for_logging(
    devices: Sequence[Any],
    *,
    debug: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
  """Builds compact, log-friendly summaries for a device list.

  Args:
    devices: Devices to summarize.
    debug: When False, report the normalized mesh ``coords`` (with the core
      folded in) — the cooked view of a result set. When True, report the raw
      ``coords`` and a separate ``core_on_chip`` as the runtime exposes them,
      which is what you want when diagnosing coord-normalization failures.
    limit: Optional cap on the number of devices summarized; useful when dumping
      a large pool.

  Returns:
    A list of per-device dicts with ``id``, ``coords`` and ``host``, plus a raw
    ``core_on_chip`` entry in debug mode.
  """
  if limit is not None:
    devices = devices[:limit]
  summaries = []
  for device in devices:
    if debug:
      summaries.append({
          "id": device_attr(device, "id"),
          "coords": device_attr(device, "coords"),
          "core_on_chip": device_attr(device, "core_on_chip"),
          "host": device_host_key(device),
      })
    else:
      summaries.append({
          "id": device_attr(device, "id"),
          "coords": device_mesh_coords(device),
          "host": device_host_key(device),
      })
  return summaries


def summarize_host_groups_for_logging(
    devices: Sequence[Any],
) -> dict[tuple[Any, ...] | None, int]:
  """Summarizes device counts per derived host key for debug logging.

  Args:
    devices: Devices to summarize.

  Returns:
    A dictionary mapping derived host keys to the corresponding number of
    devices.
  """
  host_counts = collections.Counter()
  for device in devices:
    host_key = device_host_key(device)
    host_counts[host_key] += 1
  return dict(sorted(host_counts.items(), key=lambda item: str(item[0])))


def summarize_coord_regions_for_logging(
    coord_regions_by_slice: dict[Any, tuple[CoordRegion, ...]] | None,
) -> dict[Any, list[dict[str, tuple[int, ...]]]] | None:
  """Builds a compact log-friendly summary of remaining coord regions.

  Args:
    coord_regions_by_slice: Remaining coord-region partition keyed by slice id.

  Returns:
    A JSON-like summary suitable for logging, or ``None`` when no coord-region
    state is available.
  """
  if coord_regions_by_slice is None:
    return None
  return {
      slice_id: [
          {"start": region.start, "shape": region.shape} for region in regions
      ]
      for slice_id, regions in sorted(
          coord_regions_by_slice.items(),
          key=lambda item: str(item[0]),
      )
  }


def _optional_int_sort_key(value: Any) -> tuple[int, int]:
  """Builds a deterministic sort key component for optional integer metadata.

  Args:
    value: The integer value or None to build a sort key component for.

  Returns:
    A tuple comparison token where missing values sort after concrete integers.
  """
  if value is None:
    return (1, 0)
  return (0, int(value))


def _host_sort_key(
    host_key: tuple[Any, ...] | None,
) -> tuple[tuple[int, Any], ...]:
  """Builds a stable sort key for derived host identifiers.

  Args:
    host_key: Host grouping key such as `(slice_id, task_id)`, or None when host
      metadata is unavailable.

  Returns:
    A tuple suitable for deterministic sorting. Missing host metadata sorts
    after concrete integer values.
  """
  if host_key is None:
    return (_optional_int_sort_key(None),)
  return tuple(_optional_int_sort_key(value) for value in host_key)


def allocation_device_sort_key(device: Any) -> tuple[Any, ...]:
  """Sort key for deterministic allocation order: slice, host, coords, id.

  Args:
    device: A JAX device or test double.

  Returns:
    A comparison tuple containing slice, host, coords, and device id.
  """
  host_key = device_host_key(device)
  host_id = host_key[1] if host_key is not None and len(host_key) > 1 else None
  coords = device_mesh_coords(device)
  return (
      _optional_int_sort_key(device_slice_id(device)),
      _optional_int_sort_key(host_id),
      coords or (),
      _optional_int_sort_key(device_attr(device, "id")),
  )


def group_devices_by_slice(devices: Sequence[Any]) -> list[list[Any]] | None:
  """Groups devices by slice while preserving first-seen slice order.

  Devices without slice metadata are treated as belonging to one shared slice.
  The order of groups matches the first appearance of each slice in `devices`,
  which lets the allocator prefer earlier slices before spilling into later
  ones.

  Args:
    devices: Devices to group by slice.

  Returns:
    A list of lists of devices grouped by slice, or None if the device list is
    empty.
  """
  slice_to_devices = {}
  for device in devices:
    slice_id = device_slice_id(device)
    slice_to_devices.setdefault(slice_id, []).append(device)
  return list(slice_to_devices.values())


def _partition_devices_by_host(
    devices: Sequence[Any],
) -> list[list[Any]] | None:
  """Partitions devices by host/task when that metadata is available.

  Args:
    devices: Devices to partition.

  Returns:
    A list of lists of devices grouped by host and sorted, or None if any device
    lacks host metadata.
  """
  host_to_devices = {}
  for device in devices:
    host_key = device_host_key(device)
    if host_key is None:
      return None
    host_to_devices.setdefault(host_key, []).append(device)

  ordered_host_keys = sorted(host_to_devices, key=_host_sort_key)
  return [
      sorted(host_to_devices[host_key], key=allocation_device_sort_key)
      for host_key in ordered_host_keys
  ]


def get_coord_topology(devices: Sequence[Any]) -> CoordTopology | None:
  """Builds normalized coord metadata for a device pool.

  Args:
    devices: Candidate devices to inspect.

  Returns:
    A CoordTopology describing the device coords and overall bounding box, or
    None when the devices do not expose a consistent coord layout.
  """
  if not devices:
    return None

  coord_to_device = {}
  all_coords = []
  has_core_on_chip_dimension = False
  for device in devices:
    if device_attr(device, "core_on_chip") is not None:
      has_core_on_chip_dimension = True
    coords = device_mesh_coords(device)
    if coords is None:
      logging.info(
          "Coord topology unavailable because device lacks coords: %s",
          summarize_devices_for_logging([device], debug=True),
      )
      return None
    if all_coords and len(coords) != len(all_coords[0]):
      logging.info(
          "Coord topology unavailable because coord rank differs:"
          " existing_rank=%d device=%s",
          len(all_coords[0]),
          summarize_devices_for_logging([device], debug=True),
      )
      return None
    if coords in coord_to_device:
      logging.info(
          "Coord topology unavailable because multiple devices share coords"
          " %s: %s",
          coords,
          summarize_devices_for_logging(
              [coord_to_device[coords], device], debug=True
          ),
      )
      return None
    coord_to_device[coords] = device
    all_coords.append(coords)

  num_dims = len(all_coords[0])
  min_coords = tuple(
      min(coords[dim] for coords in all_coords) for dim in range(num_dims)
  )
  chip_coord_to_coords = collections.defaultdict(list)
  for coords in all_coords:
    chip_coord = coords[:-1] if has_core_on_chip_dimension else coords
    chip_coord_to_coords[chip_coord].append(coords)
  max_shape = tuple(
      max(coords[dim] for coords in all_coords) - min_coords[dim] + 1
      for dim in range(num_dims)
  )
  return CoordTopology(
      coord_to_device=coord_to_device,
      all_coords=tuple(all_coords),
      num_dims=num_dims,
      min_coords=min_coords,
      max_shape=max_shape,
      chip_coord_to_coords={
          chip_coord: tuple(sorted(group_coords))
          for chip_coord, group_coords in chip_coord_to_coords.items()
      },
      has_core_on_chip_dimension=has_core_on_chip_dimension,
  )


def candidate_uses_whole_chips(
    coord_topology: CoordTopology,
    candidate_coords: Sequence[tuple[int, ...]],
) -> bool:
  """Returns whether a candidate includes all logical devices for each chip.

  When multiple logical devices share the same physical chip coordinates, a
  valid Pathways subslice must include either all of them or none of them.
  This rejects candidates that split `core_on_chip` siblings across meshes.

  Args:
    coord_topology: The coordinate topology containing device chip details.
    candidate_coords: Selected coordinate tuples to validate.

  Returns:
    True if the candidate contains whole chips (all cores of each selected
    chip),
    otherwise False.
  """
  if not coord_topology.has_core_on_chip_dimension:
    return True

  selected_coords = set(candidate_coords)
  selected_chip_coords = {coords[:-1] for coords in selected_coords}
  for chip_coord in selected_chip_coords:
    chip_group = coord_topology.chip_coord_to_coords.get(chip_coord, ())
    if any(coords not in selected_coords for coords in chip_group):
      return False
  return True


def _divisors(value: int) -> list[int]:
  """Returns the positive divisors of `value` in ascending order.

  Args:
    value: The integer value to find divisors for.

  Returns:
    A list of positive divisors in ascending order.
  """
  divisors = set()
  for candidate in range(1, int(np.sqrt(value)) + 1):
    if value % candidate == 0:
      divisors.add(candidate)
      divisors.add(value // candidate)
  return sorted(divisors)


def _enumerate_box_shapes(
    required_devices: int,
    max_shape: tuple[int, ...],
) -> list[tuple[int, ...]]:
  """Enumerates box shapes whose volume matches the requested device count.

  Args:
    required_devices: The requested device count.
    max_shape: Bounding-box limit on axis lengths.

  Returns:
    A list of valid box shapes whose product of dimensions is equal to the
    requested device count, and which fit within max_shape.
  """
  shapes = []
  num_dims = len(max_shape)

  def build(dim_index: int, remaining: int, prefix: tuple[int, ...]):
    """Recursively assigns each axis a divisor of the remaining volume.

    Args:
      dim_index: Axis currently being assigned.
      remaining: Device count still to distribute across the remaining axes.
      prefix: Sizes already chosen for earlier axes.

    Returns:
      None.
    """
    if dim_index == num_dims - 1:
      if remaining <= max_shape[dim_index]:
        shapes.append(prefix + (remaining,))
      return

    for size in _divisors(remaining):
      if size > max_shape[dim_index]:
        continue
      build(dim_index + 1, remaining // size, prefix + (size,))

  build(0, required_devices, ())
  return shapes


def _supported_coord_box_shapes(
    devices: Sequence[Any],
    coord_topology: CoordTopology,
    required_devices: int,
    *,
    allocation_policy: str = _COMPACT_ALLOCATION_POLICY,
    available_coord_shape: Sequence[int] | None = None,
) -> list[tuple[int, ...]] | None:
  """Returns topology-valid physical box shapes for the current device pool.

  When the accelerator family is known, this narrows box search to the exact
  TPU topology shapes that can legally realize `required_devices` on the
  current cluster. For unknown families, callers should fall back to generic
  contiguous-box enumeration.

  Args:
    devices: The candidate device pool.
    coord_topology: The coordinate topology containing device shape boundaries.
    required_devices: Requested device count.
    allocation_policy: Whether to keep all legal topology shapes (compact) or
      only the most cubical one (performance).
    available_coord_shape: Optional remaining region boundaries.

  Returns:
    A list of topology-valid physical box shapes, or None if the accelerator
    family is unknown.
  """
  family = topology._device_family(devices)  # pylint: disable=protected-access
  if family is None or topology.is_gpu_family(family):
    logging.info(
        "Coord allocation is using generic contiguous-box enumeration because "
        "the accelerator family (%s) does not impose fixed 3D torus shapes: "
        "required_devices=%d topology_shape=%s device_sample=%s.",
        family,
        required_devices,
        coord_topology.max_shape,
        summarize_devices_for_logging(devices, debug=True, limit=8),
    )
    return None

  # The topology tables reason in physical chips, but the request is in logical
  # devices. Convert via cores-per-chip: a request must be a whole number of
  # chips, and the chip count drives the topology-shape search below.
  core_count = infer_core_on_chip_count(devices) or 1
  if required_devices % core_count != 0:
    logging.info(
        "Coord allocation has no supported topology shape because the request "
        "does not align to whole chips: required_devices=%d cores_per_chip=%d "
        "family=%s topology_shape=%s.",
        required_devices,
        core_count,
        family,
        coord_topology.max_shape,
    )
    return []

  # Drop the trailing core axis (if present) so we search in chip space.
  chip_rank = coord_topology.num_dims - (
      1 if coord_topology.has_core_on_chip_dimension else 0
  )
  if chip_rank <= 0:
    logging.info(
        "Coord allocation has no supported topology shape because the derived "
        "chip rank is invalid: required_devices=%d family=%s num_dims=%d "
        "has_core_axis=%s topology_shape=%s.",
        required_devices,
        family,
        coord_topology.num_dims,
        coord_topology.has_core_on_chip_dimension,
        coord_topology.max_shape,
    )
    return []
  available_shape = tuple(available_coord_shape or coord_topology.max_shape)
  available_chip_shape = available_shape[:chip_rank]
  required_chips = required_devices // core_count

  candidate_chip_shapes = topology.supported_topology_shapes_for_chip_count(
      family,
      required_chips,
      chip_rank=chip_rank,
      available_chip_shape=available_chip_shape,
  )
  if allocation_policy == _PERFORMANCE_ALLOCATION_POLICY:
    candidate_chip_shapes = candidate_chip_shapes[:1]

  if not candidate_chip_shapes:
    logging.info(
        "Coord allocation found no supported topology shapes: "
        "required_devices=%d required_chips=%d family=%s chip_rank=%d "
        "available_chip_shape=%s allocation_policy=%s topology_shape=%s.",
        required_devices,
        required_chips,
        family,
        chip_rank,
        available_chip_shape,
        allocation_policy,
        coord_topology.max_shape,
    )
    return []
  # Re-attach the core axis so the returned shape is in device space again,
  # e.g. a (2, 1, 1) chip box on a 2-core chip becomes a (2, 1, 1, 2) box.
  if coord_topology.has_core_on_chip_dimension:
    return [chip_shape + (core_count,) for chip_shape in candidate_chip_shapes]
  return candidate_chip_shapes


def _full_coord_region(coord_topology: CoordTopology) -> CoordRegion:
  """Returns the one bounding coord region for a concrete device pool.

  Args:
    coord_topology: Bounding box topology of the device pool.

  Returns:
    A CoordRegion spanning the full topology limits.
  """
  return CoordRegion(
      start=coord_topology.min_coords,
      shape=coord_topology.max_shape,
  )


def _create_coord_regions(
    devices: Sequence[Any],
) -> tuple[CoordRegion, ...] | None:
  """Builds the initial coord-region partition for one device pool.

  Args:
    devices: JAX devices in the pool.

  Returns:
    A tuple containing the initial CoordRegion, or None if topology metadata
    could not be built.
  """
  coord_topology = get_coord_topology(devices)
  if coord_topology is None:
    return None
  return (_full_coord_region(coord_topology),)


def _create_coord_regions_by_slice(
    devices: Sequence[Any],
) -> dict[Any, tuple[CoordRegion, ...]] | None:
  """Builds initial coord-region partitions keyed by slice id when present.

  Args:
    devices: JAX devices in the pool.

  Returns:
    A mapping from slice id to its coordinate region partitions, or None if
    slice
    grouping is not possible.
  """
  slice_groups = group_devices_by_slice(devices)
  if not slice_groups:
    coord_regions = _create_coord_regions(devices)
    if coord_regions is None:
      return None
    return {None: coord_regions}

  coord_regions_by_slice = {}
  for slice_devices in slice_groups:
    if not slice_devices:
      continue
    host_groups = _partition_devices_by_host(slice_devices)
    coord_regions = None
    if host_groups is not None:
      host_coord_regions_list = []
      for host_devices in host_groups:
        regions = _create_coord_regions(host_devices)
        if regions:
          host_coord_regions_list.extend(regions)
      host_coord_regions = tuple(host_coord_regions_list)
      if host_coord_regions:
        coord_regions = host_coord_regions
    if coord_regions is None:
      coord_regions = _create_coord_regions(slice_devices)
    if coord_regions is None:
      continue
    coord_regions_by_slice[device_slice_id(slice_devices[0])] = coord_regions
  return coord_regions_by_slice or None


def _split_coord_region(
    region: CoordRegion,
    allocated_start: tuple[int, ...],
    allocated_shape: tuple[int, ...],
) -> tuple[CoordRegion, ...]:
  """Splits a consumed region into remaining x/y/z-style guillotine regions.

  Args:
    region: Region being carved up.
    allocated_start: Start coordinate of the allocated box.
    allocated_shape: Shape of the allocated box.

  Returns:
    The remaining regions after subtracting the allocated box. Each axis is cut
    once, in x, y, z order, so the pieces do not overlap.

  Raises:
    ValueError: If the allocated box rank does not match the region or falls
      outside the region bounds.

  Example:
    Carving a (4, 4, 8) box out of the origin of a (16, 16, 16) region yields
    three non-overlapping remainders, one per axis::

        _split_coord_region(
            CoordRegion((0, 0, 0), (16, 16, 16)), (0, 0, 0), (4, 4, 8)
        )
        # -> (CoordRegion((4, 0, 0), (12, 16, 16)),   # rest of x
        #     CoordRegion((0, 4, 0), (4, 12, 16)),     # rest of y within x slab
        #     CoordRegion((0, 0, 8), (4, 4, 8)))       # rest of z within x,y
        slab
  """
  if len(region.shape) != len(allocated_shape) or len(region.shape) != len(
      allocated_start
  ):
    raise ValueError(
        f"Coord region rank does not match allocated box: region={region.shape}"
        f" start={allocated_start} allocated={allocated_shape}."
    )
  region_end = tuple(
      region.start[dim] + region.shape[dim] for dim in range(len(region.shape))
  )
  allocated_end = tuple(
      allocated_start[dim] + allocated_shape[dim]
      for dim in range(len(region.shape))
  )
  if any(
      allocated_start[dim] < region.start[dim]
      or allocated_end[dim] > region_end[dim]
      for dim in range(len(region.shape))
  ):
    raise ValueError(
        "Allocated box does not fit within coord region: "
        f"region_start={region.start} region_shape={region.shape} "
        f"allocated_start={allocated_start} allocated_shape={allocated_shape}."
    )

  # Guillotine cut: peel off remainders one axis at a time. For each axis we
  # emit the slab "before" and the slab "after" the allocated box on that axis.
  # To keep the slabs non-overlapping, the earlier axes are clamped to the
  # allocated box's own extent (so this axis's slab only covers the part of
  # space not already claimed by an earlier axis's slab).
  remaining_regions = []
  num_dims = len(region.shape)
  for dim in range(num_dims):
    before_dim = allocated_start[dim] - region.start[dim]  # gap below the box
    after_dim = region_end[dim] - allocated_end[dim]  # gap above the box

    if before_dim > 0:
      start = list(region.start)
      shape = list(region.shape)
      for earlier_dim in range(dim):  # clamp earlier axes to the box's span
        start[earlier_dim] = allocated_start[earlier_dim]
        shape[earlier_dim] = allocated_shape[earlier_dim]
      shape[dim] = before_dim
      remaining_regions.append(CoordRegion(tuple(start), tuple(shape)))

    if after_dim > 0:
      start = list(region.start)
      shape = list(region.shape)
      for earlier_dim in range(dim):  # clamp earlier axes to the box's span
        start[earlier_dim] = allocated_start[earlier_dim]
        shape[earlier_dim] = allocated_shape[earlier_dim]
      start[dim] = allocated_end[dim]  # this slab starts just past the box
      shape[dim] = after_dim
      remaining_regions.append(CoordRegion(tuple(start), tuple(shape)))
  return tuple(remaining_regions)


def _region_contains_box(
    region: CoordRegion,
    start: tuple[int, ...],
    shape: tuple[int, ...],
) -> bool:
  """Returns whether a candidate box lies fully within a coord region.

  Args:
    region: The target bounding region.
    start: Origin coordinates of the candidate box.
    shape: Outer dimensions of the candidate box.

  Returns:
    True if the box is completely enclosed in the region, otherwise False.
  """
  return all(
      region.start[dim] <= start[dim]
      and start[dim] + shape[dim] <= region.start[dim] + region.shape[dim]
      for dim in range(len(region.shape))
  )


def _build_candidate_coords(
    coord_topology: CoordTopology,
    start: tuple[int, ...],
    shape: tuple[int, ...],
) -> list[tuple[int, ...]] | None:
  """Builds the coord list for one candidate box if the full box exists.

  Args:
    coord_topology: The coordinate topology containing device details.
    start: Origin coordinates of the candidate box.
    shape: Outer dimensions of the candidate box.

  Returns:
    A list of coordinate tuples spanning the box, or None if any coordinate in
    the box is not present in the topology.
  """
  candidate_coords = []
  for offset in np.ndindex(shape):
    candidate_coord = tuple(
        start[dim] + offset[dim] for dim in range(coord_topology.num_dims)
    )
    if candidate_coord not in coord_topology.coord_to_device:
      return None
    candidate_coords.append(candidate_coord)
  return candidate_coords


def _coord_box_score(
    start: tuple[int, ...],
    shape: tuple[int, ...],
) -> tuple[Any, ...]:
  """Builds a lexicographic sort key for candidate coord boxes.

  The returned tuple is ordered so Python tuple comparison implements the
  desired ranking policy directly:

  1. Prefer boxes with a smaller maximum dimension.
  2. Prefer more compact overall shapes.
  3. As a stable tiebreaker, prefer the origin-most box, filling along x before
     y before z. The ``reversed(start)`` key makes a step along x cheaper than a
     step along y, and y cheaper than z.

  Args:
    start: Candidate box origin.
    shape: Candidate box shape.

  Returns:
    A tuple sort key suitable for lexicographic comparison. Lower sorts better.

  Example:
    For equal shapes, advancing along x is cheaper than y, which is cheaper than
    z, so ``score((0,0,0),s) < score((2,0,0),s) < score((0,1,0),s)``.
  """
  return (
      max(shape),  # 1. smaller longest-edge first (more cubical)
      tuple(sorted(shape, reverse=True)),  # 2. then the most compact dims
      tuple(-dim for dim in shape),  # 3. then bigger early axes (favors wide x)
      # 4. reversed start = (z, y, x): minimize z, then y, then x, so successive
      #    boxes fill the x axis first, then y, then z.
      tuple(reversed(start)),
  )


def _compact_coord_box_score(
    region: CoordRegion,
    start: tuple[int, ...],
    shape: tuple[int, ...],
) -> tuple[Any, ...]:
  """Ranks compact allocations by how cleanly they preserve the remainder.

  Compact mode should prefer allocations that keep the remaining free space as
  simple as possible: a single leftover slab is better than several fragmented
  remainders, and a tighter leftover slab is better than a stretched one.

  Args:
    region: Remaining coord region the box is carved from.
    start: Candidate box origin.
    shape: Candidate box shape.

  Returns:
    A lexicographic sort key. Lower sorts better.
  """
  remainder_regions = _split_coord_region(region, start, shape)
  return (
      len(remainder_regions),
      _coord_box_score(start, shape),
      tuple(
          sorted(
              _coord_box_score(remainder.start, remainder.shape)
              for remainder in remainder_regions
          )
      ),
  )


def _allocation_box_score(
    region: CoordRegion,
    start: tuple[int, ...],
    shape: tuple[int, ...],
    allocation_policy: str,
) -> tuple[Any, ...]:
  """Returns the candidate-box score for the requested allocation policy."""
  if allocation_policy == _COMPACT_ALLOCATION_POLICY:
    return _compact_coord_box_score(region, start, shape)
  return _coord_box_score(start, shape)


def _order_region_candidates(
    candidate_regions: Sequence[
        tuple[
            CoordRegion,
            tuple[int, ...],
            tuple[int, ...],
            list[tuple[int, ...]],
        ]
    ],
    allocation_policy: str,
) -> list[
    tuple[CoordRegion, tuple[int, ...], tuple[int, ...], list[tuple[int, ...]]]
]:
  """Orders realized candidate boxes according to the requested policy.

  Args:
    candidate_regions: Candidate remaining regions paired with the best box each
      region can realize for the current request.
    allocation_policy: ``COMPACT`` or ``PERFORMANCE``.

  Returns:
    Candidate boxes ordered according to the requested policy.
  """
  # item = (region, start, shape, coords). COMPACT still packs into the
  # tightest remaining region first, but once a region is chosen it ranks the
  # realized box by how simply it preserves the remainder. PERFORMANCE keeps the
  # current box-shape-first behavior.
  if allocation_policy == _COMPACT_ALLOCATION_POLICY:
    return sorted(
        candidate_regions,
        key=lambda item: (
            _coord_box_score(item[0].start, item[0].shape),
            _allocation_box_score(item[0], item[1], item[2], allocation_policy),
        ),
    )
  return sorted(
      candidate_regions,
      key=lambda item: (
          _allocation_box_score(item[0], item[1], item[2], allocation_policy),
          _coord_box_score(item[0].start, item[0].shape),
      ),
  )


def _find_best_candidate_box(
    coord_topology: CoordTopology,
    candidate_shapes: Sequence[tuple[int, ...]],
    *,
    allocation_policy: str = _COMPACT_ALLOCATION_POLICY,
    region: CoordRegion | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], list[tuple[int, ...]]] | None:
  """Finds the best valid candidate box, optionally constrained to a region.

  This is the shared internal scan used by both region-aware allocation and
  whole-topology fallback allocation. Unlike `find_best_candidate_coords()`,
  it returns the full winning box metadata so callers can both assign devices
  and update remaining-region state.

  Args:
    coord_topology: Normalized coord metadata for the candidate device pool.
    candidate_shapes: Exact box shapes to consider.
    allocation_policy: Ranking policy for legal candidate boxes.
    region: Optional remaining coord region that candidate boxes must fit
      inside. When omitted, the scan considers the whole topology.

  Returns:
    ``(start, shape, coords)`` for the best-ranked valid box, or ``None`` when
    no candidate fits.
  """
  best_candidate = None
  best_score = None
  scoring_region = region or _full_coord_region(coord_topology)

  for shape in candidate_shapes:
    for start in sorted(coord_topology.coord_to_device):
      if region is not None and not _region_contains_box(region, start, shape):
        continue
      candidate_coords = _build_candidate_coords(coord_topology, start, shape)
      if candidate_coords is None:
        continue
      if not candidate_uses_whole_chips(coord_topology, candidate_coords):
        continue
      score = _allocation_box_score(
          scoring_region, start, shape, allocation_policy
      )
      if best_score is None or score < best_score:
        best_score = score
        best_candidate = (start, shape, candidate_coords)

  return best_candidate


def find_best_candidate_coords(
    coord_topology: CoordTopology,
    required_devices: int,
    candidate_shapes: Sequence[tuple[int, ...]] | None = None,
    *,
    allocation_policy: str = _COMPACT_ALLOCATION_POLICY,
) -> list[tuple[int, ...]] | None:
  """Returns only the coord list for the best candidate box.

  Args:
    coord_topology: Normalized coord metadata for the candidate device pool.
    required_devices: Number of devices needed for one mesh.
    candidate_shapes: Optional exact physical shapes to scan instead of
      enumerating every factorization of `required_devices`.
    allocation_policy: Ranking policy for legal candidate boxes.

  Returns:
    The coord list for the best-ranked candidate box, or ``None`` when no
    valid box exists.

  Notes:
    This is a thin convenience wrapper over `_find_best_candidate_box()` for
    callers that only need the selected coordinates. It intentionally discards
    the winning box start and shape, which the region-aware allocator still
    needs in order to split remaining regions.
  """
  shapes = candidate_shapes
  if shapes is None:
    shapes = _enumerate_box_shapes(
        required_devices,
        coord_topology.max_shape,
    )
  best_candidate = _find_best_candidate_box(
      coord_topology,
      shapes,
      allocation_policy=allocation_policy,
  )
  if best_candidate is None:
    return None
  return list(best_candidate[2])


def _allocate_devices_by_coords(
    devices: Sequence[Any],
    required_devices: int,
    coord_regions: Sequence[CoordRegion] | None = None,
    allocation_policy: str = _COMPACT_ALLOCATION_POLICY,
) -> tuple[list[Any] | None, tuple[CoordRegion, ...] | None]:
  """Allocates a contiguous physical box of devices when coords exist.

  Args:
    devices: Candidate devices to allocate from.
    required_devices: Number of devices needed for one mesh.
    coord_regions: Optional remaining-region partition to respect during
      incremental allocations.
    allocation_policy: ``COMPACT`` prefers the smallest fitting remaining
      region; ``PERFORMANCE`` prefers the most cubical supported extracted
      shape.

  Returns:
    A tuple of `(assigned_devices, next_coord_regions)`. `assigned_devices` is
    the best contiguous physical box, or None if the devices do not expose
    usable coordinates. `next_coord_regions` preserves a guillotine-style
    partition when allocation consumed one tracked region from its origin.

  Notes:
    This helper runs in the following stages:

    1. Build normalized coord metadata with `get_coord_topology()`.
    2. Derive preferred physical shapes for the device family.
    3. First try the tracked remaining coord regions, which preserves the
      guillotine-style region partition used across incremental allocations.
    4. If no tracked region can realize a valid box, fall back to a
      whole-topology scan with `find_best_candidate_coords()`. This exists
      because the tracked region partition is conservative bookkeeping: it is
      useful for incremental allocation, but it does not represent every
      contiguous box that may still exist in the remaining device pool.
  """
  coord_topology = get_coord_topology(devices)
  if coord_topology is None:
    return None, None

  allocation_policy = _normalize_allocation_policy(allocation_policy)
  regions = (
      (_full_coord_region(coord_topology),)
      if coord_regions is None
      else tuple(coord_regions)
  )
  candidate_regions = []
  for region in regions:
    candidate_shapes = _supported_coord_box_shapes(
        devices,
        coord_topology,
        required_devices,
        allocation_policy=allocation_policy,
        available_coord_shape=region.shape,
    )
    if not candidate_shapes:
      continue
    best_region_candidate = _find_best_candidate_box(
        coord_topology,
        candidate_shapes,
        allocation_policy=allocation_policy,
        region=region,
    )
    if best_region_candidate is None:
      continue
    start, shape, coords = best_region_candidate
    candidate_regions.append((region, start, shape, coords))

  candidate_regions = _order_region_candidates(
      candidate_regions, allocation_policy
  )
  if candidate_regions:
    region, candidate_start, candidate_shape, candidate_coords = (
        candidate_regions[0]
    )
    selected_coords = set(candidate_coords)
    assigned_devices = [
        device
        for device in devices
        if device_mesh_coords(device) in selected_coords
    ]
    next_coord_regions_list = []
    for existing_region in regions:
      if existing_region == region:
        next_coord_regions_list.extend(
            _split_coord_region(
                existing_region, candidate_start, candidate_shape
            )
        )
      else:
        next_coord_regions_list.append(existing_region)
    next_coord_regions = tuple(next_coord_regions_list)
    return assigned_devices, next_coord_regions

  # This fallback runs only after every tracked remaining region failed to
  # realize a valid box for this request. That can happen because the
  # guillotine-style region bookkeeping is conservative: the remaining devices
  # may still contain a contiguous supported box that spans the boundaries of
  # the tracked regions even though no single tracked region can represent it.
  candidate_shapes = _supported_coord_box_shapes(
      devices,
      coord_topology,
      required_devices,
      allocation_policy=allocation_policy,
  )
  best_candidate_coords = find_best_candidate_coords(
      coord_topology,
      required_devices,
      candidate_shapes=candidate_shapes,
      allocation_policy=allocation_policy,
  )
  if best_candidate_coords is None:
    logging.warning(
      "Coord allocation could not construct a valid box: "
      "required_devices=%d allocation_policy=%s topology_shape=%s "
      "remaining_regions=%s supported_shapes=%s device_sample=%s.",
      required_devices,
      allocation_policy,
      coord_topology.max_shape,
      [{"start": region.start, "shape": region.shape} for region in regions],
      candidate_shapes,
      summarize_devices_for_logging(devices, debug=True, limit=8),
    )
    return None, tuple(regions)

  selected_coords = set(best_candidate_coords)
  return [
      device
      for device in devices
      if device_mesh_coords(device) in selected_coords
  ], _create_coord_regions([
      device
      for device in devices
      if device_mesh_coords(device) not in selected_coords
  ])


def _create_device_allocation_state(
    devices: Sequence[Any] | None = None,
    *,
    allocation_policy: str = _COMPACT_ALLOCATION_POLICY,
    log_summary: bool = True,
) -> DeviceAllocationState:
  """Builds reusable allocator state for one or more mesh allocations.

  This is intentionally private because callers should not need to understand
  the allocator internals to request one mesh. The public entry point is
  `allocate_devices()`, which accepts either raw `devices` for one-shot use or
  an existing `allocation_state` for incremental use.

  Args:
    devices: Optional explicit device pool. When omitted, uses
      ``jax.devices()``.
    allocation_policy: Allocation policy carried forward for later incremental
      allocations.
    log_summary: Whether to emit debug summaries for the initial pool.

  Returns:
    A state object containing the remaining device pool plus cached host and
    slice capacity metadata used by later allocation calls.
  """
  allocation_policy = _normalize_allocation_policy(allocation_policy)
  all_devices = tuple(
      sorted(
          jax.devices() if devices is None else devices,
          key=allocation_device_sort_key,
      )
  )
  if log_summary:
    logging.info(
        "Mesh allocator device sample: %s",
        summarize_devices_for_logging(all_devices, debug=True, limit=16),
    )
    logging.info(
        "Mesh allocator derived host groups: %s",
        summarize_host_groups_for_logging(all_devices),
    )
  slice_groups = group_devices_by_slice(all_devices)
  remaining_coord_regions_by_slice = _create_coord_regions_by_slice(all_devices)
  if log_summary:
    logging.info(
        "Mesh allocator derived coord regions: %s",
        summarize_coord_regions_for_logging(remaining_coord_regions_by_slice),
    )
  full_devices_per_slice = None
  if slice_groups is not None:
    full_devices_per_slice = {
        device_slice_id(slice_devices[0]): len(slice_devices)
        for slice_devices in slice_groups
        if slice_devices
    }
  return DeviceAllocationState(
      remaining_devices=all_devices,
      total_device_count=len(all_devices),
      allocation_policy=allocation_policy,
      remaining_coord_regions_by_slice=remaining_coord_regions_by_slice,
      full_devices_per_slice=full_devices_per_slice,
  )


def _allocate_devices_from_pool(
    required_devices: int,
    remaining_devices: list[Any],
    mesh_name: str,
    coord_regions: Sequence[CoordRegion] | None = None,
    allocation_policy: str = _COMPACT_ALLOCATION_POLICY,
) -> tuple[list[Any], list[Any], tuple[CoordRegion, ...] | None]:
  """Allocates one mesh from a concrete device pool without slice policy.

  This helper contains the pool-local allocation strategy used after any
  slice-level decision has already been made.

  Coord-box allocation is mandatory here. If the remaining devices cannot form
  a valid coord-based box for the request, allocation fails rather than falling
  back to slicing the flat device list, which would ignore physical topology.

  Args:
    required_devices: Number of devices requested.
    remaining_devices: Current flat device pool.
    mesh_name: Name used for diagnostics.
    coord_regions: Optional remaining-region partition for coord allocation.
    allocation_policy: Coord-allocation policy to apply.

  Returns:
    A tuple of assigned devices, the remaining flat pool, and the updated
    coord-region partition.
  """
  if required_devices > len(remaining_devices):
    raise ValueError(
        f"Mesh allocation requires {required_devices} devices for {mesh_name}, "
        f"but only {len(remaining_devices)} remain available."
    )

  assigned_devices, next_coord_regions = _allocate_devices_by_coords(
      remaining_devices,
      required_devices,
      coord_regions,
      allocation_policy,
  )
  if assigned_devices is None:
    remaining_region_summary = (
      None
      if coord_regions is None
      else [{"start": region.start, "shape": region.shape} for region in coord_regions]
    )
    raise ValueError(
        f"Mesh allocation requires {required_devices} devices for {mesh_name}, "
        "but coord-based allocation could not construct a valid box from the "
        f"remaining devices (allocation_policy={allocation_policy}, "
      f"remaining_device_count={len(remaining_devices)}, "
      f"remaining_regions={remaining_region_summary}, "
      f"device_sample={summarize_devices_for_logging(remaining_devices, debug=True, limit=8)})."
    )

  remaining_devices = _remove_devices_by_identity(
      remaining_devices,
      assigned_devices,
  )
  return assigned_devices, remaining_devices, next_coord_regions


@overload
def allocate_devices(
    required_devices: int,
    devices: Sequence[Any] | None = None,
    *,
    mesh_name: str = "allocated_mesh",
    allocation_state: DeviceAllocationState | None = None,
    allocation_policy: str | None = None,
    return_state: Literal[False] = False,
) -> list[Any]:
  ...


@overload
def allocate_devices(
    required_devices: int,
    devices: Sequence[Any] | None = None,
    *,
    mesh_name: str = "allocated_mesh",
    allocation_state: DeviceAllocationState | None = None,
    allocation_policy: str | None = None,
    return_state: Literal[True],
) -> tuple[list[Any], DeviceAllocationState]:
  ...


@overload
def allocate_devices(
    required_devices: int,
    devices: Sequence[Any] | None = None,
    *,
    mesh_name: str = "allocated_mesh",
    allocation_state: DeviceAllocationState | None = None,
    allocation_policy: str | None = None,
    return_state: bool = False,
) -> list[Any] | tuple[list[Any], DeviceAllocationState]:
  ...


def allocate_devices(
    required_devices: int,
    devices: Sequence[Any] | None = None,
    *,
    mesh_name: str = "allocated_mesh",
    allocation_state: DeviceAllocationState | None = None,
    allocation_policy: str | None = None,
    return_state: bool = False,
) -> Any:
  """Allocates devices for a single mesh request.

  This is the lowest-level public allocation API. It handles exactly one mesh
  request and applies the allocator policy in priority order:

  1. Reuse or create allocation state for the current remaining device pool.
  2. When one slice group remains, allocate directly from that slice.
  3. When multiple slice groups remain, first try satisfying the request
     within one slice.
  4. If no single slice worked, a request may span slices only by consuming
     whole remaining slices.

  There are two intended calling modes:

  1. One-shot allocation: pass `devices=` and receive a single allocation.
  2. Incremental allocation: pass `allocation_state=` and, when
     `return_state=True`, receive the updated remaining pool for the next call.

  `allocate_named_mesh_device_slices()` is implemented as a thin loop around
  this function.

  Args:
    required_devices: Number of devices to allocate for this mesh.
    devices: Raw device pool for one-shot use. Mutually exclusive with
      `allocation_state`.
    mesh_name: Name used only for diagnostics and error messages.
    allocation_state: Existing state for incremental allocation.
    allocation_policy: Optional allocation policy for one-shot use. When an
      existing `allocation_state` is provided, any explicit policy must match
      the policy stored in that state.
    return_state: Whether to return the updated allocation state alongside the
      assigned devices.

  Returns:
    Either the assigned device list, or `(assigned_devices, next_state)` when
    `return_state=True`.

  Raises:
    ValueError: If both `devices` and `allocation_state` are provided, or if
      the request cannot be satisfied from the remaining device pool.

  Example:
    One-shot, single mesh::

        actor_devices = allocate_devices(8, mesh_name="actor")

    Incremental, two meshes carved from one pool without overlap::

        actor, state = allocate_devices(8, mesh_name="actor", return_state=True)
        rollout, state = allocate_devices(
            4, mesh_name="rollout", allocation_state=state, return_state=True)
  """
  if devices is not None and allocation_state is not None:
    raise ValueError(
        "Pass either devices or allocation_state to allocate_devices, not both."
    )

  owns_state = allocation_state is None
  if allocation_state is None:
    state = _create_device_allocation_state(
        devices,
        allocation_policy=_normalize_allocation_policy(allocation_policy),
    )
  else:
    state = allocation_state
    if allocation_policy is not None:
      normalized_policy = _normalize_allocation_policy(allocation_policy)
      if normalized_policy != state.allocation_policy:
        raise ValueError(
            "allocation_policy must match allocation_state.allocation_policy, "
            f"got {normalized_policy!r} and {state.allocation_policy!r}."
        )
  remaining_devices = list(state.remaining_devices)
  remaining_coord_regions_by_slice = (
      dict(state.remaining_coord_regions_by_slice)
      if state.remaining_coord_regions_by_slice is not None
      else None
  )
  assigned_devices = None
  allocation_error_prefix = (
      f"Mesh allocation requires {required_devices} devices for {mesh_name}, "
  )

  # First choice: satisfy the whole request from a single slice (best locality).
  # Only spill across slices if no single slice can hold the request.
  slice_groups = group_devices_by_slice(remaining_devices)
  if assigned_devices is None and slice_groups:
    for slice_devices in slice_groups:
      if len(slice_devices) < required_devices:
        continue
      slice_state = _create_device_allocation_state(
          slice_devices,
          log_summary=False,
      )
      slice_id = device_slice_id(slice_devices[0])
      slice_coord_regions = None
      if remaining_coord_regions_by_slice is not None:
        slice_coord_regions = remaining_coord_regions_by_slice.get(slice_id)
      assigned_devices, _, next_slice_coord_regions = (
          _allocate_devices_from_pool(
              required_devices,
              list(slice_state.remaining_devices),
              mesh_name,
              coord_regions=slice_coord_regions,
              allocation_policy=state.allocation_policy,
          )
      )
      remaining_devices = _remove_devices_by_identity(
          remaining_devices,
          assigned_devices,
      )
      if remaining_coord_regions_by_slice is not None:
        remaining_coord_regions_by_slice[slice_id] = (
            next_slice_coord_regions or ()
        )
      break

    # If no single slice is large enough, a cross-slice mesh must consume
    # whole slices in order. This avoids partial-slice allocation and keeps
    # cross-slice policy simple.
    if (
        assigned_devices is None
        and len(slice_groups) > 1
        and len(remaining_devices) >= required_devices
    ):
      assigned_devices = []
      assigned_slice_groups = []
      assigned_device_count = 0
      for slice_devices in slice_groups:
        if assigned_device_count >= required_devices:
          break
        slice_id = device_slice_id(slice_devices[0])
        # Only join slices that are still whole; a slice already partially
        # consumed by an earlier allocation cannot be used for a
        # cross-slice mesh.
        if state.full_devices_per_slice is not None and len(
            slice_devices
        ) != state.full_devices_per_slice.get(slice_id):
          continue
        assigned_slice_groups.append(slice_devices)
        assigned_devices.extend(slice_devices)
        assigned_device_count += len(slice_devices)

      if assigned_device_count == required_devices:
        for slice_devices in assigned_slice_groups:
          remaining_devices = _remove_devices_by_identity(
              remaining_devices,
              slice_devices,
          )
          if remaining_coord_regions_by_slice is not None:
            remaining_coord_regions_by_slice.pop(
                device_slice_id(slice_devices[0]), None
            )
      else:
        raise ValueError(
            allocation_error_prefix
            + "but cross-slice allocation only supports whole slices."
        )

  if assigned_devices is None:
    raise ValueError(
        allocation_error_prefix
        + f"but only {len(remaining_devices)} remain available."
    )

  next_state = dataclasses.replace(
      state,
      remaining_devices=tuple(remaining_devices),
      remaining_coord_regions_by_slice=remaining_coord_regions_by_slice,
      used_device_count=state.used_device_count + len(assigned_devices),
  )
  logging.info(
      "Allocated devices for %s: %s",
      mesh_name,
      summarize_devices_for_logging(assigned_devices),
  )
  logging.info(
      "Remaining coord regions after %s: %s",
      mesh_name,
      summarize_coord_regions_for_logging(remaining_coord_regions_by_slice),
  )

  if owns_state and not return_state:
    unused_device_count = (
        next_state.total_device_count - next_state.used_device_count
    )
    if unused_device_count > 0:
      logging.warning(
          "Mesh allocation used %d of %d devices; %d devices remain unused.",
          next_state.used_device_count,
          next_state.total_device_count,
          unused_device_count,
      )

  if return_state:
    return assigned_devices, next_state
  return assigned_devices


def _remove_devices_by_identity(
    devices: Sequence[Any],
    assigned_devices: Sequence[Any],
) -> list[Any]:
  """Removes assigned devices from a pool using object identity.

  Identity-based removal avoids ambiguity when test doubles or device objects
  compare equal by value but still represent distinct runtime objects.

  Args:
    devices: The pool of candidate devices.
    assigned_devices: Devices to remove.

  Returns:
    A list of remaining devices with assigned devices removed.
  """
  assigned_device_ids = {id(device) for device in assigned_devices}
  return [device for device in devices if id(device) not in assigned_device_ids]


def allocate_named_mesh_device_slices(
    mesh_requirements: Sequence[MeshRequirement],
    devices: Sequence[Any] | None = None,
    *,
    allocation_policy: str = _COMPACT_ALLOCATION_POLICY,
) -> dict[str, list[Any]]:
  """Allocates device subsets for named meshes.

  This is a convenience wrapper over `allocate_devices()` for callers that want
  several named allocations from one shared device pool.

  The function builds one `DeviceAllocationState`, then calls
  `allocate_devices()` once per `(mesh_name, required_devices)` pair. That
  keeps the single-mesh allocation policy centralized in one public API instead
  of duplicating decision logic here.

  Args:
    mesh_requirements: Sequence of (mesh_name, required_devices) pairs. For
      example, [("actor", 8), ("rollout", 4)]. The mesh_name is only used for
      logging and as the key in the returned dictionary.
    devices: Optional explicit device list. When omitted, this uses
      jax.devices().
    allocation_policy: Allocation policy shared by all requested meshes in this
      pass. ``COMPACT`` packs into the smallest fitting remaining region.
      ``PERFORMANCE`` prefers more cubical extracted shapes.

  Returns:
    A dictionary mapping each mesh name to the list of devices assigned to it.

  Raises:
    ValueError: If a requested mesh cannot be assigned enough devices or if a
      host-based allocation would split hosts illegally.
  """
  state = _create_device_allocation_state(
      devices,
      allocation_policy=allocation_policy,
  )
  allocations = {}

  for mesh_name, required_devices in mesh_requirements:
    assigned_devices, state = allocate_devices(
        required_devices,
        mesh_name=mesh_name,
        allocation_state=state,
        return_state=True,
    )
    allocations[mesh_name] = assigned_devices

  unused_device_count = state.total_device_count - state.used_device_count
  if unused_device_count > 0:
    logging.warning(
        "Mesh allocation used %d of %d devices; %d devices remain unused.",
        state.used_device_count,
        state.total_device_count,
        unused_device_count,
    )
  logging.info(
      "Mesh device allocation: %s",
      {
          mesh_name: len(assigned_devices)
          for mesh_name, assigned_devices in allocations.items()
      },
  )
  return allocations


def _build_2d_chip_hamiltonian_cycle(
    n0: int,
    n1: int,
) -> list[tuple[int, int]]:
  """Returns a 1-hop closed cycle on an n0 x n1 chip grid.

  The cycle visits every ``(r0, r1)`` with ``0 <= r0 < n0`` and
  ``0 <= r1 < n1`` once, and every step, including the one from the last
  position back to the first, moves one position along one axis. For an even
  ``n0`` it runs along row 0, snakes through columns ``1..n1-1`` of the inner
  rows, comes back along the last row and returns up column 0. For an odd
  ``n0`` and an even ``n1`` it is the transpose of the ``n1 x n0`` cycle. A
  grid of one or two chips is a trivial cycle.

  Args:
    n0: Number of rows, at least 1.
    n1: Number of columns, at least 1.

  Returns:
    The ``(r0, r1)`` positions in cycle order, starting at ``(0, 0)``.

  Raises:
    ValueError: If a side is below 1, or the grid has no such cycle without
      torus wrap-around links: both sides odd (other than 1x1), or a line of
      more than two chips.

  Example:
    ``_build_2d_chip_hamiltonian_cycle(2, 2)`` returns
    ``[(0, 0), (0, 1), (1, 1), (1, 0)]``.
  """
  if n0 < 1 or n1 < 1:
    raise ValueError(f"Chip grid sides must be at least 1, got {n0}x{n1}.")
  if (n0, n1) == (1, 1):
    return [(0, 0)]
  if (n0, n1) == (1, 2):
    return [(0, 0), (0, 1)]
  if (n0, n1) == (2, 1):
    return [(0, 0), (1, 0)]
  if min(n0, n1) == 1:
    raise ValueError(
        f"A {n0}x{n1} line of chips has no closed 1-hop cycle: its ends are"
        f" {max(n0, n1) - 1} hops apart without torus wrap-around."
    )
  if n0 % 2 == 1 and n1 % 2 == 1:
    raise ValueError(
        f"A {n0}x{n1} chip grid has no closed 1-hop cycle: both sides are odd."
    )
  if n0 % 2 == 1:
    return [(r, c) for c, r in _build_2d_chip_hamiltonian_cycle(n1, n0)]

  cycle = [(0, c) for c in range(n1)]
  for r in range(1, n0 - 1):
    if r % 2 == 1:
      cycle.extend((r, c) for c in range(n1 - 1, 0, -1))
    else:
      cycle.extend((r, c) for c in range(1, n1))
  cycle.extend((n0 - 1, c) for c in range(n1 - 1, -1, -1))
  cycle.extend((r, 0) for r in range(n0 - 2, 0, -1))
  return cycle


def _chip_face_grid(
    chip_shape: Sequence[int], chip_origin: Sequence[int]
) -> list[list[tuple[int, ...]]]:
  """Lays out a chip box on one face of the chip grid in rows and columns.

  Rows run along the higher face axis and columns along the lower one, so the
  positions of ``_build_2d_chip_hamiltonian_cycle(len(grid), len(grid[0]))``
  index the grid.

  Args:
    chip_shape: Shape of the chip box, one size per chip axis.
    chip_origin: Chip coords of the box's lowest corner.

  Returns:
    The chip coords ``grid[r0][r1]`` at row ``r0`` and column ``r1``.

  Raises:
    ValueError: If the box spans three chip axes.
  """
  active_axes = [axis for axis, size in enumerate(chip_shape) if size > 1]
  if len(active_axes) > 2:
    raise ValueError(
        "ICI ring ordering needs the chips on one 2D face, but they span a 3D"
        f" chip box of shape {chip_shape}."
    )
  # Columns run along the lower face axis, rows along the higher one.
  column_axis = active_axes[0] if active_axes else None
  row_axis = active_axes[1] if len(active_axes) == 2 else None
  n0 = chip_shape[row_axis] if row_axis is not None else 1
  n1 = chip_shape[column_axis] if column_axis is not None else 1

  def chip_key(r0: int, r1: int) -> tuple[int, ...]:
    key = list(chip_origin)
    if row_axis is not None:
      key[row_axis] += r0
    if column_axis is not None:
      key[column_axis] += r1
    return tuple(key)

  return [[chip_key(r0, r1) for r1 in range(n1)] for r0 in range(n0)]


def order_devices_ici_ring(devices: Sequence[Any]) -> list[Any]:
  """Orders a dense 2D chip pool along a 1-hop ICI ring.

  The chips must fill a whole rectangle on one face of the chip grid (x-y, x-z
  or y-z; one chip or a line of two also works), and every chip must hold the
  same number of devices (cores). The chips are walked along
  `_build_2d_chip_hamiltonian_cycle`, whose steps are all one hop and which
  closes back on the first chip, so a ring collective over the result only
  uses neighboring ICI links. Rows run along the higher face axis and columns
  along the lower one, so the ring leaves the first chip along the lower axis,
  like jax's built-in ring for a 2x2 tray. The cores of a chip stay adjacent,
  in reverse order on every other chip, which alternates the core that links
  to the next chip around the even-length cycle.

  The whole pool is ordered. A larger ring is never cut down to a prefix,
  which would be an open path.

  Args:
    devices: The devices to order, e.g. one ring group of a host's rollout
      devices.

  Returns:
    The same device objects in ring order.

  Raises:
    ValueError: If the devices expose no consistent coords, span a 3D chip box,
      leave holes in their chip rectangle, hold different numbers of cores per
      chip, or form a chip grid without a closed 1-hop cycle (both sides odd,
      or a line of more than two chips).

  Example:
    On a 2x2 face of single-core chips with ids ``0 1`` (y=0) and ``2 3``
    (y=1), the ring is ids ``[0, 1, 3, 2]``.
  """
  coord_topology = get_coord_topology(devices)
  if coord_topology is None:
    raise ValueError(
        "ICI ring ordering needs devices with distinct coords of one rank, got"
        f" {summarize_devices_for_logging(list(devices), debug=True, limit=8)}."
    )
  chip_rank = coord_topology.num_dims - (
      1 if coord_topology.has_core_on_chip_dimension else 0
  )
  chip_shape = coord_topology.max_shape[:chip_rank]
  grid = _chip_face_grid(chip_shape, coord_topology.min_coords[:chip_rank])
  n0, n1 = len(grid), len(grid[0])
  missing_chips = [
      chip
      for row in grid
      for chip in row
      if chip not in coord_topology.chip_coord_to_coords
  ]
  if missing_chips:
    raise ValueError(
        f"ICI ring ordering needs every chip of the {chip_shape} chip box,"
        f" but chips {missing_chips} are missing."
    )
  core_counts = {
      len(chip_coords)
      for chip_coords in coord_topology.chip_coord_to_coords.values()
  }
  if len(core_counts) != 1:
    raise ValueError(
        "ICI ring ordering needs the same number of cores on every chip, got"
        f" {sorted(core_counts)}."
    )
  cores_per_chip = core_counts.pop()
  if len(devices) != n0 * n1 * cores_per_chip:
    raise ValueError(
        f"ICI ring ordering expected {n0 * n1 * cores_per_chip} devices on a"
        f" {n0}x{n1} chip face with {cores_per_chip} cores per chip, got"
        f" {len(devices)}."
    )
  try:
    cycle = _build_2d_chip_hamiltonian_cycle(n0, n1)
  except ValueError as e:
    raise ValueError(
        f"Cannot order the devices of the {chip_shape} chip box along a closed"
        f" ICI ring: {e}"
    ) from e

  ordered_devices = []
  for index, (r0, r1) in enumerate(cycle):
    chip_coords = coord_topology.chip_coord_to_coords[grid[r0][r1]]
    if cores_per_chip > 1 and index % 2 == 1:
      chip_coords = tuple(reversed(chip_coords))
    ordered_devices.extend(
        coord_topology.coord_to_device[coords] for coords in chip_coords
    )
  return ordered_devices


def _chips_form_closed_ring(
    coord_topology: CoordTopology,
    device_coords: Sequence[tuple[int, ...]],
) -> bool:
  """Returns whether ordered devices walk a closed 1-hop cycle of chips.

  Args:
    coord_topology: Topology of a device pool that holds the devices.
    device_coords: Normalized coords of the devices, in order.

  Returns:
    True if the cores of each chip are adjacent and every step between
    consecutive chips, including the last chip back to the first, is one hop.
  """
  chips = []
  for coords in device_coords:
    chip = coords[:-1] if coord_topology.has_core_on_chip_dimension else coords
    if not chips or chips[-1] != chip:
      chips.append(chip)
  if len(set(chips)) != len(chips):
    return False
  if len(chips) == 1:
    return True
  return all(
      sum(abs(a - b) for a, b in zip(chip, chips[(index + 1) % len(chips)]))
      == 1
      for index, chip in enumerate(chips)
  )


def _mesh_rows_are_ici_rings(device_grid: np.ndarray) -> bool | None:
  """Returns whether each row along the last axis of a device grid is a ring.

  A row qualifies when it walks a closed 1-hop cycle of chips with the cores of
  each chip adjacent, and holds whole chips whenever its size is a multiple of
  the cores per chip.

  Args:
    device_grid: Devices in the mesh layout, e.g. ``mesh.devices``.

  Returns:
    Whether every row qualifies, or None when the devices expose no coord
    topology to check (e.g. CPU devices).
  """
  flat_devices = list(device_grid.flat)
  coord_topology = get_coord_topology(flat_devices)
  if coord_topology is None:
    return None
  row_size = device_grid.shape[-1] if device_grid.ndim else 1
  cores_per_chip = max(
      len(chip_coords)
      for chip_coords in coord_topology.chip_coord_to_coords.values()
  )
  for start in range(0, len(flat_devices), row_size):
    row_coords: list[tuple[int, ...]] = []
    for device in flat_devices[start : start + row_size]:
      coords = device_mesh_coords(device)
      if coords is None:
        return False
      row_coords.append(coords)
    if row_size % cores_per_chip == 0 and not candidate_uses_whole_chips(
        coord_topology, row_coords
    ):
      return False
    if not _chips_form_closed_ring(coord_topology, row_coords):
      return False
  return True


def _create_ici_ring_mesh(
    axis_shapes: tuple[int, ...],
    axis_names: tuple[str, ...],
    devices: Sequence[Any] | None = None,
) -> jax.sharding.Mesh:
  """Builds the ``create_mesh(..., device_order="ici_ring")`` layout.

  Args:
    axis_shapes: Mesh dimension sizes, whose product is ``len(devices)``.
    axis_names: Mesh axis names.
    devices: The devices to lay out. By default, ``jax.devices()``, or as many
      of them as the mesh needs, allocated as one box (`allocate_devices`).

  Returns:
    A mesh where each row along the last axis is its own contiguous
    whole-chip box, ordered along a closed 1-hop ICI ring.

  Raises:
    ValueError: If the devices cannot be split into such boxes, or a box has
      no closed 1-hop ring.
  """
  if devices is None:
    required_devices = math.prod(axis_shapes)
    devices = list(jax.devices())
    if len(devices) > required_devices:
      devices = allocate_devices(
          required_devices, devices=devices, mesh_name="ici_ring_mesh"
      )
  devices = list(devices)
  row_size = axis_shapes[-1] if axis_shapes else 1
  num_rows = math.prod(axis_shapes[:-1])
  if num_rows == 1:
    rows = [devices]
  else:
    state = _create_device_allocation_state(devices, log_summary=False)
    rows = []
    for row_index in range(num_rows):
      try:
        row, state = allocate_devices(
            row_size,
            mesh_name=f"ici_ring_row_{row_index}",
            allocation_state=state,
            return_state=True,
        )
      except ValueError as e:
        raise ValueError(
            f"Cannot split {len(devices)} devices into {num_rows} contiguous"
            f" whole-chip boxes of {row_size} devices for the ICI ring mesh"
            f" {axis_shapes}: {e}"
        ) from e
      rows.append(row)
  ordered_devices = [
      device for row in rows for device in order_devices_ici_ring(row)
  ]
  return jax.sharding.Mesh(
      np.array(ordered_devices).reshape(axis_shapes),
      axis_names,
      axis_types=(jax.sharding.AxisType.Auto,) * len(axis_names),
  )


def _create_auto_ordered_mesh(
    axis_shapes: tuple[int, ...],
    axis_names: tuple[str, ...],
    devices: Sequence[Any],
) -> jax.sharding.Mesh:
  """Builds the ``create_mesh(..., device_order="auto")`` layout.

  Args:
    axis_shapes: Mesh dimension sizes, whose product is ``len(devices)``.
    axis_names: Mesh axis names.
    devices: The devices to lay out.

  Returns:
    The ``jax.make_mesh`` layout when its rows already are closed ICI rings of
    whole chips, or the devices expose no coords to check. Otherwise the
    ``"ici_ring"`` layout if the devices allow it, else the ``jax.make_mesh``
    layout, else a plain reshape.
  """
  devices = list(devices)
  axis_types = (jax.sharding.AxisType.Auto,) * len(axis_names)
  try:
    made_mesh = jax.make_mesh(
        axis_shapes, axis_names, axis_types=axis_types, devices=devices
    )
  except (AssertionError, NotImplementedError, RuntimeError, ValueError) as e:
    # jax's topology code raises any of these for device sets it cannot map.
    logging.info(
        "jax.make_mesh cannot lay out %d devices as %s: %s",
        len(devices),
        axis_shapes,
        e,
    )
    made_mesh = None
  if made_mesh is not None and (
      _mesh_rows_are_ici_rings(made_mesh.devices) is not False
  ):
    return made_mesh

  try:
    return _create_ici_ring_mesh(axis_shapes, axis_names, devices)
  except ValueError as e:
    logging.info(
        "No ICI ring layout for %d devices as %s: %s",
        len(devices),
        axis_shapes,
        e,
    )
  if made_mesh is not None:
    return made_mesh
  return jax.sharding.Mesh(
      np.array(devices).reshape(axis_shapes),
      axis_names,
      axis_types=axis_types,
  )
