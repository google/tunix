# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Device-to-device weight transport over JAX collectives (TPU ICI).

Trainer and rollout workers that share ONE multi-process JAX world (a single
`jax.distributed` runtime spanning one TPU slice) can move weights without a
host round trip: a `pmap`'d `lax.ppermute` sends shard k of a source process
to shard k of a destination process over the accelerator interconnect.

This module is the data plane only. It has no notion of workers, RPCs or
rounds; `ici_handler.IciHandler` drives it. Every participating process calls
`execute` with the SAME `TransferPlan`; the collectives line up because the
plan fixes their order.

How one plan runs (identically on every participant):

  for each chunk of leaves:                  # bounded scratch memory
    source role stages the chunk             # canonical per-process layout
    for each relay round:                    # log2 fan-out
      one ppermute over all participants     # holders -> waiting destinations
    destinations reshard + install the chunk

Constraints:

* Every participant owns the same number of local devices (shard k maps to
  shard k).
* A destination is one process. The source role may span several processes;
  staging then gathers a full copy onto each of them (a collective every
  source-role process enters).
* EVERY process of the JAX world enters every collective, including ones
  that neither send nor receive (they join with a throwaway payload).
* A participant that fails mid-plan leaves its peers blocked inside a
  collective. Callers must validate with `check_plan` on every participant
  BEFORE any of them calls `execute`, and bound `execute` with a timeout.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import functools
import time
from typing import Any, Protocol

from absl import logging
import jax
import jax.numpy as jnp
import numpy as np
from tunix.dist_rl.ici import plan as ici_plan

# Re-export pure planning symbols for callers and tests importing ici_transport.
DEFAULT_CHUNK_BYTES = ici_plan.DEFAULT_CHUNK_BYTES
LeafSpec = ici_plan.LeafSpec
TransferPlan = ici_plan.TransferPlan
build_plan = ici_plan.build_plan
plan_chunks = ici_plan.plan_chunks
plan_rounds = ici_plan.plan_rounds

_AXIS = "ici"
_BYTES_PER_GIB = 1 << 30
_CHUNK_CACHE_MAXSIZE = 1024
_MOVER_CACHE_MAXSIZE = 64


class Sink(Protocol):
  """Destination-side interface for receiving and installing weight chunks."""

  def target_sharding(self, name: str) -> jax.sharding.Sharding:
    """Returns the sharding onto which the installed leaf must be placed."""

  def release(self, names: Sequence[str]) -> None:
    """Called before a chunk arrives; may free the leaves it replaces."""

  def install(self, arrays: Mapping[str, jax.Array]) -> None:
    """Receives a chunk's leaves, already placed on `target_sharding`."""


def local_devices(process: int | None = None) -> Sequence[jax.Device]:
  """Returns one process's devices in ascending device-ID order.

  Args:
    process: Target JAX process index. When None, uses `jax.process_index()`.

  Returns:
    Tuple of devices owned by `process`, sorted by `device.id`.
  """
  target = jax.process_index() if process is None else process
  return tuple(
      sorted(
          (d for d in jax.devices() if d.process_index == target),
          key=lambda d: d.id,
      )
  )


def _participant_devices(plan: TransferPlan) -> tuple[jax.Device, ...]:
  members = set(plan.participants)
  return tuple(
      sorted(
          (d for d in jax.devices() if d.process_index in members),
          key=lambda d: (d.process_index, d.id),
      )
  )


def _split_axis(shape: Sequence[int], width: int) -> int | None:
  """Returns the first axis `width` divides, or None if none does."""
  for axis, size in enumerate(shape):
    if size >= width and size % width == 0:
      return axis
  return None


def canonical_spec(shape: Sequence[int], width: int) -> tuple[str | None, ...]:
  """Splits the first axis `width` divides; replicates when none does.

  Args:
    shape: Global tensor shape.
    width: Number of local devices per participant.

  Returns:
    A tuple of `PartitionSpec` axis names (each `_AXIS` or None) with length
    matching `len(shape)`.
  """
  spec: list[str | None] = [None] * len(shape)
  axis = _split_axis(shape, width)
  if axis is not None:
    spec[axis] = _AXIS
  return tuple(spec)


def _validate_source_leaf(
    leaf: LeafSpec,
    array: jax.Array | None,
    *,
    source_processes: tuple[int, ...],
    source_proc_set: set[int],
    expected_multihost_devices: set[jax.Device] | None,
    me: int,
) -> None:
  """Validates one source leaf's shape, dtype, sharding, and process span."""
  if array is None:
    raise ValueError(f"source is missing leaf {leaf.name!r}")
  if getattr(array, "is_deleted", lambda: False)():
    raise ValueError(f"source leaf {leaf.name!r} has been deleted")
  if tuple(array.shape) != leaf.shape or str(array.dtype) != leaf.dtype:
    raise ValueError(
        f"source leaf {leaf.name!r} is {tuple(array.shape)}"
        f" {array.dtype}; the plan wants {leaf.shape} {leaf.dtype}"
    )
  sharding = getattr(array, "sharding", None)
  if not isinstance(sharding, jax.sharding.Sharding):
    raise ValueError(
        f"source leaf {leaf.name!r} has no valid JAX sharding: {sharding!r}"
    )
  array_procs = {int(d.process_index) for d in sharding.device_set}
  if not array_procs <= source_proc_set:
    raise ValueError(
        f"source leaf {leaf.name!r} spans processes {sorted(array_procs)},"
        f" outside plan source_processes {list(source_processes)}"
    )
  if expected_multihost_devices is None:
    if not array.is_fully_addressable:
      raise ValueError(
          f"single-host source leaf {leaf.name!r} must be fully addressable"
          f" on process {me}"
      )
    return
  if (
      array.is_fully_addressable
      or array_procs != source_proc_set
      or sharding.device_set != expected_multihost_devices
  ):
    raise ValueError(
        f"multi-host source leaf {leaf.name!r} must span all devices of"
        f" source_processes {list(source_processes)}; got processes"
        f" {sorted(array_procs)} with {len(sharding.device_set)} device(s)"
        f" (is_fully_addressable={array.is_fully_addressable})"
    )


def _check_multiprocess_staging_layout(plan: TransferPlan, me: int) -> None:
  """Verifies multi-host staging slices match the canonical local layout.

  Runs inside `check_plan` before any process enters a collective so a layout
  mismatch fails fast instead of stranding peers inside `ppermute`.
  """
  staging = _staging_shardings(plan.leaves, plan.source_processes, plan.width)
  canonicals = _canonical_shardings(plan.leaves, local_devices(me))
  for leaf, staged_shd, canonical in zip(
      plan.leaves, staging, canonicals, strict=True
  ):
    if staged_shd.addressable_devices_indices_map(
        leaf.shape
    ) != canonical.addressable_devices_indices_map(leaf.shape):
      raise ValueError(
          f"staging {leaf.name!r} {leaf.shape} would give process {me}'s"
          " devices different slices than the canonical layout"
      )


def _check_source_arrays(
    plan: TransferPlan,
    source: Mapping[str, jax.Array] | None,
    me: int,
) -> None:
  """Validates source leaf shapes, dtypes, and process placement."""
  if source is None:
    raise ValueError(f"source process {me} has no source arrays")
  source_proc_set = set(plan.source_processes)
  expected_multihost_devices = (
      {d for p in plan.source_processes for d in local_devices(p)}
      if len(source_proc_set) > 1
      else None
  )
  for leaf in plan.leaves:
    _validate_source_leaf(
        leaf,
        source.get(leaf.name),
        source_processes=plan.source_processes,
        source_proc_set=source_proc_set,
        expected_multihost_devices=expected_multihost_devices,
        me=me,
    )
  if expected_multihost_devices is not None:
    _check_multiprocess_staging_layout(plan, me)


def _check_destination_sink(
    plan: TransferPlan,
    sink: Sink | None,
    me: int,
) -> None:
  """Validates destination sink shardings belong strictly to process `me`."""
  if sink is None:
    raise ValueError(f"destination process {me} has no sink")
  for leaf in plan.leaves:
    target_shd = sink.target_sharding(leaf.name)
    if not isinstance(target_shd, jax.sharding.Sharding):
      raise ValueError(
          f"destination leaf {leaf.name!r} has invalid target sharding"
          f" {target_shd!r}"
      )
    target_procs = {int(d.process_index) for d in target_shd.device_set}
    if target_procs != {me}:
      raise ValueError(
          f"destination leaf {leaf.name!r} target sharding spans processes"
          f" {sorted(target_procs)}; an ICI destination must stay local to"
          f" process {me}"
      )
    try:
      target_shd.shard_shape(leaf.shape)
    except ValueError as exc:
      raise ValueError(
          f"destination leaf {leaf.name!r} shape {leaf.shape} is incompatible"
          f" with target sharding {target_shd!r}: {exc}"
      ) from exc


def check_plan(
    plan: TransferPlan,
    *,
    source: Mapping[str, jax.Array] | None = None,
    sink: Sink | None = None,
) -> None:
  """Raises unless this process can run its part of `plan` (no collectives).

  Run on every participant before any of them calls `execute`: a participant
  that fails inside `execute` strands the others in a collective.

  Args:
    plan: The shared `TransferPlan` to validate.
    source: `{leaf_name: array}` mapping on source processes, or None on
      non-source processes.
    sink: Destination `Sink` on destination processes, or None on
      non-destination processes.

  Raises:
    ValueError: If this process is not in `plan.participants`, the local JAX
      world disagrees with `plan.participants`, local device counts disagree
      with `plan.width`, or any source/destination leaf fails shape, dtype, or
      placement validation.
  """
  me = jax.process_index()
  if me not in plan.participants:
    raise ValueError(
        f"process {me} is not a participant of this plan {plan.participants}"
    )
  world = sorted({d.process_index for d in jax.devices()})
  if list(plan.participants) != world:
    raise ValueError(
        f"plan participants {list(plan.participants)} are not this JAX world"
        f" {world}; trainer and rollout must share one jax.distributed runtime"
        " for ICI weight sync, and every process of it must participate"
    )
  for process in plan.participants:
    count = len(local_devices(process))
    if count != plan.width:
      raise ValueError(
          f"process {process} owns {count} device(s) but the plan is"
          f" {plan.width} wide; every participant must own the same number"
      )
  if me in plan.source_processes:
    _check_source_arrays(plan, source, me)
  if me in plan.destination_processes:
    _check_destination_sink(plan, sink, me)


def _device_ids(devices: Sequence[jax.Device]) -> tuple[int, ...]:
  return tuple(int(d.id) for d in devices)


def _devices_by_ids(device_ids: tuple[int, ...]) -> list[jax.Device]:
  by_id = {d.id: d for d in jax.devices()}
  return [by_id[i] for i in device_ids]


def _canonical_shardings(
    leaves: Sequence[LeafSpec], devices: Sequence[jax.Device]
) -> tuple[jax.sharding.NamedSharding, ...]:
  """Builds canonical local-device shardings sharing one Mesh for `leaves`."""
  width = len(devices)
  mesh = jax.sharding.Mesh(np.asarray(devices), (_AXIS,))
  return tuple(
      jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec(*canonical_spec(leaf.shape, width))
      )
      for leaf in leaves
  )


def _local_payload_shardings(
    ndims: Sequence[int], device_ids: tuple[int, ...]
) -> tuple[jax.sharding.NamedSharding, ...]:
  devices = _devices_by_ids(device_ids)
  mesh = jax.sharding.Mesh(np.asarray(devices), ("local",))
  return tuple(
      jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec("local", *([None] * ndim))
      )
      for ndim in ndims
  )


@functools.lru_cache(maxsize=_MOVER_CACHE_MAXSIZE)
def _mover(
    pairs: tuple[tuple[int, int], ...], device_ids: tuple[int, ...]
) -> Callable[[Any], Any]:
  """A pmap'd ppermute over the participants' devices.

  Cached per (permutation, device set); pmap's own cache then keys on the
  chunk's shapes, so each distinct chunk compiles once per relay round.
  """
  devices = _devices_by_ids(device_ids)

  def move(tree: Any) -> Any:
    return jax.tree.map(lambda v: jax.lax.ppermute(v, _AXIS, pairs), tree)

  return jax.pmap(
      move, axis_name=_AXIS, axis_size=len(devices), devices=devices
  )


@functools.lru_cache(maxsize=_CHUNK_CACHE_MAXSIZE)
def _resharder(
    out_shardings: tuple[jax.sharding.Sharding, ...],
) -> Callable[[Any], Any]:
  """A jitted identity that lands a tuple of leaves on `out_shardings`."""
  return jax.jit(lambda values: values, out_shardings=out_shardings)


def _device_pairs(
    pairs: Sequence[tuple[int, int]],
    devices: Sequence[jax.Device],
    width: int,
) -> tuple[tuple[int, int], ...]:
  """Process-level pairs as positions in the participants' device list."""
  first: dict[int, int] = {}
  for position, device in enumerate(devices):
    first.setdefault(device.process_index, position)
  result: list[tuple[int, int]] = []
  for src, dst in pairs:
    for k in range(width):
      result.append((first[src] + k, first[dst] + k))
  return tuple(result)


def _pack_canonical_leaf(
    array: jax.Array, shape: tuple[int, ...], width: int
) -> jax.Array:
  """Reshapes a canonical-sharded leaf into `(width, *shard_shape)`."""
  axis = _split_axis(shape, width)
  if axis is None:
    return jnp.broadcast_to(array[None, ...], (width, *shape))
  split_shape = (
      *shape[:axis],
      width,
      shape[axis] // width,
      *shape[axis + 1 :],
  )
  return jnp.moveaxis(array.reshape(split_shape), axis, 0)


@functools.lru_cache(maxsize=_CHUNK_CACHE_MAXSIZE)
def _zero_payloads_fn(
    specs: tuple[tuple[tuple[int, ...], str], ...],
    device_ids: tuple[int, ...],
) -> Callable[[], tuple[jax.Array, ...]]:
  """Allocates a chunk's zero payloads on each local device in one jit."""
  width = len(device_ids)
  shard_shapes = []
  for shape, _ in specs:
    axis = _split_axis(shape, width)
    if axis is None:
      shard_shapes.append((width, *shape))
    else:
      shard_shapes.append(
          (width, *shape[:axis], shape[axis] // width, *shape[axis + 1 :])
      )
  dtypes = tuple(jnp.dtype(dtype_str) for _, dtype_str in specs)
  out_shardings = _local_payload_shardings(
      [len(shape) for shape, _ in specs], device_ids
  )

  def make_zeros() -> tuple[jax.Array, ...]:
    return tuple(
        jnp.zeros(s, dtype=dt)
        for s, dt in zip(shard_shapes, dtypes, strict=True)
    )

  return jax.jit(make_zeros, out_shardings=out_shardings)


@functools.lru_cache(maxsize=_CHUNK_CACHE_MAXSIZE)
def _chunk_packer(
    shapes: tuple[tuple[int, ...], ...],
    device_ids: tuple[int, ...],
) -> Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]]:
  """Packs a chunk of local arrays into `(width, *shard_shape)` payloads."""
  width = len(device_ids)
  out_shardings = _local_payload_shardings(
      [len(shape) for shape in shapes], device_ids
  )

  def pack(arrays: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return tuple(
        _pack_canonical_leaf(a, s, width)
        for a, s in zip(arrays, shapes, strict=True)
    )

  return jax.jit(pack, out_shardings=out_shardings)


@functools.lru_cache(maxsize=_CHUNK_CACHE_MAXSIZE)
def _chunk_installer(
    shapes: tuple[tuple[int, ...], ...],
    target_shardings: tuple[jax.sharding.Sharding, ...],
    width: int,
) -> Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]]:
  """Unpacks a chunk's pmap payloads and reshards onto `target_shardings`."""
  split_axes = tuple(_split_axis(s, width) for s in shapes)

  def install(payloads: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return tuple(
        p[0] if axis is None else jnp.moveaxis(p, 0, axis).reshape(s)
        for p, s, axis in zip(payloads, shapes, split_axes, strict=True)
    )

  return jax.jit(install, out_shardings=target_shardings)


def _sharding_device_order(
    sharding: jax.sharding.Sharding,
) -> tuple[int, ...] | None:
  """Returns the ordered device IDs of `sharding`, or None if unavailable."""
  if isinstance(sharding, jax.sharding.NamedSharding):
    return tuple(int(d.id) for d in np.asarray(sharding.mesh.devices).ravel())
  return None


def _all_match_device_order(
    shardings: Sequence[Any], expected_device_ids: tuple[int, ...]
) -> bool:
  return all(
      _sharding_device_order(sh) == expected_device_ids for sh in shardings
  )


def _staging_shardings(
    leaves: Sequence[LeafSpec],
    source_processes: Sequence[int],
    width: int,
) -> tuple[jax.sharding.NamedSharding, ...]:
  """Shardings that give EVERY source-role process a whole copy of each leaf.

  The source mesh is `(process, local device)`: replicated over the process
  axis, split `width` ways over the local one. Each process then holds the leaf
  in exactly the canonical per-device pieces.
  """
  rows = [local_devices(p) for p in source_processes]
  if any(len(row) != width for row in rows):
    raise RuntimeError(
        f"cannot stage: source processes own {[len(r) for r in rows]} mesh"
        f" devices but the transfer is {width} wide"
    )
  mesh = jax.sharding.Mesh(np.asarray(rows), ("ici_process", _AXIS))
  return tuple(
      jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec(*canonical_spec(leaf.shape, width))
      )
      for leaf in leaves
  )


def _stage_multiprocess(
    leaves: Sequence[LeafSpec],
    arrays: tuple[jax.Array, ...],
    devices: Sequence[jax.Device],
    source_processes: Sequence[int],
) -> tuple[jax.Array, ...]:
  """Gathers a full canonical copy onto each source process, then packs it."""
  width = len(devices)
  shapes = tuple(leaf.shape for leaf in leaves)
  device_ids = _device_ids(devices)
  shardings = _staging_shardings(leaves, source_processes, width)
  staging_device_ids = _device_ids(list(shardings[0].mesh.devices.flat))
  if _all_match_device_order([a.sharding for a in arrays], staging_device_ids):
    staged = _resharder(shardings)(arrays)
  else:
    # Input arrays live on the same device set in a different device order
    # (e.g., MaxText's 2D TPU snake mesh vs. process-grouped staging mesh).
    staged = jax.device_put(arrays, shardings)
  jax.block_until_ready(staged)
  canonicals = _canonical_shardings(leaves, devices)
  local_canonicals = []
  for leaf, array, canonical in zip(leaves, staged, canonicals, strict=True):
    by_device = {s.device: s.data for s in array.addressable_shards}
    local_canonicals.append(
        jax.make_array_from_single_device_arrays(
            leaf.shape,
            canonical,
            [by_device[d] for d in devices],
            dtype=jnp.dtype(leaf.dtype),
        )
    )
  del staged
  payloads = _chunk_packer(shapes, device_ids)(tuple(local_canonicals))
  del local_canonicals
  jax.block_until_ready(payloads)
  return payloads


def _stage(
    leaves: Sequence[LeafSpec],
    source: Mapping[str, jax.Array],
    devices: Sequence[jax.Device],
    source_processes: Sequence[int],
) -> tuple[jax.Array, ...]:
  """Puts a chunk into the canonical pmap payload layout in one batched step.

  A collective when the source role spans processes: every one of them must
  call it.
  """
  arrays = tuple(source[leaf.name] for leaf in leaves)
  shapes = tuple(leaf.shape for leaf in leaves)
  device_ids = _device_ids(devices)
  if len(source_processes) == 1 and all(a.is_fully_addressable for a in arrays):
    # Single-process source: fuse reshard-to-canonical + pack into one jit call
    # when input arrays already match `devices` order; otherwise align via
    # `jax.device_put` (e.g. TPU 2D snake-ordered meshes).
    if not _all_match_device_order([a.sharding for a in arrays], device_ids):
      arrays = jax.device_put(arrays, _canonical_shardings(leaves, devices))
    payloads = _chunk_packer(shapes, device_ids)(arrays)
    jax.block_until_ready(payloads)
    return payloads
  return _stage_multiprocess(leaves, arrays, devices, source_processes)


def _install_chunk(
    leaves: Sequence[LeafSpec],
    payloads: Sequence[jax.Array],
    devices: Sequence[jax.Device],
    sink: Sink,
) -> None:
  """Unpacks `payloads` and installs the leaves onto `sink`."""
  shapes = tuple(leaf.shape for leaf in leaves)
  device_ids = _device_ids(devices)
  target_shardings = tuple(sink.target_sharding(leaf.name) for leaf in leaves)
  if _all_match_device_order(target_shardings, device_ids):
    unpacked = _chunk_installer(shapes, target_shardings, len(devices))(
        tuple(payloads)
    )
  else:
    canonicals = _canonical_shardings(leaves, devices)
    canonical_arrays = _chunk_installer(shapes, canonicals, len(devices))(
        tuple(payloads)
    )
    unpacked = jax.device_put(canonical_arrays, target_shardings)
    del canonical_arrays
  jax.block_until_ready(unpacked)
  sink.install(
      {leaf.name: arr for leaf, arr in zip(leaves, unpacked, strict=True)}
  )


def _receive_round(plan: TransferPlan, process: int) -> int | None:
  """Returns the round index in which `process` receives a chunk, or None."""
  for round_idx, pairs in enumerate(plan.rounds):
    if any(dst == process for _, dst in pairs):
      return round_idx
  return None


def _execute_chunk(
    leaves: Sequence[LeafSpec],
    *,
    plan: TransferPlan,
    devices: Sequence[jax.Device],
    movers: Sequence[Callable[[Any], Any]],
    source: Mapping[str, jax.Array] | None,
    sink: Sink | None,
    receive_round: int | None,
) -> tuple[float, float, float, int]:
  """Runs staging, relay rounds, and installation for one chunk of leaves."""
  t0 = time.perf_counter()
  if source is not None:
    payloads = _stage(leaves, source, devices, plan.source_processes)
  else:
    if sink is not None:
      sink.release([leaf.name for leaf in leaves])
    specs = tuple((leaf.shape, leaf.dtype) for leaf in leaves)
    payloads = _zero_payloads_fn(specs, _device_ids(devices))()
  t1 = time.perf_counter()
  for index, mover in enumerate(movers):
    moved = mover(payloads)
    jax.block_until_ready(moved)
    if index == receive_round:
      # From here on this process relays what it received.
      payloads = moved
    del moved
  t2 = time.perf_counter()
  received = 0
  if sink is not None:
    _install_chunk(leaves, payloads, devices, sink)
    received = sum(leaf.nbytes for leaf in leaves)
  del payloads
  t3 = time.perf_counter()
  return t1 - t0, t2 - t1, t3 - t2, received


def _warn_if_cache_exceeded(plan: TransferPlan) -> None:
  """Warns when a plan has more chunks or rounds than the JIT cache holds."""
  if len(plan.chunks) > _CHUNK_CACHE_MAXSIZE:
    logging.warning(
        "ICI transfer plan has %d chunks (> cache limit %d); consider raising"
        " chunk_bytes to avoid XLA recompilation.",
        len(plan.chunks),
        _CHUNK_CACHE_MAXSIZE,
    )
  if len(plan.rounds) > _MOVER_CACHE_MAXSIZE:
    logging.warning(
        "ICI transfer plan has %d rounds (> mover cache limit %d).",
        len(plan.rounds),
        _MOVER_CACHE_MAXSIZE,
    )


def execute(
    plan: TransferPlan,
    *,
    source: Mapping[str, jax.Array] | None = None,
    sink: Sink | None = None,
) -> Mapping[str, float]:
  """Runs this process's part of `plan`. Blocks until the plan is done.

  Every participant must call this with an equal plan, concurrently.

  Args:
    plan: The shared plan.
    source: `{leaf name: array}` on a source-role process; arrays must match
      the plan's shapes and dtypes. They are read, never donated or deleted.
      Pass None on non-source processes.
    sink: Where a destination process installs what it receives. Pass None on
      non-destination processes.

  Returns:
    Mapping of wall-clock seconds spent per stage (`stage`, `move`, `install`,
    `total`) and `bytes` received by this process.

  Raises:
    ValueError: If pre-transfer validation via `check_plan` fails.
  """
  check_plan(plan, source=source, sink=sink)
  me = jax.process_index()
  receive_round = _receive_round(plan, me)
  active_source: Mapping[str, jax.Array] | None = (
      source if me in plan.source_processes else None
  )
  active_sink: Sink | None = sink if receive_round is not None else None
  _warn_if_cache_exceeded(plan)

  devices = local_devices()
  world_devices = _participant_devices(plan)
  device_ids = _device_ids(world_devices)
  movers = [
      _mover(_device_pairs(pairs, world_devices, plan.width), device_ids)
      for pairs in plan.rounds
  ]
  timings = {"stage": 0.0, "move": 0.0, "install": 0.0}
  received = 0
  started = time.perf_counter()
  for chunk in plan.chunks:
    leaves = [plan.leaves[i] for i in chunk]
    stage_s, move_s, install_s, chunk_bytes = _execute_chunk(
        leaves,
        plan=plan,
        devices=devices,
        movers=movers,
        source=active_source,
        sink=active_sink,
        receive_round=receive_round,
    )
    timings["stage"] += stage_s
    timings["move"] += move_s
    timings["install"] += install_s
    received += chunk_bytes
  timings["total"] = time.perf_counter() - started
  timings["bytes"] = float(received)
  logging.info(
      "ici transfer on process %d: %d leaves in %d chunk(s) x %d round(s),"
      " %.2f GiB received, stage %.2fs move %.2fs install %.2fs",
      me,
      len(plan.leaves),
      len(plan.chunks),
      len(plan.rounds),
      received / _BYTES_PER_GIB,
      timings["stage"],
      timings["move"],
      timings["install"],
  )
  return timings
