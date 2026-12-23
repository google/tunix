# Copyright 2025 Google LLC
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

"""Resharding functions."""

import collections
from concurrent import futures
import functools
import hashlib
# Keep this import for google internal usage.
import math  # pylint: disable=unused-import
import os
import struct
import threading
import time
from typing import Any, Callable, Sequence, TypedDict

from absl import logging
import jax
import jaxtyping
from flax import nnx
import numpy as np
from tunix.utils import sharding_utils


def _get_pytree_mesh_info(tree: jaxtyping.PyTree) -> jax.sharding.Mesh | None:
  """Returns the mesh info for the pytree."""
  mesh_info = set()

  def _collect(leaf: jaxtyping.PyTree):
    if isinstance(leaf, jax.Array) and getattr(leaf, 'sharding', None):
      if isinstance(leaf.sharding, jax.sharding.NamedSharding):
        mesh_info.add(leaf.sharding.mesh)
    return leaf

  jax.tree_util.tree_map(_collect, tree)
  if len(mesh_info) > 1:
    raise ValueError(
        f'All leaves of the pytree must have the same mesh. Found: {mesh_info}'
    )
  return mesh_info.pop() if mesh_info else None


# TODO(tsbao): move this to util
def callback_on_ready(
    x: jaxtyping.PyTree,
    success: Callable[[], None],
    failure: Callable[[Exception], None],
):
  """Callback to invoke when the Jax array is ready."""
  fut = futures.Future()

  def callback(f):
    e = f.exception()
    if e is None:
      success()
    else:
      failure(e)

  fut.add_done_callback(callback)

  def wait():
    try:
      jax.block_until_ready(x)
    except Exception as e:  # pylint: disable=broad-exception-caught
      fut.set_exception(e)
    else:
      fut.set_result(x)

  threading.Thread(target=wait).start()


#


def _get_reshard_fn_pathwaysutils(
    *,
    cache_resharding_plans: bool,
    donate: bool,
    use_experimental_pre_reshard: bool,
):
  """Returns a reshard function using pathwaysutils.

  Args:
    cache_resharding_plans: Whether to cache resharding plans.
    donate: Whether to donate the input buffer.
    use_experimental_pre_reshard: Ignored.

  Returns:
    A reshard function.
  """
  # This import is expected to fail sometimes internally if pathwaysutils is
  # not linked to the binary.
  try:
    from pathwaysutils.experimental import reshard as experimental_reshard  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError:
    logging.info('Cannot import PathwaysUtils and experimental reshard API.')
    raise
  else:
    if 'proxy' not in os.getenv('JAX_PLATFORMS', ''):
      raise EnvironmentError(
          'Pathways proxy is not available. Make sure you have enabled Pathways'
          ' proxy as jax backend, e.g. os.environ["JAX_PLATFORMS"] = "proxy".'
      )

    def reshard_fn(
        x: Any,
        sharding: jax.sharding.Sharding | Any,
    ):

      # TODO(b/476149699): Migrate to new API once it's verified.
      if use_experimental_pre_reshard:
        in_sharding = jax.tree_util.tree_map(
            lambda x: x.sharding,
            x,
        )
        return (
            experimental_reshard.sidechannel_reshard_with_intermediate_sharding(
                x,
                in_sharding,
                sharding,
                donate=donate,
                cache_resharding_plans=cache_resharding_plans,
            )
        )
      else:
        return experimental_reshard.reshard(
            x,
            sharding,
            donate=donate,
            may_alias=None,
            cache_resharding_plans=cache_resharding_plans,
        )

  return reshard_fn


def _get_reshard_fn_jax_device_put(
    *,
    donate: bool,
    cache_resharding_plans: bool = False,  # pylint: disable=unused-argument
    use_experimental_pre_reshard: bool = False,  # pylint: disable=unused-argument
    pre_reshard_barrier: bool = True,
) -> Callable[[Any, Any], Any]:
  """Returns a `jax.device_put` reshard fn with multi-controller support."""
  device_put = functools.partial(jax.device_put, donate=donate)
  if jax.process_count() <= 1:
    return device_put

  def reshard_fn(x: Any, sharding: Any) -> Any:
    leaves, treedef = jax.tree.flatten(x)
    try:
      targets = treedef.flatten_up_to(sharding)
    except (TypeError, ValueError):
      return device_put(x, sharding)
    if not any(_mc_transfers(leaf, s) for leaf, s in zip(leaves, targets)):
      return device_put(x, sharding)
    if pre_reshard_barrier:
      _multicontroller_pre_reshard_barrier()
    if not _MC_STATE['logged']:
      _MC_STATE['logged'] = True
      logging.info(
          'Multi-controller reshard on %d processes: transferring'
          ' cross-process leaves.',
          jax.process_count(),
      )
    return _multicontroller_reshard(x, sharding, donate=donate)

  return reshard_fn


# Multi-controller (jax.distributed, no Pathways) weight publish, e.g. from the
# trainer onto host-local rollout engines; see `_multicontroller_reshard`.
class _MultiControllerState(TypedDict):
  barrier_done: bool  # `_multicontroller_pre_reshard_barrier` succeeded.
  logged: bool  # The first multi-controller publish was logged.


_MC_STATE: _MultiControllerState = {'barrier_done': False, 'logged': False}
# Source bytes that one jitted transfer gathers (see `_mc_chunks`). Every
# device of the source mesh holds a replica of a chunk until it is placed.
_MC_CHUNK_BYTES = 2 * 2**30
# Bound of each multi-controller cache (`_mc_gather_fn`, `_mc_slice_fn`,
# `_make_host_grouped_mesh`).
_MC_CACHE_SIZE = 64


def _process_indices(sharding: jax.sharding.Sharding) -> set[int]:
  """The processes that hold devices of `sharding`."""
  return {device.process_index for device in sharding.device_set}


def _mc_transfers(x: Any, sharding: Any) -> bool:
  """Whether `_multicontroller_reshard` moves source leaf `x` onto `sharding`.

  That is a leaf that spans processes (not fully addressable) and that
  `jax.device_put` cannot move: onto devices of this process only ("Cannot
  reshard an input that is not fully addressable"), or onto other devices of
  the same processes ("input and target sharding should have the same set of
  devices"). `jax.device_put` reshards a leaf that keeps its devices.

  Args:
    x: A source leaf.
    sharding: Its target sharding.
  """
  if not isinstance(x, jax.Array) or not isinstance(
      sharding, jax.sharding.Sharding
  ):
    return False
  if x.is_fully_addressable or not isinstance(
      x.sharding, jax.sharding.NamedSharding
  ):
    return False
  if jax.dtypes.issubdtype(x.dtype, jax.dtypes.extended):
    return False
  # Every process that holds part of the target must hold source devices,
  # which hold replicas after the gather.
  target_procs = _process_indices(sharding)
  return (
      bool(target_procs)
      and sharding.device_set != x.sharding.device_set
      and target_procs <= _process_indices(x.sharding)
  )


@functools.lru_cache(maxsize=_MC_CACHE_SIZE)
def _make_host_grouped_mesh(
    global_ids_flat: tuple[int, ...],
    global_shape: tuple[int, ...],
    local_axis_names: tuple[str, ...],
) -> jax.sharding.Mesh:
  """Builds a global all-`Auto` `(host, *local_shape)` mesh from device IDs."""
  dev_by_id = {d.id: d for d in jax.devices()}
  global_devices = np.asarray(
      [dev_by_id[i] for i in global_ids_flat], dtype=object
  ).reshape(global_shape)
  host_axis = '_mc_host'
  while host_axis in local_axis_names:
    host_axis = '_' + host_axis
  return jax.sharding.Mesh(global_devices, (host_axis, *local_axis_names))


def _is_auto(sharding: jax.sharding.Sharding) -> bool:
  """Whether `sharding` is a `NamedSharding` over an all-`Auto` mesh."""
  return isinstance(sharding, jax.sharding.NamedSharding) and all(
      t == jax.sharding.AxisType.Auto for t in sharding.mesh.axis_types
  )


def _mc_layout_digest(sharding: jax.sharding.NamedSharding) -> tuple[int, int]:
  """Returns two signed int32 words digesting the host-local sharding layout."""
  sig = repr((
      sharding.mesh.devices.shape,
      sharding.mesh.axis_names,
      sharding.spec.partitions,
      sharding.memory_kind,
      sharding.mesh.devices.size,
  )).encode()
  return struct.unpack('<2i', hashlib.blake2b(sig, digest_size=8).digest())


def _mc_partition_moved(
    moved: Sequence[int],
    leaves: Sequence[jax.Array],
    targets: Sequence[jax.sharding.Sharding],
) -> tuple[list[tuple[int, jax.sharding.NamedSharding]], list[int]]:
  """Splits cross-process leaves into direct `(host, *local)` and fallback.

  One fixed-shape all-gather of `[eligible, digest_lo, digest_hi, *local_ids]`
  per leaf, with the device IDs zero-padded to `jax.local_device_count()`
  (equal on every process), both agrees on the layout and builds the global
  mesh.

  Args:
    moved: Indices of the leaves that `_mc_transfers` moves.
    leaves: The source leaves.
    targets: The target sharding of each leaf.

  Returns:
    `(index, global sharding)` per direct leaf, and the fallback indices.
  """
  if not moved:
    return [], []
  from jax.experimental import multihost_utils  # pylint: disable=g-import-not-at-top

  rows = np.zeros((len(moved), 3 + jax.local_device_count()), dtype=np.int32)
  eligible_targets: list[jax.sharding.NamedSharding | None] = []
  for k, i in enumerate(moved):
    x = leaves[i]
    sharding = targets[i]
    # Only all-`Auto` source and target meshes go direct: a cross-device-order
    # `jax.device_put` rebuilds the mesh as `Auto`, which rejects Explicit-only
    # `reduced`/`unreduced` specs. Weights are not expected to carry them, and
    # Explicit meshes stay correct via the fallback.
    if (
        sharding.is_fully_addressable
        and isinstance(sharding, jax.sharding.NamedSharding)
        and _is_auto(sharding)
        and _is_auto(x.sharding)
        and sharding.memory_kind == x.sharding.memory_kind
        and set(sharding.addressable_devices)
        == set(x.sharding.addressable_devices)
        and sharding.mesh.devices.size * jax.process_count()
        == len(x.sharding.device_set)
    ):
      ids = [int(d.id) for d in sharding.mesh.devices.flat]
      rows[k, :3] = (1, *_mc_layout_digest(sharding))
      rows[k, 3 : 3 + len(ids)] = ids
      eligible_targets.append(sharding)
    else:
      eligible_targets.append(None)

  with jax.transfer_guard('allow'):
    gathered = np.asarray(multihost_utils.process_allgather(rows))
  num_procs = gathered.shape[0]

  direct: list[tuple[int, jax.sharding.NamedSharding]] = []
  fallback: list[int] = []
  for k, i in enumerate(moved):
    sharding = eligible_targets[k]
    if (
        sharding is None
        or not np.all(gathered[:, k, 0] == 1)
        or not np.all(gathered[:, k, 1:3] == gathered[0, k, 1:3])
    ):
      fallback.append(i)
      continue
    n_local = sharding.mesh.devices.size
    global_ids_flat = tuple(
        int(dev_id) for dev_id in gathered[:, k, 3 : 3 + n_local].reshape(-1)
    )
    gmesh = _make_host_grouped_mesh(
        global_ids_flat,
        (num_procs, *sharding.mesh.devices.shape),
        sharding.mesh.axis_names,
    )
    direct.append((
        i,
        jax.sharding.NamedSharding(
            gmesh, sharding.spec, memory_kind=sharding.memory_kind
        ),
    ))
  return direct, fallback


def _mc_unwrap_local(
    y: jax.Array, dst: jax.sharding.Sharding
) -> jax.Array:
  """Re-wraps a global `(host, *local)` array onto host-local `dst` zero-copy."""
  by_dev = {s.device: s.data for s in y.addressable_shards}
  return jax.make_array_from_single_device_arrays(
      y.shape, dst, [by_dev[d] for d in dst.addressable_devices]
  )


def _mc_release_chunk(
    chunk_leaves: Sequence[jax.Array],
    remaining_uses: collections.Counter[int],
    outs: Sequence[Any],
) -> None:
  """Decrements remaining uses for `chunk_leaves` and frees exhausted ones."""
  freed: dict[int, jax.Array] = {}
  for x in chunk_leaves:
    remaining_uses[id(x)] -= 1
    if remaining_uses[id(x)] == 0:
      freed[id(x)] = x
  if freed:
    delete_unaliased(
        list(freed.values()), keep=[y for y in outs if y is not None]
    )


def _multicontroller_pre_reshard_barrier() -> None:
  """Synchronizes all processes once before the first multi-controller publish.

  The first trainer -> engine publish is the first collective that every
  process must join after engine start-up. Hosts reach it with a start-up
  spread wider than the runtime settle window, and a late peer could abort
  the collective for everyone ("continuator has halted" on cold boots). A
  device barrier plus a tiny all-gather first makes every host confirm it is
  up and warms the collective path. It runs until it succeeds once; see the
  `pre_reshard_barrier` argument of `reshard_pytree`.

  Raises:
    RuntimeError: The barrier failed; the publish that follows needs the same
      collectives.
  """
  if _MC_STATE['barrier_done'] or jax.process_count() <= 1:
    return
  from jax.experimental import multihost_utils  # pylint: disable=g-import-not-at-top

  try:
    # Weight syncs may run under a transfer guard; the barrier's tiny host
    # array is not a weight transfer.
    with jax.transfer_guard('allow'):
      multihost_utils.sync_global_devices('tunix_mc_pre_reshard')
      gathered = multihost_utils.process_allgather(
          np.asarray([jax.process_index()], dtype=np.int32)
      )
      np.asarray(gathered)
      multihost_utils.sync_global_devices('tunix_mc_pre_reshard_done')
  except jax.errors.JaxRuntimeError as e:
    raise RuntimeError(
        'Multi-controller pre-reshard barrier failed on process'
        f' {jax.process_index()} of {jax.process_count()}; the weight publish'
        ' needs every process to join its collectives.'
    ) from e
  _MC_STATE['barrier_done'] = True
  logging.info(
      'Multi-controller pre-reshard barrier passed on %d processes.',
      jax.process_count(),
  )


@functools.lru_cache(maxsize=_MC_CACHE_SIZE)
def _mc_gather_fn(
    mesh: jax.sharding.Mesh,
) -> Callable[..., tuple[jax.Array, ...]]:
  """Returns the jitted identity that replicates its inputs over `mesh`.

  One call takes a whole chunk of leaves sharded over `mesh`, so XLA emits
  their all-gathers in one program and overlaps them (LoCoJAX O4) instead of
  running one program, and one wait, per leaf.

  Args:
    mesh: The source mesh.
  """
  return jax.jit(
      lambda *leaves: leaves,
      out_shardings=jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec()
      ),
  )


@functools.lru_cache(maxsize=_MC_CACHE_SIZE)
def _mc_slice_fn(
    sharding: jax.sharding.NamedSharding,
) -> Callable[..., tuple[jax.Array, ...]]:
  """Returns the jitted identity that lays out replicas as `sharding`.

  Its inputs are replicated over the devices of `sharding`, so every device
  slices its shard out of the copy it holds and no data moves between
  devices.

  Args:
    sharding: A target sharding.
  """
  return jax.jit(lambda *leaves: leaves, out_shardings=sharding)


def _mc_source_mesh(x: jax.Array) -> jax.sharding.Mesh:
  """Returns the concrete `Mesh` of a multi-controller source leaf."""
  if not isinstance(x.sharding, jax.sharding.NamedSharding) or not isinstance(
      x.sharding.mesh, jax.sharding.Mesh
  ):
    raise TypeError(
        f'Expected concrete NamedSharding source leaf, got {x.sharding!r}.'
    )
  return x.sharding.mesh


def _mc_chunks(leaves: Sequence[jax.Array], max_bytes: int) -> list[list[int]]:
  """Groups leaf indices by source mesh, then into runs of `max_bytes` at most.

  A leaf larger than `max_bytes` is a chunk of its own.

  Args:
    leaves: Leaves with a `NamedSharding`.
    max_bytes: The most bytes of leaves in one chunk.

  Returns:
    The indices of `leaves` in each chunk.
  """
  by_mesh: dict[jax.sharding.Mesh, list[int]] = {}
  for i, x in enumerate(leaves):
    by_mesh.setdefault(_mc_source_mesh(x), []).append(i)
  chunks = []
  for indices in by_mesh.values():
    chunk, chunk_bytes = [], 0
    for i in indices:
      if chunk and chunk_bytes + leaves[i].nbytes > max_bytes:
        chunks.append(chunk)
        chunk, chunk_bytes = [], 0
      chunk.append(i)
      chunk_bytes += leaves[i].nbytes
    chunks.append(chunk)
  return chunks


def _mc_full_copies(
    rep: jax.Array, sharding: jax.sharding.Sharding
) -> list[jax.Array]:
  """A full copy of `rep` on every device of `sharding` that this process has.

  A device that holds a replica of `rep` uses that replica's own buffer, so
  nothing is copied; any other device gets a device-to-device copy of a local
  replica. No host transfer is made (weight syncs may forbid them).

  Args:
    rep: A leaf replicated over its source mesh.
    sharding: The target sharding.

  Returns:
    One single-device array per addressable device of `sharding`, in the
    target's memory kind.
  """
  replicas = {shard.device: shard.data for shard in rep.addressable_shards}
  if not replicas:
    raise ValueError(
        f'Process {jax.process_index()} holds no source device of a leaf'
        f' that it must place on {sharding}.'
    )
  fallback = next(iter(replicas.values()))
  copies = []
  for device in sharding.addressable_devices:
    data = replicas.get(device, fallback)
    dst = jax.sharding.SingleDeviceSharding(
        device, memory_kind=sharding.memory_kind
    )
    copies.append(data if data.sharding == dst else jax.device_put(data, dst))
  return copies


def _mc_place(
    reps: Sequence[jax.Array], targets: Sequence[jax.sharding.Sharding]
) -> list[jax.Array]:
  """Places gathered leaves on their targets; no data moves between processes.

  Every device of a target holds a full copy of its leaf (`_mc_full_copies`):
  a replicated target is assembled from them as is, and a sharded one is cut
  out of them by one jitted slice per target sharding (`_mc_slice_fn`), in
  which every device keeps its own shard. A target that spans processes takes
  every process's copies, so all processes run its slice.

  Args:
    reps: Leaves replicated over their source mesh.
    targets: The target sharding of each leaf.

  Returns:
    The placed leaves.
  """
  outs: list[Any] = [None] * len(reps)
  to_slice: dict[jax.sharding.Sharding, list[tuple[int, jax.Array]]] = {}
  for i, (rep, sharding) in enumerate(zip(reps, targets)):
    if sharding.is_fully_replicated:
      outs[i] = jax.make_array_from_single_device_arrays(
          rep.shape, sharding, _mc_full_copies(rep, sharding)
      )
    elif isinstance(sharding, jax.sharding.NamedSharding):
      replicated = jax.make_array_from_single_device_arrays(
          rep.shape,
          jax.sharding.NamedSharding(
              sharding.mesh,
              jax.sharding.PartitionSpec(),
              memory_kind=sharding.memory_kind,
          ),
          _mc_full_copies(rep, sharding),
      )
      to_slice.setdefault(sharding, []).append((i, replicated))
    else:
      # Another sharding type: the per-device copies of `jax.device_put`.
      outs[i] = jax.device_put(rep.addressable_data(0), sharding)
  for sharding, items in to_slice.items():
    placed = _mc_slice_fn(sharding)(*(replicated for _, replicated in items))
    for (i, _), y in zip(items, placed):
      outs[i] = y
  return outs


def _mc_device_put_others(
    leaves: Sequence[Any],
    targets: Sequence[Any],
    uses: collections.Counter[int],
    remaining_uses: collections.Counter[int],
    *,
    donate: bool,
) -> tuple[list[Any], list[int]]:
  """Moves with `jax.device_put` every leaf that `_mc_transfers` does not.

  Args:
    leaves: The source leaves.
    targets: The target sharding of each leaf.
    uses: How many leaves each source array (by id) is; only an array that is
      one leaf is donated here.
    remaining_uses: Remaining unread leaf uses per source array (by id);
      decremented here for shared `jax.Array` inputs once their copies finish.
    donate: Whether the source leaves may be freed.

  Returns:
    The moved leaves, with None for each leaf that `_mc_transfers` moves, and
    the indices of those leaves.
  """
  outs: list[Any] = [None] * len(leaves)
  moved = []
  shared_xs: list[jax.Array] = []
  shared_ys: list[Any] = []
  for i, (x, sharding) in enumerate(zip(leaves, targets)):
    if _mc_transfers(x, sharding):
      moved.append(i)
    else:
      outs[i] = jax.device_put(x, sharding, donate=donate and uses[id(x)] == 1)
      if donate and uses[id(x)] > 1 and isinstance(x, jax.Array):
        shared_xs.append(x)
        shared_ys.append(outs[i])
  if shared_xs:
    jax.block_until_ready(shared_ys)
    _mc_release_chunk(shared_xs, remaining_uses, outs)
  return outs, moved


def _mc_run_direct(
    direct: Sequence[tuple[int, jax.sharding.NamedSharding]],
    leaves: Sequence[jax.Array],
    targets: Sequence[jax.sharding.Sharding],
    outs: list[Any],
    remaining_uses: collections.Counter[int],
    *,
    donate: bool,
) -> None:
  """Transfers symmetric host-local leaves via direct global `jax.device_put`."""
  if not direct:
    return
  if not donate:
    xs = [leaves[i] for i, _ in direct]
    gshds = [gshd for _, gshd in direct]
    ys = jax.device_put(xs, gshds, donate=False)
    for (i, _), y in zip(direct, ys):
      outs[i] = _mc_unwrap_local(y, targets[i])
    return
  direct_leaves = [leaves[i] for i, _ in direct]
  for chunk in _mc_chunks(direct_leaves, _MC_CHUNK_BYTES):
    ch_xs = [leaves[direct[j][0]] for j in chunk]
    ch_gshds = [direct[j][1] for j in chunk]
    ch_ys = jax.device_put(ch_xs, ch_gshds, donate=False)
    placed = [
        _mc_unwrap_local(y, targets[direct[j][0]])
        for j, y in zip(chunk, ch_ys)
    ]
    del ch_ys
    for j, y in zip(chunk, placed):
      outs[direct[j][0]] = y
    jax.block_until_ready(placed)
    _mc_release_chunk(ch_xs, remaining_uses, outs)


def _mc_run_fallback(
    fallback: Sequence[int],
    leaves: Sequence[jax.Array],
    targets: Sequence[jax.sharding.Sharding],
    outs: list[Any],
    remaining_uses: collections.Counter[int],
    *,
    donate: bool,
) -> None:
  """Transfers remaining cross-process leaves via chunked gather + slice."""
  if not fallback:
    return
  chunks = [
      [fallback[j] for j in chunk]
      for chunk in _mc_chunks([leaves[i] for i in fallback], _MC_CHUNK_BYTES)
  ]
  for k, chunk in enumerate(chunks):
    chunk_leaves = [leaves[i] for i in chunk]
    reps = _mc_gather_fn(_mc_source_mesh(chunk_leaves[0]))(*chunk_leaves)
    placed = _mc_place(reps, [targets[i] for i in chunk])
    del reps  # The placed leaves keep the replica buffers they use.
    for i, y in zip(chunk, placed):
      outs[i] = y
    if donate or k + 1 < len(chunks):
      jax.block_until_ready(placed)
    if donate:
      _mc_release_chunk(chunk_leaves, remaining_uses, outs)


def _multicontroller_reshard(
    source: jaxtyping.PyTree, target: jaxtyping.PyTree, *, donate: bool
) -> jaxtyping.PyTree:
  """Reshards `source` onto `target` in a multi-controller job.

  Colocated multi-controller layout: a trainer array is sharded over the
  devices of every process, while each process's in-process engine holds its
  copy on that process's devices only. Symmetric host-local `NamedSharding`
  targets transfer directly onto a global `(host, *local_mesh)` mesh via
  `jax.device_put` and unwrap zero-copy (`_mc_run_direct`), avoiding full
  replica materialization. Asymmetric, sub-slice, or non-`NamedSharding`
  cross-process targets fall back to chunked all-gather + local placement
  (`_mc_run_fallback`). Donation accounting (`remaining_uses`) spans all paths
  so shared/tied weights are freed only after every consumer finishes.

  Args:
    source: The pytree to reshard.
    target: The target sharding of each leaf of `source`.
    donate: Whether the source leaves may be freed.

  Returns:
    The resharded pytree.
  """
  leaves, treedef = jax.tree.flatten(source)
  targets = treedef.flatten_up_to(target)
  # A tree may hold an array twice; it is freed only once nothing reads it.
  uses = collections.Counter(id(x) for x in leaves)
  remaining_uses = collections.Counter(uses)
  outs, moved = _mc_device_put_others(
      leaves, targets, uses, remaining_uses, donate=donate
  )
  direct, fallback = _mc_partition_moved(moved, leaves, targets)
  _mc_run_direct(
      direct, leaves, targets, outs, remaining_uses, donate=donate
  )
  _mc_run_fallback(
      fallback, leaves, targets, outs, remaining_uses, donate=donate
  )
  return jax.tree.unflatten(treedef, outs)


def _get_reshard_fn(
    cache_resharding_plans: bool,
    donate: bool,
    use_experimental_pre_reshard: bool,
    get_reshard_fns: list[Callable[..., Any]],
):
  """Returns a reshard function.

  Args:
    cache_resharding_plans: Whether to cache resharding plans.
    donate: Whether to donate the input buffer.
    use_experimental_pre_reshard: Whether to use experimental pre-reshard.
    get_reshard_fns: A list of reshard functions to try to use.

  Returns:
    A reshard function.
  """
  for get_reshard_fn in get_reshard_fns:
    try:
      reshard_fn = get_reshard_fn(
          cache_resharding_plans=cache_resharding_plans,
          donate=donate,
          use_experimental_pre_reshard=use_experimental_pre_reshard,
      )
    except (ImportError, EnvironmentError):
      logging.debug('Could not support {get_reshard_fn=}.', exc_info=True)
    else:
      return reshard_fn

  raise ValueError('Could not find a reshard function from {get_reshard_fns=}.')


def _is_prng_key(x: Any) -> bool:
  """Check if an array is a JAX PRNG key."""
  return hasattr(x, 'dtype') and jax.dtypes.issubdtype(
      x.dtype, jax.dtypes.prng_key
  )


def reshard_pytree(
    source: jaxtyping.PyTree,
    target: jaxtyping.PyTree,
    cache_plan: bool = True,
    donate_input: bool = False,
    use_experimental_pre_reshard: bool = True,
    pre_reshard_barrier: bool = True,
) -> jaxtyping.PyTree:
  """Reshard input pytree from source sharding and mesh to target sharding and mesh.

  From source to target, both the sharding and mesh can be different.

  Args:
    source: The input source pytree to reshard.
    target: The target pytree to reshard to. Contains target mesh and named
      sharding information. This can be a pytree containing jax.Array or
      jax.sharding.NamedSharding.
    cache_plan: Whether to cache the resharding plan. This can largely speed up
      the resharding process. Turn off with caution.
    donate_input: Whether to donate the input (source) to the reshard.
    use_experimental_pre_reshard: Whether to use the experimental pre-reshard
      API.
    pre_reshard_barrier: In a multi-controller job without Pathways, whether to
      synchronize all processes before the first transfer of leaves that span
      processes, so that a late process cannot abort its collectives. It runs
      until it succeeded once per process. Ignored otherwise.

  Returns:
    The resharded pytree.
  """

  def _get_dst_sharding(x):
    if isinstance(
        x, jax.sharding.NamedSharding | jax.sharding.SingleDeviceSharding
    ):
      return x
    else:
      return jax.sharding.NamedSharding(
          x.sharding.mesh,
          x.sharding.spec,
          memory_kind=x.sharding.memory_kind,
      )

  dst_shardings = jax.tree_util.tree_map(
      _get_dst_sharding,
      target,
  )

  start = time.time()

  impl_tree = jax.tree.map(
      lambda x: jax.random.key_impl(x) if _is_prng_key(x) else None,
      source,
  )
  unwrapped_tree = jax.tree.map(
      lambda x: jax.random.key_data(x) if _is_prng_key(x) else x,
      source,
  )

  reshard_fn = _get_reshard_fn(
      cache_resharding_plans=cache_plan,
      donate=donate_input,
      use_experimental_pre_reshard=use_experimental_pre_reshard,
      get_reshard_fns=[
          #
          _get_reshard_fn_pathwaysutils,
          functools.partial(
              _get_reshard_fn_jax_device_put,
              pre_reshard_barrier=pre_reshard_barrier,
          ),
      ],
  )

  resharded_tree = reshard_fn(
      unwrapped_tree,
      dst_shardings,
  )

  resharded_array = jax.tree.map(
      lambda val, impl: (
          jax.random.wrap_key_data(val, impl=impl) if impl is not None else val
      ),
      resharded_tree,
      impl_tree,
  )

  callback_on_ready(
      resharded_array,
      lambda: logging.info('Reshard finished in %.2fs', time.time() - start),
      lambda e: logging.error(
          'Reshard failed in %.2fs: %s', time.time() - start, e
      ),
  )
  return resharded_array


def get_shardings_on_mesh(
    state: jaxtyping.PyTree, mesh: jax.sharding.Mesh, memory_kind: str
) -> jaxtyping.PyTree:
  """Returns each variable's partition spec in `state` as a sharding on `mesh`.

  Axes that `mesh` does not have are replicated; see
  `sharding_utils.spec_on_mesh`.

  Args:
    state: The variables to shard.
    mesh: The mesh to shard them on.
    memory_kind: The memory kind to place them in.
  """
  return jax.tree.map(
      lambda spec: jax.sharding.NamedSharding(
          mesh,
          sharding_utils.spec_on_mesh(spec, mesh),
          memory_kind=memory_kind,
      ),
      nnx.get_partition_spec(state),
  )


def delete_unaliased(arrays: jaxtyping.PyTree, keep: jaxtyping.PyTree) -> None:
  """Deletes the buffers of `arrays` that no array in `keep` shares.

  Donation is a hint that backends may ignore, and a reshard may reuse a buffer
  of its input, e.g. a CPU shard of a replicated array.

  Args:
    arrays: The arrays to delete.
    keep: The arrays whose buffers must stay alive.
  """
  try:
    kept_buffers: set[int] = set()
    for x in jax.tree.leaves(keep):
      for shard in x.addressable_shards:
        kept_buffers.add(shard.data.unsafe_buffer_pointer())
    for x in jax.tree.leaves(arrays):
      if x.is_deleted():
        continue
      if any(
          shard.data.unsafe_buffer_pointer() in kept_buffers
          for shard in x.addressable_shards
      ):
        continue
      x.delete()
  except jax.errors.JaxRuntimeError as e:
    if 'PjRt-compatible backend only' in str(e):
      return
    raise


def reshard_in_place(
    source: jaxtyping.PyTree, target: jaxtyping.PyTree
) -> jaxtyping.PyTree:
  """Reshards `source` to the `target` shardings, freeing the buffers of `source`.

  Args:
    source: The arrays to reshard. Their buffers are freed, except those the
      result reuses.
    target: The sharding of each resharded array.

  Returns:
    The resharded arrays.
  """
  resharded = reshard_pytree(source, target, donate_input=True)
  jax.block_until_ready(resharded)
  delete_unaliased(source, keep=resharded)
  return resharded


def reshard_model_to_mesh(model: nnx.Module, mesh: jax.sharding.Mesh):
  """Reshard the lora model if the mesh is specified and the lora model mesh is not the same as the input mesh."""
  model_mesh = _get_pytree_mesh_info(nnx.state(model))
  if mesh is not None and model_mesh != mesh:
    with mesh:
      graph_def, state = nnx.split(model)
      default_memory_kind = jax.devices()[0].default_memory().kind
      dst_shardings = jax.tree_util.tree_map(
          lambda x: jax.sharding.NamedSharding(
              mesh,
              x,
              memory_kind=default_memory_kind,
          ),
          nnx.get_partition_spec(state),
      )
      model = nnx.merge(graph_def, reshard_pytree(state, dst_shardings))
  return model
