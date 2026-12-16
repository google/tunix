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

"""Hierarchical destination weight synchronizer: Raiden to DP-rank-0, then ICI broadcast."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

from absl import logging
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.weight_sync import weight_utils

DEFAULT_MAX_CHUNK_BYTES = 256 * 1024 * 1024  # 256 MiB per-device scratch cap.


@jax.tree_util.register_pytree_with_keys_class
class _OrderedNamedState:
  """PyTree preserving exact insertion order of `(canonical_key, array)` pairs.

  Unlike a plain `dict`, whose keys `jax.tree_util.tree_leaves_with_path` sorts
  lexicographically (putting `layers.10.*` before `layers.2.*` and scrambling
  Raiden's `layer_idx` order relative to numerically-indexed `nnx.State`), this
  container yields `(DictKey(k), v)` in the exact original flattened tree order.
  """

  def __init__(self, entries: Sequence[tuple[str, jax.Array]]):
    self._keys = tuple(k for k, _ in entries)
    self._values = tuple(v for _, v in entries)

  def tree_flatten_with_keys(self):
    return (
        tuple(
            (jax.tree_util.DictKey(k), v)
            for k, v in zip(self._keys, self._values, strict=True)
        ),
        self._keys,
    )

  def tree_flatten(self):
    return self._values, self._keys

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    return cls(list(zip(aux_data, children, strict=True)))


def _build_ordered_named_state(
    names: Sequence[str],
    arrays: Sequence[jax.Array],
    *,
    context: str,
) -> _OrderedNamedState:
  """Pairs canonical `param_key(name)` with `arrays` in exact original order."""
  seen: set[str] = set()
  entries: list[tuple[str, jax.Array]] = []
  for name, arr in zip(names, arrays, strict=True):
    key = weight_utils.param_key(name)
    if key in seen:
      raise ValueError(
          f"Duplicate canonical parameter key {key!r} while {context}"
          f" (raw name: {name!r})."
      )
    seen.add(key)
    entries.append((key, arr))
  return _OrderedNamedState(entries)


def _referenced_axes(spec: jax.sharding.PartitionSpec) -> set[str]:
  """Returns all mesh axis names referenced by `spec`."""
  axes: set[str] = set()
  for entry in spec:
    if entry is None:
      continue
    if isinstance(entry, str):
      axes.add(entry)
    else:
      axes.update(a for a in entry if a is not None)
  return axes


def detect_replicated_axes(
    arrays: Sequence[Any],
) -> tuple[jax.sharding.Mesh, tuple[str, ...]] | None:
  """Detects mesh axes of size > 1 replicated across all bound arrays.

  Args:
    arrays: Sequence of bound JAX arrays.

  Returns:
    `(mesh, replicated_axes)` if every array uses `NamedSharding` on the same
    mesh and at least one mesh axis with size > 1 is unreferenced by every
    array's `PartitionSpec`; otherwise `None`.
  """
  if not arrays:
    return None
  first_sharding = getattr(arrays[0], "sharding", None)
  if not isinstance(first_sharding, jax.sharding.NamedSharding):
    return None
  mesh = first_sharding.mesh
  used_axes: set[str] = set()
  for arr in arrays:
    sharding = getattr(arr, "sharding", None)
    if not isinstance(sharding, jax.sharding.NamedSharding):
      return None
    if sharding.mesh != mesh:
      return None
    used_axes.update(_referenced_axes(sharding.spec))

  replicated = tuple(
      ax for ax in mesh.axis_names if mesh.shape[ax] > 1 and ax not in used_axes
  )
  if not replicated:
    return None
  return mesh, replicated


def _make_dp0_mesh(
    mesh: jax.sharding.Mesh, replicated_axes: tuple[str, ...]
) -> jax.sharding.Mesh:
  """Slices `mesh` at index 0 along every axis in `replicated_axes`."""
  slices = tuple(
      0 if ax in replicated_axes else slice(None) for ax in mesh.axis_names
  )
  dp0_devices = mesh.devices[slices]
  dp0_axis_names = tuple(
      ax for ax in mesh.axis_names if ax not in replicated_axes
  )
  if not dp0_axis_names:
    # Every mesh axis was replicated (e.g. pure 1D DP mesh): wrap the single
    # leader device into a 1-device mesh so NamedSharding(dp0_mesh, spec) stays
    # valid.
    dp0_devices = np.array([dp0_devices], dtype=object)
    dp0_axis_names = (replicated_axes[0],)
  return jax.sharding.Mesh(dp0_devices, dp0_axis_names)


def _alias_dp0_state(
    names: Sequence[str],
    full_arrays: Sequence[jax.Array],
    dp0_mesh: jax.sharding.Mesh,
) -> tuple[_OrderedNamedState, list[jax.Array]] | None:
  """Creates zero-copy DP-rank-0 aliased arrays for local DP-rank-0 shards.

  Args:
    names: Raw flattened parameter names matching `full_arrays`.
    full_arrays: Full-mesh JAX arrays.
    dp0_mesh: Leader sub-mesh sliced at rank 0 along all replicated axes.

  Returns:
    `(dp0_state, dp0_arrays)` if the local host owns at least one DP-rank-0
    device, or `None` on multi-host workers with zero DP-rank-0 devices.
  """
  dp0_device_set = set(dp0_mesh.devices.flat)
  has_local_dp0 = any(
      s.device in dp0_device_set for s in full_arrays[0].addressable_shards
  )
  if not has_local_dp0:
    return None

  dp0_arrays: list[jax.Array] = []
  for arr in full_arrays:
    dp0_sharding = jax.sharding.NamedSharding(dp0_mesh, arr.sharding.spec)
    shard_by_dev = {
        s.device: s.data
        for s in arr.addressable_shards
        if s.device in dp0_device_set
    }
    local_arrays = [shard_by_dev[d] for d in dp0_sharding.addressable_devices]
    dp0_arrays.append(
        jax.make_array_from_single_device_arrays(
            arr.shape, dp0_sharding, local_arrays
        )
    )
  dp0_state = _build_ordered_named_state(
      names, dp0_arrays, context="aliasing DP-rank-0 weights"
  )
  return dp0_state, dp0_arrays


def _extract_dp0_proxy_state(
    names: Sequence[str],
    full_arrays: Sequence[jax.Array],
    dp0_mesh: jax.sharding.Mesh,
    chunks: Sequence[Sequence[int]],
) -> tuple[_OrderedNamedState, list[jax.Array]]:
  """Reshards full-mesh arrays onto `dp0_mesh` without touching `addressable_shards`.

  Used under Pathways (`_is_proxy=True`), where accessing `addressable_shards`
  triggers proxy disassembly ops and `raiden_ffi.multi_h2d` writes out-of-place.

  Args:
    names: Raw flattened parameter names matching `full_arrays`.
    full_arrays: Full-mesh JAX arrays.
    dp0_mesh: Leader sub-mesh sliced at rank 0 along all replicated axes.
    chunks: Index chunks bounding per-device scratch HBM during resharding.

  Returns:
    `(dp0_state, dp0_arrays)` on `dp0_mesh`.
  """
  dp0_arrays: list[jax.Array] = [None] * len(full_arrays)  # type: ignore[list-item]
  for indices in chunks:
    chunk_out = [
        jax.device_put(
            full_arrays[i],
            jax.sharding.NamedSharding(dp0_mesh, full_arrays[i].sharding.spec),
        )
        for i in indices
    ]
    jax.block_until_ready(chunk_out)
    for i, dp0_arr in zip(indices, chunk_out, strict=True):
      dp0_arrays[i] = dp0_arr

  dp0_state = _build_ordered_named_state(
      names, dp0_arrays, context="extracting DP-rank-0 proxy weights"
  )
  return dp0_state, dp0_arrays


def _build_multiprocess_global_mesh(
    local_mesh: jax.sharding.Mesh,
) -> tuple[jax.sharding.Mesh, str] | None:
  """Builds a global `(slice_dp, *local_mesh.axis_names)` mesh across McJAX hosts.

  Returns `None` unless `jax.process_count() > 1` and `local_mesh` covers
  exactly this host's `jax.local_devices()`. Every host constructs the identical
  global device grid by sorting each process's devices by
  `(local_hardware_id, id)` and applying `local_mesh`'s per-host device
  permutation so `global_mesh.devices[jax.process_index()]` matches
  `local_mesh.devices` element-for-element.

  Args:
    local_mesh: Per-host local device mesh (e.g. `TP=4, DP=1`).

  Returns:
    `(global_mesh, slice_axis_name)` or `None`.
  """
  proc_count = jax.process_count()
  if proc_count <= 1:
    return None
  local_devs = list(jax.local_devices())
  if (
      local_mesh.size != len(local_devs)
      or local_mesh.size >= jax.device_count()
  ):
    return None
  local_dev_set = set(local_devs)
  local_flat = list(local_mesh.devices.flat)
  if not all(d in local_dev_set for d in local_flat):
    return None

  def _dev_sort_key(d: jax.Device) -> tuple[int, int]:
    hw_id = getattr(d, "local_hardware_id", -1)
    return (hw_id if isinstance(hw_id, int) else -1, int(d.id))

  sorted_local = sorted(local_devs, key=_dev_sort_key)
  local_rank_of = {d: i for i, d in enumerate(sorted_local)}
  perm = [local_rank_of[d] for d in local_flat]

  by_proc: dict[int, list[jax.Device]] = {}
  for d in jax.devices():
    by_proc.setdefault(int(d.process_index), []).append(d)
  if len(by_proc) != proc_count:
    return None

  rows = []
  for p in range(proc_count):
    proc_devs = sorted(by_proc.get(p, ()), key=_dev_sort_key)
    if len(proc_devs) != len(local_flat):
      return None
    ordered = np.array([proc_devs[i] for i in perm], dtype=object).reshape(
        local_mesh.devices.shape
    )
    rows.append(ordered)

  slice_axis = "slice_dp"
  while slice_axis in local_mesh.axis_names:
    slice_axis = f"_{slice_axis}"
  global_devices = np.stack(rows, axis=0)
  global_mesh = jax.sharding.Mesh(
      global_devices, (slice_axis, *local_mesh.axis_names)
  )
  return global_mesh, slice_axis


def _wrap_local_to_global(
    local_arr: jax.Array, global_mesh: jax.sharding.Mesh
) -> jax.Array:
  """Zero-copy wraps a per-host local-mesh array onto `global_mesh`."""
  global_sharding = jax.sharding.NamedSharding(
      global_mesh, local_arr.sharding.spec
  )
  shard_by_dev = {s.device: s.data for s in local_arr.addressable_shards}
  local_shards = [shard_by_dev[d] for d in global_sharding.addressable_devices]
  return jax.make_array_from_single_device_arrays(
      local_arr.shape, global_sharding, local_shards
  )


def _unwrap_global_to_local(
    global_arr: jax.Array, local_sharding: jax.sharding.NamedSharding
) -> jax.Array:
  """Zero-copy unwraps a global-mesh array back to `local_sharding`."""
  shard_by_dev = {s.device: s.data for s in global_arr.addressable_shards}
  local_shards = [shard_by_dev[d] for d in local_sharding.addressable_devices]
  return jax.make_array_from_single_device_arrays(
      global_arr.shape, local_sharding, local_shards
  )


def _plan_chunks(
    arrays: Sequence[jax.Array], max_chunk_bytes: int
) -> list[list[int]]:
  """Groups array indices into chunks bounded by per-device shard bytes."""
  chunks: list[list[int]] = []
  current: list[int] = []
  current_bytes = 0
  for idx, arr in enumerate(arrays):
    shard_shape = arr.sharding.shard_shape(arr.shape)
    shard_bytes = math.prod(shard_shape) * arr.dtype.itemsize
    if current and current_bytes + shard_bytes > max_chunk_bytes:
      chunks.append(current)
      current = []
      current_bytes = 0
    current.append(idx)
    current_bytes += shard_bytes
  if current:
    chunks.append(current)
  return chunks


def _make_chunk_broadcast_fn(
    mesh: jax.sharding.Mesh,
    chunk_specs: tuple[jax.sharding.PartitionSpec, ...],
    replicated_axes: tuple[str, ...],
) -> Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]]:
  """Builds a JIT-compiled `shard_map` broadcast from rank 0 over `replicated_axes`."""

  def _broadcast_one(arr: jax.Array) -> jax.Array:
    is_leader = lax.axis_index(replicated_axes[0]) == 0
    for ax in replicated_axes[1:]:
      is_leader = is_leader & (lax.axis_index(ax) == 0)
    # `jnp.where` (not multiplication) ensures stale NaN/Inf on non-leader
    # ranks are masked to exact 0 before the collective sum.
    masked = jnp.where(is_leader, arr, jnp.zeros_like(arr))
    return lax.psum(masked, axis_name=replicated_axes)

  def _broadcast_chunk(
      chunk: tuple[jax.Array, ...],
  ) -> tuple[jax.Array, ...]:
    return tuple(_broadcast_one(a) for a in chunk)

  return jax.jit(
      jax.shard_map(
          _broadcast_chunk,
          mesh=mesh,
          in_specs=(chunk_specs,),
          out_specs=chunk_specs,
      )
  )


def _stitch_updated_dp0_shards(
    full_arr: jax.Array,
    dp0_arr: jax.Array,
    dp0_device_set: set[jax.Device],
) -> jax.Array:
  """Zero-copy stitches out-of-place `dp0_arr` shards into `full_arr`."""
  dp0_by_dev = {s.device: s.data for s in dp0_arr.addressable_shards}
  stitched = [
      dp0_by_dev[s.device] if s.device in dp0_device_set else s.data
      for s in full_arr.addressable_shards
  ]
  return jax.make_array_from_single_device_arrays(
      full_arr.shape, full_arr.sharding, stitched
  )


class IciBroadcastSynchronizer:
  """Destination synchronizer: Raiden to DP-rank-0, then chunked ICI broadcast.

  Wraps an inner `DestinationWeightSynchronizer` (typically
  `RaidenSynchronizer`). When bound arrays share a `NamedSharding` mesh with
  one or more replicated axes of size > 1 (e.g. `data` in `(data=D, model=TP)`),
  only DP-rank-0's existing PJRT buffers are zero-copy aliased and bound to
  `inner`. After `inner.h2d()` writes new weights into DP-rank-0 buffers, a
  chunked JIT `jax.shard_map` collective broadcasts from rank 0 to all
  replicated ranks over ICI, keeping peak per-device HBM scratch bounded by
  `max_chunk_bytes`.

  On `apply_to_sampler(sampler)`, the newly broadcast full-mesh arrays are
  installed into `sampler`, `inner` is rebound to zero-copy DP-rank-0 aliases
  of those new arrays (preserving Raiden listeners/ports for Round 2+), and the
  replaced device buffers are freed.

  When no replicated axis exists (e.g. `dp == 1`), or arrays cannot be
  uniformly broadcast on a single `NamedSharding` mesh, every call passes
  straight through to `inner` with zero overhead.
  """

  def __init__(
      self,
      inner: Any,
      *,
      max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
  ):
    if (
        isinstance(max_chunk_bytes, bool)
        or not isinstance(max_chunk_bytes, int)
        or max_chunk_bytes <= 0
    ):
      raise ValueError(
          f"max_chunk_bytes must be a positive int, got {max_chunk_bytes!r}"
      )
    self._inner = inner
    self._max_chunk_bytes = max_chunk_bytes
    self._passthrough: bool = False
    self._bound: bool = False
    self._is_proxy: bool = False
    self._is_multiprocess_local: bool = False
    self._is_dp0_host: bool = False
    self._mesh: jax.sharding.Mesh | None = None
    self._dp0_mesh: jax.sharding.Mesh | None = None
    self._dp0_device_set: set[jax.Device] = set()
    self._replicated_axes: tuple[str, ...] = ()
    self._names: list[str] = []
    self._full_arrays: list[jax.Array] = []
    self._dp0_arrays: list[jax.Array] = []
    self._pending_arrays: list[jax.Array] | None = None
    self._chunks: list[list[int]] = []
    self._chunk_fns: list[
        Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]]
    ] = []

  @property
  def job_name(self) -> str:
    return getattr(self._inner, "job_name", "ici_broadcast")

  @property
  def bound(self) -> bool:
    if self._passthrough:
      return self._inner.bound
    return self._bound

  @property
  def replicated_axes(self) -> tuple[str, ...]:
    return self._replicated_axes

  @property
  def passthrough(self) -> bool:
    return self._passthrough

  def bind(self, state: Any) -> None:
    """Binds DP-rank-0 arrays to `inner` and prepares chunked ICI broadcast."""
    self._pending_arrays = None
    is_proxy = bool(getattr(self._inner, "_is_proxy", False))

    names, arrays = weight_utils.filter_bindable(
        *weight_utils.flatten_weights(state),
        allow_proxy=is_proxy,
        label=f"{self.job_name}[ici]",
    )
    detected = detect_replicated_axes(arrays)
    if detected is None:
      # Check multi-process McJAX local-mesh mode: each host holds an
      # independent local-device replica (e.g. TP=4, DP=1 per host on a 4x4
      # slice), and host 0 broadcasts over ICI to hosts 1..P-1.
      mp_mesh = None
      if not is_proxy and arrays:
        first_sharding = getattr(arrays[0], "sharding", None)
        if isinstance(first_sharding, jax.sharding.NamedSharding) and all(
            isinstance(getattr(a, "sharding", None), jax.sharding.NamedSharding)
            and a.sharding.mesh == first_sharding.mesh
            for a in arrays
        ):
          mp_mesh = _build_multiprocess_global_mesh(first_sharding.mesh)
      if mp_mesh is None:
        self._enable_passthrough(state, reason="no replicated mesh axes")
        return
      global_mesh, slice_axis = mp_mesh
      chunks = _plan_chunks(arrays, self._max_chunk_bytes)
      self._passthrough = False
      self._is_proxy = False
      self._is_multiprocess_local = True
      self._mesh = global_mesh
      self._dp0_mesh = arrays[0].sharding.mesh
      self._dp0_device_set = set(arrays[0].sharding.mesh.devices.flat)
      self._replicated_axes = (slice_axis,)
      self._names = names
      self._full_arrays = arrays
      self._chunks = chunks
      self._chunk_fns = [
          _make_chunk_broadcast_fn(
              global_mesh,
              tuple(arrays[i].sharding.spec for i in chunk),
              (slice_axis,),
          )
          for chunk in chunks
      ]
      if jax.process_index() == 0:
        self._is_dp0_host = True
        dp0_state = _build_ordered_named_state(
            names, arrays, context="binding McJAX leader weights"
        )
        self._dp0_arrays = list(arrays)
        self._inner.bind(dp0_state)
      else:
        self._is_dp0_host = False
        self._dp0_arrays = []
      self._bound = True
      logging.info(
          "%s ICI broadcast bound %d local arrays in multi-process McJAX mode"
          " across global mesh %s (process_index=%d/%d, is_dp0_host=%s,"
          " chunks=%d, max_chunk_bytes=%d)",
          self.job_name,
          len(arrays),
          dict(global_mesh.shape),
          jax.process_index(),
          jax.process_count(),
          self._is_dp0_host,
          len(self._chunks),
          self._max_chunk_bytes,
      )
      return

    mesh, replicated_axes = detected
    dp0_mesh = _make_dp0_mesh(mesh, replicated_axes)
    chunks = _plan_chunks(arrays, self._max_chunk_bytes)

    self._passthrough = False
    self._is_proxy = is_proxy
    self._is_multiprocess_local = False
    self._mesh = mesh
    self._dp0_mesh = dp0_mesh
    self._dp0_device_set = set(dp0_mesh.devices.flat)
    self._replicated_axes = replicated_axes
    self._names = names
    self._full_arrays = arrays
    self._chunks = chunks

    if is_proxy:
      self._chunk_fns = []
      dp0_state, dp0_arrays = _extract_dp0_proxy_state(
          names, arrays, dp0_mesh, chunks
      )
      self._is_dp0_host = True
      self._dp0_arrays = dp0_arrays
      self._inner.bind(dp0_state)
    else:
      self._chunk_fns = [
          _make_chunk_broadcast_fn(
              mesh,
              tuple(arrays[i].sharding.spec for i in chunk),
              replicated_axes,
          )
          for chunk in chunks
      ]
      aliased = _alias_dp0_state(names, arrays, dp0_mesh)
      if aliased is not None:
        dp0_state, dp0_arrays = aliased
        self._is_dp0_host = True
        self._dp0_arrays = dp0_arrays
        self._inner.bind(dp0_state)
      else:
        self._is_dp0_host = False
        self._dp0_arrays = []

    self._bound = True
    dp_factor = math.prod(mesh.shape[ax] for ax in replicated_axes)
    logging.info(
        "%s ICI broadcast bound %d arrays across mesh %s: replicated_axes=%s"
        " (dp_factor=%d, proxy=%s, is_dp0_host=%s, chunks=%d,"
        " max_chunk_bytes=%d)",
        self.job_name,
        len(arrays),
        dict(mesh.shape),
        replicated_axes,
        dp_factor,
        self._is_proxy,
        self._is_dp0_host,
        len(self._chunks),
        self._max_chunk_bytes,
    )

  def _enable_passthrough(self, state: Any, *, reason: str) -> None:
    logging.info(
        "%s ICI broadcast falling back to pass-through (%s).",
        self.job_name,
        reason,
    )
    self._passthrough = True
    self._bound = False
    self._is_proxy = False
    self._is_multiprocess_local = False
    self._is_dp0_host = True
    self._mesh = None
    self._dp0_mesh = None
    self._dp0_device_set = set()
    self._replicated_axes = ()
    self._names = []
    self._full_arrays = []
    self._dp0_arrays = []
    self._chunks = []
    self._chunk_fns = []
    self._inner.bind(state)

  def h2d(
      self,
      sync_request: datatypes.WeightSyncRequest | None = None,
      **kwargs: Any,
  ) -> None:
    """Runs `inner.h2d()` on DP-rank-0, then broadcasts to all DP ranks over ICI."""
    if self._passthrough:
      self._inner.h2d(sync_request=sync_request, **kwargs)
      return
    if not self._bound:
      raise RuntimeError(f"{self.job_name}: bind() must run before h2d()")

    if self._is_dp0_host:
      self._inner.h2d(sync_request=sync_request, **kwargs)

    if self._is_proxy:
      # Pathways FFI `multi_h2d` produces new arrays on `dp0_mesh` in
      # `self._inner.arrays`; chunked `jax.device_put` broadcasts them onto the
      # full mesh over intra-slice ICI without touching `addressable_shards`.
      dp0_arrays = list(self._inner.arrays)
      if len(dp0_arrays) != len(self._full_arrays):
        raise RuntimeError(
            f"{self.job_name}: proxy inner h2d returned {len(dp0_arrays)}"
            f" arrays, expected {len(self._full_arrays)}."
        )
      self._dp0_arrays = dp0_arrays
      broadcasted_proxy: list[jax.Array] = [None] * len(dp0_arrays)  # type: ignore[list-item]
      for indices in self._chunks:
        chunk_out = [
            jax.device_put(dp0_arrays[i], self._full_arrays[i].sharding)
            for i in indices
        ]
        jax.block_until_ready(chunk_out)
        keep_ids = {id(a) for a in chunk_out}
        # Free the replaced old chunk immediately so peak extra HBM stays
        # bounded by a single chunk rather than 2x full model weights.
        weight_utils.delete_array_buffers(
            [self._full_arrays[i] for i in indices], keep_ids=keep_ids
        )
        for i, out_arr in zip(indices, chunk_out, strict=True):
          broadcasted_proxy[i] = out_arr
      self._pending_arrays = broadcasted_proxy
      return

    if self._is_multiprocess_local:
      assert self._mesh is not None
      source_local = list(self._full_arrays)
      if self._is_dp0_host:
        inner_arrays = getattr(self._inner, "arrays", None)
        if inner_arrays is not None and len(inner_arrays) == len(source_local):
          for idx, (orig_dp0, cur_dp0) in enumerate(
              zip(self._dp0_arrays, inner_arrays, strict=True)
          ):
            if cur_dp0 is not orig_dp0:
              source_local[idx] = cur_dp0
      broadcasted_local: list[jax.Array] = [None] * len(source_local)  # type: ignore[list-item]
      for indices, fn in zip(self._chunks, self._chunk_fns, strict=True):
        chunk_in_global = tuple(
            _wrap_local_to_global(source_local[i], self._mesh) for i in indices
        )
        chunk_out_global = fn(chunk_in_global)
        jax.block_until_ready(chunk_out_global)
        if self._is_dp0_host:
          # Host 0's `source_local` already holds the freshly-synced weights
          # (and C++ `WeightSynchronizer` retains native PJRT refs to them).
          # Keep `source_local` in-place and immediately free the redundant
          # collective output buffers so peak extra HBM stays <= 1 chunk.
          # Do NOT `.delete()` `chunk_in_global`: it aliases `source_local`.
          keep_ids = {id(source_local[i]) for i in indices}
          weight_utils.delete_array_buffers(chunk_out_global, keep_ids=keep_ids)
          del chunk_in_global, chunk_out_global
          for i in indices:
            broadcasted_local[i] = source_local[i]
        else:
          chunk_out_local = [
              _unwrap_global_to_local(out_global, source_local[i].sharding)
              for i, out_global in zip(indices, chunk_out_global, strict=True)
          ]
          keep_ids = {id(a) for a in chunk_out_local}
          # Free old chunk's local and global-wrapper buffers immediately so
          # peak extra HBM stays bounded by a single chunk (`<= max_chunk_bytes`).
          old_chunk = [
              *(self._full_arrays[i] for i in indices),
              *(source_local[i] for i in indices),
              *chunk_in_global,
          ]
          weight_utils.delete_array_buffers(old_chunk, keep_ids=keep_ids)
          del chunk_in_global, chunk_out_global
          for i, out_local in zip(indices, chunk_out_local, strict=True):
            broadcasted_local[i] = out_local
      self._pending_arrays = broadcasted_local
      return

    # If `inner.h2d()` replaced its arrays out-of-place rather than mutating
    # PJRT buffers in-place, zero-copy stitch the new DP-rank-0 shards into
    # `source_arrays` before the collective.
    source_arrays = list(self._full_arrays)
    if self._is_dp0_host:
      inner_arrays = getattr(self._inner, "arrays", None)
      if inner_arrays is not None and len(inner_arrays) == len(source_arrays):
        for idx, (orig_dp0, cur_dp0) in enumerate(
            zip(self._dp0_arrays, inner_arrays, strict=True)
        ):
          if cur_dp0 is not orig_dp0:
            source_arrays[idx] = _stitch_updated_dp0_shards(
                source_arrays[idx], cur_dp0, self._dp0_device_set
            )

    broadcasted: list[jax.Array] = [None] * len(source_arrays)  # type: ignore[list-item]
    for indices, fn in zip(self._chunks, self._chunk_fns, strict=True):
      chunk_in = tuple(source_arrays[i] for i in indices)
      chunk_out = fn(chunk_in)
      jax.block_until_ready(chunk_out)
      keep_ids = {id(a) for a in chunk_out}
      old_chunk = [
          *(self._full_arrays[i] for i in indices),
          *(source_arrays[i] for i in indices),
      ]
      if self._is_dp0_host and self._dp0_arrays:
        old_chunk.extend(self._dp0_arrays[i] for i in indices)
      weight_utils.delete_array_buffers(old_chunk, keep_ids=keep_ids)
      for i, out_arr in zip(indices, chunk_out, strict=True):
        broadcasted[i] = out_arr

    self._pending_arrays = broadcasted

  def apply_to_sampler(self, sampler: Any) -> None:
    """Installs broadcast arrays into `sampler` and rebinds `inner` for Round 2+."""
    if self._passthrough:
      self._inner.apply_to_sampler(sampler)
      return
    if self._pending_arrays is None:
      return

    new_arrays = self._pending_arrays
    self._pending_arrays = None

    # On native TCP, rebind `inner` to zero-copy DP-rank-0 aliases of
    # `new_arrays` BEFORE freeing the old buffers so Raiden releases its
    # references first while keeping listener ports intact. On Pathways proxy
    # mode, `_ffi_h2d()` already maintains `inner.arrays` on `dp0_mesh` and
    # re-calling `inner.bind()` would recreate FFI listener ports, so skip it.
    if self._is_dp0_host and not self._is_proxy:
      if self._is_multiprocess_local:
        if not (
            len(new_arrays) == len(self._dp0_arrays)
            and all(
                a is b for a, b in zip(new_arrays, self._dp0_arrays, strict=True)
            )
        ):
          dp0_state = _build_ordered_named_state(
              self._names, new_arrays, context="rebinding McJAX leader weights"
          )
          self._dp0_arrays = list(new_arrays)
          self._inner.bind(dp0_state)
      else:
        assert self._dp0_mesh is not None
        aliased = _alias_dp0_state(self._names, new_arrays, self._dp0_mesh)
        if aliased is None:
          raise RuntimeError(
              f"{self.job_name}: lost local DP-rank-0 shards during rebind."
          )
        dp0_state, dp0_arrays = aliased
        self._dp0_arrays = dp0_arrays
        self._inner.bind(dp0_state)

    self._full_arrays = new_arrays

    runner = getattr(sampler, "model_runner", None)
    if runner is not None:
      weight_utils.apply_to_runner(
          self.job_name,
          self._names,
          new_arrays,
          runner,
          delete_replaced_buffers=True,
      )
    else:
      weight_utils.apply_to_state(
          self.job_name,
          self._names,
          new_arrays,
          sampler.transformer_state,
          delete_replaced_buffers=True,
      )

  def abort(
      self, sync_request: datatypes.WeightSyncRequest | None = None
  ) -> None:
    """Releases any staged broadcast buffers and delegates abort to `inner`."""
    if self._pending_arrays is not None:
      weight_utils.delete_array_buffers(
          self._pending_arrays,
          keep_ids={id(a) for a in self._full_arrays},
      )
      self._pending_arrays = None
    if self._passthrough or self._is_dp0_host:
      self._inner.abort(sync_request)

  def work_unit_metadata(self) -> Any:
    """Returns DP-rank-0 metadata on leader hosts, or `[]` on non-leader hosts."""
    if self._passthrough:
      return self._inner.work_unit_metadata()
    if not self._is_dp0_host:
      return []
    return self._inner.work_unit_metadata()

  def metrics(self) -> Mapping[str, Any]:
    """Delegates transport metrics to `inner` on DP-rank-0 / pass-through hosts."""
    if self._passthrough or self._is_dp0_host:
      return self._inner.metrics()
    return {}

  def checksums(self, sample: int = 3) -> Mapping[str, float | int]:
    """Computes checksums over the latest full-mesh (post-broadcast) weights."""
    if self._passthrough:
      return self._inner.checksums(sample=sample)
    arrays = (
        self._pending_arrays
        if self._pending_arrays is not None
        else self._full_arrays
    )
    return weight_utils.compute_checksums(self._names, arrays, sample=sample)
