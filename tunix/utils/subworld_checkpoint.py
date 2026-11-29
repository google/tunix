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

"""Orbax checkpointing on a subset of the processes of a shared JAX world.

When trainer and rollout processes share one `jax.distributed` runtime (e.g.
for TPU ICI weight sync), only the trainer processes checkpoint. Orbax barriers
and primary-host decisions default to every process of the world, which
deadlocks on rollout processes that never enter Orbax. Scope them to the
trainer processes by passing `multiprocessing_options(...)` to Orbax v0 objects
and `configure_v1_context(...)` to the Orbax v1 `Context`.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import jax
from orbax.checkpoint import v1 as ocp_v1


def mesh_process_indices(mesh: jax.sharding.Mesh | None) -> frozenset[int]:
  """Returns the JAX process indices owning at least one device in `mesh`.

  Args:
    mesh: Target JAX mesh, or None when no mesh is available.

  Returns:
    Frozenset of integer process indices (empty if `mesh` is None).
  """
  if mesh is None:
    return frozenset()
  return frozenset(int(d.process_index) for d in mesh.devices.flat)


def state_process_indices(state: Any) -> frozenset[int]:
  """Returns the JAX process indices owning the `jax.Array` leaves of `state`.

  Args:
    state: PyTree such as `nnx.state(model)`; non-array leaves are ignored.

  Returns:
    Frozenset of integer process indices owning the arrays in `state`.
  """
  return frozenset(
      int(d.process_index)
      for leaf in jax.tree_util.tree_leaves(state)
      if isinstance(leaf, jax.Array)
      for d in leaf.sharding.device_set
  )


def is_subworld(active_processes: Collection[int] | None) -> bool:
  """Returns whether `active_processes` is a strict subset of this JAX world.

  Args:
    active_processes: Participating process indices, or None for the full world.

  Returns:
    True iff `jax.process_count() > 1` and `active_processes` is a non-empty
    strict subset of the JAX world.
  """
  if not active_processes:
    return False
  world_size = jax.process_count()
  if world_size <= 1:
    return False
  return len(frozenset(int(p) for p in active_processes)) < world_size


def _validated_processes(active_processes: Collection[int]) -> set[int]:
  """Validates `active_processes` and returns them as a set of ints."""
  procs = {int(p) for p in active_processes}
  if not procs:
    raise ValueError("active_processes must be non-empty.")
  if jax.process_index() not in procs:
    raise ValueError(
        f"Current JAX process {jax.process_index()} is not in"
        f" active_processes={sorted(procs)}."
    )
  return procs


def multiprocessing_options(
    active_processes: Collection[int],
    *,
    barrier_sync_key_prefix: str | None = None,
) -> ocp_v1.options.MultiprocessingOptions:
  """Returns Orbax v1 `MultiprocessingOptions` scoped to `active_processes`.

  Use `.v0()` for the Orbax v0 API.

  Args:
    active_processes: Participating `jax.process_index()` values, including
      this process.
    barrier_sync_key_prefix: Optional prefix for Orbax barrier keys.

  Returns:
    Options scoped to `active_processes`, with the smallest as `primary_host`.

  Raises:
    ValueError: If `active_processes` is empty or omits this process.
  """
  procs = _validated_processes(active_processes)
  return ocp_v1.options.MultiprocessingOptions(
      primary_host=min(procs),
      active_processes=procs,
      barrier_sync_key_prefix=barrier_sync_key_prefix,
  )


def configure_v1_context(
    context: ocp_v1.Context,
    active_processes: Collection[int] | None,
) -> ocp_v1.Context:
  """Returns a v1 `Context` scoped to `active_processes` when in a sub-world.

  Args:
    context: Base Orbax v1 `Context`.
    active_processes: Participating process indices, or None for the full world.

  Returns:
    `context` unchanged when not in a sub-world, otherwise a child `Context`
    with `primary_host` and `active_processes` scoped to `active_processes`.

  Raises:
    ValueError: If in a sub-world and `active_processes` omits this process.
  """
  if active_processes is None or not is_subworld(active_processes):
    return context
  procs = _validated_processes(active_processes)
  # The child copies every option of `context`, the barrier prefix included.
  scoped = ocp_v1.Context(context)
  scoped.multiprocessing.primary_host = min(procs)
  scoped.multiprocessing.active_processes = procs
  return scoped
