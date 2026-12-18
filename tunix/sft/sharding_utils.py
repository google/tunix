# Copyright 2025 Google LLC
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

"""Utilities for sharding tensors."""

import math
from typing import Tuple, TypeGuard, TypeVar

import jax
from jax.interpreters import pxla
import jax.sharding as shd
import numpy as np
from tunix.utils import sharding_utils as common_sharding_utils

_T = TypeVar("_T")

place_array_on_target = common_sharding_utils.place_array_on_target
place_arrays_on_targets = common_sharding_utils.place_arrays_on_targets


def shard_input(
    input_data: _T,
    data_sharding_axis: Tuple[str, ...],
    *,
    leading_dim_factor: int = 1,
) -> _T:
  """Shards the input data across the available devices.

  Args:
    input_data: The input data to be sharded, expected to be a TrainingInput
      dataclass.
    data_sharding_axis: The sharding axis for the input data, e.g. ("fsdp",).
    leading_dim_factor: Axis 0 of the global arrays is `leading_dim_factor`
      times as long as axis 0 of this process's input (see `get_sharding`). Pass
      `jax.process_count()` when every process holds different rows of one
      global batch, as the per-host learner does under host-local rollout. Such
      rows are never replicated, and the global shape is passed to
      `jax.make_array_from_process_local_data`, which checks that the data axis
      splits the rows across the processes. The default, 1, keeps the stock
      behavior.

  Returns:
    The sharded TrainingInput.

  Raises:
    ValueError: `leading_dim_factor` is not positive, or it is above 1 and no
      mesh is active or the rows cannot be sharded (see `get_sharding`).
  """
  if leading_dim_factor < 1:
    raise ValueError(
        f"leading_dim_factor must be positive, got {leading_dim_factor}."
    )
  mesh = pxla.thread_resources.env.physical_mesh
  if mesh.empty:
    if leading_dim_factor > 1:
      raise ValueError(
          f"shard_input with leading_dim_factor={leading_dim_factor} needs an"
          " active mesh: process-local rows must not stay unsharded."
      )
    return input_data

  pspec = shd.PartitionSpec(*data_sharding_axis)
  # Check if the input is already sharded with the target mesh to avoid
  # re-sharding.
  is_sharded = jax.tree.map(
      lambda x: isinstance(x, jax.Array)
      and hasattr(x, "sharding")
      and hasattr(x.sharding, "mesh")
      and x.sharding.mesh == mesh
      and hasattr(x.sharding, "spec")
      and x.sharding.spec == pspec,
      input_data,
  )
  if all(jax.tree.leaves(is_sharded)):
    return input_data

  # Skip sharding if the input contains globally distributed arrays that are
  # not fully addressable by the local process. Attempting to recreate them via
  # `jax.make_array_from_process_local_data` would fail with a ValueError.
  is_global = jax.tree.map(
      lambda x: isinstance(x, jax.Array) and not x.is_fully_addressable,
      input_data,
  )
  if any(jax.tree.leaves(is_global)):
    return input_data

  with jax.transfer_guard("allow"):
    return jax.tree.map(
        lambda x: _make_global_array(x, mesh, pspec, leading_dim_factor),
        input_data,
    )


def _make_global_array(
    x: jax.typing.ArrayLike,
    mesh: shd.Mesh,
    pspec: shd.PartitionSpec,
    leading_dim_factor: int,
) -> jax.Array:
  """Builds the global array of one leaf of `shard_input`'s input."""
  sharding = get_sharding(
      x, mesh=mesh, pspec=pspec, leading_dim_factor=leading_dim_factor
  )
  if leading_dim_factor == 1 or not _has_rows(x):
    return jax.make_array_from_process_local_data(sharding, x)
  # An explicit global shape makes JAX check that this process's rows are its
  # share of axis 0, so a data axis that does not split the rows across the
  # processes fails here instead of building a wrong global array.
  global_shape = (x.shape[0] * leading_dim_factor, *x.shape[1:])
  return jax.make_array_from_process_local_data(sharding, x, global_shape)


def _has_rows(x: jax.typing.ArrayLike) -> TypeGuard[np.ndarray | jax.Array]:
  """Whether `x` is an array with at least one axis."""
  return isinstance(x, (np.ndarray, jax.Array)) and x.ndim > 0


def get_sharding(
    x: jax.typing.ArrayLike,
    mesh: shd.Mesh,
    pspec: shd.PartitionSpec,
    leading_dim_factor: int = 1,
) -> shd.NamedSharding:
  """Get a sharding for a tensor given a mesh and partition spec.

  An axis can be sharded only if its size is divisible by the size of the mesh
  axes it is sharded over: the product of their sizes for a compound axis
  such as `("dp", "fsdp")`. Otherwise the tensor is replicated, unless
  `leading_dim_factor` is above 1.

  Args:
    x: The array to shard.
    mesh: The mesh.
    pspec: The partition spec to use if `x` can be sharded by it.
    leading_dim_factor: Axis 0 of the global array is `leading_dim_factor` times
      as long as axis 0 of `x`, so axis 0 is judged by `x.shape[0] *
      leading_dim_factor`. Above 1, `x` holds this process's rows and the rows
      differ between processes, so replicating `x` would be wrong: every case
      that would replicate an array with rows raises a ValueError instead.

  Returns:
    `NamedSharding(mesh, pspec)`, or a replicated sharding.

  Raises:
    ValueError: `leading_dim_factor` is not positive, or it is above 1 and `x`
      has rows that `pspec` cannot shard (an axis does not divide, axis 0 is
      not sharded, a mesh axis is missing, or `x` has too few axes).
  """
  if leading_dim_factor < 1:
    raise ValueError(
        f"leading_dim_factor must be positive, got {leading_dim_factor}."
    )
  replicated = shd.NamedSharding(mesh, shd.PartitionSpec())
  # Only shard arrays with rank > 0.
  if not _has_rows(x):
    return replicated

  def replicate_or_raise(reason: str) -> shd.NamedSharding:
    if leading_dim_factor == 1:
      return replicated
    raise ValueError(
        f"Cannot shard the rows of this process (shape {x.shape}, global axis"
        f" 0 of {x.shape[0] * leading_dim_factor} rows) with {pspec} on mesh"
        f" {dict(mesh.shape)}: {reason}. The rows differ between processes,"
        " so they must not be replicated."
    )

  # Don't shard if rank is not sufficient.
  if x.ndim < len(pspec):
    return replicate_or_raise(f"it has fewer than {len(pspec)} axes")
  if leading_dim_factor > 1 and (not pspec or pspec[0] is None):
    return replicate_or_raise("axis 0 is not sharded")

  # Check for divisibility for all sharded axes.
  global_shape = (x.shape[0] * leading_dim_factor, *x.shape[1:])
  for i, axis in enumerate(pspec):
    if axis is None:
      continue
    names = axis if isinstance(axis, tuple) else (axis,)
    for name in names:
      if name not in mesh.shape:
        return replicate_or_raise(f"the mesh has no axis {name!r}")
    axis_size = math.prod(mesh.shape[name] for name in names)
    dim = global_shape[i]
    if dim % axis_size:
      # Replicate if not evenly divisible.
      return replicate_or_raise(
          f"axis {i} of size {dim} is not divisible by {axis_size} ({axis})"
      )
  return shd.NamedSharding(mesh, pspec)
