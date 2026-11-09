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
"""Mesh, sharding-spec, and transpose-folding helpers shared by canonical ops.

Meshes have Auto axes only: Shardy propagates operand shardings into the
``custom_partitioning`` ops (``sharded_dot``, ``ragged_dot_utils``,
``sharded_embed_lookup``).  ``active_mesh`` raises on an Explicit axis.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import typing
from typing import Any

import jax
from jax import core
from jax import lax
from jax.interpreters import pxla
from jax.sharding import PartitionSpec as P

Var, Literal = typing.get_args(jax.core.Atom)
Mesh = jax.sharding.Mesh | jax.sharding.AbstractMesh
Spec = Sequence[Any] | P


class TrackedVal:
  """Wraps a traced or concrete value with optional transpose provenance.

  ``transpose_of`` optionally records that ``val`` is ``transpose(src, perm)``
  as ``(src, perm)``, so a consumer that can take a permuted operand (e.g. a
  canonical dot) can read ``src`` directly and let XLA drop the transpose
  rather than materialize it (a full copy of e.g. an embedding table).
  """

  def __init__(
      self,
      val: Any,
      transpose_of: tuple[TrackedVal, tuple[int, ...]] | None = None,
  ):
    self.val = val
    self.transpose_of = transpose_of


class Env(dict):
  """Jaxpr variable environment that also wraps ``Literal`` atoms on lookup."""

  def __getitem__(self, key: Any) -> TrackedVal:
    if isinstance(key, Var):
      return super().__getitem__(key)
    return TrackedVal(key.val)


def spec_axes(entry: Any) -> tuple[str, ...]:
  """A spec entry's mesh axes: None -> (), 'a' -> ('a',), ('a', 'b') as is."""
  if entry is None:
    return ()
  return tuple(entry) if isinstance(entry, (tuple, list)) else (entry,)


def spec_entry(axes: Sequence[str]) -> Any:
  """The spec entry for `axes` (the inverse of `spec_axes`)."""
  axes = tuple(axes)
  if not axes:
    return None
  return axes[0] if len(axes) == 1 else axes


def axes_size(mesh: Any, axes: Sequence[str]) -> int:
  """The number of chips `axes` span on `mesh`."""
  return math.prod(mesh.shape[a] for a in axes)


def pad_spec(spec: Spec, ndim: int) -> tuple[Any, ...]:
  """Returns ``spec``'s entries, padded with None (or cut) to ``ndim``."""
  parts = tuple(spec)
  return (parts + (None,) * ndim)[:ndim]


def reshape_transpose_of(
    x: TrackedVal, out_shape: Sequence[int]
) -> tuple[TrackedVal, tuple[int, ...]] | None:
  """``x.transpose_of`` carried across ``reshape(x, out_shape)``, if it can be.

  If ``x`` is ``transpose(src, perm)`` and the reshape only merges runs of
  ``x``'s axes that are consecutive and in order in ``src`` (e.g. a model's
  ``transpose(w, (0, 3, 1, 2)).reshape(e, d, 2 * h)``), the result is
  ``transpose(reshape(src, ...), perm2)`` with the same runs merged in
  ``src`` (a free reshape). Returns that ``(reshaped src, perm2)``, else None.

  Args:
    x: the reshape's operand.
    out_shape: the reshape's result shape.
  """
  if x.transpose_of is None:
    return None
  src, perm = x.transpose_of
  x_shape = tuple(jax.typeof(x.val).shape)
  out_shape = tuple(out_shape)
  # Group x's axes into runs, one per output axis (merges only).
  groups, i = [], 0
  for size in out_shape:
    run, prod = [], 1
    while i < len(x_shape) and (prod < size or not run):
      run.append(i)
      prod *= x_shape[i]
      i += 1
    if prod != size:
      return None
    groups.append(run)
  if i != len(x_shape):
    return None
  src_runs = [[perm[a] for a in run] for run in groups]
  if any(r != list(range(r[0], r[0] + len(r))) for r in src_runs):
    return None
  order = sorted(range(len(groups)), key=lambda j: src_runs[j][0])
  src_shape = tuple(jax.typeof(src.val).shape)
  new_src_shape = tuple(
      math.prod(src_shape[a] for a in src_runs[j]) for j in order
  )
  new_src = TrackedVal(lax.reshape(src.val, new_src_shape))
  return new_src, tuple(order.index(j) for j in range(len(groups)))


def fold_transpose(
    x: TrackedVal, contracting: Sequence[int], batch: Sequence[int]
) -> tuple[TrackedVal, tuple[int, ...], tuple[int, ...]]:
  """Reads a ``dot_general`` operand through the transpose that produced it.

  If ``x`` is ``transpose(src, perm)``, returns ``src`` with ``contracting``
  and ``batch`` mapped onto ``src``'s axes, provided the free axes keep their
  relative order (so ``dot_general``'s output layout is unchanged). Otherwise
  returns ``x`` and the axes unchanged.

  Args:
    x: a ``dot_general`` operand.
    contracting: ``x``'s contracting axes.
    batch: ``x``'s batch axes.

  Returns:
    ``(operand, contracting, batch)`` to use in place of ``x``'s.
  """
  contracting, batch = tuple(contracting), tuple(batch)
  if x.transpose_of is None:
    return x, contracting, batch
  src, perm = x.transpose_of
  # XLA TPU stores an array whose minor axis is not whole 128-lane tiles
  # minor-axis-first, which makes the transpose free and reading `src`
  # (Pallas takes row-major operands) a copy; keep the transpose then.
  src_aval = jax.typeof(src.val)
  if src_aval.ndim and src_aval.shape[-1] % 128:
    return x, contracting, batch
  free = [perm[d] for d in range(len(perm)) if d not in (*contracting, *batch)]
  if free != sorted(free):
    return x, contracting, batch
  return (
      src,
      tuple(perm[d] for d in contracting),
      tuple(perm[d] for d in batch),
  )


def sanitize_spec_for_shape(
    shape: tuple[int, ...], spec: Spec, mesh: Mesh
) -> P:
  """Drops sharding axes that are absent from ``mesh`` or do not divide ``shape``."""
  specs = []
  for i, ax in enumerate(spec):
    if i >= len(shape) or ax is None:
      specs.append(None)
    elif isinstance(ax, tuple):
      valid = tuple(a for a in ax if a in mesh.shape)
      size = math.prod(mesh.shape[a] for a in valid)
      specs.append(valid if valid and shape[i] % size == 0 else None)
    else:
      specs.append(
          ax if ax in mesh.shape and shape[i] % mesh.shape[ax] == 0 else None
      )
  return P(*specs)


def active_mesh(
    *avals: core.ShapedArray,
    jaxpr: Any = None,
) -> Mesh:
  """Returns the mesh the canonical ops run on, which must have Auto axes.

  Checks operand avals, the ambient abstract mesh, the legacy `with mesh:`
  physical mesh, and (if provided) any concrete `Mesh` embedded in `jaxpr`.

  Args:
    *avals: operand avals; the first one on a mesh gives the mesh.
    jaxpr: optional jaxpr whose equations are searched if no ambient mesh is
      active.

  Raises:
    ValueError: if the mesh has an Explicit axis.
  """
  ctx_mesh = jax.sharding.get_abstract_mesh()
  mesh: Mesh = ctx_mesh
  for a in avals:
    a_mesh = a.sharding.mesh
    if not a_mesh.empty and (
        ctx_mesh.empty or a_mesh.axis_types == ctx_mesh.axis_types
    ):
      mesh = a_mesh
      break
  if mesh.empty:
    # The legacy `with mesh:` context, which `RLEngine` runs the models under.
    phys_mesh = pxla.thread_resources.env.physical_mesh
    if not phys_mesh.empty:
      mesh = phys_mesh
  if mesh.empty and jaxpr is not None:
    for eqn in jaxpr.eqns:
      eqn_mesh = eqn.params.get('mesh')
      if isinstance(eqn_mesh, jax.sharding.Mesh) and not eqn_mesh.empty:
        mesh = eqn_mesh
        break
      eqn_mesh = getattr(eqn.params.get('sharding'), 'mesh', None)
      if isinstance(eqn_mesh, jax.sharding.Mesh) and not eqn_mesh.empty:
        mesh = eqn_mesh
        break
  if jax.sharding.AxisType.Explicit in mesh.axis_types:
    raise ValueError(
        'The canonical ops need a mesh with Auto axes only, got axis types'
        f' {dict(zip(mesh.axis_names, mesh.axis_types))}.'
    )
  return mesh
