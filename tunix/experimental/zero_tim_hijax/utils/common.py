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
"""Mesh, sharding-spec, and interpreter value helpers shared by canonical ops.

Meshes have Auto axes only; ``active_mesh`` raises on an Explicit axis.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import typing
from typing import Any

import jax
from jax import core
from jax.interpreters import pxla
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_hijax.utils import sharding_utils

# The jaxpr types: `jax.core.Atom` is `Var | Literal`, a jaxpr's operands.
# (`jax.extend.core`, which names Jaxpr/JaxprEqn, is not visible to tunix.)
Atom = jax.core.Atom
Var = typing.get_args(jax.core.Atom)[0]
Jaxpr = Any  # jax.extend.core.Jaxpr
JaxprEqn = Any  # jax.extend.core.JaxprEqn
Mesh = jax.sharding.Mesh | jax.sharding.AbstractMesh
Spec = Sequence[Any] | P


class TrackedVal:
  """Wraps a traced or concrete value with transpose provenance and sharding.

  ``transpose_of`` optionally records that ``val`` is ``transpose(src, perm)``
  as ``(src, perm)``, so a consumer that can take a permuted operand (e.g. a
  canonical dot) can read ``src`` directly and let XLA drop the transpose
  rather than materialize it (a full copy of e.g. an embedding table).

  ``spec`` optionally records the last known ``PartitionSpec`` (as a tuple
  padded to ``val.ndim``) from ``jit`` inputs or ``sharding_constraint`` ops.
  TODO(yatlas): Remove trace-time sharding propagation (`spec` and its helpers)
  once `jax.experimental.custom_partitioning` is supported on OSS `libtpu`.
  """

  def __init__(
      self,
      val: Any,
      transpose_of: tuple[TrackedVal, tuple[int, ...]] | None = None,
      spec: tuple[Any, ...] | None = None,
  ):
    self.val = val
    self.transpose_of = transpose_of
    self.spec = spec if spec is not None else sharding_utils.spec_from_val(val)


def normalize_axes(axes: Sequence[int], ndim: int) -> tuple[int, ...]:
  """Returns ``axes`` validated and normalized into sorted unique non-negative ints."""
  seen: set[int] = set()
  for a in axes:
    if a < -ndim or a >= ndim:
      raise ValueError(f'axis {a} is out of bounds for array of ndim {ndim}')
    norm = a + ndim if a < 0 else a
    if norm in seen:
      raise ValueError(f'duplicate axis {a} in axes={tuple(axes)}')
    seen.add(norm)
  return tuple(sorted(seen))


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
    def _find_jaxpr_mesh(jp: Any) -> Mesh | None:
      for eqn in jp.eqns:
        for key in ('mesh', 'ctx_mesh'):
          eqn_mesh = eqn.params.get(key)
          if (
              isinstance(eqn_mesh, (jax.sharding.Mesh, jax.sharding.AbstractMesh))
              and not eqn_mesh.empty
          ):
            return eqn_mesh
        eqn_mesh = getattr(eqn.params.get('sharding'), 'mesh', None)
        if (
            isinstance(eqn_mesh, (jax.sharding.Mesh, jax.sharding.AbstractMesh))
            and not eqn_mesh.empty
        ):
          return eqn_mesh
        for key in ('in_shardings', 'out_shardings'):
          for shd in eqn.params.get(key, ()) or ():
            eqn_mesh = getattr(shd, 'mesh', None)
            if (
                isinstance(
                    eqn_mesh, (jax.sharding.Mesh, jax.sharding.AbstractMesh)
                )
                and not eqn_mesh.empty
            ):
              return eqn_mesh
        for key in ('jaxpr', 'call_jaxpr', 'body_jaxpr', 'cond_jaxpr'):
          sub = eqn.params.get(key)
          sub_jp = getattr(sub, 'jaxpr', sub)
          if hasattr(sub_jp, 'eqns'):
            found = _find_jaxpr_mesh(sub_jp)
            if found is not None:
              return found
        for branch in eqn.params.get('branches', ()) or ():
          sub_jp = getattr(branch, 'jaxpr', branch)
          if hasattr(sub_jp, 'eqns'):
            found = _find_jaxpr_mesh(sub_jp)
            if found is not None:
              return found
      return None

    found_mesh = _find_jaxpr_mesh(jaxpr)
    if found_mesh is not None:
      mesh = found_mesh
  if jax.sharding.AxisType.Explicit in mesh.axis_types:
    raise ValueError(
        'The canonical ops need a mesh with Auto axes only, got axis types'
        f' {dict(zip(mesh.axis_names, mesh.axis_types))}.'
    )
  if not any(t == jax.sharding.AxisType.Auto for t in mesh.axis_types):
    return jax.sharding.AbstractMesh((), ())
  return mesh
