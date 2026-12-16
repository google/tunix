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
"""Canonical primitives for Zero-TIM.

* ``canon_dot_general``: canonical contractions (implemented in ``canon_dot.py``);
* ``canon_ragged_dot_general``: grouped (MoE expert) matmul stub;
* ``canon_sum``: canonical fixed-order sum;
* ``canon_cumsum``: canonical fixed-order cumulative sum;
* ``canon_div``: canonical elementwise division.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
from jax import core
from jax import lax
from jax import numpy as jnp
from jax.experimental import hijax
from jax.experimental import xla_metadata
import numpy as np
from tunix.experimental.zero_tim_hijax import canon_dot
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import sharding_utils
from tunix.experimental.zero_tim_hijax.utils import sum_utils


def canon_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
    *,
    out_sharding: (
        jax.sharding.Sharding | jax.sharding.PartitionSpec | None
    ) = None,
    lhs_spec: common.Spec | None = None,
    rhs_spec: common.Spec | None = None,
) -> jax.Array:
  """Returns the canonical general dot contraction of ``lhs`` and ``rhs``."""
  return canon_dot.canon_dot_general(
      lhs,
      rhs,
      dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      out_sharding=out_sharding,
      lhs_spec=lhs_spec,
      rhs_spec=rhs_spec,
      sum_fn=canon_sum,
  )


def canon_ragged_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    ragged_dot_dimension_numbers: Any,
    precision: Any = None,
    preferred_element_type: Any = None,
    group_offset: jax.Array | None = None,
    out_sharding: Any = None,
    **params: Any,
) -> jax.Array:
  """Stub for canonical ``lax.ragged_dot_general``."""
  del params
  return lax.ragged_dot_general(
      lhs,
      rhs,
      group_sizes,
      ragged_dot_dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      group_offset=group_offset,
      out_sharding=out_sharding,
  )


class _CanonSum(hijax.HiPrim):
  """Canonical sum primitive with fixed forward reduction order."""

  def __init__(
      self,
      x_aval: core.ShapedArray,
      *,
      axes: tuple[int, ...],
      x_spec: common.Spec | None = None,
  ):
    axes_set = set(axes)
    out_shape = tuple(d for i, d in enumerate(x_aval.shape) if i not in axes_set)
    mesh = common.active_mesh(x_aval)
    self.in_avals = (x_aval,)
    self.out_aval = x_aval.update(shape=out_shape)
    self.axes = axes
    self.x_spec = sharding_utils.normalize_spec(x_spec, x_aval.ndim)
    self.mesh = mesh if not mesh.empty else None
    self.params = dict(axes=self.axes, x_spec=self.x_spec, mesh=self.mesh)
    super().__init__()

  def expand(self, *args: jax.Array) -> jax.Array:
    (x,) = args
    # Forward passes lower to `sum_utils.fixed_order_sum` (streaming Pallas 1D
    # reduction on TPU, sharded via `shard_map` when the reduced axis is
    # sharded).
    with xla_metadata.set_xla_metadata(allow_excess_precision=False):
      return sum_utils.fixed_order_sum(
          x, axes=self.axes, x_spec=self.x_spec, mesh=self.mesh
      )

  def jvp(
      self,
      primals: tuple[jax.Array],
      tangents: tuple[jax.Array | hijax.Zero],
  ) -> tuple[jax.Array, jax.Array | hijax.Zero]:
    (x,), (t,) = primals, tangents
    out = self(x)
    # JVP/VJP/transpose use native XLA `jnp.sum` / broadcast.
    if isinstance(t, hijax.Zero):
      return out, hijax.Zero(self.out_aval.to_tangent_aval())
    return out, jnp.sum(t, axis=self.axes)

  lin, linearized = hijax.linearize_from_jvp

  def vjp_fwd(
      self, nzs_in: tuple[bool, ...], /, *args: jax.Array
  ) -> tuple[jax.Array, tuple[()]]:
    del nzs_in
    (x,) = args
    return self(x), ()

  def vjp_bwd_retval(
      self, res: tuple[()], g: jax.Array | hijax.Zero
  ) -> tuple[jax.Array | hijax.Zero]:
    del res
    if isinstance(g, hijax.Zero):
      return (hijax.Zero(self.in_avals[0].to_ct_aval()),)
    return (
        jnp.broadcast_to(
            jnp.expand_dims(g, self.axes), self.in_avals[0].shape
        ),
    )

  def transpose(
      self, out_ct: jax.Array | hijax.Zero, *maybe_accums: Any
  ) -> None:
    (accum,) = maybe_accums
    if not isinstance(out_ct, hijax.Zero) and hasattr(accum, 'accum'):
      accum.accum(
          jnp.broadcast_to(
              jnp.expand_dims(out_ct, self.axes), self.in_avals[0].shape
          )
      )

  def batch(
      self, axis_data: Any, args: tuple[jax.Array], dims: tuple[int | None]
  ) -> tuple[jax.Array, int | None]:
    (x,), (d,) = args, dims
    if d is None:
      return self(x), None

    shifted_axes = tuple(a + (1 if a >= d else 0) for a in self.axes)
    spmd_name = axis_data.spmd_name
    batch_axis = common.spec_entry(
        common.spec_axes(
            spmd_name
            if spmd_name is not None
            else axis_data.explicit_mesh_axis
        )
    )
    x_spec = None
    if self.x_spec is not None or batch_axis is not None:
      base_spec = (
          self.x_spec
          if self.x_spec is not None
          else (None,) * self.in_avals[0].ndim
      )
      x_spec = base_spec[:d] + (batch_axis,) + base_spec[d:]

    out = canon_sum(x, axes=shifted_axes, x_spec=x_spec)
    out_d = d - sum(1 for a in self.axes if a < d)

    return out, out_d


def canon_sum(
    x: jax.Array,
    *,
    axes: Sequence[int] | None = None,
    x_spec: common.Spec | None = None,
    out_sharding: (
        jax.sharding.Sharding | jax.sharding.PartitionSpec | None
    ) = None,
    **params: Any,
) -> jax.Array:
  """Returns the canonical sum of ``x`` over ``axes``."""
  if axes is None:
    if x.ndim < 1:
      raise ValueError('canon_sum requires rank >= 1 when axes is None')
    norm_axes = (x.ndim - 1,)
  else:
    norm_axes = common.normalize_axes(axes, x.ndim)

  if (
      isinstance(out_sharding, jax.sharding.NamedSharding)
      and out_sharding.mesh.empty
  ):
    out_sharding = None

  if not jnp.issubdtype(x.dtype, jnp.inexact):
    # `zero_tim_hijax` only supports `Auto` meshes, where `reduce_sum_p` ignores
    # `out_sharding` during lowering; bind with `None` and apply any constraint
    # via `with_sharding_constraint` below to match the inexact path.
    out = lax.reduce_sum_p.bind(x, axes=norm_axes, out_sharding=None, **params)
  else:
    out = _CanonSum(jax.typeof(x), axes=norm_axes, x_spec=x_spec)(x)

  if out_sharding is not None:
    out = lax.with_sharding_constraint(out, out_sharding)
  return out


def canon_cumsum(
    x: jax.Array, *, axis: int, reverse: bool = False, **params: Any
) -> jax.Array:
  """Returns the canonical cumulative sum of ``x`` along ``axis``."""
  del params
  # `lax.associative_scan(..., reverse=True)` requires a non-negative axis.
  (axis,) = common.normalize_axes((axis,), x.ndim)
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.cumsum(x, axis=axis, reverse=reverse)

  # XLA lowers `cumsum` per program (e.g. a reduce-window whose tiling depends
  # on the shape); `lax.associative_scan` is a fixed graph of elementwise adds,
  # so every element is summed the same way regardless of other axes' sizes.
  return lax.associative_scan(lax.add, x, reverse=reverse, axis=axis)


def canon_div(x: jax.Array, d: jax.Array | np.ndarray | float) -> jax.Array:
  """Returns the canonical elementwise quotient ``x / d``."""
  d_arr = jnp.asarray(d, dtype=x.dtype)
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.div(x, d_arr)

  # Hide `d_arr` behind an optimization barrier so XLA does not rewrite `x / c`
  # as `x * (1 / c)` differently between programs (e.g. constant vs. runtime).
  return lax.div(x, lax.optimization_barrier(d_arr))
