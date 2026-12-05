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

Implements fixed-order `canon_sum`, `canon_cumsum`, and `canon_div`.
`canon_dot_general` and `canon_ragged_dot_general` remain stubs implemented in
follow-up CLs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
from jax import lax
from jax import numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_hijax.utils import sum_utils


def canon_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: Any,
    precision: Any = None,
    preferred_element_type: Any = None,
    **params: Any,
) -> jax.Array:
  """Stub for canonical ``lax.dot_general``."""
  del params
  return lax.dot_general(
      lhs,
      rhs,
      dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
  )


def canon_ragged_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    ragged_dot_dimension_numbers: Any,
    precision: Any = None,
    preferred_element_type: Any = None,
    **params: Any,
) -> jax.Array:
  """Stub for canonical ``lax.ragged_dot_general``."""
  return lax.ragged_dot_general(
      lhs,
      rhs,
      group_sizes,
      ragged_dot_dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      group_offset=params.get('group_offset'),
      out_sharding=params.get('out_sharding'),
  )


def canon_sum(
    x: jax.Array,
    *,
    axes: Sequence[int] | None = None,
    **params: Any,
) -> jax.Array:
  """Sums inexact ``x`` over ``axes`` in a fixed order, else ``lax.reduce_sum``."""
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.reduce_sum_p.bind(
        x,
        axes=(x.ndim - 1,) if axes is None else tuple(axes),
        **params,
    )
  out = sum_utils.fixed_order_sum(x, axes=axes)
  out_sharding = params.get('out_sharding')
  if out_sharding is not None:
    out = lax.with_sharding_constraint(out, out_sharding)
  return out


def canon_cumsum(
    x: jax.Array, *, axis: int, reverse: bool = False, **params: Any
) -> jax.Array:
  """``lax.cumsum`` in a fixed order (an associative scan), for inexact ``x``.

  XLA lowers ``cumsum`` per program (e.g. a reduce-window whose tiling depends
  on the shape); ``lax.associative_scan`` is a fixed graph of elementwise adds,
  so every element is summed the same way whatever the other axes' sizes.
  """
  del params
  if axis < -x.ndim or axis >= x.ndim:
    raise ValueError(f'axis {axis} is out of bounds for array of ndim {x.ndim}')
  axis = axis + x.ndim if axis < 0 else axis
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.cumsum_p.bind(x, axis=axis, reverse=reverse)
  return lax.associative_scan(lax.add, x, reverse=reverse, axis=axis)


def canon_div(x: jax.Array, d: jax.Array | np.ndarray | float) -> jax.Array:
  """Returns ``x / d`` with ``d`` hidden behind ``lax.optimization_barrier`` for inexact ``x``.

  Prevents XLA from rewriting ``x / c`` as ``x * (1 / c)`` differently between
  programs (e.g. constant-folded vs. runtime divisor).
  """
  d_arr = jnp.asarray(d, dtype=x.dtype)
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.div(x, d_arr)
  return lax.div(x, lax.optimization_barrier(d_arr))
