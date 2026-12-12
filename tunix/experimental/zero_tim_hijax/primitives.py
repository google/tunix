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
"""Stubbed canonical primitives for Zero-TIM.

Implemented in the follow-up CLs (dense contractions, sums, divisions, and
grouped MoE matmuls).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
from jax import lax
from jax import numpy as jnp
import numpy as np


def canon_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: Any,
    precision: Any = None,
    preferred_element_type: Any = None,
    **params: Any,
) -> jax.Array:
  """Stub for canonical ``lax.dot_general``."""
  return lax.dot_general(
      lhs,
      rhs,
      dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      out_sharding=params.get('out_sharding'),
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


def canon_sum(
    x: jax.Array,
    *,
    axes: Sequence[int] | None = None,
    x_spec: Any = None,
    **params: Any,
) -> jax.Array:
  """Stub for canonical last-axis ``lax.reduce_sum``."""
  del x_spec
  norm_axes = (x.ndim - 1,) if axes is None else tuple(axes)
  return lax.reduce_sum_p.bind(x, axes=norm_axes, **params)


def canon_cumsum(
    x: jax.Array, *, axis: int, reverse: bool = False, **params: Any
) -> jax.Array:
  """Stub for canonical ``lax.cumsum``."""
  del params
  return lax.cumsum_p.bind(x, axis=axis, reverse=reverse)


def canon_div(x: jax.Array, d: jax.Array | np.ndarray | float) -> jax.Array:
  """Stub for canonical division."""
  return lax.div(x, jnp.asarray(d, dtype=x.dtype))
