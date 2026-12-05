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
"""A fixed-order sum over arbitrary axes (e.g. RMSNorm's, log-softmax's).

Root cause (R5, per-program reduction trees): XLA picks a reduction's
summation order per fusion, so the same ``jnp.sum`` rounds differently in two
programs (the sampler's decode step and the trainer's prefill, a chunked and
an unchunked scoring pass, or an 8-row and a 256-row batch).

Invariance contract: ``fixed_order_sum`` returns, for each unreduced slice, bits
that depend only on that slice's values and the static widths of the summed
axes -- never on the unreduced batch shape, the surrounding program, or the
fusion XLA picks. It spells the order out as an O(log n) pairwise tree of
slice-adds (``tree_sum``), peeling odd trailing elements into a carry at each
halving step. XLA does not reassociate floating-point adds, so the written order
is the executed one.
"""

from __future__ import annotations

from collections.abc import Sequence
import functools

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_hijax.utils import common


def _normalize_axes(axes: Sequence[int], ndim: int) -> tuple[int, ...]:
  """Validates and normalizes ``axes`` into sorted unique non-negative ints."""
  seen: set[int] = set()
  for a in axes:
    if a < -ndim or a >= ndim:
      raise ValueError(f"axis {a} is out of bounds for array of ndim {ndim}")
    norm = a + ndim if a < 0 else a
    if norm in seen:
      raise ValueError(f"duplicate axis {a} in axes={tuple(axes)}")
    seen.add(norm)
  return tuple(sorted(seen))


def tree_sum(x: jax.Array, axis: int = -1) -> jax.Array:
  """Sums over ``axis`` as an O(log n) pairwise tree of slice-adds.

  The declared order: while the length ``n > 1``, if ``n`` is odd peel the last
  element into ``carry``, then halve ``n`` by adding the second half to the
  first; finally add ``carry`` (if any).

  Args:
    x: The array.
    axis: The axis to sum; it is kept with size 1.

  Returns:
    The sum, with ``axis`` of size 1.
  """
  n = x.shape[axis]
  if n == 0:
    raise ValueError("tree_sum requires a non-empty axis")
  carry: jax.Array | None = None
  while n > 1:
    if n % 2:
      odd = jax.lax.slice_in_dim(x, n - 1, n, axis=axis)
      carry = odd if carry is None else carry + odd
    n //= 2
    x = jax.lax.slice_in_dim(x, 0, n, axis=axis) + jax.lax.slice_in_dim(
        x, n, 2 * n, axis=axis
    )
  return x if carry is None else x + carry


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def _fixed_order_sum(
    in_shape: tuple[int, ...], axes: tuple[int, ...], x: jax.Array
) -> jax.Array:
  del in_shape
  for ax in reversed(axes):
    x = jnp.squeeze(tree_sum(x, axis=ax), axis=ax)
  return x


def _fixed_order_sum_fwd(
    in_shape: tuple[int, ...], axes: tuple[int, ...], x: jax.Array
) -> tuple[jax.Array, None]:
  return _fixed_order_sum(in_shape, axes, x), None


def _fixed_order_sum_bwd(
    in_shape: tuple[int, ...], axes: tuple[int, ...], _: None, g: jax.Array
) -> tuple[jax.Array]:
  for ax in axes:
    g = jnp.expand_dims(g, axis=ax)
  return (jnp.broadcast_to(g, in_shape),)


_fixed_order_sum.defvjp(_fixed_order_sum_fwd, _fixed_order_sum_bwd)


def fixed_order_sum(
    x: jax.Array,
    axes: Sequence[int] | None = None,
) -> jax.Array:
  """Sums ``x`` over ``axes`` in ``tree_sum``'s order.

  The gradient is the plain broadcast of the sum's gradient: differentiating
  through the slices would add a tree of pads to the backward pass.

  On a mesh the reduced axes are constrained to be unsharded first: otherwise
  GSPMD runs every tree level of a sharded axis (e.g. an activation's
  embedding dim over FSDP) as a collective-permute.  Only data movement
  differs, so the bits do not.

  Args:
    x: The array to sum.
    axes: Axes to sum over; defaults to the last axis ``(x.ndim - 1,)``.

  Returns:
    The sum over ``axes``, in ``x``'s dtype.
  """
  if axes is None:
    if x.ndim < 1:
      raise ValueError("fixed_order_sum requires rank >= 1 when axes is None")
    norm_axes = (x.ndim - 1,)
  else:
    norm_axes = _normalize_axes(axes, x.ndim)
  if not norm_axes:
    return x
  axes_set = set(norm_axes)
  if any(x.shape[a] == 0 for a in norm_axes):
    out_shape = tuple(d for i, d in enumerate(x.shape) if i not in axes_set)
    return jnp.zeros(out_shape, dtype=x.dtype)
  mesh = common.active_mesh(jax.typeof(x))
  if not mesh.empty:
    spec = P(
        *(None if d in axes_set else P.UNCONSTRAINED for d in range(x.ndim))
    )
    x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, spec))
  return _fixed_order_sum(x.shape, norm_axes, x)
