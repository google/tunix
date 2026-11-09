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
"""Fixed-order cross-chip reductions (Zero-TIM "R1", with "R3" rounding).

Root cause: when a weight is sharded over its contraction axis (FSDP shards
K of every Gemma 4 projection; TP shards K of ``down``, the attention output
and ``per_layer_projection``), every chip holds a partial of the output, and
GSPMD sums the partials in an order -- and a precision -- it picks per
program.  bf16 addition is not associative, so the sampler and the trainer
(different programs) round the same token differently.  This module spells
the sum out:

* ``tree_sum``: power-of-two partials are summed by the fixed adjacent-pair
  tree ``((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))``;
* ``ordered_sum``: the same tree for a power-of-two count, else a left fold
  ``((p0 + p1) + p2) + ...`` -- always in axis-index order;
* ``fixed_order_gather_sum``: one all-gather, then ``ordered_sum`` on every
  chip (a split contraction's sub-trees).

The association order pins *what* is added; ``rounded_add`` pins the rounding
of every step (R3): XLA may otherwise keep a chain of bf16 additions in f32
(``--xla_allow_excess_precision``) in one program and round between them in
another, e.g. where a collective separates the additions.  Each addition is
done in f32 and rounded with ``lax.reduce_precision`` (``hard_round``), which
the algebraic simplifier cannot remove, so the result is the strict-flag
bits under either flag setting.  f32 partials add as-is.

Everything here runs per chip over a named mesh axis (inside a
``custom_partitioning`` body or ``shard_map``).
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
from jax import lax
import jax.numpy as jnp


def hard_round(x: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
  """``x.astype(dtype)`` through a rounding point XLA cannot simplify away.

  A ``convert`` to bf16 whose consumer upcasts again may be elided under
  ``--xla_allow_excess_precision=true``; ``lax.reduce_precision(x, 8, 7)`` is
  the same round-to-nearest-even written as arithmetic, so the rounding
  happens where it is written in every program.  f32 (and wider) targets are a
  plain ``astype``.  Other narrow floats are rejected: ``reduce_precision``
  flushes their subnormals, so it would not match ``astype``.

  Args:
    x: A floating-point array.
    dtype: bf16, or a floating-point dtype of at least 32 bits.

  Returns:
    ``x`` rounded to ``dtype``.

  Raises:
    ValueError: If ``dtype`` is neither bf16 nor a >= 32-bit float.
  """
  dtype = jnp.dtype(dtype)
  if not jnp.issubdtype(dtype, jnp.floating):
    raise ValueError(f"hard_round needs a floating-point dtype, got {dtype}")
  if dtype.itemsize >= 4:
    return x.astype(dtype)
  if dtype != jnp.bfloat16:
    raise ValueError(
        f"hard_round supports bf16 and >= 32-bit floats, got {dtype}"
    )
  info = jnp.finfo(dtype)
  rounded = lax.reduce_precision(
      x.astype(jnp.float32), exponent_bits=info.nexp, mantissa_bits=info.nmant
  )
  return rounded.astype(dtype)


def rounded_add(a: jax.Array, b: jax.Array) -> jax.Array:
  """Returns ``a + b`` computed in f32 and rounded to ``a.dtype``.

  The addition of every fixed-order sum here.  For f32 operands it is a plain
  ``+`` (an f32 chain has no narrower rounding point to pin).

  Args:
    a: An array.
    b: An array of the same shape and dtype.

  Raises:
    ValueError: On a shape or dtype mismatch.
  """
  if a.shape != b.shape or a.dtype != b.dtype:
    raise ValueError(
        f"rounded_add needs equal shapes and dtypes, got {a.shape} {a.dtype}"
        f" and {b.shape} {b.dtype}"
    )
  if a.dtype == jnp.float32:
    return a + b
  return hard_round(a.astype(jnp.float32) + b.astype(jnp.float32), a.dtype)


def tree_sum(parts: Sequence[jax.Array]) -> jax.Array:
  """Sums ``parts`` (a power-of-two count) by the fixed adjacent-pair tree.

  Args:
    parts: The partials, in axis-index order.

  Returns:
    ``((p0 + p1) + (p2 + p3)) + ...``, every addition a ``rounded_add``.

  Raises:
    ValueError: On an empty or non-power-of-two count.
  """
  parts = list(parts)
  if not parts or len(parts) & (len(parts) - 1):
    raise ValueError(f"Need a power-of-two number of parts, got {len(parts)}.")
  return jax.tree.reduce_associative(rounded_add, parts)


def ordered_sum(ordered: jax.Array) -> jax.Array:
  """Sums ``ordered``'s leading axis in a fixed order, rounding every addition.

  ``tree_sum``'s tree for power-of-two counts (so S chips' sub-trees complete
  the canonical K-block tree); a left fold otherwise.

  Args:
    ordered: ``[S, ...]`` per-shard partials in axis-index order.

  Returns:
    The ``[...]`` sum.

  Raises:
    ValueError: If ``ordered`` has no leading axis or it is empty.
  """
  if ordered.ndim < 1 or ordered.shape[0] < 1:
    raise ValueError(
        f"ordered_sum needs [S, ...] partials, got {ordered.shape}"
    )
  parts = [ordered[k] for k in range(ordered.shape[0])]
  if len(parts) & (len(parts) - 1) == 0:
    return tree_sum(parts)
  acc = parts[0]
  for p in parts[1:]:
    acc = rounded_add(acc, p)
  return acc


def fixed_order_gather_sum(
    partial: jax.Array, axis_name: str | tuple[str, ...]
) -> jax.Array:
  """All-gathers ``partial`` over ``axis_name`` and sums it by ``ordered_sum``.

  Call inside ``shard_map`` or ``custom_partitioning``.  The gathered partials
  are put in axis-index order explicitly (by sorting on the gathered axis
  indices), so the sum is the same on every chip and in every program, for any
  axis size.

  Args:
    partial: This chip's partial.
    axis_name: The mesh axis (or tuple of axes) to reduce over.

  Returns:
    The sum, identical on every chip.
  """
  gathered = lax.all_gather(partial, axis_name=axis_name, axis=0, tiled=False)
  j = lax.axis_index(axis_name)
  order = lax.all_gather(j, axis_name=axis_name, axis=0, tiled=False)
  return ordered_sum(gathered[jnp.argsort(order)])
