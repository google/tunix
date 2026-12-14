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
"""Full-K f32-accumulated dot shared by the Zero-TIM kernels.

Part of the numerics contract: changing anything here changes bits.
"""

from __future__ import annotations

import jax
from jax import lax
import jax.numpy as jnp

# Interpret mode evaluates every dot on fixed 8-row slabs (see `wdot`).
INTERPRET_ROWS = 8

# `dot_general` dimensions of `a @ b.T`.
_NT_DIMS = (((1,), (1,)), ((), ()))


def wdot(
    a: jax.Array, b: jax.Array, *, interpret: bool, nt: bool = False
) -> jax.Array:
  """f32-accumulated dot (`a @ b`, or `a @ b.T` when `nt`).

  On TPU this is one full-K MXU dot, whose rows are bitwise independent of the
  row count (`probe_test`). In interpret mode XLA:CPU's GEMM picks its
  blocking from the operand shapes, so the same row can round differently
  when the dot has 8 vs 288 rows. Evaluating every dot on fixed 8-row slabs
  gives each row the same GEMM shape in every mode, so CPU runs keep the
  L1/L2 invariants (CPU numerics never match the MXU anyway).

  Args:
    a: `[M, K]` left operand.
    b: `[K, N]` right operand (`[N, K]` when `nt`).
    interpret: Pallas interpret mode: evaluate on `INTERPRET_ROWS`-row slabs
      when `M` is a larger multiple of it.
    nt: Contract with `b` transposed (`a @ b.T`).

  Returns:
    `[M, N]` f32.
  """

  def dot(x):
    if nt:
      return lax.dot_general(x, b, _NT_DIMS, preferred_element_type=jnp.float32)
    return jnp.dot(x, b, preferred_element_type=jnp.float32)

  m = int(a.shape[0])
  if not interpret or m <= INTERPRET_ROWS or m % INTERPRET_ROWS:
    return dot(a)
  n = int(b.shape[0] if nt else b.shape[1])

  def body(i, out):
    r0 = i * INTERPRET_ROWS
    slab = lax.dynamic_slice_in_dim(a, r0, INTERPRET_ROWS, axis=0)
    return lax.dynamic_update_slice_in_dim(out, dot(slab), r0, axis=0)

  return lax.fori_loop(
      0, m // INTERPRET_ROWS, body, jnp.zeros((m, n), jnp.float32)
  )
