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
"""Router: logits, top-k selection and weight renormalisation in ONE kernel.

Contract (MoE item M1), per row `r` of `h2`:

  lg   = h2[r] . W_r                      full-K f32 dot (`wdot`)
  e    = exp(lg - max(lg))                f32, padding experts excluded
  k-th selection (k = 0 .. K-1, in order): the largest remaining `e`, the
       lowest expert index among equal values; the selected entry is removed
  s    = ((v_0 + v_1) + v_2) + ...        f32, in selection order
  w_k  = v_k / s                          f32

`w_k` equals the stock model's `softmax(lg)[k] / sum_top softmax(lg)` in exact
arithmetic (the softmax denominator cancels); the rounding is this kernel's,
the same for every row count. Everything runs inside one Pallas program per
row tile: an XLA softmax / top-k / divide was not batch-invariant at the real
geometry (1-ulp weight differences between `B=1` and `B=4` flipped bf16
outputs), because XLA's fusion and vectorisation of those ops depend on the
array shape.
"""

from __future__ import annotations

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import full_k_dot
from tunix.experimental.zero_tim_kernel import model_contracts

_ROUTER_TM = 256  # rows per program
_LANES = 128


def padded_experts(n_experts: int) -> int:
  """Router columns padded to whole lanes (padding experts never win)."""
  return model_contracts.round_up(n_experts, _LANES)


def pad_router_weight(w_router: jax.Array, n_experts: int) -> jax.Array:
  """`[D, E_pad]` bf16 router weight (`route_tile`'s layout).

  Leading dims (a stacked `[L, D, E]`) are kept.
  """
  w = w_router.astype(jnp.bfloat16)
  e_pad = padded_experts(n_experts)
  if e_pad != n_experts:
    pad = [(0, 0)] * (w.ndim - 1) + [(0, e_pad - n_experts)]
    w = jnp.pad(w, pad)
  return w


def route_tile(
    x: jax.Array,
    w: jax.Array,
    n_experts: int,
    top_k: int,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """The router arithmetic of one row tile (inside a Pallas kernel).

  Args:
    x: `[rows, D]` bf16 post-attention-norm rows (a VMEM block / slice).
    w: `[D, E_pad]` bf16 router weight (`pad_router_weight`).
    n_experts: Real experts `E` (columns past it never win).
    top_k: Experts per row.
    interpret: Pallas interpret mode.

  Returns:
    `(idx [rows, 128] int32, w [rows, 128] f32)`: lane `k < top_k` of a row
    holds its k-th expert / weight, the other lanes 0. Row-local: the bits
    do not depend on the tile's row count (the standalone `route_rows` and
    the attention-half kernel's fused tail share this function).
  """
  f32 = jnp.float32
  e_pad = int(w.shape[1])
  lg = full_k_dot.wdot(x, w, interpret=interpret)
  rows = int(lg.shape[0])
  col = lax.broadcasted_iota(jnp.int32, (rows, e_pad), 1)
  valid = col < n_experts
  lg = jnp.where(valid, lg, -jnp.inf)
  m = jnp.max(lg, axis=-1, keepdims=True)
  rem = jnp.where(valid, jnp.exp(lg - m), -1.0)  # -1 < every real e >= 0
  lane = lax.broadcasted_iota(jnp.int32, (rows, _LANES), 1)
  idx_vec = jnp.zeros((rows, _LANES), jnp.int32)
  vals = []
  s = jnp.zeros((rows, 1), f32)
  for k in range(top_k):
    v = jnp.max(rem, axis=-1, keepdims=True)
    i = jnp.min(jnp.where(rem == v, col, e_pad), axis=-1, keepdims=True)
    rem = jnp.where(col == i, -1.0, rem)
    idx_vec = jnp.where(lane == k, i, idx_vec)
    vals.append(v)
    s = s + v
  w_vec = jnp.zeros((rows, _LANES), f32)
  for k in range(top_k):
    w_vec = jnp.where(lane == k, vals[k] / s, w_vec)
  return idx_vec, w_vec


def route_rows(
    h2: jax.Array, w_router: jax.Array, top_k: int, *, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
  """`(idx [N, K] int32, w [N, K] f32)`: top-k experts and weights per row.

  Args:
    h2: `[N, D]` bf16 post-attention-norm rows.
    w_router: `[D, E]` router weight (any `E`, padded to a multiple of 128 lanes
      inside; padding experts never win).
    top_k: Experts per row.
    interpret: Pallas interpret mode.
  """
  n, d = map(int, h2.shape)
  e = int(w_router.shape[1])
  if not 0 < top_k <= min(e, _LANES):
    raise ValueError(f'top_k={top_k} with {e} experts (limit {_LANES})')
  e_pad = padded_experts(e)
  n_pad = model_contracts.round_up(n, _ROUTER_TM)
  w = pad_router_weight(w_router, e)
  x = h2.astype(jnp.bfloat16)
  if n_pad != n:
    x = jnp.pad(x, ((0, n_pad - n), (0, 0)))
  f32 = jnp.float32

  def kernel(x_ref, w_ref, idx_ref, w_out_ref):
    idx_ref[...], w_out_ref[...] = route_tile(
        x_ref[...], w_ref[...], e, top_k, interpret=interpret
    )

  idx, wv = pl.pallas_call(
      kernel,
      out_shape=(
          jax.ShapeDtypeStruct((n_pad, _LANES), jnp.int32),
          jax.ShapeDtypeStruct((n_pad, _LANES), f32),
      ),
      grid=(n_pad // _ROUTER_TM,),
      in_specs=[
          pl.BlockSpec((_ROUTER_TM, d), lambda i: (i, 0)),
          pl.BlockSpec((d, e_pad), lambda i: (0, 0)),
      ],
      out_specs=(
          pl.BlockSpec((_ROUTER_TM, _LANES), lambda i: (i, 0)),
          pl.BlockSpec((_ROUTER_TM, _LANES), lambda i: (i, 0)),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel',),
          vmem_limit_bytes=(
              None if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
          ),
          shape_invariant_numerics=True,
      ),
      interpret=interpret,
      name=f'zerotim_moe_router_d{d}_e{e_pad}_k{top_k}',
  )(x, w)
  return idx[:n, :top_k], wv[:n, :top_k]
