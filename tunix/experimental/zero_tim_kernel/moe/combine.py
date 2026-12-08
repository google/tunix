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
"""Combine: fixed-order weighted sum of the expert outputs plus the residual.

Contract (MoE item M3): `s = w_0 y_0; s = s + w_1 y_1; ...` over the top-k
slots in rank order (slot 0 = highest routing probability), every product
and sum in f32 with the bf16 expert outputs upcast exactly; then
`out = bf16(x_mid + s)`, the dense layer's `bf16(x_mid + down)` rounding
point. A Pallas kernel (not XLA) so the op sequence per row cannot depend on
the fusion decisions XLA makes for different row counts.
"""

from __future__ import annotations

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import model_contracts

_COMBINE_TM = 256


def combine(
    x_mid: jax.Array,
    y_slots: jax.Array,
    w: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
  """`bf16(x_mid + sum_k w[:, k] * y_slots[k])` in slot order.

  Args:
    x_mid: `[N, D]` f32 residual after attention.
    y_slots: `[K, N, D]` bf16 expert outputs per top-k slot.
    w: `[N, K]` f32 routing weights per slot.
    interpret: Pallas interpret mode.

  Returns:
    `[N, D]` bf16 layer output rows.
  """
  n, d = map(int, x_mid.shape)
  k = int(y_slots.shape[0])
  # Double-buffered `(tm, d)` f32 + `(k, tm, d)` bf16 + `(tm, d)` bf16 blocks
  # exceed the 16 MiB default scoped VMEM limit once `grid > 1` (22 MiB at
  # `tm=256, k=8, d=2048`); set `vmem_limit_bytes` and halve `tm` on wider rows.
  tm = (
      128 if 2 * (k + 3) * _COMBINE_TM * d * 2 > 32 * (1 << 20) else _COMBINE_TM
  )
  n_pad = model_contracts.round_up(n, tm)
  # Routing weights in a lane-dense block: lane k of row r is w[r, k].
  w_pad = jnp.zeros((n_pad, 128), jnp.float32).at[:n, :k].set(w)
  xm = x_mid.astype(jnp.float32)
  ys = y_slots.astype(jnp.bfloat16)
  if n_pad != n:
    xm = jnp.pad(xm, ((0, n_pad - n), (0, 0)))
    ys = jnp.pad(ys, ((0, 0), (0, n_pad - n), (0, 0)))

  def kernel(x_ref, y_ref, w_ref, out_ref):
    s = w_ref[:, 0:1] * y_ref[0].astype(jnp.float32)
    for j in range(1, k):
      s = s + w_ref[:, j : j + 1] * y_ref[j].astype(jnp.float32)
    out_ref[...] = (x_ref[...] + s).astype(jnp.bfloat16)

  out = pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((n_pad, d), jnp.bfloat16),
      grid=(n_pad // tm,),
      in_specs=[
          pl.BlockSpec((tm, d), lambda i: (i, 0)),
          pl.BlockSpec((k, tm, d), lambda i: (0, i, 0)),
          pl.BlockSpec((tm, 128), lambda i: (i, 0)),
      ],
      out_specs=pl.BlockSpec((tm, d), lambda i: (i, 0)),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel',),
          vmem_limit_bytes=(
              None if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
          ),
          shape_invariant_numerics=True,
      ),
      interpret=interpret,
      name=f'zerotim_moe_combine_k{k}_d{d}',
  )(xm, ys, w_pad)
  return out[:n]
