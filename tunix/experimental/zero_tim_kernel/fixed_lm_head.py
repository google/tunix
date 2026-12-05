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
"""Fixed-contraction single-launch Pallas output head (`[M, K] @ [K, V_local]`).

The output head `[M, K] @ [K, V]` is evaluated at very different row counts `M`
by decode steps (`M <= 256`), prefill/scoring (`M == 256`), and the learner
(`M > 256`). Every output element is the same ascending `BK = 256` f32
contraction chain whatever the row block, column block, or row position
(`pallas_matmul`), so `fixed_m_lm_head_local` runs one `local_matmul` launch
over all (padded) rows:

* `M <= 256` is zero-padded to the smallest power-of-2 row bucket in
  `{8, 16, 32, 64, 128, 256}` and uses `WIDE_BLOCK_N`-column blocks with
  `WIDE_K_STEPS` `BK` sub-blocks per grid step;
* `M > 256` is zero-padded to a multiple of `WIDE_BLOCK_M = 512` (stepping down
  to `fixed_m` only when `round_up(M, fixed_m) < block_m`) and runs in one
  launch with `WIDE_BLOCK_N` columns and `WIDE_K_STEPS` `BK` sub-blocks per
  grid step.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import pallas_matmul

FIXED_M = 256
BK = model_contracts.LM_HEAD_TILE

WIDE_BLOCK_M = 512
WIDE_BLOCK_N = 1024
WIDE_K_STEPS = 4


def wide_tiles(
    m: int,
    k: int,
    *,
    fixed_m: int = FIXED_M,
    block_k: int = BK,
    block_m: int = WIDE_BLOCK_M,
    block_n: int = WIDE_BLOCK_N,
    k_steps: int = WIDE_K_STEPS,
) -> tuple[int, int, int, int]:
  """`(m_padded, block_m, block_n, k_steps)` of the single-launch head.

  Args:
    m: Rows.
    k: Contraction width (`hidden`).
    fixed_m: Largest decode / scoring row bucket.
    block_k: Contraction tile (never changed).
    block_m: Row block for `m > fixed_m`.
    block_n: Column block (bitwise neutral; the last block may be partial).
    k_steps: Upper bound on `block_k` sub-blocks per grid step; the largest
      value `<= k_steps` that divides `round_up(k, block_k) / block_k` is used.

  Returns:
    The padded row count and the tiles.
  """
  if min(m, k, fixed_m, block_k, block_m, block_n, k_steps) <= 0:
    raise ValueError(
        "wide_tiles arguments must be positive, got "
        f"{(m, k, fixed_m, block_k, block_m, block_n, k_steps)}"
    )
  if m <= fixed_m:
    m_padded, bm = pallas_matmul.adaptive_row_bucket(m, fixed_m)
  else:
    bm = fixed_m if model_contracts.round_up(m, fixed_m) < block_m else block_m
    m_padded = model_contracts.round_up(m, bm)
  k_blocks = model_contracts.round_up(k, block_k) // block_k
  ks = max(s for s in range(1, k_steps + 1) if k_blocks % s == 0)
  return m_padded, bm, block_n, ks


def canonical_local_matmul(
    contract: model_contracts.ModelContract | None = None,
    *,
    interpret: bool = False,
    transpose_rhs: bool = False,
) -> Callable[..., jax.Array]:
  """Builds the canonical `local_matmul` (`canonical_vjp` over `padded_matmul`).

  `transpose_rhs=True` runs the kernel on `W.T` (`[V_local, K]` rows, both
  minor dims contracted; bitwise identical to the `[K, V_local]` kernel). Use
  it when XLA holds the head weight column-major: the tied path's
  `embedding.T` view of a row-major `[V, D]` table, or an untied `[D, V]`
  shard whose `V / TP` is not a multiple of 128 (Qwen3's `151936 / {2, 4, 8}`,
  where TPU's default device layout is `{0, 1}`; `151936 = 1187 * 128`, so
  untied `TP = 1` is row-major). `W.T` is a bitcast
  there, removing the per-call row-major relayout copy of the weight shard
  that the `[K, N]` kernel needs. For a row-major weight it would add a
  transpose instead (`qwen3_model_canon._lm_head_weight_is_column_major`
  selects it).

  Args:
    contract: Optional model contract providing default `(block_k, block_n)`.
    interpret: Run the Pallas kernel in interpret mode (CPU tests).
    transpose_rhs: Feed the kernel `W.T` (see above).

  Returns:
    `local_matmul(x, y, *, shape_invariant_numerics=True, **tiles)`.
  """

  def local_matmul(x, y, *, shape_invariant_numerics: bool = True, **tiles):
    def forward(a, b):
      return padded_matmul.matmul(
          a,
          b,
          contract=contract,
          interpret=interpret,
          shape_invariant_numerics=shape_invariant_numerics,
          transpose_rhs=transpose_rhs,
          **tiles,
      )

    return canonical_vjp.matmul(x, y, forward=forward, contract=contract)

  return local_matmul


def fixed_m_lm_head_local(
    x_bf16: jax.Array,
    w_bf16: jax.Array,
    *,
    local_matmul: Callable[..., jax.Array] | None = None,
    fixed_m: int = FIXED_M,
    block_k: int = BK,
) -> jax.Array:
  """Runs the TP-local single-launch row-padded LM head.

  Every row count runs one `local_matmul` launch with `wide_tiles` (keeping
  `block_k` fixed so every output element executes the identical ascending
  `block_k` f32 contraction chain regardless of `M`).

  Args:
    x_bf16: `[m, hidden]` bf16 local activations.
    w_bf16: `[hidden, vocab]` bf16 local LM-head weight shard.
    local_matmul: Callable executing `[mp, hidden] @ [hidden, vocab]`. Defaults
      to `canonical_local_matmul()`.
    fixed_m: Largest decode / scoring row bucket (default `FIXED_M = 256`).
    block_k: Contraction tile size (never changed).

  Returns:
    `[m, vocab]` bf16 local logits.
  """
  if (
      x_bf16.ndim != 2
      or w_bf16.ndim != 2
      or int(x_bf16.shape[1]) != int(w_bf16.shape[0])
  ):
    raise ValueError(
        "fixed_m_lm_head_local requires 2D [M, K] @ [K, V], got "
        f"{x_bf16.shape} @ {w_bf16.shape}"
    )
  if x_bf16.dtype != jnp.bfloat16 or w_bf16.dtype != jnp.bfloat16:
    raise ValueError(
        "fixed_m_lm_head_local requires bf16 input/weight, got "
        f"{x_bf16.dtype}/{w_bf16.dtype}"
    )
  m, hidden = map(int, x_bf16.shape)
  _, vocab = map(int, w_bf16.shape)
  if m <= 0 or hidden <= 0 or vocab <= 0 or fixed_m <= 0:
    raise ValueError(
        "fixed_m_lm_head_local requires positive (M, K, V, fixed_m), got "
        f"{(m, hidden, vocab, fixed_m)}"
    )
  if local_matmul is None:
    local_matmul = canonical_local_matmul()

  mp, wide_bm, wide_bn, k_steps = wide_tiles(
      m, hidden, fixed_m=fixed_m, block_k=block_k
  )
  a_in = (
      jnp.pad(x_bf16, ((0, mp - m), (0, 0)), constant_values=0)
      if mp != m
      else x_bf16
  )
  out = local_matmul(
      a_in,
      w_bf16,
      block_m=wide_bm,
      block_n=wide_bn,
      block_k=block_k,
      k_steps=k_steps,
      shape_invariant_numerics=True,
  )
  return out[:m, :] if mp != m else out
