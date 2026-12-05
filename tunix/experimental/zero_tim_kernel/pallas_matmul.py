# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fixed-tile, batch-invariant Pallas TPU matmul.

Why this kernel exists: XLA's `jnp.dot` picks a different tiling/reduction
strategy per operand shape, so the value of one output row depends on `M` (the
number of rows in the batch). Decode (`M=1..8`) and prefill/scoring (`M=bucket`)
therefore disagree by a few ULPs. This kernel fixes the per-element contraction
order: every output element is `sum_q x[i, q*BK:(q+1)*BK] @
y[q*BK:(q+1)*BK, j]` accumulated left-to-right in `f32` over `q` and rounded to
`bf16` exactly once, independently of `M`, of the row position, and of the
contents of any other row. `block_m` / `block_n` only choose which output tile a
program writes, so they are bitwise neutral; `block_k` is the only tile that
enters the numerics and is never changed by `tile_policy`.
"""

from __future__ import annotations

import os

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

MIN_BLOCK_M = 8
BM = 128
BN = 256
BK = 256
CONTRACT_TILES = frozenset({(BM, BN, BK), (128, 128, 128)})
CONTRACT_NK_TILES = frozenset({(BN, BK), (128, 128)})
BLOCK_N_CANDIDATES = (1024, 1280, 640, 512)
INPUT_FUSION_ENV = "CANON_PALLAS_INPUT_FUSION"


def adaptive_row_bucket(m: int, default_bm: int = BM) -> tuple[int, int]:
  """Returns `(m_padded, block_m)` using power-of-2 row buckets for small `m`.

  For `m < default_bm`, selects the smallest power-of-2 bucket in
  `[MIN_BLOCK_M, default_bm)` that is `>= m` (aligned to TPU VREG sublanes
  `MIN_BLOCK_M = 8`), avoiding padding small decode batches all the way to `128`
  or `256`. Because rows are independent in the matmul contraction, `block_m`
  is bitwise neutral. For `m >= default_bm` (or when the next power of 2 reaches
  `default_bm`), rounds `m` up to a multiple of `default_bm`.

  Args:
    m: Semantic row count (`> 0`).
    default_bm: Target row block/chunk size for full batches (`> 0`).

  Returns:
    `(m_padded, block_m)`.
  """
  if m <= 0 or default_bm <= 0:
    raise ValueError(
        "adaptive_row_bucket requires positive (m, default_bm), got "
        f"{(m, default_bm)}"
    )
  if default_bm >= MIN_BLOCK_M and m < default_bm:
    bucket = max(MIN_BLOCK_M, 1 << (m - 1).bit_length())
    if bucket < default_bm:
      return bucket, bucket
  mp = ((m + default_bm - 1) // default_bm) * default_bm
  return mp, default_bm


def tile_policy(
    m: int, k: int, n: int, tiles: tuple[int, int, int] = (BM, BN, BK)
) -> tuple[int, int, int]:
  """Returns `(block_m, block_n, block_k)` for an `[m, k] @ [k, n]` bf16 matmul.

  `block_m` is promoted from `BM` (`128`) to `256` when `m % 256 == 0` (smaller
  adaptive decode `block_m` values are preserved); `block_n` is promoted to the
  first candidate in `BLOCK_N_CANDIDATES` dividing `n`; `block_k` is kept
  unchanged so the per-element accumulation order never changes.

  Args:
    m: Rows of the left operand.
    k: Contracted extent (unused; kept for signature parity).
    n: Columns of the right operand.
    tiles: The caller's `(block_m, block_n, block_k)`.

  Returns:
    The `(block_m, block_n, block_k)` the kernel runs with.
  """
  del k
  block_m, block_n, block_k = tiles
  if block_m == BM and m % 256 == 0:
    block_m = 256
  for candidate in BLOCK_N_CANDIDATES:
    if n % candidate == 0:
      block_n = candidate
      break
  return block_m, block_n, block_k


def input_fusion_enabled() -> bool:
  """Whether Pallas producer (input) fusion is requested (compile-only knob)."""
  return os.environ.get(INPUT_FUSION_ENV, "") == "1"


def matmul(
    x,
    y,
    *,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    block_m: int = BM,
    block_n: int = BN,
    block_k: int = BK,
    ragged_n: bool = False,
    rhs_transposed: bool = False,
    k_steps: int = 1,
    vmem_limit_bytes: int | None = None,
):
  """Computes `bf16 [M, K] @ [K, N]` with fixed `BM/BN/BK` and `f32` accumulation.

  Args:
    x: `bf16 [M, K]`; `M % block_m == 0` and `K % (block_k * k_steps) == 0`.
    y: `bf16 [K, N]`, or `bf16 [N, K]` (`y.T` of the right operand) when
      `rhs_transposed`.
    interpret: Run the kernel in Pallas interpret mode (CPU tests).
    shape_invariant_numerics: Mosaic shape-invariant numerics flag.
    block_m: Row tile (bitwise neutral).
    block_n: Column tile (bitwise neutral).
    block_k: Contraction tile (fixes the accumulation order).
    ragged_n: Allow `N % block_n != 0`: the last column block is partial (Pallas
      pads its out-of-bounds `y` lanes with unspecified values and discards its
      out-of-bounds stores). Output column `j` only reads column `j` of `y`, so
      the in-bounds columns are bitwise the result on `y` zero-padded to a
      multiple of `block_n`, without materializing the pad. `K` is never ragged:
      out-of-bounds contraction lanes would enter every sum.
    rhs_transposed: `y` is `[N, K]`: each step reads a `[block_n, block_k]` tile
      of it and contracts both minor dims, i.e. the same per-element products
      and the same `block_k`-step f32 accumulation as the `[K, N]` form (bitwise
      equal on TPU, asserted by the TPU model fingerprints; interpret-mode CPU
      dots may reorder products within a tile, so CPU tests assert bitwise
      equality on exact bf16 operands). Lets a caller whose weight is
      column-major (for XLA's layout assignment) pass `w.T` as a free bitcast
      instead of paying a row-major relayout copy of `w` per call.
    k_steps: Contraction sub-blocks per grid step. A step loads a `k_steps *
      block_k` slab of `x` / `y` and adds its `block_k` sub-block products to
      the f32 accumulator one by one in ascending order, i.e. the exact
      `k_steps=1` chain `((acc + p_0) + p_1) + ...` with `k_steps` times fewer
      grid steps (and DMA descriptors) per output tile. `block_k`, the only tile
      that enters the numerics, is unchanged.
    vmem_limit_bytes: Optional Mosaic scoped-VMEM limit for wide tiles.

  Returns:
    `bf16 [M, N]`.
  """
  if x.ndim != 2 or y.ndim != 2:
    raise ValueError(
        f"pallas_matmul expects rank-2 inputs, got {x.shape}, {y.shape} "
    )
  m, k = map(int, x.shape)
  if rhs_transposed:
    n, ky = map(int, y.shape)
  else:
    ky, n = map(int, y.shape)
  if k != ky:
    raise ValueError(f"pallas_matmul contracted dimensions differ: {k} vs {ky}")
  if x.dtype != jnp.bfloat16 or y.dtype != jnp.bfloat16:
    raise ValueError(
        f"pallas_matmul requires bf16 inputs, got {x.dtype}, {y.dtype} "
    )
  is_adaptive_small_m = (
      MIN_BLOCK_M <= block_m < BM
      and block_m % MIN_BLOCK_M == 0
      and block_m == m
      and (block_n, block_k) in CONTRACT_NK_TILES
  )
  if (block_m, block_n, block_k) in CONTRACT_TILES or is_adaptive_small_m:
    # A ragged `N` picks its tiles like the zero-padded `N` it replaces.
    n_tiled = pl.cdiv(n, block_n) * block_n if ragged_n else n
    block_m, block_n, block_k = tile_policy(
        m, k, n_tiled, (block_m, block_n, block_k)
    )
  if min(block_m, block_n, block_k, k_steps) <= 0:
    raise ValueError("pallas_matmul block sizes must be positive")
  k_slab = block_k * k_steps
  if m % block_m or (n % block_n and not ragged_n) or k % k_slab:
    raise ValueError(
        "pallas_matmul shape must divide BM/BN/BK*k_steps="
        f"{block_m}/{block_n}/{block_k}*{k_steps}, got {(m, k, n)}"
    )

  def _step(x_blk, y_blk):
    if rhs_transposed:
      return jax.lax.dot_general(
          x_blk,
          y_blk,
          (((1,), (1,)), ((), ())),
          precision=jax.lax.Precision.DEFAULT,
          preferred_element_type=jnp.float32,
      )
    return jnp.dot(
        x_blk,
        y_blk,
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )

  def _kernel(x_ref, y_ref, out_ref, acc_ref):
    @pl.when(pl.program_id(2) == 0)
    def _init():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    if k_steps == 1:
      acc_ref[...] = acc_ref[...] + _step(x_ref[...], y_ref[...])
    else:
      # Ascending `block_k` sub-blocks, one f32 add each (the `k_steps=1`
      # chain).
      for s in range(k_steps):
        cols = pl.ds(s * block_k, block_k)
        y_blk = y_ref[:, cols] if rhs_transposed else y_ref[cols, :]
        acc_ref[...] = acc_ref[...] + _step(x_ref[:, cols], y_blk)

    @pl.when(pl.program_id(2) == pl.num_programs(2) - 1)
    def _finalize():
      out_ref[...] = acc_ref[...].astype(out_ref.dtype)

  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_m, k_slab), lambda i, _j, q: (i, q)),
              pl.BlockSpec((block_n, k_slab), lambda _i, j, q: (j, q))
              if rhs_transposed
              else pl.BlockSpec((k_slab, block_n), lambda _i, j, q: (q, j)),
          ],
          out_specs=pl.BlockSpec((block_m, block_n), lambda i, j, _q: (i, j)),
          grid=(m // block_m, pl.cdiv(n, block_n), k // k_slab),
          scratch_shapes=[pltpu.VMEM((block_m, block_n), jnp.float32)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          allow_input_fusion=(
              (True, True) if input_fusion_enabled() else (False, False)
          ),
          shape_invariant_numerics=shape_invariant_numerics,
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      interpret=interpret,
      name=(
          f"canon_matmul{'_nt' if rhs_transposed else ''}"
          f"_bm{block_m}_bn{block_n}_bk{block_k}"
          + (f"_ks{k_steps}" if k_steps != 1 else "")
      ),
  )(x, y)
