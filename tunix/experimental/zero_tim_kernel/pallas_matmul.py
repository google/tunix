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
therefore disagree by a few ULPs.

Contraction model:
  1. Load `[block_m, block_k]` and `[block_k, block_n]` DMA blocks into VMEM.
  2. Compute `dot_k`-wide dot products along `K`.
  3. Partition `K` into `k_groups` groups, accumulating each group left-to-right
     in `f32` and rounding to `out_dtype` at the group boundary.
  4. Reduce the `k_groups` group sums in an in-order balanced binary tree
     (`k_groups=1` is plain left-to-right accumulation).

`block_m`, `block_n`, and `block_k` are bitwise neutral; `dot_k` and `k_groups`
fix the numerics.
"""

from __future__ import annotations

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
_SUPPORTED_DTYPES = frozenset(
    {jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)}
)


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
  """Returns `(block_m, block_n, dot_k)` for an `[m, k] @ [k, n]` bf16 matmul.

  `block_m` is promoted from `BM` (`128`) to `256` when `m % 256 == 0` (smaller
  adaptive decode `block_m` values are preserved); `block_n` is promoted to the
  first candidate in `BLOCK_N_CANDIDATES` dividing `n`; `dot_k` is kept
  unchanged so the per-element accumulation order never changes.

  Args:
    m: Rows of the left operand.
    k: Contracted extent (unused; kept for signature parity).
    n: Columns of the right operand.
    tiles: The caller's `(block_m, block_n, dot_k)`.

  Returns:
    The `(block_m, block_n, dot_k)` the kernel runs with.
  """
  del k
  block_m, block_n, dot_k = tiles
  if block_m == BM and m % 256 == 0:
    block_m = 256
  for candidate in BLOCK_N_CANDIDATES:
    if n % candidate == 0:
      block_n = candidate
      break
  return block_m, block_n, dot_k


def _is_power_of_two(n: int) -> bool:
  return n >= 1 and (n & (n - 1)) == 0


def matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    block_m: int = BM,
    block_n: int = BN,
    block_k: int = BK,
    dot_k: int = BK,
    k_groups: int = 1,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    ragged_n: bool = False,
    rhs_transposed: bool = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """Computes `lhs @ rhs` (or `lhs @ rhs.T`) with fixed K contraction order.

  Args:
    lhs: `[M, K]` (`bf16` or `f32`); `M % block_m == 0` and `K % block_k == 0`.
      Contractions use `lax.Precision.DEFAULT` with `f32` accumulation (matching
      JAX's default TPU `jnp.dot` precision for both `bf16` and `f32`).
    rhs: `[K, N]`, or `[N, K]` (`rhs.T` of the right operand) when
      `rhs_transposed`. Must match `lhs.dtype`.
    interpret: Run the kernel in Pallas interpret mode (CPU tests).
    shape_invariant_numerics: Mosaic shape-invariant numerics flag.
    block_m: Block size along the M (token/row) dimension.
    block_n: Block size along the N (output) dimension.
    block_k: Block size along the K (contracting) dimension; must be a multiple
      of `dot_k`.
    dot_k: Contraction sub-block size along the K dimension (fixes the
      accumulation granularity).
    k_groups: Power-of-two number of `K` leaves combined in balanced binary-tree
      order (default `1`, plain left-to-right accumulation). Each leaf
      accumulates in `f32` and rounds to `out_dtype` before the tree reduction.
    out_dtype: Output dtype (`bf16` or `f32`; default `bf16`).
    ragged_n: Allow `N % block_n != 0`: the last column block is partial (Pallas
      pads its out-of-bounds `rhs` lanes with unspecified values and discards its
      out-of-bounds stores). `K` is never ragged.
    rhs_transposed: `rhs` is `[N, K]`: reads `[block_n, block_k]` blocks and
      contracts both minor dims, avoiding an HBM relayout copy of `rhs.T`.
    vmem_limit_bytes: Optional Mosaic scoped-VMEM limit for wide blocks.

  Returns:
    `[M, N]` array of dtype `out_dtype`.
  """
  if lhs.ndim != 2 or rhs.ndim != 2:
    raise ValueError(
        f"pallas_matmul expects rank-2 inputs, got {lhs.shape}, {rhs.shape}"
    )
  # TODO(yatlas): Support mixed lhs/rhs dtypes (e.g. bf16 x f32) and FP8.
  if lhs.dtype != rhs.dtype or jnp.dtype(lhs.dtype) not in _SUPPORTED_DTYPES:
    raise ValueError(
        "pallas_matmul requires matching bf16 or f32 inputs, got "
        f"{lhs.dtype}, {rhs.dtype}"
    )
  out_dtype = jnp.dtype(out_dtype)
  if out_dtype not in _SUPPORTED_DTYPES:
    raise ValueError(
        f"pallas_matmul requires bf16 or f32 out_dtype, got {out_dtype}"
    )

  m, k = map(int, lhs.shape)
  if rhs_transposed:
    n, k_rhs = map(int, rhs.shape)
  else:
    k_rhs, n = map(int, rhs.shape)
  if k != k_rhs:
    raise ValueError(
        f"pallas_matmul contracted dimensions differ: {k} vs {k_rhs}"
    )

  is_adaptive_small_m = (
      MIN_BLOCK_M <= block_m < BM
      and block_m % MIN_BLOCK_M == 0
      and block_m == m
      and (block_n, dot_k) in CONTRACT_NK_TILES
  )
  if (block_m, block_n, dot_k) in CONTRACT_TILES or is_adaptive_small_m:
    # A ragged `N` picks its tiles like the zero-padded `N` it replaces.
    n_tiled = pl.cdiv(n, block_n) * block_n if ragged_n else n
    block_m, block_n, dot_k = tile_policy(
        m, k, n_tiled, (block_m, block_n, dot_k)
    )

  if min(block_m, block_n, block_k, dot_k) <= 0:
    raise ValueError("pallas_matmul block sizes must be positive")
  if not _is_power_of_two(k_groups):
    raise ValueError(
        f"pallas_matmul requires power-of-two k_groups, got {k_groups}"
    )
  if block_k % dot_k:
    raise ValueError(
        f"pallas_matmul block_k ({block_k}) must divide evenly by dot_k"
        f" ({dot_k})"
    )
  if m % block_m or (n % block_n and not ragged_n) or k % block_k:
    raise ValueError(
        "pallas_matmul shape must divide block_m/block_n/block_k="
        f"{block_m}/{block_n}/{block_k}, got {(m, k, n)}"
    )
  if k % k_groups:
    raise ValueError(
        f"pallas_matmul K ({k}) must divide evenly by k_groups ({k_groups})"
    )
  group_k = k // k_groups
  if group_k % block_k:
    raise ValueError(
        f"pallas_matmul group_k ({group_k}) must be a multiple of block_k"
        f" ({block_k})"
    )

  blocks_per_group = group_k // block_k
  dots_per_block = block_k // dot_k
  num_levels = (k_groups - 1).bit_length()

  def _dot(lhs_blk, rhs_blk):
    if rhs_transposed:
      return jax.lax.dot_general(
          lhs_blk,
          rhs_blk,
          (((1,), (1,)), ((), ())),
          precision=jax.lax.Precision.DEFAULT,
          preferred_element_type=jnp.float32,
      )
    return jnp.dot(
        lhs_blk,
        rhs_blk,
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )

  def _tree_reduce_step(new_node_ref, stack_refs, step_idx):
    """Streaming balanced binary-tree sum across sequential `step_idx` steps.

    Equivalent to `jax.tree.reduce_associative(add, [p_0, ..., p_{N-1}])`, e.g.
    for N=8: `(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)))`.

    `stack_refs[d]` holds the pending left-child subtree of size `2**d` until
    its right sibling arrives; `new_node_ref` carries the active subtree up the
    tree.
    """
    for d, stack_ref in enumerate(stack_refs):
      span = 1 << d
      node_done = (step_idx + 1) % span == 0
      is_right_child = (step_idx // span) % 2 == 1

      @pl.when(node_done & ~is_right_child)
      def _(stack_ref=stack_ref):
        stack_ref[...] = new_node_ref[...]

      @pl.when(node_done & is_right_child)
      def _(stack_ref=stack_ref):
        new_node_ref[...] = (
            stack_ref[...].astype(jnp.float32)
            + new_node_ref[...].astype(jnp.float32)
        ).astype(new_node_ref.dtype)

  def _kernel(lhs_ref, rhs_ref, out_ref, acc_ref, *stack_refs):
    q = pl.program_id(2)

    @pl.when(q % blocks_per_group == 0)
    def _init_group():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    # Ascending `dot_k` sub-blocks, one f32 add each (the `dots_per_block=1`
    # chain).
    for s in range(dots_per_block):
      k_slice = pl.ds(s * dot_k, dot_k)
      rhs_blk = rhs_ref[:, k_slice] if rhs_transposed else rhs_ref[k_slice, :]
      acc_ref[...] = acc_ref[...] + _dot(lhs_ref[:, k_slice], rhs_blk)

    @pl.when(q % blocks_per_group == blocks_per_group - 1)
    def _finish_group():
      out_ref[...] = acc_ref[...].astype(out_ref.dtype)

      # When a group finishes, insert it as a node in the reduction tree.
      _tree_reduce_step(out_ref, stack_refs, q // blocks_per_group)

  scratch_shapes = [pltpu.VMEM((block_m, block_n), jnp.float32)] + [
      pltpu.VMEM((block_m, block_n), out_dtype) for _ in range(num_levels)
  ]
  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_m, block_k), lambda i, _j, q: (i, q)),
              pl.BlockSpec((block_n, block_k), lambda _i, j, q: (j, q))
              if rhs_transposed
              else pl.BlockSpec((block_k, block_n), lambda _i, j, q: (q, j)),
          ],
          out_specs=pl.BlockSpec((block_m, block_n), lambda i, j, _q: (i, j)),
          grid=(m // block_m, pl.cdiv(n, block_n), k // block_k),
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          allow_input_fusion=(False, False),
          shape_invariant_numerics=shape_invariant_numerics,
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      interpret=interpret,
      name=(
          f"canon_matmul{'_nt' if rhs_transposed else ''}"
          f"_bm{block_m}_bn{block_n}_bk{dot_k}"
          + (f"_ks{dots_per_block}" if dots_per_block != 1 else "")
          + (f"_kg{k_groups}" if k_groups != 1 else "")
      ),
  )(lhs, rhs)
