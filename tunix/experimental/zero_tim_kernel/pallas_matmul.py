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
  1. Partition `K` into `k_groups` contiguous **groups** of
     `group_size = K // k_groups` elements (matching the per-chip shard
     boundary when TP-sharded across `k_groups` chips).
  2. Stream `[block_m, block_k]` and `[block_k, block_n]` (or
     `[block_n, block_k]` when `rhs_transposed`) HBM tiles into VMEM.
  3. Slice each group left-to-right into `dot_k`-wide chunks (zero-masking any
     partial tail `< dot_k`), accumulating in `f32` and rounding to `out_dtype`
     at the group boundary. When HBM tiles straddle group boundaries
     (`group_size % block_k != 0`), tiles are aligned in VMEM via a carry buffer
     (1.0x HBM reads, zero HBM padding).
  4. Reduce the `k_groups` group sums in an in-order balanced binary tree
     (`k_groups=1` is plain left-to-right accumulation).

`block_m`, `block_n`, and `block_k` are bitwise neutral; `dot_k` and `k_groups`
fix the numerics.
"""

from __future__ import annotations

from typing import Any, NamedTuple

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


def _dot(lhs_blk, rhs_blk, *, rhs_transposed: bool):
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


def _roll_stitch(
    prev, curr, num_carry_elements, curr_pos, chunk_k, *, dot_k: int, axis: int
):
  """Aligns `chunk_k` elements from `[prev_tail | curr]` to `[0..chunk_k)`."""
  shift = jnp.where(
      num_carry_elements > 0, num_carry_elements, (dot_k - curr_pos) % dot_k
  )
  rot_prev = pltpu.roll(prev, shift, axis=axis)
  rot_curr = pltpu.roll(curr, shift, axis=axis)
  idx = jax.lax.broadcasted_iota(jnp.int32, curr.shape, axis)
  aligned = jnp.where(idx < num_carry_elements, rot_prev, rot_curr)
  return jnp.where(idx < chunk_k, aligned, 0)


def _slice_k(ref, start, size: int, *, axis: int):
  k_slice = pl.ds(start, size)
  return ref[:, k_slice] if axis == 1 else ref[k_slice, :]


def _sublane_slice_k(
    tile_ref,
    carry_ref,
    curr,
    s: int,
    num_carry_elements,
    curr_pos,
    chunk_k,
    *,
    dot_k: int,
    sublane_align: int,
):
  """Aligns `chunk_k` axis-0 rows via sublane `pl.ds` (falling back to roll)."""
  # When `num_carry_elements > 0`, `curr_pos` is 0, so `[prev | curr]` starts
  # at `base - num_carry_elements` with `dot_k` rows strictly in-bounds. When
  # `num_carry_elements == 0` and `curr_pos > 0` (tail chunk inside `curr`), a
  # `dot_k`-wide slice starting at `curr_pos` would read past `curr`, so shift
  # `curr` via `pltpu.roll` instead.
  use_slice = (num_carry_elements > 0) | (curr_pos == 0)

  def _from_slice():
    if s > 0:
      row = pl.multiple_of(s * dot_k - num_carry_elements, sublane_align)
      return tile_ref[pl.ds(row, dot_k), :]
    carry_ref[pl.ds(dot_k, dot_k), :] = curr
    row = pl.multiple_of(dot_k - num_carry_elements, sublane_align)
    return carry_ref[pl.ds(row, dot_k), :]

  def _from_roll():
    return pltpu.roll(curr, (dot_k - curr_pos) % dot_k, axis=0)

  blk = jax.lax.cond(use_slice, _from_slice, _from_roll)
  idx = jax.lax.broadcasted_iota(jnp.int32, blk.shape, 0)
  return jnp.where(idx < chunk_k, blk, 0)


def _read_aligned_k(
    tile_ref,
    carry_ref,
    curr,
    s: int,
    num_carry_elements,
    curr_pos,
    chunk_k,
    *,
    dot_k: int,
    axis: int,
    sublane_align: int | None,
):
  """Returns a `dot_k`-wide aligned K chunk (tail-masked to `chunk_k`)."""
  if sublane_align is not None:
    return _sublane_slice_k(
        tile_ref,
        carry_ref,
        curr,
        s,
        num_carry_elements,
        curr_pos,
        chunk_k,
        dot_k=dot_k,
        sublane_align=sublane_align,
    )
  prev = (
      carry_ref[...]
      if s == 0
      else _slice_k(tile_ref, (s - 1) * dot_k, dot_k, axis=axis)
  )
  return _roll_stitch(
      prev, curr, num_carry_elements, curr_pos, chunk_k, dot_k=dot_k, axis=axis
  )


class _TreeStack:
  """Balanced binary-tree reducer over completed group leaves.

  Equivalent to `jax.tree.reduce_associative(add, [leaf_0, ..., leaf_{G-1}])`,
  e.g. for G=8: `(((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)))`.
  `stack_refs[d]` holds the pending left-child subtree of size `2**d` until
  its right sibling arrives; `leaf_ref` carries the active subtree up.
  """

  def __init__(self, stack_refs):
    self._stack_refs = stack_refs

  def push(self, leaf_ref, leaf_idx):
    """Merges a completed leaf in `leaf_ref` into the binary tree."""
    for d, stack_ref in enumerate(self._stack_refs):
      span = 1 << d
      node_done = (leaf_idx + 1) % span == 0
      is_right_child = (leaf_idx // span) % 2 == 1

      @pl.when(node_done & ~is_right_child)
      def _(stack_ref=stack_ref):
        stack_ref[...] = leaf_ref[...]

      @pl.when(node_done & is_right_child)
      def _(stack_ref=stack_ref):
        leaf_ref[...] = (
            stack_ref[...].astype(jnp.float32)
            + leaf_ref[...].astype(jnp.float32)
        ).astype(leaf_ref.dtype)


class _AlignedLeafStream:
  """Zero-copy stream when HBM `block_k` tiles align with group boundaries."""

  scratch_shapes = ()

  def __init__(
      self,
      *,
      group_size: int,
      block_k: int,
      dot_k: int,
      rhs_transposed: bool,
  ):
    self._blocks_per_group = group_size // block_k
    self._dots_per_block = block_k // dot_k
    self._dot_k = dot_k
    self._rhs_transposed = rhs_transposed

  def feed_tile(self, q, lhs_ref, rhs_ref, acc_ref, stream_refs):
    """Accumulates one aligned `block_k` tile, yielding `(leaf_ready, idx)`."""
    del stream_refs
    rhs_axis = 1 if self._rhs_transposed else 0
    for s in range(self._dots_per_block):
      start = s * self._dot_k
      lhs_curr = _slice_k(lhs_ref, start, self._dot_k, axis=1)
      rhs_curr = _slice_k(rhs_ref, start, self._dot_k, axis=rhs_axis)
      acc_ref[...] = acc_ref[...] + _dot(
          lhs_curr, rhs_curr, rhs_transposed=self._rhs_transposed
      )

    leaf_done = (q % self._blocks_per_group) == (self._blocks_per_group - 1)
    yield leaf_done, q // self._blocks_per_group


class _RollScratch(NamedTuple):
  """Named PyTree of persistent VMEM/SMEM scratch refs for `_RollLeafStream`."""

  lhs_prev: Any
  rhs_prev: Any
  num_carry_elements: Any
  group_rem: Any
  leaf_idx: Any


class _StreamState(NamedTuple):
  """Scalar carry and group-progress state across `dot_k` slices."""

  num_carry_elements: Any
  group_rem: Any
  leaf_idx: Any


class _SliceTile(NamedTuple):
  """Current `dot_k` slice view extracted from an HBM `block_k` block."""

  s: int
  lhs_block_ref: Any
  rhs_block_ref: Any
  lhs_slice: Any
  rhs_slice: Any
  num_new_elements: Any


class _RollLeafStream:
  """VMEM carry-buffer stream aligning straddling or ragged tiles to groups."""

  def __init__(
      self,
      *,
      k: int,
      k_groups: int,
      group_size: int,
      block_m: int,
      block_n: int,
      block_k: int,
      dot_k: int,
      lhs_dtype,
      rhs_dtype,
      rhs_transposed: bool,
  ):
    self._k = k
    self._k_groups = k_groups
    self._group_size = group_size
    self._block_k = block_k
    self._dot_k = dot_k
    self._dots_per_block = block_k // dot_k
    self._rhs_transposed = rhs_transposed
    # 16-bit memrefs use 16-row second-minor tiling on TPU v7+ (Ghostfish),
    # while 32-bit memrefs use 8-row sublane tiling (`MIN_BLOCK_M`).
    sublane_align = 16 if jnp.dtype(rhs_dtype).itemsize == 2 else MIN_BLOCK_M
    self._rhs_sublane_align = (
        sublane_align
        if (
            not rhs_transposed
            and group_size % sublane_align == 0
            and dot_k % sublane_align == 0
            and group_size >= dot_k
        )
        else None
    )
    rhs_carry_shape = (
        (block_n, dot_k)
        if rhs_transposed
        else (2 * dot_k if self._rhs_sublane_align is not None else dot_k, block_n)
    )
    self.scratch_shapes = _RollScratch(
        lhs_prev=pltpu.VMEM((block_m, dot_k), lhs_dtype),
        rhs_prev=pltpu.VMEM(rhs_carry_shape, rhs_dtype),
        num_carry_elements=pltpu.SMEM((1,), jnp.int32),
        group_rem=pltpu.SMEM((1,), jnp.int32),
        leaf_idx=pltpu.SMEM((1,), jnp.int32),
    )

  def _init_refs(self, scratch: _RollScratch):
    scratch.num_carry_elements[0] = 0
    scratch.group_rem[0] = self._group_size
    scratch.leaf_idx[0] = 0
    scratch.lhs_prev[...] = jnp.zeros_like(scratch.lhs_prev)
    scratch.rhs_prev[...] = jnp.zeros_like(scratch.rhs_prev)

  def _stage_slice(
      self, q, s: int, lhs_ref, rhs_ref, scratch: _RollScratch
  ) -> tuple[_SliceTile, _StreamState]:
    """Stage 1: Loads slice `s` of the HBM tile and reads carry/group state."""
    start = s * self._dot_k
    tile = _SliceTile(
        s=s,
        lhs_block_ref=lhs_ref,
        rhs_block_ref=rhs_ref,
        lhs_slice=_slice_k(lhs_ref, start, self._dot_k, axis=1),
        rhs_slice=_slice_k(
            rhs_ref, start, self._dot_k, axis=1 if self._rhs_transposed else 0
        ),
        num_new_elements=jnp.clip(
            self._k - (q * self._block_k + start), 0, self._dot_k
        ),
    )
    state = _StreamState(
        num_carry_elements=scratch.num_carry_elements[0],
        group_rem=scratch.group_rem[0],
        leaf_idx=scratch.leaf_idx[0],
    )
    return tile, state

  def _emit_chunk(
      self,
      tile: _SliceTile,
      acc_ref,
      scratch: _RollScratch,
      *,
      num_carry_elements,
      remaining_new,
      curr_pos,
      chunk_k,
  ):
    """Accumulates one aligned `dot_k` chunk into `acc_ref`."""
    # Fast path: carry buffer is empty and the full fresh `dot_k` slice is
    # consumed as one chunk, so dot directly without touching carry VMEM.
    is_direct = (
        (num_carry_elements == 0)
        & (remaining_new == self._dot_k)
        & (chunk_k == self._dot_k)
    )

    @pl.when(is_direct)
    def _direct_dot():
      acc_ref[...] = acc_ref[...] + _dot(
          tile.lhs_slice, tile.rhs_slice, rhs_transposed=self._rhs_transposed
      )

    @pl.when(~is_direct)
    def _buffered_dot():
      lhs_blk = _read_aligned_k(
          tile.lhs_block_ref,
          scratch.lhs_prev,
          tile.lhs_slice,
          tile.s,
          num_carry_elements,
          curr_pos,
          chunk_k,
          dot_k=self._dot_k,
          axis=1,
          sublane_align=None,
      )
      rhs_blk = _read_aligned_k(
          tile.rhs_block_ref,
          scratch.rhs_prev,
          tile.rhs_slice,
          tile.s,
          num_carry_elements,
          curr_pos,
          chunk_k,
          dot_k=self._dot_k,
          axis=1 if self._rhs_transposed else 0,
          sublane_align=self._rhs_sublane_align,
      )
      acc_ref[...] = acc_ref[...] + _dot(
          lhs_blk, rhs_blk, rhs_transposed=self._rhs_transposed
      )

  def _consume_elements(
      self,
      tile: _SliceTile,
      acc_ref,
      scratch: _RollScratch,
      state: _StreamState,
  ):
    """Stage 2: Consumes carry + new slice into `dot_k` chunks and leaves."""
    if self._k_groups == 1 or self._group_size % self._dot_k == 0:
      max_chunks_per_slice = 1
    elif self._group_size < self._dot_k:
      max_chunks_per_slice = pl.cdiv(self._dot_k, self._group_size)
    else:
      max_chunks_per_slice = 2
    num_carry_elements, group_rem, leaf_idx = state
    remaining_new = tile.num_new_elements

    for _ in range(max_chunks_per_slice):
      chunk_k = jnp.minimum(self._dot_k, group_rem)
      has_chunk = (leaf_idx < self._k_groups) & (
          num_carry_elements + remaining_new >= chunk_k
      )
      curr_pos = tile.num_new_elements - remaining_new
      group_rem_next = group_rem - chunk_k
      leaf_done = has_chunk & (group_rem_next == 0)

      @pl.when(has_chunk)
      def _step(
          num_carry_elements=num_carry_elements,
          remaining_new=remaining_new,
          curr_pos=curr_pos,
          chunk_k=chunk_k,
      ):
        self._emit_chunk(
            tile,
            acc_ref,
            scratch,
            num_carry_elements=num_carry_elements,
            remaining_new=remaining_new,
            curr_pos=curr_pos,
            chunk_k=chunk_k,
        )

      yield leaf_done, leaf_idx

      used_carry = jnp.where(
          has_chunk, jnp.minimum(num_carry_elements, chunk_k), 0
      )
      used_new = jnp.where(has_chunk, chunk_k - used_carry, 0)
      num_carry_elements = num_carry_elements - used_carry
      remaining_new = remaining_new - used_new
      group_rem = jnp.where(
          has_chunk,
          jnp.where(leaf_done, self._group_size, group_rem_next),
          group_rem,
      )
      leaf_idx = jnp.where(leaf_done, leaf_idx + 1, leaf_idx)

    return _StreamState(
        num_carry_elements=remaining_new,
        group_rem=group_rem,
        leaf_idx=leaf_idx,
    )

  def _commit_carry(
      self, tile: _SliceTile, scratch: _RollScratch, state: _StreamState
  ):
    """Persists unread carry and group state after consuming slice `s`."""

    @pl.when(tile.num_new_elements > 0)
    def _save_state():
      scratch.num_carry_elements[0] = state.num_carry_elements
      scratch.group_rem[0] = state.group_rem
      scratch.leaf_idx[0] = state.leaf_idx

    if tile.s == self._dots_per_block - 1:

      @pl.when((tile.num_new_elements > 0) & (state.num_carry_elements > 0))
      def _save_carry():
        scratch.lhs_prev[...] = tile.lhs_slice
        if self._rhs_sublane_align is not None:
          scratch.rhs_prev[pl.ds(0, self._dot_k), :] = tile.rhs_slice
        else:
          scratch.rhs_prev[...] = tile.rhs_slice

  def feed_tile(self, q, lhs_ref, rhs_ref, acc_ref, scratch: _RollScratch):
    """Streams one `block_k` tile via carry buffer, yielding `(ready, idx)`."""
    @pl.when(q == 0)
    def _init():
      self._init_refs(scratch)

    for s in range(self._dots_per_block):
      # Stage 1: Feed slice `s` into the carry buffer.
      tile, state = self._stage_slice(q, s, lhs_ref, rhs_ref, scratch)
      # Stage 2: Consume carried + fresh elements to produce completed leaves.
      state = yield from self._consume_elements(tile, acc_ref, scratch, state)
      self._commit_carry(tile, scratch, state)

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
    lhs: `[M, K]` (`bf16` or `f32`); `M % block_m == 0`. Contractions use
      `lax.Precision.DEFAULT` with `f32` accumulation (matching JAX's default
      TPU `jnp.dot` precision for both `bf16` and `f32`).
    rhs: `[K, N]`, or `[N, K]` (`rhs.T` of the right operand) when
      `rhs_transposed`. Must match `lhs.dtype`.
    interpret: Run the kernel in Pallas interpret mode (CPU tests).
    shape_invariant_numerics: Mosaic shape-invariant numerics flag.
    block_m: Block size along the M (token/row) dimension.
    block_n: Block size along the N (output) dimension.
    block_k: Block size along the K (contracting) dimension; must be a multiple
      of `dot_k`.
    dot_k: Contraction sub-block size along the K dimension (fixes the
      accumulation granularity within each group).
    k_groups: Power-of-two number of contiguous `K` groups (each of
      `group_size = K // k_groups` elements) combined in balanced binary-tree
      order (default `1`, plain left-to-right accumulation). Each group
      accumulates in `f32` and rounds to `out_dtype` before the tree reduction.
    out_dtype: Output dtype (`bf16` or `f32`; default `bf16`).
    ragged_n: Allow `N % block_n != 0`: the last column block is partial (Pallas
      pads its out-of-bounds `rhs` lanes with unspecified values and discards its
      out-of-bounds stores).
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
  if m % block_m or (n % block_n and not ragged_n):
    raise ValueError(
        "pallas_matmul shape must divide block_m/block_n="
        f"{block_m}/{block_n}, got {(m, k, n)}"
    )
  if k <= 0 or k % k_groups:
    raise ValueError(
        f"pallas_matmul K ({k}) must be positive and divide evenly by k_groups"
        f" ({k_groups})"
    )

  group_size = k // k_groups
  dots_per_block = block_k // dot_k
  num_levels = (k_groups - 1).bit_length()
  tiles_aligned = group_size % block_k == 0
  stream = (
      _AlignedLeafStream(
          group_size=group_size,
          block_k=block_k,
          dot_k=dot_k,
          rhs_transposed=rhs_transposed,
      )
      if tiles_aligned
      else _RollLeafStream(
          k=k,
          k_groups=k_groups,
          group_size=group_size,
          block_m=block_m,
          block_n=block_n,
          block_k=block_k,
          dot_k=dot_k,
          lhs_dtype=lhs.dtype,
          rhs_dtype=rhs.dtype,
          rhs_transposed=rhs_transposed,
      )
  )

  def _kernel(lhs_ref, rhs_ref, out_ref, acc_ref, stack_refs, stream_scratch):
    stack = _TreeStack(stack_refs)
    q = pl.program_id(2)

    @pl.when(q == 0)
    def _init_acc():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    for leaf_ready, leaf_idx in stream.feed_tile(
        q, lhs_ref, rhs_ref, acc_ref, stream_scratch
    ):

      @pl.when(leaf_ready)
      def _push():
        out_ref[...] = acc_ref[...].astype(out_ref.dtype)
        stack.push(out_ref, leaf_idx)
        acc_ref[...] = jnp.zeros_like(acc_ref)

  scratch_shapes = (
      pltpu.VMEM((block_m, block_n), jnp.float32),
      tuple(
          pltpu.VMEM((block_m, block_n), out_dtype) for _ in range(num_levels)
      ),
      stream.scratch_shapes,
  )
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
          grid=(m // block_m, pl.cdiv(n, block_n), pl.cdiv(k, block_k)),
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
