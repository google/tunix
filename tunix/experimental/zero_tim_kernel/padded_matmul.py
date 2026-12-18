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
"""Automatic zero-padding wrapper around fixed-tile `pallas_matmul.matmul`.

Zero-pads `M` to an adaptive power-of-2 bucket in `{8, 16, 32, 64}` for small
decode batches (`M < 128`) or a multiple of `BM = 128` otherwise and `K` to a
multiple of `block_k`, runs `pallas_matmul.matmul` with `block_n` chosen for `N`
rounded up to a multiple of `block_n` (or to a 256-aligned wide-`N` tile when
within 10% padding overhead) and a partial last column block instead of a
padded `N`, and slices `[:M]`.

Why zero-padding and adaptive `block_m` preserve Zero-TIM bitwise invariance:
- `M` rows are independent and `block_m` only partitions output rows across
  tiles; decode (`M=1..64`) runs the exact same per-row `block_k` contraction
  chain as a 128- or 256-row prefill slice.
- Zero `K`-padding appends exact `+0.0` blocks at the end of the `f32`
  contraction loop (`acc + 0.0 == acc` under IEEE-754 RNE).
- A partial last `N` block computes output columns past `N` from unspecified
  `y` lanes and discards them; every in-bounds column reads only its own `y`
  column, exactly as with zero `N`-padding (which appended sliced-off columns).
"""

from __future__ import annotations

import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import fused_tiles
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import pallas_matmul

BM = pallas_matmul.BM
WIDE_N_CANDIDATES = (1280, 640, 512)
WIDE_N_MAX_PADDING_NUM, WIDE_N_MAX_PADDING_DEN = 11, 10  # np <= 1.1 * n
# Wider row block (`m_padded % 512 == 0`) and multi-`block_k` grid steps
# (`k_steps <= 4`, i.e. up to a 1024-element K slab per step) for
# `matmul_tiles` on validated TPU chips (`fused_tiles.device_spec`).
WIDE_BLOCK_M: int = 512
WIDE_K_STEPS: int = 4


def _tile_policy(mp: int, np: int, bm: int, bn: int) -> tuple[int, int]:
  """Promotes `(bm, bn)` for `padded_matmul` when `mp`/`np` divide candidates."""
  if bm == BM and mp % 256 == 0:
    bm = 256
  for candidate in pallas_matmul.BLOCK_N_CANDIDATES:
    if np % candidate == 0:
      bn = candidate
      break
  return bm, bn


def _admits_contract_tiles(tiles: tuple[int, int, int]) -> bool:
  if tiles in pallas_matmul.CONTRACT_TILES:
    return True
  bm, bn, bk = tiles
  return (
      pallas_matmul.MIN_BLOCK_M <= bm < BM
      and bm % pallas_matmul.MIN_BLOCK_M == 0
      and (bn, bk) in pallas_matmul.CONTRACT_NK_TILES
  )


def wide_n_tiles(
    m: int, k: int, n: int, tiles: tuple[int, int, int]
) -> tuple[int, int] | None:
  """Returns `(np, block_n)` when 256-aligning `n` admits a wide output tile."""
  del m, k
  if not _admits_contract_tiles(tiles):
    return None
  if any(n % candidate == 0 for candidate in pallas_matmul.BLOCK_N_CANDIDATES):
    return None
  padded = model_contracts.round_up(int(n), model_contracts.SWIGLU_FEATURE_TILE)
  if padded <= n:
    return None
  if padded * WIDE_N_MAX_PADDING_DEN > n * WIDE_N_MAX_PADDING_NUM:
    return None
  for candidate in WIDE_N_CANDIDATES:
    if padded % candidate == 0:
      return padded, candidate
  return None


def padded_matmul_extents(
    k: int,
    n: int,
    *,
    contract: model_contracts.ModelContract | None = None,
    block_k: int | None = None,
    block_n: int | None = None,
) -> tuple[int, int]:
  """Returns the tile-aligned `(kp, np)` extents of `padded_matmul.matmul`.

  `kp` is the zero-padded contraction width it executes; `np` is the column
  extent its `block_n` is chosen for (`N` itself is not padded: the last column
  block is partial).

  Args:
    k: Contraction width.
    n: Output columns.
    contract: Optional contract providing default `(block_k, block_n)`.
    block_k: Optional contraction tile override.
    block_n: Optional column tile override.

  Returns:
    `(kp, np)`.
  """
  default_bm = BM if contract is None else contract.block_m
  default_bk = pallas_matmul.BK if contract is None else contract.block_k
  default_bn = pallas_matmul.BN if contract is None else contract.block_n
  bk = int(default_bk if block_k is None else block_k)
  bn = int(default_bn if block_n is None else block_n)
  kp = model_contracts.round_up(int(k), bk)
  np = model_contracts.round_up(int(n), bn)
  wide = wide_n_tiles(default_bm, kp, int(n), (default_bm, bn, bk))
  if wide is not None:
    np, _ = wide
  return kp, np


def matmul_tiles(
    m: int,
    k: int,
    n: int,
    *,
    contract: model_contracts.ModelContract | None = None,
    block_m: int = BM,
    block_n: int | None = None,
    block_k: int | None = None,
    interpret: bool = False,
) -> tuple[int, int, int, int]:
  """Bitwise-neutral `(block_m, block_n, block_k, k_steps)`.

  On validated TPU generations (`fused_tiles.device_spec`: TPU v5p) and in
  Pallas interpret mode on CPU (same tiles as the TPU v5p program), promotes
  contract-tile matmuls to `WIDE_BLOCK_M = 512` when `m_padded % 512 == 0` and
  at least `spec.num_cores` parallel output tiles remain across the chip's
  TensorCores, and accumulates up to `WIDE_K_STEPS = 4` ascending `block_k`
  sub-blocks per grid step (`k_steps` divides `kp / block_k`, so `kp` is not
  re-padded) when the VMEM estimate fits inside the default scoped-VMEM budget
  (`min(spec.vmem_bytes, fused_tiles.DEFAULT_SCOPED_VMEM_BYTES)`). Every other
  device kind keeps the default tiles (`k_steps = 1`). `block_k` is never
  changed.

  Args:
    m: Rows of the left operand (`> 0`).
    k: Contraction width (`> 0`).
    n: Output columns (`> 0`).
    contract: Optional contract providing default `(block_k, block_n)`.
    block_m: Caller row tile (default `BM = 128`).
    block_n: Optional column tile override.
    block_k: Optional contraction tile override (never changed).
    interpret: Pallas interpret mode.

  Returns:
    `(block_m, block_n, block_k, k_steps)` for `matmul`.
  """
  default_bk = pallas_matmul.BK if contract is None else contract.block_k
  default_bn = pallas_matmul.BN if contract is None else contract.block_n
  bm = int(block_m)
  bk = int(default_bk if block_k is None else block_k)
  bn = int(default_bn if block_n is None else block_n)
  kp, np = padded_matmul_extents(
      k, n, contract=contract, block_k=bk, block_n=bn
  )
  mp, bm = pallas_matmul.adaptive_row_bucket(m, bm)
  admits_policy = _admits_contract_tiles((bm, bn, bk))
  wide = wide_n_tiles(mp, kp, n, (bm, bn, bk))
  if wide is not None:
    np, bn = wide
    if bm == BM and mp % 256 == 0:
      bm = 256
  elif admits_policy:
    bm, bn = _tile_policy(mp, np, bm, bn)
  else:
    return bm, bn, bk, 1

  spec = fused_tiles.device_spec(interpret=interpret)
  if spec is None:
    return bm, bn, bk, 1
  scoped_cap = min(spec.vmem_bytes, fused_tiles.DEFAULT_SCOPED_VMEM_BYTES)

  ks = max(1, int(WIDE_K_STEPS))
  while ks > 1 and kp % (bk * ks):
    ks //= 2
  wide_bm = bm
  if (
      bm == 256
      and mp % WIDE_BLOCK_M == 0
      and (mp // WIDE_BLOCK_M) * (np // bn) >= spec.num_cores
  ):
    wide_bm = WIDE_BLOCK_M
  need = fused_tiles.estimate_vmem_bytes(
      block_m=wide_bm,
      group_n=bn,
      slab_k=bk * ks,
      k=kp,
      n_weights=1,
      n_outputs=1,
      norm=False,
  )
  if need > int(fused_tiles.VMEM_BUDGET_FRACTION * scoped_cap):
    return bm, bn, bk, 1
  return wide_bm, bn, bk, ks


def matmul(
    x,
    y,
    *,
    contract: model_contracts.ModelContract | None = None,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    block_m: int = BM,
    block_n: int | None = None,
    block_k: int | None = None,
    transpose_rhs: bool = False,
    k_steps: int = 1,
    vmem_limit_bytes: int | None = None,
):
  """Fixed-tile matmul of arbitrary positive `(M, K) @ (K, N)` with zero-padding.

  Args:
    x: `bf16 [M, K]`.
    y: `bf16 [K, N]`.
    contract: Optional contract providing default tiles.
    interpret: Pallas interpret mode.
    shape_invariant_numerics: Mosaic shape-invariant numerics flag.
    block_m: Row tile (adapted to small `M`).
    block_n: Optional column tile override.
    block_k: Optional contraction tile override.
    transpose_rhs: Run the kernel on `y.T` (`pallas_matmul`'s `rhs_transposed`,
      bitwise the same result). For a column-major `y` (e.g. a vocab-sharded
      LM-head weight whose `N % 128 != 0`, or the `w.T` view of a row-major `[V,
      D]` tied embedding) `y.T` is a free bitcast, so this skips the row-major
      relayout copy of `y` that the `[K, N]` kernel needs; for a row-major `y`
      it would add a transpose copy instead.
    k_steps: Contraction sub-blocks per grid step (forwarded as `pallas_matmul`'s
      `block_k = block_k * k_steps`; bitwise neutral). `K` is zero-padded to a
      multiple of `block_k * k_steps` (trailing exact `+0.0` blocks).
    vmem_limit_bytes: Optional Mosaic scoped-VMEM limit.

  Returns:
    `bf16 [M, N]`.
  """
  if x.ndim != 2 or y.ndim != 2:
    raise ValueError(
        f"padded_matmul expects rank-2 inputs, got {x.shape}, {y.shape} "
    )
  m, k = map(int, x.shape)
  ky, n = map(int, y.shape)
  if k != ky:
    raise ValueError(f"padded_matmul contracted dimensions differ: {k} vs {ky}")
  if m <= 0:
    raise ValueError(f"padded_matmul requires positive M, got {m}")
  default_bk = pallas_matmul.BK if contract is None else contract.block_k
  default_bn = pallas_matmul.BN if contract is None else contract.block_n
  block_m = int(block_m)
  block_k = int(default_bk if block_k is None else block_k)
  block_n = int(default_bn if block_n is None else block_n)
  k_steps = int(k_steps)
  if k_steps <= 0:
    raise ValueError(f"padded_matmul requires positive k_steps, got {k_steps}")
  kp, np = padded_matmul_extents(
      k, n, contract=contract, block_k=block_k, block_n=block_n
  )
  kp = model_contracts.round_up(kp, block_k * k_steps)
  mp, block_m = pallas_matmul.adaptive_row_bucket(m, block_m)

  wide = wide_n_tiles(mp, kp, n, (block_m, block_n, block_k))
  if wide is not None:
    _, block_n = wide
    if block_m == BM and mp % 256 == 0:
      block_m = 256
  elif _admits_contract_tiles((block_m, block_n, block_k)):
    block_m, block_n = _tile_policy(mp, np, block_m, block_n)

  x_in = (
      jnp.pad(x, ((0, mp - m), (0, kp - k)), constant_values=0)
      if (mp != m or kp != k)
      else x
  )
  # `N` is not padded: the kernel runs `cdiv(n, block_n)` column blocks with
  # a partial last block, which leaves the in-bounds columns bitwise equal to
  # the zero-padded `np`-column program while skipping the `[kp, np]` copy of
  # `y` (for the vocab-sharded LM head a full 312 MB weight copy per call) and
  # the `[:, :n]` output slice. `np` only selects `block_n` (bitwise neutral).
  # Aligned `n` runs the same program as before.
  if transpose_rhs:
    y_t = y.T
    y_in = (
        jnp.pad(y_t, ((0, 0), (0, kp - k)), constant_values=0)
        if kp != k
        else y_t
    )
  else:
    y_in = (
        jnp.pad(y, ((0, kp - k), (0, 0)), constant_values=0) if kp != k else y
    )
  out = pallas_matmul.matmul(
      x_in,
      y_in,
      interpret=interpret,
      shape_invariant_numerics=shape_invariant_numerics,
      block_m=block_m,
      block_n=block_n,
      block_k=block_k * k_steps,
      dot_k=block_k,
      rhs_transposed=transpose_rhs,
      vmem_limit_bytes=vmem_limit_bytes,
  )
  return out[:m] if mp != m else out
