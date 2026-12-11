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
"""Fused `pallas_rmsnorm` prologue + `pallas_matmul` in one custom call.

Normalizes each `block_m` row block once into VMEM scratch via
`pallas_rmsnorm.canonical_rmsnorm` (Single Source of Truth) and then runs the
verbatim `pallas_matmul` tile loop (`bf16` tiles, `f32` accumulator, same
`block_k` order) against that scratch. Every per-element chain matches the
two-kernel chain bit for bit while keeping the normalized rows in VMEM.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm

BF = pallas_rmsnorm.BF
_LANES = 128
# Cap per-program output column group width so `acc_ref` `(block_m, group_n)`
# and double-buffered `y_ref` / `out_ref` stay comfortably inside TPU VMEM even
# for wide fused MLP projections (`Gate + Up` on 8B/32B models).
MAX_GROUP_N = 3072


def column_group_width(
    n: int, block_n: int, max_group_n: int = MAX_GROUP_N
) -> int:
  """Returns the largest multiple of `block_n` dividing `n` and `<= max(block_n, max_group_n)`."""
  if n <= 0 or block_n <= 0 or n % block_n != 0:
    raise ValueError(
        "column_group_width requires positive n % block_n == 0, got "
        f"{(n, block_n)}"
    )
  n_tiles = n // block_n
  max_tiles = max(1, max_group_n // block_n)
  for tiles in range(min(n_tiles, max_tiles), 0, -1):
    if n_tiles % tiles == 0:
      return tiles * block_n
  return block_n


def norm_matmul(
    x,
    gamma,
    y,
    *,
    epsilon: float,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    block_m: int = pallas_matmul.BM,
    block_n: int = pallas_matmul.BN,
    block_k: int = pallas_matmul.BK,
    max_group_n: int = MAX_GROUP_N,
    group_n: int | None = None,
    k_steps: int = 1,
    vmem_limit_bytes: int | None = None,
):
  """Computes `pallas_matmul.matmul(pallas_rmsnorm.rmsnorm(x, gamma), y)` as one custom call."""
  # `block_m`, `block_n`, `group_n` and `k_steps` only choose which output tile
  # a program writes and how many ascending `block_k` sub-blocks one grid step
  # accumulates; `block_k` alone fixes the per-element `f32` chain, so all of
  # them except `block_k` are bitwise neutral (see `pallas_gate_up_swiglu`).
  # `vmem_limit_bytes` sets the Mosaic scoped-VMEM limit (`None`: default).
  if x.ndim != 2 or y.ndim != 2 or gamma.ndim != 1:
    raise ValueError(
        "pallas_norm_matmul expects x[M,K] gamma[K] y[K,N], got "
        f"{x.shape}, {gamma.shape}, {y.shape}"
    )
  m, k = map(int, x.shape)
  ky, n = map(int, y.shape)
  if k != ky or int(gamma.shape[0]) != k:
    raise ValueError(
        f"pallas_norm_matmul contracted dims differ: x{x.shape} "
        f"gamma{gamma.shape} "
        f"y{y.shape}"
    )
  if (
      x.dtype != jnp.bfloat16
      or y.dtype != jnp.bfloat16
      or gamma.dtype != jnp.bfloat16
  ):
    raise ValueError(
        "pallas_norm_matmul requires bf16 inputs, got "
        f"{x.dtype}/{gamma.dtype}/{y.dtype}"
    )
  if not float(epsilon) > 0.0:
    raise ValueError(
        f"pallas_norm_matmul epsilon must be positive, got {epsilon} "
    )
  if min(block_m, block_n, block_k) <= 0:
    raise ValueError("pallas_norm_matmul block sizes must be positive")
  if k_steps <= 0:
    raise ValueError(f"k_steps must be positive, got {k_steps}")
  slab_k = block_k * k_steps
  if m % block_m or n % block_n or k % slab_k or k % BF:
    raise ValueError(
        "pallas_norm_matmul shape must divide BM/BN/BK*k_steps/BF="
        f"{block_m}/{block_n}/{slab_k}/{BF}, got {(m, k, n)}"
    )
  if (block_n, block_k) in pallas_matmul.CONTRACT_NK_TILES:
    for candidate in pallas_matmul.BLOCK_N_CANDIDATES:
      if n % candidate == 0 and (
          group_n is None or (group_n > 0 and group_n % candidate == 0)
      ):
        block_n = candidate
        break
  if group_n is None:
    group_n = column_group_width(n, block_n, max_group_n)
  elif group_n <= 0 or group_n % block_n or n % group_n:
    raise ValueError(
        f"group_n={group_n} must be a multiple of block_n={block_n} dividing"
        f" N={n}"
    )

  def _kernel(x_ref, gamma_ref, y_ref, out_ref, acc_ref, normed_ref):
    q = pl.program_id(2)

    @pl.when(q == 0)
    def _norm():
      normed_ref[...] = pallas_rmsnorm.canonical_rmsnorm(
          x_ref[...],
          gamma_ref[...],
          epsilon=epsilon,
          out_dtype=jnp.bfloat16,
      )

    @pl.when(q == 0)
    def _init():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    for s in range(k_steps):
      xk = normed_ref[:, pl.ds((q * k_steps + s) * block_k, block_k)]
      kk = slice(s * block_k, (s + 1) * block_k)
      for j in range(group_n // block_n):
        lo = j * block_n
        acc_ref[:, lo : lo + block_n] = acc_ref[:, lo : lo + block_n] + jnp.dot(
            xk,
            y_ref[kk, lo : lo + block_n],
            precision=jax.lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )

    @pl.when(q == pl.num_programs(2) - 1)
    def _store():
      out_ref[...] = acc_ref[...].astype(out_ref.dtype)

  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_m, k), lambda i, _g, _q: (i, 0)),
              pl.BlockSpec((k,), lambda _i, _g, _q: (0,)),
              pl.BlockSpec((slab_k, group_n), lambda _i, g, q: (q, g)),
          ],
          out_specs=pl.BlockSpec((block_m, group_n), lambda i, g, _q: (i, g)),
          grid=(m // block_m, n // group_n, k // slab_k),
          scratch_shapes=[
              pltpu.VMEM((block_m, group_n), jnp.float32),
              pltpu.VMEM((block_m, k), jnp.bfloat16),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          # `q` (`k // block_k`) must be `"arbitrary"` (sequential): `q == 0`
          # populates `normed_ref` and zeros `acc_ref` read by all `q > 0`.
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          allow_input_fusion=(False, False, False),
          shape_invariant_numerics=shape_invariant_numerics,
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      interpret=interpret,
      name=(
          f"canon_norm_matmul_bm{block_m}_bn{block_n}_gn{group_n}"
          f"_bk{block_k}{f'x{k_steps}' if k_steps > 1 else ''}_f{k}"
      ),
  )(x, gamma, y)


def _part_tile(n_part: int, block_n: int) -> int:
  """Widest column tile `<= block_n` (a multiple of 128) dividing `n_part`."""
  for tile in range(min(block_n, n_part) // _LANES, 0, -1):
    if n_part % (tile * _LANES) == 0:
      return tile * _LANES
  raise ValueError(f"part width {n_part} is not a multiple of {_LANES}")


def norm_matmul_parts(
    x: jax.Array,
    gamma: jax.Array,
    ys: Sequence[jax.Array],
    *,
    epsilon: float,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    block_m: int = pallas_matmul.BM,
    block_n: int = 512,
    block_k: int = pallas_matmul.BK,
    k_steps: int = 1,
    n_groups: int = 1,
    vmem_limit_bytes: int | None = None,
) -> tuple[jax.Array, ...]:
  """`norm_matmul(x, gamma, concat(ys, 1))` split back into one output per `y`.

  Each `(block_m, n_group)` program writes `1 / n_groups` of every output's
  columns (no `[W_0 | W_1 | ...]` concatenation before the call, no column
  slices after it; `n_groups > 1` splits every part evenly across parallel
  TensorCore programs for small-`M` decode launches). Each output column runs
  `norm_matmul`'s chain: the `pallas_rmsnorm` row (its `canonical_rms_inv`
  once per program at the first grid step, its elementwise step per `block_k`
  column slab right before the slab's dots) and the `f32` accumulation over
  ascending `block_k` blocks. Column tiles are bitwise neutral, so the outputs
  equal the concatenated kernel's columns bit for bit.

  Args:
    x: `[M, K]` bf16 un-normalized rows.
    gamma: `[K]` bf16 RMSNorm weight.
    ys: Weights `([K, N_i], ...)` bf16, each `N_i` a multiple of `128 *
      n_groups`.
    epsilon: RMSNorm epsilon.
    interpret: Pallas interpret mode.
    shape_invariant_numerics: Mosaic shape-invariant numerics.
    block_m: Row tile (divides `M`).
    block_n: Widest column tile per dot (`>= 128`).
    block_k: The contract's contracted tile (fixes the chain).
    k_steps: `block_k` blocks per grid step.
    n_groups: Parallel column groups per row block (each part `N_i` is split
      into `n_groups` equal lane-aligned slices).
    vmem_limit_bytes: Mosaic scoped-VMEM limit (`None`: default).

  Returns:
    `([M, N_i], ...)` bf16 outputs.
  """
  ys = tuple(ys)
  if x.ndim != 2:
    raise ValueError(f"norm_matmul_parts expects x[M, K], got {x.shape}")
  m, k = map(int, x.shape)
  if not ys or any(y.ndim != 2 or int(y.shape[0]) != k for y in ys):
    raise ValueError(
        f"norm_matmul_parts expects ys of shape [K={k}, N_i], got"
        f" {[y.shape for y in ys]}"
    )
  if gamma.ndim != 1 or int(gamma.shape[0]) != k:
    raise ValueError(f"gamma must be [{k}], got {gamma.shape}")
  if any(a.dtype != jnp.bfloat16 for a in (x, gamma, *ys)):
    raise ValueError("norm_matmul_parts requires bf16 inputs")
  if not float(epsilon) > 0.0:
    raise ValueError(f"epsilon must be positive, got {epsilon}")
  widths = tuple(int(y.shape[1]) for y in ys)
  if (
      min(m, k, block_m, block_k, k_steps, n_groups) <= 0
      or block_n < _LANES
      or any(w <= 0 for w in widths)
  ):
    raise ValueError(
        "norm_matmul_parts requires positive dims/tiles and block_n >= 128,"
        f" got {(m, k)}, widths={widths},"
        f" tiles={(block_m, block_n, block_k, k_steps, n_groups)}"
    )
  slab_k = block_k * k_steps
  # `BF == _LANES == 128`, so `block_k % _LANES == 0` and `k % slab_k == 0`
  # also guarantee `k % BF == 0`.
  if m % block_m or k % slab_k or block_k % _LANES:
    raise ValueError(
        "norm_matmul_parts shape must divide BM/BK*k_steps/128="
        f"{block_m}/{slab_k}/{_LANES} with n_groups={n_groups} > 0, got"
        f" {(m, k)}, block_k={block_k}"
    )
  if any(w % (n_groups * _LANES) != 0 for w in widths):
    raise ValueError(
        "norm_matmul_parts requires every part width to be a multiple of"
        f" {n_groups * _LANES}, got {widths}"
    )
  group_widths = tuple(w // n_groups for w in widths)
  tiles = tuple(_part_tile(gw, block_n) for gw in group_widths)
  n_parts = len(ys)

  def _kernel(x_ref, gamma_ref, *refs):
    y_refs = refs[:n_parts]
    out_refs = refs[n_parts : 2 * n_parts]
    acc_refs = refs[2 * n_parts : 3 * n_parts]
    inv_ref = refs[3 * n_parts]
    q = pl.program_id(2)

    @pl.when(q == 0)
    def _prologue():
      xf = x_ref[...].astype(jnp.float32).reshape(block_m, k // BF, BF)
      inv = pallas_rmsnorm.canonical_rms_inv(xf, f=k, epsilon=epsilon)
      inv_ref[...] = jax.lax.broadcast_in_dim(inv, inv_ref.shape, (0,))
      for acc_ref in acc_refs:
        acc_ref[...] = jnp.zeros_like(acc_ref)

    inv_k = jnp.concatenate([inv_ref[...]] * (block_k // _LANES), axis=1)
    for s in range(k_steps):
      cols = pl.ds((q * k_steps + s) * block_k, block_k)
      xk = pallas_rmsnorm.apply_rms_inv(
          x_ref[:, cols],
          inv_k,
          gamma_ref[:, cols].astype(jnp.float32),
          out_dtype=jnp.bfloat16,
      )
      kk = slice(s * block_k, (s + 1) * block_k)
      for y_ref, acc_ref, gw, tile in zip(
          y_refs, acc_refs, group_widths, tiles
      ):
        for lo in range(0, gw, tile):
          acc_ref[:, lo : lo + tile] = acc_ref[:, lo : lo + tile] + jnp.dot(
              xk,
              y_ref[kk, lo : lo + tile],
              precision=jax.lax.Precision.DEFAULT,
              preferred_element_type=jnp.float32,
          )

    @pl.when(q == pl.num_programs(2) - 1)
    def _store():
      for out_ref, acc_ref in zip(out_refs, acc_refs):
        out_ref[...] = acc_ref[...].astype(out_ref.dtype)

  return pl.pallas_call(
      _kernel,
      out_shape=tuple(
          jax.ShapeDtypeStruct((m, w), jnp.bfloat16) for w in widths
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_m, k), lambda i, _g, _q: (i, 0)),
              pl.BlockSpec((1, k), lambda _i, _g, _q: (0, 0)),
              *(
                  pl.BlockSpec((slab_k, gw), lambda _i, g, q: (q, g))
                  for gw in group_widths
              ),
          ],
          out_specs=tuple(
              pl.BlockSpec((block_m, gw), lambda i, g, _q: (i, g))
              for gw in group_widths
          ),
          grid=(m // block_m, n_groups, k // slab_k),
          scratch_shapes=[
              *(pltpu.VMEM((block_m, gw), jnp.float32) for gw in group_widths),
              pltpu.VMEM((block_m, _LANES), jnp.float32),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          allow_input_fusion=(False,) * (2 + n_parts),
          shape_invariant_numerics=shape_invariant_numerics,
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      interpret=interpret,
      name=(
          f"canon_norm_matmul_parts{n_parts}_bm{block_m}_bn{block_n}"
          f"{f'_ng{n_groups}' if n_groups > 1 else ''}"
          f"_bk{block_k}{f'x{k_steps}' if k_steps > 1 else ''}_f{k}"
      ),
  )(x, gamma.reshape(1, k), *ys)
