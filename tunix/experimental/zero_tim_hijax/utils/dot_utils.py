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
"""The canonical matmul kernel: rounded the same in every program.

Root cause: XLA picks per program how to tile a dot and, when its contraction
(K) axis is sharded (e.g. FSDP or a row-parallel tp weight), in which order and
precision to sum the shards' partials. The sampler and the trainer are
different programs, so the same token gets different log-probs.

Invariance contract: K is split into ``k_blocks(K)`` equal blocks (at most
``MAX_K_BLOCKS``, depending on K alone), whatever the mesh. Each block's
partial is one f32 MXU dot in a Pallas kernel, rounded to the output dtype, and
the partials are summed by a fixed binary tree, e.g.
``((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))`` for 8 blocks, each
addition in f32 rounded to the output dtype. A row's result therefore depends
only on its row, the weight and the kernel's N tile (which is taken from the
whole dot's shape, ``global_block_n``): not on M, the row block, the other rows
or the layout. A K split S ways (S dividing ``k_blocks(K)``) gives each chip
``k_blocks(K) // S`` consecutive blocks, whose sub-tree it sums; the S sub-tree
sums are the tree's top levels (``sharded_dot`` sums them in a fixed order).

``local_dot`` is the per-chip contraction; ``sharded_dot`` lets XLA shard it.
Fail closed: ``local_dot`` raises ``ValueError`` on shapes the kernel does not
tile. Off TPU the kernel runs only with ``interpret=True`` (tests). These are
forward kernels only: the ``primitives`` that call them define the backward
pass with XLA's dots, since gradients need not be bit-reproducible.
"""

from __future__ import annotations

from collections.abc import Sequence
import functools
from typing import Any

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows per kernel block, or fewer rows rounded up to a multiple of 16. Each row
# is an independent dot over the same K tiles, so its bits do not depend on
# the block's height (tested); a short block spares a decode step from
# writing mostly padding.
_BLOCK_M = 256
# N block sizes, largest first; see `_block_n`.
_BLOCK_N_CHOICES = (4096, 2048, 1024, 512, 256, 128)
# `local_dot` pads N to a multiple of this (the narrowest N block).
LANES = 128
_LANES = LANES
# Cap on an f32 `[K, block_n]` weight slab, so the weight blocks of either
# layout (the gathered one holds all of K) fit in VMEM.
_MAX_W_SLAB_BYTES = 8 << 20
# A K block must be a multiple of this (bf16 sublane packing).
_K_BLOCK_ALIGN = 16
# The most K blocks of a canonical contraction (a power of two). `k_blocks`
# picks each contraction's number of blocks from K alone, so it is the same in
# every program and on every mesh.
MAX_K_BLOCKS = 8


def _has_native_fp8() -> bool:
  """Returns whether the active TPU has native FP8 MXU support (TPU v7+)."""
  if jax.default_backend() != 'tpu':
    return False
  return pltpu.get_tpu_info().fp8_ops_per_second > 0


def _sublane_align(dtype: jnp.dtype) -> int:
  """Minimum row/K-block alignment for Pallas sublane packing."""
  return max(_K_BLOCK_ALIGN, 32 // max(1, dtype.itemsize))


def k_blocks(k: int) -> int | None:
  """Returns the number of K blocks of a canonical contraction over `k`.

  The largest power of two up to `MAX_K_BLOCKS` that splits `k` into blocks
  the kernel takes (multiples of `_K_BLOCK_ALIGN`), or None if there is none.
  It depends on `k` alone, so the sampler and the trainer always agree on the
  blocks, and so on the reduction order. E.g. Gemma 4 E2B's contractions all
  take 8 blocks; Gemma 4 26B's `K = 2112` (dense MLP) and `K = 704` (experts)
  take 4.

  Args:
    k: the full contraction size.
  """
  kb = MAX_K_BLOCKS
  while kb >= 1:
    if k % kb == 0 and (k // kb) % _K_BLOCK_ALIGN == 0:
      return kb
    kb //= 2
  return None


def tree_reduce(parts: Sequence[jax.Array], dtype: Any) -> jax.Array:
  """Sums `parts` by the kernel's tree, each addition in f32 rounded to `dtype`."""
  return jax.tree.reduce_associative(
      lambda a, b: (a.astype(jnp.float32) + b.astype(jnp.float32)).astype(
          dtype
      ),
      list(parts),
  )


def global_block_n(n: int, k: int) -> int | None:
  """The kernel's N tile for a whole `[*, K] @ [K, N]` dot (see `local_dot`)."""
  return _block_n(-(-n // _LANES) * _LANES, k)


def _block_n(n: int, k: int) -> int | None:
  """Returns the N block for `n` columns contracting over `k` (all shards).

  Lane-aligned, and as wide as VMEM allows, since a narrow block makes a
  few-row (decode) call pay per-step overhead. It depends on the full shapes
  alone, so it is the same in every program and layout.

  Args:
    n: the columns per chip.
    k: the full contraction size.
  """
  dividing = [b for b in _BLOCK_N_CHOICES if n % b == 0]
  for b in dividing:
    if b * k * 4 <= _MAX_W_SLAB_BYTES:
      return b
  return dividing[-1] if dividing else None


def _kernel(x_ref, w_ref, o_ref, *, num_splits: int, w_nk: bool):
  """Sums the `num_splits` K blocks' rounded partials by `tree_sum`'s tree."""
  # An `[C, N, K // C]` weight block holds K in C chunks of whole blocks, as
  # stored. A one-block chunk feeds the MXU as `[N, Kb]`; a wider chunk (whole
  # lane tiles, unlike its blocks) is transposed in VMEM to `[K // C, N]` and
  # each block's rows taken from that. Either way the weight is read in its
  # stored layout rather than copied in HBM first.
  per_chunk = num_splits // w_ref.shape[0] if w_nk else 1
  chunks = (
      [w_ref[c].T for c in range(w_ref.shape[0])]
      if w_nk and per_chunk > 1
      else []
  )
  parts = []
  for s in range(num_splits):
    x = x_ref[s]
    # Casting the weight here rather than before the call spares a full-size
    # cast in HBM; it rounds the same.
    if w_nk and per_chunk == 1:
      p = jax.lax.dot_general(
          x,
          w_ref[s].astype(x.dtype),
          (((1,), (1,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
    else:
      if w_nk:
        kb = x.shape[1]
        b = s % per_chunk
        w = chunks[s // per_chunk][b * kb : (b + 1) * kb]
      else:
        w = w_ref[s]
      p = jnp.dot(x, w.astype(x.dtype), preferred_element_type=jnp.float32)
    parts.append(p.astype(o_ref.dtype))
  o_ref[...] = tree_reduce(parts, o_ref.dtype)


def kernel_supports(k_block: int, n: int, k: int) -> bool:
  """Returns whether the kernel handles K blocks of `k_block`, out of `k`."""
  if jax.default_backend() != 'tpu':
    return False
  return k_block % _K_BLOCK_ALIGN == 0 and _block_n(n, k) is not None


def split_k_partials_sum(
    x: jax.Array,
    w: jax.Array,
    out_dtype: Any,
    *,
    block_n: int,
    w_nk: bool = False,
) -> jax.Array:
  """Computes `tree_sum([x[s] @ w[g, s] for s])` for every `g`.

  Args:
    x: `[S, M, Kb]` bfloat16, the rows split into S K blocks.
    w: `[G, S, Kb, N]`, or, if `w_nk`, `[C, N, S * Kb // C]` (G = 1): an
      `[N, K]` weight as stored, in C consecutive chunks of whole K blocks
      (e.g. the chips' K slices after an all-gather); cast to `x.dtype`.
    out_dtype: the dtype of the partials and the result.
    block_n: the N block, from `_block_n` (any lane-aligned divisor of N is
      bitwise neutral).
    w_nk: whether `w` is an `[N, K]` weight in its stored layout, in chunks.

  Returns:
    `[M, G * N]`, group-major.

  Raises:
    ValueError: On a power-of-two violation or unaligned blocks.
  """
  num_splits, m, k_block = x.shape
  g = 1 if w_nk else w.shape[0]
  n = w.shape[1] if w_nk else w.shape[3]
  if num_splits & (num_splits - 1):
    raise ValueError(
        f'Need a power-of-two number of K blocks, got {num_splits}'
    )
  if m == 0:
    return jnp.zeros((0, g * n), out_dtype)
  # Every finite float8_e4m3fn / float8_e5m2 value is exact in bfloat16; on
  # TPUs without native FP8 MXU (gen <= 6), or when k_block is not a multiple
  # of the 1-byte sublane packing alignment (32), upcast losslessly to bf16.
  if x.dtype.itemsize == 1 and (
      not _has_native_fp8() or k_block % _sublane_align(x.dtype) != 0
  ):
    x = x.astype(jnp.bfloat16)
    w = w.astype(jnp.bfloat16)
  align = _sublane_align(x.dtype)
  if n % block_n or k_block % align:
    raise ValueError(
        f'N={n} must divide by block_n={block_n} and K block {k_block} by'
        f' {align}'
    )
  n_blocks = n // block_n
  block_m = min(_BLOCK_M, -(-m // align) * align)
  m_pad = -(-m // block_m) * block_m
  if m_pad != m:
    x = jnp.pad(x, ((0, 0), (0, m_pad - m), (0, 0)))
  if w_nk:
    c = w.shape[0]
    if (
        num_splits % c
        or w.shape[2] * c != num_splits * k_block
        or (c < num_splits and w.shape[2] % _LANES)
    ):
      raise ValueError(
          f'w {w.shape} does not hold {num_splits} K blocks in whole chunks'
          ' (of whole lane tiles, if wider than a block)'
      )
    w_spec = pl.BlockSpec(
        (c, block_n, w.shape[2]), lambda gi, j, i: (0, j, 0)
    )
  else:
    w_spec = pl.BlockSpec(
        (None, num_splits, k_block, block_n), lambda gi, j, i: (gi, 0, 0, j)
    )
  out = pl.pallas_call(
      functools.partial(_kernel, num_splits=num_splits, w_nk=w_nk),
      out_shape=jax.ShapeDtypeStruct((m_pad, g * n), out_dtype),
      # Rows innermost, so each weight block is fetched once.
      grid=(g, n_blocks, m_pad // block_m),
      in_specs=[
          pl.BlockSpec(
              (num_splits, block_m, k_block), lambda gi, j, i: (0, i, 0)
          ),
          w_spec,
      ],
      out_specs=pl.BlockSpec(
          (block_m, block_n), lambda gi, j, i: (i, gi * n_blocks + j)
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'parallel', 'parallel')
      ),
  )(x, w)
  return out[:m] if m_pad != m else out


def _x_blocks(x: jax.Array, num_blocks: int) -> jax.Array:
  """`[M, K]` -> `[num_blocks, M, K // num_blocks]`, x's consecutive K blocks."""
  m, k = x.shape
  return jnp.swapaxes(x.reshape(m, num_blocks, k // num_blocks), 0, 1)


def _w_blocks(w: jax.Array, num_blocks: int, w_nk: bool) -> jax.Array:
  """w's consecutive K blocks, as `split_k_partials_sum` takes them.

  Args:
    w: `[*L, K, N]`, or `[N, K]` if `w_nk`.
    num_blocks: the number of K blocks.
    w_nk: whether `w` is `[N, K]`.

  Returns:
    `[prod(L), num_blocks, K // num_blocks, N]` (a free reshape), or, if
    `w_nk`, `[1, N, K]` (as stored) when K is whole lane tiles, else the
    blocks `[num_blocks, N, K // num_blocks]` (a copy).
  """
  if w_nk:
    n, k = w.shape
    if num_blocks == 1 or k % _LANES == 0:
      return w[None]
    return jnp.swapaxes(w.reshape(n, num_blocks, k // num_blocks), 0, 1)
  k, n = w.shape[-2:]
  return w.reshape(-1, num_blocks, k // num_blocks, n)


def local_dot(
    x: jax.Array,
    w: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    *,
    num_blocks: int | None = None,
    w_nk: bool = False,
    block_n: int | None = None,
) -> jax.Array:
  """`x @ w` over the K this chip holds, as `num_blocks` consecutive blocks.

  The canonical contraction without a cross-chip reduction: each block's
  partial is one f32 dot rounded to `out_dtype`, and one kernel sums the
  partials by `tree_sum`'s tree.  Over an unsharded K, leave `num_blocks`
  None (`k_blocks(K)`).  On each of S chips holding consecutive K slices,
  `num_blocks=k_blocks(K) // S` followed by `reduce_utils`' tree over the chips
  gives the same bits as one chip's `local_dot` over all of K.

  Args:
    x: `[M, K]` bf16 or f32.
    w: `[*L, K, N]` (or `[N, K]` if `w_nk`) bf16 or f32, cast to `x.dtype` inside
      the kernel (pass f32 weights uncast). An N that is not a multiple of 128
      is zero-padded; every output column is its own dot, so that changes no
      bits.
    out_dtype: the output dtype (also the partials' dtype).
    num_blocks: the number of K blocks, a power of two; `k_blocks(K)` if None.
    w_nk: whether `w` is `[N, K]` (e.g. a tied embedding table), read as
      stored; gives the same bits as `local_dot(x, w.T)`.
    block_n: the kernel's N tile; `_block_n` of this call's shapes if None.
      Every output column is an independent dot over K, so any lane-aligned
      divisor of N gives the same bits.

  Returns:
    `[M, *L, N]`.

  Raises:
    ValueError: If `num_blocks` does not split K into blocks the kernel takes
      (multiples of 16), or off TPU.
  """
  k_dim = 1 if w_nk else w.ndim - 2
  if (
      x.ndim != 2
      or w.ndim < 2
      or (w_nk and w.ndim != 2)
      or x.shape[1] != w.shape[k_dim]
  ):
    raise ValueError(
        f'local_dot needs [M, K] @ [*L, K, N] (or [N, K] if w_nk), got'
        f' {x.shape} @ {w.shape}'
    )
  lead = () if w_nk else w.shape[:-2]
  n, k = w.shape if w_nk else w.shape[:-3:-1]
  if num_blocks is None:
    num_blocks = k_blocks(k) or 0
  n_pad = -(-n // _LANES) * _LANES
  if (
      num_blocks < 1
      or num_blocks & (num_blocks - 1)
      or k % num_blocks
      or not kernel_supports(k // num_blocks, n_pad, k)
  ):
    raise ValueError(
        f'local_dot does not admit x {x.shape} @ w {w.shape} in {num_blocks} K'
        f' blocks (backend {jax.default_backend()})'
    )
  if block_n is None:
    block_n = _block_n(n_pad, k)
    assert block_n is not None  # `kernel_supports` admitted this shape above.
  elif n_pad % block_n:
    raise ValueError(f'N={n} is not whole N tiles of {block_n}')
  if n_pad != n:
    pads = [(0, 0)] * w.ndim
    pads[0 if w_nk else -1] = (0, n_pad - n)
    w = jnp.pad(w, pads)
  out = split_k_partials_sum(
      _x_blocks(x, num_blocks),
      _w_blocks(w, num_blocks, w_nk),
      jnp.dtype(out_dtype),
      block_n=block_n,
      w_nk=w_nk,
  )
  # `[M, prod(L) * N_pad]`, group-major: a free reshape to `[M, *L, N_pad]`.
  out = out.reshape(x.shape[0], *lead, n_pad)
  return out[..., :n] if n_pad != n else out
