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
"""Canonical ops and HiJAX primitives for Zero-TIM.

Each canonical op is a small per-chip kernel (fixed K blocks, fixed tree) that
XLA (Shardy) shards via `custom_partitioning`: XLA picks operand shardings and
moves data; only a sharded reduction's cross-chip sum is ours.

* ``canon_dot`` / ``canon_dot_2d`` / ``CanonDot`` and ``canon_dot_general``:
  contractions ``[x @ w for w in ws]`` via ``sharded_dot``;
* ``canon_ragged_dot_general`` / ``CanonRaggedDot``: grouped (MoE expert)
  matmul via ``ragged_dot_utils``;
* ``canon_sum``: fixed-order inexact sum;
* ``canon_div``: division with the divisor behind an optimization barrier.
"""

from __future__ import annotations

from collections.abc import Sequence
import functools
import math
from typing import Any

import jax
from jax import core
from jax import lax
from jax import numpy as jnp
from jax.experimental import hijax
import numpy as np
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import sharded_dot
from tunix.experimental.zero_tim_hijax.utils import sum_utils

HiPrim = hijax.HiPrim


# ==============================================================================
# 1. CanonDot implementation, autodiff and batching rules
# ==============================================================================


def _dot_impl(
    x: jax.Array, ws: Sequence[jax.Array], *, out_dtype: Any, w_nk: bool
) -> tuple[jax.Array, ...]:
  """``[x @ w for w in ws]``, each canonical and sharded by XLA."""
  return tuple(
      sharded_dot.dot(x, w.astype(x.dtype), out_dtype, w_nk=w_nk)
      for w in ws
  )


def _dot_bwd(
    x: jax.Array,
    ws: tuple[jax.Array, ...],
    gs: tuple[jax.Array, ...],
    *,
    w_nk: bool,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
  """Backward pass for ``CanonDot`` via native XLA ``lax.dot_general``.

  Zero-TIM requires bitwise parity only on forward token log-probs (between the
  sampler and the trainer's forward scoring pass), so backward gradients use
  standard XLA contractions and GSPMD collectives.
  """
  dxs, dws = [], []
  for w_in, g in zip(ws, gs, strict=True):
    # Never cast high-precision gradients into unscaled 8-bit floats (FP8).
    bwd_dtype = g.dtype if x.dtype.itemsize < 2 else x.dtype
    x_c, w, g_c = (
        x.astype(bwd_dtype),
        w_in.astype(bwd_dtype),
        g.astype(bwd_dtype),
    )
    if w_nk:
      dx = lax.dot_general(
          g_c, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
      )
      dw = lax.dot_general(
          g_c, x_c, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
      )
    else:
      free_g = tuple(range(1, g_c.ndim))
      free_w = tuple(range(w.ndim - 2)) + (w.ndim - 1,)
      dx = lax.dot_general(
          g_c,
          w,
          ((free_g, free_w), ((), ())),
          preferred_element_type=jnp.float32,
      )
      # g_c is [M, *L, N], x_c is [M, K] -> dot over M gives [*L, N, K].
      dw = jnp.swapaxes(
          lax.dot_general(
              g_c,
              x_c,
              (((0,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          ),
          -1,
          -2,
      )
    dxs.append(dx)
    dws.append(dw.astype(w_in.dtype))
  return functools.reduce(lax.add, dxs).astype(x.dtype), tuple(dws)


def _dot_jvp(
    primals: tuple[jax.Array, tuple[jax.Array, ...]],
    tangents: tuple[Any, tuple[Any, ...]],
    *,
    ys: tuple[jax.Array, ...],
    out_dtype: Any,
    w_nk: bool,
) -> tuple[jax.Array, ...]:
  """Forward-mode tangents for ``CanonDot`` via native XLA ``jnp.einsum``."""
  (x, ws), (dx, dws) = primals, tangents
  jvp_dtype = out_dtype if x.dtype.itemsize < 2 else x.dtype
  x_c = x.astype(jvp_dtype)
  lead_chars = 'abcdefgh'
  dys = []
  for y, w_in, dw_in in zip(ys, ws, dws, strict=True):
    lead = '' if w_nk else lead_chars[: w_in.ndim - 2]
    eq = 'mk,nk->mn' if w_nk else f'mk,{lead}kn->m{lead}n'
    dy = jnp.zeros_like(y)
    if not isinstance(dx, hijax.Zero):
      dy = dy + jnp.einsum(
          eq,
          dx.astype(jvp_dtype),
          w_in.astype(jvp_dtype),
          preferred_element_type=jnp.float32,
      ).astype(out_dtype)
    if not isinstance(dw_in, hijax.Zero):
      dy = dy + jnp.einsum(
          eq,
          x_c,
          dw_in.astype(jvp_dtype),
          preferred_element_type=jnp.float32,
      ).astype(out_dtype)
    dys.append(dy)
  return tuple(dys)


def _dot_batch(
    prim: CanonDot, axis_data: Any, args: Any, dims: Any
) -> tuple[tuple[jax.Array, ...], tuple[int | None, ...]]:
  """Batching rule for ``CanonDot`` under ``jax.vmap``.

  When only the activation ``x`` is batched (the common case), folds the batch
  dimension ``B`` into ``M`` (`[B * M, K]`) and invokes ``canon_dot`` so every
  row still executes the canonical contraction. Batched weights raise: XLA's
  own batched dot is not canonical.
  """
  del axis_data
  x, ws = args
  d_x, d_ws = dims
  if any(d is not None for d in d_ws):
    raise NotImplementedError(
        'Zero-TIM has no canonical CanonDot batched over its weights (e.g.'
        ' jax.vmap over stacked weights).'
    )
  if d_x is None:
    return prim(x, ws), (None,) * len(ws)
  if d_x != 0:
    x = jnp.moveaxis(x, d_x, 0)
  b, m, k = x.shape
  outs_2d = canon_dot(
      x.reshape(b * m, k), ws, out_dtype=prim.out_dtype, w_nk=prim.w_nk
  )
  return (
      tuple(o.reshape(b, m, *o.shape[1:]) for o in outs_2d),
      (0,) * len(ws),
  )


# ==============================================================================
# 2. Single HiPrim for canonical contractions: CanonDot
# ==============================================================================


class CanonDot(HiPrim):
  """Canonical contraction ``[x @ w for w in ws]``.

  Staged as a ``HiPrim`` for two reasons:
  1. **Whole-jaxpr fusion**: each contraction stays one equation, so
     ``fusion.fuse_jaxpr`` can fuse sibling contractions sharing ``x``.
  2. **Forward-canonical / backward-XLA autodiff**: ``expand`` lowers the
     forward pass to ``sharded_dot`` (fixed ``k_blocks(K)`` kernel, sharded by
     XLA), while ``vjp_bwd_retval`` and ``jvp`` use native XLA ``jnp.einsum``.

  Attributes:
    in_avals: ``(x_aval, w_avals)`` where ``x_aval`` is 2D ``[M, K]`` and each
      entry of ``w_avals`` is ``[K, N]``, ``[*L, K, N]``, or ``[N, K]`` when
      ``w_nk=True``.
    out_aval: Tuple of output avals ``[M, *L, N]`` (or ``[M, N]`` if ``w_nk``).
    out_dtype: Output and partial accumulation rounding dtype.
    w_nk: If True, 2D weights have shape ``[N, K]`` and contract on axis 1.
  """

  def __init__(
      self,
      x_aval: core.ShapedArray,
      w_avals: Sequence[core.ShapedArray],
      *,
      out_dtype: Any = None,
      w_nk: bool = False,
  ):
    w_avals = tuple(w_avals)
    if x_aval.ndim != 2 or not w_avals:
      raise ValueError(
          f'CanonDot requires 2D x and non-empty ws, got {x_aval}'
      )
    for w_a in w_avals:
      k_w = w_a.shape[-1] if w_nk else w_a.shape[-2]
      if x_aval.shape[1] != k_w:
        raise ValueError(
            f'Contraction dim mismatch: {x_aval.shape} vs {w_a.shape}'
        )
    # XLA shards the kernel through `custom_partitioning`, which takes Auto
    # axes only; fail closed on Explicit ones.
    common.active_mesh(x_aval, *w_avals)
    out_dtype = jnp.dtype(out_dtype or x_aval.dtype)
    out_avals = tuple(
        core.ShapedArray(
            (
                x_aval.shape[0],
                *w_a.shape[:-2],
                w_a.shape[w_a.ndim - 2 if w_nk else w_a.ndim - 1],
            ),
            out_dtype,
        )
        for w_a in w_avals
    )
    self.in_avals = (x_aval, w_avals)
    self.out_aval = out_avals
    self.out_dtype = out_dtype
    self.w_nk = bool(w_nk)
    self.params = dict(out_dtype=self.out_dtype, w_nk=self.w_nk)
    super().__init__()

  def expand(self, *args):
    """Lowers the forward contraction to the XLA-sharded canonical kernel."""
    x, ws = args
    return _dot_impl(x, ws, out_dtype=self.out_dtype, w_nk=self.w_nk)

  def vjp_fwd(self, nzs_in, /, *args):
    """Evaluates the canonical forward pass and saves ``(x, ws)`` for backward."""
    del nzs_in
    x, ws = args
    return self(x, ws), (x, ws)

  def vjp_bwd_retval(self, res: Any, gs: tuple[jax.Array, ...]):
    """Computes backward gradients ``(dx, dws)`` via native XLA ``jnp.einsum``."""
    x, ws = res
    return _dot_bwd(x, ws, gs, w_nk=self.w_nk)

  def jvp(self, primals: Any, tangents: Any):
    """Computes forward-mode primals via ``CanonDot`` and tangents via ``jnp.einsum``."""
    ys = self(*primals)
    return ys, _dot_jvp(
        primals, tangents, ys=ys, out_dtype=self.out_dtype, w_nk=self.w_nk
    )

  def batch(self, axis_data: Any, args: Any, dims: Any):
    """Batches ``CanonDot`` under ``jax.vmap`` by folding batch dims into ``M``."""
    return _dot_batch(self, axis_data, args, dims)


def canon_dot(
    x: jax.Array,
    ws: Sequence[jax.Array],
    *,
    out_dtype: Any = None,
    w_nk: bool = False,
) -> tuple[jax.Array, ...]:
  """Applies ``CanonDot`` to 2D activation ``x`` and one or more weights ``ws``.

  Args:
    x: 2D input activation ``[M, K]``.
    ws: Sequence of weights, each ``[K, N]``, ``[*L, K, N]``, or ``[N, K]``
      (when ``w_nk=True``).
    out_dtype: Output dtype (defaults to ``x.dtype``).
    w_nk: Whether 2D weights have layout ``[N, K]`` (contracting on axis 1).

  Returns:
    Tuple of contraction outputs, one ``[M, *L, N]`` array per weight in ``ws``.
  """
  ws = tuple(ws)
  return CanonDot(
      jax.typeof(x),
      tuple(jax.typeof(w) for w in ws),
      out_dtype=out_dtype,
      w_nk=w_nk,
  )(x, ws)


def canon_dot_2d(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    out_dtype: Any = None,
    w_nk: bool = False,
) -> jax.Array:
  """Single-weight 2D wrapper around ``canon_dot`` returning one ``[M, N]`` array."""
  (out,) = canon_dot(lhs, (rhs,), out_dtype=out_dtype, w_nk=w_nk)
  return out


# ==============================================================================
# 3. General N-D canon_dot_general
# ==============================================================================


def _attention_out_dot(
    lhs: jax.Array,
    rhs: jax.Array,
    lhs_c: Sequence[int],
    rhs_c: Sequence[int],
    *,
    out_dtype: Any,
) -> jax.Array:
  """2-axis contraction ``[*B, N, H] @ [N, H, D] -> [*B, D]`` (attention output).

  Aligns the two contracting axes ``(N, H)`` at the end of ``lhs`` and the
  start of ``rhs`` in matching order, then flattens them into ``K = N * H``
  (``N`` major, so a heads-sharded weight keeps contiguous head blocks) and
  delegates to ``canon_dot_2d``.
  """
  pairs = sorted(zip(lhs_c, rhs_c))
  lhs_c = tuple(p[0] for p in pairs)
  rhs_c = tuple(p[1] for p in pairs)
  if lhs_c != (lhs.ndim - 2, lhs.ndim - 1):
    lhs = jnp.moveaxis(lhs, lhs_c, (-2, -1))
  if rhs_c != (0, 1):
    rhs = jnp.moveaxis(rhs, rhs_c, (0, 1))
  lead_shape, rhs_trail = lhs.shape[:-2], rhs.shape[2:]
  k = lhs.shape[-2] * lhs.shape[-1]
  out_2d = canon_dot_2d(
      lhs.reshape(math.prod(lead_shape), k),
      rhs.reshape(k, math.prod(rhs_trail)),
      out_dtype=out_dtype,
  )
  return out_2d.reshape(*lead_shape, *rhs_trail)


def _is_batched_weighted_sum(
    lhs: jax.Array, rhs: jax.Array, dimension_numbers: Any
) -> bool:
  """Whether ``dot_general`` is a batched weighted sum over one axis.

  I.e. one contracting axis, batch dims on both sides, and no free ``rhs``
  dims: each output element sums ``lhs * rhs`` over the contracting axis
  (e.g. an MoE expert combine ``einsum('blkd,blk->bld', out, weights)``).
  """
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  return (
      bool(lhs_b)
      and len(lhs_b) == len(rhs_b)
      and len(lhs_c) == 1
      and len(rhs_c) == 1
      and rhs.ndim == len(rhs_b) + 1
      and lhs.ndim > len(lhs_b) + 1
  )


def _batched_weighted_sum(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: Any,
    out_dtype: Any,
) -> jax.Array:
  """A batched weighted sum (see ``_is_batched_weighted_sum``), summed canonically.

  Each product is formed in f32 and the terms are summed by ``canon_sum``'s
  fixed tree, then rounded to ``out_dtype``, so the result does not depend on
  the batch shape (e.g. a sampler step vs. a trainer batch).

  Args:
    lhs: ``[*B, *F, C]`` up to an axis permutation.
    rhs: ``[*B, C]`` up to an axis permutation.
    dimension_numbers: ``dot_general``'s dimension numbers.
    out_dtype: the output dtype.

  Returns:
    ``[*B, *F]``, ``dot_general``'s output layout.
  """
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  lhs_b = tuple(d % lhs.ndim for d in lhs_b)
  rhs_b = tuple(d % rhs.ndim for d in rhs_b)
  lhs_c, rhs_c = lhs_c[0] % lhs.ndim, rhs_c[0] % rhs.ndim
  lhs_f = tuple(d for d in range(lhs.ndim) if d not in (*lhs_b, lhs_c))
  x = jnp.transpose(lhs, (*lhs_b, *lhs_f, lhs_c)).astype(jnp.float32)
  w = jnp.transpose(rhs, (*rhs_b, rhs_c)).astype(jnp.float32)
  w = w.reshape(*w.shape[:-1], *((1,) * len(lhs_f)), w.shape[-1])
  return canon_sum(x * w, axes=(x.ndim - 1,)).astype(out_dtype)


def canon_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: Any,
    precision: Any = None,
    preferred_element_type: Any = None,
    *,
    out_sharding: Any = None,
) -> jax.Array:
  """Canonical replacement for ``jax.lax.dot_general``.

  Normalizes non-batched floating-point contractions into 2D-LHS ``CanonDot``
  applications across five cases:
  1. **Batched or non-float passthrough**: Batched weighted sums over one axis
     (e.g. an MoE expert combine ``einsum('blkd,blk->bld', ...)``) are summed
     in a fixed order by ``_batched_weighted_sum``; other contractions with
     batch dimensions (``lhs_b`` or ``rhs_b``) or integer operands pass through
     to ``lax.dot_general_p.bind``.
  2. **Operand swap when activation is on RHS**: If ``lhs``'s contracting axes
     are not trailing but ``rhs``'s are trailing, swaps ``(lhs, rhs)`` so the
     activation is ``lhs`` and the weight is ``rhs``, then transposes the result.
  3. **2-axis contraction (``n_c == 2``)**: Delegates to ``_attention_out_dot``
     (e.g. ``einsum('btnh,nhd->btd', attn_out, w_o)``).
  4. **1-axis contraction with 2D weight (``[K, N]`` or ``[N, K]``)**: Flattens
     ``lhs``'s leading batch/sequence axes into ``M`` (``x_2d`` of shape
     ``[M, K]``) and calls ``canon_dot_2d`` with ``w_nk=(rhs_c[0] == 1)`` (e.g.
     MLP projections ``[K, N]`` or tied embedding logits ``x @ w.T`` where
     ``w`` is ``[V, D]``).
  5. **1-axis contraction with 3D+ weight**:
     - Contracting at ``rhs.ndim - 2`` (``[*L, K, N]``, e.g. multi-head Q/K/V
       weights ``[N, D, H]`` or ``[2, K, D, H]``): calls ``canon_dot`` directly
       on the 3D+ weight (so ``fusion.fuse_jaxpr`` can fuse projections sharing
       ``x_2d``).
     - Contracting elsewhere (e.g. ``[K, *N_trail]``): moves K to ``-2`` (a
       transpose, which keeps the weight's sharding) and does the above.
  """
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  is_float = jnp.issubdtype(lhs.dtype, jnp.floating) and jnp.issubdtype(
      rhs.dtype, jnp.floating
  )
  if is_float and _is_batched_weighted_sum(lhs, rhs, dimension_numbers):
    return _batched_weighted_sum(
        lhs,
        rhs,
        dimension_numbers,
        jnp.dtype(preferred_element_type or lhs.dtype),
    )
  if (lhs_b or rhs_b) and is_float:
    raise NotImplementedError(
        'Zero-TIM has no canonical batched dot_general (other than a weighted'
        f' sum over one axis); got dimension_numbers={dimension_numbers}.'
    )
  if not is_float:
    return lax.dot_general_p.bind(
        lhs,
        rhs,
        dimension_numbers=dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        out_sharding=out_sharding,
    )
  lhs_c = tuple(d % lhs.ndim for d in lhs_c)
  rhs_c = tuple(d % rhs.ndim for d in rhs_c)
  out_dtype = jnp.dtype(preferred_element_type or lhs.dtype)

  # If `lhs` is the weight (contracting axes not at the end) and `rhs` is the
  # activation (contracting axes at the end), swap operands and transpose back.
  n_c = len(lhs_c)
  if set(lhs_c) != set(range(lhs.ndim - n_c, lhs.ndim)) and set(rhs_c) == set(
      range(rhs.ndim - n_c, rhs.ndim)
  ):
    swapped = canon_dot_general(
        rhs,
        lhs,
        ((rhs_c, lhs_c), ((), ())),
        preferred_element_type=preferred_element_type,
    )
    r_rhs, r_lhs = rhs.ndim - n_c, lhs.ndim - n_c
    return jnp.transpose(swapped, (*range(r_rhs, r_rhs + r_lhs), *range(r_rhs)))

  if n_c == 2:
    return _attention_out_dot(lhs, rhs, lhs_c, rhs_c, out_dtype=out_dtype)

  if n_c != 1:
    raise ValueError(f'Unsupported contraction dims: {dimension_numbers}')
  if lhs_c[0] != lhs.ndim - 1:
    lhs = jnp.moveaxis(lhs, lhs_c[0], -1)

  lead_shape = lhs.shape[:-1]
  x_2d = lhs.reshape(math.prod(lead_shape), lhs.shape[-1])

  # Case A: 2D weight `[K, N]` (`rhs_c == (0,)`) or `[N, K]` (`rhs_c == (1,)`).
  if rhs.ndim == 2:
    out_2d = canon_dot_2d(
        x_2d, rhs, out_dtype=out_dtype, w_nk=(rhs_c[0] == 1)
    )
    return out_2d.reshape(*lead_shape, out_2d.shape[-1])

  # Case B: 3D+ weight `[*L, K, N]`; any other contracting axis is moved to -2.
  if rhs_c[0] != rhs.ndim - 2:
    rhs = jnp.moveaxis(rhs, rhs_c[0], -2)
  (out_3d,) = canon_dot(x_2d, (rhs,), out_dtype=out_dtype)
  return out_3d.reshape(*lead_shape, *rhs.shape[:-2], rhs.shape[-1])


# ==============================================================================
# 4. Grouped (MoE expert) matmul stub (implemented in MoE follow-up CL)
# ==============================================================================


def canon_ragged_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    ragged_dot_dimension_numbers: Any,
    precision: Any = None,
    preferred_element_type: Any = None,
    **params: Any,
) -> jax.Array:
  """Stub for canonical ``lax.ragged_dot_general``."""
  return lax.ragged_dot_general(
      lhs,
      rhs,
      group_sizes,
      ragged_dot_dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      group_offset=params.get('group_offset'),
      out_sharding=params.get('out_sharding'),
  )


# ==============================================================================
# 5. Sums and divisions
# ==============================================================================


def canon_sum(
    x: jax.Array,
    *,
    axes: Sequence[int] | None = None,
    **params: Any,
) -> jax.Array:
  """Sums inexact ``x`` over ``axes`` in a fixed order, else ``lax.reduce_sum``."""
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.reduce_sum_p.bind(
        x,
        axes=(x.ndim - 1,) if axes is None else tuple(axes),
        **params,
    )
  out = sum_utils.fixed_order_sum(x, axes=axes)
  out_sharding = params.get('out_sharding')
  if out_sharding is not None:
    out = lax.with_sharding_constraint(out, out_sharding)
  return out


def canon_cumsum(
    x: jax.Array, *, axis: int, reverse: bool = False, **params: Any
) -> jax.Array:
  """``lax.cumsum`` in a fixed order (an associative scan), for inexact ``x``.

  XLA lowers ``cumsum`` per program (e.g. a reduce-window whose tiling depends
  on the shape); ``lax.associative_scan`` is a fixed graph of elementwise adds,
  so every element is summed the same way whatever the other axes' sizes.
  """
  del params
  if axis < -x.ndim or axis >= x.ndim:
    raise ValueError(f'axis {axis} is out of bounds for array of ndim {x.ndim}')
  axis = axis + x.ndim if axis < 0 else axis
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.cumsum_p.bind(x, axis=axis, reverse=reverse)
  return lax.associative_scan(lax.add, x, reverse=reverse, axis=axis)


def canon_div(x: jax.Array, d: jax.Array | np.ndarray | float) -> jax.Array:
  """Returns ``x / d`` with ``d`` hidden behind ``lax.optimization_barrier`` for inexact ``x``.

  Prevents XLA from rewriting ``x / c`` as ``x * (1 / c)`` differently between
  programs (e.g. constant-folded vs. runtime divisor).
  """
  d_arr = jnp.asarray(d, dtype=x.dtype)
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    return lax.div(x, d_arr)
  return lax.div(x, lax.optimization_barrier(d_arr))
