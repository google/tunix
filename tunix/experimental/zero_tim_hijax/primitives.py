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

* ``canon_dot`` / ``CanonDot`` and ``canon_dot_general``:
  contractions ``x @ w`` via ``sharded_dot.dot``;
* ``canon_ragged_dot_general``: grouped (MoE expert) matmul stub;
* ``canon_sum``: fixed-order inexact sum;
* ``canon_cumsum``: fixed-order inexact cumulative sum;
* ``canon_div``: division with the divisor behind an optimization barrier.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    x: jax.Array,
    w: jax.Array,
    *,
    out_dtype: jax.typing.DTypeLike,
    w_nk: bool,
) -> jax.Array:
  """``x @ w`` (or ``x @ w.T`` if ``w_nk``), canonical and sharded by XLA."""
  # Promote mixed-precision inputs so e.g. a bf16 weight is never silently
  # quantized down to unscaled 8-bit FP8 when paired with an FP8 activation.
  op_dtype = jnp.result_type(x.dtype, w.dtype)
  return sharded_dot.dot(
      x.astype(op_dtype), w.astype(op_dtype), out_dtype, w_nk=w_nk
  )


def _dot_bwd(
    x: jax.Array,
    w_in: jax.Array,
    g: jax.Array | hijax.Zero,
    *,
    w_nk: bool,
) -> tuple[jax.Array | hijax.Zero, jax.Array | hijax.Zero]:
  """Backward pass for ``CanonDot`` via native XLA ``lax.dot_general``.

  Zero-TIM requires bitwise parity only on forward token log-probs (between the
  sampler and the trainer's forward scoring pass), so backward gradients use
  standard XLA contractions and GSPMD collectives.
  """
  if isinstance(g, hijax.Zero):
    return (
        hijax.Zero(jax.typeof(x).to_ct_aval()),
        hijax.Zero(jax.typeof(w_in).to_ct_aval()),
    )
  # Compute backward contractions in at least 16-bit precision so intermediate
  # products do not overflow unscaled FP8; returned cotangents are cast back to
  # primal dtypes as JAX VJP requires.
  bwd_dtype = jnp.result_type(g.dtype, jnp.bfloat16) if (
      x.dtype.itemsize < 2 or w_in.dtype.itemsize < 2
  ) else jnp.result_type(x.dtype, w_in.dtype)
  x_c = x.astype(bwd_dtype)
  w = w_in.astype(bwd_dtype)
  g_c = g.astype(bwd_dtype)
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
  return dx.astype(x.dtype), dw.astype(w_in.dtype)


def _dot_jvp(
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array | hijax.Zero, jax.Array | hijax.Zero],
    *,
    y: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    w_nk: bool,
) -> jax.Array:
  """Forward-mode tangents for ``CanonDot`` via native XLA ``lax.dot_general``."""
  (x, w_in), (dx, dw_in) = primals, tangents
  jvp_dtype = (
      jnp.result_type(out_dtype, jnp.bfloat16)
      if x.dtype.itemsize < 2 or w_in.dtype.itemsize < 2
      else jnp.result_type(x.dtype, w_in.dtype)
  )
  dn = (((1,), (1,)), ((), ())) if w_nk else (((1,), (w_in.ndim - 2,)), ((), ()))
  dy = jnp.zeros_like(y)
  if not isinstance(dx, hijax.Zero):
    dy = dy + lax.dot_general(
        dx.astype(jvp_dtype),
        w_in.astype(jvp_dtype),
        dn,
        preferred_element_type=jnp.float32,
    ).astype(out_dtype)
  if not isinstance(dw_in, hijax.Zero):
    dy = dy + lax.dot_general(
        x.astype(jvp_dtype),
        dw_in.astype(jvp_dtype),
        dn,
        preferred_element_type=jnp.float32,
    ).astype(out_dtype)
  return dy


def _dot_batch(
    prim: CanonDot,
    axis_data: Any,
    args: tuple[jax.Array, jax.Array],
    dims: tuple[int | None, int | None],
) -> tuple[jax.Array, int | None]:
  """Batching rule for ``CanonDot`` under ``jax.vmap``.

  When only the activation ``x`` is batched (the common case), folds the batch
  dimension ``B`` into ``M`` (`[B * M, K]`) and invokes ``canon_dot`` so every
  row still executes the canonical contraction. Batched weights raise: XLA's
  own batched dot is not canonical.
  """
  del axis_data
  x, w = args
  d_x, d_w = dims
  if d_w is not None:
    raise NotImplementedError(
        'Zero-TIM has no canonical CanonDot batched over its weight (e.g.'
        ' jax.vmap over stacked weights).'
    )
  if d_x is None:
    return prim(x, w), None
  if d_x != 0:
    x = jnp.moveaxis(x, d_x, 0)
  b, m, k = x.shape
  out_2d = canon_dot(
      x.reshape(b * m, k), w, out_dtype=prim.out_dtype, w_nk=prim.w_nk
  )
  return out_2d.reshape(b, m, *out_2d.shape[1:]), 0


# ==============================================================================
# 2. Single HiPrim for canonical contractions: CanonDot
# ==============================================================================


class CanonDot(HiPrim):
  """Canonical contraction ``x @ w`` (or ``x @ w.T`` if ``w_nk``).

  Staged as a ``HiPrim`` so forward passes lower to ``sharded_dot.dot`` (fixed
  ``k_blocks(K)`` kernel, sharded by XLA) while ``vjp_bwd_retval`` and ``jvp``
  use native XLA ``lax.dot_general``.

  Attributes:
    in_avals: ``(x_aval, w_aval)`` where ``x_aval`` is 2D ``[M, K]`` and
      ``w_aval`` is ``[K, N]``, ``[*L, K, N]``, or ``[N, K]`` when
      ``w_nk=True``.
    out_aval: Output aval ``[M, *L, N]`` (or ``[M, N]`` if ``w_nk``).
    out_dtype: Output and partial accumulation rounding dtype.
    w_nk: If True, 2D weight has shape ``[N, K]`` and contracts on axis 1.
  """

  def __init__(
      self,
      x_aval: core.ShapedArray,
      w_aval: core.ShapedArray,
      *,
      out_dtype: jax.typing.DTypeLike | None = None,
      w_nk: bool = False,
  ):
    if x_aval.ndim != 2 or w_aval.ndim < 2 or (w_nk and w_aval.ndim != 2):
      raise ValueError(
          f'CanonDot requires 2D x and >=2D w (2D if w_nk), got'
          f' {x_aval.shape} @ {w_aval.shape}'
      )
    k_w = w_aval.shape[-1] if w_nk else w_aval.shape[-2]
    if x_aval.shape[1] != k_w:
      raise ValueError(
          f'Contraction dim mismatch: {x_aval.shape} vs {w_aval.shape}'
      )
    # XLA shards the kernel through `custom_partitioning`, which takes Auto
    # axes only; fail closed on Explicit ones.
    common.active_mesh(x_aval, w_aval)
    out_dtype = jnp.dtype(
        out_dtype or jnp.result_type(x_aval.dtype, w_aval.dtype)
    )
    out_aval = core.ShapedArray(
        (
            x_aval.shape[0],
            *w_aval.shape[:-2],
            w_aval.shape[w_aval.ndim - 2 if w_nk else w_aval.ndim - 1],
        ),
        out_dtype,
    )
    self.in_avals = (x_aval, w_aval)
    self.out_aval = out_aval
    self.out_dtype = out_dtype
    self.w_nk = bool(w_nk)
    self.params = dict(out_dtype=self.out_dtype, w_nk=self.w_nk)
    super().__init__()

  def expand(self, *args):
    """Lowers the forward contraction to the XLA-sharded canonical kernel."""
    x, w = args
    return _dot_impl(x, w, out_dtype=self.out_dtype, w_nk=self.w_nk)

  def vjp_fwd(self, nzs_in, /, *args):
    """Evaluates the canonical forward pass and saves ``(x, w)`` for backward."""
    del nzs_in
    x, w = args
    return self(x, w), (x, w)

  def vjp_bwd_retval(
      self, res: tuple[jax.Array, jax.Array], g: jax.Array | hijax.Zero
  ) -> tuple[jax.Array | hijax.Zero, jax.Array | hijax.Zero]:
    """Computes backward gradients ``(dx, dw)`` via native XLA ``lax.dot_general``."""
    x, w = res
    return _dot_bwd(x, w, g, w_nk=self.w_nk)

  def jvp(
      self,
      primals: tuple[jax.Array, jax.Array],
      tangents: tuple[jax.Array | hijax.Zero, jax.Array | hijax.Zero],
  ) -> tuple[jax.Array, jax.Array]:
    """Computes forward-mode primals via ``CanonDot`` and tangents via ``lax.dot_general``."""
    y = self(*primals)
    return y, _dot_jvp(
        primals, tangents, y=y, out_dtype=self.out_dtype, w_nk=self.w_nk
    )

  def batch(
      self,
      axis_data: Any,
      args: tuple[jax.Array, jax.Array],
      dims: tuple[int | None, int | None],
  ) -> tuple[jax.Array, int | None]:
    """Batches ``CanonDot`` under ``jax.vmap`` by folding batch dims into ``M``."""
    return _dot_batch(self, axis_data, args, dims)


def canon_dot(
    x: jax.Array,
    w: jax.Array,
    *,
    out_dtype: jax.typing.DTypeLike | None = None,
    w_nk: bool = False,
) -> jax.Array:
  """Applies ``CanonDot`` to 2D activation ``x`` and weight ``w``.

  Args:
    x: 2D input activation ``[M, K]``.
    w: Weight of shape ``[K, N]``, ``[*L, K, N]``, or ``[N, K]`` (when
      ``w_nk=True``).
    out_dtype: Output dtype (defaults to ``jnp.result_type(x, w)``).
    w_nk: Whether 2D weight has layout ``[N, K]`` (contracting on axis 1).

  Returns:
    Contraction output ``[M, *L, N]``.
  """
  return CanonDot(
      jax.typeof(x),
      jax.typeof(w),
      out_dtype=out_dtype,
      w_nk=w_nk,
  )(x, w)


# ==============================================================================
# 3. General N-D canon_dot_general
# ==============================================================================


def _attention_out_dot(
    lhs: jax.Array,
    rhs: jax.Array,
    lhs_c: Sequence[int],
    rhs_c: Sequence[int],
    *,
    out_dtype: jax.typing.DTypeLike,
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
  out_2d = canon_dot(
      lhs.reshape(math.prod(lead_shape), k),
      rhs.reshape(k, math.prod(rhs_trail)),
      out_dtype=out_dtype,
  )
  return out_2d.reshape(*lead_shape, *rhs_trail)


def _is_batched_weighted_sum(
    lhs: jax.Array, rhs: jax.Array, dimension_numbers: lax.DotDimensionNumbers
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
    dimension_numbers: lax.DotDimensionNumbers,
    out_dtype: jax.typing.DTypeLike,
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
    dimension_numbers: lax.DotDimensionNumbers,
    precision: lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
    *,
    out_sharding: jax.sharding.Sharding | jax.sharding.PartitionSpec | None = None,
) -> jax.Array:
  """Canonical replacement for ``jax.lax.dot_general``.

  Normalizes non-batched floating-point contractions into 2D-LHS ``CanonDot``
  applications across five cases:
  1. **Batched or non-float handling**: Batched weighted sums over one axis
     (e.g. an MoE expert combine ``einsum('blkd,blk->bld', ...)``) are summed
     in a fixed order by ``_batched_weighted_sum``; other floating-point
     contractions with batch dimensions raise ``NotImplementedError``, while
     non-float contractions pass through to ``lax.dot_general_p.bind``.
  2. **Operand swap when activation is on RHS**: If ``lhs``'s contracting axes
     are not trailing but ``rhs``'s are trailing, swaps ``(lhs, rhs)`` so the
     activation is ``lhs`` and the weight is ``rhs``, then transposes the result.
  3. **2-axis contraction (``n_c == 2``)**: Delegates to ``_attention_out_dot``
     (e.g. ``einsum('btnh,nhd->btd', attn_out, w_o)``).
  4. **1-axis contraction with 1D/2D weight (``[K]``, ``[K, N]``, or ``[N, K]``)**:
     Flattens ``lhs``'s leading batch/sequence axes into ``M`` (``x_2d`` of
     shape ``[M, K]``) and calls ``canon_dot`` with ``w_nk=(rhs_c[0] == 1)``
     (e.g. MLP projections ``[K, N]`` or tied embedding logits ``x @ w.T``).
  5. **1-axis contraction with 3D+ weight**:
     - Contracting at ``rhs.ndim - 2`` (``[*L, K, N]``, e.g. multi-head Q/K/V
       weights ``[N, D, H]``): calls ``canon_dot`` directly on the 3D+ weight.
     - Contracting elsewhere (e.g. ``[K, *N_trail]``): moves K to ``-2`` (a
       transpose, which keeps the weight's sharding) and does the above.
  """
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  is_float = jnp.issubdtype(lhs.dtype, jnp.floating) and jnp.issubdtype(
      rhs.dtype, jnp.floating
  )
  out_dtype = jnp.dtype(
      preferred_element_type or jnp.result_type(lhs.dtype, rhs.dtype)
  )
  if is_float and _is_batched_weighted_sum(lhs, rhs, dimension_numbers):
    out = _batched_weighted_sum(lhs, rhs, dimension_numbers, out_dtype)
    return (
        lax.with_sharding_constraint(out, out_sharding)
        if out_sharding is not None
        else out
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
        preferred_element_type=out_dtype,
    )
    r_rhs, r_lhs = rhs.ndim - n_c, lhs.ndim - n_c
    out = jnp.transpose(swapped, (*range(r_rhs, r_rhs + r_lhs), *range(r_rhs)))
    return (
        lax.with_sharding_constraint(out, out_sharding)
        if out_sharding is not None
        else out
    )

  if n_c == 2:
    out = _attention_out_dot(lhs, rhs, lhs_c, rhs_c, out_dtype=out_dtype)
    return (
        lax.with_sharding_constraint(out, out_sharding)
        if out_sharding is not None
        else out
    )

  if n_c != 1:
    raise ValueError(f'Unsupported contraction dims: {dimension_numbers}')
  if lhs_c[0] != lhs.ndim - 1:
    lhs = jnp.moveaxis(lhs, lhs_c[0], -1)

  lead_shape = lhs.shape[:-1]
  x_2d = lhs.reshape(math.prod(lead_shape), lhs.shape[-1])

  if rhs.ndim == 1:
    out = canon_dot(x_2d, rhs[:, None], out_dtype=out_dtype).reshape(lead_shape)
  elif rhs.ndim == 2:
    # Case A: 2D weight `[K, N]` (`rhs_c == (0,)`) or `[N, K]` (`rhs_c == (1,)`).
    out_2d = canon_dot(x_2d, rhs, out_dtype=out_dtype, w_nk=(rhs_c[0] == 1))
    out = out_2d.reshape(*lead_shape, out_2d.shape[-1])
  else:
    # Case B: 3D+ weight `[*L, K, N]`; any other contracting axis is moved to -2.
    if rhs_c[0] != rhs.ndim - 2:
      rhs = jnp.moveaxis(rhs, rhs_c[0], -2)
    out_3d = canon_dot(x_2d, rhs, out_dtype=out_dtype)
    out = out_3d.reshape(*lead_shape, *rhs.shape[:-2], rhs.shape[-1])
  return (
      lax.with_sharding_constraint(out, out_sharding)
      if out_sharding is not None
      else out
  )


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
