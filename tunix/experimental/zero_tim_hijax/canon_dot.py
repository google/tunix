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
"""Canonical N-D dot contraction (`canon_dot_general`) for Zero-TIM.

Organization:
  1. `canon_dot_general`: Single public entry point that normalizes N-D
     contractions into 2D-LHS `_CanonDot`.
  2. `_CanonDot(hijax.HiPrim)`: Core 2D-LHS primitive (`[M, K] @ [*L, K, N]` or
     `[N, K]`) lowering forward passes to `_sharded_dot` and AD to native XLA
     `lax.dot_general`.
  3. Multi-chip sharding (`_sharded_dot`) and fixed-order cross-chip reduction
     (`_fixed_order_gather_sum`).
  4. Single-chip Pallas TPU matmul kernel (`_local_dot`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
import math
from typing import Any, NamedTuple

import jax
from jax import core
from jax import lax
from jax import numpy as jnp
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import sharding_utils
from tunix.experimental.zero_tim_hijax.utils import sum_utils

# Cap block_m at 128: on TPU v6e (256x256 MXU), Mosaic lowers jnp.dot
# differently when block_m > 128 vs decode's block_m <= 128, breaking bitwise
# parity between training (large M) and decode (small M).
_BLOCK_M_CHOICES = (128, 64, 32)
_BLOCK_N_CHOICES = (4096, 2048, 1024, 512, 256, 128)
_LANES = 128
_K_BLOCK_ALIGN = 16
_MAX_K_BLOCKS = 8
_SCATTER_MIN_ROWS = 4096


# ==============================================================================
# 1. Public entry point & N-D operand normalization
# ==============================================================================


def _is_default_precision(precision: lax.PrecisionLike) -> bool:
  """Returns whether ``precision`` selects JAX's default dot precision."""
  if precision is None or precision in (
      lax.Precision.DEFAULT,
      lax.DotAlgorithmPreset.DEFAULT,
  ):
    return True
  if isinstance(precision, str):
    return precision.lower() == 'default'
  if isinstance(precision, tuple) and len(precision) == 2:
    return all(_is_default_precision(p) for p in precision)
  return False


def _preserve_explicit_spec(
    spec: common.Spec | jax.sharding.Sharding | None, ndim: int
) -> tuple[Any, ...] | None:
  """Normalizes ``spec`` while preserving explicit replicated ``(None, ...)``."""
  raw = (
      getattr(spec, 'spec', None)
      if isinstance(spec, jax.sharding.Sharding)
      else spec
  )
  if isinstance(raw, (P, tuple, list)):
    if raw and all(e is P.UNCONSTRAINED for e in raw):
      return None
    cleaned = tuple(None if e is P.UNCONSTRAINED else e for e in raw)
    return cleaned + (None,) * (ndim - len(cleaned))
  return sharding_utils.normalize_spec(spec, ndim)


def canon_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
    *,
    out_sharding: (
        jax.sharding.Sharding | jax.sharding.PartitionSpec | None
    ) = None,
    lhs_spec: common.Spec | None = None,
    rhs_spec: common.Spec | None = None,
    sum_fn: Callable[..., jax.Array] = sum_utils.fixed_order_sum,
) -> jax.Array:
  """Returns the canonical general dot contraction of ``lhs`` and ``rhs``."""
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  lhs_inexact = jnp.issubdtype(lhs.dtype, jnp.inexact)
  rhs_inexact = jnp.issubdtype(rhs.dtype, jnp.inexact)
  out_inexact = preferred_element_type is not None and jnp.issubdtype(
      jnp.dtype(preferred_element_type), jnp.inexact
  )

  # Exact integer contractions pass through unchanged.
  if not (lhs_inexact or rhs_inexact or out_inexact):
    return lax.dot_general(
        lhs,
        rhs,
        dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        out_sharding=out_sharding,
    )

  if not (
      jnp.issubdtype(lhs.dtype, jnp.floating)
      and jnp.issubdtype(rhs.dtype, jnp.floating)
  ):
    raise NotImplementedError(
        'Zero-TIM only supports floating-point or exact integer dot_general;'
        f' got lhs={lhs.dtype}, rhs={rhs.dtype},'
        f' preferred_element_type={preferred_element_type}.'
    )

  if not _is_default_precision(precision):
    raise NotImplementedError(
        'Zero-TIM only supports default precision for floating-point'
        f' dot_general; got precision={precision!r}.'
    )

  out_dtype = (
      jnp.dtype(preferred_element_type)
      if preferred_element_type is not None
      else _promote_dot_dtypes(lhs.dtype, rhs.dtype)
  )

  # Batched contractions: only 1-axis weighted sums are supported (e.g. MoE
  # expert combine `einsum('blkd,blk->bld', out, weights)`).
  if _is_batched_weighted_sum(lhs, rhs, dimension_numbers):
    out = _batched_weighted_sum(
        lhs, rhs, dimension_numbers, out_dtype, sum_fn=sum_fn
    )
  elif lhs_b or rhs_b:
    raise NotImplementedError(
        'Zero-TIM has no canonical batched dot_general (other than a weighted'
        f' sum over one axis); got dimension_numbers={dimension_numbers}.'
    )
  else:
    lhs_c = tuple(d % lhs.ndim for d in lhs_c)
    rhs_c = tuple(d % rhs.ndim for d in rhs_c)

    # Preserve explicit replicated `(None, ...)` tuples/NamedShardings on `lhs_spec`.
    lhs_spec_t = _preserve_explicit_spec(lhs_spec, lhs.ndim)
    rhs_spec_t = sharding_utils.normalize_spec(rhs_spec, rhs.ndim)
    n_c = len(lhs_c)

    # If `lhs` is the weight (non-trailing contracting axes) and `rhs` is the
    # activation (trailing contracting axes), swap operands and transpose back.
    if set(lhs_c) != set(range(lhs.ndim - n_c, lhs.ndim)) and set(rhs_c) == set(
        range(rhs.ndim - n_c, rhs.ndim)
    ):
      swapped = canon_dot_general(
          rhs,
          lhs,
          ((rhs_c, lhs_c), ((), ())),
          preferred_element_type=out_dtype,
          lhs_spec=rhs_spec,
          rhs_spec=lhs_spec,
          sum_fn=sum_fn,
      )
      r_rhs, r_lhs = rhs.ndim - n_c, lhs.ndim - n_c
      out = jnp.transpose(
          swapped, (*range(r_rhs, r_rhs + r_lhs), *range(r_rhs))
      )
    elif not lhs_c or len(lhs_c) != len(rhs_c):
      raise ValueError(f'Unsupported contraction dims: {dimension_numbers}')
    else:
      # Normalize operands into 2D-LHS `[M, K]` and `[K, N]` / `[N, K]` /
      # `[*L, K, N]` RHS (matching XLA's `DotDecomposer` layout).
      pairs = sorted(zip(lhs_c, rhs_c, strict=True))
      lhs_c = tuple(p[0] for p in pairs)
      rhs_c = tuple(p[1] for p in pairs)
      x_2d, x_spec_2d, lead_shape = _normalize_lhs(
          lhs, lhs_c, lhs_spec_t, jax.typeof(rhs)
      )
      w, w_spec, w_nk, rhs_out_shape = _normalize_rhs(rhs, rhs_c, rhs_spec_t)
      out = _dot_2d(
          x_2d,
          w,
          out_dtype=out_dtype,
          w_nk=w_nk,
          x_spec=x_spec_2d,
          w_spec=w_spec,
      ).reshape(*lead_shape, *rhs_out_shape)

  if out_sharding is not None:
    out = lax.with_sharding_constraint(out, out_sharding)
  return out


def _normalize_lhs(
    lhs: jax.Array,
    lhs_c: tuple[int, ...],
    lhs_spec: tuple[Any, ...] | None,
    w_aval: core.ShapedArray,
) -> tuple[jax.Array, tuple[Any, ...] | None, tuple[int, ...]]:
  """Returns `(x_2d, x_spec_2d, lead_shape)` with contracting dims trailing."""
  n_c = len(lhs_c)
  target = tuple(range(lhs.ndim - n_c, lhs.ndim))
  if lhs_c != target:
    lhs_spec = _moveaxis_spec(lhs_spec, lhs_c, target, lhs.ndim)
    lhs = jnp.moveaxis(lhs, lhs_c, target)
  lead_shape = lhs.shape[:-n_c]
  x_2d_shape = (math.prod(lead_shape), math.prod(lhs.shape[-n_c:]))
  if lhs_spec is not None and all(e is None for e in lhs_spec):
    x_spec_2d = (None, None)
  else:
    x_spec_2d = sharding_utils.reshape_spec(lhs_spec, lhs.shape, x_2d_shape)
    if x_spec_2d is None:
      x_spec_2d = _default_x_spec_2d(lead_shape, jax.typeof(lhs), w_aval)
  return lhs.reshape(x_2d_shape), x_spec_2d, lead_shape


def _normalize_rhs(
    rhs: jax.Array,
    rhs_c: tuple[int, ...],
    rhs_spec: tuple[Any, ...] | None,
) -> tuple[jax.Array, tuple[Any, ...] | None, bool, tuple[int, ...]]:
  """Returns `(w, w_spec, w_nk, rhs_out_shape)` for `_CanonDot`."""
  n_c = len(rhs_c)
  if n_c == 1:
    if rhs.ndim == 1:
      w_spec = (rhs_spec[0], None) if rhs_spec is not None else None
      return rhs[:, None], w_spec, False, ()
    if rhs.ndim == 2:
      w_nk = rhs_c[0] == 1
      return rhs, rhs_spec, w_nk, (rhs.shape[0 if w_nk else 1],)
    if rhs_c[0] != rhs.ndim - 2:
      rhs_spec = _moveaxis_spec(rhs_spec, rhs_c[0], -2, rhs.ndim)
      rhs = jnp.moveaxis(rhs, rhs_c[0], -2)
    return rhs, rhs_spec, False, (*rhs.shape[:-2], rhs.shape[-1])

  # Multi-axis contraction (e.g. attention output `[N, H, D]`): move contracting
  # axes to the front and flatten to `[K, prod(rhs_trail)]`.
  target = tuple(range(n_c))
  if rhs_c != target:
    rhs_spec = _moveaxis_spec(rhs_spec, rhs_c, target, rhs.ndim)
    rhs = jnp.moveaxis(rhs, rhs_c, target)
  rhs_trail = rhs.shape[n_c:]
  w_2d_shape = (math.prod(rhs.shape[:n_c]), math.prod(rhs_trail))
  w_spec = sharding_utils.reshape_spec(rhs_spec, rhs.shape, w_2d_shape)
  return rhs.reshape(w_2d_shape), w_spec, False, rhs_trail


def _is_batched_weighted_sum(
    lhs: jax.Array, rhs: jax.Array, dimension_numbers: lax.DotDimensionNumbers
) -> bool:
  """Whether `dot_general` is a batched weighted sum over one axis."""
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
    *,
    sum_fn: Callable[..., jax.Array],
) -> jax.Array:
  """Returns the canonical batched weighted sum over one contracting axis."""
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  lhs_b = tuple(d % lhs.ndim for d in lhs_b)
  rhs_b = tuple(d % rhs.ndim for d in rhs_b)
  lhs_c, rhs_c = lhs_c[0] % lhs.ndim, rhs_c[0] % rhs.ndim
  lhs_f = tuple(d for d in range(lhs.ndim) if d not in (*lhs_b, lhs_c))
  x = jnp.transpose(lhs, (*lhs_b, *lhs_f, lhs_c)).astype(jnp.float32)
  w = jnp.transpose(rhs, (*rhs_b, rhs_c)).astype(jnp.float32)
  w = w.reshape(*w.shape[:-1], *((1,) * len(lhs_f)), w.shape[-1])
  return sum_fn(x * w, axes=(x.ndim - 1,)).astype(out_dtype)


def _promote_dot_dtypes(*dtypes: jax.typing.DTypeLike) -> jnp.dtype:
  """Promotes dot operand dtypes, upcasting mixed 8-bit floats to bfloat16."""
  resolved = [jnp.dtype(d) for d in dtypes]
  if len(set(resolved)) == 1:
    return resolved[0]
  return jnp.result_type(
      *(jnp.bfloat16 if d.itemsize < 2 else d for d in resolved)
  )


def _moveaxis_spec(
    spec: tuple[Any, ...] | None,
    src: int | Sequence[int],
    dst: int | Sequence[int],
    ndim: int,
) -> tuple[Any, ...] | None:
  if spec is None:
    return None
  src_t = (src,) if isinstance(src, int) else tuple(src)
  dst_t = (dst,) if isinstance(dst, int) else tuple(dst)
  src_t = tuple(s % ndim for s in src_t)
  dst_t = tuple(d % ndim for d in dst_t)
  order = [i for i in range(ndim) if i not in src_t]
  for d, s in sorted(zip(dst_t, src_t)):
    order.insert(d, s)
  return tuple(spec[i] for i in order)


def _auto_axes(mesh: common.Mesh) -> set[str]:
  return {
      name
      for name, axis_type in zip(mesh.axis_names, mesh.axis_types)
      if axis_type == jax.sharding.AxisType.Auto
  }


def _default_x_spec_2d(
    lead_shape: tuple[int, ...],
    x_aval: core.ShapedArray,
    w_aval: core.ShapedArray,
) -> tuple[Any, Any] | None:
  """Infers 2D row sharding from the batch dim (never sharding seq dim on FSDP)."""
  if len(lead_shape) < 2:
    return None
  mesh = common.active_mesh(x_aval, w_aval)
  if mesh.empty or mesh.size == 1:
    return None
  auto = _auto_axes(mesh)
  dp_axes = tuple(
      a
      for a in mesh.axis_names
      if a in ('dp', 'fsdp', 'data') and a in auto and mesh.shape[a] > 1
  )
  if dp_axes and lead_shape[0] % common.axes_size(mesh, dp_axes) == 0:
    return (common.spec_entry(dp_axes), None)
  return (None, None)


# ==============================================================================
# 2. Core 2D-LHS primitive: _CanonDot
# ==============================================================================


class _CanonDot(hijax.HiPrim):
  """Canonical 2D-LHS contraction ``x @ w`` (or ``x @ w.T`` when ``w_nk``)."""

  def __init__(
      self,
      x_aval: core.ShapedArray,
      w_aval: core.ShapedArray,
      *,
      out_dtype: jax.typing.DTypeLike | None = None,
      w_nk: bool = False,
      x_spec: common.Spec | None = None,
      w_spec: common.Spec | None = None,
      mesh: common.Mesh | None = None,
  ):
    if x_aval.ndim != 2 or w_aval.ndim < 2 or (w_nk and w_aval.ndim != 2):
      raise ValueError(
          'CanonDot requires 2D x and >=2D w (2D if w_nk), got'
          f' {x_aval.shape} @ {w_aval.shape}'
      )
    k_w = w_aval.shape[-1] if w_nk else w_aval.shape[-2]
    if x_aval.shape[1] != k_w:
      raise ValueError(
          f'Contraction dim mismatch: {x_aval.shape} vs {w_aval.shape}'
      )
    if mesh is None or mesh.empty:
      mesh = common.active_mesh(x_aval, w_aval)
    out_dtype = (
        jnp.dtype(out_dtype)
        if out_dtype is not None
        else _promote_dot_dtypes(x_aval.dtype, w_aval.dtype)
    )
    if not (
        out_dtype == jnp.bfloat16
        or (jnp.issubdtype(out_dtype, jnp.floating) and out_dtype.itemsize >= 4)
    ):
      raise ValueError(
          'CanonDot requires out_dtype to be bfloat16 or >= 32-bit float; got'
          f' {out_dtype}.'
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
    # Preserve explicit replicated `(None, None)` so `_sharded_dot` does not
    # fall back to sharding a flattened sequence dim over FSDP when B=1.
    self.x_spec = _preserve_explicit_spec(x_spec, x_aval.ndim)
    self.w_spec = sharding_utils.normalize_spec(w_spec, w_aval.ndim)
    self.mesh = mesh if not mesh.empty else None
    self.params = dict(
        out_dtype=self.out_dtype,
        w_nk=self.w_nk,
        x_spec=self.x_spec,
        w_spec=self.w_spec,
        mesh=self.mesh,
    )
    super().__init__()

  def expand(self, *args: jax.Array) -> jax.Array:
    x, w = args
    # Promote mixed-precision inputs so e.g. a bf16 weight is never quantized
    # down to unscaled 8-bit FP8 when paired with an FP8 activation.
    op_dtype = _promote_dot_dtypes(x.dtype, w.dtype)
    with xla_metadata.set_xla_metadata(allow_excess_precision=False):
      return _sharded_dot(
          x.astype(op_dtype),
          w.astype(op_dtype),
          self.out_dtype,
          w_nk=self.w_nk,
          x_spec=self.x_spec,
          w_spec=self.w_spec,
          mesh=self.mesh,
      )

  def vjp_fwd(self, nzs_in, /, *args):
    del nzs_in
    x, w = args
    return self(x, w), (x, w)

  def vjp_bwd_retval(
      self, res: tuple[jax.Array, jax.Array], g: jax.Array | hijax.Zero
  ) -> tuple[jax.Array | hijax.Zero, jax.Array | hijax.Zero]:
    x, w_in = res
    # Backward gradients use native XLA `lax.dot_general` (Zero-TIM requires
    # bitwise parity only on forward token log-probs).
    if isinstance(g, hijax.Zero):
      return (
          hijax.Zero(jax.typeof(x).to_ct_aval()),
          hijax.Zero(jax.typeof(w_in).to_ct_aval()),
      )
    bwd_dtype = (
        _promote_dot_dtypes(x.dtype, w_in.dtype, g.dtype, jnp.bfloat16)
        if (
            x.dtype.itemsize < 2
            or w_in.dtype.itemsize < 2
            or g.dtype.itemsize < 2
        )
        else _promote_dot_dtypes(x.dtype, w_in.dtype, g.dtype)
    )
    x_c = x.astype(bwd_dtype)
    w = w_in.astype(bwd_dtype)
    g_c = g.astype(bwd_dtype)
    if self.w_nk:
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

  def jvp(
      self,
      primals: tuple[jax.Array, jax.Array],
      tangents: tuple[jax.Array | hijax.Zero, jax.Array | hijax.Zero],
  ) -> tuple[jax.Array, jax.Array | hijax.Zero]:
    y = self(*primals)
    (x, w_in), (dx, dw_in) = primals, tangents
    if isinstance(dx, hijax.Zero) and isinstance(dw_in, hijax.Zero):
      return y, hijax.Zero(jax.typeof(y).to_tangent_aval())
    out_dt = jnp.dtype(self.out_dtype)
    jvp_dtype = (
        _promote_dot_dtypes(x.dtype, w_in.dtype, out_dt, jnp.bfloat16)
        if (
            x.dtype.itemsize < 2
            or w_in.dtype.itemsize < 2
            or out_dt.itemsize < 2
        )
        else _promote_dot_dtypes(x.dtype, w_in.dtype, out_dt)
    )
    dn = (
        (((1,), (1,)), ((), ()))
        if self.w_nk
        else (((1,), (w_in.ndim - 2,)), ((), ()))
    )
    dy: jax.Array | None = None
    if not isinstance(dx, hijax.Zero):
      dy = lax.dot_general(
          dx.astype(jvp_dtype),
          w_in.astype(jvp_dtype),
          dn,
          preferred_element_type=jnp.float32,
      ).astype(self.out_dtype)
    if not isinstance(dw_in, hijax.Zero):
      term = lax.dot_general(
          x.astype(jvp_dtype),
          dw_in.astype(jvp_dtype),
          dn,
          preferred_element_type=jnp.float32,
      ).astype(self.out_dtype)
      dy = term if dy is None else dy + term
    assert dy is not None
    return y, dy

  lin, linearized = hijax.linearize_from_jvp

  def batch(
      self,
      axis_data: Any,
      args: tuple[jax.Array, jax.Array],
      dims: tuple[int | None, int | None],
  ) -> tuple[jax.Array, int | None]:
    x, w = args
    d_x, d_w = dims
    if d_w is not None:
      raise NotImplementedError(
          'Zero-TIM has no canonical CanonDot batched over its weight (e.g.'
          ' jax.vmap over stacked weights).'
      )
    if d_x is None:
      return self(x, w), None
    if d_x != 0:
      x = jnp.moveaxis(x, d_x, 0)
    b, m, k = x.shape
    spmd_name = axis_data.spmd_name
    batch_axis = common.spec_entry(
        common.spec_axes(
            spmd_name if spmd_name is not None else axis_data.explicit_mesh_axis
        )
    )
    x_spec = None
    if self.x_spec is not None or batch_axis is not None:
      base_spec = self.x_spec if self.x_spec is not None else (None, None)
      b_axes = common.spec_axes(batch_axis)
      row_axes = b_axes + tuple(
          a for a in common.spec_axes(base_spec[0]) if a not in b_axes
      )
      x_spec = (common.spec_entry(row_axes), base_spec[1])
    out_2d = _dot_2d(
        x.reshape(b * m, k),
        w,
        out_dtype=self.out_dtype,
        w_nk=self.w_nk,
        x_spec=x_spec,
        w_spec=self.w_spec,
        mesh=self.mesh,
    )
    return out_2d.reshape(b, m, *out_2d.shape[1:]), 0


def _dot_2d(
    x: jax.Array,
    w: jax.Array,
    *,
    out_dtype: jax.typing.DTypeLike | None = None,
    w_nk: bool = False,
    x_spec: common.Spec | None = None,
    w_spec: common.Spec | None = None,
    mesh: common.Mesh | None = None,
) -> jax.Array:
  """Applies `_CanonDot` to 2D activation `x` and weight `w`."""
  return _CanonDot(
      jax.typeof(x),
      jax.typeof(w),
      out_dtype=out_dtype,
      w_nk=w_nk,
      x_spec=x_spec,
      w_spec=w_spec,
      mesh=mesh,
  )(x, w)


# ==============================================================================
# 3. Multi-chip sharding & fixed-order cross-chip reduction
# ==============================================================================


class _Plan(NamedTuple):
  k_axes: tuple[str, ...]
  w_free: dict[int, tuple[str, ...]]
  m_axes: tuple[str, ...]
  num_blocks: int
  k_dim: int


def _plan(
    mesh: common.Mesh,
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    x_spec: common.Spec,
    w_spec: common.Spec,
    w_nk: bool,
) -> _Plan:
  """Selects Mode 1/2/3 shardings for `_local_dot` from operand specs."""
  m, k = x_shape
  ndim = len(w_shape)
  k_dim = 1 if w_nk else ndim - 2
  x_spec = tuple(x_spec) + (None,) * (2 - len(x_spec))
  w_spec = tuple(w_spec) + (None,) * (ndim - len(w_spec))
  num_blocks = _k_blocks(k) or 1

  auto = _auto_axes(mesh)

  def _mesh_axes(entry: Any) -> tuple[str, ...]:
    return tuple(a for a in common.spec_axes(entry) if a in auto)

  # Mode 1 (FSDP/DP priority): keep M sharded on x's row axes first so FSDP
  # all-gathers weights instead of replicating activations across batch axes.
  m_axes = _mesh_axes(x_spec[0])
  if m % common.axes_size(mesh, m_axes):
    m_axes = ()
  used = set(m_axes)

  # Mode 3: shard K only where the weight splits K into whole canonical blocks.
  k_axes = tuple(a for a in _mesh_axes(w_spec[k_dim]) if a not in used)
  s = common.axes_size(mesh, k_axes)
  if s > 1 and (num_blocks % s or k % s):
    k_axes = ()
  used |= set(k_axes)

  # Mode 2: keep any N (and leading *L) sharding on the weight; `_local_dot`
  # pads non-lane-aligned local N slices up to `_LANES` (e.g. vocab=151936/tp).
  w_free: dict[int, tuple[str, ...]] = {}
  for d in range(ndim):
    if d == k_dim:
      continue
    axes = tuple(a for a in _mesh_axes(w_spec[d]) if a not in used)
    if w_shape[d] % common.axes_size(mesh, axes):
      axes = ()
    used |= set(axes)
    w_free[d] = axes

  return _Plan(
      k_axes=k_axes,
      w_free=w_free,
      m_axes=m_axes,
      num_blocks=num_blocks,
      k_dim=k_dim,
  )


def _shardings(
    mesh: common.Mesh, plan: _Plan, ndim: int
) -> tuple[NamedSharding, NamedSharding, NamedSharding]:
  w_entries = [
      common.spec_entry(plan.k_axes)
      if d == plan.k_dim
      else common.spec_entry(plan.w_free[d])
      for d in range(ndim)
  ]
  x_sh = NamedSharding(
      mesh,
      P(common.spec_entry(plan.m_axes), common.spec_entry(plan.k_axes)),
  )
  w_sh = NamedSharding(mesh, P(*w_entries))
  out_sh = NamedSharding(
      mesh,
      P(
          common.spec_entry(plan.m_axes),
          *(common.spec_entry(plan.w_free[d]) for d in sorted(plan.w_free)),
      ),
  )
  return x_sh, w_sh, out_sh


def _fallback_x_spec(mesh: common.Mesh, m: int) -> common.Spec:
  """Infers batch-axis sharding on M when `x_spec` is unconstrained."""
  auto = _auto_axes(mesh)
  dp_axes = tuple(
      a
      for a in mesh.axis_names
      if a in ('dp', 'fsdp', 'data') and a in auto and mesh.shape[a] > 1
  )
  if dp_axes and m % common.axes_size(mesh, dp_axes) == 0:
    return P(common.spec_entry(dp_axes), None)
  return P(None, None)


def _sharded_dot(
    x: jax.Array,
    w: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    *,
    w_nk: bool = False,
    x_spec: common.Spec | None = None,
    w_spec: common.Spec | None = None,
    mesh: common.Mesh | None = None,
) -> jax.Array:
  """Returns canonical `x @ w` (`x @ w.T` if `w_nk`) sharded across the mesh."""
  # TODO(yatlas): Switch back to `jax.experimental.custom_partitioning` once
  # OSS `libtpu` supports `PJRT_Custom_Partitioner_Extension`.
  out_dt = jnp.dtype(out_dtype)
  if mesh is None or mesh.empty:
    mesh = common.active_mesh(jax.typeof(x), jax.typeof(w))
  if mesh.empty or mesh.size == 1:
    return _local_dot(x, w, out_dt, w_nk=w_nk)

  resolved_w_spec = (
      w_spec if w_spec is not None else (sharding_utils.spec_from_val(w) or P())
  )
  resolved_x_spec = (
      x_spec if x_spec is not None else sharding_utils.spec_from_val(x)
  )
  if resolved_x_spec is None:
    resolved_x_spec = _fallback_x_spec(mesh, x.shape[0])

  plan = _plan(mesh, x.shape, w.shape, resolved_x_spec, resolved_w_spec, w_nk)
  x_sh, w_sh, out_sh = _shardings(mesh, plan, w.ndim)
  s = common.axes_size(mesh, plan.k_axes)

  def _body(xl: jax.Array, wl: jax.Array) -> jax.Array:
    local = _local_dot(
        xl,
        wl,
        out_dt,
        num_blocks=plan.num_blocks // s,
        w_nk=w_nk,
    )
    if plan.k_axes:
      local = _fixed_order_gather_sum(
          local, common.spec_entry(plan.k_axes), axis_size=s
      )
    return local

  return jax.shard_map(
      _body,
      mesh=mesh,
      in_specs=(x_sh.spec, w_sh.spec),
      out_specs=out_sh.spec,
      check_vma=False,
  )(x, w)


def _hard_round(x: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
  """Returns ``x`` rounded to ``dtype`` at an explicit rounding point."""
  dtype = jnp.dtype(dtype)
  if not jnp.issubdtype(dtype, jnp.floating):
    raise ValueError(f'hard_round needs a floating-point dtype, got {dtype}')
  if dtype.itemsize >= 4:
    return x.astype(dtype)
  if dtype != jnp.bfloat16:
    raise ValueError(
        f'hard_round supports bf16 and >= 32-bit floats, got {dtype}'
    )
  # `lax.reduce_precision(x, 8, 7)` prevents XLA from eliding bf16 rounding
  # under `--xla_allow_excess_precision=true`.
  info = jnp.finfo(dtype)
  rounded = lax.reduce_precision(
      x.astype(jnp.float32), exponent_bits=info.nexp, mantissa_bits=info.nmant
  )
  return rounded.astype(dtype)


def _rounded_add(a: jax.Array, b: jax.Array) -> jax.Array:
  """Returns ``a + b`` computed in f32 and rounded to ``a.dtype``."""
  if a.shape != b.shape or a.dtype != b.dtype:
    raise ValueError(
        f'rounded_add needs equal shapes and dtypes, got {a.shape} {a.dtype}'
        f' and {b.shape} {b.dtype}'
    )
  if a.dtype == jnp.float32:
    return a + b
  return _hard_round(a.astype(jnp.float32) + b.astype(jnp.float32), a.dtype)


def _tree_sum(parts: Sequence[jax.Array]) -> jax.Array:
  """Returns the fixed adjacent-pair binary-tree sum of ``parts``."""
  parts = list(parts)
  if not parts or len(parts) & (len(parts) - 1):
    raise ValueError(f'Need a power-of-two number of parts, got {len(parts)}.')
  return jax.tree.reduce_associative(_rounded_add, parts)


def _ordered_sum(ordered: jax.Array) -> jax.Array:
  """Returns the fixed-order sum over ``ordered``'s leading axis."""
  if ordered.ndim < 1 or ordered.shape[0] < 1:
    raise ValueError(
        f'ordered_sum needs [S, ...] partials, got {ordered.shape}'
    )
  parts = [ordered[k] for k in range(ordered.shape[0])]
  if len(parts) & (len(parts) - 1) == 0:
    return _tree_sum(parts)
  acc = parts[0]
  for p in parts[1:]:
    acc = _rounded_add(acc, p)
  return acc


def _fixed_order_gather_sum(
    partial: jax.Array,
    axis_name: str | tuple[str, ...],
    *,
    axis_size: int | None = None,
) -> jax.Array:
  """Returns the fixed-order cross-chip sum of ``partial`` over ``axis_name``."""
  # For large leading dimensions (`M >= 4096`), use scatter-reduce
  # (`all_to_all` -> local `_ordered_sum` -> `all_gather`), which is bitwise
  # identical to full `all_gather` -> `_ordered_sum` with `axis_size`x less
  # ICI traffic and HBM temporaries.
  if (
      axis_size is not None
      and axis_size > 1
      and partial.ndim >= 1
      and partial.shape[0] >= _SCATTER_MIN_ROWS
      and partial.shape[0] % axis_size == 0
  ):
    a2a = lax.all_to_all(
        partial, axis_name=axis_name, split_axis=0, concat_axis=0, tiled=True
    )
    a2a = a2a.reshape(
        axis_size, partial.shape[0] // axis_size, *partial.shape[1:]
    )
    reduced = _ordered_sum(a2a)
    return lax.all_gather(reduced, axis_name=axis_name, axis=0, tiled=True)
  gathered = lax.all_gather(partial, axis_name=axis_name, axis=0, tiled=False)
  return _ordered_sum(gathered)


# ==============================================================================
# 4. Single-chip Pallas TPU matmul kernel
# ==============================================================================


def _scoped_vmem_bytes() -> int:
  # Mosaic's default per-kernel scoped VMEM limit is capped at 32 MiB even on
  # TPUs with larger total VMEM (e.g. 128 MiB on v6e).
  if jax.default_backend() == 'tpu':
    return min(pltpu.get_tpu_info().vmem_capacity_bytes, 32 << 20)
  return 16 << 20


def _has_native_fp8() -> bool:
  return (
      jax.default_backend() == 'tpu'
      and pltpu.get_tpu_info().fp8_ops_per_second > 0
  )


def _sublane_align(dtype: jnp.dtype) -> int:
  return max(_K_BLOCK_ALIGN, 32 // max(1, dtype.itemsize))


def _k_blocks(k: int) -> int | None:
  """Largest power of two <= _MAX_K_BLOCKS splitting `k` into 16-aligned blocks."""
  if k <= 0:
    return None
  kb = _MAX_K_BLOCKS
  while kb >= 1:
    if k % kb == 0 and (k // kb) % _K_BLOCK_ALIGN == 0:
      return kb
    kb //= 2
  return None


def _n_align() -> int:
  """Minimum N-tile alignment matching the active TPU MXU column width.

  On 256x256 MXUs (e.g. TPU v6e), Mosaic lowers `jnp.dot` differently when
  `block_n` is an odd multiple of 128 vs a multiple of 256, breaking bitwise
  parity when `N` is sharded differently across meshes.
  """
  if jax.default_backend() == 'tpu':
    return max(_LANES, pltpu.get_tpu_info().mxu_column_size)
  return _LANES


def _k_steps_for_flat_k(k_block: int, num_blocks: int) -> int:
  """Smallest power-of-2 K-block group whose slab is `_LANES`-aligned."""
  if num_blocks <= 1 or (k_block * num_blocks) % _LANES != 0:
    return 1
  return _LANES // math.gcd(k_block, _LANES)


def _tree_reduce(
    parts: Sequence[jax.Array], dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Reduces `parts` in a fixed binary tree, each add in f32 rounded to `dtype`."""
  return jax.tree.reduce_associative(
      lambda a, b: (a.astype(jnp.float32) + b.astype(jnp.float32)).astype(
          dtype
      ),
      list(parts),
  )


def _block_n(
    n: int,
    k: int,
    itemsize: int = 2,
    *,
    w_nk: bool = False,
    num_blocks: int = 1,
) -> int | None:
  """Largest MXU-aligned divisor of `n` whose `[k_slab, block_n]` slab fits VMEM."""
  del w_nk
  k_block = k // max(num_blocks, 1)
  k_slab = k_block * _k_steps_for_flat_k(k_block, num_blocks)
  w_budget = _scoped_vmem_bytes() // 4
  n_align = _n_align()
  for b in _BLOCK_N_CHOICES:
    if b % n_align == 0 and n % b == 0 and b * k_slab * itemsize <= w_budget:
      return b
  return None


def _kernel(
    x_ref,
    w_ref,
    o_ref,
    *scratch_refs,
    num_grid_k: int,
    k_steps: int,
    w_nk: bool,
):
  """Streams `k_steps` K-blocks per grid step and reduces via a VMEM binary tree."""
  kb = x_ref.shape[1] // k_steps
  rhs_c = (1,) if w_nk else (0,)
  parts = []
  for i in range(k_steps):
    x_blk = x_ref[...] if k_steps == 1 else x_ref[:, i * kb : (i + 1) * kb]
    if k_steps == 1:
      w_blk = w_ref[...]
    elif w_nk:
      w_blk = w_ref[:, i * kb : (i + 1) * kb]
    else:
      w_blk = w_ref[i]
    parts.append(
        lax.dot_general(
            x_blk,
            w_blk.astype(x_ref.dtype),
            (((1,), rhs_c), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        ).astype(o_ref.dtype)
    )
  partial = _tree_reduce(parts, o_ref.dtype)

  if num_grid_k == 1:
    o_ref[...] = partial
    return

  cur_ref, *stack_refs = scratch_refs
  num_levels = len(stack_refs)
  s = pl.program_id(3)
  cur_ref[...] = partial
  for d in range(num_levels):
    mask = (1 << (d + 1)) - 1
    store_val = (1 << d) - 1

    @pl.when((s & mask) == store_val)
    def _(d=d):
      stack_refs[d][...] = cur_ref[...]

    @pl.when((s & mask) == mask)
    def _(d=d):
      cur_ref[...] = (
          stack_refs[d][...].astype(jnp.float32)
          + cur_ref[...].astype(jnp.float32)
      ).astype(o_ref.dtype)

  @pl.when(s == num_grid_k - 1)
  def _():
    o_ref[...] = cur_ref[...]


def _split_k_partials_sum(
    x: jax.Array,
    w: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    *,
    block_n: int,
    w_nk: bool = False,
    num_splits: int | None = None,
) -> jax.Array:
  """Returns the fixed binary-tree sum of `num_splits` K-block matmul partials."""
  x_flat = x.ndim == 2
  if x_flat:
    m, k_total = x.shape
    if num_splits is None:
      raise ValueError('num_splits is required when x is 2D [M, K]')
    if num_splits < 1 or (num_splits & (num_splits - 1)):
      raise ValueError(
          f'Need a power-of-two number of K blocks, got {num_splits}'
      )
    if k_total % num_splits != 0:
      raise ValueError(
          f'K={k_total} must divide evenly by num_splits={num_splits}'
      )
    k_block = k_total // num_splits
  else:
    num_splits, m, k_block = x.shape
    if num_splits < 1 or (num_splits & (num_splits - 1)):
      raise ValueError(
          f'Need a power-of-two number of K blocks, got {num_splits}'
      )
  w_flat_nk = w_nk and w.ndim == 2
  if w_nk and not w_flat_nk and w.shape[0] != num_splits:
    raise ValueError(
        f'w_nk weight leading dim must be num_splits={num_splits}, got'
        f' {w.shape[0]}'
    )
  g = 1 if w_nk else w.shape[0]
  n = (w.shape[0] if w_flat_nk else w.shape[1]) if w_nk else w.shape[3]
  if m == 0:
    return jnp.zeros((0, g * n), out_dtype)

  # Upcast FP8 losslessly to bf16 off FP8-native TPUs or when unaligned.
  align = max(_sublane_align(x.dtype), _sublane_align(w.dtype))
  if (x.dtype.itemsize == 1 or w.dtype.itemsize == 1) and (
      not _has_native_fp8() or k_block % align != 0
  ):
    x = x.astype(jnp.bfloat16)
    w = w.astype(jnp.bfloat16)
    align = max(_sublane_align(x.dtype), _sublane_align(w.dtype))
  if n % block_n or k_block % align:
    raise ValueError(
        f'N={n} must divide by block_n={block_n} and K block {k_block} by'
        f' {align}'
    )

  # Scale block_m to the active TPU's VMEM capacity (accounting for double
  # buffering of k_slab x_ref + o_ref + binary-tree scratch tiles).
  k_steps = _k_steps_for_flat_k(k_block, num_splits) if x_flat else 1
  num_grid_k = num_splits // k_steps
  k_slab = k_block * k_steps
  num_levels = (num_grid_k - 1).bit_length()
  scratch_count = (num_levels + 1) if num_grid_k > 1 else 0
  x_row_bytes = k_slab * max(x.dtype.itemsize, 2)
  o_row_bytes = (
      (scratch_count + 1) * block_n * max(jnp.dtype(out_dtype).itemsize, 2)
  )
  m_budget = _scoped_vmem_bytes() // 4
  max_bm = next(
      (
          bm
          for bm in _BLOCK_M_CHOICES
          if bm * (x_row_bytes + o_row_bytes) <= m_budget
      ),
      _BLOCK_M_CHOICES[-1],
  )
  block_m = min(max_bm, -(-m // align) * align)
  m_pad = -(-m // block_m) * block_m
  if m_pad != m:
    if x_flat:
      x = jnp.pad(x, ((0, m_pad - m), (0, 0)))
    else:
      x = jnp.pad(x, ((0, 0), (0, m_pad - m), (0, 0)))

  if w_flat_nk:
    w_spec = pl.BlockSpec((block_n, k_slab), lambda gi, j, i, s: (j, s))
  elif w_nk:
    w_spec = pl.BlockSpec(
        (None, block_n, k_block), lambda gi, j, i, s: (s, j, 0)
    )
  elif k_steps == 1:
    w_spec = pl.BlockSpec(
        (None, None, k_block, block_n), lambda gi, j, i, s: (gi, s, 0, j)
    )
  else:
    w = w.reshape(g, num_grid_k, k_steps, k_block, n)
    w_spec = pl.BlockSpec(
        (None, None, k_steps, k_block, block_n),
        lambda gi, j, i, s: (gi, s, 0, 0, j),
    )

  x_spec = (
      pl.BlockSpec((block_m, k_slab), lambda gi, j, i, s: (i, s))
      if x_flat
      else pl.BlockSpec((None, block_m, k_block), lambda gi, j, i, s: (s, i, 0))
  )

  n_blocks = n // block_n
  scratch_shapes = [
      pltpu.VMEM((block_m, block_n), jnp.dtype(out_dtype))
      for _ in range(scratch_count)
  ]
  out = pl.pallas_call(
      functools.partial(
          _kernel,
          num_grid_k=num_grid_k,
          k_steps=k_steps,
          w_nk=w_nk,
      ),
      out_shape=jax.ShapeDtypeStruct((m_pad, g * n), out_dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[x_spec, w_spec],
          out_specs=pl.BlockSpec(
              (block_m, block_n), lambda gi, j, i, _s: (i, gi * n_blocks + j)
          ),
          grid=(g, n_blocks, m_pad // block_m, num_grid_k),
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'parallel', 'parallel', 'arbitrary'),
          allow_input_fusion=(False, False),
          shape_invariant_numerics=True,
      ),
  )(x, w)
  return out[:m] if m_pad != m else out


def _local_dot(
    x: jax.Array,
    w: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    *,
    num_blocks: int | None = None,
    w_nk: bool = False,
) -> jax.Array:
  """Returns canonical per-chip `x @ w` (`x @ w.T` if `w_nk`)."""
  k_dim = 1 if w_nk else w.ndim - 2
  if (
      x.ndim != 2
      or w.ndim < 2
      or (w_nk and w.ndim != 2)
      or x.shape[1] != w.shape[k_dim]
  ):
    raise ValueError(
        'local_dot needs [M, K] @ [*L, K, N] (or [N, K] if w_nk), got'
        f' {x.shape} @ {w.shape}'
    )
  lead = () if w_nk else w.shape[:-2]
  n, k = w.shape if w_nk else w.shape[:-3:-1]
  if k == 0 or n == 0 or 0 in lead:
    return jnp.zeros((x.shape[0], *lead, n), out_dtype)
  if num_blocks is None:
    num_blocks = _k_blocks(k) or 0
  # Downcast wider weights (e.g. f32 weights with bf16 activations) before
  # tiling; the kernel casts `w` to `x.dtype` before every dot anyway, so this
  # is bit-identical while halving HBM->VMEM weight bandwidth and VMEM usage.
  if w.dtype.itemsize > x.dtype.itemsize and x.dtype.itemsize >= 2:
    w = w.astype(x.dtype)
  n_align = _n_align()
  n_pad = -(-n // n_align) * n_align
  block_n = _block_n(
      n_pad, k, max(w.dtype.itemsize, 2), w_nk=w_nk, num_blocks=num_blocks
  )
  if (
      jax.default_backend() != 'tpu'
      or num_blocks < 1
      or (num_blocks & (num_blocks - 1))
      or k % num_blocks
      or (k // num_blocks) % _K_BLOCK_ALIGN
      or block_n is None
  ):
    raise ValueError(
        f'local_dot does not admit x {x.shape} @ w {w.shape} in {num_blocks} K'
        f' blocks (backend {jax.default_backend()})'
    )
  if n_pad != n:
    pads = [(0, 0)] * w.ndim
    pads[0 if w_nk else -1] = (0, n_pad - n)
    w = jnp.pad(w, pads)

  m = x.shape[0]
  k_block = k // num_blocks
  # Avoid an HBM transpose copy of `x` (and `w` when `w_nk`) whenever K is
  # lane-aligned (streaming `k_steps` K-blocks per `_LANES`-aligned slab).
  use_flat_k = k % _LANES == 0
  x_in = (
      x if use_flat_k else jnp.swapaxes(x.reshape(m, num_blocks, k_block), 0, 1)
  )
  if w_nk:
    w_blk = (
        w
        if use_flat_k
        else jnp.swapaxes(w.reshape(n_pad, num_blocks, k_block), 0, 1)
    )
  else:
    w_blk = w.reshape(-1, num_blocks, k_block, n_pad)

  out = _split_k_partials_sum(
      x_in,
      w_blk,
      jnp.dtype(out_dtype),
      block_n=block_n,
      w_nk=w_nk,
      num_splits=num_blocks,
  )
  out = out.reshape(m, *lead, n_pad)
  return out[..., :n] if n_pad != n else out
