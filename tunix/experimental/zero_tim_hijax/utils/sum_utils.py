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
"""A fixed-order sum over arbitrary axes (e.g. RMSNorm's, log-softmax's).

Root cause (R5, per-program reduction trees): XLA picks a reduction's
summation order per fusion, so the same ``jnp.sum`` rounds differently in two
programs (the sampler's decode step and the trainer's prefill, a chunked and
an unchunked scoring pass, or an 8-row and a 256-row batch).

Invariance contract: ``fixed_order_sum`` returns, for each unreduced slice, bits
that depend only on that slice's values and the static widths of the summed
axes -- never on the unreduced batch shape, the surrounding program, or the
fusion XLA picks. It spells the order out as an O(log n) pairwise tree of
slice-adds (``tree_sum``), peeling odd trailing elements into a carry at each
halving step. XLA does not reassociate floating-point adds, so the written order
is the executed one.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import sharding_utils


def tree_sum(x: jax.Array, axis: int = -1) -> jax.Array:
  """Returns the canonical sum of ``x`` along ``axis``, keeping ``axis`` with size 1.

  Args:
    x: The array to sum.
    axis: The axis to sum; it is kept with size 1.

  Returns:
    The sum, with ``axis`` of size 1.
  """
  n = x.shape[axis]
  if n == 0:
    raise ValueError("tree_sum requires a non-empty axis")
  # O(log n) pairwise tree of slice-adds: while `n > 1`, peel odd trailing
  # elements into `carry`, halve by adding second half to first, then add
  # `carry`. XLA does not reassociate floating-point adds.
  carry: jax.Array | None = None
  while n > 1:
    if n % 2:
      odd = jax.lax.slice_in_dim(x, n - 1, n, axis=axis)
      carry = odd if carry is None else carry + odd
    n //= 2
    x = jax.lax.slice_in_dim(x, 0, n, axis=axis) + jax.lax.slice_in_dim(
        x, n, 2 * n, axis=axis
    )
  return x if carry is None else x + carry


MAX_SUM_BLOCKS = 16
_PALLAS_TILE_F = 128
_PALLAS_STREAM_TILE = 2048


def _scoped_vmem_bytes() -> int:
  # Cap at 16 MiB to stay within Mosaic's default scoped VMEM limit on
  # TPU v4/v5e/v5p without setting `vmem_limit_bytes` explicitly.
  if jax.default_backend() == "tpu":
    return min(pltpu.get_tpu_info().vmem_capacity_bytes, 16 << 20)
  return 16 << 20


def _sum_blocks(n: int) -> int:
  """Largest power of two <= MAX_SUM_BLOCKS dividing `n` with `n // b >= 128`."""
  b = MAX_SUM_BLOCKS
  while b > 1:
    if n % b == 0 and n // b >= _PALLAS_TILE_F:
      return b
    b //= 2
  return 1


def _can_use_pallas_sum(x: jax.Array | jax.ShapeDtypeStruct, axis: int) -> bool:
  """Whether the `f32` last-axis reduction runs via Pallas on TPU."""
  return (
      jax.default_backend() == "tpu"
      and x.dtype == jnp.float32
      and axis == x.ndim - 1
      and x.shape[axis] >= _PALLAS_TILE_F
  )


def _sum_subtiles(x_ref: Any, base: int, n_sub: int) -> jax.Array:
  """Sums ``n_sub`` consecutive 128-lane subtiles starting at ``base``."""
  acc = jnp.sum(x_ref[:, base : base + _PALLAS_TILE_F], axis=-1)
  for q in range(1, n_sub):
    acc = acc + jnp.sum(
        x_ref[
            :,
            base + q * _PALLAS_TILE_F : base + (q + 1) * _PALLAS_TILE_F,
        ],
        axis=-1,
    )
  return acc


def _pallas_reduce_2d_f32(x_2d: jax.Array, num_blocks: int) -> jax.Array:
  """Returns the canonical row-wise sum of a 2D ``float32`` array."""
  m, n = x_2d.shape
  if m == 0:
    return jnp.zeros((0,), dtype=jnp.float32)
  block_len = n // num_blocks
  m_budget = _scoped_vmem_bytes() // 4
  max_tile = min(_PALLAS_STREAM_TILE, m_budget // (_PALLAS_TILE_F * 4))
  max_tile = max(_PALLAS_TILE_F, (max_tile // _PALLAS_TILE_F) * _PALLAS_TILE_F)

  # Fast single-pass path: all `num_blocks` fit in VMEM with no padding, and
  # `block_len <= max_tile` so the per-block reduction order matches the
  # streaming path regardless of whether `num_blocks` is 1 (sharded) or `b`.
  if (
      block_len % _PALLAS_TILE_F == 0
      and block_len <= max_tile
      and n * _PALLAS_TILE_F * 4 <= m_budget
  ):
    n_sub = block_len // _PALLAS_TILE_F
    block_m = 256 if m >= 256 and n * 256 * 4 <= m_budget else _PALLAS_TILE_F
    m_pad = -(-m // block_m) * block_m
    if m_pad != m:
      x_2d = jnp.pad(x_2d, ((0, m_pad - m), (0, 0)))

    def _kern_fast(x_ref, o_ref):
      parts = [
          _sum_subtiles(x_ref, bi * block_len, n_sub)
          for bi in range(num_blocks)
      ]
      o_ref[...] = jax.tree.reduce_associative(lambda a, b: a + b, parts)

    out = pl.pallas_call(
        _kern_fast,
        out_shape=jax.ShapeDtypeStruct((m_pad,), jnp.float32),
        grid=(m_pad // block_m,),
        in_specs=[pl.BlockSpec((block_m, n), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((block_m,), lambda i: (i,)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            allow_input_fusion=(False,),
            shape_invariant_numerics=True,
        ),
    )(x_2d)
    return out[:m] if m_pad != m else out

  # General streaming + zero-padded path: reshape `[M, num_blocks, block_len]`
  # -> `[M * num_blocks, pad_len]`, stream in fixed `tile_l` chunks, then tree-
  # reduce the `num_blocks` partials.
  x_blk = x_2d.reshape(m * num_blocks, block_len)
  tile_l = (
      max_tile
      if block_len > max_tile
      else -(-block_len // _PALLAS_TILE_F) * _PALLAS_TILE_F
  )
  n_tiles = -(-block_len // tile_l)
  pad_len = n_tiles * tile_l
  mb = m * num_blocks
  # TODO: Follow-up perf optimizations: (1) use a 2D sublane-aligned output
  # (`block_m = 8`) for small decode M to avoid 128x row padding, and (2) mask
  # trailing partial tiles in-kernel (or via `pl.BoundedSlice`) to avoid the
  # full HBM `jnp.pad` copy when `block_len % tile_l != 0`.
  block_m = 256 if mb >= 256 and tile_l * 256 * 4 <= m_budget else _PALLAS_TILE_F
  mb_pad = -(-mb // block_m) * block_m
  if mb_pad != mb or pad_len != block_len:
    x_blk = jnp.pad(x_blk, ((0, mb_pad - mb), (0, pad_len - block_len)))
  n_sub = tile_l // _PALLAS_TILE_F

  if n_tiles == 1:
    def _kern_1(x_ref, o_ref):
      o_ref[...] = _sum_subtiles(x_ref, 0, n_sub)

    out_blk = pl.pallas_call(
        _kern_1,
        out_shape=jax.ShapeDtypeStruct((mb_pad,), jnp.float32),
        grid=(mb_pad // block_m,),
        in_specs=[pl.BlockSpec((block_m, tile_l), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((block_m,), lambda i: (i,)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            allow_input_fusion=(False,),
            shape_invariant_numerics=True,
        ),
    )(x_blk)
  else:
    def _kern_stream(x_ref, o_ref, acc_ref):
      k = pl.program_id(1)
      @pl.when(k == 0)
      def _init():
        acc_ref[...] = jnp.zeros((block_m,), jnp.float32)

      acc_ref[...] = acc_ref[...] + _sum_subtiles(x_ref, 0, n_sub)

      @pl.when(k == n_tiles - 1)
      def _store():
        o_ref[...] = acc_ref[...]

    out_blk = pl.pallas_call(
        _kern_stream,
        out_shape=jax.ShapeDtypeStruct((mb_pad,), jnp.float32),
        grid=(mb_pad // block_m, n_tiles),
        in_specs=[pl.BlockSpec((block_m, tile_l), lambda i, k: (i, k))],
        out_specs=pl.BlockSpec((block_m,), lambda i, k: (i,)),
        scratch_shapes=[pltpu.VMEM((block_m,), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            allow_input_fusion=(False,),
            shape_invariant_numerics=True,
        ),
    )(x_blk)

  out_blk = (out_blk[:mb] if mb_pad != mb else out_blk).reshape(m, num_blocks)
  if num_blocks == 1:
    return out_blk[:, 0]
  parts = [out_blk[:, bi] for bi in range(num_blocks)]
  return jax.tree.reduce_associative(lambda a, b: a + b, parts)


def _pallas_last_axis_sum_f32(x: jax.Array, num_blocks: int) -> jax.Array:
  lead_shape = x.shape[:-1]
  m = math.prod(lead_shape) if lead_shape else 1
  return _pallas_reduce_2d_f32(x.reshape(m, x.shape[-1]), num_blocks).reshape(
      lead_shape
  )


def _block_tree_sum_unsharded(x: jax.Array, axis: int) -> jax.Array:
  """Returns the canonical sum of ``x`` along ``axis`` on a single device."""
  n = x.shape[axis]
  b = _sum_blocks(n)
  if _can_use_pallas_sum(x, axis):
    return _pallas_last_axis_sum_f32(x, b)
  if b > 1:
    x = x.reshape(*x.shape[:axis], b, n // b, *x.shape[axis + 1 :])
    x = jnp.squeeze(tree_sum(x, axis=axis + 1), axis=axis + 1)
  return jnp.squeeze(tree_sum(x, axis=axis), axis=axis)


def _fixed_order_sum_impl(
    ax: int,
    mesh: common.Mesh | None,
    in_spec: P | None,
    r_axes: tuple[str, ...],
    x: jax.Array,
) -> jax.Array:
  # Prevent XLA's HLO FloatNormalization from eliding upstream bf16 casts
  # differently across sharding/Pallas boundaries when the process-wide
  # `--xla_allow_excess_precision=false` flag is not set.
  x = jax.lax.optimization_barrier(x)
  if mesh is not None and in_spec is not None:
    n = x.shape[ax]
    b = _sum_blocks(n)
    s = common.axes_size(mesh, r_axes)
    use_pallas = _can_use_pallas_sum(x, ax)
    out_spec = P(*(e for i, e in enumerate(in_spec) if i != ax))

    def _body(xl: jax.Array) -> jax.Array:
      if s > 1:
        local_b = b // s
        xl = xl.reshape(*xl.shape[:ax], local_b, n // b, *xl.shape[ax + 1 :])
        if use_pallas:
          part = _pallas_last_axis_sum_f32(xl, num_blocks=1)
        else:
          part = jnp.squeeze(tree_sum(xl, axis=ax + 1), axis=ax + 1)
        gathered = jax.lax.all_gather(
            part, axis_name=common.spec_entry(r_axes), axis=ax, tiled=True
        )
        if use_pallas:
          parts = [
              jnp.squeeze(
                  jax.lax.slice_in_dim(gathered, i, i + 1, axis=ax), axis=ax
              )
              for i in range(b)
          ]
          return jax.tree.reduce_associative(lambda a, c: a + c, parts)
        return jnp.squeeze(tree_sum(gathered, axis=ax), axis=ax)
      return _block_tree_sum_unsharded(xl, axis=ax)

    return jax.shard_map(
        _body,
        mesh=mesh,
        in_specs=in_spec,
        out_specs=out_spec,
        check_vma=False,
    )(x)

  return _block_tree_sum_unsharded(x, axis=ax)


def _resolve_sharded_plan(
    x: jax.Array | jax.ShapeDtypeStruct,
    ax: int,
    mesh: common.Mesh,
    x_spec: common.Spec | None,
) -> tuple[P | None, tuple[str, ...]]:
  """Returns `(in_spec, r_axes)` for `shard_map` when reducing a single axis."""
  spec = (
      sharding_utils.spec_from_val(x)
      if x_spec is None
      else sharding_utils.normalize_spec(x_spec, x.ndim)
  )

  auto_axes = {
      name
      for name, axis_type in zip(mesh.axis_names, mesh.axis_types)
      if axis_type == jax.sharding.AxisType.Auto
  }

  def _mesh_axes(entry):
    return tuple(a for a in common.spec_axes(entry) if a in auto_axes)

  b = _sum_blocks(x.shape[ax])
  r_axes = _mesh_axes(spec[ax]) if spec is not None else ()
  s = common.axes_size(mesh, r_axes)
  if s <= 1 or b % s != 0 or x.shape[ax] % s != 0:
    r_axes = ()

  # Only enter shard_map if the reduced axis is sharded OR we'll launch Pallas
  # (Mosaic kernels require shard_map on multi-device meshes).
  if not r_axes and not _can_use_pallas_sum(x, ax):
    return None, ()

  spec_used = (
      {a for e in spec for a in _mesh_axes(e)} if spec is not None else set()
  )
  used = set(r_axes)
  entries = []
  for d in range(x.ndim):
    if d == ax:
      entries.append(common.spec_entry(r_axes))
    else:
      d_axes = (
          tuple(a for a in _mesh_axes(spec[d]) if a not in used)
          if spec is not None
          else ()
      )
      # Infer batch-dim FSDP/DP sharding when spec is unconstrained in Auto mode.
      if not d_axes and d == 0 and x.ndim >= 2:
        dp_axes = tuple(
            a
            for a in mesh.axis_names
            if a in ("dp", "fsdp", "data")
            and a in auto_axes
            and mesh.shape[a] > 1
            and a not in used
            and a not in spec_used
        )

        if dp_axes and x.shape[0] % common.axes_size(mesh, dp_axes) == 0:
          d_axes = dp_axes
      if x.shape[d] % common.axes_size(mesh, d_axes):
        d_axes = ()
      used |= set(d_axes)
      entries.append(common.spec_entry(d_axes))
  return P(*entries), r_axes


def fixed_order_sum(
    x: jax.Array,
    axes: Sequence[int] | None = None,
    *,
    x_spec: common.Spec | None = None,
    mesh: common.Mesh | None = None,
) -> jax.Array:
  """Returns the canonical sum of ``x`` over ``axes``.

  When a reduced axis is sharded across a mesh axis whose size ``s`` divides
  ``_sum_blocks(N)`` (up to ``MAX_SUM_BLOCKS = 16``), each shard reduces its
  local blocks and all-gathers only the block partials via ``shard_map``. If
  ``s`` does not divide ``_sum_blocks(N)`` (e.g., ``TP > MAX_SUM_BLOCKS``),
  the reduced axis falls back to replication via ``with_sharding_constraint``.

  Args:
    x: The array to sum.
    axes: Axes to sum over; defaults to the last axis ``(x.ndim - 1,)``.
    x_spec: Optional PartitionSpec for ``x`` (propagated by the interpreter).
    mesh: Optional mesh to shard the reduction over.

  Returns:
    The sum over ``axes``, in ``x``'s dtype.
  """
  if axes is None:
    if x.ndim < 1:
      raise ValueError("fixed_order_sum requires rank >= 1 when axes is None")
    norm_axes = (x.ndim - 1,)
  else:
    norm_axes = common.normalize_axes(axes, x.ndim)

  if not norm_axes:
    return x

  axes_set = set(norm_axes)
  if any(x.shape[a] == 0 for a in norm_axes):
    out_shape = tuple(d for i, d in enumerate(x.shape) if i not in axes_set)
    return jnp.zeros(out_shape, dtype=x.dtype)

  if mesh is None or mesh.empty:
    mesh = common.active_mesh(jax.typeof(x))
  # Reduce one axis at a time in reverse order so multi-axis reductions share
  # the exact same single-axis Pallas / sharded reduction path.
  if len(norm_axes) > 1:
    cur_spec = (
        sharding_utils.spec_from_val(x)
        if x_spec is None
        else sharding_utils.normalize_spec(x_spec, x.ndim)
    )
    for ax in reversed(norm_axes):
      x = fixed_order_sum(x, axes=(ax,), x_spec=cur_spec, mesh=mesh)
      if cur_spec is not None:
        cur_spec = cur_spec[:ax] + cur_spec[ax + 1 :]
    return x

  # When a reduced axis is sharded across a mesh axis dividing `_sum_blocks(N)`,
  # each chip reduces its local blocks and all-gathers only the tiny block
  # partials via `shard_map` (bitwise identical across sharding degrees). On
  # TPU, `f32` last-axis sums run in a streaming Pallas kernel.
  (ax,) = norm_axes
  auto_size = math.prod(
      size
      for size, axis_type in zip(mesh.axis_sizes, mesh.axis_types)
      if axis_type == jax.sharding.AxisType.Auto
  )

  if not mesh.empty and auto_size > 1:
    in_spec, r_axes = _resolve_sharded_plan(x, ax, mesh, x_spec)
    if in_spec is not None:
      return _fixed_order_sum_impl(ax, mesh, in_spec, r_axes, x)
    spec = P(
        *(None if d == ax else P.UNCONSTRAINED for d in range(x.ndim))
    )
    x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, spec))

  return _fixed_order_sum_impl(ax, mesh, None, (), x)
