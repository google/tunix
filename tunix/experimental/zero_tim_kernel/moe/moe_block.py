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
"""The MoE block: router -> dispatch -> expert FFN -> combine (+ custom VJP).

`moe_block(x_mid, h2, params, top_k=...)` is the second half of a MoE decoder
layer (the first half is `decoder_layer_attn_prefill` / `_decode`). The
forward runs the Pallas kernels of this package; the backward runs `moe_bwd`
(`expert_bwd` Pallas kernel + router/combine VJP; gradients are outside
the bitwise contract).

Under a mesh (any axes) the block runs expert-parallel over **all** devices:
the rows are split over the devices, every device routes its rows and lays
them out grouped by global expert (`dispatch.send_layout`), the groups travel
to the expert's owner in one exchange (`dispatch.exchange_rows`), the owner
runs the expert kernel on the received `(local expert, source)` segments and
the kernel sends every output tile straight back to the device that sent its
rows (`expert_ffn.expert_ffn_back`), and each device combines its own rows.
Every step but the kernels is data movement, so the bits equal the
single-device call (`EP=1 == EP=n`). The expert weights are expected sharded
over the same axes (`P(all_axes, None, None)`); the router weight replicated.
"""

from __future__ import annotations

import functools
import math
import os

import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_kernel import mesh as mesh_lib
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel.moe import combine as combine_lib
from tunix.experimental.zero_tim_kernel.moe import dispatch
from tunix.experimental.zero_tim_kernel.moe import expert_ffn
from tunix.experimental.zero_tim_kernel.moe import moe_bwd
from tunix.experimental.zero_tim_kernel.moe import moe_decode
from tunix.experimental.zero_tim_kernel.moe import moe_params
from tunix.experimental.zero_tim_kernel.moe import router


def auto_tm(expected_rows: int) -> int:
  """Expert row tile for an expected per-expert row count.

  The smallest power of two in `[ALIGN, TM]` that covers the expectation:
  decode steps (a few rows per expert) stop paying full 256-row tiles of
  stale rows on the MXU, prefill / training keep the wide tile. Schedule
  only: every tile size gives the same bits.
  """
  tm = dispatch.ALIGN
  while tm < expected_rows and tm < expert_ffn.TM:
    tm *= 2
  return tm


def _route(h, params, top_k, layer, routing, interpret):
  """`(idx, w)` of the rows: the given routing, or `route_rows` on `h`."""
  if routing is not None:
    idx, w = routing
    return idx, w
  return router.route_rows(
      h, params.router_weight(layer), top_k, interpret=interpret
  )


def _forward_local(
    x_mid2: jax.Array,
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
    tm: int | None,
    interpret: bool,
    row_mask: jax.Array | None = None,
    save: bool = False,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
):
  """One device, all experts local: `[N, D]` rows -> `[N, D]` bf16.

  With `save`, also returns the backward's residuals `(idx, w, xs, ys,
  layout)` (routing, the rows in the expert layout, the expert outputs and
  the layout's index arrays).
  """
  n, _ = map(int, x_mid2.shape)
  e = params.num_experts
  if params.num_local_experts != e:
    raise ValueError('without a mesh every expert must be local')
  if tm is None:
    tm = auto_tm(n * top_k // e)
  if DECODE_FAST and not save and n <= moe_decode.DECODE_MAX_ROWS:
    return moe_decode.forward_decode_local(
        x_mid2,
        h2_2,
        params,
        top_k=top_k,
        tm=tm,
        interpret=interpret,
        row_mask=row_mask,
        layer=layer,
        routing=routing,
    )
  h = dispatch.mask_h(h2_2, row_mask)
  idx, w = _route(h, params, top_k, layer, routing, interpret)
  idx = dispatch.mask_routing(idx, row_mask, e)
  w = dispatch.mask_weights(w, row_mask)
  layout = dispatch.send_layout(idx.reshape(-1), n, top_k, e)
  seg_start, seg_len = dispatch.local_segments(layout)
  xs = dispatch.send_rows(h, layout)
  ys = expert_ffn.expert_ffn(
      xs,
      seg_start,
      seg_len,
      params.w_gate,
      params.w_up,
      params.w_down,
      tm=tm,
      interpret=interpret,
      layer=layer,
  )
  y_slots = dispatch.gather_slots(ys, layout, n, top_k)
  out = combine_lib.combine(x_mid2, y_slots, w, interpret=interpret)
  if save:
    return out, (idx, w, xs, ys, layout)
  return out


def _forward_ep(
    x_mid2,
    h2_2,
    params: moe_params.MoeParams,
    *,
    top_k,
    tm,
    interpret,
    axes,
    n_dev,
    row_mask: jax.Array | None = None,
    save: bool = False,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
):
  """One device of an EP group: its rows in, its rows out (inside shard_map).

  With `save`, also returns the backward's residuals `(idx, w, all_sizes,
  back, layout)`: routing, the exchange sizes, the expert outputs back in
  this sender's layout and the layout's index arrays (the received rows are
  re-dispatched by the backward: one exchange, and XLA shares it with the
  forward when both are in one module).
  """
  n, _ = map(int, x_mid2.shape)
  e = params.num_experts
  e_loc = params.num_local_experts
  if e_loc * n_dev != e:
    raise ValueError(f'{e} experts over {n_dev} devices: {e_loc} local experts')
  me = lax.axis_index(axes)
  if tm is None:
    tm = auto_tm(n * n_dev * top_k // e)  # rows one expert gets, all sources
  h = dispatch.mask_h(h2_2, row_mask)
  idx, w = _route(h, params, top_k, layer, routing, interpret)
  idx = dispatch.mask_routing(idx, row_mask, e)
  w = dispatch.mask_weights(w, row_mask)
  layout = dispatch.send_layout(idx.reshape(-1), n, top_k, e)
  all_sizes = lax.all_gather(layout.sizes, axes, tiled=False)  # [n_dev, E]
  send_max = dispatch.send_capacity(n, top_k, e)
  recv_max = dispatch.recv_capacity(n, top_k, e_loc, n_dev)
  plan = dispatch.ep_plan(all_sizes, me, n_dev, e_loc, recv_max)
  recv = dispatch.dispatch(
      dispatch.send_rows(h, layout),
      plan,
      me,
      recv_max,
      axes,
      interpret=interpret,
  )
  back = expert_ffn.expert_ffn_back(
      recv,
      plan,
      me,
      send_max,
      axes,
      params.w_gate,
      params.w_up,
      params.w_down,
      tm=tm,
      interpret=interpret,
      layer=layer,
  )
  y_slots = dispatch.gather_slots(back, layout, n, top_k)
  out = combine_lib.combine(x_mid2, y_slots, w, interpret=interpret)
  out = dispatch.nan_on_overflow(plan, out)
  if save:
    return out, (idx, w, all_sizes, back, layout)
  return out


# Decode-sized steps: replicate the rows instead of exchanging them. Below this
# many routed entries (`N_total * K`) per step the one-hot `psum_scatter` of
# `[K, N_total, D]` bf16 (32 MiB at D=2048) is cheaper than the sizes
# all-gather plus the row exchange and its return (schedule knob, bits unchanged).
REPLICATE_MAX_ENTRIES: int = 8192


def _decode_fast_default() -> bool:
  val = os.environ.get('ZEROTIM_MOE_DECODE_FAST')
  if val is None:
    return True
  if val == '0':
    return False
  if val == '1':
    return True
  raise ValueError(f"ZEROTIM_MOE_DECODE_FAST must be '0' or '1', got {val!r}")


# Zero-sort in-VMEM gather + compact local-expert output (`moe_decode`) on
# decode-sized steps (`n_all <= DECODE_MAX_ROWS`). `ZEROTIM_MOE_DECODE_FAST=0`
# falls back to the `send_layout` + `send_rows` replicated path for A/B runs.
DECODE_FAST: bool = _decode_fast_default()

# Keep the forward's routing, layout and expert outputs as custom-VJP
# residuals instead of recomputing them in the backward. Off by default: in
# the trainer the layer runs under `jax.checkpoint`, so the forward is
# recomputed next to the backward in one XLA module and XLA shares the
# recomputation (CSE); carrying the residuals instead measured ~20% slower
# (`moe_bench_tpu_test`). On only pays when the backward is compiled
# apart from the forward (`jax.vjp` closures).
SAVE_RESIDUALS: bool = False


def _forward_rep(
    x_mid2,
    h2_2,
    params: moe_params.MoeParams,
    *,
    top_k,
    tm,
    interpret,
    axes,
    n_dev,
    row_mask: jax.Array | None = None,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
):
  """Small steps: every device routes all rows, runs its experts, one psum.

  Each slot of each row is produced by exactly one device; the other devices
  contribute exact zeros, so the `psum_scatter` is bit-exact in any reduction
  order and the result equals the single-device call.
  """
  n, _ = map(int, x_mid2.shape)
  e = params.num_experts
  e_loc = params.num_local_experts
  if e_loc * n_dev != e:
    raise ValueError(f'{e} experts over {n_dev} devices: {e_loc} local experts')
  me = lax.axis_index(axes)
  n_all = n * n_dev
  if tm is None:
    tm = auto_tm(n_all * top_k // e)  # all rows of one expert, one segment
  if DECODE_FAST and n_all <= moe_decode.DECODE_MAX_ROWS:
    return moe_decode.forward_decode_rep(
        x_mid2,
        h2_2,
        params,
        top_k=top_k,
        tm=tm,
        interpret=interpret,
        axes=axes,
        n_dev=n_dev,
        row_mask=row_mask,
        layer=layer,
        routing=routing,
    )
  h_all, idx, w = moe_decode.gather_rep_inputs(
      h2_2,
      params,
      top_k=top_k,
      interpret=interpret,
      axes=axes,
      me=me,
      row_mask=row_mask,
      layer=layer,
      routing=routing,
  )
  layout = dispatch.send_layout(idx.reshape(-1), n_all, top_k, e)
  # My experts' groups: `e_loc` consecutive rows of the per-expert layout.
  seg_start = lax.dynamic_slice_in_dim(layout.offs, me * e_loc, e_loc)[:, None]
  seg_len = lax.dynamic_slice_in_dim(layout.padded, me * e_loc, e_loc)[:, None]
  ys = expert_ffn.expert_ffn(
      dispatch.send_rows(h_all, layout),
      seg_start,
      seg_len,
      params.w_gate,
      params.w_up,
      params.w_down,
      tm=tm,
      interpret=interpret,
      layer=layer,
  )
  y_slots = dispatch.gather_slots(ys, layout, n_all, top_k)  # [K, n_all, D]
  mine = (idx // e_loc == me).T[:, :, None]  # [K, n_all, 1]
  # `-0.0` is the two-sided additive identity (`x + -0.0 == x` for every bit
  # pattern, `-0.0` included), so the reduction returns the owner's slot
  # bit for bit.
  y_part = jnp.where(mine, y_slots, jnp.full((), -0.0, y_slots.dtype))
  y_mine = lax.psum_scatter(y_part, axes, scatter_dimension=1, tiled=True)
  return combine_lib.combine(x_mid2, y_mine, w, interpret=interpret)


def _pspec(axes, stacked: bool = False):
  if stacked:  # a leading layer axis
    return moe_params.MoeParams(
        P(None, None, None),
        P(None, axes, None, None),
        P(None, axes, None, None),
        P(None, axes, None, None),
    )
  return moe_params.MoeParams(
      P(None, None),
      P(axes, None, None),
      P(axes, None, None),
      P(axes, None, None),
  )


def _layout_spec(axes):
  return dispatch.SendLayout(*([P(axes)] * 5))


def _flat_inputs(x_mid, h2, row_mask, routing, top_k):
  """Checks the block's inputs and flattens `[B, T, ...]` to rows.

  Args:
    x_mid: `[B, T, D]` f32 residual.
    h2: `[B, T, D]` bf16 post-norm rows.
    row_mask: `[B, T]` bool live rows, or None.
    routing: `(idx [B, T, K] int32, w [B, T, K] f32)`, or None.
    top_k: `K`.

  Returns:
    `(x_mid [N, D], h2 [N, D], row_mask [N] or None, routing ([N, K], [N, K])
    or None)`.
  """
  b, t, d = map(int, x_mid.shape)
  if tuple(h2.shape) != (b, t, d):
    raise ValueError(f'h2 must match x_mid shape {(b, t, d)}, got {h2.shape}')
  n = b * t
  if row_mask is not None:
    if tuple(row_mask.shape) != (b, t) or row_mask.dtype != jnp.bool_:
      raise ValueError(
          f'row_mask must be [{b}, {t}] bool, got {row_mask.shape}'
          f' {row_mask.dtype}'
      )
    row_mask = row_mask.reshape(n)
  if routing is not None:
    idx_r, w_r = routing
    if tuple(idx_r.shape) != (b, t, top_k) or tuple(w_r.shape) != (b, t, top_k):
      raise ValueError(
          f'routing must be two [{b}, {t}, {top_k}] arrays, got'
          f' {idx_r.shape} {w_r.shape}'
      )
    if idx_r.dtype != jnp.int32 or w_r.dtype != jnp.float32:
      raise ValueError(
          f'routing must be (int32, float32), got {idx_r.dtype} {w_r.dtype}'
      )
    routing = (idx_r.reshape(n, top_k), w_r.reshape(n, top_k))
  return x_mid.reshape(n, d), h2.reshape(n, d), row_mask, routing


def _pad_rows(x2, h2_2, row_mask, routing, pad: int, n_experts: int):
  """Appends `pad` rows: they route like real rows, or idle when pre-routed."""
  x2 = jnp.pad(x2, ((0, pad), (0, 0)))
  h2_2 = jnp.pad(h2_2, ((0, pad), (0, 0)))
  if row_mask is not None:
    row_mask = jnp.pad(row_mask, (0, pad))
  if routing is not None:  # padding rows: idle (expert id E, never sent)
    routing = (
        jnp.pad(routing[0], ((0, pad), (0, 0)), constant_values=n_experts),
        jnp.pad(routing[1], ((0, pad), (0, 0))),
    )
  return x2, h2_2, row_mask, routing


def _ep_axes(mesh) -> tuple[str, ...]:
  """Active non-trivial mesh axes for full-mesh EP (falls back to all axes)."""
  axes = tuple(a for a in mesh.axis_names if int(mesh.shape[a]) > 1)
  return axes if axes else tuple(mesh.axis_names)


def _forward_mesh(
    mesh,
    x2,
    h2_2,
    params: moe_params.MoeParams,
    *,
    top_k,
    tm,
    interpret,
    row_mask,
    save: bool,
    layer,
    routing,
):
  """`(out [N, D], saved)` expert-parallel over all devices of `mesh`."""
  n = int(x2.shape[0])
  axes = _ep_axes(mesh)
  n_dev = int(math.prod(int(mesh.shape[a]) for a in axes))
  n_pad = model_contracts.round_up(n, n_dev)
  if n_pad != n:  # the padding rows are dropped below
    x2, h2_2, row_mask, routing = _pad_rows(
        x2, h2_2, row_mask, routing, n_pad - n, params.num_experts
    )
  rows = P(axes, None)
  replicate = n_pad * top_k <= REPLICATE_MAX_ENTRIES
  save = save and not replicate  # the small-step path recomputes in backward
  if replicate:
    fwd = _forward_rep
    out_specs = rows
  else:
    fwd = functools.partial(_forward_ep, save=save)
    # (idx, w, all_sizes, back, layout): rows, rows, replicated, rows, and
    # the layout's per-device 1-D index arrays.
    saved_spec = (rows, rows, P(None, None), rows, _layout_spec(axes))
    out_specs = (rows, saved_spec) if save else rows
  lsel = None if layer is None else jnp.asarray(layer, jnp.int32).reshape(())
  res = jax.shard_map(
      lambda a, hh, pp, m, ls, rt: fwd(
          a,
          hh,
          pp,
          top_k=top_k,
          tm=tm,
          interpret=interpret,
          axes=axes,
          n_dev=n_dev,
          row_mask=m,
          layer=ls,
          routing=rt,
      ),
      mesh=mesh,
      in_specs=(
          rows,
          rows,
          _pspec(axes, params.stacked),
          None if row_mask is None else P(axes),
          None if lsel is None else P(),
          None if routing is None else (rows, rows),
      ),
      out_specs=out_specs,
      axis_names=set(mesh.axis_names),
      check_vma=False,
  )(x2, h2_2, params, row_mask, lsel, routing)
  out, saved = res if save else (res, None)
  return out[:n], saved


def _forward(
    x_mid,
    h2,
    params: moe_params.MoeParams,
    *,
    top_k,
    tm,
    interpret,
    row_mask: jax.Array | None = None,
    save: bool = False,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
):
  """`(out, saved)` with `saved=None` when nothing is saved for the backward.

  `layer`: int32 scalar selecting one layer of stacked `[L, ...]` weights
  (forward only; the kernels index the layer, see `expert_ffn`).
  `routing`: optional `(idx [B, T, K] int32, w [B, T, K] f32)` from the
  attention half's fused router (`Geom.router`); the block then skips its own
  `route_rows` (same bits either way).
  """
  if layer is not None and save:
    raise ValueError('layer selection is forward-only (no residuals)')
  b, t, d = map(int, x_mid.shape)
  x2, h2_2, row_mask, routing = _flat_inputs(
      x_mid, h2, row_mask, routing, top_k
  )
  mesh = mesh_lib.active_mesh()
  if mesh is None:
    res = _forward_local(
        x2,
        h2_2,
        params,
        top_k=top_k,
        tm=tm,
        interpret=interpret,
        row_mask=row_mask,
        save=save,
        layer=layer,
        routing=routing,
    )
    out, saved = res if save else (res, None)
    return out.reshape(b, t, d), saved
  out, saved = _forward_mesh(
      mesh,
      x2,
      h2_2,
      params,
      top_k=top_k,
      tm=tm,
      interpret=interpret,
      row_mask=row_mask,
      save=save,
      layer=layer,
      routing=routing,
  )
  return out.reshape(b, t, d), saved


def _backward(
    h2, params, saved, ct, *, x_mid_dtype, top_k, interpret, row_mask=None
):
  """`(d_x_mid, d_h2, d_params)`; expert-parallel under a mesh.

  With `saved` residuals from the forward the routing, the dispatch exchange
  and the expert forward are not recomputed.
  """
  b, t, d = map(int, h2.shape)
  n = b * t
  h2_2, ct2 = h2.reshape(n, d), ct.reshape(n, d)
  if row_mask is not None:
    row_mask = row_mask.reshape(n)
  mesh = mesh_lib.active_mesh()
  if mesh is None:
    if saved is None:
      d_xm, d_h, d_p = moe_bwd.moe_bwd_local(
          ct2,
          h2_2,
          params,
          top_k=top_k,
          interpret=interpret,
          row_mask=row_mask,
      )
    else:
      d_xm, d_h, d_p = moe_bwd.moe_bwd_local_saved(
          ct2, h2_2, params, saved, top_k=top_k, interpret=interpret
      )
    return (
        d_xm.astype(x_mid_dtype).reshape(b, t, d),
        d_h.reshape(b, t, d),
        d_p,
    )
  axes = _ep_axes(mesh)
  n_dev = int(math.prod(int(mesh.shape[a]) for a in axes))
  n_pad = model_contracts.round_up(n, n_dev)
  if n_pad != n:
    pad = ((0, n_pad - n), (0, 0))
    h2_2, ct2 = jnp.pad(h2_2, pad), jnp.pad(ct2, pad)
    if row_mask is not None:
      row_mask = jnp.pad(row_mask, (0, n_pad - n))
  rows = P(axes, None)
  pspec = _pspec(axes)
  if saved is None:
    d_xm, d_h, d_p = jax.shard_map(
        lambda c, hh, pp, m: moe_bwd.moe_bwd_ep(
            c,
            hh,
            pp,
            top_k=top_k,
            interpret=interpret,
            axes=axes,
            n_dev=n_dev,
            row_mask=m,
        ),
        mesh=mesh,
        in_specs=(
            rows,
            rows,
            pspec,
            None if row_mask is None else P(axes),
        ),
        out_specs=(rows, rows, pspec),
        axis_names=set(mesh.axis_names),
        check_vma=False,
    )(ct2, h2_2, params, row_mask)
  else:
    d_xm, d_h, d_p = jax.shard_map(
        lambda c, hh, pp, sv: moe_bwd.moe_bwd_ep_saved(
            c,
            hh,
            pp,
            sv,
            top_k=top_k,
            interpret=interpret,
            axes=axes,
            n_dev=n_dev,
        ),
        mesh=mesh,
        in_specs=(
            rows,
            rows,
            pspec,
            (rows, rows, P(None, None), rows, _layout_spec(axes)),
        ),
        out_specs=(rows, rows, pspec),
        axis_names=set(mesh.axis_names),
        check_vma=False,
    )(ct2, h2_2, params, saved)
  return (
      d_xm[:n].astype(x_mid_dtype).reshape(b, t, d),
      d_h[:n].reshape(b, t, d),
      d_p,
  )


def moe_block(
    x_mid: jax.Array,
    h2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
    tm: int | None = None,
    interpret: bool = False,
    row_mask: jax.Array | None = None,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
  """`[B, T, D]` bf16 layer output of the MoE half.

  Args:
    x_mid: `[B, T, D]` f32 residual after attention (layer kernel output).
    h2: `[B, T, D]` bf16 post-attention-norm rows (layer kernel output).
    params: Router + expert weights (`P(all_axes, None, None)` under a mesh, or
      all experts local without a mesh).
    top_k: Experts per token.
    tm: Row tile of the expert kernel (schedule); `None` picks `auto_tm` from
      the expected rows per expert.
    interpret: Pallas interpret mode.
    row_mask: Optional `[B, T]` bool; `False` rows (the sampler's idle decode
      rows, prefill slot padding, and the trainer's sequence padding) are routed
      to no expert: they take no part in the exchange, come out as `bf16(x_mid)`
      in forward, and pass `d_x_mid = f32(ct)`, `d_h2 = 0` with zero
      parameter-gradient contribution in backward. Without it every row routes,
      and identical padding rows all land on the same experts (one owner's
      receive capacity).
    layer: int32 scalar: `params` are stacked over layers (`[L, D, E]`, `[L,
      E_local, D, F]`, ...) and layer `layer` runs, selected inside the kernels
      (a JAX-level layer loop compiles one MoE block). Forward only (the serving
      path).
    routing: Optional `(idx [B, T, top_k] int32, w [B, T, top_k] f32)` routed by
      the attention half's fused router (`decoder_layer_attn_*(...,
      w_router=params.w_router, top_k=top_k)`): the block skips its own router
      kernel. Schedule only: the fused router runs the same statements on the
      same rows, so the output bits are unchanged. Not differentiated: the
      backward derives the router gradient from `h2` and `params.w_router` as
      without it.
  """
  if layer is not None:
    out, _ = _forward(
        x_mid,
        h2,
        params,
        top_k=top_k,
        tm=tm,
        interpret=interpret,
        row_mask=row_mask,
        layer=layer,
        routing=routing,
    )
    return out

  x_mid_dtype = x_mid.dtype

  @jax.custom_vjp
  def op(xm, hh, pp, rm, rt):
    out, _ = _forward(
        xm,
        hh,
        pp,
        top_k=top_k,
        tm=tm,
        interpret=interpret,
        row_mask=rm,
        routing=rt,
    )
    return out

  def op_fwd(xm, hh, pp, rm, rt):
    out, saved = _forward(
        xm,
        hh,
        pp,
        top_k=top_k,
        tm=tm,
        interpret=interpret,
        row_mask=rm,
        save=SAVE_RESIDUALS,
        routing=rt,
    )
    return out, (hh, pp, rm, saved)

  def op_bwd(res, ct):
    hh, pp, rm, saved = res
    d_xm, d_h, d_p = _backward(
        hh,
        pp,
        saved,
        ct,
        x_mid_dtype=x_mid_dtype,
        top_k=top_k,
        interpret=interpret,
        row_mask=rm,
    )
    return d_xm, d_h, d_p, None, None

  op.defvjp(op_fwd, op_bwd)
  return op(x_mid, h2, params, row_mask, routing)


def moe_block_reference(
    x_mid: jax.Array,
    h2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
) -> jax.Array:
  """Plain-JAX MoE with the same routing and rounding points (reference tests).

  Expert matmuls run as `lax.ragged_dot` over the expert-sorted rows; the
  router weights are differentiable through the (un-normalised) softmax and
  the top-k renormalisation as in the stock model.
  """
  b, t, d = map(int, x_mid.shape)
  if tuple(h2.shape) != (b, t, d):
    raise ValueError(f'h2 must match x_mid shape {(b, t, d)}, got {h2.shape}')
  n = b * t
  e = params.num_experts
  f32, bf16 = jnp.float32, jnp.bfloat16
  h = h2.reshape(n, d).astype(bf16)
  logits = jnp.dot(h, params.w_router.astype(bf16), preferred_element_type=f32)
  ex = jnp.exp(logits - jnp.max(logits, axis=-1, keepdims=True))
  vals, idx = lax.top_k(ex, top_k)
  w = vals / jnp.sum(vals, axis=-1, keepdims=True)
  flat_e = idx.reshape(-1)
  order = jnp.argsort(flat_e, stable=True)
  sizes = jnp.bincount(flat_e, length=e).astype(jnp.int32)
  xs = h[order // top_k]
  g = lax.ragged_dot(
      xs, params.w_gate.astype(bf16), sizes, preferred_element_type=f32
  )
  u = lax.ragged_dot(
      xs, params.w_up.astype(bf16), sizes, preferred_element_type=f32
  )
  act = (g * jax.nn.sigmoid(g) * u).astype(bf16)
  y = lax.ragged_dot(
      act, params.w_down.astype(bf16), sizes, preferred_element_type=f32
  ).astype(bf16)
  inv = jnp.argsort(order)
  y_slots = y[inv].reshape(n, top_k, d)
  s = w[:, 0:1] * y_slots[:, 0].astype(f32)
  for k in range(1, top_k):
    s = s + w[:, k : k + 1] * y_slots[:, k].astype(f32)
  return (x_mid.reshape(n, d).astype(f32) + s).astype(bf16).reshape(b, t, d)
