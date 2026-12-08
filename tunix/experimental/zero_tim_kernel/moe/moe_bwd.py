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
"""Backward of the MoE block (gradients are outside the bitwise contract).

Mirrors the forward's data flow: the routing is recomputed (it is cheap and
deterministic), each owner recomputes its local experts' outputs with the
forward Pallas `expert_ffn` kernel on the received segments, the output
cotangent is split into the top-k slots by the routing weights (combine
backward), the slot cotangents travel to the expert owners in the same
padded send layout, each owner runs the Pallas `expert_bwd` kernel over its
`(local expert, source)` segments, the kernel sends the input cotangents
back to the devices that sent the rows (`expert_bwd_back`), and the router
backward closes the loop. Avoiding `lax.ragged_dot` /
`ragged_dot_general` eliminates XLA's `ragged-dot-none` TensorCore sequencer
halt when local experts receive zero / sub-tile rows.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import full_k_dot
from tunix.experimental.zero_tim_kernel.moe import dispatch
from tunix.experimental.zero_tim_kernel.moe import expert_ffn
from tunix.experimental.zero_tim_kernel.moe import moe_params
from tunix.experimental.zero_tim_kernel.moe import router

# Rows per backward tile. Swept on 4 x v5p at the training shape with tiles
# packed across segments: 64 / 128 / 256 / 512 -> 10.79 / 9.83 / 9.97 /
# 10.37 ms forward+backward. The kernel is bound by its per-row MXU work plus
# the f32 accumulator traffic per tile, not by the stale rows of the last tile.
TM_BWD = 128


def _f_block(d: int, f: int, tm: int, interpret: bool) -> int:
  """Widest F slice whose weights, f32 accumulators and rings fit VMEM.

  One slice (`bf == f`) streams every `(x, dy)` tile once and accumulates
  `dx` in f32; narrower slices re-stream the tiles per slice and sum bf16
  `dx` partials outside the kernel.
  """
  if interpret:
    return f
  cap = pltpu.get_tpu_info().vmem_capacity_bytes
  for bf in (f, 512, 256, 128):
    if f % bf:
      continue
    need = 3 * d * bf * (2 + 4) + 3 * 2 * tm * d * 2
    if need <= cap * 3 // 4:
      return bf
  raise ValueError(f'no F slice of (d={d}, f={f}, tm={tm}) fits VMEM')


@dataclasses.dataclass(frozen=True)
class _Static:
  """Trace-time constants of one `expert_bwd` kernel.

  Attributes:
    n_seg: Segments per expert.
    tm: Rows per tile.
    d: Model width.
    bf: Columns of one F slice.
    n_cores: Megacore tensor cores in the grid.
    per_core: Experts per core.
    fused: The kernel returns `dx` to the senders (`expert_ffn.Return`).
    dev_axis: Remote-DMA device axis of the fused return.
    interpret: Pallas interpret mode.
  """

  n_seg: int
  tm: int
  d: int
  bf: int
  n_cores: int
  per_core: int
  fused: bool
  dev_axis: str | tuple[str, ...] | None
  interpret: bool


class _Program:
  """Grid program `(core, j, jf)` of `expert_bwd`: one `(expert, F slice)`."""

  def __init__(self, st: _Static, refs):
    refs = list(refs)
    perm_ref, self._start_ref, self._off_ref, nt_ref = refs[:4]
    refs = refs[4:]
    # Fused return: the `(back_start, returned, me)` tables (`return_tables`).
    self._ret = (refs.pop(0), refs.pop(0), refs.pop(0)) if st.fused else None
    (
        self._xs_hbm,
        self._dys_hbm,
        wg_hbm,
        wu_hbm,
        wd_hbm,
        self._dxs_hbm,
        dwg_hbm,
        dwu_hbm,
        dwd_hbm,
        wg_ref,
        wu_ref,
        wd_ref,
        dwg_ref,
        dwu_ref,
        dwd_ref,
        self._xbuf,
        self._dybuf,
        self._dxbuf,
        self._wsem,
        self._isem,
        self._dxsem,
        self._dwsem,
        *self._ret_sems,
    ) = refs
    self._st = st
    self._w_hbm, self._w = (wg_hbm, wu_hbm, wd_hbm), (wg_ref, wu_ref, wd_ref)
    self._dw_hbm = (dwg_hbm, dwu_hbm, dwd_hbm)
    self._dw = (dwg_ref, dwu_ref, dwd_ref)
    self._core = pl.program_id(0)
    self._j = pl.program_id(1)
    self._jf = pl.program_id(2)
    self._e = perm_ref[self._core, self._j]
    self._col = pl.multiple_of(self._jf * st.bf, st.bf)
    self._nt = nt_ref[self._e]

  def pieces(self, i, starts):
    """Tile `i`'s pieces over the segment starts `starts` (in or out)."""
    st = self._st
    return expert_ffn.tile_pieces(
        starts, self._off_ref, self._e, i, st.n_seg, st.tm
    )

  def in_copies(self, i, slot):
    """The `(x, dy)` input tile `i` -> ring slot `slot`."""
    p = self.pieces(i, self._start_ref)
    interpret = self._st.interpret
    return (
        expert_ffn.tile_in_copy(
            self._xs_hbm,
            self._xbuf.at[slot],
            p,
            self._isem.at[0, slot],
            interpret=interpret,
        ),
        expert_ffn.tile_in_copy(
            self._dys_hbm,
            self._dybuf.at[slot],
            p,
            self._isem.at[1, slot],
            interpret=interpret,
        ),
    )

  def dxcopy(self, i, slot):
    """`dx` tile `i` out of ring slot `slot`: in place or to the senders."""
    dxs_hbm = self._dxs_hbm.at[self._jf]
    if self._ret is None:
      return expert_ffn.tile_out_copy(
          self._dxbuf.at[slot],
          dxs_hbm,
          self.pieces(i, self._start_ref),
          self._dxsem.at[slot],
          interpret=self._st.interpret,
      )
    back_ref, _, me_ref = self._ret
    send_sem, recv_sem, _ = self._ret_sems
    return expert_ffn.tile_return_copy(
        self._dxbuf.at[slot],
        dxs_hbm,
        self.pieces(i, back_ref),
        me_ref[0],
        self._st.dev_axis,
        self._dxsem.at[slot],
        send_sem.at[slot],
        recv_sem,
    )

  def slice_copies(self, hbm, vmem, sem, *, out: bool):
    """The DMAs between this `(expert, F slice)` of `hbm` and `vmem`.

    Args:
      hbm: `(gate, up, down)` tables in HBM.
      vmem: Their slices in VMEM.
      sem: `[3]` DMA semaphores.
      out: VMEM -> HBM (the weight gradients) instead of HBM -> VMEM.

    Returns:
      The three copies.
    """
    e, cols = self._e, pl.ds(self._col, self._st.bf)
    g_hbm, u_hbm, d_hbm = hbm
    slices = (g_hbm.at[e, :, cols], u_hbm.at[e, :, cols], d_hbm.at[e, cols, :])
    pairs = zip(vmem, slices) if out else zip(slices, vmem)
    return tuple(
        pltpu.make_async_copy(src, dst, sem.at[n])
        for n, (src, dst) in enumerate(pairs)
    )

  def tile(self, row_id, i, carry):
    """Tile `i`: `dx` out, the weight gradients into the f32 accumulators."""
    st = self._st
    interpret = st.interpret
    bf16, f32 = jnp.bfloat16, jnp.float32
    wg_ref, wu_ref, wd_ref = self._w
    dwg_ref, dwu_ref, dwd_ref = self._dw
    slot = lax.rem(i, 2)

    @pl.when(i + 1 < self._nt)
    def _():
      for c in self.in_copies(i + 1, 1 - slot):
        c.start()

    for c in self.in_copies(i, slot):
      c.wait()
    rows = expert_ffn.tile_rows(self._off_ref, self._e, i, st.n_seg, st.tm)
    valid = row_id < rows  # stale rows past the tile's count: exact zeros
    x = jnp.where(valid, self._xbuf[slot], jnp.zeros((), bf16))
    dy = jnp.where(valid, self._dybuf[slot], jnp.zeros((), bf16))
    g = full_k_dot.wdot(x, wg_ref[...], interpret=interpret)
    u = full_k_dot.wdot(x, wu_ref[...], interpret=interpret)
    sig = jax.nn.sigmoid(g)
    silu_g = g * sig
    act_f = silu_g * u
    d_act = full_k_dot.wdot(dy, wd_ref[...], interpret=interpret, nt=True)
    dwd_ref[...] += lax.dot_general(
        act_f.astype(bf16),
        dy,
        (((0,), (0,)), ((), ())),
        preferred_element_type=f32,
    )
    d_g = (d_act * u * (sig * (1.0 + g * (1.0 - sig)))).astype(bf16)
    d_u = (d_act * silu_g).astype(bf16)
    dx = full_k_dot.wdot(
        d_g, wg_ref[...], interpret=interpret, nt=True
    ) + full_k_dot.wdot(d_u, wu_ref[...], interpret=interpret, nt=True)
    dwg_ref[...] += lax.dot_general(
        x, d_g, (((0,), (0,)), ((), ())), preferred_element_type=f32
    )
    dwu_ref[...] += lax.dot_general(
        x, d_u, (((0,), (0,)), ((), ())), preferred_element_type=f32
    )

    @pl.when(i >= 2)
    def _():
      self.dxcopy(i - 2, slot).wait()

    self._dxbuf[slot] = dx.astype(self._dxbuf.dtype)
    self.dxcopy(i, slot).start()
    return carry

  def run(self):
    """The program: weights in, the expert's tiles, weight gradients out."""
    st, nt = self._st, self._nt
    if self._ret is not None:
      _, _, core_sem = self._ret_sems

      @pl.when(self._j == 0)
      def _():
        expert_ffn.sync_megacores(core_sem, self._core, st.n_cores)

    for acc in self._dw:
      acc[...] = jnp.zeros_like(acc)

    @pl.when(nt > 0)
    def _():
      wcopies = self.slice_copies(self._w_hbm, self._w, self._wsem, out=False)
      for c in wcopies:
        c.start()
      for c in self.in_copies(0, 0):
        c.start()
      for c in wcopies:
        c.wait()
      row_id = lax.broadcasted_iota(jnp.int32, (st.tm, st.d), 0)
      lax.fori_loop(0, nt, functools.partial(self.tile, row_id), 0)

      @pl.when(nt >= 2)
      def _():
        self.dxcopy(nt - 2, lax.rem(nt - 2, 2)).wait()

      self.dxcopy(nt - 1, lax.rem(nt - 1, 2)).wait()

    dwcopies = self.slice_copies(self._dw_hbm, self._dw, self._dwsem, out=True)
    for c in dwcopies:
      c.start()
    for c in dwcopies:
      c.wait()
    if self._ret is not None:
      send_sem, recv_sem, _ = self._ret_sems

      @pl.when(self._j == st.per_core - 1)
      def _():
        expert_ffn.wait_returned(
            self._dxs_hbm.at[0],
            self._ret[1],
            self._core,
            st.dev_axis,
            send_sem.at[0],
            recv_sem,
        )


def expert_bwd(
    xs: jax.Array,
    dys: jax.Array,
    seg_start: jax.Array,
    seg_len: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    *,
    tm: int = TM_BWD,
    interpret: bool = False,
    ret: expert_ffn.Return | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Pallas expert FFN backward over expert segments (see `expert_ffn`).

  Grid `(cores, experts per core, F // bf)`, the cores and their expert
  sequences as in `expert_ffn`: each program streams its `(expert, F-slice)`
  weights once into VMEM, walks the expert's segments as one virtual row
  range in `tm`-row `(x, dy)` tiles through 2-deep rings (one dynamic-size
  DMA per segment a tile spans), streams `dx` out through a 2-deep ring, and
  accumulates `(dw_gate, dw_up, dw_down)` in f32 VMEM before DMAing them out.
  Padding rows inside a segment carry `x == 0` and `dy == 0` and stale rows
  past the last tile's count are masked, so both contribute exact `+0.0` to
  the weight gradients; empty experts write zero weight gradients.

  Args:
    xs: `[R, D]` bf16 inputs in the segment layout.
    dys: `[R, D]` bf16 output cotangents in the same layout.
    seg_start: `[E_local, S]` int32 (multiples of `ALIGN`).
    seg_len: `[E_local, S]` int32 (multiples of `ALIGN`).
    w_gate: `[E_local, D, F]` bf16.
    w_up: `[E_local, D, F]` bf16.
    w_down: `[E_local, F, D]` bf16.
    tm: Rows per tile (multiple of `ALIGN`).
    interpret: Pallas interpret mode.
    ret: Fused return (TPU, one F slice): segment `s` holds the rows device `s`
      sent, and every `dx` tile goes to device `s`'s output instead of this
      device's (`expert_ffn(ret=)`). The tiles walk the segments back to back as
      without it, so the weight gradients sum the same tiles and keep their
      bits. The forward's strip walk measured no gain here (4 x v5p training
      shape, forward+backward 7.13 ms against 7.09 ms).

  Returns:
    `(dxs [R, D] bf16 (segment rows; undefined elsewhere), dw_gate [E_local,
    D, F] f32, dw_up [E_local, D, F] f32, dw_down [E_local, F, D] f32)`. With
    `ret`, `dxs` is `[ret.rows, D]`: the cotangents of the rows this device
    sent, at `ret.start` of their owners.
  """
  r, d = map(int, xs.shape)
  e_local, f = expert_ffn.check_tables(w_gate, w_up, w_down, d, lsel=False)
  n_seg = expert_ffn.check_segments(seg_start, seg_len, e_local, tm)
  if d % 128 or f % 128:
    raise ValueError(f'(d={d}, f={f}) must be multiples of 128')
  bf = _f_block(d, f, tm, interpret)
  n_fb = f // bf
  bf16, f32 = jnp.bfloat16, jnp.float32
  n_cores, per_core = expert_ffn.megacore(e_local, interpret)
  ret_args = []
  dev_axis = None
  return_sems = []
  out_rows = r
  if ret is not None:
    if interpret or n_fb != 1:
      raise ValueError('the fused return needs TPU devices and one F slice')
    dev_axis, ret_args = expert_ffn.return_tables(
        ret, e_local, n_seg, n_cores, tm, 0
    )
    return_sems = [
        pltpu.SemaphoreType.DMA((2,)),  # remote sends
        pltpu.SemaphoreType.DMA,  # remote receives
        pltpu.SemaphoreType.REGULAR,  # post-entry-barrier megacore sync
    ]
    out_rows = ret.rows
  off = expert_ffn.segment_offsets(seg_len)
  nts = expert_ffn.walk_tiles(seg_len, tm, 0).astype(jnp.int32)
  st = _Static(
      n_seg=n_seg,
      tm=tm,
      d=d,
      bf=bf,
      n_cores=n_cores,
      per_core=per_core,
      fused=ret is not None,
      dev_axis=dev_axis,
      interpret=interpret,
  )
  # `dx` leaves the kernel in bf16: with one F slice it is the full f32 sum
  # rounded once (what the exchange transports anyway); with several slices
  # bf16 partials are summed outside.
  dx_dtype = bf16
  any_spec = pl.BlockSpec(memory_space=pl.ANY)
  dxs_parts, dwg, dwu, dwd = pl.pallas_call(
      lambda *refs: _Program(st, refs).run(),
      out_shape=(
          jax.ShapeDtypeStruct((n_fb, out_rows, d), dx_dtype),
          jax.ShapeDtypeStruct((e_local, d, f), f32),
          jax.ShapeDtypeStruct((e_local, d, f), f32),
          jax.ShapeDtypeStruct((e_local, f, d), f32),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=4 + len(ret_args),
          grid=(n_cores, per_core, n_fb),
          in_specs=[any_spec] * 5,
          out_specs=(any_spec, any_spec, any_spec, any_spec),
          scratch_shapes=[
              pltpu.VMEM((d, bf), bf16),  # W_gate slice
              pltpu.VMEM((d, bf), bf16),  # W_up slice
              pltpu.VMEM((bf, d), bf16),  # W_down slice
              pltpu.VMEM((d, bf), f32),  # dW_gate acc
              pltpu.VMEM((d, bf), f32),  # dW_up acc
              pltpu.VMEM((bf, d), f32),  # dW_down acc
              pltpu.VMEM((2, tm, d), bf16),  # x tiles in
              pltpu.VMEM((2, tm, d), bf16),  # dy tiles in
              pltpu.VMEM((2, tm, d), dx_dtype),  # dx tiles out
              pltpu.SemaphoreType.DMA((3,)),
              pltpu.SemaphoreType.DMA((2, 2)),
              pltpu.SemaphoreType.DMA((2,)),
              pltpu.SemaphoreType.DMA((3,)),
              *return_sems,
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'arbitrary', 'arbitrary'),
          vmem_limit_bytes=expert_ffn.vmem_limit(interpret),
      ),
      interpret=interpret,
      name=(
          f'zerotim_moe_bwd_e{e_local}_s{n_seg}_d{d}_f{f}_bf{bf}_tm{tm}'
          f'{"_ret" if st.fused else ""}'
      ),
  )(
      expert_ffn.core_perm(nts, n_cores),
      seg_start.astype(jnp.int32),
      off,
      nts,
      *ret_args,
      xs.astype(bf16),
      dys.astype(bf16),
      w_gate.astype(bf16),
      w_up.astype(bf16),
      w_down.astype(bf16),
  )
  d_xs = dxs_parts[0]
  for jf in range(1, n_fb):
    d_xs = (d_xs.astype(f32) + dxs_parts[jf].astype(f32)).astype(bf16)
  return d_xs, dwg, dwu, dwd


def expert_bwd_back(
    recv: jax.Array,
    dys_recv: jax.Array,
    plan: dispatch.EpPlan,
    me: jax.Array,
    send_max: int,
    axes: tuple[str, ...],
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    *,
    tm: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """`expert_bwd` of the owners' rows with `dxs` back in the send layout.

  As in `expert_ffn.expert_ffn_back`, the `dx` rows return from inside the
  kernel (`FUSED_RETURN`, TPU, one F slice) or by a separate exchange after
  it.

  Args:
    recv: `[recv_max, D]` bf16 rows this owner received.
    dys_recv: `[recv_max, D]` bf16 output cotangents in the same layout.
    plan: The exchange plan the rows were dispatched with.
    me: `[]` int32 this device's index along `axes`.
    send_max: Row count of every device's send layout.
    axes: The mesh axes the devices are enumerated over (row-major).
    w_gate: `[E_local, D, F]` bf16.
    w_up: `[E_local, D, F]` bf16.
    w_down: `[E_local, F, D]` bf16.
    tm: Rows per tile (multiple of `ALIGN`).
    interpret: Pallas interpret mode.

  Returns:
    `(dxs [send_max, D] bf16, dw_gate, dw_up, dw_down)`.
  """
  d, f = map(int, w_gate.shape[1:])
  fused = (
      expert_ffn.FUSED_RETURN
      and not interpret
      and _f_block(d, f, tm, interpret) == f
  )
  ret = expert_ffn.Return(
      plan.back_start, plan.padded, me, tuple(axes), send_max
  )
  d_xs, d_wg, d_wu, d_wd = expert_bwd(
      recv,
      dys_recv,
      plan.seg_start,
      plan.seg_len,
      w_gate,
      w_up,
      w_down,
      tm=tm,
      interpret=interpret,
      ret=ret if fused else None,
  )
  if not fused:
    d_xs = dispatch.collect(d_xs, plan, me, send_max, axes, interpret=interpret)
  return d_xs, d_wg, d_wu, d_wd


def router_bwd(
    h: jax.Array,
    w_router: jax.Array,
    idx: jax.Array,
    w: jax.Array,
    d_w: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Backward of `route_rows` through the selected weights only.

  `w_k = v_k / s` with `v_k = exp(l_k - max)` of the selected experts and
  `s = sum_k v_k`: `dl_k = v_k * (dw_k - sum_j dw_j w_j) / s = w_k * (dw_k -
  sum_j dw_j w_j)` on the selected experts (the max-shift term vanishes because
  `sum_k w_k = 1`). Masked rows (`idx == E`) drop out with zero cotangents.

  Returns:
    `(d_h [N, D] f32, d_w_router [D, E] f32)`.
  """
  f32, bf16 = jnp.float32, jnp.bfloat16
  n, _ = h.shape
  e = int(w_router.shape[1])
  live = idx < e
  w_f32 = jnp.where(live, w.astype(f32), 0.0)
  d_w_f32 = jnp.where(live, d_w.astype(f32), 0.0)
  d_ex_sel = jnp.where(
      live,
      w_f32 * (d_w_f32 - jnp.sum(d_w_f32 * w_f32, axis=-1, keepdims=True)),
      0.0,
  )
  d_logits = (
      jnp.zeros((n, e), f32)
      .at[jnp.arange(n)[:, None], idx]
      .add(d_ex_sel, mode='drop')
  )
  w_r_bf16 = w_router.astype(bf16)
  d_l_bf16 = d_logits.astype(bf16)
  h_bf16 = jnp.where(live[:, :1], h.astype(bf16), jnp.zeros((), bf16))
  d_h = jnp.dot(d_l_bf16, w_r_bf16.T, preferred_element_type=f32)
  d_w_router = jnp.dot(h_bf16.T, d_l_bf16, preferred_element_type=f32)
  return d_h, d_w_router


def combine_bwd(
    ct: jax.Array, y_slots: jax.Array, w: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Backward of `combine`: `(d_x_mid, d_y_flat [N * K, D] bf16, d_w [N, K])`.

  The slot cotangents come out directly in the flat entry order `r * K + k`
  (the layout `dispatch.send_flat` consumes) and in bf16 (what travels to the
  expert owners), without a `[K, N, D]` f32 intermediate.
  """
  f32 = jnp.float32
  ct_f = ct.astype(f32)
  k = int(y_slots.shape[0])
  n, d = map(int, ct_f.shape)
  d_w = jnp.stack(
      [jnp.sum(ct_f * y_slots[j].astype(f32), axis=-1) for j in range(k)],
      axis=1,
  )
  d_y = (w.astype(f32)[:, :, None] * ct_f[:, None, :]).astype(jnp.bfloat16)
  return ct_f, d_y.reshape(n * k, d), d_w


def _sum_slots(d_xs_slots: jax.Array, layout, n: int, top_k: int) -> jax.Array:
  """Sums the `K` input cotangents of each row out of the send layout."""
  d = int(d_xs_slots.shape[1])
  flat = (
      d_xs_slots.at[layout.slot]
      .get(mode='fill', fill_value=0)
      .astype(jnp.float32)
  )
  return jnp.sum(flat.reshape(n, top_k, d), axis=1)


def _grads(params: moe_params.MoeParams, d_wr, d_wg, d_wu, d_wd):
  return moe_params.MoeParams(
      w_router=d_wr.astype(params.w_router.dtype),
      w_gate=d_wg.astype(params.w_gate.dtype),
      w_up=d_wu.astype(params.w_up.dtype),
      w_down=d_wd.astype(params.w_down.dtype),
  )


def moe_bwd_local(
    ct: jax.Array,
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
    interpret: bool,
    row_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, moe_params.MoeParams]:
  """One device, all experts local: `(d_x_mid, d_h2, d_params)`."""
  n, _ = map(int, h2_2.shape)
  e = params.num_experts
  h = dispatch.mask_h(h2_2, row_mask)
  idx, w = router.route_rows(h, params.w_router, top_k, interpret=interpret)
  idx = dispatch.mask_routing(idx, row_mask, e)
  layout = dispatch.send_layout(idx.reshape(-1), n, top_k, e)
  seg_start, seg_len = dispatch.local_segments(layout)
  xs = dispatch.send_rows(h, layout)
  # Forward recompute of the expert outputs (needed by the combine backward).
  ys = expert_ffn.expert_ffn(
      xs,
      seg_start,
      seg_len,
      params.w_gate,
      params.w_up,
      params.w_down,
      tm=TM_BWD,
      interpret=interpret,
  )
  return moe_bwd_local_saved(
      ct,
      h2_2,
      params,
      (idx, w, xs, ys, layout),
      top_k=top_k,
      interpret=interpret,
  )


def moe_bwd_local_saved(
    ct: jax.Array,
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    saved: tuple[
        jax.Array, jax.Array, jax.Array, jax.Array, dispatch.SendLayout
    ],
    *,
    top_k: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, moe_params.MoeParams]:
  """`moe_bwd_local` from the forward's residuals `(idx, w, xs, ys, layout)`."""
  n, _ = map(int, h2_2.shape)
  e = params.num_experts
  idx, w, xs, ys, layout = saved
  seg_start, seg_len = dispatch.local_segments(layout)
  y_slots = dispatch.gather_slots(ys, layout, n, top_k)
  d_x_mid, d_y, d_w = combine_bwd(ct, y_slots, w)
  d_xs, d_wg, d_wu, d_wd = expert_bwd(
      xs,
      dispatch.send_flat(d_y, layout),
      seg_start,
      seg_len,
      params.w_gate,
      params.w_up,
      params.w_down,
      tm=TM_BWD,
      interpret=interpret,
  )
  d_h = _sum_slots(d_xs, layout, n, top_k)
  h = jnp.where(
      idx[:, :1] < e, h2_2.astype(jnp.bfloat16), jnp.zeros((), jnp.bfloat16)
  )
  d_h_r, d_wr = router_bwd(h, params.w_router, idx, w, d_w)
  d_h = d_h + d_h_r
  return d_x_mid, d_h.astype(h2_2.dtype), _grads(params, d_wr, d_wg, d_wu, d_wd)


def _moe_bwd_ep(
    ct,
    h2_2,
    params,
    idx,
    w,
    all_sizes,
    back,
    layout,
    recv,
    *,
    top_k,
    interpret,
    axes,
    n_dev,
):
  """EP backward from the routing, the expert outputs and the owners' rows.

  `back` are the expert outputs in this sender's layout and `recv` the
  activations this owner received (`dispatch.dispatch` of the sender rows).
  The slot cotangents follow the activations to the owners, the owners run
  `expert_bwd` and its input cotangents come back (`expert_bwd_back`); the
  router
  backward closes the loop. Expert weight gradients are local to their owner;
  the router weight gradient is summed over the devices.
  """
  bf16 = jnp.bfloat16
  n, _ = map(int, h2_2.shape)
  e = params.num_experts
  e_loc = params.num_local_experts
  me = lax.axis_index(axes)
  h = jnp.where(idx[:, :1] < e, h2_2.astype(bf16), jnp.zeros((), bf16))
  send_max = dispatch.send_capacity(n, top_k, e)
  recv_max = dispatch.recv_capacity(n, top_k, e_loc, n_dev)
  plan = dispatch.ep_plan(all_sizes, me, n_dev, e_loc, recv_max)
  y_slots = dispatch.gather_slots(back, layout, n, top_k)
  d_x_mid, d_y, d_w = combine_bwd(ct, y_slots, w)
  dys_recv = dispatch.dispatch(
      dispatch.send_flat(d_y, layout),
      plan,
      me,
      recv_max,
      axes,
      interpret=interpret,
  )
  d_xs_back, d_wg, d_wu, d_wd = expert_bwd_back(
      recv,
      dys_recv,
      plan,
      me,
      send_max,
      axes,
      params.w_gate,
      params.w_up,
      params.w_down,
      tm=TM_BWD,
      interpret=interpret,
  )
  d_h = _sum_slots(d_xs_back, layout, n, top_k)
  d_h_r, d_wr = router_bwd(h, params.w_router, idx, w, d_w)
  d_h = dispatch.nan_on_overflow(plan, d_h + d_h_r)
  d_wr = lax.psum(d_wr, axes)
  # Every cotangent fails loud on overflow, not only `d_h`: with the exchange
  # zeroed the expert weight gradients would otherwise be finite zeros.
  d_x_mid, d_wr, d_wg, d_wu, d_wd = (
      dispatch.nan_on_overflow(plan, a)
      for a in (d_x_mid, d_wr, d_wg, d_wu, d_wd)
  )
  return d_x_mid, d_h.astype(h2_2.dtype), _grads(params, d_wr, d_wg, d_wu, d_wd)


def moe_bwd_ep_saved(
    ct: jax.Array,
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    saved: tuple[
        jax.Array, jax.Array, jax.Array, jax.Array, dispatch.SendLayout
    ],
    *,
    top_k: int,
    interpret: bool,
    axes: tuple[str, ...],
    n_dev: int,
) -> tuple[jax.Array, jax.Array, moe_params.MoeParams]:
  """EP backward from the residuals `(idx, w, all_sizes, back, layout)`.

  The owners' rows are not a residual: they are dispatched again here.
  """
  idx, w, all_sizes, back, layout = saved
  n, _ = map(int, h2_2.shape)
  e = params.num_experts
  e_loc = params.num_local_experts
  me = lax.axis_index(axes)
  h = jnp.where(
      idx[:, :1] < e, h2_2.astype(jnp.bfloat16), jnp.zeros((), jnp.bfloat16)
  )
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
  return _moe_bwd_ep(
      ct,
      h2_2,
      params,
      idx,
      w,
      all_sizes,
      back,
      layout,
      recv,
      top_k=top_k,
      interpret=interpret,
      axes=axes,
      n_dev=n_dev,
  )


def moe_bwd_ep(
    ct: jax.Array,
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
    interpret: bool,
    axes: tuple[str, ...],
    n_dev: int,
    row_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, moe_params.MoeParams]:
  """EP backward without residuals: recomputes the routing and the forward."""
  n, _ = map(int, h2_2.shape)
  e = params.num_experts
  e_loc = params.num_local_experts
  me = lax.axis_index(axes)
  h = dispatch.mask_h(h2_2, row_mask)
  idx, w = router.route_rows(h, params.w_router, top_k, interpret=interpret)
  idx = dispatch.mask_routing(idx, row_mask, e)
  layout = dispatch.send_layout(idx.reshape(-1), n, top_k, e)
  all_sizes = lax.all_gather(layout.sizes, axes, tiled=False)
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
      tm=TM_BWD,
      interpret=interpret,
  )
  return _moe_bwd_ep(
      ct,
      h2_2,
      params,
      idx,
      w,
      all_sizes,
      back,
      layout,
      recv,
      top_k=top_k,
      interpret=interpret,
      axes=axes,
      n_dev=n_dev,
  )
