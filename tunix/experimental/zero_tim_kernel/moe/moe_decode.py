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
"""Small-step MoE forward: zero-sort in-VMEM gather + compact local FFN.

At decode / small-step row counts (`n_all <= DECODE_MAX_ROWS`), `h_all`
(`[n_all, D]` bf16, `<= 4 MiB` at `D = 2048`) fits in VMEM alongside the
2-deep expert weight ring. Instead of sorting all `n_all * K` routed entries
across all `E` global experts (`dispatch.send_layout`, two `lax.sort` calls +
two 1-D int32 gathers) and materializing an all-experts `[send_max, D]` HBM
copy (`24 MiB` at 512 rows), each device:

1. Computes a boolean match mask `[e_loc, K, n_all]` for its `e_loc` local
   experts only (`<= 256 KiB`), derives each selected row's dense tile position
   `rank[le, r]` via one exact bf16->f32 MXU upper-triangular prefix sum
   (`has @ triu`), and maps `(k, r)` directly to its compact local output slot
   (`slot_kn`, gathered via bank-striped `_gather_slots` with `-0.0` on
   non-owned and masked entries).
2. Streams its `e_loc` local experts across both TensorCores (`moe_decode_ffn`),
   DMA-loading `h_pad` and `rank_pad` into VMEM once per core on the first
   active expert and gathering each `tm`-row tile inside VMEM via the exact
   one-hot MXU selector `(t_pos == r_vec) @ h_pad` before running the identical
   `full_k_dot.wdot` gate / up / SwiGLU / down sequence as `expert_ffn`.

Schedule only: every routed row sees the exact input bits (IEEE-754 RNE
`(+0.0) + 1.0 * v == v` for every non-zero bf16 `v`, and `full_k_dot.wdot`'s
`+0.0`-initialized accumulator maps `±0.0` identically) and the exact op
sequence of `expert_ffn` + `combine`, so outputs match `_forward_local` and
`_forward_ep` bit for bit.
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
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel.moe import combine as combine_lib
from tunix.experimental.zero_tim_kernel.moe import dispatch
from tunix.experimental.zero_tim_kernel.moe import expert_ffn
from tunix.experimental.zero_tim_kernel.moe import moe_params
from tunix.experimental.zero_tim_kernel.moe import router

ALIGN = dispatch.ALIGN
_ROW_BLOCK = 128  # native bf16/i32 lane width for `[tm, n_pad] @ [n_pad, D]`
_SUBLANE_I32 = 8  # native i32 sublane height for aligned VMEM window loads

# Maximum global rows `n_all` handled by the VMEM-resident decode path
# (`1024 * 2048 * 2 = 4 MiB` `h_buf` per core).
DECODE_MAX_ROWS: int = 1024

# Largest integer every value up to which bf16 represents exactly (8 bits of
# significand): expert ids up to this ride in a bf16 all-gather losslessly.
_BF16_EXACT_INT_MAX: int = 256
_DIRECT_ORDER_MAX_EXPERTS: int = 256


def decode_capacity(n_all: int, top_k: int, e_loc: int) -> int:
  """Worst-case compact output rows for `e_loc` local experts on `n_all` rows."""
  return model_contracts.round_up(
      n_all * min(top_k, e_loc) + e_loc * (ALIGN - 1), ALIGN
  )


def _expert_order(nts: jax.Array) -> jax.Array:
  """Stable descending argsort of `nts [e_loc]` without launching HLO `Sort`."""
  e_loc = int(nts.shape[0])
  if e_loc > _DIRECT_ORDER_MAX_EXPERTS:
    return jnp.argsort(-nts, stable=True).astype(jnp.int32)
  iota = jnp.arange(e_loc, dtype=jnp.int32)
  keys = -nts.astype(jnp.int32) * e_loc + iota
  pos = jnp.sum((keys[None, :] < keys[:, None]).astype(jnp.int32), axis=1)
  return jnp.sum(
      jnp.where(pos[None, :] == iota[:, None], iota[None, :], jnp.int32(0)),
      axis=1,
  ).astype(jnp.int32)


def decode_local_layout(
    idx: jax.Array,
    e_base: int | jax.Array,
    e_loc: int,
    cap_loc: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Builds `(rank, padded, out_off, slot_kn)` for `[e_base, e_base + e_loc)`.

  Zero sorts, zero `lax.cumsum` (`ReduceWindow`), zero cross-lane reductions,
  and zero 1-D int32 gathers/scatters: `n_all` sits in the trailing (lane) axis
  so `any` (`axis=1`) and `min` (`axis=0`) reduce down sublanes, while the
  inclusive prefix sum `has @ triu` runs as one exact bf16->f32 MXU matmul
  (`n_all <= DECODE_MAX_ROWS << 2^24`).

  * `rank`: `[e_loc, n_all]` int32 dense position `0..count[le]-1` of row `r`
    in local expert `le`'s compacted input, or `-1` when not selected.
  * `padded`: `[e_loc]` int32 `ALIGN`-rounded row counts per local expert.
  * `out_off`: `[e_loc]` int32 `ALIGN`-aligned start offsets in `ys_loc`.
  * `slot_kn`: `[top_k * n_all]` int32 index into `ys_loc [cap_loc, D]` for
    `[top_k, n_all]` slots (`cap_loc` sentinel on non-local or masked entries,
    bank-striped and replaced with `-0.0` by `_gather_slots`).

  Args:
    idx: `[n_all, top_k]` int32 global expert ids (`n_experts` on masked rows).
    e_base: First global expert id owned by this device.
    e_loc: Number of local experts on this device.
    cap_loc: Static row capacity of `ys_loc`.

  Returns:
    `(rank, padded, out_off, slot_kn)`.
  """
  n_all = int(idx.shape[0])
  idx_kn = idx.T  # [top_k, n_all]
  e_ids = jnp.asarray(e_base, jnp.int32) + jnp.arange(e_loc, dtype=jnp.int32)
  match = idx_kn[None, :, :] == e_ids[:, None, None]  # [e_loc, top_k, n_all]
  has = jnp.any(match, axis=1)  # [e_loc, n_all]
  r_iota = jnp.arange(n_all, dtype=jnp.int32)
  triu = (r_iota[:, None] <= r_iota[None, :]).astype(jnp.bfloat16)
  c = jnp.dot(
      has.astype(jnp.bfloat16),
      triu,
      precision=lax.Precision.DEFAULT,
      preferred_element_type=jnp.float32,
  ).astype(jnp.int32)
  counts = c[:, -1]
  padded = ((counts + ALIGN - 1) // ALIGN) * ALIGN
  strict_upper = jnp.triu(jnp.ones((e_loc, e_loc), dtype=jnp.int32), k=1)
  out_off = jnp.sum(strict_upper * padded[:, None], axis=0).astype(jnp.int32)
  rank = jnp.where(has, c - 1, jnp.int32(-1))  # [e_loc, n_all]
  pos = out_off[:, None] + (c - 1)  # [e_loc, n_all]
  slot_kn = (
      jnp.min(
          jnp.where(match, pos[:, None, :], jnp.int32(cap_loc)),
          axis=0,
      )
      .reshape(-1)
      .astype(jnp.int32)
  )
  return rank, padded, out_off, slot_kn


@dataclasses.dataclass(frozen=True)
class _Static:
  """Trace-time constants of one `moe_decode_ffn` kernel.

  Attributes:
    tm: Rows per tile.
    per_core: Experts per core.
    lsel: The tables are stacked over layers.
    interpret: Pallas interpret mode.
  """

  tm: int
  per_core: int
  lsel: bool
  interpret: bool


class _Program:
  """Grid program `(core, j)` of `moe_decode_ffn`: one expert's rows."""

  def __init__(self, st: _Static, refs):
    refs = list(refs)
    perm_ref, self._pad_ref, self._off_ref, nt_ref = refs[:4]
    refs = refs[4:]
    layer_ref = refs.pop(0) if st.lsel else None
    (
        h_hbm,
        rank_hbm,
        wg_hbm,
        wu_hbm,
        wd_hbm,
        self._ys_hbm,
        self._h_buf,
        self._rank_buf,
        wg_ref,
        wu_ref,
        wd_ref,
        self._xbuf,
        self._ybuf,
        in_sem,
        wsem,
        self._ysem,
    ) = refs
    self._st = st
    self._walk = expert_ffn.ExpertWalk(
        perm_ref,
        nt_ref,
        st.per_core,
        (wg_hbm, wu_hbm, wd_hbm),
        (wg_ref, wu_ref, wd_ref),
        wsem,
        layer_ref,
    )
    self._h_cp = pltpu.make_async_copy(h_hbm, self._h_buf, in_sem.at[0])
    self._r_cp = pltpu.make_async_copy(rank_hbm, self._rank_buf, in_sem.at[1])

  def ycopy(self, i, slot):
    """Output tile `i` out of ring slot `slot` into the expert's rows."""
    e, tm = self._walk.e, self._st.tm
    dst = pl.multiple_of(self._off_ref[e] + i * tm, ALIGN)
    rows = pl.multiple_of(jnp.minimum(tm, self._pad_ref[e] - i * tm), ALIGN)
    return expert_ffn.row_copy(
        self._ybuf.at[slot],
        0,
        self._ys_hbm,
        dst,
        rows,
        self._ysem.at[slot],
        interpret=self._st.interpret,
    )

  def rank_row(self):
    """`[1, n_pad]` int32: this expert's row of the rank table."""
    e = self._walk.e
    e_aligned = pl.multiple_of((e // _SUBLANE_I32) * _SUBLANE_I32, _SUBLANE_I32)
    e_rem = e - e_aligned
    rank_win = self._rank_buf[pl.ds(e_aligned, _SUBLANE_I32), :]
    sel_e = jnp.arange(_SUBLANE_I32, dtype=jnp.int32)[:, None] == e_rem
    return jnp.max(
        jnp.where(sel_e, rank_win, jnp.int32(-2)), axis=0, keepdims=True
    )

  def tile(self, weights, r_vec, t_iota, i, carry):
    """Tile `i`: gather its rows in VMEM, compute, send the output."""
    wg, wu, wd = weights
    interpret, bf16 = self._st.interpret, jnp.bfloat16
    slot = lax.rem(i, 2)
    p = ((i * self._st.tm + t_iota) == r_vec).astype(bf16)  # [tm, n_pad] bf16
    # One-hot MXU gather in VMEM (assumes finite live rows in `h_buf`; masked
    # rows are zeroed beforehand by `dispatch.mask_h`). Materialize `x` into a
    # bf16 VMEM ref before `wdot` so Mosaic cannot fold the selector dot into
    # the gate/up MXU accumulators.
    self._xbuf[...] = full_k_dot.wdot(
        p, self._h_buf[...], interpret=interpret
    ).astype(bf16)
    x = self._xbuf[...]
    g = full_k_dot.wdot(x, wg[...], interpret=interpret)
    u = full_k_dot.wdot(x, wu[...], interpret=interpret)
    act = (g * jax.nn.sigmoid(g) * u).astype(bf16)
    y = full_k_dot.wdot(act, wd[...], interpret=interpret)

    @pl.when(i >= 2)
    def _():
      self.ycopy(i - 2, slot).wait()

    self._ybuf[slot] = y.astype(bf16)
    self.ycopy(i, slot).start()
    return carry

  def run(self):
    """The program: weights (and once per core the rows), then the tiles."""
    walk = self._walk
    nt = walk.nt
    # Experts are sorted by descending `nt`, so `j == 0` has the largest `nt`
    # on each core: if any expert on this core is active, `j == 0` has `nt > 0`
    # and loads `h_buf` + `rank_buf` once for all `j` on this core.
    walk.start(first=(self._h_cp, self._r_cp))

    @pl.when(nt > 0)
    def _():
      @pl.when(walk.j == 0)
      def _():
        self._h_cp.wait()
        self._r_cp.wait()

      weights = walk.wait()
      r_vec = self.rank_row()  # [1, n_pad] int32
      t_iota = jnp.arange(self._st.tm, dtype=jnp.int32)[:, None]
      lax.fori_loop(
          0, nt, functools.partial(self.tile, weights, r_vec, t_iota), 0
      )

      @pl.when(nt >= 2)
      def _():
        self.ycopy(nt - 2, lax.rem(nt - 2, 2)).wait()

      self.ycopy(nt - 1, lax.rem(nt - 1, 2)).wait()


def moe_decode_ffn(
    h_all: jax.Array,
    rank: jax.Array,
    padded: jax.Array,
    out_off: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    *,
    cap_loc: int,
    tm: int,
    interpret: bool = False,
    layer: jax.Array | int | None = None,
) -> jax.Array:
  """Runs `e_loc` local experts with in-VMEM row gather into `[cap_loc, D]`.

  All rows of `h_all` must be finite (`dispatch.mask_h` zeroes masked rows
  before calling here, because unselected rows participate in the `0.0 * h_pad`
  selector dot).

  Args:
    h_all: `[n_all, D]` bf16 finite hidden rows across all devices.
    rank: `[e_loc, n_all]` int32 per-expert dense row positions (`-1` if idle).
    padded: `[e_loc]` int32 `ALIGN`-rounded row counts per local expert.
    out_off: `[e_loc]` int32 `ALIGN`-aligned output start offsets in `ys_loc`.
    w_gate: `[e_loc, D, F]` bf16 (or `[L, e_loc, D, F]` with `layer`).
    w_up: `[e_loc, D, F]` bf16 (or `[L, e_loc, D, F]` with `layer`).
    w_down: `[e_loc, F, D]` bf16 (or `[L, e_loc, F, D]` with `layer`).
    cap_loc: Static row capacity of `ys_loc` (multiple of `ALIGN`).
    tm: Rows per tile (multiple of `ALIGN`).
    interpret: Pallas interpret mode.
    layer: Optional int32 scalar selecting layer `layer` of stacked weights.

  Returns:
    `[cap_loc, D]` bf16 compact local expert outputs.
  """
  if tm <= 0 or tm % ALIGN:
    raise ValueError(f'tm={tm} must be a positive multiple of {ALIGN}')
  if cap_loc <= 0 or cap_loc % ALIGN:
    raise ValueError(
        f'cap_loc={cap_loc} must be a positive multiple of {ALIGN}'
    )
  n_all, d = map(int, h_all.shape)
  lsel = layer is not None
  e_local, f = expert_ffn.check_tables(w_gate, w_up, w_down, d, lsel)
  if tuple(rank.shape) != (e_local, n_all):
    raise ValueError(
        f'rank must be [{e_local}, {n_all}], got {tuple(rank.shape)}'
    )
  bf16 = jnp.bfloat16
  n_pad = model_contracts.round_up(max(n_all, 1), _ROW_BLOCK)
  e_pad = model_contracts.round_up(e_local, _SUBLANE_I32)
  h_pad = h_all.astype(bf16)
  if n_pad != n_all:
    h_pad = jnp.pad(h_pad, ((0, n_pad - n_all), (0, 0)))
  rank_pad = rank.astype(jnp.int32)
  if e_pad != e_local or n_pad != n_all:
    rank_pad = jnp.pad(
        rank_pad,
        ((0, e_pad - e_local), (0, n_pad - n_all)),
        constant_values=-1,
    )

  nts = ((padded + tm - 1) // tm).astype(jnp.int32)
  n_cores, per_core = expert_ffn.megacore(e_local, interpret)
  order = _expert_order(nts)
  perm = order.reshape(per_core, n_cores)
  flip = (jnp.arange(per_core) % 2 == 1)[:, None]
  perm = jnp.where(flip, perm[:, ::-1], perm).T  # [n_cores, per_core]
  st = _Static(tm=tm, per_core=per_core, lsel=lsel, interpret=interpret)
  layer_arg = [jnp.reshape(jnp.asarray(layer, jnp.int32), (1,))] if lsel else []
  any_spec = pl.BlockSpec(memory_space=pl.ANY)
  return pl.pallas_call(
      lambda *refs: _Program(st, refs).run(),
      out_shape=jax.ShapeDtypeStruct((cap_loc, d), bf16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=4 + len(layer_arg),
          grid=(n_cores, per_core),
          in_specs=[any_spec, any_spec, any_spec, any_spec, any_spec],
          out_specs=any_spec,
          scratch_shapes=[
              pltpu.VMEM((n_pad, d), bf16),  # h_all (loaded once per core)
              pltpu.VMEM((e_pad, n_pad), jnp.int32),  # rank table
              pltpu.VMEM((2, d, f), bf16),  # W_gate ring
              pltpu.VMEM((2, d, f), bf16),  # W_up ring
              pltpu.VMEM((2, f, d), bf16),  # W_down ring
              pltpu.VMEM((tm, d), bf16),  # gathered row tile
              pltpu.VMEM((2, tm, d), bf16),  # row tiles out
              pltpu.SemaphoreType.DMA((2,)),  # h_buf / rank_buf
              pltpu.SemaphoreType.DMA((2, 3)),  # weight ring
              pltpu.SemaphoreType.DMA((2,)),  # output ring
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'arbitrary'),
          vmem_limit_bytes=expert_ffn.vmem_limit(interpret),
          shape_invariant_numerics=True,
      ),
      interpret=interpret,
      name=(
          f'zerotim_moe_decode_ffn_e{e_local}_n{n_pad}_d{d}_f{f}_tm{tm}'
          f'{"_lsel" if lsel else ""}'
      ),
  )(
      perm,
      padded.astype(jnp.int32),
      out_off.astype(jnp.int32),
      nts,
      *layer_arg,
      h_pad,
      rank_pad,
      w_gate.astype(bf16),
      w_up.astype(bf16),
      w_down.astype(bf16),
  )


def _gather_slots(
    ys_loc: jax.Array, slot_kn: jax.Array, top_k: int, n_rows: int
) -> jax.Array:
  """Gathers `[top_k, n_rows, D]` from `ys_loc`, bank-striping unowned reads.

  JAX lowers `.at[slot_kn].get(mode='fill')` by clamping out-of-range indices to
  `0`, sending every non-owned / masked row gather (`1 - 1/n_dev` of all reads)
  to `ys_loc[0]` on a single HBM pseudo-channel (~0.25 ms bank-conflict stall at
  512 rows). Striping unowned indices across `[0, cap_loc)` spreads dummy reads
  across all HBM banks before `jnp.where` sets them to `-0.0` (the two-sided
  IEEE-754 additive identity).
  """
  cap_loc, d = map(int, ys_loc.shape)
  owned = slot_kn < cap_loc
  striped = lax.rem(
      jnp.arange(top_k * n_rows, dtype=jnp.int32), jnp.int32(cap_loc)
  )
  safe_idx = jnp.where(owned, slot_kn, striped)
  rows = ys_loc.at[safe_idx].get(mode='promise_in_bounds')
  minus_zero = jnp.full((), -0.0, ys_loc.dtype)
  return jnp.where(owned[:, None], rows, minus_zero).reshape(top_k, n_rows, d)


def forward_decode_local(
    x_mid2: jax.Array,
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
    tm: int,
    interpret: bool,
    row_mask: jax.Array | None = None,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
  """Single-device small-step MoE forward (`n <= DECODE_MAX_ROWS`)."""
  n = int(x_mid2.shape[0])
  e = params.num_experts
  h = dispatch.mask_h(h2_2, row_mask)
  if routing is None:
    idx, w = router.route_rows(
        h, params.router_weight(layer), top_k, interpret=interpret
    )
  else:
    idx, w = routing
  idx = dispatch.mask_routing(idx, row_mask, e)
  w = dispatch.mask_weights(w, row_mask)
  cap_loc = decode_capacity(n, top_k, e)
  rank, padded, out_off, slot_kn = decode_local_layout(idx, 0, e, cap_loc)
  ys_loc = moe_decode_ffn(
      h,
      rank,
      padded,
      out_off,
      params.w_gate,
      params.w_up,
      params.w_down,
      cap_loc=cap_loc,
      tm=tm,
      interpret=interpret,
      layer=layer,
  )
  y_slots = _gather_slots(ys_loc, slot_kn, top_k, n)
  return combine_lib.combine(x_mid2, y_slots, w, interpret=interpret)


def gather_rep_inputs(
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
    interpret: bool,
    axes: tuple[str, ...],
    me: jax.Array,
    row_mask: jax.Array | None = None,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """All-gathers `(h_all, idx, w_me)` in one collective when `e <= 256`.

  Masking `routing[0]` locally before packing (`e <= 256` is an exact bf16
  integer) or piggybacking `row_mask` as one bf16 column when `routing is None`
  avoids issuing a second `all_gather(row_mask)` collective per layer on
  Pathways.

  Args:
    h2_2: `[n, D]` local post-attention norm hidden states.
    params: Sharded MoE weights.
    top_k: Selected experts per token.
    interpret: Pallas interpret mode.
    axes: Mesh axis names for EP replication.
    me: Scalar device index along `axes`.
    row_mask: Optional `[n]` bool live-row mask.
    layer: Optional int32 layer index for stacked weights.
    routing: Optional pre-computed `(idx [n, top_k], w [n, top_k])`.

  Returns:
    `(h_all [n_all, D], idx [n_all, top_k] int32, w [n, top_k] f32)`.
  """
  n, d = map(int, h2_2.shape)
  e = params.num_experts
  h_me = dispatch.mask_h(h2_2, row_mask)
  if routing is None:
    if row_mask is None:
      h_all = lax.all_gather(h_me, axes, tiled=True)
      mask_all = None
    else:
      packed = jnp.concatenate(
          [h_me, row_mask.astype(jnp.bfloat16)[:, None]], axis=1
      )
      packed = lax.all_gather(packed, axes, tiled=True)
      h_all = packed[:, :d]
      mask_all = packed[:, d] != 0
    idx, w_all = router.route_rows(
        h_all, params.router_weight(layer), top_k, interpret=interpret
    )
    idx = dispatch.mask_routing(idx, mask_all, e)
    w = lax.dynamic_slice_in_dim(w_all, me * n, n, axis=0)
  else:
    idx_me = dispatch.mask_routing(routing[0], row_mask, e)
    if e <= _BF16_EXACT_INT_MAX:
      packed = jnp.concatenate([h_me, idx_me.astype(jnp.bfloat16)], axis=1)
      packed = lax.all_gather(packed, axes, tiled=True)
      h_all = packed[:, :d]
      idx = packed[:, d:].astype(jnp.int32)
    else:
      h_all = lax.all_gather(h_me, axes, tiled=True)
      idx = lax.all_gather(idx_me, axes, tiled=True)
    w = dispatch.mask_weights(routing[1], row_mask)
  return h_all, idx, w


def forward_decode_rep(
    x_mid2: jax.Array,
    h2_2: jax.Array,
    params: moe_params.MoeParams,
    *,
    top_k: int,
    tm: int,
    interpret: bool,
    axes: tuple[str, ...],
    n_dev: int,
    row_mask: jax.Array | None = None,
    layer: jax.Array | int | None = None,
    routing: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
  """Expert-parallel small-step MoE forward (`n * n_dev <= DECODE_MAX_ROWS`)."""
  n = int(x_mid2.shape[0])
  e_loc = params.num_local_experts
  me = lax.axis_index(axes)
  n_all = n * n_dev
  h_all, idx, w = gather_rep_inputs(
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
  cap_loc = decode_capacity(n_all, top_k, e_loc)
  rank, padded, out_off, slot_kn = decode_local_layout(
      idx, me * e_loc, e_loc, cap_loc
  )
  ys_loc = moe_decode_ffn(
      h_all,
      rank,
      padded,
      out_off,
      params.w_gate,
      params.w_up,
      params.w_down,
      cap_loc=cap_loc,
      tm=tm,
      interpret=interpret,
      layer=layer,
  )
  y_part = _gather_slots(ys_loc, slot_kn, top_k, n_all)
  y_mine = lax.psum_scatter(y_part, axes, scatter_dimension=1, tiled=True)
  return combine_lib.combine(x_mid2, y_mine, w, interpret=interpret)
