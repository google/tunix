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
"""Grouped expert FFN: one Pallas program per expert, weights resident.

Contract (MoE item M2): for every row `x` routed to expert `e`,
`g = x . Wg_e`, `u = x . Wu_e` (full-K f32 dots), `act = bf16(g * sigmoid(g)
* u)`, `y = bf16(act . Wd_e)` (full-K f32 dot). The same `wdot` and the same
rounding points as the dense layer's gate / up / down stages, so a row's
result does not depend on the rows it shares a tile with, on the tile size,
or on the rank that runs the expert.

Schedule: expert `e`'s rows sit in `S` contiguous **segments** of the input
buffer (one per source device under expert parallelism, one without), each
starting and ending on an `ALIGN`-row boundary (`dispatch.py`). The program
of expert `e` has its three matrices in VMEM (its own fetch for the first
expert of a core, otherwise prefetched by the previous program into the other
slot of a 2-deep weight ring), then walks the segments
as one virtual row range in `tm`-row tiles through a 2-deep input ring and a
2-deep output ring. A tile that spans several segments is moved as one
dynamic-size DMA per segment (`tile_pieces`), so only the expert's last tile
carries stale rows, nothing outside the segments is read or written, and no
padded copy of the rows exists. The grid is `(cores, experts per core)`: a
`'parallel'` core axis with a balanced expert permutation, and an
`'arbitrary'` walk of each core's experts so the weight prefetch is ordered.

Fused return (`expert_ffn(ret=)`, expert parallelism on TPU): the segments
are the rows each source device sent, and instead of writing a tile next to
its inputs the kernel sends every piece of it straight to the row range of
the device that sent it (a local DMA for its own rows, remote DMAs for the
others), while it computes the following tiles. No separate return exchange
runs. Every row still has exactly one writer and nothing is added on arrival,
so this moves rows and never changes them.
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

TM = 256  # rows per tile (schedule)
ALIGN = dispatch.ALIGN

# Row buckets of a tile: a tile with few valid rows (an expert's last tile)
# computes the smallest of `tm, tm / 2, ..., tm / 2**(ROW_BUCKETS - 1)` rows
# that covers them instead of all `tm`. Schedule only: every dot is full-K per
# row, so a row's bits do not depend on the rows computed with it. Each bucket
# is one more compiled copy of the tile body.
ROW_BUCKETS: int = 3


def row_buckets(tm: int) -> tuple[int, ...]:
  """Ascending row counts a `tm`-row tile may compute (`ALIGN` multiples)."""
  sizes = [tm]
  while len(sizes) < ROW_BUCKETS and sizes[-1] % (2 * ALIGN) == 0:
    sizes.append(sizes[-1] // 2)
  return tuple(reversed(sizes))


# Return the owners' results to the senders from inside the expert kernels
# (`expert_ffn_back`, `moe_bwd.expert_bwd_back`) instead of a separate
# exchange after them. TPU only; schedule only: the tests compare both ways
# bit for bit, outputs and gradients.
FUSED_RETURN: bool = True

# Output tiles in flight: a tile's slot is reused once its DMAs have left.
_Y_RING = 3


@dataclasses.dataclass(frozen=True)
class Return:
  """Where an owner's expert outputs go back to (`expert_ffn(ret=)`).

  Attributes:
    start: `[E_local, n_dev]` int32 first row, in device `s`'s output, of the
      results of the rows `s` sent for local expert `le` (`EpPlan.back_start`).
    padded: `[n_dev, E]` int32 padded rows every device sends each global expert
      (`EpPlan.padded`), identical on every device.
    me: `[]` int32 this device's index along `axes`.
    axes: The mesh axes the devices are enumerated over (row-major).
    rows: Row count of every device's output.
  """

  start: jax.Array
  padded: jax.Array
  me: jax.Array
  axes: tuple[str, ...]
  rows: int


def core_perm(nts: jax.Array, n_cores: int) -> jax.Array:
  """`[..., n_cores, E / n_cores]` experts each core walks, in order.

  Experts by descending tile count `nts [..., E]`, dealt to the cores in snake
  order: the cores get balanced work and each walks a known sequence.
  """
  per_core = int(nts.shape[-1]) // n_cores
  order = jnp.argsort(-nts, axis=-1, stable=True).astype(jnp.int32)
  perm = order.reshape(*nts.shape[:-1], per_core, n_cores)
  flip = (jnp.arange(per_core) % 2 == 1)[:, None]
  return jnp.swapaxes(jnp.where(flip, perm[..., ::-1], perm), -1, -2)


def strip_rows(tm: int, n_seg: int) -> int:
  """Rows a fused-return tile takes from each source (0: the packed walk).

  A tile takes an equal strip of rows from every source device instead of
  walking the sources one after the other, so every output tile is sent to
  all devices at once. Whole tiles bound for one device use one link at a
  time and the sends fall behind the compute (4 x v5p, 128 MiB per device:
  1.49 ms against 0.86 ms for tiles split over the devices; training-shape
  forward 3.26 ms against 3.03 ms). Tiles too small to split stay packed.
  """
  if tm % (n_seg * ALIGN) == 0:
    return tm // n_seg
  return 0


def walk_tiles(seg_len: jax.Array, tm: int, strip: int) -> jax.Array:
  """`[...]` tiles an expert with segment lengths `seg_len [..., S]` walks.

  Packed walk (`strip == 0`): the segments back to back in `tm`-row tiles.
  Strip walk: `strip` rows of every segment per tile, until the longest
  segment ends.
  """
  if strip:
    return (jnp.max(seg_len, axis=-1) + strip - 1) // strip
  return (jnp.sum(seg_len, axis=-1) + tm - 1) // tm


def _returned_rows(
    ret: Return, e_local: int, n_cores: int, tm: int, strip: int
):
  """`[n_cores, n_dev]` rows core `c` of device `p` returns to this device.

  A core waits for exactly the rows the same core of its peers sends it.
  Which core of an owner runs an expert follows from the owner's tile counts
  (`core_perm`), and those follow from the replicated sizes, so every device
  derives every owner's assignment with the owner's own arithmetic. This
  device's own rows come back by local DMAs and are not counted.
  """
  n_dev = int(ret.padded.shape[0])
  per_owner = ret.padded.reshape(n_dev, n_dev, e_local)  # [source, owner, le]
  nts = walk_tiles(jnp.moveaxis(per_owner, 0, -1), tm, strip)
  perm = core_perm(nts, n_cores)  # [owner, n_cores, per_core]
  mine = lax.dynamic_index_in_dim(per_owner, ret.me, axis=0, keepdims=False)
  mine = jnp.broadcast_to(mine[:, None, :], (n_dev, n_cores, e_local))
  rows = jnp.sum(jnp.take_along_axis(mine, perm, axis=-1), axis=-1)
  rows = jnp.where((jnp.arange(n_dev) == ret.me)[:, None], 0, rows)
  return rows.T.astype(jnp.int32)


def return_tables(
    ret: Return, e_local: int, n_seg: int, n_cores: int, tm: int, strip: int
):
  """The fused return's remote-DMA device axis and its kernel tables.

  Returns:
    `(dev_axis, [back_start, returned, me])`: `[E_local, n_dev]` first output
    row of every segment in its sender's output, `[n_cores, n_dev]` rows each
    core receives from every device (`_returned_rows`), and `[1]` this device.
  """
  if tuple(ret.padded.shape) != (n_seg, n_seg * e_local):
    raise ValueError(
        f'fused return: one segment per device, got {n_seg} segments and'
        f' sizes {ret.padded.shape}'
    )
  dev_axis = ret.axes[0] if len(ret.axes) == 1 else tuple(ret.axes)
  tables = [
      ret.start.astype(jnp.int32),
      _returned_rows(ret, e_local, n_cores, tm, strip),
      jnp.reshape(ret.me.astype(jnp.int32), (1,)),
  ]
  return dev_axis, tables


def sync_megacores(core_sem, c, n_cores: int) -> None:
  """Synchronizes local Megacore tensor cores after XLA's global entry barrier.

  XLA:TPU's default global entry barrier performs the cross-chip join on the
  primary core without a trailing megacore barrier, so on Megacore TPUs (e.g.
  v5p, 2 cores/chip) secondary cores can advance past the global barrier and
  issue remote DMAs into peer HBM before peer chips enter the kernel. Calling
  this at `j == 0` holds all local cores until core 0 exits the global entry
  barrier (after which every chip's cores have entered).

  Args:
    core_sem: Regular Pallas semaphore shared across the chip's Megacore cores.
    c: Current Megacore index (`pl.program_id(0)`).
    n_cores: Number of Megacore tensor cores in the kernel grid.
  """
  if n_cores <= 1:
    return
  for target in range(n_cores):

    @pl.when(c != target)
    def _(target=target):
      pl.semaphore_signal(core_sem, 1, core_index=jnp.int32(target))

  pl.semaphore_wait(core_sem, n_cores - 1)


def wait_returned(out_hbm, returned_ref, c, dev_axis, send_sem, recv_sem):
  """Blocks until the rows the same core of every peer returns have landed.

  Run by the last program of core `c`: after it the output is complete. This
  device's own column of `returned_ref` is 0 (its rows return locally).
  """
  for dev in range(int(returned_ref.shape[1])):
    rows_in = pl.multiple_of(returned_ref[c, dev], ALIGN)
    landing = out_hbm.at[pl.ds(0, rows_in)]
    incoming = pltpu.make_async_remote_copy(
        landing,
        landing,
        send_sem,
        recv_sem,
        device_id={dev_axis: jnp.int32(dev)},
    )
    pl.when(rows_in > 0)(incoming.wait_recv)


def segment_offsets(seg_len: jax.Array) -> jax.Array:
  """`[E, S + 1]` exclusive prefix of the row counts of `[E, S]` segments."""
  e = int(seg_len.shape[0])
  return jnp.concatenate(
      [
          jnp.zeros((e, 1), jnp.int32),
          jnp.cumsum(seg_len, axis=1).astype(jnp.int32),
      ],
      axis=1,
  )


def check_segments(
    seg_start: jax.Array, seg_len: jax.Array, n_experts: int, tm: int
) -> int:
  """Validates the static segment geometry; returns `S`."""
  if tm <= 0 or tm % ALIGN:
    raise ValueError(f'tm={tm} must be a positive multiple of {ALIGN}')
  if seg_start.shape != seg_len.shape or seg_start.ndim != 2:
    raise ValueError('seg_start / seg_len must be [E_local, S] int32')
  if int(seg_start.shape[0]) != n_experts:
    raise ValueError('one segment row per local expert')
  return int(seg_start.shape[1])


def tile_rows(off_ref, e, i, n_seg: int, tm: int):
  """Valid rows of expert `e`'s `i`-th tile (scalar, `ALIGN`-aligned, `> 0`)."""
  return pl.multiple_of(jnp.minimum(tm, off_ref[e, n_seg] - i * tm), ALIGN)


def tile_pieces(start_ref, off_ref, e, i, n_seg: int, tm: int):
  """The `(src_start, dst_off, rows)` pieces of expert `e`'s `i`-th tile.

  Tiles walk the expert's segments as one virtual row range `[0, total)`, so a
  tile may span several segments: one piece per segment, `rows == 0` for the
  segments it misses. `src_start` indexes the segment buffer, `dst_off` the
  tile; all three are scalars and multiples of `ALIGN`.
  """
  lo_t = i * tm
  pieces = []
  for s in range(n_seg):
    lo = jnp.maximum(lo_t, off_ref[e, s])
    hi = jnp.minimum(lo_t + tm, off_ref[e, s + 1])
    rows = jnp.maximum(hi - lo, 0)
    src = start_ref[e, s] + (lo - off_ref[e, s])
    pieces.append((
        pl.multiple_of(src, ALIGN),
        pl.multiple_of(lo - lo_t, ALIGN),
        pl.multiple_of(rows, ALIGN),
    ))
  return pieces


class _TileCopy:
  """The DMAs of one row tile: a piece per segment the tile spans."""

  def __init__(self, copies):
    self._copies = copies  # [(rows, copy)]

  def start(self):
    for rows, cp in self._copies:
      pl.when(rows > 0)(cp.start)

  def wait(self):
    for rows, cp in self._copies:
      pl.when(rows > 0)(cp.wait)


def tile_in_copy(hbm_ref, buf_ref, pieces, sem, *, interpret) -> _TileCopy:
  """Segment rows `hbm_ref` -> tile `buf_ref` for the tile's `pieces`."""
  return _TileCopy([
      (
          rows,
          row_copy(hbm_ref, src, buf_ref, dst, rows, sem, interpret=interpret),
      )
      for src, dst, rows in pieces
  ])


def tile_out_copy(buf_ref, hbm_ref, pieces, sem, *, interpret) -> _TileCopy:
  """Tile `buf_ref` -> segment rows `hbm_ref` for the tile's `pieces`."""
  return _TileCopy([
      (
          rows,
          row_copy(buf_ref, dst, hbm_ref, src, rows, sem, interpret=interpret),
      )
      for src, dst, rows in pieces
  ])


def strip_pieces(start_ref, off_ref, e, i, n_seg: int, strip: int):
  """The `(src_start, dst_off, rows)` pieces of tile `i` of the strip walk.

  Tile `i` takes rows `[i * strip, (i + 1) * strip)` of every segment of
  expert `e` (fewer or none once a segment ends) and packs them back to back,
  so the tile's valid rows are its first `dst_off + rows` of the last piece.
  """
  pieces = []
  at = jnp.int32(0)
  for s in range(n_seg):
    seg = off_ref[e, s + 1] - off_ref[e, s]
    rows = jnp.clip(seg - i * strip, 0, strip)
    pieces.append((
        pl.multiple_of(start_ref[e, s] + i * strip, ALIGN),
        pl.multiple_of(at, ALIGN),
        pl.multiple_of(rows, ALIGN),
    ))
    at = at + rows
  return pieces


class _ReturnCopy:
  """The DMAs of one output tile back to the devices that sent its rows."""

  def __init__(self, copies):
    self._copies = copies  # [(live, start, wait)]

  def start(self):
    for live, start, _ in self._copies:
      pl.when(live)(start)

  def wait(self):
    for live, _, wait in self._copies:
      pl.when(live)(wait)


def tile_return_copy(
    buf_ref, hbm_ref, pieces, me, dev_axis, loc_sem, send_sem, recv_sem
) -> _ReturnCopy:
  """Tile `buf_ref` -> the senders' outputs.

  Piece `s` holds rows of device `s` and lands in that device's output
  (`hbm_ref` there): `pieces` are taken over the return starts, so a piece's
  first element is its row in that output. Device `me`'s own piece is a local
  DMA, the others are remote.
  """
  copies = []
  for s, (dst, off, rows) in enumerate(pieces):
    src = buf_ref.at[pl.ds(off, rows)]
    tgt = hbm_ref.at[pl.ds(dst, rows)]
    local = pltpu.make_async_copy(src, tgt, loc_sem)
    remote = pltpu.make_async_remote_copy(
        src, tgt, send_sem, recv_sem, device_id={dev_axis: jnp.int32(s)}
    )
    live = rows > 0
    copies.append((jnp.logical_and(live, me == s), local.start, local.wait))
    copies.append(
        (jnp.logical_and(live, me != s), remote.start, remote.wait_send)
    )
  return _ReturnCopy(copies)


class _ChunkedCopy:
  """Interpret-mode stand-in for a dynamic-size row DMA.

  The HLO interpreter cannot slice a ref with a traced size, so the copy is
  done synchronously as `rows // ALIGN` static `ALIGN`-row DMAs (`start`
  completes the transfer, `wait` is a no-op). TPU builds never use it.
  """

  def __init__(self, src_ref, src_start, dst_ref, dst_start, rows, sem):
    self._args = (src_ref, src_start, dst_ref, dst_start, rows, sem)

  def start(self):
    src_ref, src_start, dst_ref, dst_start, rows, sem = self._args

    def body(c, carry):
      off = pl.multiple_of(c * ALIGN, ALIGN)
      cp = pltpu.make_async_copy(
          src_ref.at[pl.ds(src_start + off, ALIGN)],
          dst_ref.at[pl.ds(dst_start + off, ALIGN)],
          sem,
      )
      cp.start()
      cp.wait()
      return carry

    lax.fori_loop(0, rows // ALIGN, body, 0)

  def wait(self):
    pass


def row_copy(src_ref, src_start, dst_ref, dst_start, rows, sem, *, interpret):
  """`rows` rows (dynamic, `ALIGN`-aligned) `src_ref[src_start:]` -> `dst_ref[dst_start:]`."""
  if interpret:
    return _ChunkedCopy(src_ref, src_start, dst_ref, dst_start, rows, sem)
  return pltpu.make_async_copy(
      src_ref.at[pl.ds(src_start, rows)],
      dst_ref.at[pl.ds(dst_start, rows)],
      sem,
  )


def check_tables(
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    d: int,
    lsel: bool,
) -> tuple[int, int]:
  """`(E_local, F)` of the expert tables; checks layer axis and shapes."""
  if w_gate.ndim != 3 + int(lsel):
    axis = 'with a leading layer axis' if lsel else '(no layer axis)'
    raise ValueError(f'expert tables {w_gate.shape} must be [E, D, F] {axis}')
  e_local, d_w, f = map(int, w_gate.shape[-3:])
  want_down = tuple(w_gate.shape[:-2]) + (f, d)
  if (
      d_w != d
      or tuple(w_up.shape) != tuple(w_gate.shape)
      or tuple(w_down.shape) != want_down
  ):
    raise ValueError(
        f'expert table shape mismatch for D={d}: w_gate={w_gate.shape}, '
        f'w_up={w_up.shape}, w_down={w_down.shape}'
    )
  return e_local, f


def megacore(e_local: int, interpret: bool) -> tuple[int, int]:
  """The megacore grid of an expert kernel.

  A static core axis with a balanced expert permutation (`core_perm`), so
  each core walks its experts in a known sequence. One core in interpret mode
  and when the experts do not split evenly over the cores.

  Args:
    e_local: Local experts.
    interpret: Pallas interpret mode.

  Returns:
    `(cores, experts per core)`.
  """
  n_cores = 1 if interpret else int(pltpu.get_tpu_info().num_cores)
  if e_local % n_cores:
    n_cores = 1
  return n_cores, e_local // n_cores


def vmem_limit(interpret: bool) -> int | None:
  """`vmem_limit_bytes` of an expert kernel: all of VMEM on TPU."""
  if interpret:
    return None
  return pltpu.get_tpu_info().vmem_capacity_bytes


class ExpertWalk:
  """Grid program `(c, j)` of a core's walk over its experts.

  Program `(c, j)` runs expert `e = perm[c, j]` (`nt` tiles) with its three
  matrices in slot `j % 2` of a 2-deep VMEM weight ring. The first expert of
  a core fetches its own weights; every later one was prefetched by its
  predecessor while that one computed. Empty experts are neither fetched nor
  waited for, on both sides.

  Attributes:
    c: Core (grid axis 0).
    j: Position in the core's expert sequence (grid axis 1).
    e: The local expert this program runs.
    slot: Its slot of the weight ring.
    nt: Its tile count.
  """

  def __init__(
      self, perm_ref, nt_ref, per_core: int, w_hbm, w_vmem, wsem, layer_ref=None
  ):
    """Reads the program's coordinates.

    Args:
      perm_ref: `[cores, per_core]` int32 expert of every program.
      nt_ref: `[E_local]` int32 tiles of every expert.
      per_core: Experts per core.
      w_hbm: `(w_gate, w_up, w_down)` tables in HBM.
      w_vmem: Their `[2, ...]` VMEM rings.
      wsem: `[2, 3]` DMA semaphores of the rings.
      layer_ref: `[1]` int32 layer of stacked `[L, ...]` tables, if stacked.
    """
    if layer_ref is not None:  # layer `layer_ref[0]` of the stacked tables
      li = layer_ref[0]
      w_hbm = tuple(w.at[li] for w in w_hbm)
    self._perm_ref, self._nt_ref, self._per_core = perm_ref, nt_ref, per_core
    self._w_hbm, self._w_vmem, self._wsem = w_hbm, w_vmem, wsem
    self.c = pl.program_id(0)
    self.j = pl.program_id(1)
    self.e = perm_ref[self.c, self.j]
    self.slot = lax.rem(self.j, 2)
    self.nt = nt_ref[self.e]

  def copies(self, e, slot):
    """The DMAs of expert `e`'s three matrices into ring slot `slot`."""
    return tuple(
        pltpu.make_async_copy(hbm.at[e], vmem.at[slot], self._wsem.at[slot, n])
        for n, (hbm, vmem) in enumerate(zip(self._w_hbm, self._w_vmem))
    )

  def start(self, first=()):
    """Starts this program's weight DMAs.

    Its own weights when it is the first of its core (with the copies in
    `first`, which a core needs once), and the next expert's prefetch.

    Args:
      first: Copies the first program of a core starts before its weights.
    """
    c, j = self.c, self.j

    @pl.when(jnp.logical_and(j == 0, self.nt > 0))
    def _():
      for cp in (*first, *self.copies(self.e, self.slot)):
        cp.start()

    @pl.when(j + 1 < self._per_core)
    def _():
      e_next = self._perm_ref[c, j + 1]

      @pl.when(self._nt_ref[e_next] > 0)
      def _():
        for cp in self.copies(e_next, 1 - self.slot):
          cp.start()

  def wait(self):
    """Waits for this expert's weights; returns their `(gate, up, down)` refs."""
    for cp in self.copies(self.e, self.slot):
      cp.wait()
    return tuple(vmem.at[self.slot] for vmem in self._w_vmem)


@dataclasses.dataclass(frozen=True)
class _Static:
  """Trace-time constants of one `expert_ffn` kernel.

  Attributes:
    n_seg: Segments per expert.
    tm: Rows per tile.
    strip: Rows a tile takes from each segment (0: the packed walk).
    n_cores: Megacore tensor cores in the grid.
    per_core: Experts per core.
    buckets: Row counts a tile may compute (`row_buckets`).
    lsel: The tables are stacked over layers.
    fused: The kernel returns its tiles to the senders (`Return`).
    dev_axis: Remote-DMA device axis of the fused return.
    interpret: Pallas interpret mode.
  """

  n_seg: int
  tm: int
  strip: int
  n_cores: int
  per_core: int
  buckets: tuple[int, ...]
  lsel: bool
  fused: bool
  dev_axis: str | tuple[str, ...] | None
  interpret: bool


class _Program:
  """Grid program `(core, j)` of `expert_ffn`: one expert, tile by tile."""

  def __init__(self, st: _Static, refs):
    refs = list(refs)
    perm_ref, self._start_ref, self._off_ref, nt_ref = refs[:4]
    refs = refs[4:]
    layer_ref = refs.pop(0) if st.lsel else None
    # Fused return: the `(back_start, returned, me)` tables (`return_tables`).
    self._ret = (refs.pop(0), refs.pop(0), refs.pop(0)) if st.fused else None
    (
        self._xs_hbm,
        wg_hbm,
        wu_hbm,
        wd_hbm,
        self._ys_hbm,
        wg_ref,
        wu_ref,
        wd_ref,
        self._xbuf,
        self._ybuf,
        wsem,
        self._xsem,
        self._ysem,
        *self._ret_sems,
    ) = refs
    self._st = st
    self._walk = ExpertWalk(
        perm_ref,
        nt_ref,
        st.per_core,
        (wg_hbm, wu_hbm, wd_hbm),
        (wg_ref, wu_ref, wd_ref),
        wsem,
        layer_ref,
    )

  def pieces(self, i, starts):
    """Tile `i`'s pieces over the segment starts `starts` (in or out)."""
    st, e = self._st, self._walk.e
    if st.strip:
      return strip_pieces(starts, self._off_ref, e, i, st.n_seg, st.strip)
    return tile_pieces(starts, self._off_ref, e, i, st.n_seg, st.tm)

  def valid_rows(self, i):
    """Valid rows of tile `i` (its first rows)."""
    st = self._st
    if st.strip:
      _, at, rows = self.pieces(i, self._start_ref)[-1]
      return pl.multiple_of(at + rows, ALIGN)
    return tile_rows(self._off_ref, self._walk.e, i, st.n_seg, st.tm)

  def xcopy(self, i, slot):
    """Input tile `i` -> ring slot `slot`."""
    return tile_in_copy(
        self._xs_hbm,
        self._xbuf.at[slot],
        self.pieces(i, self._start_ref),
        self._xsem.at[slot],
        interpret=self._st.interpret,
    )

  def ycopy(self, i, slot):
    """Output tile `i` out of ring slot `slot`: in place or to the senders."""
    if self._ret is None:
      return tile_out_copy(
          self._ybuf.at[slot],
          self._ys_hbm,
          self.pieces(i, self._start_ref),
          self._ysem.at[slot],
          interpret=self._st.interpret,
      )
    back_ref, _, me_ref = self._ret
    send_sem, recv_sem, _ = self._ret_sems
    return tile_return_copy(
        self._ybuf.at[slot],
        self._ys_hbm,
        self.pieces(i, back_ref),
        me_ref[0],
        self._st.dev_axis,
        self._ysem.at[slot],
        send_sem.at[slot],
        recv_sem,
    )

  def tile(self, weights, i, carry):
    """Tile `i`: prefetch the next input, compute, send the output."""
    wg, wu, wd = weights
    nt, interpret = self._walk.nt, self._st.interpret
    slot = lax.rem(i, 2)
    yslot = lax.rem(i, _Y_RING)

    @pl.when(i + 1 < nt)
    def _():
      self.xcopy(i + 1, 1 - slot).start()

    self.xcopy(i, slot).wait()
    valid = self.valid_rows(i)
    lo = 0
    for rows in self._st.buckets:  # the smallest bucket covering the valid rows

      @pl.when(jnp.logical_and(valid > lo, valid <= rows))
      def _(rows=rows):
        # Rows past the tile's count are stale; rows are independent.
        x = self._xbuf[slot, pl.ds(0, rows)]
        g = full_k_dot.wdot(x, wg[...], interpret=interpret)
        u = full_k_dot.wdot(x, wu[...], interpret=interpret)
        act = (g * jax.nn.sigmoid(g) * u).astype(jnp.bfloat16)
        y = full_k_dot.wdot(act, wd[...], interpret=interpret)

        @pl.when(i >= _Y_RING)
        def _():  # the slot's previous tile has left
          self.ycopy(i - _Y_RING, yslot).wait()

        self._ybuf[yslot, pl.ds(0, rows)] = y.astype(jnp.bfloat16)

      lo = rows
    self.ycopy(i, yslot).start()
    return carry

  def run(self):
    """The program: weights, then the expert's tiles, then the last sends."""
    st, walk = self._st, self._walk
    if self._ret is not None:
      _, _, core_sem = self._ret_sems

      @pl.when(walk.j == 0)
      def _():
        sync_megacores(core_sem, walk.c, st.n_cores)

    nt = walk.nt
    walk.start()

    @pl.when(nt > 0)
    def _():
      self.xcopy(0, 0).start()
      weights = walk.wait()
      lax.fori_loop(0, nt, functools.partial(self.tile, weights), 0)
      for back in range(_Y_RING):  # the expert's last tiles have left

        @pl.when(nt > back)
        def _(back=back):
          last = nt - 1 - back
          self.ycopy(last, lax.rem(last, _Y_RING)).wait()

    if self._ret is not None:
      send_sem, recv_sem, _ = self._ret_sems

      # This core's last program returns once the rows the same core of every
      # peer sends this device have landed.
      @pl.when(walk.j == st.per_core - 1)
      def _():
        wait_returned(
            self._ys_hbm,
            self._ret[1],
            walk.c,
            st.dev_axis,
            send_sem.at[0],
            recv_sem,
        )


def expert_ffn(
    xs: jax.Array,
    seg_start: jax.Array,
    seg_len: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    *,
    tm: int = TM,
    interpret: bool = False,
    layer: jax.Array | int | None = None,
    ret: Return | None = None,
) -> jax.Array:
  """`ys [R, D] bf16` of `xs [R, D] bf16` rows grouped in expert segments.

  Args:
    xs: `[R, D]` bf16 rows; expert `e`'s rows are the `S` segments
      `[seg_start[e, s], seg_start[e, s] + seg_len[e, s])`.
    seg_start: `[E_local, S]` int32 segment starts (multiples of `ALIGN`).
    seg_len: `[E_local, S]` int32 segment lengths (multiples of `ALIGN`, may be
      0). Segments of different experts must not overlap.
    w_gate: `[E_local, D, F]` bf16 (with `layer`: `[L, E_local, D, F]`).
    w_up: `[E_local, D, F]` bf16.
    w_down: `[E_local, F, D]` bf16.
    tm: Rows per tile (multiple of `ALIGN`).
    interpret: Pallas interpret mode.
    layer: int32 scalar: the tables are stacked over layers and the kernel DMAs
      layer `layer`'s experts (a JAX-level layer loop compiles one kernel; no
      per-layer table slice is materialized).
    ret: Fused return (TPU): segment `s` holds the rows device `s` sent, and
      every result goes to device `s`'s output instead of this device's.

  Returns:
    `[R, D]` bf16: expert outputs on the segment rows, undefined elsewhere.
    With `ret`, `[ret.rows, D]`: the results of the rows this device sent, at
    `ret.start` of their owners; undefined elsewhere.
  """
  r, d = map(int, xs.shape)
  lsel = layer is not None
  e_local, f = check_tables(w_gate, w_up, w_down, d, lsel)
  n_seg = check_segments(seg_start, seg_len, e_local, tm)
  bf16 = jnp.bfloat16
  n_cores, per_core = megacore(e_local, interpret)
  ret_args = []
  dev_axis = None
  strip = 0
  if ret is not None:
    if interpret:
      raise ValueError('the fused return needs TPU devices')
    strip = strip_rows(tm, n_seg)
    dev_axis, ret_args = return_tables(ret, e_local, n_seg, n_cores, tm, strip)
  off = segment_offsets(seg_len)
  nts = walk_tiles(seg_len, tm, strip).astype(jnp.int32)
  st = _Static(
      n_seg=n_seg,
      tm=tm,
      strip=strip,
      n_cores=n_cores,
      per_core=per_core,
      buckets=row_buckets(tm),
      lsel=lsel,
      fused=ret is not None,
      dev_axis=dev_axis,
      interpret=interpret,
  )
  out_rows = r if ret is None else ret.rows
  return_sems = []
  if st.fused:
    return_sems = [
        pltpu.SemaphoreType.DMA((_Y_RING,)),  # remote sends
        pltpu.SemaphoreType.DMA,  # remote receives
        pltpu.SemaphoreType.REGULAR,  # post-entry-barrier megacore sync
    ]
  layer_arg = [jnp.reshape(jnp.asarray(layer, jnp.int32), (1,))] if lsel else []
  any_spec = pl.BlockSpec(memory_space=pl.ANY)
  return pl.pallas_call(
      lambda *refs: _Program(st, refs).run(),
      out_shape=jax.ShapeDtypeStruct((out_rows, d), bf16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=4 + len(layer_arg) + len(ret_args),
          grid=(n_cores, per_core),
          in_specs=[any_spec, any_spec, any_spec, any_spec],
          out_specs=any_spec,
          scratch_shapes=[
              pltpu.VMEM((2, d, f), bf16),  # W_gate ring (this / next expert)
              pltpu.VMEM((2, d, f), bf16),  # W_up ring
              pltpu.VMEM((2, f, d), bf16),  # W_down ring
              pltpu.VMEM((2, tm, d), bf16),  # row tiles in
              pltpu.VMEM((_Y_RING, tm, d), bf16),  # row tiles out
              pltpu.SemaphoreType.DMA((2, 3)),
              pltpu.SemaphoreType.DMA((2,)),
              pltpu.SemaphoreType.DMA((_Y_RING,)),
              *return_sems,
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'arbitrary'),
          vmem_limit_bytes=vmem_limit(interpret),
          shape_invariant_numerics=True,
      ),
      interpret=interpret,
      name=(
          f'zerotim_moe_ffn_e{e_local}_s{n_seg}_d{d}_f{f}_tm{tm}'
          f'{"_lsel" if lsel else ""}{"_ret" if st.fused else ""}'
      ),
  )(
      core_perm(nts, n_cores),
      seg_start.astype(jnp.int32),
      off,
      nts,
      *layer_arg,
      *ret_args,
      xs.astype(bf16),
      w_gate.astype(bf16),
      w_up.astype(bf16),
      w_down.astype(bf16),
  )


def expert_ffn_back(
    recv: jax.Array,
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
    layer: jax.Array | int | None = None,
) -> jax.Array:
  """`[send_max, D]` expert outputs of this device's rows, in its send layout.

  Every owner runs `expert_ffn` on the rows it received (`recv`, laid out by
  `plan`) and the results return to the devices that sent the rows: sent by
  the expert kernel itself tile by tile (`FUSED_RETURN`, TPU), or by a
  separate exchange after it (`dispatch.collect`). Same rows either way.

  Args:
    recv: `[recv_max, D]` bf16 rows this owner received (`dispatch.dispatch`).
    plan: The exchange plan the rows were dispatched with.
    me: `[]` int32 this device's index along `axes`.
    send_max: Row count of every device's send layout.
    axes: The mesh axes the devices are enumerated over (row-major).
    w_gate: `[E_local, D, F]` bf16 (with `layer`: `[L, E_local, D, F]`).
    w_up: `[E_local, D, F]` bf16.
    w_down: `[E_local, F, D]` bf16.
    tm: Rows per tile (multiple of `ALIGN`).
    interpret: Pallas interpret mode.
    layer: int32 scalar layer of stacked tables (`expert_ffn`).

  Returns:
    `[send_max, D]` bf16: the expert outputs on this device's sent rows,
    undefined elsewhere.
  """
  fused = FUSED_RETURN and not interpret
  ret = Return(plan.back_start, plan.padded, me, tuple(axes), send_max)
  ys = expert_ffn(
      recv,
      plan.seg_start,
      plan.seg_len,
      w_gate,
      w_up,
      w_down,
      tm=tm,
      interpret=interpret,
      layer=layer,
      ret=ret if fused else None,
  )
  if fused:
    return ys
  return dispatch.collect(ys, plan, me, send_max, axes, interpret=interpret)
