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
"""Token dispatch layouts of the MoE block (pure data movement, no bits).

The sender groups its `n * K` routed rows by global expert, every group padded
to a multiple of `ALIGN` rows (zero rows), in **one** gather
(`send_rows`). Because global experts are owned in contiguous ranges, the
groups bound for one destination device are contiguous, so a single
exchange (`exchange_rows`: one remote DMA per destination) moves them and the
owner receives, per source, its local experts' padded groups back to back. The
expert kernels walk those
`(local expert, source)` segments in place with dynamic-size DMAs (starts and
lengths are multiples of `ALIGN`): no scatter, no re-sort and no buffer of
the worst-case receive size is ever touched on the owner. The results come
back in the sender's layout and one gather (`gather_slots`) orders them
`[K, n, D]` for `combine`.

Everything here is index arithmetic and row movement; it carries no
arithmetic on activations, so `EP=1 == EP=n` bit for bit and the layout can
change freely (schedule, not contract).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import model_contracts

ALIGN = 16  # bf16 sublane tile: dynamic-size DMA starts / lengths


def send_capacity(n: int, top_k: int, n_experts: int) -> int:
  """Static row count of the sender's padded, expert-grouped buffer."""
  return model_contracts.round_up(n * top_k + n_experts * (ALIGN - 1), ALIGN)


def worst_recv_capacity(n: int, top_k: int, e_loc: int, n_dev: int) -> int:
  """Receive rows if every source routed every entry to this owner."""
  per_src = n * min(top_k, e_loc) + e_loc * (ALIGN - 1)
  return model_contracts.round_up(n_dev * per_src, ALIGN)


# The owner's receive buffer is sized for a balanced routing with headroom
# (`RECV_CAPACITY_FACTOR x` the balanced `n * K` rows, never below
# `RECV_CAPACITY_MIN_ROWS`, never above the worst case) instead of the worst
# case (`n_dev x` balanced): the zero fill, the exchange's output handling and
# the passes over the buffer all scale with its static size (measured: ~25% of
# a training-shape forward at the worst case). An exchange that does not fit
# is not clamped silently: the step's output is poisoned with NaN (`ep_plan`,
# `nan_on_overflow`). Identical padding rows all route to the same experts
# and eat one owner's capacity: mask them (`moe_block(row_mask=)`). `None`
# restores the worst case.
RECV_CAPACITY_FACTOR: float | None = 2.0
RECV_CAPACITY_MIN_ROWS: int = 16384


def recv_capacity(n: int, top_k: int, e_loc: int, n_dev: int) -> int:
  """Static row count of the owner's receive buffer."""
  worst = worst_recv_capacity(n, top_k, e_loc, n_dev)
  if RECV_CAPACITY_FACTOR is None:
    return worst
  cap = int(RECV_CAPACITY_FACTOR * n * top_k) + n_dev * e_loc * (ALIGN - 1)
  cap = max(cap, RECV_CAPACITY_MIN_ROWS)
  return min(worst, model_contracts.round_up(cap, ALIGN))


def _prefix(sizes: jax.Array) -> jax.Array:
  """`[G + 1]` exclusive prefix sums of `[G]` sizes (int32)."""
  return jnp.concatenate(
      [jnp.zeros((1,), jnp.int32), jnp.cumsum(sizes).astype(jnp.int32)]
  )


def mask_h(h2_2: jax.Array, row_mask: jax.Array | None) -> jax.Array:
  """`h2_2 [n, D]` cast to bf16 with masked (`False`) rows zeroed."""
  h = h2_2.astype(jnp.bfloat16)
  if row_mask is None:
    return h
  return jnp.where(row_mask[:, None], h, jnp.zeros((), jnp.bfloat16))


def mask_routing(
    idx: jax.Array, row_mask: jax.Array | None, n_experts: int
) -> jax.Array:
  """`idx [n, K]` with every entry of a masked row sent to no expert.

  `n_experts` is `send_layout`'s idle expert id: the entry is not counted, not
  exchanged and reads a `-0.0` expert output, so the row's output is
  `bf16(x_mid)` and its backward cotangents pass straight through `x_mid`.
  """
  if row_mask is None:
    return idx
  return jnp.where(row_mask[:, None], idx, jnp.int32(n_experts))


def mask_weights(w: jax.Array, row_mask: jax.Array | None) -> jax.Array:
  """`w [n, K]` with masked (`False`) rows zeroed.

  Zeroing masked weights keeps `combine`'s `w_k * -0.0 == -0.0` exact even when
  pre-computed `routing=` carries NaN weights on masked rows.
  """
  if row_mask is None:
    return w
  return jnp.where(row_mask[:, None], w, jnp.zeros((), w.dtype))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SendLayout:
  """Where each routed `(row, k)` of one device lives in its send buffer.

  Attributes:
    sizes: `[E]` int32 rows routed to each global expert.
    padded: `[E]` int32 `sizes` rounded up to `ALIGN`.
    offs: `[E + 1]` int32 exclusive prefix of `padded` (group starts).
    slot: `[n * K]` int32 send-buffer slot of flat routed entry `r * K + k`.
    flat_of_slot: `[send_max]` int32 flat entry of each slot; `n * K` on padding
      slots (out of range: zero fill in the gathers).
  """

  # Leaves are arrays (or PartitionSpecs when used as a shard_map spec tree,
  # as `MoeParams`).
  sizes: Any
  padded: Any
  offs: Any
  slot: Any
  flat_of_slot: Any


def _table(values: jax.Array, keys: jax.Array) -> jax.Array:
  """`values[keys]` for a small int32 table `[G]` and many keys `[N]`.

  A one-hot compare-and-reduce fusion: XLA:TPU runs 1-D int32 gathers of
  tens of thousands of indices as row gathers (~140 us each at 32k), while
  the `[N, G]` fusion is a few microseconds for `G <= 128`.
  """
  g = int(values.shape[0])
  ids = jnp.arange(g, dtype=jnp.int32)
  onehot = keys[:, None] == ids[None, :]
  return jnp.sum(jnp.where(onehot, values[None, :], 0), axis=1).astype(
      jnp.int32
  )


def send_layout(
    flat_e: jax.Array, n: int, top_k: int, n_experts: int
) -> SendLayout:
  """Builds the sender layout from the flat expert ids `[n * K]`.

  One stable key/value sort by expert id, small-table lookups as one-hot
  fusions (`_table`), and two permutation gathers (`order[...]` and its
  inverse); no scatters, which XLA:TPU runs far below gather speed.

  Entries with `flat_e == n_experts` are idle (masked rows): they are not
  counted in `sizes`, never sent, and their `slot` is `send_max`, past the
  buffer, so the slot gathers (`gather_slots`) fill `-0.0` for them.
  """
  nk = n * top_k
  send_max = send_capacity(n, top_k, n_experts)
  flat_e = flat_e.astype(jnp.int32)
  sizes = jnp.bincount(flat_e, length=n_experts + 1)[:n_experts].astype(
      jnp.int32
  )
  padded = ((sizes + ALIGN - 1) // ALIGN) * ALIGN
  starts = _prefix(sizes)
  offs = _prefix(padded)
  pos = jnp.arange(nk, dtype=jnp.int32)
  sorted_e, order = lax.sort((flat_e, pos), num_keys=1, is_stable=True)
  # Slot of each sorted position: its group's start plus its rank in it
  # (idle entries sort last; their value here is replaced below).
  slot_sorted = pos + _table(offs[:-1] - starts[:-1], sorted_e)
  # Slot -> flat entry: the group of a slot is the number of group ends at or
  # before it, then the rank inside the group and the sorted position
  # (padding -> `nk`).
  q = jnp.arange(send_max, dtype=jnp.int32)
  grp = jnp.sum((offs[None, 1:] <= q[:, None]).astype(jnp.int32), axis=1)
  grp = jnp.minimum(grp, n_experts - 1)
  valid = q < _table(offs[:-1] + sizes, grp)  # rank < sizes[grp]
  sorted_pos = jnp.minimum(q + _table(starts[:-1] - offs[:-1], grp), nk - 1)
  flat_of_slot = jnp.where(valid, order[sorted_pos], nk)
  # Flat entry -> slot: the inverse permutation of `order` (a second sort)
  # indexes the slot table.
  inv = jnp.argsort(order).astype(jnp.int32)
  slot = jnp.where(flat_e < n_experts, slot_sorted[inv], send_max)
  return SendLayout(sizes, padded, offs, slot, flat_of_slot)


def send_rows(rows: jax.Array, layout: SendLayout) -> jax.Array:
  """`[send_max, D]` of `rows [n, D]` in the padded expert-grouped layout."""
  top_k = int(layout.slot.shape[0]) // int(rows.shape[0])
  row_of_slot = jnp.where(
      layout.flat_of_slot < int(layout.slot.shape[0]),
      layout.flat_of_slot // top_k,
      int(rows.shape[0]),
  )
  return rows.at[row_of_slot].get(mode='fill', fill_value=0)


def send_flat(flat_rows: jax.Array, layout: SendLayout) -> jax.Array:
  """`[send_max, D]` of per-entry rows `[n * K, D]` (slot cotangents)."""
  return flat_rows.at[layout.flat_of_slot].get(mode='fill', fill_value=0)


def gather_slots(
    ys: jax.Array, layout: SendLayout, n: int, top_k: int
) -> jax.Array:
  """`[K, n, D]` per-slot rows out of a buffer in the send layout.

  Idle entries (`slot == send_max`, past the buffer) read a `-0.0` row: the
  combine's `w_k * -0.0 == -0.0` and `x_mid + -0.0 == x_mid` for every bit
  pattern, the same bits the replicated schedule's `-0.0` identity gives.
  """
  d = int(ys.shape[1])
  slot_kn = layout.slot.reshape(n, top_k).T.reshape(-1)
  rows = ys.at[slot_kn].get(mode='fill', fill_value=-0.0)
  return rows.reshape(top_k, n, d)


def local_segments(layout: SendLayout) -> tuple[jax.Array, jax.Array]:
  """`(seg_start, seg_len)` `[E, 1]` of the single-device expert groups."""
  return layout.offs[:-1, None], layout.padded[:, None]


def a2a_offsets(
    send_sizes: jax.Array, n_dev: int
) -> tuple[jax.Array, jax.Array]:
  """`ragged_all_to_all` offsets from a `[src, dst]` size matrix.

  Returns `(in_offs, out_offs)`: `in_offs[src, dst]` is where `src`'s chunk
  for `dst` starts in `src`'s input buffer, `out_offs[src, dst]` where it
  lands in `dst`'s output buffer.
  """
  in_offs = jnp.cumsum(
      jnp.concatenate(
          [jnp.zeros((n_dev, 1), jnp.int32), send_sizes[:, :-1]], axis=1
      ),
      axis=1,
  )
  out_offs = jnp.cumsum(
      jnp.concatenate(
          [jnp.zeros((1, n_dev), jnp.int32), send_sizes[:-1]], axis=0
      ),
      axis=0,
  )
  return in_offs, out_offs


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class EpPlan:
  """Exchange sizes and the owner's receive segments (inside `shard_map`).

  Attributes:
    send: `[n_dev, n_dev]` int32 padded rows `src -> dst` (all zero when the
      exchange overflows the receive capacity).
    in_offs: `[n_dev, n_dev]` dispatch input offsets (`a2a_offsets`).
    out_offs: `[n_dev, n_dev]` dispatch output offsets.
    seg_start: `[e_loc, n_dev]` int32 start row (in the receive buffer) of the
      rows source `s` sent for local expert `le`.
    seg_len: `[e_loc, n_dev]` int32 padded length of that segment.
    back_start: `[e_loc, n_dev]` int32 start row of the same segment in source
      `s`'s send layout (where its results go back to).
    padded: `[n_dev, E]` int32 padded rows every source sends each global expert
      (all zero on overflow); identical on every device.
    overflow: `[]` bool, identical on every device: some owner would receive
      more rows than the receive capacity; nothing was exchanged.
  """

  send: jax.Array
  in_offs: jax.Array
  out_offs: jax.Array
  seg_start: jax.Array
  seg_len: jax.Array
  back_start: jax.Array
  padded: jax.Array
  overflow: jax.Array


def ep_plan(
    all_sizes: jax.Array, me: jax.Array, n_dev: int, e_loc: int, recv_max: int
) -> EpPlan:
  """Plans the exchange from the all-gathered raw sizes `[n_dev, E]`.

  When an owner would receive more than `recv_max` rows the plan exchanges
  nothing (memory safe) and flags `overflow`; the caller poisons its result
  (`nan_on_overflow`) so the step fails loudly instead of computing on a
  truncated exchange.
  """
  padded_all = ((all_sizes + ALIGN - 1) // ALIGN) * ALIGN
  send = jnp.sum(padded_all.reshape(n_dev, n_dev, e_loc), axis=-1)
  overflow = jnp.max(jnp.sum(send, axis=0)) > recv_max
  send = jnp.where(overflow, 0, send)
  padded_all = jnp.where(overflow, 0, padded_all)
  in_offs, out_offs = a2a_offsets(send, n_dev)
  my_pad = lax.dynamic_slice_in_dim(padded_all, me * e_loc, e_loc, axis=1)
  within = jnp.cumsum(my_pad, axis=1) - my_pad  # [n_dev (src), e_loc]
  chunk_start = lax.dynamic_index_in_dim(out_offs, me, axis=1, keepdims=False)
  seg_start = (chunk_start[:, None] + within).T
  # A sender lays its groups out in global expert order, so this owner's
  # groups sit back to back from the start of the chunk the sender sent it.
  sent_from = lax.dynamic_index_in_dim(in_offs, me, axis=1, keepdims=False)
  back_start = (sent_from[:, None] + within).T
  return EpPlan(
      send,
      in_offs,
      out_offs,
      seg_start,
      my_pad.T,
      back_start,
      padded_all,
      overflow,
  )


def nan_on_overflow(plan: EpPlan, x: jax.Array) -> jax.Array:
  """`x`, NaN-filled when the exchange overflowed the capacity.

  The NaNs are the whole signal: a sampler step fails its finite checks, and
  in Tunix RL (`algo_core`, which masks non-finite `per_token_logps` out of
  the scalar loss) `grad_norm` turns NaN on update steps while
  `sampler_is/weight_mean` and `sampler_is/weight_min` drop to `0.0`
  (`dispatch.RECV_CAPACITY_FACTOR` is the knob). No host callback reports it,
  because the production stacks run under Pathways (`JAX_PLATFORMS=proxy`),
  which rejects `XlaHostCallback` (`jax.debug.print`) at run time.
  """
  return jnp.where(plan.overflow, jnp.nan, x).astype(x.dtype)


def exchange_rows(
    operand: jax.Array,
    out_rows: int,
    in_offs: jax.Array,
    send: jax.Array,
    out_offs: jax.Array,
    recv: jax.Array,
    me: jax.Array,
    axes: tuple[str, ...],
) -> jax.Array:
  """`lax.ragged_all_to_all` as one Pallas kernel of remote DMAs (TPU only).

  This device copies rows `[in_offs[p], in_offs[p] + send[p])` of `operand`
  to rows `[out_offs[p], out_offs[p] + send[p])` of device `p`'s output, for
  every device `p` of `axes` (its own chunk with a local DMA), and returns
  once its sends have left and the `recv[p]` rows each peer `p` sends it have
  landed. Every offset and size is a multiple of `ALIGN` rows. Output rows no
  chunk lands on are undefined (not zero): callers read the chunks only.

  XLA's default device barrier holds every device at the kernel's entry, so a
  peer's output buffer is live before the first remote write; the receive
  waits keep it live until the last one.

  Against XLA's `ragged_all_to_all` there is no zero fill of the output and
  no formatting pass over it (4 x v5p, 142 MiB per device: 0.80 ms against
  1.13 ms per exchange). The transfer itself bounds it: splitting a chunk into
  several DMAs or replacing the device barrier changed nothing.

  Args:
    operand: `[R, D]` rows to send.
    out_rows: Row count of every device's output buffer.
    in_offs: `[n_dev]` int32 start of the chunk for device `p` in `operand`.
    send: `[n_dev]` int32 rows sent to device `p`.
    out_offs: `[n_dev]` int32 where that chunk lands in device `p`'s output.
    recv: `[n_dev]` int32 rows device `p` sends to this device.
    me: `[]` int32 this device's index along `axes`.
    axes: The mesh axes the devices are enumerated over (row-major).

  Returns:
    `[out_rows, D]` in `operand`'s dtype.
  """
  n_dev = int(send.shape[0])
  d = int(operand.shape[1])
  dev_axis = axes[0] if len(axes) == 1 else tuple(axes)

  def kernel(
      me_ref,
      in_ref,
      send_ref,
      out_ref,
      recv_ref,
      x_hbm,
      o_hbm,
      loc_sem,
      send_sem,
      recv_sem,
  ):
    my = me_ref[0]
    peers = [lax.rem(my + k, n_dev) for k in range(1, n_dev)]

    def chunk(p):
      rows = pl.multiple_of(send_ref[p], ALIGN)
      src = x_hbm.at[pl.ds(pl.multiple_of(in_ref[p], ALIGN), rows)]
      dst = o_hbm.at[pl.ds(pl.multiple_of(out_ref[p], ALIGN), rows)]
      return rows, src, dst

    rows_me, src, dst = chunk(my)
    local = pltpu.make_async_copy(src, dst, loc_sem)
    pl.when(rows_me > 0)(local.start)
    sends = []
    for p in peers:
      rows_p, src, dst = chunk(p)
      cp = pltpu.make_async_remote_copy(
          src, dst, send_sem, recv_sem, device_id={dev_axis: p}
      )
      pl.when(rows_p > 0)(cp.start)
      sends.append((rows_p, cp))
    # A DMA semaphore counts the transferred size, so the chunk peer `p`
    # sends here is awaited with a descriptor of its `recv[p]` rows.
    for p in peers:
      rows_in = pl.multiple_of(recv_ref[p], ALIGN)
      landing = o_hbm.at[pl.ds(0, rows_in)]
      incoming = pltpu.make_async_remote_copy(
          landing, landing, send_sem, recv_sem, device_id={dev_axis: p}
      )
      pl.when(rows_in > 0)(incoming.wait_recv)
    for rows_p, cp in sends:
      pl.when(rows_p > 0)(cp.wait_send)
    pl.when(rows_me > 0)(local.wait)

  any_spec = pl.BlockSpec(memory_space=pl.ANY)
  i32 = lambda a: a.astype(jnp.int32)
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((out_rows, d), operand.dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=5,
          grid=(1,),
          in_specs=[any_spec],
          out_specs=any_spec,
          scratch_shapes=[
              pltpu.SemaphoreType.DMA,  # local chunk
              pltpu.SemaphoreType.DMA,  # sends
              pltpu.SemaphoreType.DMA,  # receives
          ],
      ),
      name=f'zerotim_moe_exchange_n{n_dev}_d{d}',
  )(
      jnp.reshape(i32(me), (1,)),
      i32(in_offs),
      i32(send),
      i32(out_offs),
      i32(recv),
      operand,
  )


def _exchange(
    operand, out_rows, in_offs, send, out_offs, recv, me, axes, interpret
):
  """One row exchange: remote DMAs on TPU, `ragged_all_to_all` in interpret."""
  if not interpret:
    return exchange_rows(
        operand, out_rows, in_offs, send, out_offs, recv, me, axes
    )
  return lax.ragged_all_to_all(
      operand,
      jnp.zeros((out_rows, int(operand.shape[1])), operand.dtype),
      in_offs,
      send,
      out_offs,
      recv,
      axis_name=axes,
  )


def dispatch(
    xs_send: jax.Array,
    plan: EpPlan,
    me: jax.Array,
    recv_max: int,
    axes: tuple[str, ...],
    *,
    interpret: bool,
) -> jax.Array:
  """Sender layout -> owner receive buffer (`[recv_max, D]`)."""
  return _exchange(
      xs_send,
      recv_max,
      plan.in_offs[me],
      plan.send[me],
      plan.out_offs[me],
      plan.send[:, me],
      me,
      axes,
      interpret,
  )


def collect(
    ys: jax.Array,
    plan: EpPlan,
    me: jax.Array,
    send_max: int,
    axes: tuple[str, ...],
    *,
    interpret: bool,
) -> jax.Array:
  """Owner receive layout -> sender layout (`[send_max, D]`): the transpose.

  The transposed exchange's input offsets are where the sources' chunks
  landed in this owner's buffer (`out_offs[:, me]`) and its output offsets
  where this owner's chunk sat in each source's send buffer (`in_offs[:, me]`).
  """
  return _exchange(
      ys,
      send_max,
      plan.out_offs[:, me],
      plan.send[:, me],
      plan.in_offs[:, me],
      plan.send[me],
      me,
      axes,
      interpret,
  )
