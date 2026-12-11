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
# ==============================================================================
"""Self-contained RpaSchedule tape schema and SMEM/HBM chunk DMA helpers."""

import dataclasses
import math
from typing import Any, ClassVar, NamedTuple, Self

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import configs
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import utils


class FieldOffset:
  """Descriptor mapping a named struct field to `obj.data[obj.pos + offset]`."""

  def __init__(self, offset: int):
    self.offset = offset

  def __get__(self, obj: Any, objtype: Any = None) -> Any:
    if obj is None:
      return self
    return obj.data[obj.pos + self.offset]

  def __set__(self, obj: Any, value: Any) -> None:
    obj.data[obj.pos + self.offset] = value


class StructView:
  """View over `NUM_WORDS` contiguous `int32` words in `data` at `pos`."""

  NUM_WORDS: ClassVar[int]
  __slots__ = ("data", "pos")

  def __init_subclass__(cls, **kwargs: Any) -> None:
    super().__init_subclass__(**kwargs)
    fields: dict[str, int] = {}
    for base in reversed(cls.__mro__):
      for name, val in vars(base).items():
        if isinstance(val, FieldOffset):
          fields[name] = val.offset
    offsets = sorted(fields.values())
    if len(offsets) != len(set(offsets)):
      raise TypeError(
          f"{cls.__name__} has duplicate FieldOffset indices: {fields}"
      )
    if offsets != list(range(len(offsets))):
      raise TypeError(
          f"{cls.__name__} FieldOffsets must cover 0..{len(offsets) - 1}, got"
          f" {fields}"
      )
    if "NUM_WORDS" in vars(cls) and cls.NUM_WORDS != len(offsets):
      raise TypeError(
          f"{cls.__name__}.NUM_WORDS={cls.NUM_WORDS} != {len(offsets)}"
          " FieldOffsets"
      )
    cls.NUM_WORDS = len(offsets)

  def __init__(self, data: Any, pos: Any):
    self.data = data
    self.pos = pos

  def clear(self) -> None:
    """Zeroes all `NUM_WORDS` words of this struct entry."""
    for word in range(self.NUM_WORDS):
      self.data[self.pos + word] = 0


class TileMeta(StructView):
  """Per-`(step, lane)` compute & writeback metadata (6 `int32` words)."""

  NUM_WORDS = 6
  EMPTY_SEQ_IDX: ClassVar[int] = -1

  s_idx = FieldOffset(0)  # EMPTY_SEQ_IDX (-1) = empty lane; else seq index
  is_last_k = FieldOffset(1)  # 0 = partial K, 1 = final K (commit O / LSE)
  do_writeback = FieldOffset(2)  # 0 / 1: scatter new KV tokens into kv_cache
  causal_offset = FieldOffset(3)  # k_global - q_global (mask: q - k >= offset)
  k_min = FieldOffset(4)  # lower KV tile token bound (NEW_TOKENS_ONLY)
  k_max = FieldOffset(5)  # upper KV tile token bound (CACHE_ONLY, non-causal)

  @property
  def has_writeback(self) -> Any:
    """Whether this tile scatters new KV tokens back into `kv_cache`."""
    return self.do_writeback == 1

  @property
  def is_final_k(self) -> Any:
    """Whether this is the final KV tile of the Q block (commits O / LSE)."""
    return self.is_last_k == 1


class SeqAlongLaneTileMeta(TileMeta):
  """`TileMeta` extended with `SEQ_ALONG_LANE` VMEM stitch offsets (9 words)."""

  NUM_WORDS = 9
  stitch_dst = FieldOffset(6)  # cache prefix length in VMEM [0, bkv_sz]
  stitch_src = FieldOffset(7)  # staged new-KV start offset in VMEM
  stitch_len = FieldOffset(8)  # valid new-KV token count to stitch


class QFetchDma(StructView):
  """Per-`(step, lane)` query fetch descriptor (2 `int32` words)."""

  NUM_WORDS = 2
  src_hbm = FieldOffset(0)  # token start index in packed q_hbm / o_hbm
  length = FieldOffset(1)  # valid query token count in [0, bq_sz]


class CacheFetchDma(StructView):
  """Per-`(step, lane, page_slot)` KV-cache fetch descriptor (3 words)."""

  NUM_WORDS = 3
  src_hbm = FieldOffset(0)  # physical page ID in HBM kv_cache
  dst_vmem = FieldOffset(1)  # token offset in VMEM KV slot
  length = FieldOffset(2)  # token count to fetch (lane-aligned for SEQ)


class NewKvDma(StructView):
  """Per-`(step, lane, page_slot)` new-KV fetch & writeback descriptor."""

  NUM_WORDS = 5
  fetch_hbm = FieldOffset(0)  # source token offset in new_kv_hbm
  fetch_vmem = FieldOffset(1)  # destination token offset in VMEM KV slot
  wb_hbm = FieldOffset(2)  # packed (phys_page << page_size_log2) | page_offset
  wb_vmem = FieldOffset(3)  # source token offset in VMEM KV slot for writeback
  packed_lens = FieldOffset(4)  # (fetch_len & 0xFFFF) | (wb_len << 16)

  @property
  def fetch_len(self) -> Any:
    """Unpacks new-KV fetch token count from the low 16 bits."""
    return self.packed_lens & 0xFFFF

  @property
  def wb_len(self) -> Any:
    """Unpacks KV-cache writeback token count from the high 16 bits."""
    return (self.packed_lens >> 16) & 0xFFFF

  def set_lens(self, fetch_len: Any, wb_len: Any) -> None:
    """Packs fetch (low 16 bits) and writeback (high 16 bits) token counts."""
    self.packed_lens = (fetch_len & 0xFFFF) | (wb_len << 16)


class StepWaits(StructView):
  """Per-`step` DMA wait row counts (in `layout.dma_wait_row_bytes` units)."""

  NUM_WORDS = 5
  kv_in = FieldOffset(0)
  kv_out = FieldOffset(1)
  q_in = FieldOffset(2)
  o_out = FieldOffset(3)
  lse_out = FieldOffset(4)


@dataclasses.dataclass(frozen=True)
class SmemStructArray:
  """Maps a step-strided slice of `RpaSchedule.data` onto `StructView`s."""

  data: Any
  inner_shape: tuple[int, ...]
  struct_cls: type[StructView]
  step_stride: int
  table_offset: int

  def _get_pos(self, indices: Any) -> Any:
    """Computes the flat word offset in `data` for `indices`, checking bounds."""
    if not isinstance(indices, tuple):
      indices = (indices,)
    expected = 1 + len(self.inner_shape)
    if len(indices) != expected:
      raise IndexError(
          f"{self.struct_cls.__name__} expects {expected} indices,"
          f" got {len(indices)}"
      )
    step, *inner = indices
    pos = 0
    for idx, dim in zip(inner, self.inner_shape):
      if dim == 0:
        raise IndexError(f"Cannot index empty {self.struct_cls.__name__} table")
      if isinstance(idx, int) and not 0 <= idx < dim:
        raise IndexError(
            f"Index {idx} out of bounds for {self.struct_cls.__name__}"
            f" (size {dim})"
        )
      pos = pos * dim + idx
    return (
        step * self.step_stride
        + self.table_offset
        + pos * self.struct_cls.NUM_WORDS
    )

  def __getitem__(self, indices: Any) -> Any:
    return self.struct_cls(self.data, self._get_pos(indices))


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class RpaSchedule:
  """Self-contained schedule tape connecting planner and attention executor.

  All per-step tables (`tile_meta`, `dma_q`, `dma_kv_cache`, `dma_kv_new`,
  `waits`) are packed row-major by step into one flat `int32` buffer `data`, so
  each chunk transfer is one contiguous DMA and empty tables (`bkv_p_cache == 0`
  or `bkv_p_new == 0`) add zero words without creating zero-size buffers.
  """

  # HBM <-> SMEM schedule chunk DMAs align step offsets to 128 and pad SMEM
  # chunk reads to 1024 int32 words.
  DMA_STEP_ALIGN: ClassVar[int] = 128
  READ_WORD_ALIGN: ClassVar[int] = 1024

  data: Any  # int32[steps * words_per_step]
  actual_steps: Any  # int32[1]
  cfgs: configs.RpaConfigs
  tile_meta: (
      SmemStructArray  # [steps, batch] -> TileMeta | SeqAlongLaneTileMeta
  )
  dma_q: SmemStructArray  # [steps, batch] -> QFetchDma
  dma_kv_cache: SmemStructArray  # [steps, batch, bkv_p_cache] -> CacheFetchDma
  dma_kv_new: SmemStructArray  # [steps, batch, bkv_p_new] -> NewKvDma
  waits: SmemStructArray  # [steps] -> StepWaits
  words_per_step: int

  def __post_init__(self) -> None:
    expected = self.bytes_per_step(self.cfgs) // 4
    assert self.words_per_step == expected
    offset = 0
    for view in (
        self.tile_meta,
        self.dma_q,
        self.dma_kv_cache,
        self.dma_kv_new,
        self.waits,
    ):
      assert view.step_stride == self.words_per_step
      assert view.table_offset == offset
      offset += math.prod(view.inner_shape) * view.struct_cls.NUM_WORDS
    assert offset == self.words_per_step

  def tree_flatten(self) -> tuple[tuple[Any, Any], configs.RpaConfigs]:
    return (self.data, self.actual_steps), self.cfgs

  @classmethod
  def tree_unflatten(
      cls, cfgs: configs.RpaConfigs, children: tuple[Any, Any]
  ) -> Self:
    data, actual_steps = children
    return cls._from_buffers(data, actual_steps, cfgs)

  @classmethod
  def _from_buffers(
      cls, data: Any, actual_steps: Any, cfgs: configs.RpaConfigs
  ) -> Self:
    """Builds `RpaSchedule` and its step-strided views over `data`."""
    batch = cfgs.batch_size
    meta_cls = SeqAlongLaneTileMeta if cfgs.is_seq_along_lane else TileMeta
    words_per_step = cls.bytes_per_step(cfgs) // 4
    offset = 0

    def _slice(
        inner_shape: tuple[int, ...], struct_cls: type[StructView]
    ) -> SmemStructArray:
      nonlocal offset
      view = SmemStructArray(
          data=data,
          inner_shape=inner_shape,
          struct_cls=struct_cls,
          step_stride=words_per_step,
          table_offset=offset,
      )
      offset += math.prod(inner_shape) * struct_cls.NUM_WORDS
      return view

    return cls(
        data=data,
        actual_steps=actual_steps,
        cfgs=cfgs,
        tile_meta=_slice((batch,), meta_cls),
        dma_q=_slice((batch,), QFetchDma),
        dma_kv_cache=_slice((batch, cfgs.bkv_p_cache), CacheFetchDma),
        dma_kv_new=_slice((batch, cfgs.bkv_p_new), NewKvDma),
        waits=_slice((), StepWaits),
        words_per_step=words_per_step,
    )

  @classmethod
  def bytes_per_step(cls, cfgs: configs.RpaConfigs) -> int:
    """Returns exact SMEM bytes per step summed from struct `NUM_WORDS`."""
    meta_cls = SeqAlongLaneTileMeta if cfgs.is_seq_along_lane else TileMeta
    lane_words = (
        meta_cls.NUM_WORDS
        + QFetchDma.NUM_WORDS
        + CacheFetchDma.NUM_WORDS * cfgs.bkv_p_cache
        + NewKvDma.NUM_WORDS * cfgs.bkv_p_new
    )
    return 4 * (lane_words * cfgs.batch_size + StepWaits.NUM_WORDS)

  @classmethod
  def max_steps_ub(cls, cfgs: configs.RpaConfigs) -> int:
    """Returns maximum SMEM schedule steps per chunk under the SMEM budget."""
    fixed_words = (
        cfgs.serve.num_seqs  # kv_lens
        + (cfgs.serve.num_seqs + 1)  # cu_q_lens
        + 2 * cfgs.page_window_slot_len  # page_indices windows
        + 3  # distribution
        + cfgs.batch_size  # lane_lengths
        + 1  # actual_steps
    )
    fixed_bytes = fixed_words * 4
    smem_limit_bytes = (
        pltpu.get_tpu_info().smem_capacity_bytes - 32 * 1024
    ) * cfgs.serve.smem_fraction_limit_for_schedule_generation
    available_bytes = smem_limit_bytes - fixed_bytes
    max_steps = available_bytes // cls.bytes_per_step(cfgs)
    num_lanes = cfgs.layout.num_lanes
    return int(max(1, max_steps // num_lanes) * num_lanes)

  @classmethod
  def create_shape_dtype(
      cls, cfgs: configs.RpaConfigs, multiplier: int = 1
  ) -> Self:
    """Creates the `ShapeDtypeStruct` PyTree for SMEM (`1`) or HBM (`>1`)."""
    steps = cls.max_steps_ub(cfgs) * multiplier
    words_per_step = cls.bytes_per_step(cfgs) // 4
    return cls._from_buffers(
        jax.ShapeDtypeStruct((steps * words_per_step,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        cfgs,
    )

  def scratch_shapes(self) -> Any:
    """Returns a matching `RpaSchedule` PyTree of SMEM scratch allocations."""
    return jax.tree.map(lambda x: pltpu.SMEM(x.shape, x.dtype), self)

  def in_specs(self) -> Any:
    """Returns input `BlockSpec`s (`HBM` for step tape, `SMEM` for count)."""
    return self._from_buffers(
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        self.cfgs,
    )

  def out_specs(self) -> Any:
    """Returns output `BlockSpec`s placing all schedule buffers in `HBM`."""
    return jax.tree.map(lambda _: pl.BlockSpec(memory_space=pltpu.HBM), self)

  def clear_slot(self, step: Any, b_idx: Any) -> None:
    """Masks out an unvisited `(step, b_idx)` schedule slot."""
    meta = self.tile_meta[step, b_idx]
    meta.clear()
    meta.s_idx = TileMeta.EMPTY_SEQ_IDX
    self.dma_q[step, b_idx].clear()
    for i in range(self.cfgs.bkv_p_cache):
      self.dma_kv_cache[step, b_idx, i].clear()
    for i in range(self.cfgs.bkv_p_new):
      self.dma_kv_new[step, b_idx, i].clear()
    self.waits[step].clear()

  def compute_waits(self, start_step: Any, end_step: Any) -> None:
    """Populates per-step DMA wait row counts over `[start_step, end_step)`."""
    cfgs = self.cfgs
    layout = cfgs.layout

    @jax.named_scope("compute_waits")
    def body(step, _):
      kv_in_tokens = 0
      kv_out_tokens = 0
      q_in_tokens = 0
      o_out_tokens = 0

      for b in range(cfgs.batch_size):
        meta = self.tile_meta[step, b]
        for i in range(cfgs.bkv_p_cache):
          kv_in_tokens += self.dma_kv_cache[step, b, i].length
        for i in range(cfgs.bkv_p_new):
          new_dma = self.dma_kv_new[step, b, i]
          kv_in_tokens += new_dma.fetch_len
          kv_out_tokens += jnp.where(meta.has_writeback, new_dma.wb_len, 0)

        q_sz = self.dma_q[step, b].length
        q_in_tokens += q_sz
        o_out_tokens += jnp.where(meta.is_final_k, q_sz, 0)

      waits = self.waits[step]
      waits.kv_in = layout.tokens_to_wait_rows(
          kv_in_tokens, layout.kv_bytes_per_token
      )
      waits.kv_out = layout.tokens_to_wait_rows(
          kv_out_tokens, layout.kv_bytes_per_token
      )
      waits.q_in = layout.tokens_to_wait_rows(
          q_in_tokens, layout.q_bytes_per_token
      )
      waits.o_out = layout.tokens_to_wait_rows(
          o_out_tokens, layout.o_bytes_per_token
      )
      waits.lse_out = layout.tokens_to_wait_rows(
          o_out_tokens, layout.lse_bytes_per_token
      )

    jax.lax.fori_loop(start_step, end_step, body, None)

  def write_chunk_to_hbm(
      self,
      schedule_hbm_ref: "RpaSchedule",
      hbm_offset: Any,
      num_steps: Any,
      dma_sem: jax.Ref,
  ) -> None:
    """Writes `num_steps` of SMEM schedule (`self`) to `schedule_hbm_ref`."""
    hbm_offset_aligned = pl.multiple_of(
        jnp.asarray(hbm_offset), self.DMA_STEP_ALIGN
    )
    write_size = utils.align_to(
        num_steps * self.words_per_step, self.DMA_STEP_ALIGN
    )
    output_offset = hbm_offset_aligned * self.words_per_step
    copies = (
        pltpu.make_async_copy(
            self.data.at[pl.ds(0, write_size)],
            schedule_hbm_ref.data.at[pl.ds(output_offset, write_size)],
            dma_sem.at[0],
        ),
        pltpu.make_async_copy(
            self.actual_steps.at[pl.ds(0, 1)],
            schedule_hbm_ref.actual_steps.at[pl.ds(0, 1)],
            dma_sem.at[0],
        ),
    )
    jax.tree.map(lambda x: x.start(), copies)
    jax.tree.map(lambda x: x.wait(), copies)

  def chunk_copies(
      self,
      schedule_hbm_ref: "RpaSchedule",
      aligned_start_step: Any,
      num_steps: Any,
      dma_sem: jax.Ref,
  ) -> list[Any]:
    """Builds HBM->SMEM (`self`) DMAs for `num_steps` steps.

    Args:
      schedule_hbm_ref: Source schedule in HBM.
      aligned_start_step: First step to read. Must be a multiple of
        `DMA_STEP_ALIGN`.
      num_steps: Number of steps to read. Reads are padded to `READ_WORD_ALIGN`
        words and capped at the SMEM chunk length.
      dma_sem: DMA semaphore signalled by the copies.

    Returns:
      Async copy descriptors, not yet started.
    """
    read_size = utils.align_to(
        self.words_per_step * num_steps, self.READ_WORD_ALIGN
    )
    read_size = jnp.minimum(read_size, self.data.shape[0])
    src_off = pl.multiple_of(
        jnp.asarray(self.words_per_step * aligned_start_step),
        self.DMA_STEP_ALIGN,
    )
    return [
        pltpu.make_async_copy(
            schedule_hbm_ref.data.at[pl.ds(src_off, read_size)],
            self.data.at[pl.ds(0, read_size)],
            dma_sem,
        )
    ]

  def read_chunk_from_hbm(
      self,
      schedule_hbm_ref: "RpaSchedule",
      start_step: Any,
      num_steps: Any,
      dma_sem: jax.Ref,
  ) -> jax.Array:
    """Reads `[start_step, start_step + num_steps)` from HBM into SMEM (`self`)."""
    aligned_start_step = (
        start_step // self.DMA_STEP_ALIGN
    ) * self.DMA_STEP_ALIGN
    prefix_steps = start_step - aligned_start_step
    total_steps = jnp.asarray(num_steps + prefix_steps)

    copies = self.chunk_copies(
        schedule_hbm_ref, aligned_start_step, total_steps, dma_sem.at[0]
    )
    for copy in copies:
      copy.start()
    for copy in copies:
      copy.wait()
    return total_steps

  def flush_to_hbm(
      self,
      count: Any,
      schedule_hbm_ref: "RpaSchedule",
      hbm_offset: Any,
      dma_sem: jax.Ref,
  ) -> tuple[Any, int]:
    """Masks trailing slots, computes wait rows, and flushes chunk to HBM."""
    cfgs = self.cfgs
    max_steps = self.max_steps_ub(cfgs)
    last_step = utils.align_to(count, cfgs.batch_size)

    @pl.loop(count, last_step)
    @jax.named_scope("mask_out_steps")
    def _mask_trailing(idx):
      step, b_idx = divmod(idx, cfgs.batch_size)
      self.clear_slot(step, b_idx)

    self.compute_waits(0, last_step // cfgs.batch_size)
    self.write_chunk_to_hbm(schedule_hbm_ref, hbm_offset, max_steps, dma_sem)
    return hbm_offset + max_steps, 0


class SmemPrefetch(NamedTuple):
  """Outputs of `smem_prefetch_start`, consumed by the RPA kernel.

  Attributes:
    schedule: One schedule chunk in SMEM, with the DMAs of the first chunk in
      flight. Its `actual_steps` is already set.
    sem: DMA semaphore signalled by those DMAs.
  """

  schedule: RpaSchedule
  sem: jax.Array


def smem_prefetch_copies(
    schedule_hbm: RpaSchedule,
    schedule_smem: RpaSchedule,
    sem: jax.Ref,
    *,
    actual_steps: jax.Array,
) -> list[Any]:
  """Builds async HBM->SMEM DMA descriptors for the first schedule chunk.

  Callers skip these DMAs when `actual_steps == 0`.
  """
  # Reads are capped at the chunk length, so passing `actual_steps` rather than
  # `min(actual_steps, max_steps_ub)` is fine.
  return schedule_smem.chunk_copies(schedule_hbm, 0, actual_steps, sem)


def smem_prefetch_start(
    schedule_hbm: RpaSchedule, *, cfgs: configs.RpaConfigs
) -> SmemPrefetch:
  """Starts HBM->SMEM DMAs for the first schedule chunk.

  This is the "start" half of a split-phase prefetch: DMAs are issued into an
  XLA-owned SMEM output buffer and the kernel returns without waiting. The RPA
  kernel takes the outputs as scalar-prefetch operands, used in place, and waits
  on the returned DMA semaphore right before first use.

  Args:
    schedule_hbm: Output of `scheduler.generate_rpa_metadata`.
    cfgs: Configuration of the kernel.

  Returns:
    The SMEM schedule chunk and the DMA semaphore to wait on.
  """
  schedule_smem_shape = RpaSchedule.create_shape_dtype(cfgs).scratch_shapes()

  def _kernel(schedule_hbm_ref, schedule_smem_ref, sem):
    actual_steps = schedule_hbm_ref.actual_steps[0]
    schedule_smem_ref.actual_steps[0] = actual_steps

    @pl.when(actual_steps > 0)
    def _():
      for copy in smem_prefetch_copies(
          schedule_hbm_ref, schedule_smem_ref, sem, actual_steps=actual_steps
      ):
        copy.start()  # Waited on by the RPA kernel.

  schedule_smem, sem = pl.pallas_call(
      _kernel,
      in_specs=[schedule_hbm.in_specs()],
      out_specs=(
          jax.tree.map(
              lambda _: pl.BlockSpec(memory_space=pltpu.SMEM),
              schedule_smem_shape,
          ),
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
      ),
      out_shape=(schedule_smem_shape, pltpu.SemaphoreType.DMA),
      # The in-flight DMAs that `rpa_kernel` waits on look like a side effect
      # (XLA must not dedupe or drop the call). PURE is still safe: each call
      # has distinct inputs and its outputs are always consumed. Side-effecting
      # calls also fail SPMD partitioning (e.g. torch_tpu) without a sharding.
      compiler_params=pltpu.CompilerParams(
          has_side_effects=pltpu.SideEffectType.PURE,
      ),
      name="rpa_smem_prefetch_start",
  )(schedule_hbm)
  return SmemPrefetch(schedule=schedule_smem, sem=sem)
