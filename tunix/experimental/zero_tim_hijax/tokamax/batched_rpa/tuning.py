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
"""Roofline-guided block-size selection for Batched RPA."""

# Selects `(batch_size, bq_sz, bkv_sz, bq_c_sz)` in three steps:
#   1. Split `bq_sz` into >= 2 power-of-2 query chunks (`bq_c_sz`) so MXU
#      matmuls and VPU softmax overlap across chunks without spilling MXU
#      accumulators.
#   2. Keep `(batch_size, bq_sz, bkv_sz)` tiles whose multi-buffer VMEM
#      allocations, softmax scratch, and live workspace fit within VMEM.
#   3. Pick the feasible tile with the lowest Roofline latency:
#      `t_startup + steps * t_overhead + max(t_hbm, steps * (t_mxu + t_vmem))`.

import dataclasses
import itertools
import math

from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import configs
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import utils


@dataclasses.dataclass(frozen=True)
class TuningConfig:
  """Candidate grids and Roofline rates derived from `TpuInfo`."""

  max_q_chunk_qk_vregs: int
  vmem_bw_bytes_per_second: float

  batch_sizes: tuple[int, ...] = tuple(range(1, 9))
  prefill_bq_sizes: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024)
  vmem_budget_fraction: float = 0.90
  # Caps `bkv_sz` so ragged batches don't pad short sequences to `max_seq_len`.
  max_bkv_size: int = 4096
  # Per-step SMEM schedule read and DMA dispatch latency in seconds.
  step_overhead_seconds: float = 2.5e-7

  @classmethod
  def from_tpu_info(cls, tpu_info: pltpu.TpuInfo) -> "TuningConfig":
    """Derives accumulator budget and balanced VMEM bandwidth from `tpu_info`."""
    # Pre-v7 `TpuInfo` leaves `num_accumulators` unset (0); default to 128/MXU.
    accum_per_mxu = tpu_info.num_accumulators or 128
    vregs_per_accum = max(1, tpu_info.mxu_column_size // tpu_info.num_lanes)
    max_q_chunk_qk_vregs = tpu_info.num_mxus * accum_per_mxu * vregs_per_accum

    # `TpuInfo` omits VMEM bandwidth; use the rate needed to stream A (bf16) +
    # B (bf16) + C (f32) = 8*N^2 bytes for one [N, N] MXU matmul (2*N^3 FLOPs,
    # N = mxu_column_size) at `bf16_ops_per_second` without stalling.
    mxu_in_bits = utils.get_dtype_bits(jnp.bfloat16)
    mxu_acc_bits = utils.get_dtype_bits(jnp.float32)
    tile_bytes_per_mac = (2 * mxu_in_bits + mxu_acc_bits) // 8
    vmem_bw = (
        (tile_bytes_per_mac / 2.0)
        * tpu_info.bf16_ops_per_second
        / tpu_info.mxu_column_size
    )

    return cls(
        max_q_chunk_qk_vregs=max_q_chunk_qk_vregs,
        vmem_bw_bytes_per_second=vmem_bw,
    )


def calculate_block_sizes(
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
    vmem_limit_bytes: int,
    decode_query_size: int = 1,
    cfg: TuningConfig | None = None,
) -> tuple[configs.BlockSizes, configs.BlockSizes]:
  """Selects `(decode_block_sizes, prefill_block_sizes)` for Batched RPA.

  Args:
    model_cfgs: Static attention head and mask configuration.
    serve_cfgs: Per-batch sequence, page, and dtype configuration.
    vmem_limit_bytes: Available per-core VMEM capacity in bytes.
    decode_query_size: Query tokens per sequence in the decode pass.
    cfg: Optional candidate grids and Roofline parameters; derived from
      `pltpu.get_tpu_info()` when `None`.

  Returns:
    A `(decode_block_sizes, prefill_block_sizes)` tuple.

  Raises:
    ValueError: If no candidate tile fits within `vmem_limit_bytes`.
  """
  tpu_info = pltpu.get_tpu_info()
  if cfg is None:
    cfg = TuningConfig.from_tpu_info(tpu_info)
  layout = configs.LayoutConfig.from_configs(
      model_cfgs,
      serve_cfgs,
      num_lanes=tpu_info.num_lanes,
      num_sublanes=tpu_info.num_sublanes,
  )
  max_seq_len = max(1, serve_cfgs.pages_per_seq * serve_cfgs.page_size)

  decode_blocks = _select_block_sizes(
      model_cfgs,
      serve_cfgs,
      layout,
      tpu_info,
      vmem_limit_bytes,
      num_seqs=serve_cfgs.num_seqs,
      q_len=decode_query_size,
      kv_len=max_seq_len,
      is_decode=True,
      cfg=cfg,
  )

  # Per-sequence query lengths (`cu_q_lens`) are dynamic on device; approximate
  # prefill at trace time by packing `total_q_tokens` into `max_seq_len` chunks.
  prefill_q_len = min(max(1, serve_cfgs.total_q_tokens), max_seq_len)
  prefill_seqs = min(
      serve_cfgs.num_seqs, max(1, serve_cfgs.total_q_tokens // prefill_q_len)
  )
  prefill_blocks = _select_block_sizes(
      model_cfgs,
      serve_cfgs,
      layout,
      tpu_info,
      vmem_limit_bytes,
      num_seqs=prefill_seqs,
      q_len=prefill_q_len,
      kv_len=max(prefill_q_len, max_seq_len),
      is_decode=False,
      cfg=cfg,
  )
  return decode_blocks, prefill_blocks


def _select_block_sizes(
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
    layout: configs.LayoutConfig,
    tpu_info: pltpu.TpuInfo,
    vmem_limit_bytes: int,
    *,
    num_seqs: int,
    q_len: int,
    kv_len: int,
    is_decode: bool,
    cfg: TuningConfig,
) -> configs.BlockSizes:
  """Filters VMEM-feasible tiles and returns the min Roofline latency tile."""
  vmem_budget = vmem_limit_bytes * cfg.vmem_budget_fraction
  bkv_step = math.lcm(tpu_info.mxu_column_size, serve_cfgs.page_size)
  if model_cfgs.kv_compute_size is not None:
    if model_cfgs.kv_compute_size <= 0 or model_cfgs.kv_compute_size % 128:
      raise ValueError(
          f"Expected kv_compute_size={model_cfgs.kv_compute_size} to be a"
          " positive multiple of 128."
      )
    bkv_step = math.lcm(bkv_step, model_cfgs.kv_compute_size)
  max_bkv = max(bkv_step, min(cfg.max_bkv_size, utils.align_to(kv_len, bkv_step)))
  bkv_sizes = range(bkv_step, max_bkv + 1, bkv_step)

  if is_decode:
    bq_sizes = (q_len,)
  else:
    min_bq = cfg.prefill_bq_sizes[0]
    max_bq = max(min_bq, utils.align_to(q_len, min_bq))
    bq_sizes = tuple(q for q in cfg.prefill_bq_sizes if q <= max_bq)

  feasible: list[configs.BlockSizes] = []
  for batch_size, bq_sz, bkv_sz in itertools.product(
      cfg.batch_sizes, bq_sizes, bkv_sizes
  ):
    block = _make_candidate(
        layout,
        serve_cfgs,
        batch_size=batch_size,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        is_decode=is_decode,
        vmem_budget=vmem_budget,
        cfg=cfg,
    )
    if estimate_vmem_bytes(layout, serve_cfgs, block) <= vmem_budget:
      feasible.append(block)

  if not feasible:
    raise ValueError("Cannot find block sizes that fit within VMEM limit.")

  return min(
      feasible,
      key=lambda b: estimate_runtime_seconds(
          model_cfgs,
          serve_cfgs,
          layout,
          tpu_info,
          b,
          num_seqs=num_seqs,
          q_len=q_len,
          kv_len=kv_len,
          is_decode=is_decode,
          cfg=cfg,
      ),
  )


def _make_candidate(
    layout: configs.LayoutConfig,
    serve_cfgs: configs.ServingConfigs,
    *,
    batch_size: int,
    bq_sz: int,
    bkv_sz: int,
    is_decode: bool,
    vmem_budget: float,
    cfg: TuningConfig,
) -> configs.BlockSizes:
  """Splits `bq_sz` into >= 2 query chunks fitting MXU accumulators and VMEM."""
  min_bqc = layout.num_sublanes
  if is_decode or bq_sz <= min_bqc:
    return configs.BlockSizes(
        bq_sz=bq_sz, bq_c_sz=bq_sz, bkv_sz=bkv_sz, batch_size=batch_size
    )

  bq_c_sz = bq_sz // 2
  while bq_c_sz > min_bqc:
    block = configs.BlockSizes(
        bq_sz=bq_sz, bq_c_sz=bq_c_sz, bkv_sz=bkv_sz, batch_size=batch_size
    )
    if (
        _q_chunk_qk_vregs(layout, block) <= cfg.max_q_chunk_qk_vregs
        and estimate_vmem_bytes(layout, serve_cfgs, block) <= vmem_budget
    ):
      return block
    bq_c_sz //= 2

  return configs.BlockSizes(
      bq_sz=bq_sz, bq_c_sz=min_bqc, bkv_sz=bkv_sz, batch_size=batch_size
  )


def estimate_vmem_bytes(
    layout: configs.LayoutConfig,
    serve_cfgs: configs.ServingConfigs,
    block: configs.BlockSizes,
) -> int:
  """Estimates total VMEM usage across persistent buffers and live workspace.

  Args:
    layout: Static tensor packing and alignment rules.
    serve_cfgs: Per-batch serving configuration.
    block: Candidate block sizes to evaluate.

  Returns:
    Estimated peak VMEM usage in bytes.
  """
  sm_bits = utils.get_dtype_bits(layout.softmax_dtype)
  k_bits, v_bits = _kv_matmul_bits(layout, serve_cfgs)
  num_chunks = block.bq_sz // block.bq_c_sz
  q_chunk_rows = utils.align_to(
      block.bq_c_sz * layout.aligned_num_q_heads_per_kv_head,
      layout.num_sublanes,
  )
  q_rows = num_chunks * q_chunk_rows
  aligned_bkv = utils.align_to(block.bkv_sz, layout.num_lanes)

  # `_attend_subchunks` unrolls `num_chunks` iterations, so all `num_chunks`
  # `qk` tiles plus 1 pipelined `prev_p` tile can be live in VMEM at once.
  live_qk_chunks = num_chunks + (1 if num_chunks > 1 else 0)
  qk_bytes = (
      layout.num_kv_heads
      * live_qk_chunks
      * q_chunk_rows
      * aligned_bkv
      * sm_bits
  ) // 8
  acc_out_bytes = (
      layout.num_kv_heads * q_rows * layout.aligned_q_head_dim * sm_bits
  ) // 8
  q_tile_bytes = block.bq_sz * layout.q_bytes_per_token
  kv_tile_bytes = (
      layout.num_kv_heads
      * aligned_bkv
      * layout.compute_kv_head_dim
      * (k_bits + v_bits)
  ) // 8
  workspace_per_lane = qk_bytes + acc_out_bytes + q_tile_bytes + kv_tile_bytes
  return _persistent_vmem_bytes(layout, serve_cfgs, block) + (
      block.batch_size * workspace_per_lane
  )


def _persistent_vmem_bytes(
    layout: configs.LayoutConfig,
    serve_cfgs: configs.ServingConfigs,
    block: configs.BlockSizes,
) -> int:
  """Returns VMEM bytes for multi-buffered DMA slots and `SoftmaxScratch`."""
  kv_slot_bits = math.prod(layout.kv_vmem_shape(1, block.bkv_sz)) * (
      utils.get_dtype_bits(layout.dtype_kv)
  )
  q_buf = block.bq_sz * layout.q_bytes_per_token * block.num_input_slots
  kv_buf = (kv_slot_bits // 8) * block.num_input_slots
  o_buf = block.bq_sz * layout.o_bytes_per_token * block.num_output_slots
  lse_buf = 0
  if serve_cfgs.return_lse:
    lse_buf = block.bq_sz * layout.lse_bytes_per_token * block.num_output_slots
  buffers_per_lane = q_buf + kv_buf + o_buf + lse_buf

  softmax_scratch_elems = 2 * math.prod(
      layout.lm_scratch_shape(block.bq_sz)
  ) + math.prod(layout.acc_scratch_shape(block.bq_sz))
  softmax_scratch = (
      softmax_scratch_elems * utils.get_dtype_bits(layout.softmax_dtype)
  ) // 8
  return softmax_scratch + block.batch_size * buffers_per_lane


def estimate_runtime_seconds(
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
    layout: configs.LayoutConfig,
    tpu_info: pltpu.TpuInfo,
    block: configs.BlockSizes,
    *,
    num_seqs: int,
    q_len: int,
    kv_len: int,
    is_decode: bool,
    cfg: TuningConfig | None = None,
) -> float:
  """Predicts runtime: `t_startup + steps * t_ovh + max(t_hbm, steps * t_tc)`.

  Args:
    model_cfgs: Static attention head and sliding-window configuration.
    serve_cfgs: Per-batch serving configuration.
    layout: Static tensor packing and alignment rules.
    tpu_info: Per-TensorCore hardware specifications.
    block: Candidate block sizes to score.
    num_seqs: Active sequences scheduled in this pass.
    q_len: Representative query tokens per sequence.
    kv_len: Representative KV context tokens per sequence.
    is_decode: Whether scoring the decode pass (`True`) or prefill (`False`).
    cfg: Optional candidate grids and Roofline parameters; derived from
      `tpu_info` when `None`.

  Returns:
    Predicted kernel latency in seconds.
  """
  if cfg is None:
    cfg = TuningConfig.from_tpu_info(tpu_info)
  hbm_bw = tpu_info.mem_bw_bytes_per_second

  # 1. Schedule geometry: decode visits all `n_k` KV tiles per sequence; causal
  # prefill visits the upper-triangular `[n_q, n_k]` staircase, where query tile
  # `i` (`1..n_q`) reads `~(i / n_q) * kv_len` KV tokens (`(n_q + 1) / 2` sum).
  n_q = pl.cdiv(q_len, block.bq_sz)
  n_k = pl.cdiv(kv_len, block.bkv_sz)
  tiles_per_seq = n_k if is_decode else pl.cdiv(n_q * n_k + max(n_q, n_k), 2)
  kv_per_seq = kv_len if is_decode else (n_q + 1) * kv_len // 2
  if model_cfgs.sliding_window is not None:
    # A query block of `bq_sz` with window `W` spans `W + bq_sz - 1` KV tokens,
    # straddling `(bkv_sz + span - 1) / bkv_sz` unaligned `bkv_sz` blocks.
    span = model_cfgs.sliding_window + block.bq_sz - 1
    swa_tiles_per_q = min(n_k, (block.bkv_sz + span - 1) / block.bkv_sz)
    tiles_per_seq = min(tiles_per_seq, n_q * swa_tiles_per_q)
    kv_per_seq = min(kv_per_seq, tiles_per_seq * block.bkv_sz)
  total_tiles = max(1, math.ceil(num_seqs * tiles_per_seq))
  steps = pl.cdiv(total_tiles, block.batch_size)

  # 2. HBM roof: first-tile DMA cold start (`t_startup`) + steady-state HBM
  # traffic (`t_hbm`: KV cache reads + Q read + O write + optional KV write).
  first_tile_bytes = block.batch_size * (
      block.bq_sz * layout.q_bytes_per_token
      + block.bkv_sz * layout.kv_bytes_per_token
  )
  t_startup = first_tile_bytes / hbm_bw
  new_tok_bytes = (
      (0 if serve_cfgs.skip_kv_update else layout.kv_bytes_per_token)
      + layout.q_bytes_per_token
      + layout.o_bytes_per_token
  )
  t_hbm = (
      num_seqs * kv_per_seq * layout.kv_bytes_per_token
      + num_seqs * q_len * new_tok_bytes
  ) / hbm_bw

  # 3. Per-step TensorCore roof (`t_mxu + t_vmem`):
  # - MXU: `QK^T` (2 FLOPs/MAC) + `PV` (2 FLOPs/MAC) = 4 FLOPs, padded to MXU.
  q_rows = utils.align_to(
      block.bq_sz * layout.aligned_num_q_heads_per_kv_head,
      layout.num_sublanes,
  )
  mxu_col = tpu_info.mxu_column_size
  step_flops = (
      4.0
      * block.batch_size
      * layout.num_kv_heads
      * q_rows
      * utils.align_to(block.bkv_sz, mxu_col)
      * utils.align_to(model_cfgs.head_dim, mxu_col)
  )
  mxu_peak = (
      tpu_info.fp8_ops_per_second
      if serve_cfgs.matmuls_are_8bit and tpu_info.fp8_ops_per_second > 0
      else tpu_info.bf16_ops_per_second
  )
  t_mxu = step_flops / mxu_peak

  # - VMEM <-> VREG traffic:
  #   * Q/O: load Q (`q_bits`) + `f32` `acc_scratch` load/rescale/store (`3x`).
  #   * KV: `load_kv_tile` unpacks `uint32` words (`2 * u32_bits` per `(k, v)`
  #     pair; 2x on `SEQ_ALONG_LANE` for `stitch_kv_along_lane`), then reloads
  #     `(k, v)` across the remaining `num_chunks - 1` query chunks.
  q_bits = utils.get_dtype_bits(layout.dtype_q)
  f32_bits = utils.get_dtype_bits(jnp.float32)
  u32_bits = utils.get_dtype_bits(jnp.uint32)
  k_bits, v_bits = _kv_matmul_bits(layout, serve_cfgs)
  q_step_bytes = (
      block.batch_size
      * layout.num_kv_heads
      * q_rows
      * layout.aligned_q_head_dim
      * (q_bits + 3 * f32_bits)
  ) // 8
  num_chunks = block.bq_sz // block.bq_c_sz
  kv_vmem_passes = 2 if layout.is_seq_along_lane else 1
  kv_pair_elems = (
      block.batch_size
      * layout.num_kv_heads
      * utils.align_to(block.bkv_sz, layout.num_lanes)
      * layout.aligned_q_head_dim
      * kv_vmem_passes
  )
  kv_step_bytes = (
      kv_pair_elems * (2 * u32_bits + (num_chunks - 1) * (k_bits + v_bits))
  ) // 8
  t_vmem = (q_step_bytes + kv_step_bytes) / cfg.vmem_bw_bytes_per_second

  return (
      t_startup
      + steps * cfg.step_overhead_seconds
      + max(t_hbm, steps * (t_mxu + t_vmem))
  )


def _q_chunk_qk_vregs(
    layout: configs.LayoutConfig, block: configs.BlockSizes
) -> int:
  """Returns `[num_sublanes, num_lanes]` VREGs in one query chunk's `qk` tile."""
  q_chunk_vregs = pl.cdiv(
      block.bq_c_sz * layout.aligned_num_q_heads_per_kv_head,
      layout.num_sublanes,
  )
  bkv_vregs = pl.cdiv(block.bkv_sz, layout.num_lanes)
  return block.batch_size * layout.num_kv_heads * q_chunk_vregs * bkv_vregs


def _kv_matmul_bits(
    layout: configs.LayoutConfig,
    serve_cfgs: configs.ServingConfigs,
) -> tuple[int, int]:
  """Returns per-element `(k_bits, v_bits)` after unpacking and upcasting."""
  # `LayoutConfig.physical_kv_head_dim` halves `head_dim` when 4-bit KV is
  # packed 2-per-byte into `uint8`.
  kv_bits = (
      utils.get_dtype_bits(layout.dtype_kv) * layout.physical_kv_head_dim
  ) // layout.head_dim
  q_bits = utils.get_dtype_bits(layout.dtype_q)
  sm_bits = utils.get_dtype_bits(layout.softmax_dtype)
  # `qk_softmax_step` casts `q` to `k.dtype` when `scale_q` is set; else `k`
  # upcasts to `max(kv_bits, q_bits)` (likewise `pv_step` for `p` and `v`).
  k_bits = kv_bits if serve_cfgs.scale_q is not None else max(kv_bits, q_bits)
  v_bits = kv_bits if serve_cfgs.quantize_p else max(kv_bits, sm_bits)
  return k_bits, v_bits
