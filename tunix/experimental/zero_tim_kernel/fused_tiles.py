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
"""Bitwise-neutral tile plans for the fused norm-matmul / gate-up kernels.

`pallas_norm_matmul.norm_matmul` and `pallas_gate_up_swiglu.gate_up_swiglu`
fix every output element's `f32` chain by `block_k` alone; `block_m`,
`block_n`, `group_n` and `k_steps` only choose which output tile a program
writes and how many ascending `block_k` sub-blocks one grid step accumulates.
`plan` picks them for throughput without touching `block_k`:

* Prefill / training rows (`m_padded % 256 == 0`): `block_m` 512 (else 256)
  so each `[block_k, group_n]` weight slab is re-streamed `M / 512` instead of
  `M / 128` times (avoiding HBM weight re-stream bottlenecks), the
  widest `group_n` that fits VMEM, and `k_steps > 1`.
* Decode rows: the adaptive row bucket, `group_n <= N / num_cores` on
  multi-TensorCore chips (so megacore gets at least `num_cores` parallel
  programs; single-TensorCore chips allow `group_n = N` to avoid repeating
  the RMSNorm prologue), and `k_steps > 1` for fewer, larger weight DMAs.

Candidates are filtered by a VMEM estimate calibrated on TPU v5p (64 MiB per
TensorCore, 2 TensorCores per chip): `estimate_vmem_bytes <=
VMEM_BUDGET_FRACTION * vmem_bytes`. Only validated TPU generations (TPU v5p)
are planned; every other device kind keeps the default contract tiles (`plan`
returns `None`).
"""

from __future__ import annotations

from collections.abc import Iterator
import dataclasses

import jax

# Rows at which the wide-row policy starts (and its row tiles, preferred
# first). Must be multiples of `pallas_matmul.BM` so the caller's
# `adaptive_row_bucket` padding is unchanged.
TRAIN_ROW_TILES = (512, 256)
# Column tiles tried inside a group (never the contract `BN = 256`, which the
# kernels would promote).
BLOCK_N_CHOICES = (1024, 512, 1536, 768, 384)
# `k_steps` per kernel family (calibrated on TPU v5p).
GATE_UP_K_STEPS = 2
NORM_MATMUL_K_STEPS = 4
VMEM_BUDGET_FRACTION = 0.85
VMEM_LIMIT_FRACTION = 0.9
# Plans whose estimate fits the compiler's default scoped-VMEM limit leave
# `vmem_limit_bytes` unset: raising it takes VMEM away from XLA, which then
# can no longer stage a small operand (e.g. the per-call `[W_q | W_k | W_v]`
# concatenation at decode) in VMEM for the kernel.
DEFAULT_SCOPED_VMEM_BYTES = 16 << 20


@dataclasses.dataclass(frozen=True)
class DeviceSpec:
  """Validated per-chip parameters for tile planning."""

  vmem_bytes: int
  num_cores: int

  def __post_init__(self):
    if self.vmem_bytes <= 0 or self.num_cores <= 0:
      raise ValueError(
          "DeviceSpec requires positive (vmem_bytes, num_cores), got "
          f"{(self.vmem_bytes, self.num_cores)}"
      )


# Per-TensorCore VMEM and TensorCore count per JAX device for validated TPU
# generations; every other kind keeps the default contract tiles.
# TODO(linchai): add single-TC inference chips ("TPU v5 lite" / "TPU v6 lite":
# DeviceSpec(vmem_bytes=128 << 20, num_cores=1)) after validating compilation,
# fingerprints, and tile sweeps on hardware (note: v6e has a 256x256 MXU, so
# column tiles there should also prefer multiples of 256).
_V5P_SPEC = DeviceSpec(vmem_bytes=64 << 20, num_cores=2)
_DEVICE_SPECS_BY_KIND = {
    "TPU v5": _V5P_SPEC,
    "TPU v5p": _V5P_SPEC,
}
# Pallas interpret mode (CPU) has no VMEM; plan as for TPU v5p so the CPU
# tests run the same tiles as the TPU v5p programs.
_INTERPRET_SPEC = _V5P_SPEC


@dataclasses.dataclass(frozen=True)
class FusedTiles:
  """Tiles of one fused kernel launch (`block_k` is the caller's, unchanged)."""

  block_m: int
  block_n: int
  group_n: int
  k_steps: int
  vmem_limit_bytes: int | None


def device_spec(*, interpret: bool) -> DeviceSpec | None:
  """Validated `(vmem_bytes, num_cores)` of the default device, or `None`."""
  if interpret:
    return _INTERPRET_SPEC
  return _DEVICE_SPECS_BY_KIND.get(jax.devices()[0].device_kind)


def vmem_capacity_bytes(*, interpret: bool) -> int | None:
  """Per-TensorCore VMEM of the default device, `None` if not known."""
  spec = device_spec(interpret=interpret)
  return None if spec is None else spec.vmem_bytes


def vmem_limit_for(need_bytes: int, capacity_bytes: int) -> int | None:
  """Scoped-VMEM limit override for a plan needing `need_bytes` (`None` = default)."""
  if need_bytes <= VMEM_BUDGET_FRACTION * DEFAULT_SCOPED_VMEM_BYTES:
    return None
  return int(VMEM_LIMIT_FRACTION * capacity_bytes)


def estimate_vmem_bytes(
    *,
    block_m: int,
    group_n: int,
    slab_k: int,
    k: int,
    n_weights: int,
    n_outputs: int,
    norm: bool,
) -> int:
  """Conservative VMEM footprint of one program (double-buffered blocks).

  Calibrated on TPU v5p at Qwen3-8B TP=4 shapes: every plan it admits under
  `VMEM_BUDGET_FRACTION` compiled; the smallest rejected ones ran out of VMEM.

  Args:
    block_m: Row tile.
    group_n: Output columns per program.
    slab_k: `block_k * k_steps` rows of each weight block.
    k: Contracted extent (the norm prologue holds full rows).
    n_weights: Weight operands (and `f32` accumulators): 2 for gate / up.
    n_outputs: `bf16` outputs (3 when gate / up are emitted).
    norm: Whether the RMSNorm prologue is fused.

  Returns:
    Estimated bytes.
  """
  acc = n_weights * block_m * group_n * 4
  out = n_outputs * 2 * block_m * group_n * 2
  weights = n_weights * 2 * slab_k * group_n * 2
  if norm:
    # Double-buffered x rows, the bf16 normalized scratch and one f32 copy.
    rows = 2 * block_m * k * 2 + block_m * k * 2 + block_m * k * 4
  else:
    rows = 2 * block_m * slab_k * 2
  return acc + out + weights + rows


def _block_n_for(group_n: int) -> int | None:
  for bn in BLOCK_N_CHOICES:
    if group_n % bn == 0:
      return bn
  return None


def _groups(n: int, max_group_n: int) -> Iterator[tuple[int, int]]:
  """`(group_n, block_n)` with `group_n | n`, widest first."""
  for tiles in range(n // 128, 0, -1):
    group_n = tiles * 128
    if group_n > max_group_n or n % group_n:
      continue
    block_n = _block_n_for(group_n)
    if block_n is not None:
      yield group_n, block_n


def plan(
    *,
    m_padded: int,
    block_m: int,
    k: int,
    n: int,
    block_k: int,
    n_weights: int,
    n_outputs: int,
    norm: bool,
    interpret: bool,
) -> FusedTiles | None:
  """Tiles for one `[m_padded, k] @ n_weights x [k, n]` fused launch.

  Args:
    m_padded: Rows after the caller's `adaptive_row_bucket` padding.
    block_m: The caller's default row tile; decode keeps it.
    k: Contracted extent (a multiple of `block_k`).
    n: Output columns per weight (after the caller's N padding).
    block_k: The contract's contracted tile (kept).
    n_weights: 2 for gate / up, 1 for a single (concatenated) weight.
    n_outputs: `bf16` outputs written per program.
    norm: Whether the RMSNorm prologue is fused.
    interpret: Pallas interpret mode.

  Returns:
    The plan, or `None` to keep the default contract tiles (unknown VMEM, or
    nothing fits).
  """
  spec = device_spec(interpret=interpret)
  if spec is None or k % block_k or n % 128:
    return None
  capacity = spec.vmem_bytes
  min_programs = spec.num_cores
  budget = int(VMEM_BUDGET_FRACTION * capacity)
  k_steps = GATE_UP_K_STEPS if n_weights == 2 else NORM_MATMUL_K_STEPS
  while k_steps > 1 and k % (block_k * k_steps):
    k_steps //= 2
  train = (
      m_padded >= TRAIN_ROW_TILES[-1] and m_padded % TRAIN_ROW_TILES[-1] == 0
  )
  if train:
    row_tiles = [bm for bm in TRAIN_ROW_TILES if m_padded % bm == 0]
    max_group_n = n
  else:
    row_tiles = [block_m]
    # Keep every TensorCore busy on multi-core (megacore) chips; single-TC
    # chips keep `max_group_n = n` to avoid repeating the norm prologue.
    max_group_n = (
        n // min_programs if min_programs > 1 and n >= min_programs * 128 else n
    )
  for bm in row_tiles:
    for group_n, block_n in _groups(n, max_group_n):
      if (m_padded // bm) * (
          n // group_n
      ) < min_programs and n // 128 >= min_programs:
        continue  # Keep all TensorCores of a multi-core chip busy.
      need = estimate_vmem_bytes(
          block_m=bm,
          group_n=group_n,
          slab_k=block_k * k_steps,
          k=k,
          n_weights=n_weights,
          n_outputs=n_outputs,
          norm=norm,
      )
      if need <= budget:
        return FusedTiles(
            block_m=bm,
            block_n=block_n,
            group_n=group_n,
            k_steps=k_steps,
            vmem_limit_bytes=vmem_limit_for(need, capacity),
        )
  return None
