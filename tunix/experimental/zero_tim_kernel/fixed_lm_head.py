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
"""Fixed-contraction single-launch Pallas output head (`[M, K] @ [K, V_local]`).

The output head `[M, K] @ [K, V]` is evaluated at very different row counts `M`
by decode steps (`M <= 256`), prefill/scoring (`M == 256`), and the learner
(`M > 256`). Every output element is the same ascending `BK = 256` f32
contraction chain whatever the row block, column block, or row position
(`pallas_matmul`), so `fixed_m_lm_head_local` runs one `local_matmul` launch
over all (padded) rows:

* `M <= 256` is zero-padded to the smallest power-of-2 row bucket in
  `{8, 16, 32, 64, 128, 256}` and uses `WIDE_DECODE_BLOCK_N`-column blocks
  with `WIDE_K_STEPS` `BK` sub-blocks per grid step;
* `M > 256` is zero-padded to a multiple of `WIDE_BLOCK_M = 512` (stepping down
  to `fixed_m` only when `round_up(M, fixed_m) < block_m`) and runs in one
  launch with `WIDE_BLOCK_N` columns and `WIDE_K_STEPS` `BK` sub-blocks per
  grid step.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import fused_tiles
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import pallas_matmul

FIXED_M = 256
BK = model_contracts.LM_HEAD_TILE

WIDE_BLOCK_M: int = 512
# Learner rows (`M > FIXED_M`): 1152 = 9 * 128 columns, so a Qwen3 `V / 4 =
# 37984` shard (296.75 lane tiles) is 33 blocks with 0.1% waste in the ragged
# last one (1024: 2.4%). Decode buckets keep 1024 (faster at M <= 256 on v5p).
WIDE_BLOCK_N: int = 1152
WIDE_DECODE_BLOCK_N: int = 1024
# Up to the whole `K = 4096` per grid step (16 `BK` sub-blocks, ascending): one
# grid step per output tile, and the x block is reused across column blocks.
WIDE_K_STEPS: int = 16
# Double-buffered 512x4096 x / 1152x4096 W blocks + f32 accumulator ~ 32 MB.
WIDE_VMEM_LIMIT_BYTES: int | None = 48 * 1024 * 1024


# Fallback tiles (~10 MiB of VMEM, default scoped limit) for TPU generations
# without validated VMEM sizing in `fused_tiles.vmem_capacity_bytes`.
_DEFAULT_VMEM_TILES = (1024, 1024, 4, None)


def wide_defaults() -> tuple[int, int, int, int | None]:
  """Single-launch head tiles for the default device.

  Returns:
    `(block_n, decode_block_n, k_steps, vmem_limit_bytes)`: the `WIDE_*`
    constants on validated TPU generations (`fused_tiles.vmem_capacity_bytes`:
    TPU v5p) and in Pallas interpret mode on CPU (same tiles as TPU v5p);
    `_DEFAULT_VMEM_TILES` elsewhere.
  """
  interpret = jax.default_backend() == "cpu"
  if fused_tiles.vmem_capacity_bytes(interpret=interpret) is None:
    return _DEFAULT_VMEM_TILES
  return (
      WIDE_BLOCK_N,
      WIDE_DECODE_BLOCK_N,
      WIDE_K_STEPS,
      WIDE_VMEM_LIMIT_BYTES,
  )


def wide_tiles(
    m: int,
    k: int,
    *,
    fixed_m: int = FIXED_M,
    block_k: int = BK,
    block_m: int | None = None,
    block_n: int | None = None,
    decode_block_n: int | None = None,
    k_steps: int | None = None,
) -> tuple[int, int, int, int]:
  """`(m_padded, block_m, block_n, k_steps)` of the single-launch head.

  The `None` defaults come from `wide_defaults()` when called (i.e. when the
  head is traced), so benchmarks can A/B the `WIDE_*` constants.

  Args:
    m: Rows.
    k: Contraction width (`hidden`).
    fixed_m: Largest decode / scoring row bucket.
    block_k: Contraction tile (never changed).
    block_m: Row block for `m > fixed_m` (`None`: `WIDE_BLOCK_M`).
    block_n: Column block for `m > fixed_m` (bitwise neutral; the last block may
      be partial; `None`: `WIDE_BLOCK_N`).
    decode_block_n: Column block for `m <= fixed_m` (`None`:
      `WIDE_DECODE_BLOCK_N`).
    k_steps: Upper bound on `block_k` sub-blocks per grid step; the largest
      value `<= k_steps` that divides `round_up(k, block_k) / block_k` is used
      (`None`: `WIDE_K_STEPS`).

  Returns:
    The padded row count and the tiles.
  """
  wide_bn, wide_decode_bn, wide_ks, _ = wide_defaults()
  block_m = WIDE_BLOCK_M if block_m is None else block_m
  block_n = wide_bn if block_n is None else block_n
  decode_block_n = wide_decode_bn if decode_block_n is None else decode_block_n
  k_steps = wide_ks if k_steps is None else k_steps
  if (
      min(m, k, fixed_m, block_k, block_m, block_n, decode_block_n, k_steps)
      <= 0
  ):
    raise ValueError(
        "wide_tiles arguments must be positive, got "
        f"{(m, k, fixed_m, block_k, block_m, block_n, decode_block_n, k_steps)}"
    )
  if m <= fixed_m:
    m_padded, bm = pallas_matmul.adaptive_row_bucket(m, fixed_m)
    bn = decode_block_n
  else:
    bm = fixed_m if model_contracts.round_up(m, fixed_m) < block_m else block_m
    m_padded = model_contracts.round_up(m, bm)
    bn = block_n
  k_blocks = model_contracts.round_up(k, block_k) // block_k
  ks = max(s for s in range(1, k_steps + 1) if k_blocks % s == 0)
  return m_padded, bm, bn, ks


def canonical_local_matmul(
    contract: model_contracts.ModelContract | None = None,
    *,
    interpret: bool = False,
    transpose_rhs: bool = False,
) -> Callable[..., jax.Array]:
  """Builds the canonical `local_matmul` (`canonical_vjp` over `padded_matmul`).

  `transpose_rhs=True` runs the kernel on `W.T` (`[V_local, K]` rows, both
  minor dims contracted; bitwise identical to the `[K, V_local]` kernel). Use
  it when XLA holds the head weight column-major: the tied path's
  `embedding.T` view of a row-major `[V, D]` table, or an untied `[D, V]`
  shard whose `V / TP` is not a multiple of 128 (Qwen3's `151936 / {2, 4, 8}`,
  where TPU's default device layout is `{0, 1}`; `151936 = 1187 * 128`, so
  untied `TP = 1` is row-major). `W.T` is a bitcast
  there, removing the per-call row-major relayout copy of the weight shard
  that the `[K, N]` kernel needs. For a row-major weight it would add a
  transpose instead (`qwen3_model_canon._lm_head_weight_is_column_major`
  selects it).

  Args:
    contract: Optional model contract providing default `(block_k, block_n)`.
    interpret: Run the Pallas kernel in interpret mode (CPU tests).
    transpose_rhs: Feed the kernel `W.T` (see above).

  Returns:
    `local_matmul(x, y, *, shape_invariant_numerics=True, **tiles)`.
  """

  def local_matmul(x, y, *, shape_invariant_numerics: bool = True, **tiles):
    def forward(a, b):
      return padded_matmul.matmul(
          a,
          b,
          contract=contract,
          interpret=interpret,
          shape_invariant_numerics=shape_invariant_numerics,
          transpose_rhs=transpose_rhs,
          **tiles,
      )

    return canonical_vjp.matmul(x, y, forward=forward, contract=contract)

  return local_matmul


def fixed_m_lm_head_local(
    x_bf16: jax.Array,
    w_bf16: jax.Array,
    *,
    local_matmul: Callable[..., jax.Array] | None = None,
    fixed_m: int = FIXED_M,
    block_k: int = BK,
) -> jax.Array:
  """Runs the TP-local single-launch row-padded LM head.

  Every row count runs one `local_matmul` launch with `wide_tiles` (keeping
  `block_k` fixed so every output element executes the identical ascending
  `block_k` f32 contraction chain regardless of `M`).

  Args:
    x_bf16: `[m, hidden]` bf16 local activations.
    w_bf16: `[hidden, vocab]` bf16 local LM-head weight shard.
    local_matmul: Callable executing `[mp, hidden] @ [hidden, vocab]`. Defaults
      to `canonical_local_matmul()`.
    fixed_m: Largest decode / scoring row bucket (default `FIXED_M = 256`).
    block_k: Contraction tile size (never changed).

  Returns:
    `[m, vocab]` bf16 local logits.
  """
  if (
      x_bf16.ndim != 2
      or w_bf16.ndim != 2
      or int(x_bf16.shape[1]) != int(w_bf16.shape[0])
  ):
    raise ValueError(
        "fixed_m_lm_head_local requires 2D [M, K] @ [K, V], got "
        f"{x_bf16.shape} @ {w_bf16.shape}"
    )
  if x_bf16.dtype != jnp.bfloat16 or w_bf16.dtype != jnp.bfloat16:
    raise ValueError(
        "fixed_m_lm_head_local requires bf16 input/weight, got "
        f"{x_bf16.dtype}/{w_bf16.dtype}"
    )
  m, hidden = map(int, x_bf16.shape)
  _, vocab = map(int, w_bf16.shape)
  if m <= 0 or hidden <= 0 or vocab <= 0 or fixed_m <= 0:
    raise ValueError(
        "fixed_m_lm_head_local requires positive (M, K, V, fixed_m), got "
        f"{(m, hidden, vocab, fixed_m)}"
    )
  if local_matmul is None:
    local_matmul = canonical_local_matmul()

  mp, wide_bm, wide_bn, k_steps = wide_tiles(
      m, hidden, fixed_m=fixed_m, block_k=block_k
  )
  a_in = (
      jnp.pad(x_bf16, ((0, mp - m), (0, 0)), constant_values=0)
      if mp != m
      else x_bf16
  )
  out = local_matmul(
      a_in,
      w_bf16,
      block_m=wide_bm,
      block_n=wide_bn,
      block_k=block_k,
      k_steps=k_steps,
      vmem_limit_bytes=wide_defaults()[3],
      shape_invariant_numerics=True,
  )
  return out[:m, :] if mp != m else out
