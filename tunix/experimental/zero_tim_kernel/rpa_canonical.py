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
"""Canonical ragged-paged-attention (RPA v3) call-site controls.

Pins the call-site controls for ragged-paged-attention (RPA v3):

* Pinned block sizes (`canonical_block_size_kwargs`). Unpinned, RPA v3 calls
  ``get_tuned_block_sizes()``, whose result is shape-dependent twice over: the
  lookup key includes the shape, and it clamps with ``min(max_num_tokens, bq)``
  -- ``max_num_tokens`` is the decode concurrency. So the online-softmax KV
  block (the attention accumulation granularity) changes with concurrency and
  with decode vs prefill. The canonical configuration pins all three passes to
  ``(128, 512, 128, 512)`` (tuple order ``(bq_sz, bkv_sz, bq_csz, bkv_csz)``),
  together with ``CANONICAL_MIN_TOKEN_BUCKET = 256``.
* Forced-mixed distribution (`force_mixed_distribution`).
  ``request_distribution = (i, j, k)`` is traced, so decode and prefill share
  one program, but the kernel branches on it at runtime (decode-only /
  prefill-only / mixed grids). Rewriting it to ``[0, 0, k]`` sends every
  sequence down the mixed branch.
* Scratch KV cache binding (`scratch_kv_cache_shape`,
  `allocate_scratch_kv_cache`, `bind_scratch_kv_cache`) for cacheless full
  prefill calls.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import rpa_diff

_BLOCK_SIZE_KEYS = ("d_block_sizes", "p_block_sizes", "m_block_sizes")

# Canonical block sizes and token bucket.
CANONICAL_BQ_SZ = 128
CANONICAL_BKV_SZ = 512
CANONICAL_BQ_CSZ = 128
CANONICAL_BKV_CSZ = 512
CANONICAL_BLOCK_SIZES = (
    CANONICAL_BQ_SZ,
    CANONICAL_BKV_SZ,
    CANONICAL_BQ_CSZ,
    CANONICAL_BKV_CSZ,
)
# Minimal valid decode block sizes when `FORCE_MIXED` routes every sequence
# through `m_block_sizes` (`distribution = [0, 0, k]`): the idle decode
# branch is still traced at compile time, so `bq_sz = 1` shrinks its unused
# `bq_double_buf` / `l_scratch` / `m_scratch` / `acc_scratch` VMEM by 128x
# while `bkv_sz = 512` stays divisible by any valid `page_size | 512`.
CANONICAL_IDLE_DECODE_BLOCK_SIZES = (
    1,
    CANONICAL_BKV_CSZ,
    1,
    CANONICAL_BKV_CSZ,
)
CANONICAL_MIN_TOKEN_BUCKET = 256


def canonical_block_size_kwargs(
    *,
    bkv_sz: int = CANONICAL_BKV_SZ,
    force_mixed: bool = False,
) -> dict[str, tuple[int, int, int, int]]:
  """Returns canonical RPA v3 block-size kwargs, independent of the environment.

  The inner compute tiles `(bq_csz, bkv_csz) = (128, 512)` and outer query block
  `bq_sz = 128` govern the online-softmax reduction granularity and causal bound
  and are locked. Any outer KV DMA block `bkv_sz` that is a positive multiple of
  `bkv_csz = 512` (e.g. `1024` on long contexts) shares the same VMEM online
  softmax accumulators across `512`-token inner sub-blocks and produces
  bitwise-identical forward outputs.

  When `force_mixed=True` (`distribution = [0, 0, k]`), `p_block_sizes` is
  omitted (never consumed when `chunk_prefill_size is None`) and `d_block_sizes`
  is set to `CANONICAL_IDLE_DECODE_BLOCK_SIZES = (1, 512, 1, 512)` to shrink
  compile-time VMEM scratch in the idle `RpaCase.DECODE` branch by 128x.

  Args:
    bkv_sz: Outer KV DMA block size (`bkv_sz % 512 == 0`).
    force_mixed: Whether all sequences are routed to the mixed pass.
  """
  bkv_sz = int(bkv_sz)
  if bkv_sz <= 0 or bkv_sz % CANONICAL_BKV_CSZ != 0:
    raise ValueError(
        "canonical_block_size_kwargs requires bkv_sz to be a positive multiple "
        f"of {CANONICAL_BKV_CSZ}, got {bkv_sz}"
    )
  mixed_blocks = (
      CANONICAL_BQ_SZ,
      bkv_sz,
      CANONICAL_BQ_CSZ,
      CANONICAL_BKV_CSZ,
  )
  if force_mixed:
    return {
        "d_block_sizes": CANONICAL_IDLE_DECODE_BLOCK_SIZES,
        "m_block_sizes": mixed_blocks,
    }
  return {key: mixed_blocks for key in _BLOCK_SIZE_KEYS}


def force_mixed_distribution(distribution):
  """Rewrites ``(i, j, k)`` to ``[0, 0, k]``: every sequence takes "mixed"."""
  return jnp.stack([
      jnp.zeros_like(distribution[0]),
      jnp.zeros_like(distribution[1]),
      distribution[2],
  ])


def scratch_kv_cache_shape(
    k,
    *,
    page_size: int = 16,
    num_pages: int | None = None,
) -> tuple[int, int, int, int, int]:
  """Returns the minimal valid 5D RPA v3 scratch `kv_cache` shape for prefill."""
  return rpa_diff.scratch_kv_cache_shape(
      k, page_size=page_size, num_pages=num_pages
  )


def allocate_scratch_kv_cache(
    k: jax.Array,
    kv_lens: jax.Array,
    *,
    page_size: int = 16,
    num_pages: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Allocates a minimal layer-shared `(scratch_kv_cache, scratch_page_indices)`."""
  return rpa_diff.allocate_scratch_kv_cache(
      k, kv_lens, page_size=page_size, num_pages=num_pages
  )


def bind_scratch_kv_cache(
    kernel_fn: Callable[..., Any],
    *,
    page_size: int = 16,
    num_pages: int | None = None,
    scratch_kv_cache: jax.Array | None = None,
    scratch_page_indices: jax.Array | None = None,
) -> Callable[..., Any]:
  """Wraps `kernel_fn` to bind a minimal layer-shared scratch `kv_cache`.

  Without modifying `v3/kernel.py`, full-prefill Learner calls
  (`q_len == kv_len`) never read from `kv_cache` (`kv_left_frm_cache == 0`),
  and only write the current layer's K/V blocks into `kv_cache` before the
  output cache is discarded. This helper binds a minimal scratch `kv_cache` and
  `page_indices` so callers can either:
    1. Call the 8-arg RPA v3 signature with
       `kv_cache=None, page_indices=None`, or
    2. Call the 6-arg cacheless signature
       `bound(q, k, v, kv_lens, cu_q_lens, distribution) -> output`.

  Args:
    kernel_fn: The 8-arg RPA v3 kernel entry point.
    page_size: Tokens per KV-cache page of the auto-allocated scratch.
    num_pages: Optional physical page count of the auto-allocated scratch.
    scratch_kv_cache: Optional pre-allocated scratch cache.
    scratch_page_indices: Optional pre-allocated scratch page indices.

  Returns:
    The bound kernel; see `rpa_diff.bind_scratch_kv_cache`.
  """
  return rpa_diff.bind_scratch_kv_cache(
      kernel_fn,
      page_size=page_size,
      num_pages=num_pages,
      scratch_kv_cache=scratch_kv_cache,
      scratch_page_indices=scratch_page_indices,
  )
