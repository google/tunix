# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Paged attention over tunix's paged KV cache.

Dispatches by backend to one of three implementations:

* TPU: Tokamax's `ragged_paged_attention` Mosaic kernel.
* GPU: vLLM's Triton kernels (`paged_attention_vllm_gpu`).
* Otherwise: pure JAX (`paged_attention_jax`), also the reference in tests.

All share the 5D KV cache layout
`[pages, page_size, kv_heads_x2 // packing, packing, head_dim]`, with heads
interleaved `k0, v0, k1, v1, ...`.
"""

from __future__ import annotations

import functools
import math
from typing import Any

from flax import struct
import jax
from jax.experimental.shard_map import shard_map
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np


@struct.dataclass
class PagedAttnMetadata:
  """Execution metadata for paged attention.

  The batch holds `num_groups` equal-sized slices of rows and tokens, one per
  data parallel (DP) group. Each group's slice has `num_rows // num_groups`
  rows, ordered `[decodes, chunked prefills, full prefills]` followed by padding
  rows, and `max_num_tokens // num_groups` tokens, with the group's active
  tokens packed at the front of its token slice followed by padding tokens. A
  group's rows index the pages of its own KV caches.
  """

  # `[num_rows, max_pages_per_seq]` physical page indices of each row, keyed by
  # the name of the KV cache they index.
  page_indices: dict[str, jax.Array | np.ndarray]
  # `[num_rows]` KV length of each row, including the tokens it runs this step.
  kv_lens: jax.Array | np.ndarray
  # `[num_rows]` number of tokens each row runs this step.
  query_lens: jax.Array | np.ndarray
  # `[num_groups, 3]` row layout `(num_decodes, num_chunked_end, num_seqs)` of
  # each DP group, counted from the group's first row: its decodes are its rows
  # `[0, i)`, its chunked prefills `[i, j)` and its full prefills `[j, k)`.
  distribution: jax.Array | np.ndarray
  # Static promise of at most one query token per active sequence.
  decode_only: bool = struct.field(pytree_node=False, default=False)


def paged_attention(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    metadata: PagedAttnMetadata,
    *,
    cache_name: str,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
    decode_only: bool = False,
    max_q_len: int | None = None,
    backend: str | None = None,
    use_causal_mask: bool = True,
    update_kv_cache: bool = True,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    canonical: bool = False,
    kv_compute_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Paged attention over one named cache; returns `(output, kv_cache)`.

  Args:
    queries: `[max_num_tokens, num_q_heads, head_dim]`.
    keys: `[max_num_tokens, num_kv_heads, head_dim]`.
    values: `[max_num_tokens, num_kv_heads, head_dim]`.
    kv_cache: the 5D cache described in the module docstring.
    metadata: the batch's ragged layout and page tables.
    cache_name: the key of `kv_cache` in `metadata.page_indices`.
    mesh: the mesh to run the kernel over, or None for an unsharded single-group
      call. KV heads are sharded across `'tp'`. With several DP groups
      (`metadata.distribution` has more than one row), the cache pages, queries,
      keys, values, and metadata are sharded across the automatic DP axes
      (`'dp'` and `'fsdp'`), and each device runs its group's slice of rows and
      tokens against its own pages.
    decode_only: static promise of one query token per sequence. Combined with
      `metadata.decode_only`; on GPU it enables vLLM's split-KV decode launch.
    max_q_len: static per-sequence query bound for the JAX path; tokens past it
      are dropped. Defaults to `max_num_tokens`.
    backend: `"tpu"`, `"gpu"`, or anything else for the JAX path. Defaults to
      `jax.default_backend()`.
    use_causal_mask: whether to apply causal masking.
    update_kv_cache: whether to write `keys`/`values` into the cache. Shared-KV
      layers pass False: their lender already wrote this step's K/V, and the
      kernel reads it from the cache.
    sm_scale: softmax scale.
    sliding_window: a query at position `p` sees keys in `(p - window, p]`.
    soft_cap: optional tanh logit soft-cap.
    out_dtype: defaults to the query dtype.
    mask_value: masked logit value. Ignored on GPU, which uses -inf.
    q_scale: query dequantization scale. Not supported on GPU.
    k_scale: key dequantization scale. Not supported on GPU.
    v_scale: value dequantization scale. Not supported on GPU.
    canonical: Zero-TIM canonical mode: on TPU, runs the vendored Tokamax
      Batched RPA kernel with `is_zero_tim=True` and `kv_compute_size`
      (defaulting to `128`), so decode, prefill, and Tokamax Splash Attention
      (with matching `block_kv_compute`, `use_base2_exp=False`,
      `fuse_reciprocal=True`) produce bit-exact outputs independent of KV tile
      size while keeping the fast decode pass.
    kv_compute_size: Online-softmax KV reduction chunk size for `canonical=True`
      on TPU (must be a positive multiple of 128; defaults to 128).
  """
  decode_only = bool(decode_only or metadata.decode_only)

  def _call_paged_attention(
      q, k, v, cache, kv_lens, page_indices, query_lens, distribution
  ):
    cu_q_lens = jnp.pad(jnp.cumsum(query_lens, dtype=jnp.int32), (1, 0))
    # `metadata.distribution` has shape `[num_groups, 3]`; `shard_map` slices
    # axis 0 across `meta_spec = P(dp_spec)` without squeezing it, so each DP
    # group receives its own `[1, 3]` slice here.
    return _paged_attention(
        q, k, v, cache, kv_lens, page_indices.reshape(-1), cu_q_lens,
        jnp.squeeze(distribution, axis=0),
        decode_only=decode_only,
        max_q_len=max_q_len,
        backend=backend,
        use_causal_mask=use_causal_mask,
        update_kv_cache=update_kv_cache,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        out_dtype=out_dtype,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        canonical=canonical,
        kv_compute_size=kv_compute_size,
    )

  num_groups = metadata.distribution.shape[0]
  if mesh is None:
    if num_groups != 1:
      raise ValueError(
          f'Got {num_groups} DP groups, which need a mesh to run over.'
      )
    return _call_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        jnp.asarray(metadata.kv_lens, dtype=jnp.int32),
        jnp.asarray(metadata.page_indices[cache_name], dtype=jnp.int32),
        jnp.asarray(metadata.query_lens, dtype=jnp.int32),
        jnp.asarray(metadata.distribution, dtype=jnp.int32),
    )

  manual = set(mesh.manual_axes)
  if num_groups == 1:
    dp_axes = ()
  else:
    dp_axes = tuple(
        axis
        for axis in mesh.axis_names
        if axis in ('dp', 'fsdp') and axis not in manual
    )
    mesh_groups = math.prod(mesh.shape[axis] for axis in dp_axes)
    if num_groups != mesh_groups:
      raise ValueError(
          f'Got {num_groups} DP groups, but the mesh axes {dp_axes} hold'
          f' {mesh_groups}.'
      )

  tp_spec = 'tp' if 'tp' in mesh.shape and 'tp' not in manual else None
  if tp_spec is not None:
    tp_size = mesh.shape[tp_spec]
    if keys.shape[1] < tp_size:
      if tp_size % keys.shape[1] != 0:
        raise ValueError(
            f'tp_size ({tp_size}) must be divisible by '
            f'num_kv_heads ({keys.shape[1]}).'
        )
      reps = tp_size // keys.shape[1]
      keys = jnp.repeat(keys, reps, axis=1)
      values = jnp.repeat(values, reps, axis=1)
    elif keys.shape[1] % tp_size != 0:
      raise ValueError(
          f'num_kv_heads ({keys.shape[1]}) must be divisible by '
          f'tp_size ({tp_size}).'
      )

    if kv_cache.shape[2] * kv_cache.shape[3] < 2 * keys.shape[1]:
      raise ValueError(
          'kv_cache head capacity '
          f'({kv_cache.shape[2] * kv_cache.shape[3] // 2}) must be at least '
          f'padded num_kv_heads ({keys.shape[1]}).'
      )

  qkv_spec = P(dp_axes, tp_spec, None)
  meta_spec = P(dp_axes)
  cache_spec = P(dp_axes, None, tp_spec, None, None)
  return shard_map(
      _call_paged_attention,
      mesh=mesh,
      in_specs=(
          qkv_spec,  # queries
          qkv_spec,  # keys
          qkv_spec,  # values
          cache_spec,  # kv_cache
          meta_spec,  # kv_lens
          meta_spec,  # page_indices
          meta_spec,  # query_lens
          meta_spec,  # distribution
      ),
      out_specs=(qkv_spec, cache_spec),
      check_rep=False,
  )(
      queries,
      keys,
      values,
      kv_cache,
      jnp.asarray(metadata.kv_lens, dtype=jnp.int32),
      jnp.asarray(metadata.page_indices[cache_name], dtype=jnp.int32),
      jnp.asarray(metadata.query_lens, dtype=jnp.int32),
      jnp.asarray(metadata.distribution, dtype=jnp.int32),
  )


# TODO(yatlas): Inline `_paged_attention` into `paged_attention`'s
# `shard_map` body; it has no other callers, so the separate signature and
# docstring are duplicated boilerplate.
def _paged_attention(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    decode_only: bool,
    max_q_len: int | None,
    backend: str | None,
    use_causal_mask: bool,
    update_kv_cache: bool,
    sm_scale: float,
    sliding_window: int | None,
    soft_cap: float | None,
    out_dtype: Any,
    mask_value: float | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    canonical: bool = False,
    kv_compute_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Dispatches paged attention to the backend's kernel.

  Args:
    queries: `[max_num_tokens, num_q_heads, head_dim]`.
    keys: `[max_num_tokens, num_kv_heads, head_dim]`.
    values: `[max_num_tokens, num_kv_heads, head_dim]`.
    kv_cache: the 5D cache described in the module docstring.
    kv_lens: `i32[max_num_seqs]`, including this step's tokens.
    page_indices: `i32[max_num_seqs * pages_per_seq]`.
    cu_q_lens: `i32[max_num_seqs + 1]`.
    distribution: `i32[3]`; `distribution[-1]` is the active sequence count.
    decode_only: static promise of one query token per sequence. On GPU it
      enables vLLM's split-KV decode launch.
    max_q_len: static per-sequence query bound for the JAX path; tokens past it
      are dropped. Defaults to `max_num_tokens`.
    backend: `"tpu"`, `"gpu"`, or anything else for the JAX path. Defaults to
      `jax.default_backend()`.
    use_causal_mask: whether to apply causal masking.
    update_kv_cache: whether to write `keys`/`values` into the cache. Shared-KV
      layers pass False.
    sm_scale: softmax scale.
    sliding_window: a query at position `p` sees keys in `(p - window, p]`.
    soft_cap: optional tanh logit soft-cap.
    out_dtype: defaults to the query dtype.
    mask_value: masked logit value. Ignored on GPU, which uses -inf.
    q_scale: query dequantization scale. Not supported on GPU.
    k_scale: key dequantization scale. Not supported on GPU.
    v_scale: value dequantization scale. Not supported on GPU.
    canonical: see `paged_attention`.
    kv_compute_size: see `paged_attention`.
  """
  backend = backend or jax.default_backend()
  page_indices = jnp.maximum(page_indices, 0)
  args = (queries, keys, values, kv_cache, kv_lens, page_indices, cu_q_lens,
          distribution)
  common = dict(
      use_causal_mask=use_causal_mask,
      sm_scale=sm_scale,
      sliding_window=sliding_window,
      soft_cap=soft_cap,
      out_dtype=out_dtype or queries.dtype,
      mask_value=mask_value,
      q_scale=q_scale,
      k_scale=k_scale,
      v_scale=v_scale,
  )

  # Backends are imported lazily so the TPU path only loads Pallas/Mosaic on
  # TPU and the GPU path only loads triton and jax_triton on GPU.
  # pylint: disable=g-import-not-at-top
  if backend == "tpu":
    if canonical:
      from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import wrapper as batched_rpa_wrapper

      kernel_fn = functools.partial(
          batched_rpa_wrapper.ragged_paged_attention,
          **common,
          update_kv_cache=update_kv_cache,
          kv_compute_size=128 if kv_compute_size is None else kv_compute_size,
          is_zero_tim=True,
      )
    else:
      try:
        from tokamax import ops as tokamax_ops

        kernel_fn = functools.partial(
            tokamax_ops.ragged_paged_attention,
            **common,
            skip_kv_update=not update_kv_cache,
            implementation="mosaic_tpu",
        )
      except ImportError:
        from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import wrapper as batched_rpa_wrapper

        kernel_fn = functools.partial(
            batched_rpa_wrapper.ragged_paged_attention,
            **common,
            update_kv_cache=update_kv_cache,
            is_zero_tim=False,
        )
  elif backend == "gpu":
    from tunix.models import paged_attention_vllm_gpu

    kernel_fn = functools.partial(
        paged_attention_vllm_gpu.paged_attention,
        **common,
        update_kv_cache=update_kv_cache,
        decode_only=decode_only,
    )
  else:
    from tunix.models import paged_attention_jax

    kernel_fn = functools.partial(
        paged_attention_jax.paged_attention,
        **common,
        update_kv_cache=update_kv_cache,
        max_q_len=max_q_len,
    )

  return kernel_fn(*args)
