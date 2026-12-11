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
"""Zero-TIM canonical Batched RPA and Splash Attention entry points.

Both sampler (ragged paged attention over a 5D KV cache) and learner (dense
right-padded causal Splash Attention) pre-scale queries identically via
`scale_query_canonical` (`hard_upcast -> * scale -> hard_round(bf16)`) and run
online `float32` softmax in fixed `kv_compute_size = 128` key blocks with
`o * (1.0 / l)` normalization. On TPU, Batched RPA (`is_zero_tim=True`) and
Tokamax Splash Attention (`block_kv_compute=128, use_base2_exp=False,
fuse_reciprocal=True`) agree bit-for-bit across decode, prefill, mixed steps,
and arbitrary `bkv_sz` multiples of 128. On CPU, both dispatch to the identical
pure-JAX block-wise online-softmax reference over the same 5D KV cache layout.
"""

from __future__ import annotations

import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from tokamax._src.ops.splash_attention import splash_attention_kernel as splash_lib
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib
from tunix.experimental.zero_tim_kernel import fixed_order_reduce
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel.batched_rpa import configs
from tunix.experimental.zero_tim_kernel.batched_rpa import wrapper as batched_rpa_wrapper

MeshLike = jax.sharding.Mesh | jax.sharding.AbstractMesh
AxisSpec = str | tuple[str, ...] | None

DEFAULT_KV_COMPUTE_SIZE = 128
_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def scale_query_canonical(query_proj: jax.Array, scale: float) -> jax.Array:
  """Pre-scales Q identically for Batched RPA (`sm_scale=1.0`) and Splash."""
  scaled = fixed_order_reduce.hard_upcast(query_proj) * jnp.float32(scale)
  return fixed_order_reduce.hard_round(scaled, query_proj.dtype)


def _online_softmax_causal_blocks(
    q_scaled: jax.Array,  # [Q, QH, D]
    k_seq: jax.Array,  # [S_pad, KH, D]
    v_seq: jax.Array,  # [S_pad, KH, D]
    *,
    q_positions: jax.Array,  # [Q] int32
    kv_len: jax.Array,  # scalar int32
    kv_compute_size: int,
    out_dtype: jnp.dtype,
) -> jax.Array:
  """Pure-JAX causal online softmax in fixed `kv_compute_size` key blocks.

  Matches Batched RPA (`is_zero_tim=True`) and Tokamax Splash Attention
  (`use_base2_exp=False, fuse_reciprocal=True`) block-by-block arithmetic for
  deterministic CPU verification.

  Args:
    q_scaled: Pre-scaled queries `[Q, QH, D]`.
    k_seq: Keys `[S_pad, KH, D]` where `S_pad` is a multiple of
      `kv_compute_size`.
    v_seq: Values `[S_pad, KH, D]` matching `k_seq`.
    q_positions: Absolute KV position of each query `[Q]`.
    kv_len: Valid key length (keys `>= kv_len` are masked out).
    kv_compute_size: Key sub-block size (128).
    out_dtype: Output dtype.

  Returns:
    Attention output `[Q, QH, D]` in `out_dtype`.
  """
  q_len, qh, head_dim = map(int, q_scaled.shape)
  s_pad, kh, _ = map(int, k_seq.shape)
  if qh % kh != 0:
    raise ValueError(f"num_q_heads ({qh}) must be divisible by num_kv_heads ({kh}).")
  if s_pad % kv_compute_size != 0:
    raise ValueError(
        f"s_pad ({s_pad}) must be a multiple of kv_compute_size ({kv_compute_size})."
    )
  group = qh // kh
  q_f32 = fixed_order_reduce.hard_upcast(q_scaled).reshape(q_len, kh, group, head_dim)
  k_f32 = fixed_order_reduce.hard_upcast(k_seq)
  v_f32 = fixed_order_reduce.hard_upcast(v_seq)

  num_blocks = s_pad // kv_compute_size
  k_blocks = k_f32.reshape(num_blocks, kv_compute_size, kh, head_dim)
  v_blocks = v_f32.reshape(num_blocks, kv_compute_size, kh, head_dim)
  k_offsets = jnp.arange(kv_compute_size, dtype=jnp.int32)
  def _attend_one_query(inputs_q):
    q_row, q_pos = inputs_q  # q_row: [KH, G, D], q_pos: scalar int32
    m_init = jnp.full((kh, group, 1), -jnp.inf, dtype=jnp.float32)
    l_init = jnp.zeros((kh, group, 1), dtype=jnp.float32)
    acc_init = jnp.zeros((kh, group, head_dim), dtype=jnp.float32)

    def _step(carry, inputs_k):
      m_prev, l_prev, acc_prev = carry
      blk_idx, k_blk, v_blk = inputs_k
      k_pos = blk_idx * kv_compute_size + k_offsets
      valid_k = (k_pos <= q_pos) & (k_pos < kv_len)
      qk = jnp.einsum(
          "kgh,skh->kgs", q_row, k_blk, preferred_element_type=jnp.float32
      )
      qk = jnp.where(valid_k[None, None, :], qk, jnp.float32(_MASK_VALUE))
      m_curr = jnp.max(qk, axis=-1, keepdims=True)
      m_next = jnp.maximum(m_prev, m_curr)
      alpha = jnp.exp(m_prev - m_next)
      p = jnp.exp(qk - m_next)
      l_next = alpha * l_prev + jnp.sum(
          p, axis=-1, keepdims=True, dtype=jnp.float32
      )
      pv = jnp.einsum(
          "kgs,skh->kgh", p, v_blk, preferred_element_type=jnp.float32
      )
      acc_next = alpha * acc_prev + pv
      return (m_next, l_next, acc_next), None

    (_, l_final, acc_final), _ = lax.scan(
        _step,
        (m_init, l_init, acc_init),
        (jnp.arange(num_blocks, dtype=jnp.int32), k_blocks, v_blocks),
    )
    l_inv = jnp.where(
        l_final == 0.0, jnp.float32(0.0), jnp.float32(1.0) / l_final
    )
    return fixed_order_reduce.hard_round(
        (acc_final * l_inv).reshape(qh, head_dim), out_dtype
    )

  # Evaluate one query row at a time via `lax.map` so XLA CPU emits the
  # identical contraction for Q=1 decode and Q=L prefill (0-ULP CPU parity).
  return lax.map(_attend_one_query, (q_f32, q_positions.astype(jnp.int32)))


def _batched_rpa_cpu_reference(
    q_scaled: jax.Array,  # [T, QH, D]
    keys: jax.Array,  # [T, KH, D]
    values: jax.Array,  # [T, KH, D]
    kv_cache: jax.Array,  # [P, PS, C, PACK, D_pad]
    kv_lens: jax.Array,  # [max_seqs]
    page_indices: jax.Array,  # [max_seqs * pages_per_seq] or [max_seqs, pages_per_seq]
    cu_q_lens: jax.Array,  # [max_seqs + 1]
    distribution: jax.Array,  # [3]
    *,
    kv_compute_size: int,
    update_kv_cache: bool,
    out_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
  """CPU reference implementing 5D KV update + `kv_compute_size` causal attention."""
  max_tokens, qh, head_dim = map(int, q_scaled.shape)
  _, kh, _ = map(int, keys.shape)
  num_pages, page_size, head_groups, packing, d_pad = map(int, kv_cache.shape)
  if d_pad < head_dim:
    raise ValueError(f"kv_cache head_dim ({d_pad}) < query head_dim ({head_dim}).")
  if head_groups * packing < 2 * kh:
    raise ValueError(
        f"kv_cache head slots ({head_groups * packing}) < 2 * num_kv_heads ({2 * kh})."
    )
  max_seqs = int(kv_lens.shape[0])
  page_indices_i32 = jnp.maximum(jnp.asarray(page_indices, jnp.int32), 0)
  if page_indices_i32.ndim == 1:
    if int(page_indices_i32.shape[0]) % max_seqs != 0:
      raise ValueError(
          f"Flat page_indices length ({page_indices_i32.shape[0]}) is not"
          f" divisible by max_seqs ({max_seqs})."
      )
    page_table = page_indices_i32.reshape(max_seqs, -1)
  elif page_indices_i32.ndim == 2:
    page_table = page_indices_i32
  else:
    raise ValueError(f"page_indices must be 1D or 2D, got {page_indices_i32.shape}.")

  pages_per_seq = int(page_table.shape[1])
  max_kv_cap = pages_per_seq * page_size
  s_pad = model_contracts.round_up(max_kv_cap, kv_compute_size)
  num_seqs = jnp.asarray(distribution, jnp.int32)[2]
  kv_lens_i32 = jnp.asarray(kv_lens, jnp.int32)
  cu_q_i32 = jnp.asarray(cu_q_lens, jnp.int32)

  kv_flat = kv_cache.reshape(num_pages, page_size, head_groups * packing, d_pad)
  k_cast = keys.astype(kv_cache.dtype)
  v_cast = values.astype(kv_cache.dtype)
  k_slots = 2 * jnp.arange(kh, dtype=jnp.int32)
  v_slots = k_slots + 1

  # Step 1: Write active sequence K/V tokens into the 5D paged KV cache.
  if update_kv_cache:
    tok_idx = jnp.arange(max_tokens, dtype=jnp.int32)

    def _update_seq(seq_idx, cache_buf):
      is_live = seq_idx < num_seqs
      q_start = cu_q_i32[seq_idx]
      q_end = cu_q_i32[seq_idx + 1]
      q_len = q_end - q_start
      kv_start = kv_lens_i32[seq_idx] - q_len

      def _write_tok(t_i, buf):
        in_seq = is_live & (t_i >= q_start) & (t_i < q_end)
        pos = jnp.where(in_seq, kv_start + (t_i - q_start), jnp.int32(0))
        p_slot = jnp.minimum(pos // page_size, pages_per_seq - 1)
        p_off = pos % page_size
        phys_page = page_table[seq_idx, p_slot]

        def _do_write(b):
          b = b.at[phys_page, p_off, k_slots, :head_dim].set(k_cast[t_i])
          b = b.at[phys_page, p_off, v_slots, :head_dim].set(v_cast[t_i])
          return b

        return lax.cond(in_seq, _do_write, lambda b: b, buf)

      return lax.fori_loop(0, max_tokens, _write_tok, cache_buf)

    kv_flat = lax.fori_loop(0, max_seqs, _update_seq, kv_flat)

  # Step 2: Gather each active sequence's KV history and run block-wise attention.
  out_buf = jnp.zeros((max_tokens, qh, head_dim), dtype=out_dtype)
  kv_idx_grid = jnp.arange(max_kv_cap, dtype=jnp.int32)
  page_slot_grid = kv_idx_grid // page_size
  page_off_grid = kv_idx_grid % page_size

  def _attend_seq(seq_idx, acc_out):
    is_live = seq_idx < num_seqs
    q_start = cu_q_i32[seq_idx]
    q_end = cu_q_i32[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_i32[seq_idx]
    kv_start = kv_len - q_len

    def _run_seq(out_arr):
      phys_pages = page_table[seq_idx, page_slot_grid]
      k_full = kv_flat[phys_pages, page_off_grid][:, k_slots, :head_dim]
      v_full = kv_flat[phys_pages, page_off_grid][:, v_slots, :head_dim]
      if s_pad != max_kv_cap:
        pad_s = s_pad - max_kv_cap
        k_full = jnp.pad(k_full, ((0, pad_s), (0, 0), (0, 0)))
        v_full = jnp.pad(v_full, ((0, pad_s), (0, 0), (0, 0)))
      tok_offsets = jnp.arange(max_tokens, dtype=jnp.int32)
      in_seq = (tok_offsets >= q_start) & (tok_offsets < q_end)
      q_positions = jnp.where(in_seq, kv_start + (tok_offsets - q_start), jnp.int32(-1))
      seq_out = _online_softmax_causal_blocks(
          q_scaled,
          k_full,
          v_full,
          q_positions=q_positions,
          kv_len=kv_len,
          kv_compute_size=kv_compute_size,
          out_dtype=out_dtype,
      )
      return jnp.where(in_seq[:, None, None], seq_out, out_arr)

    return lax.cond(is_live & (q_len > 0), _run_seq, lambda a: a, acc_out)

  out_buf = lax.fori_loop(0, max_seqs, _attend_seq, out_buf)
  new_kv_cache = kv_flat.reshape(num_pages, page_size, head_groups, packing, d_pad)
  return out_buf, new_kv_cache


def canonical_batched_rpa_local(
    queries: jax.Array,  # [max_tokens, QH_local, D]
    keys: jax.Array,  # [max_tokens, KH_local, D]
    values: jax.Array,  # [max_tokens, KH_local, D]
    kv_cache: jax.Array,  # [pages, page_size, C_local, pack, D_pad]
    kv_lens: jax.Array,  # [max_seqs]
    page_indices: jax.Array,  # [max_seqs * pages_per_seq] or [max_seqs, pages_per_seq]
    cu_q_lens: jax.Array,  # [max_seqs + 1]
    distribution: jax.Array,  # [3]
    *,
    sm_scale: float,
    kv_compute_size: int = DEFAULT_KV_COMPUTE_SIZE,
    update_kv_cache: bool = True,
    use_causal_mask: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Runs per-shard Zero-TIM Batched RPA (`is_zero_tim=True`) on TPU or CPU.

  Args:
    queries: Per-shard queries `[T, QH_local, D]`.
    keys: Per-shard keys `[T, KH_local, D]`.
    values: Per-shard values `[T, KH_local, D]`.
    kv_cache: Native 5D `HEAD_ALONG_SUBLANE` paged KV cache.
    kv_lens: Sequence KV lengths `[max_seqs]`.
    page_indices: Flat or 2D physical page table.
    cu_q_lens: Cumulative query starts `[max_seqs + 1]`.
    distribution: `[decode_end, prefill_end, total_seqs]`.
    sm_scale: Attention softmax scale (applied canonically to Q before kernel).
    kv_compute_size: Fixed online-softmax key sub-block size (128).
    update_kv_cache: Whether to write `keys`/`values` into `kv_cache`.
    use_causal_mask: Must be True (non-causal Zero-TIM RPA is unsupported).

  Returns:
    `(output, updated_kv_cache)`.
  """
  if not use_causal_mask:
    raise ValueError("canonical_batched_rpa_local requires use_causal_mask=True.")
  if kv_cache.dtype != jnp.bfloat16:
    raise ValueError(
        "Zero-TIM canonical Batched RPA requires bfloat16 kv_cache, got"
        f" {kv_cache.dtype}."
    )
  q_scaled = scale_query_canonical(queries, sm_scale)
  page_indices_i32 = jnp.maximum(jnp.asarray(page_indices, jnp.int32), 0)
  if jax.default_backend() == "tpu":
    page_indices_flat = page_indices_i32.reshape(-1)
    out, new_kv_cache = batched_rpa_wrapper.ragged_paged_attention(
        q_scaled,
        keys,
        values,
        kv_cache,
        jnp.asarray(kv_lens, jnp.int32),
        page_indices_flat,
        jnp.asarray(cu_q_lens, jnp.int32),
        jnp.asarray(distribution, jnp.int32),
        sm_scale=1.0,
        out_dtype=queries.dtype,
        use_causal_mask=True,
        update_kv_cache=update_kv_cache,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        kv_compute_size=kv_compute_size,
        is_zero_tim=True,
    )
    return out, new_kv_cache
  return _batched_rpa_cpu_reference(
      q_scaled,
      keys,
      values,
      kv_cache,
      kv_lens,
      page_indices_i32,
      cu_q_lens,
      distribution,
      kv_compute_size=kv_compute_size,
      update_kv_cache=update_kv_cache,
      out_dtype=queries.dtype,
  )


def canonical_splash_attention(
    query_proj: jax.Array,  # [B, S, QH, D]
    key_proj: jax.Array,  # [B, S, KH, D]
    value_proj: jax.Array,  # [B, S, KH, D]
    *,
    mesh: MeshLike | None,
    scale: float,
    tp_axis: AxisSpec = "tp",
    kv_compute_size: int = DEFAULT_KV_COMPUTE_SIZE,
) -> jax.Array:
  """Right-padded causal Splash Attention bit-exact with Batched RPA.

  Args:
    query_proj: Queries `[B, S, QH, D]`.
    key_proj: Keys `[B, S, KH, D]`.
    value_proj: Values `[B, S, KH, D]`.
    mesh: Optional device mesh for head-axis `shard_map`.
    scale: Softmax scale (applied canonically to Q).
    tp_axis: Head sharding axis name(s) on `mesh`, or `None`.
    kv_compute_size: Online-softmax key sub-block size (128).

  Returns:
    Attention output `[B, S, QH, D]` in `query_proj.dtype`.
  """
  q_scaled = scale_query_canonical(query_proj, scale)
  s = int(q_scaled.shape[1])
  if s % kv_compute_size != 0:
    raise ValueError(
        f"canonical_splash_attention requires S ({s}) to be a multiple of"
        f" kv_compute_size ({kv_compute_size})."
    )
  if jax.default_backend() == "tpu":
    block_q = 512 if s % 512 == 0 else (256 if s % 256 == 0 else 128)
    block_kv = (
        512
        if s % 512 == 0
        else (256 if s % 256 == 0 else kv_compute_size)
    )
    block_bwd = 256 if s % 256 == 0 else kv_compute_size
    splash_fn = splash_lib.make_splash_mqa_single_device(
        mask=mask_lib.CausalMask((s, s)),
        config=splash_lib.SplashConfig(
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=kv_compute_size,
            block_q_dkv=block_bwd,
            block_kv_dkv=block_bwd,
            block_kv_dkv_compute=block_bwd,
            block_q_dq=block_bwd,
            block_kv_dq=block_bwd,
            use_base2_exp=False,
            fuse_reciprocal=True,
        ),
    )

    def _run_local(q_l: jax.Array, k_l: jax.Array, v_l: jax.Array) -> jax.Array:
      b_l, s_l, qh_l, d_l = q_l.shape
      kh_l = k_l.shape[2]
      q_mqa = jnp.transpose(q_l, (0, 2, 1, 3)).reshape(
          b_l, kh_l, qh_l // kh_l, s_l, d_l
      )
      k_mqa = jnp.transpose(k_l, (0, 2, 1, 3))
      v_mqa = jnp.transpose(v_l, (0, 2, 1, 3))
      out_raw = jax.vmap(jax.vmap(splash_fn))(q_mqa, k_mqa, v_mqa)
      return jnp.transpose(
          out_raw.reshape(b_l, qh_l, s_l, d_l), (0, 2, 1, 3)
      ).astype(query_proj.dtype)
  else:
    out_dtype = query_proj.dtype

    def _run_local(q_l: jax.Array, k_l: jax.Array, v_l: jax.Array) -> jax.Array:
      q_positions = jnp.arange(s, dtype=jnp.int32)
      kv_len = jnp.int32(s)

      def _one_seq(q_1, k_1, v_1):
        return _online_softmax_causal_blocks(
            q_1,
            k_1,
            v_1,
            q_positions=q_positions,
            kv_len=kv_len,
            kv_compute_size=kv_compute_size,
            out_dtype=out_dtype,
        )

      return jax.vmap(_one_seq)(q_l, k_l, v_l)

  if mesh is not None and tp_axis is not None:
    axes = (tp_axis,) if isinstance(tp_axis, str) else tuple(tp_axis)
    manual = set(mesh.manual_axes)
    active_axes = tuple(
        ax
        for ax in axes
        if ax in mesh.shape and ax not in manual and mesh.shape[ax] > 1
    )
    if active_axes:
      tp_spec = active_axes[0] if len(active_axes) == 1 else active_axes
      spec = P(None, None, tp_spec, None)
      return jax.shard_map(
          _run_local,
          mesh=mesh,
          in_specs=(spec, spec, spec),
          out_specs=spec,
          check_vma=False,
      )(q_scaled, key_proj, value_proj)
  return _run_local(q_scaled, key_proj, value_proj)
