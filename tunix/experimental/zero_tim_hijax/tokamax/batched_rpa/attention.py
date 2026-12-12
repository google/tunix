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
"""Stateless FlashAttention math, QK masking, and online-softmax updates."""

from collections.abc import Sequence

import jax
from jax import lax
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import configs
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import utils


def init_softmax_values(
    sink: jax.Array | None,
    *,
    cfgs: configs.RpaConfigs,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns initial `(m, l, acc)` arrays prior to schedule execution."""
  dtype = cfgs.layout.softmax_dtype
  if sink is None:
    m = jnp.full(cfgs.lm_scratch_shape, -jnp.inf, dtype=dtype)
    l = jnp.zeros(cfgs.lm_scratch_shape, dtype=dtype)
  else:
    m = jnp.concat([sink * cfgs.softmax_log_scale] * cfgs.bq_sz, axis=1)
    m = m.astype(dtype)
    l = jnp.ones(cfgs.lm_scratch_shape, dtype=dtype)
  acc = jnp.zeros(cfgs.acc_scratch_shape, dtype=dtype)
  return m, l, acc


def build_qk_mask(
    shape: tuple[int, int, int, int],
    *,
    bq_start: int,
    causal_offset: Sequence[jax.Array],
    k_min: Sequence[jax.Array] | None = None,
    k_max: Sequence[jax.Array] | None = None,
    cfgs: configs.RpaConfigs,
) -> list[jax.Array]:
  """Builds the per-batch-lane QK masks.

  Causal attention combines the causal, sliding-window, and `[k_min, k_max)`
  masks. Non-causal attention bounds keys by `k_max` only.
  """
  b, _, tq, s = shape

  # Keep iotas as rank-3 tensors with singleton dims to avoid allocating a
  # (k_heads, tq, s) integer tensor for q_iota - kv_iota.
  kv_iota = lax.broadcasted_iota(jnp.int32, (1, 1, s), 2)

  if not cfgs.model.causal:
    # Every query sees its sequence's whole KV range: the scheduler sets `k_max`
    # to the sequence's KV length minus this tile's start. Sliding window and
    # attention scopes are rejected for non-causal in `validate_inputs`.
    assert k_max is not None
    return [
        jnp.broadcast_to(kv_iota < k_max[b_idx], (1, tq, s))
        for b_idx in range(b)
    ]

  q_iota = lax.broadcasted_iota(jnp.int32, (1, tq, 1), 1)
  q_iota //= cfgs.aligned_num_q_heads_per_kv_head

  masks = []
  for b_idx in range(b):
    offset = causal_offset[b_idx] - bq_start
    kv_bound = kv_iota + offset
    mask_b = q_iota >= kv_bound
    if (sliding_window := cfgs.model.sliding_window) is not None:
      mask_b = jnp.logical_and(mask_b, q_iota < kv_bound + sliding_window)
    if k_min is not None:
      mask_b = jnp.logical_and(mask_b, kv_iota >= k_min[b_idx])
    if k_max is not None:
      mask_b = jnp.logical_and(mask_b, kv_iota < k_max[b_idx])
    masks.append(mask_b)

  return masks


def _scale_scores(
    qk: jax.Array,
    k_scale: jax.Array | float | None,
    *,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
  """Scales f32 scores into cfgs.softmax_log_scale units, in the softmax dtype.

  One static multiply applies every scale. With an 8-bit qk it runs after the
  cast to the softmax dtype, which is cheaper than an f32 multiply on the full
  score tile; the extra rounding is small next to the 8-bit quantization error.
  """
  softmax_dtype = cfgs.layout.softmax_dtype
  if cfgs.serve.per_token_scale:
    assert isinstance(k_scale, jax.Array)
    qk *= k_scale
  log_scale = cfgs.softmax_log_scale
  if cfgs.model.soft_cap is not None:
    soft_cap = cfgs.model.soft_cap
    qk = (soft_cap * log_scale) * jnp.tanh(qk * (cfgs.score_scale / soft_cap))
    return qk.astype(softmax_dtype)
  if cfgs.serve.qk_is_8bit:
    return qk.astype(softmax_dtype) * (cfgs.score_scale * log_scale)
  return (qk * (cfgs.score_scale * log_scale)).astype(softmax_dtype)


def _split_chunks(x: jax.Array, n: int, axis: int = -1) -> jax.Array:
  """Splits `axis` into `n` chunks along a new axis 1."""
  if n == 1:
    return x[:, jnp.newaxis]
  axis %= x.ndim
  u = x.shape[axis] // n
  return jnp.stack(
      [lax.slice_in_dim(x, c * u, (c + 1) * u, axis=axis) for c in range(n)],
      axis=1,
  )
def qk_softmax_step(
    q: jax.Array,  # [B, H_kv, TQ, D]
    k: jax.Array,  # [B, H_kv, D, S] (SEQ) or [B, H_kv, S, D] (HEAD)
    m_prev: jax.Array,  # [H_kv, TQ, 128]
    l_prev: jax.Array,  # [H_kv, TQ, 128]
    is_last_k: Sequence[jax.Array | bool],
    *,
    custom_mask: Sequence[jax.Array],
    cfgs: configs.RpaConfigs,
    k_scale: jax.Array | float | None = None,
    attention_sink: jax.Array | None = None,
) -> tuple[
    jax.Array,
    list[jax.Array],
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  """Computes `QK^T`, applies masking/scaling, and advances online `(m, l)`."""
  b, k_heads, tq, h_size = q.shape
  softmax_dtype = cfgs.layout.softmax_dtype

  if cfgs.serve.scale_q is not None:
    q = q / cfgs.serve.scale_q
    if jnp.issubdtype(k.dtype, jnp.floating):
      dtype_info = jnp.finfo(k.dtype)
      q = jnp.clip(q, min=float(dtype_info.min), max=float(dtype_info.max))
    q = q.astype(k.dtype)

  if cfgs.is_seq_along_lane:
    s = k.shape[-1]
    qk = lax.dot(
        q.reshape(-1, tq, h_size),
        k.reshape(-1, h_size, s),
        dimension_numbers=(([2], [1]), ([0], [0])),
        preferred_element_type=jnp.float32,
    )
  else:
    s = k.shape[-2]
    qk = lax.dot(
        q.reshape(-1, tq, h_size),
        k.reshape(-1, s, h_size),
        dimension_numbers=(([2], [2]), ([0], [0])),
        preferred_element_type=jnp.float32,
    )
  qk = qk.reshape(b, k_heads, tq, s)

  qk = _scale_scores(qk, k_scale, cfgs=cfgs)
  exp = jnp.exp2 if cfgs.use_base2_softmax else jnp.exp

  qk_masked = [
      jnp.where(custom_mask[b_idx], qk[b_idx], cfgs.model.mask_value)
      for b_idx in range(cfgs.block.batch_size)
  ]
  qk = jnp.stack(qk_masked, axis=0)

  u = s if cfgs.model.kv_compute_size is None else cfgs.model.kv_compute_size
  if u <= 0 or s % u:
    raise ValueError(f"kv tile of {s} is not a multiple of kv_compute_size={u}.")
  n = s // u
  qk = _split_chunks(qk, n)

  m_curr = jnp.max(qk, axis=-1, keepdims=True)
  alpha_list = []
  m_chunk_list = []
  m_next_list = []
  m_reset = (
      -jnp.inf
      if attention_sink is None
      else attention_sink * cfgs.softmax_log_scale
  )

  for b_idx in range(cfgs.block.batch_size):
    for c_idx in range(n):
      m_next_b = jnp.maximum(m_prev, m_curr[b_idx, c_idx])
      alpha_list.append(exp(m_prev - m_next_b))
      m_chunk_list.append(m_next_b)
      m_prev = m_next_b
    m_next_list.append(m_prev)
    m_prev = jnp.where(is_last_k[b_idx], m_reset, m_prev)

  m_chunk = jnp.stack(m_chunk_list, axis=0).reshape(b, n, *m_prev.shape)
  m_next = jnp.stack(m_next_list, axis=0)
  p = exp(qk - utils.broadcast_minor(m_chunk, qk.shape))
  p_rowsum = jnp.sum(p, axis=-1, keepdims=True, dtype=softmax_dtype)

  l_next_list = []
  l_reset = 0.0 if attention_sink is None else 1.0
  for b_idx in range(cfgs.block.batch_size):
    for c_idx in range(n):
      l_prev = alpha_list[b_idx * n + c_idx] * l_prev + p_rowsum[b_idx, c_idx]
    l_next_list.append(l_prev)
    if cfgs.fuse_accum or attention_sink is not None:
      l_prev = jnp.where(is_last_k[b_idx], l_reset, l_prev)

  l_next = jnp.stack(l_next_list, axis=0)
  return p, alpha_list, m_next, l_next, m_prev, l_prev


def pv_step(
    p: jax.Array,  # [B, N, H_kv, TQ, U]
    v: jax.Array,  # [B, H_kv, D, S] (SEQ) or [B, H_kv, S, D] (HEAD)
    alpha_list: list[jax.Array],
    o_prev: jax.Array,  # [H_kv, TQ, D]
    is_last_k: Sequence[jax.Array | bool],
    *,
    cfgs: configs.RpaConfigs,
    v_scale: jax.Array | float | None = None,
    attention_sink: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Computes `PV` and rescales/accumulates into `o_prev` across batch lanes."""
  b, n, k_heads, tq, s = p.shape
  softmax_dtype = cfgs.layout.softmax_dtype
  v = _split_chunks(v, n, axis=-1 if cfgs.is_seq_along_lane else -2)

  if cfgs.serve.per_token_scale:
    assert isinstance(v_scale, jax.Array)
    v_sc = _split_chunks(v_scale[:, :, jnp.newaxis, :], n)
    p = p.astype(v_sc.dtype) * v_sc

  if cfgs.serve.quantize_p:
    p = p.astype(v.dtype)

  mxu_col = pltpu.get_tpu_info().mxu_column_size
  if cfgs.is_seq_along_lane:
    h_size = v.shape[-2]
    v_mat = v.reshape(-1, h_size, s)
    # Zero-TIM on v6e (256x256 MXU): Mosaic lowers f32 x bf16 dots differently
    # when both tq < mxu_col and h_size < mxu_col (e.g. decode or small bq_c_sz
    # with head_dim=128) vs Splash Attention (tq >= 256). Duplicate v along
    # head_dim to mxu_col (not zero-pad, which MLIR folds away) for bit-exact
    # parity with zero extra MXU passes.
    pad_h = (
        mxu_col - h_size
        if cfgs.model.is_zero_tim and h_size < mxu_col and tq < mxu_col
        else 0
    )
    if pad_h > 0:
      v_mat = jnp.concatenate([v_mat, v_mat[:, :pad_h, :]], axis=1)
    pv = lax.dot(
        p.reshape(-1, tq, s),
        v_mat,
        dimension_numbers=(([2], [2]), ([0], [0])),
        preferred_element_type=jnp.float32,
    )
    if pad_h > 0:
      pv = pv[..., :h_size]
  else:
    h_size = v.shape[-1]
    v_mat = v.reshape(-1, s, h_size)
    pad_h = (
        mxu_col - h_size
        if cfgs.model.is_zero_tim and h_size < mxu_col and tq < mxu_col
        else 0
    )
    if pad_h > 0:
      v_mat = jnp.concatenate([v_mat, v_mat[..., :pad_h]], axis=-1)
    pv = lax.dot(
        p.reshape(-1, tq, s),
        v_mat,
        dimension_numbers=(([2], [1]), ([0], [0])),
        preferred_element_type=jnp.float32,
    )
    if pad_h > 0:
      pv = pv[..., :h_size]
  pv = pv.astype(softmax_dtype).reshape(b, n, k_heads, tq, h_size)

  if not cfgs.serve.per_token_scale and cfgs.serve.scale_v is not None:
    pv *= cfgs.serve.scale_v

  o_next_list = []
  for b_idx in range(cfgs.block.batch_size):
    for c_idx in range(n):
      alpha_b = utils.broadcast_minor(
          alpha_list[b_idx * n + c_idx], o_prev.shape
      )
      o_prev = alpha_b * o_prev + pv[b_idx, c_idx]
    o_next_list.append(o_prev)
    if cfgs.fuse_accum or attention_sink is not None:
      o_prev = jnp.where(is_last_k[b_idx], 0.0, o_prev)
  o_next = jnp.stack(o_next_list, axis=0)
  return o_next, o_prev


def normalize_out(
    batch_acc: jax.Array,
    batch_l: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
  """Divides accumulated `PV` sum `batch_acc` by softmax denominator `batch_l`."""
  if cfgs.model.is_zero_tim:
    # Match Splash Attention's `o * (1.0 / l)` normalization.
    l_inv = utils.broadcast_minor(
        jnp.where(batch_l == 0.0, 0.0, 1.0 / batch_l), batch_acc.shape
    )
    return (batch_acc * l_inv).astype(cfgs.serve.dtype_out)
  batch_l_bcast = utils.broadcast_minor(batch_l, batch_acc.shape)
  if (
      cfgs.serve.dtype_out == jnp.float32
      or cfgs.serve.dtype_out == batch_l_bcast.dtype == jnp.bfloat16
  ):
    result = lax.div(batch_acc, batch_l_bcast)
  else:
    result = batch_acc * pltpu.reciprocal(batch_l_bcast, approx=True)
  return result.astype(cfgs.serve.dtype_out)


def compute_lse(
    batch_m: jax.Array, batch_l: jax.Array, *, cfgs: configs.RpaConfigs
) -> jax.Array:
  """Natural-log LSE `m + log(max(l, 1e-9))` for partial-attention merges."""
  m = batch_m
  if cfgs.use_base2_softmax:
    m = m / cfgs.softmax_log_scale
  return m + jnp.log(jnp.maximum(batch_l, 1e-9))
