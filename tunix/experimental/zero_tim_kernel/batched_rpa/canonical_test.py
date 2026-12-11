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
"""Parity tests for Zero-TIM Batched RPA vs Splash Attention."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel.batched_rpa import canonical


def _make_kv_cache(
    num_pages: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> jax.Array:
  packing = 2  # bfloat16
  groups = (2 * num_kv_heads + packing - 1) // packing
  return jnp.zeros(
      (num_pages, page_size, groups, packing, head_dim), dtype=jnp.bfloat16
  )


class CanonicalBatchedRpaTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="short_seq_19", seq_len=19, page_size=16),
      dict(testcase_name="cross_block_145", seq_len=145, page_size=16),
  )
  def test_prefill_decode_mixed_and_splash_match_bitwise(
      self, seq_len: int, page_size: int
  ):
    """Prefill, chunked prefill, step-by-step decode, and Splash agree bit-for-bit."""
    qh, kh, head_dim = 4, 2, 128
    sm_scale = head_dim**-0.5
    key = jax.random.PRNGKey(seq_len)
    kq, kk, kv = jax.random.split(key, 3)
    q = (jax.random.normal(kq, (seq_len, qh, head_dim)) * 0.5).astype(jnp.bfloat16)
    k = (jax.random.normal(kk, (seq_len, kh, head_dim)) * 0.5).astype(jnp.bfloat16)
    v = (jax.random.normal(kv, (seq_len, kh, head_dim)) * 0.5).astype(jnp.bfloat16)

    # 1. Dense right-padded Splash Attention (Learner contract).
    s_pad = ((seq_len + 127) // 128) * 128
    q_pad = jnp.pad(q, ((0, s_pad - seq_len), (0, 0), (0, 0)))[None]
    k_pad = jnp.pad(k, ((0, s_pad - seq_len), (0, 0), (0, 0)))[None]
    v_pad = jnp.pad(v, ((0, s_pad - seq_len), (0, 0), (0, 0)))[None]
    out_splash = canonical.canonical_splash_attention(
        q_pad, k_pad, v_pad, mesh=None, scale=sm_scale
    )[0, :seq_len]

    # 2. Single-shot prefill via canonical Batched RPA.
    pages_per_seq = (seq_len + page_size - 1) // page_size
    kv_cache_prefill = _make_kv_cache(pages_per_seq + 2, page_size, kh, head_dim)
    page_indices = jnp.arange(pages_per_seq, dtype=jnp.int32)
    out_prefill, _ = canonical.canonical_batched_rpa_local(
        q,
        k,
        v,
        kv_cache_prefill,
        kv_lens=jnp.array([seq_len], jnp.int32),
        page_indices=page_indices,
        cu_q_lens=jnp.array([0, seq_len], jnp.int32),
        distribution=jnp.array([0, 0, 1], jnp.int32),
        sm_scale=sm_scale,
    )

    np.testing.assert_array_equal(
        np.asarray(out_prefill.view(jnp.uint16)),
        np.asarray(out_splash.view(jnp.uint16)),
    )

    # 3. Prefix prefill + token-by-token decode via canonical Batched RPA.
    split = seq_len - 5
    kv_cache_dec = _make_kv_cache(pages_per_seq + 2, page_size, kh, head_dim)
    out_prefix, kv_cache_dec = canonical.canonical_batched_rpa_local(
        q[:split],
        k[:split],
        v[:split],
        kv_cache_dec,
        kv_lens=jnp.array([split], jnp.int32),
        page_indices=page_indices,
        cu_q_lens=jnp.array([0, split], jnp.int32),
        distribution=jnp.array([0, 0, 1], jnp.int32),
        sm_scale=sm_scale,
    )
    decoded = [out_prefix]
    for pos in range(split, seq_len):
      out_step, kv_cache_dec = canonical.canonical_batched_rpa_local(
          q[pos : pos + 1],
          k[pos : pos + 1],
          v[pos : pos + 1],
          kv_cache_dec,
          kv_lens=jnp.array([pos + 1], jnp.int32),
          page_indices=page_indices,
          cu_q_lens=jnp.array([0, 1], jnp.int32),
          distribution=jnp.array([1, 1, 1], jnp.int32),
          sm_scale=sm_scale,
      )
      decoded.append(out_step)
    out_stepwise = jnp.concatenate(decoded, axis=0)

    np.testing.assert_array_equal(
        np.asarray(out_stepwise.view(jnp.uint16)),
        np.asarray(out_splash.view(jnp.uint16)),
    )

  def test_mixed_batch_with_padded_tokens_matches_individual(self):
    """Mixed decode + prefill with trailing padded rows matches Splash bit-for-bit."""
    qh, kh, head_dim, page_size = 4, 2, 128, 16
    sm_scale = head_dim**-0.5
    key = jax.random.PRNGKey(7)
    kq, kk, kv = jax.random.split(key, 3)
    # Seq 0: length 10 (9 prefix + 1 decode). Seq 1: length 13 (full prefill).
    q0 = (jax.random.normal(kq, (10, qh, head_dim)) * 0.4).astype(jnp.bfloat16)
    k0 = (jax.random.normal(kk, (10, kh, head_dim)) * 0.4).astype(jnp.bfloat16)
    v0 = (jax.random.normal(kv, (10, kh, head_dim)) * 0.4).astype(jnp.bfloat16)
    kq2, kk2, kv2 = jax.random.split(jax.random.PRNGKey(8), 3)
    q1 = (jax.random.normal(kq2, (13, qh, head_dim)) * 0.4).astype(jnp.bfloat16)
    k1 = (jax.random.normal(kk2, (13, kh, head_dim)) * 0.4).astype(jnp.bfloat16)
    v1 = (jax.random.normal(kv2, (13, kh, head_dim)) * 0.4).astype(jnp.bfloat16)

    # Populate seq 0 prefix on page 0.
    kv_cache = _make_kv_cache(8, page_size, kh, head_dim)
    _, kv_cache = canonical.canonical_batched_rpa_local(
        q0[:9],
        k0[:9],
        v0[:9],
        kv_cache,
        kv_lens=jnp.array([9, 0], jnp.int32),
        page_indices=jnp.array([0, 1, 2, 3], jnp.int32),
        cu_q_lens=jnp.array([0, 9, 9], jnp.int32),
        distribution=jnp.array([0, 0, 1], jnp.int32),
        sm_scale=sm_scale,
    )

    # Mixed step: 1 decode token (seq 0) + 13 prefill tokens (seq 1) + 2 padded tokens = 16.
    q_mix = jnp.concatenate(
        [q0[9:10], q1, jnp.zeros((2, qh, head_dim), jnp.bfloat16)], axis=0
    )
    k_mix = jnp.concatenate(
        [k0[9:10], k1, jnp.zeros((2, kh, head_dim), jnp.bfloat16)], axis=0
    )
    v_mix = jnp.concatenate(
        [v0[9:10], v1, jnp.zeros((2, kh, head_dim), jnp.bfloat16)], axis=0
    )
    out_mix, _ = canonical.canonical_batched_rpa_local(
        q_mix,
        k_mix,
        v_mix,
        kv_cache,
        kv_lens=jnp.array([10, 13], jnp.int32),
        page_indices=jnp.array([0, 1, 2, 3], jnp.int32),
        cu_q_lens=jnp.array([0, 1, 14], jnp.int32),
        distribution=jnp.array([1, 1, 2], jnp.int32),
        sm_scale=sm_scale,
    )

    ref0 = canonical.canonical_splash_attention(
        jnp.pad(q0, ((0, 118), (0, 0), (0, 0)))[None],
        jnp.pad(k0, ((0, 118), (0, 0), (0, 0)))[None],
        jnp.pad(v0, ((0, 118), (0, 0), (0, 0)))[None],
        mesh=None,
        scale=sm_scale,
    )[0, 9:10]
    ref1 = canonical.canonical_splash_attention(
        jnp.pad(q1, ((0, 115), (0, 0), (0, 0)))[None],
        jnp.pad(k1, ((0, 115), (0, 0), (0, 0)))[None],
        jnp.pad(v1, ((0, 115), (0, 0), (0, 0)))[None],
        mesh=None,
        scale=sm_scale,
    )[0, :13]

    np.testing.assert_array_equal(
        np.asarray(out_mix[0:1].view(jnp.uint16)),
        np.asarray(ref0.view(jnp.uint16)),
    )
    np.testing.assert_array_equal(
        np.asarray(out_mix[1:14].view(jnp.uint16)),
        np.asarray(ref1.view(jnp.uint16)),
    )

  def test_rejects_non_bf16_kv_cache_and_non_causal(self):
    q = jnp.zeros((4, 4, 128), jnp.bfloat16)
    k = jnp.zeros((4, 2, 128), jnp.bfloat16)
    v = jnp.zeros((4, 2, 128), jnp.bfloat16)
    kv_f32 = jnp.zeros((2, 16, 4, 1, 128), jnp.float32)
    with self.assertRaisesRegex(ValueError, "bfloat16"):
      canonical.canonical_batched_rpa_local(
          q,
          k,
          v,
          kv_f32,
          jnp.array([4], jnp.int32),
          jnp.array([0], jnp.int32),
          jnp.array([0, 4], jnp.int32),
          jnp.array([0, 0, 1], jnp.int32),
          sm_scale=128**-0.5,
      )
    kv_bf16 = _make_kv_cache(2, 16, 2, 128)
    with self.assertRaisesRegex(ValueError, "use_causal_mask=True"):
      canonical.canonical_batched_rpa_local(
          q,
          k,
          v,
          kv_bf16,
          jnp.array([4], jnp.int32),
          jnp.array([0], jnp.int32),
          jnp.array([0, 4], jnp.int32),
          jnp.array([0, 0, 1], jnp.int32),
          sm_scale=128**-0.5,
          use_causal_mask=False,
      )


if __name__ == "__main__":
  absltest.main()
