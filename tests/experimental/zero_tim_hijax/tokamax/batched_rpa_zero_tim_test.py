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
"""TPU tests for vendored Batched RPA kv_compute_size and is_zero_tim mode."""

import importlib

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import configs as rpa_configs
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import wrapper as rpa_wrapper


def _tokamax_splash_libs():
  for prefix in (
      "tokamax._src.ops.splash_attention",
      "tokamax._src.ops.experimental.tpu.splash_attention",
  ):
    try:
      return (
          importlib.import_module(f"{prefix}.splash_attention_kernel"),
          importlib.import_module(f"{prefix}.splash_attention_mask"),
      )
    except ImportError:
      continue
  raise ImportError(
      "Could not import Tokamax splash_attention from"
      " tokamax._src.ops.splash_attention or"
      " tokamax._src.ops.experimental.tpu.splash_attention."
  )


def _causal_ref(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
  """Pure-JAX causal GQA reference: q [S, Hq, D], k/v [S, Hkv, D]."""
  s, hq, d = q.shape
  hkv = k.shape[1]
  q_f = q.astype(jnp.float32).reshape(s, hkv, hq // hkv, d)
  k_f = k.astype(jnp.float32)
  v_f = v.astype(jnp.float32)
  logits = jnp.einsum("skgd,tkd->skgt", q_f, k_f)
  mask = jnp.tril(jnp.ones((s, s), dtype=jnp.bool_))
  logits = jnp.where(mask[:, None, None, :], logits, -1e30)
  probs = jax.nn.softmax(logits, axis=-1)
  out = jnp.einsum("skgt,tkd->skgd", probs, v_f)
  return out.reshape(s, hq, d).astype(q.dtype)


class BatchedRpaZeroTimTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("TPU-only test.")

  def test_zero_tim_matches_splash(self):
    splash_lib, mask_lib = _tokamax_splash_libs()
    seq_lens = [1024, 1024, 1024]
    q_lens = [1, 1, 1024]
    page_size = 128
    num_q_heads, num_kv_heads, head_dim = 4, 2, 128
    total_pages = len(seq_lens) * max(seq_lens) // page_size
    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    kv_shape = (sum(q_lens), num_kv_heads, head_dim)
    queries = jax.random.normal(
        k1, (sum(q_lens), num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(k2, kv_shape, dtype=jnp.bfloat16)
    values = jax.random.normal(k3, kv_shape, dtype=jnp.bfloat16)
    kv_cache = jax.random.normal(
        k4,
        (total_pages, page_size, num_kv_heads, 2, head_dim),
        dtype=jnp.bfloat16,
    )
    args = dict(
        queries=queries,
        keys=keys,
        values=values,
        kv_lens=jnp.array(seq_lens, dtype=jnp.int32),
        page_indices=jnp.arange(total_pages, dtype=jnp.int32),
        cu_q_lens=jnp.array(np.cumsum([0] + q_lens), dtype=jnp.int32),
        distribution=jnp.array([2, 3, 3], dtype=jnp.int32),
    )

    def canonical_out(bkv_sz, return_lse=False):
      res = rpa_wrapper.ragged_paged_attention(
          **args,
          kv_cache=jnp.copy(kv_cache),
          decode_block_sizes=rpa_configs.BlockSizes(
              bq_sz=1, bq_c_sz=1, bkv_sz=bkv_sz, batch_size=2
          ),
          prefill_block_sizes=rpa_configs.BlockSizes(
              bq_sz=128, bq_c_sz=128, bkv_sz=bkv_sz, batch_size=1
          ),
          kv_compute_size=128,
          is_zero_tim=True,
          return_lse=return_lse,
      )
      return (res[0], res[2]) if return_lse else res[0]  # pyrefly: ignore[bad-index]

    out, lse_rpa = canonical_out(128, return_lse=True)
    np.testing.assert_array_equal(
        np.asarray(out), np.asarray(canonical_out(256))
    )
    np.testing.assert_array_equal(
        np.asarray(out), np.asarray(canonical_out(512))
    )
    np.testing.assert_array_equal(
        np.asarray(out), np.asarray(canonical_out(1024))
    )

    # Auto-tuned block sizes must respect kv_compute_size and match bit-for-bit.
    # Also test kv_compute_size=512 (> page_size and MXU width) so lcm changes
    # bkv_step.
    autotuned_out, _ = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking]
        **args,
        kv_cache=jnp.copy(kv_cache),
        kv_compute_size=128,
        is_zero_tim=True,
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(autotuned_out))

    autotuned_512, _ = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking]
        **args,
        kv_cache=jnp.copy(kv_cache),
        kv_compute_size=512,
        is_zero_tim=True,
    )
    explicit_512, _ = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking]
        **args,
        kv_cache=jnp.copy(kv_cache),
        decode_block_sizes=rpa_configs.BlockSizes(
            bq_sz=1, bq_c_sz=1, bkv_sz=512, batch_size=2
        ),
        prefill_block_sizes=rpa_configs.BlockSizes(
            bq_sz=128, bq_c_sz=128, bkv_sz=1024, batch_size=1
        ),
        kv_compute_size=512,
        is_zero_tim=True,
    )
    np.testing.assert_array_equal(
        np.asarray(autotuned_512), np.asarray(explicit_512)
    )

    q_prefill = jnp.transpose(queries[2:], (1, 0, 2)).reshape(
        num_kv_heads, num_q_heads // num_kv_heads, 1024, head_dim
    )
    k_prefill = jnp.transpose(keys[2:], (1, 0, 2))
    v_prefill = jnp.transpose(values[2:], (1, 0, 2))
    splash_fn = splash_lib.make_splash_mqa_single_device(
        mask=mask_lib.CausalMask((1024, 1024)),
        save_residuals=True,
        config=splash_lib.SplashConfig(
            block_q=128,
            block_kv=512,
            block_kv_compute=128,
            use_base2_exp=False,
            fuse_reciprocal=True,
        ),
    )
    splash_out_raw, stats = jax.vmap(splash_fn)(q_prefill, k_prefill, v_prefill)
    splash_out = jnp.transpose(
        splash_out_raw.reshape(num_q_heads, 1024, head_dim), (1, 0, 2)
    )
    lse_splash = jnp.transpose(
        stats["logsumexp"].reshape(num_q_heads, 1024), (1, 0)
    )
    np.testing.assert_array_equal(
        np.asarray(lse_rpa[2:]), np.asarray(lse_splash)
    )
    np.testing.assert_array_equal(np.asarray(out[2:]), np.asarray(splash_out))

  def test_zero_tim_decode_matches_prefill_with_tail_masking(self):
    # Non-128-multiple kv_len exercises tail masking and compares DECODE
    # (bq_sz=1, fuse_accum=True) against MIXED prefill (bq_sz=128,
    # fuse_accum=False) on identical Q/K/V.
    kv_len = 300
    page_size = 128
    num_pages = (kv_len + page_size - 1) // page_size
    num_q_heads, num_kv_heads, head_dim = 4, 2, 128
    k1, k2, k3 = jax.random.split(jax.random.key(42), 3)
    q = jax.random.normal(
        k1, (kv_len, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    k = jax.random.normal(
        k2, (kv_len, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    v = jax.random.normal(
        k3, (kv_len, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_cache = jnp.zeros(
        (num_pages, page_size, num_kv_heads, 2, head_dim), dtype=jnp.bfloat16
    )

    prefill_out, filled_cache, prefill_lse = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking]
        queries=q,
        keys=k,
        values=v,
        kv_cache=kv_cache,
        kv_lens=jnp.array([kv_len], dtype=jnp.int32),
        page_indices=jnp.arange(num_pages, dtype=jnp.int32),
        cu_q_lens=jnp.array([0, kv_len], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
        prefill_block_sizes=rpa_configs.BlockSizes(
            bq_sz=128, bq_c_sz=128, bkv_sz=256, batch_size=1
        ),
        kv_compute_size=128,
        is_zero_tim=True,
        return_lse=True,
    )

    decode_out, _, decode_lse = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking]
        queries=q[-1:],
        keys=k[-1:],
        values=v[-1:],
        kv_cache=filled_cache,
        kv_lens=jnp.array([kv_len], dtype=jnp.int32),
        page_indices=jnp.arange(num_pages, dtype=jnp.int32),
        cu_q_lens=jnp.array([0, 1], dtype=jnp.int32),
        distribution=jnp.array([1, 1, 1], dtype=jnp.int32),
        decode_block_sizes=rpa_configs.BlockSizes(
            bq_sz=1, bq_c_sz=1, bkv_sz=256, batch_size=1
        ),
        skip_kv_update=True,
        kv_compute_size=128,
        is_zero_tim=True,
        return_lse=True,
    )

    np.testing.assert_array_equal(
        np.asarray(decode_lse[0]), np.asarray(prefill_lse[-1])
    )
    np.testing.assert_array_equal(
        np.asarray(decode_out[0]), np.asarray(prefill_out[-1])
    )

  def test_default_path_and_seq_along_lane_and_validation(self):
    kv_len = 256
    page_size = 128
    num_pages = kv_len // page_size
    num_q_heads, num_kv_heads, head_dim = 4, 2, 128
    k1, k2, k3 = jax.random.split(jax.random.key(7), 3)
    q = jax.random.normal(
        k1, (kv_len, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    k = jax.random.normal(
        k2, (kv_len, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    v = jax.random.normal(
        k3, (kv_len, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    ref = _causal_ref(q, k, v)

    # Default path (is_zero_tim=False, kv_compute_size=None) on HEAD_ALONG_SUBLANE.
    kv_cache_head = jnp.zeros(
        (num_pages, page_size, num_kv_heads, 2, head_dim), dtype=jnp.bfloat16
    )
    out_head, _ = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking]
        queries=q,
        keys=k,
        values=v,
        kv_cache=jnp.copy(kv_cache_head),
        kv_lens=jnp.array([kv_len], dtype=jnp.int32),
        page_indices=jnp.arange(num_pages, dtype=jnp.int32),
        cu_q_lens=jnp.array([0, kv_len], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
    )
    np.testing.assert_allclose(
        np.asarray(out_head, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        atol=0.15,
        rtol=0.15,
    )

    # SEQ_ALONG_LANE layout with kv_compute_size=128, is_zero_tim=True:
    # bkv_sz=128 vs 256 must match bit-for-bit (exercising pv_step axis=-1).
    kv_cache_seq = jnp.zeros(
        (num_pages, num_kv_heads * 2, head_dim // 2, 2, page_size),
        dtype=jnp.bfloat16,
    )

    def seq_along_lane_out(bkv_sz):
      out_s, _ = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking]
          queries=q,
          keys=k,
          values=v,
          kv_cache=jnp.copy(kv_cache_seq),
          kv_lens=jnp.array([kv_len], dtype=jnp.int32),
          page_indices=jnp.arange(num_pages, dtype=jnp.int32),
          cu_q_lens=jnp.array([0, kv_len], dtype=jnp.int32),
          distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
          prefill_block_sizes=rpa_configs.BlockSizes(
              bq_sz=128, bq_c_sz=128, bkv_sz=bkv_sz, batch_size=1
          ),
          kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE,
          kv_compute_size=128,
          is_zero_tim=True,
      )
      return out_s

    out_seq_128 = seq_along_lane_out(128)
    out_seq_256 = seq_along_lane_out(256)
    np.testing.assert_array_equal(
        np.asarray(out_seq_128), np.asarray(out_seq_256)
    )
    np.testing.assert_allclose(
        np.asarray(out_seq_128, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        atol=0.15,
        rtol=0.15,
    )

    # Validation checks.
    common = dict(
        queries=q,
        keys=k,
        values=v,
        kv_lens=jnp.array([kv_len], dtype=jnp.int32),
        page_indices=jnp.arange(num_pages, dtype=jnp.int32),
        cu_q_lens=jnp.array([0, kv_len], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
    )
    with self.assertRaisesRegex(ValueError, "positive multiple of 128"):
      rpa_wrapper.ragged_paged_attention(
          **common, kv_cache=jnp.copy(kv_cache_head), kv_compute_size=0
      )
    with self.assertRaisesRegex(ValueError, "positive multiple of 128"):
      rpa_wrapper.ragged_paged_attention(
          **common, kv_cache=jnp.copy(kv_cache_head), kv_compute_size=64
      )
    with self.assertRaisesRegex(ValueError, "multiple of kv_compute_size"):
      rpa_wrapper.ragged_paged_attention(
          **common,
          kv_cache=jnp.copy(kv_cache_head),
          prefill_block_sizes=rpa_configs.BlockSizes(
              bq_sz=128, bq_c_sz=128, bkv_sz=128, batch_size=1
          ),
          kv_compute_size=256,
      )
    with self.assertRaisesRegex(ValueError, "quantize_p"):
      rpa_wrapper.ragged_paged_attention(
          **common,
          kv_cache=jnp.copy(kv_cache_head),
          quantize_p=True,
          is_zero_tim=True,
      )
    kv_cache_seq_scaled = jnp.zeros(
        (num_pages, num_kv_heads * 2, head_dim // 2 + 8, 2, page_size),
        dtype=jnp.bfloat16,
    )
    with self.assertRaisesRegex(ValueError, "per_token_scale"):
      rpa_wrapper.ragged_paged_attention(
          **common,
          kv_cache=kv_cache_seq_scaled,
          kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE,
          use_per_token_scale=True,
          per_token_scale_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type]
          is_zero_tim=True,
      )


if __name__ == "__main__":
  absltest.main()
