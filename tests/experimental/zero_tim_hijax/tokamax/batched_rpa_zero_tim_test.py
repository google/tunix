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
"""TPU bit-exactness test for vendored Batched RPA Zero-TIM mode."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import splash_attention_kernel as splash_lib
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import configs as rpa_configs
from tunix.experimental.zero_tim_hijax.tokamax.batched_rpa import wrapper as rpa_wrapper


class BatchedRpaZeroTimTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("TPU-only test.")

  def test_zero_tim_matches_splash(self):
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
      return (res[0], res[2]) if return_lse else res[0]

    out, lse_rpa = canonical_out(128, return_lse=True)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(canonical_out(256)))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(canonical_out(512)))
    np.testing.assert_array_equal(
        np.asarray(out), np.asarray(canonical_out(1024))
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
    splash_out_raw, stats = jax.vmap(splash_fn)(
        q_prefill, k_prefill, v_prefill
    )
    splash_out = jnp.transpose(
        splash_out_raw.reshape(num_q_heads, 1024, head_dim), (1, 0, 2)
    )
    lse_splash = jnp.transpose(
        stats["logsumexp"].reshape(num_q_heads, 1024), (1, 0)
    )
    np.testing.assert_array_equal(np.asarray(lse_rpa[2:]), np.asarray(lse_splash))
    np.testing.assert_array_equal(np.asarray(out[2:]), np.asarray(splash_out))


if __name__ == "__main__":
  absltest.main()
