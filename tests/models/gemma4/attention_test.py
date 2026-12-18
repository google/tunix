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

"""Tests for Gemma 4 Attention module and Pallas Splash kernels."""

from __future__ import annotations

import dataclasses
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as mask_lib
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.models.gemma4 import attention as attention_lib
from tunix.models.gemma4 import config as config_lib
from tunix.models.gemma4 import model as model_lib


class FlashAttentionMaskTest(parameterized.TestCase):
  """Mask correctness unit tests (pure numpy — no model needed)."""

  def test_local_mask_matches_manual(self):
    """Verify LocalMask with offset produces the correct sliding window mask."""
    chunk_len = 1024
    sw_size = 512
    cache_len = sw_size
    kv_len = cache_len + chunk_len
    prefix_len = cache_len

    # Splash mask with offset
    splash_mask = mask_lib.LocalMask(
        (chunk_len, kv_len),
        window_size=(sw_size - 1, 0),
        offset=prefix_len,
    )
    splash_array = splash_mask[np.s_[:, :]]

    # Reference mask for local sliding window with offset.
    position_offset = prefix_len
    valid_cache_len = prefix_len
    row_pos = np.arange(chunk_len) + position_offset
    col_pos_cache = np.arange(cache_len) + (position_offset - valid_cache_len)
    col_pos_suffix = np.arange(chunk_len) + position_offset
    col_pos = np.concatenate([col_pos_cache, col_pos_suffix])
    manual_mask = (col_pos[None, :] > (row_pos[:, None] - sw_size)) & (
        col_pos[None, :] <= row_pos[:, None]
    )

    np.testing.assert_array_equal(splash_array, manual_mask)

  def test_causal_mask_matches_manual(self):
    """Verify CausalMask with offset for GLOBAL chunked prefill."""
    chunk_len = 1024
    prefix_len = 2048
    kv_len = prefix_len + chunk_len

    splash_mask = mask_lib.CausalMask(
        (chunk_len, kv_len),
        offset=prefix_len,
    )
    splash_array = splash_mask[np.s_[:, :]]

    # Manual: q[i] can attend to kv[j] where i + offset >= j
    row = np.arange(chunk_len)[:, None] + prefix_len
    col = np.arange(kv_len)[None, :]
    manual_mask = row >= col

    np.testing.assert_array_equal(splash_array, manual_mask)

  @parameterized.parameters(
      # (chunk_len, sw_size) — various sizes to test edge cases
      (256, 128),
      (512, 256),
      (1024, 512),
      (2048, 1024),
  )
  def test_local_mask_offset_parameterized(self, chunk_len, sw_size):
    """LocalMask with offset is correct for various chunk/window sizes."""
    cache_len = sw_size
    kv_len = cache_len + chunk_len

    splash_mask = mask_lib.LocalMask(
        (chunk_len, kv_len),
        window_size=(sw_size - 1, 0),
        offset=cache_len,
    )
    splash_array = splash_mask[np.s_[:, :]]

    # Each Q position q[i] at logical position (i + cache_len) should attend
    # to KV positions in [i + cache_len - (sw_size - 1), i + cache_len].
    for i in range(0, chunk_len, max(1, chunk_len // 8)):
      logical_q = i + cache_len
      expected_start = max(0, logical_q - (sw_size - 1))
      expected_end = logical_q
      # Verify True positions in row i
      true_cols = np.where(splash_array[i])[0]
      if len(true_cols) > 0:
        self.assertEqual(true_cols[0], expected_start)
        self.assertEqual(true_cols[-1], expected_end)
        self.assertLen(true_cols, expected_end - expected_start + 1)

  def test_local_mask_square_no_offset(self):
    """Square LocalMask (chunk 1) should produce standard sliding window."""
    seq_len = 512
    sw_size = 128

    splash_mask = mask_lib.LocalMask(
        (seq_len, seq_len),
        window_size=(sw_size - 1, 0),
        offset=0,
    )
    splash_array = splash_mask[np.s_[:, :]]

    # Manual: standard causal sliding window
    row = np.arange(seq_len)[:, None]
    col = np.arange(seq_len)[None, :]
    manual_mask = (col <= row) & (col > row - sw_size)

    np.testing.assert_array_equal(splash_array, manual_mask)

  def test_build_flash_mask_local_sliding_rectangular(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = 512
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    q_len, kv_len, sw = 128, 512, 512
    offset = kv_len - q_len
    mask = attn._build_flash_mask(q_len=q_len, kv_len=kv_len, offset=offset)
    mask_array = mask[np.s_[:, :]]

    q_ids = np.arange(q_len) + offset
    kv_ids = np.arange(kv_len)
    expected = (kv_ids[None, :] > (q_ids[:, None] - sw)) & (
        kv_ids[None, :] <= q_ids[:, None]
    )
    np.testing.assert_array_equal(mask_array, expected)

  def test_eager_attention_local_sliding_rectangular_mask(self):
    """Verify eager attention local sliding window mask in rectangular prefill."""
    q_len, kv_len, sw = 128, 512, 256
    offset = kv_len - q_len
    all_ones = jnp.ones((1, q_len, kv_len), dtype=jnp.bool_)
    sliding_mask = jnp.triu(all_ones, offset - sw + 1) * jnp.tril(
        all_ones, offset + sw - 1
    )

    q_ids = np.arange(q_len) + offset
    kv_ids = np.arange(kv_len)
    expected_sliding = (kv_ids[None, :] > (q_ids[:, None] - sw)) & (
        kv_ids[None, :] < (q_ids[:, None] + sw)
    )
    np.testing.assert_array_equal(sliding_mask[0], expected_sliding)

    # Combined with causal mask:
    causal_mask = jnp.tril(all_ones, offset)
    expected_causal_sliding = expected_sliding & (
        kv_ids[None, :] <= q_ids[:, None]
    )
    np.testing.assert_array_equal(
        (sliding_mask * causal_mask)[0], expected_causal_sliding
    )

  @parameterized.named_parameters(
      dict(testcase_name='2d_mask', mask_3d=False),
      dict(testcase_name='3d_mask', mask_3d=True),
  )
  def test_eager_attention_local_sliding_rectangular_execution(self, mask_3d):
    """Verify _eager_attention with local sliding window on rectangular shapes."""
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = 4
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    b, q_len, kv_len, d = 2, 4, 16, config.head_dim
    h, kh = config.num_heads, config.num_kv_heads
    offset = kv_len - q_len

    q = jax.random.normal(jax.random.PRNGKey(0), (b, q_len, h, d))
    k = jax.random.normal(jax.random.PRNGKey(1), (b, kv_len, kh, d))
    v = jax.random.normal(jax.random.PRNGKey(2), (b, kv_len, kh, d))
    mask_shape = (b, q_len, kv_len) if mask_3d else (q_len, kv_len)
    attn_mask = jnp.ones(mask_shape, dtype=jnp.bool_)
    segment_pos = jnp.broadcast_to(
        jnp.arange(offset, kv_len, dtype=jnp.int32)[None, :], (b, q_len)
    )

    out = attn._eager_attention(
        query_proj=q,
        key_proj=k,
        value_proj=v,
        attn_mask=attn_mask,
        segment_pos=segment_pos,
        cache=None,
        kv_shared_cache=None,
        seq_len=q_len,
    )
    self.assertEqual(out.shape, (b, q_len, h, d))
    self.assertFalse(jnp.isnan(out).any())


class FlashAttentionBlockSizeTest(parameterized.TestCase):
  """Block-size divisibility parameterized test."""

  @parameterized.parameters(
      model_lib.ModelConfig.gemma4_e2b,
      model_lib.ModelConfig.gemma4_e4b,
      model_lib.ModelConfig.gemma4_31b,
      model_lib.ModelConfig.gemma4_26b_a4b,
  )
  def test_block_kv_divisibility_and_chunk_multipliers(self, config_factory):
    """block_kv must be 128-aligned and divide kv_len across chunk sizes."""
    config = config_factory()
    sw = config.sliding_window_size
    block_q = config.flash_attention_block_size
    block_kv = min(block_q, sw)

    self.assertEqual(
        block_kv % 128,
        0,
        f'block_kv={block_kv} not a multiple of 128 (NUM_LANES)',
    )

    for multiplier in (1, 2, 4):
      chunk_len = block_q * multiplier
      kv_len = sw + chunk_len
      self.assertEqual(
          chunk_len % block_q,
          0,
          f'chunk_len={chunk_len} not divisible by block_q={block_q}',
      )
      self.assertEqual(
          kv_len % block_kv,
          0,
          f'kv_len={kv_len} not divisible by block_kv={block_kv} '
          f'(multiplier={multiplier})',
      )


class AttentionTest(parameterized.TestCase):

  def test_attention_with_segment_ids_rectangular_routing(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.use_flash_attention = True
    config.flash_attention_block_size = 16

    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )

    b, t, h, d = 2, 32, config.num_heads, config.head_dim
    x = jnp.zeros((b, t, config.embed_dim))
    segment_pos = jnp.zeros((b, t), dtype=jnp.int32)
    attn_mask = jnp.ones((b, t, t), dtype=jnp.bool_)

    # Case 1: Square sequence, segment_ids is not None -> should use FLASH
    with mock.patch.object(
        attn, '_flash_attention_single'
    ) as mock_flash, mock.patch.object(
        attn, '_eager_attention'
    ) as mock_eager, mock.patch.object(
        attn, '_make_sharding_specs'
    ) as mock_sharding, mock.patch.object(
        attn, '_make_splash_kernel'
    ) as mock_kernel:

      mock_flash.return_value = jnp.zeros((b, t, h, d))
      mock_eager.return_value = jnp.zeros((b, t, h, d))
      mock_sharding.return_value = (None,) * 4 + (1, 1) + (None,)
      mock_kernel.return_value = (None, None)

      segment_ids = jnp.zeros((b, t), dtype=jnp.int32)

      attn.block(
          x,
          segment_pos,
          cache=None,
          attn_mask=attn_mask,
          segment_ids=segment_ids,
      )

      mock_flash.assert_called_once()
      mock_eager.assert_not_called()

    # Case 2: Rectangular sequence, segment_ids is not None -> should use EAGER
    kv_len = 64
    kv_shared_cache = {
        'k': jnp.zeros((b, kv_len, config.num_kv_heads, d)),
        'v': jnp.zeros((b, kv_len, config.num_kv_heads, d)),
    }
    attn_mask_rect = jnp.ones((b, t, kv_len), dtype=jnp.bool_)

    with mock.patch.object(
        attn, '_flash_attention_single'
    ) as mock_flash, mock.patch.object(attn, '_eager_attention') as mock_eager:

      mock_flash.return_value = jnp.zeros((b, t, h, d))
      mock_eager.return_value = jnp.zeros((b, t, h, d))

      segment_ids = jnp.zeros((b, t), dtype=jnp.int32)

      attn.block(
          x,
          segment_pos,
          cache=None,
          attn_mask=attn_mask_rect,
          kv_shared_cache=kv_shared_cache,
          segment_ids=segment_ids,
      )

      mock_flash.assert_not_called()
      mock_eager.assert_called_once()

  def test_make_block_sizes(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.flash_attention_block_size = 128
    config.sliding_window_size = 64
    self.assertGreater(
        config.flash_attention_block_size, config.sliding_window_size
    )

    global_attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    local_attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )

    # GLOBAL rectangular uses the full block size (kills `if is_rectangular:`).
    self.assertEqual(
        global_attn._make_block_sizes(is_rectangular=True).block_kv,
        config.flash_attention_block_size,
    )

    # LOCAL_SLIDING square uses the full block size (kills `if self.attn_type == LOCAL_SLIDING:`).
    self.assertEqual(
        local_attn._make_block_sizes(is_rectangular=False).block_kv,
        config.flash_attention_block_size,
    )

    # LOCAL_SLIDING rectangular uses min(block_size, window_size).
    self.assertEqual(
        local_attn._make_block_sizes(is_rectangular=True).block_kv,
        min(config.flash_attention_block_size, config.sliding_window_size),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='none_mesh',
          act_btnh=None,
          mesh_shape=None,
          expected_head_shards=1,
          expected_q_seq_shards=1,
      ),
      dict(
          testcase_name='axis_not_in_mesh_defaults_to_one',
          # act_btnh unpacks to (shd_b, shd_t, shd_n, shd_h). Use axis names for
          # shd_t ('seq_axis') and shd_n ('model_axis') that are non-None but
          # NOT present in the mesh.
          act_btnh=P('fsdp', 'seq_axis', 'model_axis', None),
          # Mesh axes are ('fsdp', 'x'); 'seq_axis' and 'model_axis' are absent.
          mesh_shape={'fsdp': 1, 'x': 1},
          # shd_n ('model_axis') and shd_t ('seq_axis') are not in the mesh, so
          # both must fall back to 1. This kills the mutants that drop the
          # `and shd_n in mesh.shape` / `and shd_t in mesh.shape` guards.
          expected_head_shards=1,
          expected_q_seq_shards=1,
      ),
      dict(
          testcase_name='sharded_mesh',
          act_btnh=P('fsdp', 'seq_axis', 'model_axis', None),
          mesh_shape={'fsdp': 1, 'seq_axis': 4, 'model_axis': 2},
          expected_head_shards=2,
          expected_q_seq_shards=4,
      ),
  )
  def test_make_sharding_specs(
      self,
      act_btnh,
      mesh_shape,
      expected_head_shards,
      expected_q_seq_shards,
  ):
    config = model_lib.ModelConfig.gemma4_e2b()
    if act_btnh is not None:
      # ShardingConfig is frozen, so replace it.
      config.shd_config = dataclasses.replace(
          config.shd_config,
          act_btnh=act_btnh,
      )
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b = 1
    mesh = mock.MagicMock(shape=mesh_shape) if mesh_shape is not None else None
    if mesh is not None and 'fsdp' in mesh.shape:
      self.assertEqual(b % mesh.shape['fsdp'], 0)

    q_shape = (b, 16, config.num_heads, config.head_dim)
    specs = attn._make_sharding_specs(q_shape, mesh)
    # Return tuple index 4 is head_shards, index 5 is q_seq_shards.
    head_shards = specs[4]
    q_seq_shards = specs[5]

    self.assertEqual(head_shards, expected_head_shards)
    self.assertEqual(q_seq_shards, expected_q_seq_shards)

  def test_attention_flash_rectangular_offset(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.use_flash_attention = True
    config.flash_attention_block_size = 16

    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )

    b, q_len, kv_len = 2, 32, 64
    h, d = config.num_heads, config.head_dim
    x = jnp.zeros((b, q_len, config.embed_dim))
    segment_pos = jnp.zeros((b, q_len), dtype=jnp.int32)
    attn_mask = jnp.ones((b, q_len, kv_len), dtype=jnp.bool_)
    kv_shared_cache = {
        'k': jnp.zeros((b, kv_len, config.num_kv_heads, d)),
        'v': jnp.zeros((b, kv_len, config.num_kv_heads, d)),
    }

    with mock.patch.object(
        attn, '_build_flash_mask', wraps=attn._build_flash_mask
    ) as mock_mask, mock.patch.object(
        attn, '_flash_attention_single'
    ) as mock_flash, mock.patch.object(
        attn, '_make_sharding_specs'
    ) as mock_sharding, mock.patch.object(
        attn, '_make_splash_kernel'
    ) as mock_kernel:

      mock_flash.return_value = jnp.zeros((b, q_len, h, d))
      mock_sharding.return_value = (None,) * 4 + (1, 1) + (None,)
      mock_kernel.return_value = (None, None)

      attn.block(
          x,
          segment_pos,
          cache=None,
          attn_mask=attn_mask,
          kv_shared_cache=kv_shared_cache,
          segment_ids=None,
      )

      # Verify flash attention is called and the exact positive offset is passed
      # (kv_len - q_len = 64 - 32 = 32), killing mutants that negate offset or
      # pass 0.
      mock_flash.assert_called_once()
      mock_mask.assert_called_once_with(q_len, kv_len, kv_len - q_len)

  @parameterized.named_parameters(
      dict(
          testcase_name='own_cache',
          # Case 1: Own cache is present (cache is not None).
          # end_index = 4 -> position 4 is valid and attended to.
          end_index=4,
          use_shared_cache=False,
      ),
      dict(
          testcase_name='shared_cache_adjusted_index',
          # Case 2: Shared cache is present (cache is None, kv_shared_cache is
          # not None). end_index = 5 -> adjusted to 4 by `end_idx - 1`.
          end_index=5,
          use_shared_cache=True,
      ),
  )
  def test_eager_attention_decoding_sliding_window_cache_indexing(
      self, end_index, use_shared_cache
  ):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = 8
    config.use_sliding_window_kv_cache = True
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    b, q_len, cache_len, d = 1, 1, 8, config.head_dim
    h, kh = config.num_heads, config.num_kv_heads

    q = jnp.ones((b, q_len, h, d))
    k = jnp.zeros((b, cache_len, kh, d))
    k = k.at[:, 4, :, :].set(10.0)
    k = k.at[:, 6, :, :].set(20.0)
    v = jnp.ones((b, cache_len, kh, d))
    v = v.at[:, 4, :, :].set(5.0)
    v = v.at[:, 6, :, :].set(100.0)

    attn_mask = jnp.ones((b, q_len, cache_len), dtype=jnp.bool_)
    segment_pos = jnp.array([[4]], dtype=jnp.int32)

    cache_dict = {'end_index': jnp.array([end_index])}
    cache = None if use_shared_cache else cache_dict
    kv_shared_cache = cache_dict if use_shared_cache else None

    out = attn._eager_attention(
        query_proj=q,
        key_proj=k,
        value_proj=v,
        attn_mask=attn_mask,
        segment_pos=segment_pos,
        cache=cache,
        kv_shared_cache=kv_shared_cache,
        seq_len=1,
    )
    np.testing.assert_allclose(out, jnp.full_like(out, 5.0), atol=1e-2)

  def test_sliding_window_kv_cache_prefill_over_cache_len(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = 8
    b, seq_len, cache_len = 1, 10, 8
    d = config.head_dim
    kh = config.num_kv_heads

    x = jax.random.normal(jax.random.PRNGKey(0), (b, seq_len, config.embed_dim))
    segment_pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    attn_mask = jnp.ones((b, seq_len, seq_len), dtype=jnp.bool_)
    cache = {
        'k': jnp.zeros((b, cache_len, kh, d)),
        'v': jnp.zeros((b, cache_len, kh, d)),
        'end_index': jnp.zeros((b,), dtype=jnp.int32),
    }

    # 1. When use_sliding_window_kv_cache=True, circular update succeeds.
    config.use_sliding_window_kv_cache = True
    attn_sliding = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    new_cache, _, (k_proj, v_proj, *_) = attn_sliding.block(
        x,
        segment_pos,
        cache=cache,
        attn_mask=attn_mask,
        force_eager=True,
    )

    self.assertIsNotNone(new_cache)
    self.assertEqual(new_cache['end_index'][0], seq_len)
    valid_indices = (seq_len - cache_len + jnp.arange(cache_len)) % cache_len
    np.testing.assert_allclose(
        new_cache['k'][:, valid_indices, ...], k_proj[:, -cache_len:, ...]
    )
    np.testing.assert_allclose(
        new_cache['v'][:, valid_indices, ...], v_proj[:, -cache_len:, ...]
    )

    # 2. When use_sliding_window_kv_cache=False, non-sliding prefill cannot
    # exceed cache_len (dynamic_update_slice raises). This kills the mutant
    # at line 419 that drops `self.config.use_sliding_window_kv_cache and`.
    config.use_sliding_window_kv_cache = False
    attn_standard = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    with self.assertRaises(TypeError):
      attn_standard.block(
          x,
          segment_pos,
          cache=cache,
          attn_mask=attn_mask,
          force_eager=True,
      )

  def test_eager_attention_mha_non_gqa(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.num_heads = 4
    config.num_kv_heads = 4
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    self.assertFalse(attn.use_gqa)
    b, q_len, kv_len, d = 2, 4, 8, config.head_dim
    h = config.num_heads

    q = jnp.ones((b, q_len, h, d))
    k = jnp.zeros((b, kv_len, h, d))
    k = k.at[:, 2, :, :].set(10.0)
    v = jnp.zeros((b, kv_len, h, d))
    v = v.at[:, 2, :, :].set(3.0)

    attn_mask = jnp.ones((b, q_len, kv_len), dtype=jnp.bool_)
    segment_pos = jnp.broadcast_to(
        jnp.arange(q_len, dtype=jnp.int32)[None, :], (b, q_len)
    )

    out = attn._eager_attention(
        query_proj=q,
        key_proj=k,
        value_proj=v,
        attn_mask=attn_mask,
        segment_pos=segment_pos,
        cache=None,
        kv_shared_cache=None,
        seq_len=q_len,
    )
    self.assertEqual(out.shape, (b, q_len, h, d))
    np.testing.assert_allclose(out, jnp.full_like(out, 3.0), atol=1e-2)

  def test_kv_cache_prefill_within_cache_len_and_decode_step(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.use_sliding_window_kv_cache = False
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b, prefill_len, cache_len = 1, 4, 16
    d = attn.head_dim
    kh = attn.num_kv_heads

    # 1. Prefill step with seq_len <= cache_len
    x_prefill = jax.random.normal(
        jax.random.PRNGKey(0), (b, prefill_len, config.embed_dim)
    )
    pos_prefill = jnp.arange(prefill_len, dtype=jnp.int32)[None, :]
    mask_prefill = jnp.ones((b, prefill_len, prefill_len), dtype=jnp.bool_)
    cache = {
        'k': jnp.zeros((b, cache_len, kh, d)),
        'v': jnp.zeros((b, cache_len, kh, d)),
        'end_index': jnp.zeros((b,), dtype=jnp.int32),
    }

    cache, _, (k_prefill, v_prefill, *_) = attn.block(
        x_prefill,
        pos_prefill,
        cache=cache,
        attn_mask=mask_prefill,
        force_eager=True,
    )
    self.assertEqual(cache['end_index'][0], prefill_len)
    np.testing.assert_allclose(cache['k'][:, :prefill_len, ...], k_prefill)
    np.testing.assert_allclose(cache['v'][:, :prefill_len, ...], v_prefill)

    # 2. Decode step with seq_len == 1
    x_decode = jax.random.normal(
        jax.random.PRNGKey(1), (b, 1, config.embed_dim)
    )
    pos_decode = jnp.array([[prefill_len]], dtype=jnp.int32)
    mask_decode = jnp.ones((b, 1, cache_len), dtype=jnp.bool_)

    cache, _, (k_decode, v_decode, *_) = attn.block(
        x_decode,
        pos_decode,
        cache=cache,
        attn_mask=mask_decode,
        force_eager=True,
    )
    self.assertEqual(cache['end_index'][0], prefill_len + 1)
    np.testing.assert_allclose(cache['k'], k_decode)
    np.testing.assert_allclose(cache['v'], v_decode)

  def test_eager_attention_decoding_without_sliding_window_cache(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = 4
    config.use_sliding_window_kv_cache = False
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    b, q_len, kv_len, d = 1, 1, 8, config.head_dim
    h, kh = config.num_heads, config.num_kv_heads

    q = jnp.ones((b, q_len, h, d))
    k = jnp.zeros((b, kv_len, kh, d))
    # Query at position 6 with window 4 -> valid window [3, 6].
    k = k.at[:, 5, :, :].set(10.0)
    k = k.at[:, 1, :, :].set(20.0)
    v = jnp.zeros((b, kv_len, kh, d))
    v = v.at[:, 5, :, :].set(4.0)
    v = v.at[:, 1, :, :].set(99.0)

    # Causal mask up to position 6.
    attn_mask = (
        jnp.zeros((b, q_len, kv_len), dtype=jnp.bool_).at[:, :, :7].set(True)
    )
    segment_pos = jnp.array([[6]], dtype=jnp.int32)

    out = attn._eager_attention(
        query_proj=q,
        key_proj=k,
        value_proj=v,
        attn_mask=attn_mask,
        segment_pos=segment_pos,
        cache=None,
        kv_shared_cache=None,
        seq_len=1,
    )
    self.assertEqual(out.shape, (b, q_len, h, d))
    np.testing.assert_allclose(out, jnp.full_like(out, 4.0), atol=1e-2)

  def test_eager_attention_decoding_missing_cache_raises(self):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = 4
    config.use_sliding_window_kv_cache = True
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    b, q_len, kv_len, d = 1, 1, 8, config.head_dim
    h, kh = config.num_heads, config.num_kv_heads

    q = jnp.ones((b, q_len, h, d))
    k = jnp.ones((b, kv_len, kh, d))
    v = jnp.ones((b, kv_len, kh, d))
    attn_mask = jnp.ones((b, q_len, kv_len), dtype=jnp.bool_)
    segment_pos = jnp.array([[4]], dtype=jnp.int32)

    with self.assertRaisesRegex(
        ValueError, 'Cache or shared cache is required'
    ):
      attn._eager_attention(
          query_proj=q,
          key_proj=k,
          value_proj=v,
          attn_mask=attn_mask,
          segment_pos=segment_pos,
          cache=None,
          kv_shared_cache=None,
          seq_len=1,
      )

  def test_eager_attention_chunked_prefill_mask_construction(self):
    """Verify _eager_attention constructs chunked prefill mask for rectangular KV."""
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = 8
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b, q_len, kv_len = 2, 4, 12
    h, kh, d = config.num_heads, config.num_kv_heads, config.head_dim
    q = jnp.ones((b, q_len, h, d))
    k = jnp.zeros((b, kv_len, kh, d))
    v = jnp.zeros((b, kv_len, kh, d))

    # Active Probe at valid prefix slot 2 (< prior_end_index=6)
    k = k.at[:, 2, :, :].set(10.0)
    v = v.at[:, 2, :, :].set(5.0)

    # Trap Probe 1 at uninitialized prefix position 7 (> prior_end_index=6)
    k = k.at[:, 7, :, :].set(100.0)
    v = v.at[:, 7, :, :].set(999.0)

    # Trap Probe 2 at future suffix position 11 (for query 0)
    k = k.at[:, 11, :, :].set(100.0)
    v = v.at[:, 11, :, :].set(999.0)

    prefix_mask = jnp.ones((b, q_len, 8), dtype=jnp.bool_)
    suffix_causal = jnp.broadcast_to(
        jnp.tril(jnp.ones((q_len, q_len), dtype=jnp.bool_))[None, :, :],
        (b, q_len, q_len),
    )
    attn_mask = jnp.concatenate([prefix_mask, suffix_causal], axis=-1)
    segment_pos = jnp.broadcast_to(
        jnp.arange(8, 12, dtype=jnp.int32)[None, :], (b, q_len)
    )
    cache = {
        'k': jnp.zeros((b, 8, kh, d)),
        'v': jnp.zeros((b, 8, kh, d)),
        'end_index': jnp.array([6]),
    }
    out = attn._eager_attention(
        query_proj=q,
        key_proj=k,
        value_proj=v,
        attn_mask=attn_mask,
        segment_pos=segment_pos,
        cache=cache,
        kv_shared_cache=None,
        prior_end_index=jnp.array([6]),
        prefix_length=8,
        seq_len=q_len,
        is_chunked_prefill=True,
    )
    self.assertEqual(out.shape, (b, q_len, h, d))
    self.assertFalse(jnp.isnan(out).any())
    np.testing.assert_allclose(out[:, 0, :, :], 5.0, atol=1e-2)

  def test_flash_attention_single_with_segment_ids(self):
    """Verify _flash_attention_single execution path with segment_ids."""
    config = model_lib.ModelConfig.gemma4_e2b()
    config.use_flash_attention = True
    config.flash_attention_block_size = 16
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b, t = 2, 16
    x = jnp.zeros((b, t, config.embed_dim))
    segment_pos = jnp.zeros((b, t), dtype=jnp.int32)
    attn_mask = jnp.ones((b, t, t), dtype=jnp.bool_)
    segment_ids = jnp.zeros((b, t), dtype=jnp.int32)

    kernel_called = []

    def mock_kernel(q_in, k_in, v_in, segment_ids=None):
      kernel_called.append(segment_ids)
      self.assertIsNotNone(segment_ids)
      return jnp.zeros_like(q_in)

    devices = np.array(jax.devices()[:1]).reshape(1, 1)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

    with mesh, mock.patch.object(
        attn, '_make_splash_kernel', return_value=(mock_kernel, None)
    ):
      new_cache, out, (k_proj, v_proj, *_) = attn.block(
          x,
          segment_pos,
          cache=None,
          attn_mask=attn_mask,
          segment_ids=segment_ids,
      )
      self.assertTrue(kernel_called)
      self.assertEqual(out.shape, (b, t, config.embed_dim))
      self.assertFalse(jnp.isnan(out).any())

  def test_flash_attention_single_without_segment_ids(self):
    """Verify _flash_attention_single execution path without segment_ids."""
    config = model_lib.ModelConfig.gemma4_e2b()
    config.use_flash_attention = True
    config.flash_attention_block_size = 16
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b, t = 2, 16
    x = jnp.zeros((b, t, config.embed_dim))
    segment_pos = jnp.zeros((b, t), dtype=jnp.int32)
    attn_mask = jnp.ones((b, t, t), dtype=jnp.bool_)

    called_with_segments = []

    def mock_kernel(q_in, k_in, v_in, segment_ids=None):
      called_with_segments.append(segment_ids)
      return jnp.zeros_like(q_in)

    devices = np.array(jax.devices()[:1]).reshape(1, 1)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

    with mesh, mock.patch.object(
        attn, '_make_splash_kernel', return_value=(mock_kernel, None)
    ):
      new_cache, out, (k_proj, v_proj, *_) = attn.block(
          x,
          segment_pos,
          cache=None,
          attn_mask=attn_mask,
          segment_ids=None,
      )
      self.assertEqual(called_with_segments, [None])
      self.assertEqual(out.shape, (b, t, config.embed_dim))
      self.assertEqual(k_proj.shape, (b, t, attn.num_kv_heads, attn.head_dim))
      self.assertEqual(v_proj.shape, (b, t, attn.num_kv_heads, attn.head_dim))
      self.assertFalse(jnp.isnan(out).any())

  def test_ragged_ring_buffer_decode_matches_unbatched_ground_truth(self):
    """Ragged LOCAL_SLIDING prefill+decode must match B=1 unpadded ground truth."""
    config = model_lib.ModelConfig.gemma4_e2b()
    config.use_sliding_window_kv_cache = True
    config.sliding_window_size = 4
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.LOCAL_SLIDING,
        rngs=nnx.Rngs(0),
    )
    cache_len, kh, d = 4, config.num_kv_heads, config.head_dim
    lens = jnp.array([12, 6], dtype=jnp.int32)  # row 1 gap = 6 > window (4)
    x_pre = jax.random.normal(jax.random.PRNGKey(0), (2, 12, config.embed_dim))
    x_dec = jax.random.normal(jax.random.PRNGKey(1), (2, 1, config.embed_dim))

    def _run(row: int | None) -> jnp.ndarray:
      idx = slice(None) if row is None else slice(row, row + 1)
      b, seq = (2, 12) if row is None else (1, int(lens[row]))
      in_mask = jnp.arange(seq)[None, :] < lens[idx, None]
      causal = jnp.tril(jnp.ones((b, seq, seq), dtype=jnp.bool_))
      cache = {
          'k': jnp.zeros((b, cache_len, kh, d)),
          'v': jnp.zeros((b, cache_len, kh, d)),
          'end_index': jnp.zeros((b,), dtype=jnp.int32),
      }
      cache, _, _ = attn.block(
          x_pre[idx, :seq],
          jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (b, seq)),
          cache=cache,
          attn_mask=causal & in_mask[:, None, :],
          input_mask=in_mask,
          is_chunked_prefill=True,
          force_eager=True,
      )
      dec_mask = jnp.zeros((b, 1, seq + 1), dtype=jnp.bool_)
      dec_mask = dec_mask.at[:, 0, :seq].set(in_mask)
      dec_mask = dec_mask.at[:, 0, seq].set(True)
      _, out, _ = attn.block(
          x_dec[idx],
          lens[idx, None],
          cache=cache,
          attn_mask=dec_mask,
          force_eager=True,
      )
      return out

    ragged_out = _run(None)
    for r in range(len(lens)):
      np.testing.assert_allclose(
          ragged_out[r : r + 1],
          _run(r),
          atol=1e-2,
          rtol=1e-2,
          err_msg=f'Row {r} diverged from batch=1 ground truth!',
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='sliding_window_within_window',
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          sliding_window_size=16,
          prefix_len=8,
          suffix_len=4,
      ),
      dict(
          testcase_name='sliding_window_at_window_boundary',
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          sliding_window_size=16,
          prefix_len=16,
          suffix_len=4,
      ),
      dict(
          testcase_name='sliding_window_beyond_window_wrapped',
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          sliding_window_size=16,
          prefix_len=24,
          suffix_len=4,
      ),
      dict(
          testcase_name='global_prefix_reuse',
          attn_type=model_lib.AttentionType.GLOBAL,
          sliding_window_size=None,
          prefix_len=24,
          suffix_len=4,
      ),
  )
  def test_chunked_prefill_prefix_reuse_matches_full_prefill(
      self, attn_type, sliding_window_size, prefix_len, suffix_len
  ):
    config = model_lib.ModelConfig.gemma4_e2b()
    config.sliding_window_size = sliding_window_size
    config.use_sliding_window_kv_cache = True
    config.use_flash_attention = False

    attn = attention_lib.Attention(
        config=config,
        attn_type=attn_type,
        rngs=nnx.Rngs(0),
    )

    b = 2
    total_len = prefix_len + suffix_len
    x_full = jax.random.normal(
        jax.random.PRNGKey(0), (b, total_len, config.embed_dim)
    )
    pos_full = jnp.broadcast_to(
        jnp.arange(total_len, dtype=jnp.int32)[None, :], (b, total_len)
    )
    mask_full = jnp.tril(jnp.ones((b, total_len, total_len), dtype=jnp.bool_))

    # 1. Full monolithic prefill
    max_seq_len = total_len + 16
    cache_full = attn.init_cache(b, max_seq_len, dtype=jnp.float32)
    cache_full, out_full, _ = attn.block(
        x_full,
        pos_full,
        cache=cache_full,
        attn_mask=mask_full,
        is_chunked_prefill=False,
    )

    # 2. Chunked prefill: Chunk 1 (prefix)
    cache_chunked = attn.init_cache(b, max_seq_len, dtype=jnp.float32)
    x_prefix = x_full[:, :prefix_len, :]
    pos_prefix = pos_full[:, :prefix_len]
    mask_prefix = mask_full[:, :prefix_len, :]
    cache_chunked, out_prefix_chunked, _ = attn.block(
        x_prefix,
        pos_prefix,
        cache=cache_chunked,
        attn_mask=mask_prefix,
        is_chunked_prefill=True,
        prefix_length=0,
        force_eager=True,
    )
    np.testing.assert_allclose(
        out_prefix_chunked, out_full[:, :prefix_len, :], atol=2e-5, rtol=1e-4
    )

    # 3. Chunked prefill: Chunk 2 (suffix reusing prefix cache)
    x_suffix = x_full[:, prefix_len:, :]
    pos_suffix = pos_full[:, prefix_len:]
    mask_suffix = mask_full[:, prefix_len:, :]
    cache_chunked, out_suffix_chunked, _ = attn.block(
        x_suffix,
        pos_suffix,
        cache=cache_chunked,
        attn_mask=mask_suffix,
        is_chunked_prefill=True,
        prefix_length=prefix_len,
        force_eager=True,
    )

    # Verify suffix representation matches the suffix region of monolithic prefill
    out_suffix_expected = out_full[:, prefix_len:, :]
    np.testing.assert_allclose(
        out_suffix_chunked, out_suffix_expected, atol=2e-5, rtol=1e-4
    )

    # 4. Decode step at position total_len
    x_decode = jax.random.normal(
        jax.random.PRNGKey(1), (b, 1, config.embed_dim)
    )
    pos_decode = jnp.array([[total_len], [total_len]], dtype=jnp.int32)
    mask_decode = jnp.broadcast_to(
        (jnp.arange(max_seq_len)[None, None, :] <= total_len),
        (b, 1, max_seq_len),
    )

    cache_full, out_decode_full, _ = attn.block(
        x_decode,
        pos_decode,
        cache=cache_full,
        attn_mask=mask_decode,
        is_chunked_prefill=False,
    )
    cache_chunked, out_decode_chunked, _ = attn.block(
        x_decode,
        pos_decode,
        cache=cache_chunked,
        attn_mask=mask_decode,
        is_chunked_prefill=False,
    )
    np.testing.assert_allclose(
        out_decode_chunked, out_decode_full, atol=2e-5, rtol=1e-4
    )

  def test_init_cache_on_device_sharded_allocation(self):
    """Verifies init_cache creates NamedSharding and calls _zeros on device."""
    act_btnh = ('fsdp', None, 'tp', None)
    config = model_lib.ModelConfig.gemma4_e2b()
    config.shd_config = dataclasses.replace(
        config.shd_config, act_btnh=act_btnh
    )
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b, max_seq_len = 2, 16
    devices = np.array(jax.devices()[:1]).reshape(1, 1)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
    expected_k_sharding = jax.sharding.NamedSharding(mesh, P(*act_btnh))
    expected_idx_sharding = jax.sharding.NamedSharding(mesh, P(*act_btnh[:1]))

    with mesh:
      cache = attn.init_cache(
          batch_size=b, max_seq_len=max_seq_len, dtype=jnp.float32
      )

    self.assertEqual(
        cache['k'].shape, (b, max_seq_len, attn.num_kv_heads, attn.head_dim)
    )
    self.assertEqual(
        cache['v'].shape, (b, max_seq_len, attn.num_kv_heads, attn.head_dim)
    )
    self.assertEqual(cache['end_index'].shape, (b,))
    self.assertEqual(cache['k'].sharding, expected_k_sharding)
    self.assertEqual(cache['v'].sharding, expected_k_sharding)
    self.assertEqual(cache['end_index'].sharding, expected_idx_sharding)
    self.assertTrue((cache['k'] == 0.0).all())
    self.assertTrue((cache['v'] == 0.0).all())
    self.assertTrue((cache['end_index'] == 0).all())

  def test_init_cache_unsharded_fallback(self):
    """Verifies init_cache gracefully falls back to jnp.zeros when un-sharded."""
    config = model_lib.ModelConfig.gemma4_e2b()
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b, max_seq_len = 2, 16
    cache = attn.init_cache(
        batch_size=b, max_seq_len=max_seq_len, dtype=jnp.float32
    )
    self.assertEqual(
        cache['k'].shape, (b, max_seq_len, attn.num_kv_heads, attn.head_dim)
    )
    self.assertEqual(
        cache['v'].shape, (b, max_seq_len, attn.num_kv_heads, attn.head_dim)
    )
    self.assertEqual(cache['end_index'].shape, (b,))
    self.assertTrue((cache['k'] == 0.0).all())
    self.assertTrue((cache['v'] == 0.0).all())
    self.assertTrue((cache['end_index'] == 0).all())

  @parameterized.named_parameters(
      dict(
          testcase_name='default_fsdp',
          shd_config=config_lib.ShardingConfig.get_default_sharding(
              is_sampling=False
          ),
          expected_kv_sharding=P(None, None, 'fsdp', None),
      ),
      dict(
          testcase_name='sampling_replicated_no_fsdp',
          shd_config=config_lib.ShardingConfig.get_default_sharding(
              is_sampling=True
          ),
          expected_kv_sharding=P(None, None, None, None),
      ),
      dict(
          testcase_name='custom_axis_name',
          shd_config=dataclasses.replace(
              config_lib.ShardingConfig.get_default_sharding(is_sampling=True),
              kv_weight_cndh=P(None, 'tp', 'dp', None),
          ),
          expected_kv_sharding=P(None, None, 'dp', None),
      ),
  )
  def test_single_kv_head_kv_einsum_sharding_respects_shd_config(
      self,
      shd_config: config_lib.ShardingConfig,
      expected_kv_sharding: P,
  ):
    config = model_lib.ModelConfig.gemma4_e2b(sharding_config=shd_config)
    abs_attn = nnx.eval_shape(
        lambda: attention_lib.Attention(
            config=config,
            attn_type=model_lib.AttentionType.LOCAL_SLIDING,
            rngs=nnx.Rngs(0),
        )
    )
    self.assertEqual(abs_attn.num_kv_heads, 1)
    pspecs = nnx.get_partition_spec(nnx.state(abs_attn))
    self.assertEqual(pspecs.kv_einsum.w.get_value(), expected_kv_sharding)

  def test_single_kv_head_named_sharding_on_dp_tp_mesh_succeeds(self):
    shd_config = config_lib.ShardingConfig.get_default_sharding(
        is_sampling=True
    )
    config = model_lib.ModelConfig.gemma4_e2b(sharding_config=shd_config)
    devices = np.array(jax.devices()[:1]).reshape(1, 1)
    mesh = jax.sharding.Mesh(devices, ('dp', 'tp'))
    abs_attn = nnx.eval_shape(
        lambda: attention_lib.Attention(
            config=config,
            attn_type=model_lib.AttentionType.LOCAL_SLIDING,
            rngs=nnx.Rngs(0),
        )
    )
    named_shardings = nnx.get_named_sharding(nnx.state(abs_attn), mesh)
    self.assertEqual(
        named_shardings.kv_einsum.w.get_value(),
        jax.sharding.NamedSharding(mesh, P(None, None, None, None)),
    )

  def _require_devices(self, min_devices: int) -> None:
    num_devices = len(jax.devices())
    if num_devices < min_devices:
      self.skipTest(
          f'Requires at least {min_devices} JAX devices, got {num_devices}.'
      )

  def _make_compact_config(
      self, base_config: model_lib.ModelConfig
  ) -> model_lib.ModelConfig:
    return dataclasses.replace(
        base_config,
        num_layers=1,
        num_embed=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=8,
        head_dim=16,
        global_key_size=16,
        sliding_window_size=8,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='e2b_local_mesh_ctx_1x4',
          config_factory=model_lib.ModelConfig.gemma4_e2b,
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          mesh_shape=(1, 4),
          axis_names=('fsdp', 'tp'),
          use_set_mesh=False,
          expected_kv_spec=P('fsdp', None, None, None),
          expected_idx_spec=P('fsdp'),
      ),
      dict(
          testcase_name='e2b_local_set_mesh_1x4',
          config_factory=model_lib.ModelConfig.gemma4_e2b,
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          mesh_shape=(1, 4),
          axis_names=('fsdp', 'tp'),
          use_set_mesh=True,
          expected_kv_spec=P('fsdp', None, None, None),
          expected_idx_spec=P('fsdp'),
      ),
      dict(
          testcase_name='e2b_global_set_mesh_2x2',
          config_factory=model_lib.ModelConfig.gemma4_e2b,
          attn_type=model_lib.AttentionType.GLOBAL,
          mesh_shape=(2, 2),
          axis_names=('fsdp', 'tp'),
          use_set_mesh=True,
          expected_kv_spec=P('fsdp', None, None, None),
          expected_idx_spec=P('fsdp'),
      ),
      dict(
          testcase_name='e4b_local_mesh_ctx_1x4_indivisible',
          config_factory=model_lib.ModelConfig.gemma4_e4b,
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          mesh_shape=(1, 4),
          axis_names=('fsdp', 'tp'),
          use_set_mesh=False,
          expected_kv_spec=P('fsdp', None, None, None),
          expected_idx_spec=P('fsdp'),
      ),
      dict(
          testcase_name='e4b_local_mesh_ctx_2x2_divisible',
          config_factory=model_lib.ModelConfig.gemma4_e4b,
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          mesh_shape=(2, 2),
          axis_names=('fsdp', 'tp'),
          use_set_mesh=False,
          expected_kv_spec=P('fsdp', None, 'tp', None),
          expected_idx_spec=P('fsdp'),
      ),
      dict(
          testcase_name='e2b_dp_tp_mesh_missing_fsdp',
          config_factory=model_lib.ModelConfig.gemma4_e2b,
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          mesh_shape=(1, 4),
          axis_names=('dp', 'tp'),
          use_set_mesh=False,
          expected_kv_spec=P(None, None, None, None),
          expected_idx_spec=P(None),
      ),
  )
  def test_init_cache_replicates_indivisible_kv_head_axis_on_tp_mesh(
      self,
      config_factory,
      attn_type: model_lib.AttentionType,
      mesh_shape: tuple[int, int],
      axis_names: tuple[str, str],
      use_set_mesh: bool,
      expected_kv_spec: P,
      expected_idx_spec: P,
  ):
    num_devices = mesh_shape[0] * mesh_shape[1]
    self._require_devices(num_devices)
    config = self._make_compact_config(config_factory())
    attn = nnx.eval_shape(
        lambda: attention_lib.Attention(
            config=config,
            attn_type=attn_type,
            rngs=nnx.Rngs(0),
        )
    )
    b, max_seq_len = 2, 16
    devices = jax.devices()[:num_devices]
    if use_set_mesh:
      mesh = jax.make_mesh(mesh_shape, axis_names, devices=devices)
      ctx = jax.set_mesh(mesh)
    else:
      mesh = jax.sharding.Mesh(
          np.array(devices).reshape(mesh_shape), axis_names
      )
      ctx = mesh

    with ctx:
      cache = attn.init_cache(
          batch_size=b, max_seq_len=max_seq_len, dtype=jnp.bfloat16
      )

    self.assertEqual(
        cache['k'].shape, (b, max_seq_len, attn.num_kv_heads, attn.head_dim)
    )
    self.assertEqual(
        cache['v'].shape, (b, max_seq_len, attn.num_kv_heads, attn.head_dim)
    )
    self.assertEqual(cache['end_index'].shape, (b,))
    self.assertEqual(cache['k'].sharding.spec, expected_kv_spec)
    self.assertEqual(cache['v'].sharding.spec, expected_kv_spec)
    self.assertEqual(cache['end_index'].sharding.spec, expected_idx_spec)

  @parameterized.named_parameters(
      dict(
          testcase_name='12b_global_k_eq_v_single_kv_head_outside_mesh',
          config_factory=model_lib.ModelConfig.gemma4_12b,
          attn_type=model_lib.AttentionType.GLOBAL,
          mesh_shape=(2, 4),
          init_in_mesh=False,
          is_k_eq_v=True,
          expected_spec=P(None, 'fsdp', None),
      ),
      dict(
          testcase_name='26b_global_k_eq_v_two_kv_heads_tp4_indivisible',
          config_factory=model_lib.ModelConfig.gemma4_26b_a4b,
          attn_type=model_lib.AttentionType.GLOBAL,
          mesh_shape=(2, 4),
          init_in_mesh=True,
          is_k_eq_v=True,
          expected_spec=P(None, 'fsdp', None),
      ),
      dict(
          testcase_name='26b_global_k_eq_v_two_kv_heads_tp2_divisible',
          config_factory=model_lib.ModelConfig.gemma4_26b_a4b,
          attn_type=model_lib.AttentionType.GLOBAL,
          mesh_shape=(4, 2),
          init_in_mesh=True,
          is_k_eq_v=True,
          expected_spec=P('tp', 'fsdp', None),
      ),
      dict(
          testcase_name='e4b_local_kv_einsum_two_kv_heads_tp4_indivisible',
          config_factory=model_lib.ModelConfig.gemma4_e4b,
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          mesh_shape=(2, 4),
          init_in_mesh=True,
          is_k_eq_v=False,
          expected_spec=P(None, None, 'fsdp', None),
      ),
      dict(
          testcase_name='e4b_local_kv_einsum_two_kv_heads_tp2_divisible',
          config_factory=model_lib.ModelConfig.gemma4_e4b,
          attn_type=model_lib.AttentionType.LOCAL_SLIDING,
          mesh_shape=(4, 2),
          init_in_mesh=True,
          is_k_eq_v=False,
          expected_spec=P(None, 'tp', 'fsdp', None),
      ),
  )
  def test_kv_weight_sharding_when_tp_exceeds_num_kv_heads(
      self,
      config_factory,
      attn_type: model_lib.AttentionType,
      mesh_shape: tuple[int, int],
      init_in_mesh: bool,
      is_k_eq_v: bool,
      expected_spec: P,
  ):
    config = config_factory()
    abstract_mesh = jax.sharding.AbstractMesh(mesh_shape, ('fsdp', 'tp'))
    if init_in_mesh:
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        abs_attn = nnx.eval_shape(
            lambda: attention_lib.Attention(
                config=config,
                attn_type=attn_type,
                rngs=nnx.Rngs(0),
            )
        )
    else:
      abs_attn = nnx.eval_shape(
          lambda: attention_lib.Attention(
              config=config,
              attn_type=attn_type,
              rngs=nnx.Rngs(0),
          )
      )

    pspecs = nnx.get_partition_spec(nnx.state(abs_attn))
    einsum_state = pspecs.k_einsum if is_k_eq_v else pspecs.kv_einsum
    self.assertEqual(einsum_state.w.get_value(), expected_spec)

    sharding = jax.sharding.NamedSharding(abstract_mesh, expected_spec)
    weight_shape = (
        abs_attn.k_einsum.w.shape if is_k_eq_v else abs_attn.kv_einsum.w.shape
    )
    shard_shape = sharding.shard_shape(weight_shape)
    self.assertTrue(all(dim >= 1 for dim in shard_shape))

  @parameterized.named_parameters(
      dict(testcase_name='kv_heads_1_kv_einsum', num_kv_heads=1, k_eq_v=False),
      dict(testcase_name='kv_heads_2_kv_einsum', num_kv_heads=2, k_eq_v=False),
      dict(testcase_name='kv_heads_1_k_einsum', num_kv_heads=1, k_eq_v=True),
      dict(testcase_name='kv_heads_2_k_einsum', num_kv_heads=2, k_eq_v=True),
  )
  def test_attention_forward_with_tp_greater_than_num_kv_heads(
      self, num_kv_heads: int, k_eq_v: bool
  ):
    self._require_devices(4)
    config = model_lib.ModelConfig(
        num_layers=1,
        num_embed=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=8,
        head_dim=16,
        global_key_size=16,
        num_kv_heads=num_kv_heads,
        k_eq_v_global=k_eq_v,
        sliding_window_size=8,
    )
    attn_type = (
        model_lib.AttentionType.GLOBAL
        if k_eq_v
        else model_lib.AttentionType.LOCAL_SLIDING
    )
    ref_attn = attention_lib.Attention(
        config=config, attn_type=attn_type, rngs=nnx.Rngs(0)
    )

    devices = np.array(jax.devices()[:4]).reshape(1, 4)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
    with mesh:
      abs_sharded = nnx.eval_shape(
          lambda: attention_lib.Attention(
              config=config, attn_type=attn_type, rngs=nnx.Rngs(0)
          )
      )
    graphdef, abs_state = nnx.split(abs_sharded)
    named_shardings = nnx.get_named_sharding(abs_state, mesh)
    sharded_state = jax.tree.map(
        lambda v, s: nnx.Param(jax.device_put(v.get_value(), s.get_value())),
        nnx.state(ref_attn),
        named_shardings,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
    sharded_attn = nnx.merge(graphdef, sharded_state)

    b, prefill_len, max_seq_len = 2, 4, 8
    x_prefill = jax.random.normal(
        jax.random.PRNGKey(1), (b, prefill_len, config.embed_dim)
    )
    pos_prefill = jnp.broadcast_to(
        jnp.arange(prefill_len, dtype=jnp.int32)[None, :], (b, prefill_len)
    )
    mask_prefill = jnp.tril(
        jnp.ones((b, prefill_len, prefill_len), dtype=jnp.bool_)
    )
    x_decode = jax.random.normal(
        jax.random.PRNGKey(2), (b, 1, config.embed_dim)
    )
    pos_decode = jnp.full((b, 1), prefill_len, dtype=jnp.int32)
    mask_decode = jnp.broadcast_to(
        jnp.arange(max_seq_len)[None, None, :] <= prefill_len,
        (b, 1, max_seq_len),
    )

    ref_cache = ref_attn.init_cache(b, max_seq_len, jnp.float32)
    ref_cache, ref_prefill_out, _ = ref_attn(
        x_prefill, pos_prefill, ref_cache, mask_prefill
    )
    _, ref_decode_out, _ = ref_attn(
        x_decode, pos_decode, ref_cache, mask_decode
    )

    def _strict_shard(x, spec, eager=False):
      del eager
      sharding = jax.sharding.NamedSharding(mesh, P(*spec))
      return jax.lax.with_sharding_constraint(jnp.asarray(x), sharding)

    with mesh, mock.patch.object(
        attention_lib, 'shard', side_effect=_strict_shard
    ):
      sharded_cache = sharded_attn.init_cache(b, max_seq_len, jnp.float32)
      x_shd = jax.sharding.NamedSharding(mesh, P('fsdp', None, None))
      sharded_cache, sharded_prefill_out, _ = sharded_attn(
          jax.device_put(x_prefill, x_shd),
          pos_prefill,
          sharded_cache,
          mask_prefill,
      )
      _, sharded_decode_out, _ = sharded_attn(
          jax.device_put(x_decode, x_shd),
          pos_decode,
          sharded_cache,
          mask_decode,
      )

    np.testing.assert_allclose(
        sharded_prefill_out, ref_prefill_out, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        sharded_decode_out, ref_decode_out, atol=1e-5, rtol=1e-5
    )

  def test_splash_attention_with_tp_greater_than_num_kv_heads(self):
    self._require_devices(4)
    config = model_lib.ModelConfig(
        num_layers=1,
        num_embed=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=8,
        head_dim=16,
        global_key_size=16,
        num_kv_heads=2,
        k_eq_v_global=False,
        sliding_window_size=8,
        use_flash_attention=True,
        flash_attention_block_size=128,
    )
    attn = attention_lib.Attention(
        config=config,
        attn_type=model_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    b, t = 2, config.flash_attention_block_size
    x = jax.random.normal(jax.random.PRNGKey(1), (b, t, config.embed_dim))
    segment_pos = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32), (b, t))
    attn_mask = jnp.tril(jnp.ones((b, t, t), dtype=jnp.bool_))

    _, ref_out, (ref_k, ref_v, *_) = attn.block(
        x, segment_pos, None, attn_mask, force_eager=True
    )

    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ('fsdp', 'tp')
    )
    make_splash_mha = attention_lib.splash.make_splash_mha
    with mesh, mock.patch.object(
        attention_lib.splash,
        'make_splash_mha',
        side_effect=lambda *a, **kw: make_splash_mha(*a, **kw, interpret=True),
    ):
      _, out, (k, v, *_) = attn.block(x, segment_pos, None, attn_mask)

    np.testing.assert_allclose(out, ref_out, atol=1e-5, rtol=1e-5)
    # KV-sharing layers consume the unrepeated KV heads.
    self.assertEqual(k.shape, (b, t, attn.num_kv_heads, attn.head_dim))
    np.testing.assert_allclose(k, ref_k, atol=1e-6)
    np.testing.assert_allclose(v, ref_v, atol=1e-6)

  def test_tokamax_splash_config_gates_zero_tim_overrides(self):
    def _make_attn(block_size: int, is_zero_tim: bool):
      cfg = config_lib.ModelConfig(
          num_layers=1,
          num_embed=64,
          embed_dim=32,
          hidden_dim=64,
          num_heads=4,
          head_dim=16,
          global_key_size=16,
          num_kv_heads=2,
          sliding_window_size=128,
          use_flash_attention=True,
          splash_attention_impl=config_lib.SplashAttentionImpl.TOKAMAX,
          flash_attention_block_size=block_size,
          is_zero_tim=is_zero_tim,
      )
      return attention_lib.Attention(
          config=cfg,
          attn_type=config_lib.AttentionType.GLOBAL,
          rngs=nnx.Rngs(0),
      )

    captured_configs = []
    fake_tokamax = mock.Mock()
    fake_tokamax.SplashConfig.side_effect = (
        lambda **kw: captured_configs.append(kw) or mock.Mock()
    )
    fake_tokamax.make_splash_mha.return_value = mock.Mock()

    with (
        mock.patch.object(
            attention_lib,
            '_tokamax_splash_libs',
            autospec=True,
            return_value=(fake_tokamax, mock.Mock()),
        ),
        mock.patch.object(
            attention_lib,
            '_get_tokamax_causal_mask',
            autospec=True,
            return_value=mock.Mock(),
        ),
        mock.patch.object(
            attention_lib.paged_attention,
            'online_update_width',
            autospec=True,
            return_value=256,
        ),
    ):
      # Non-Zero-TIM preserves stock block_kv_compute=bs without fuse_reciprocal.
      _make_attn(block_size=384, is_zero_tim=False)._make_tokamax_splash_kernel(
          384, 384, 0, 1, None, None
      )
      self.assertEqual(captured_configs[-1]['block_kv_compute'], 384)
      self.assertNotIn('fuse_reciprocal', captured_configs[-1])

      # Zero-TIM sets block_kv_compute=online_update_width and fuse_reciprocal=True.
      _make_attn(block_size=512, is_zero_tim=True)._make_tokamax_splash_kernel(
          512, 512, 0, 1, None, None
      )
      self.assertEqual(captured_configs[-1]['block_kv_compute'], 256)
      self.assertTrue(captured_configs[-1]['fuse_reciprocal'])

      # Zero-TIM rejects flash_attention_block_size not divisible by width.
      with self.assertRaisesRegex(ValueError, 'online_update_width'):
        _make_attn(
            block_size=384, is_zero_tim=True
        )._make_tokamax_splash_kernel(384, 384, 0, 1, None, None)

  def test_zero_tim_validates_config_and_rejects_eager_fallback(self):
    base = config_lib.ModelConfig(
        num_layers=1,
        num_embed=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        global_key_size=16,
        num_kv_heads=2,
        sliding_window_size=128,
    )
    with self.assertRaisesRegex(ValueError, 'use_flash_attention=True'):
      dataclasses.replace(base, is_zero_tim=True)
    with self.assertRaisesRegex(ValueError, 'SplashAttentionImpl.TOKAMAX'):
      dataclasses.replace(
          base,
          use_flash_attention=True,
          splash_attention_impl=config_lib.SplashAttentionImpl.JAX,
          is_zero_tim=True,
      )
    valid_cfg = dataclasses.replace(
        base,
        use_flash_attention=True,
        splash_attention_impl=config_lib.SplashAttentionImpl.TOKAMAX,
        flash_attention_block_size=512,
        is_zero_tim=True,
    )
    attn = attention_lib.Attention(
        config=valid_cfg,
        attn_type=config_lib.AttentionType.GLOBAL,
        rngs=nnx.Rngs(0),
    )
    x = jnp.zeros((1, 8, 32), dtype=jnp.float32)
    pos = jnp.arange(8, dtype=jnp.int32)[None, :]
    # kv_len=8 < flash_attention_block_size=512 would otherwise fall back to eager.
    with self.assertRaisesRegex(ValueError, 'Zero-TIM requires Tokamax flash'):
      attn(x, pos, cache=None, attn_mask=None)

  def test_tokamax_splash_libs_fallback_and_missing(self):
    fake_kernel = mock.MagicMock()
    fake_mask = mock.MagicMock()
    fake_exp = mock.MagicMock(
        splash_attention_kernel=fake_kernel, splash_attention_mask=fake_mask
    )
    with mock.patch.dict(
        'sys.modules',
        {
            'tokamax._src.ops.splash_attention': None,
            'tokamax._src.ops.experimental.tpu.splash_attention': fake_exp,
            'tokamax._src.ops.experimental.tpu.splash_attention.splash_attention_kernel': (
                fake_kernel
            ),
            'tokamax._src.ops.experimental.tpu.splash_attention.splash_attention_mask': (
                fake_mask
            ),
        },
    ):
      self.assertEqual(
          attention_lib._tokamax_splash_libs(), (fake_kernel, fake_mask)
      )
    real_import = __import__

    def _raise_missing_tokamax(name, *args, **kwargs):
      if name.startswith('tokamax'):
        raise ModuleNotFoundError("No module named 'tokamax'", name='tokamax')
      return real_import(name, *args, **kwargs)

    with mock.patch('builtins.__import__', side_effect=_raise_missing_tokamax):
      with self.assertRaisesRegex(ImportError, 'pip install tokamax'):
        attention_lib._tokamax_splash_libs()
    with mock.patch.dict(
        'sys.modules',
        {
            'tokamax._src.ops.splash_attention': None,
            'tokamax._src.ops.experimental.tpu.splash_attention': None,
        },
    ):
      with self.assertRaisesRegex(ImportError, 'pip install tokamax'):
        attention_lib._tokamax_splash_libs()

    def _raise_transitive_primary(name, *args, **kwargs):
      if name == 'tokamax._src.ops.splash_attention':
        raise ModuleNotFoundError('missing dep', name='unrelated_dep')
      return real_import(name, *args, **kwargs)

    with mock.patch(
        'builtins.__import__', side_effect=_raise_transitive_primary
    ):
      with self.assertRaisesRegex(ModuleNotFoundError, 'missing dep'):
        attention_lib._tokamax_splash_libs()

    def _raise_transitive_fallback(name, *args, **kwargs):
      if name == 'tokamax._src.ops.splash_attention':
        raise ModuleNotFoundError(
            'no splash', name='tokamax._src.ops.splash_attention'
        )
      if name == 'tokamax._src.ops.experimental.tpu.splash_attention':
        raise ModuleNotFoundError('missing fallback dep', name='unrelated_dep')
      return real_import(name, *args, **kwargs)

    with mock.patch(
        'builtins.__import__', side_effect=_raise_transitive_fallback
    ):
      with self.assertRaisesRegex(ModuleNotFoundError, 'missing fallback dep'):
        attention_lib._tokamax_splash_libs()


if __name__ == '__main__':
  if '--xla_force_host_platform_device_count' not in os.environ.get(
      'XLA_FLAGS', ''
  ):
    jax.config.update('jax_num_cpu_devices', 4)
  absltest.main()
