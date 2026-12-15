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

"""Tests for Qwen3-VL / Qwen3.5 VLM, video, packing, weight sync, SFT & AVQA."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import wave

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import pytest
import yaml

from tunix.common import configs as common_configs
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.examples.vlm_rl import native
from tunix.dist_rl.examples.vlm_rl import sft
from tunix.dist_rl.examples.vlm_rl import sft_train
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.examples.vlm_rl.tasks import prepare_avqa
from tunix.dist_rl.launch.nodes import trainer as trainer_node
from tunix.dist_rl.orchestrator import batch_assembly
from tunix.dist_rl.orchestrator import rl_program
from tunix.dist_rl.rollout import collector as collector_lib
from tunix.dist_rl.rollout import inprocess_vllm_sampler
from tunix.dist_rl.rollout import sampler as sampler_lib
from tunix.dist_rl.rollout import vanilla_sampler
from tunix.dist_rl.weight_sync import weight_utils
from tunix.generate import mappings as mappings_lib
from tunix.generate import vllm_model_config
from tunix.models.qwen3 import mapping_vllm_jax as q3_map
from tunix.models.qwen3 import model as q3_model
from tunix.models.qwen3_vl import processor as qvl_proc
from tunix.models.qwen3_vl import vision as qvl_vision
from tunix.models.qwen3p5 import mapping_vllm_jax as q35_map
from tunix.models.qwen3p5 import model as q35_model
from tunix.rl import algorithm_config
from tunix.rl import common as rl_common
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_parser_lib


def _tiny_qwen_vision_cfg(*, with_deepstack: bool = True) -> qvl_vision.Qwen3VisionConfig:
  return qvl_vision.Qwen3VisionConfig(
      depth=4,
      hidden_size=32,
      intermediate_size=64,
      num_heads=4,
      out_hidden_size=32,
      patch_size=16,
      temporal_patch_size=2,
      spatial_merge_size=2,
      num_position_embeddings=16,
      deepstack_visual_indexes=(1, 3) if with_deepstack else (),
      dtype=jnp.float32,
      param_dtype=jnp.float32,
  )


def _tiny_qwen3_vl_cfg() -> q3_model.ModelConfig:
  return q3_model.ModelConfig(
      num_layers=3,
      vocab_size=256,
      embed_dim=32,
      hidden_dim=64,
      num_heads=4,
      head_dim=16,
      num_kv_heads=2,
      rope_theta=5_000_000,
      norm_eps=1e-6,
      mrope_section=(4, 2, 2),
      vision_config=_tiny_qwen_vision_cfg(with_deepstack=True),
      image_token_id=200,
      video_token_id=201,
      use_tied_embedding=True,
      dtype=jnp.float32,
      param_dtype=jnp.float32,
  )


def _tiny_qwen3p5_vl_cfg(*, moe: bool = False) -> q35_model.ModelConfig:
  return q35_model.ModelConfig(
      num_layers=4,
      vocab_size=256,
      embed_dim=32,
      hidden_dim=16 if moe else 64,
      num_heads=4,
      head_dim=16,
      num_kv_heads=2,
      partial_rotary_factor=0.5,
      rope_theta=10_000_000,
      norm_eps=1e-6,
      mrope_section=(2, 1, 1),
      layer_types=(
          q35_model.LayerType.LINEAR_ATTENTION,
          q35_model.LayerType.LINEAR_ATTENTION,
          q35_model.LayerType.LINEAR_ATTENTION,
          q35_model.LayerType.FULL_ATTENTION,
      ),
      linear_num_key_heads=2,
      linear_num_value_heads=4,
      linear_key_head_dim=8,
      linear_value_head_dim=8,
      linear_conv_kernel_dim=4,
      num_experts=4 if moe else None,
      num_experts_per_tok=2 if moe else None,
      shared_expert_intermediate_size=16 if moe else None,
      vision_config=_tiny_qwen_vision_cfg(with_deepstack=False),
      image_token_id=200,
      video_token_id=201,
      use_tied_embedding=True,
      dtype=jnp.float32,
      param_dtype=jnp.float32,
  )


class _TinyQwenTokenizer:
  pad_token_id = 0
  eos_token_id = 2
  bos_token_id = 1

  def pad_id(self):
    return 0

  def eos_id(self):
    return 2

  def bos_id(self):
    return 1

  def encode(self, text: str, **kwargs):
    del kwargs
    tokens: list[int] = []
    i = 0
    specials = {
        "<|vision_start|>": 198,
        "<|vision_end|>": 199,
        "<|image_pad|>": 200,
        "<|video_pad|>": 201,
        "<|im_start|>": 202,
        "<|im_end|>": 2,
    }
    while i < len(text):
      matched = False
      for s, tid in specials.items():
        if text.startswith(s, i):
          tokens.append(tid)
          i += len(s)
          matched = True
          break
      if not matched:
        tokens.append(10 + (ord(text[i]) % 120))
        i += 1
    return tokens

  def decode(self, ids, **kwargs):
    del kwargs
    rev = {
        198: "<|vision_start|>",
        199: "<|vision_end|>",
        200: "<|image_pad|>",
        201: "<|video_pad|>",
        202: "<|im_start|>",
        2: "<|im_end|>",
    }
    out = []
    for tid in ids:
      t = int(tid)
      if t in rev:
        out.append(rev[t])
      elif t >= 10:
        out.append(chr(32 + ((t - 10) % 90)))
    return "".join(out)


def test_qwen3_vision_tower_and_feature_cache():
  vcfg = _tiny_qwen_vision_cfg(with_deepstack=True)
  tower = qvl_vision.Qwen3VisionTower(vcfg, rngs=nnx.Rngs(0))
  im1 = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
  im2 = Image.fromarray(np.full((32, 64, 3), 200, dtype=np.uint8))
  pv, grid = qvl_proc.patchify_images_qwen([im1, im2], min_pixels=32 * 32)
  expected_tokens = int(np.sum(np.prod(grid, axis=1) // 4))
  vis, ds = tower.encode_patches(pv, grid, length_bucket_step=8)
  assert vis.shape == (expected_tokens, vcfg.out_hidden_size)
  assert len(ds) == 2
  assert all(d.shape == vis.shape for d in ds)
  assert np.isfinite(vis).all()

  with tempfile.TemporaryDirectory() as tmp:
    cache = qvl_proc.VisionFeatureCache(max_entries=4, cache_dir=tmp)
    key = cache.key_for(pv, grid, model_tag="tiny")
    assert cache.get(key) is None
    cache.put(key, vis, ds)
    hit_v, hit_ds = cache.get(key)
    np.testing.assert_allclose(hit_v, vis)
    assert len(hit_ds) == 2
    # Reload from disk in fresh instance.
    cache2 = qvl_proc.VisionFeatureCache(max_entries=4, cache_dir=tmp)
    disk_v, disk_ds = cache2.get(key)
    np.testing.assert_allclose(disk_v, vis)
    np.testing.assert_allclose(disk_ds[0], ds[0])


def test_mrope_positions_image_video_and_packed_segments():
  # Image grid (1, 4, 4) -> 4 merged visual tokens (h_m=2, w_m=2).
  seq1 = np.array([10, 198, 200, 200, 200, 200, 199, 11], dtype=np.int32)
  pos1 = qvl_proc.compute_mrope_positions(
      seq1,
      image_grid_thw=np.array([[1, 4, 4]], dtype=np.int32),
      image_token_id=200,
      video_token_id=201,
  )
  assert pos1.shape == (3, 8)
  # Text before image: 0, 1. Image starts at 2: t=[2,2,2,2], h=[2,2,3,3], w=[2,3,2,3].
  np.testing.assert_array_equal(pos1[0, 2:6], [2, 2, 2, 2])
  np.testing.assert_array_equal(pos1[1, 2:6], [2, 2, 3, 3])
  np.testing.assert_array_equal(pos1[2, 2:6], [2, 3, 2, 3])
  # Text after image continues at 2 + max(4, 4)//2 = 4.
  np.testing.assert_array_equal(pos1[:, 6], [4, 4, 4])
  np.testing.assert_array_equal(pos1[:, 7], [5, 5, 5])

  # Video grid (2, 4, 4) splits into two separate temporal blocks of 4 tokens each.
  vid_seq = np.array(
      [10, 201, 201, 201, 201, 11, 201, 201, 201, 201, 12], dtype=np.int32
  )
  pos_v = qvl_proc.compute_mrope_positions(
      vid_seq,
      video_grid_thw=np.array([[2, 4, 4]], dtype=np.int32),
      image_token_id=200,
      video_token_id=201,
  )
  np.testing.assert_array_equal(pos_v[:, 5], [3, 3, 3])
  np.testing.assert_array_equal(pos_v[0, 6:10], [4, 4, 4, 4])
  np.testing.assert_array_equal(pos_v[:, 10], [6, 6, 6])

  # Packed segments reset positions independently per segment_id!
  packed = np.concatenate([seq1, seq1, np.array([0, 0], dtype=np.int32)])
  seg_ids = np.array([1] * 8 + [2] * 8 + [0, 0], dtype=np.int32)
  pos_packed = qvl_proc.compute_mrope_positions(
      packed,
      image_grid_thw=np.array([[1, 4, 4], [1, 4, 4]], dtype=np.int32),
      image_token_id=200,
      video_token_id=201,
      segment_ids=seg_ids,
  )
  np.testing.assert_array_equal(pos_packed[:, :8], pos1)
  np.testing.assert_array_equal(pos_packed[:, 8:16], pos1)
  np.testing.assert_array_equal(pos_packed[:, 16:], 0)


def test_qwen3_vl_and_qwen3p5_packed_vs_unpacked_logprob_parity():
  for cfg, model_cls, with_ds in (
      (_tiny_qwen3_vl_cfg(), q3_model.Qwen3, True),
      (_tiny_qwen3p5_vl_cfg(moe=False), q35_model.Qwen3p5, False),
      (_tiny_qwen3p5_vl_cfg(moe=True), q35_model.Qwen3p5, False),
  ):
    model = model_cls(cfg, rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(model)

    p1 = np.array([10, 198, 200, 200, 200, 200, 199, 11], dtype=np.int32)
    c1 = np.array([15, 16, 17, 2], dtype=np.int32)
    p2 = np.array([12, 198, 200, 200, 200, 200, 199, 13], dtype=np.int32)
    c2 = np.array([20, 21, 22, 2], dtype=np.int32)

    rng = np.random.default_rng(7)
    v1 = rng.normal(size=(4, cfg.embed_dim)).astype(np.float32) * 0.1
    v2 = rng.normal(size=(4, cfg.embed_dim)).astype(np.float32) * 0.1
    ds1 = (
        rng.normal(size=(2, 4, cfg.embed_dim)).astype(np.float32) * 0.1
        if with_ds
        else None
    )
    ds2 = (
        rng.normal(size=(2, 4, cfg.embed_dim)).astype(np.float32) * 0.1
        if with_ds
        else None
    )

    m1 = qvl_proc.compute_mrope_positions(
        np.concatenate([p1, c1]),
        image_grid_thw=np.array([[1, 4, 4]], dtype=np.int32),
        image_token_id=200,
        video_token_id=201,
    )
    m2 = qvl_proc.compute_mrope_positions(
        np.concatenate([p2, c2]),
        image_grid_thw=np.array([[1, 4, 4]], dtype=np.int32),
        image_token_id=200,
        video_token_id=201,
    )

    lp1 = np.asarray(
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=jnp.asarray(p1[None, :]),
            completion_tokens=jnp.asarray(c1[None, :]),
            pad_id=0,
            eos_id=2,
            visual_embeds=jnp.asarray(v1[None, ...]),
            deepstack_embeds=None if ds1 is None else jnp.asarray(ds1[None, ...]),
            mrope_positions=jnp.asarray(m1[None, ...]),
        )
    )[0]
    lp2 = np.asarray(
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=jnp.asarray(p2[None, :]),
            completion_tokens=jnp.asarray(c2[None, :]),
            pad_id=0,
            eos_id=2,
            visual_embeds=jnp.asarray(v2[None, ...]),
            deepstack_embeds=None if ds2 is None else jnp.asarray(ds2[None, ...]),
            mrope_positions=jnp.asarray(m2[None, ...]),
        )
    )[0]

    # Assemble with SequencePackedBatchAssembler!
    assembler = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        num_generations=2,
        mini_batch_size=1,
        max_packed_len=32,
        pad_id=0,
        visual_embed_shape=(8, cfg.embed_dim),
        deepstack_num_layers=2 if with_ds else 0,
        use_mrope=True,
    )
    dummy = assembler.build_dummy_payload(
        with_old_per_token_logps=False, with_ref_per_token_logps=False
    )
    pay1 = datatypes.RLTrainerPayload(
        prompt_ids=p1,
        prompt_mask=np.ones_like(p1, dtype=np.float32),
        completion_ids=c1,
        completion_mask=np.ones_like(c1, dtype=np.float32),
        advantages=np.ones_like(c1, dtype=np.float32),
        visual_embeds=v1,
        deepstack_embeds=ds1,
        mrope_positions=m1,
    )
    pay2 = datatypes.RLTrainerPayload(
        prompt_ids=p2,
        prompt_mask=np.ones_like(p2, dtype=np.float32),
        completion_ids=c2,
        completion_mask=np.ones_like(c2, dtype=np.float32),
        advantages=np.ones_like(c2, dtype=np.float32),
        visual_embeds=v2,
        deepstack_embeds=ds2,
        mrope_positions=m2,
    )
    batches = list(assembler.feed([pay1, pay2]))
    assert len(batches) == 1
    packed = batches[0].payload
    assert packed.visual_embeds.shape == dummy.visual_embeds.shape
    assert packed.mrope_positions.shape == dummy.mrope_positions.shape
    if with_ds:
      assert packed.deepstack_embeds.shape == dummy.deepstack_embeds.shape

    lp_packed = np.asarray(
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=jnp.asarray(packed.prompt_ids),
            completion_tokens=jnp.asarray(packed.completion_ids),
            pad_id=0,
            eos_id=2,
            segment_ids=jnp.asarray(packed.segment_ids),
            segment_positions=jnp.asarray(packed.segment_positions),
            visual_embeds=jnp.asarray(packed.visual_embeds),
            deepstack_embeds=(
                None
                if packed.deepstack_embeds is None
                else jnp.asarray(packed.deepstack_embeds)
            ),
            mrope_positions=jnp.asarray(packed.mrope_positions),
        )
    )[0]
    # In packed mode, compute_per_token_logps pads index 0 with 0.0 so logp[t]
    # aligns directly with completion_mask[t].
    seg_ids = packed.segment_ids[0]
    cmask = packed.completion_mask[0]
    seg1_comp_idx = np.where((seg_ids == 1) & (cmask > 0))[0]
    seg2_comp_idx = np.where((seg_ids == 2) & (cmask > 0))[0]
    np.testing.assert_allclose(lp_packed[seg1_comp_idx], lp1, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(lp_packed[seg2_comp_idx], lp2, atol=1e-4, rtol=1e-4)


def test_qwen3p5_moe_r3_forced_routed_experts():
  cfg = _tiny_qwen3p5_vl_cfg(moe=True)
  model = q35_model.Qwen3p5(cfg, rngs=nnx.Rngs(0))
  tokens = jnp.array([[10, 11, 12, 13]], dtype=jnp.int32)
  positions = jnp.arange(4, dtype=jnp.int32)[None, :]
  forced_a = jnp.zeros((1, 4, cfg.num_layers, 2), dtype=jnp.int32)
  forced_a = forced_a.at[..., 1].set(1)
  forced_b = jnp.full((1, 4, cfg.num_layers, 2), 2, dtype=jnp.int32)
  forced_b = forced_b.at[..., 1].set(3)
  logits_a, _ = model(tokens, positions, None, None, forced_routed_experts=forced_a)
  logits_b, _ = model(tokens, positions, None, None, forced_routed_experts=forced_b)
  assert logits_a.shape == (1, 4, cfg.vocab_size)
  assert not np.allclose(np.asarray(logits_a), np.asarray(logits_b))


def test_padded_assembler_visual_embeds_deepstack_and_mrope():
  assembler = batch_assembly.PaddedBatchAssembler(
      batch_size=2,
      max_prompt_length=8,
      max_response_length=4,
      pad_id=0,
      num_generations=2,
      mini_batch_size=1,
      visual_embed_shape=(4, 16),
      deepstack_num_layers=2,
      use_mrope=True,
  )
  dummy = assembler.build_dummy_payload(
      with_old_per_token_logps=False, with_ref_per_token_logps=False
  )
  p = np.array([10, 200, 200, 11], dtype=np.int32)
  c = np.array([15, 2], dtype=np.int32)
  m = np.vstack([
      np.arange(6, dtype=np.int32),
      np.arange(6, dtype=np.int32),
      np.arange(6, dtype=np.int32),
  ])
  v = np.ones((2, 16), dtype=np.float32)
  ds = np.full((2, 2, 16), 2.0, dtype=np.float32)
  pay = datatypes.RLTrainerPayload(
      prompt_ids=p,
      prompt_mask=np.ones_like(p, dtype=np.float32),
      completion_ids=c,
      completion_mask=np.ones_like(c, dtype=np.float32),
      advantages=np.ones_like(c, dtype=np.float32),
      visual_embeds=v,
      deepstack_embeds=ds,
      mrope_positions=m,
  )
  batch = list(assembler.feed([pay, pay]))[0].payload
  assert batch.visual_embeds.shape == dummy.visual_embeds.shape == (2, 4, 16)
  assert batch.deepstack_embeds.shape == dummy.deepstack_embeds.shape == (2, 2, 4, 16)
  assert batch.mrope_positions.shape == dummy.mrope_positions.shape == (2, 3, 12)
  # Left-padded prompt (4 tokens -> slots [4..7]), right-padded completion (2 -> [8..9]).
  np.testing.assert_array_equal(batch.mrope_positions[0, 0, 4:8], [0, 1, 2, 3])
  np.testing.assert_array_equal(batch.mrope_positions[0, 0, 8:10], [4, 5])


def test_decode_video_frames_timelens_cv2_and_qwen_env():
  cv2 = pytest.importorskip("cv2")
  with tempfile.TemporaryDirectory() as tmp:
    vid_path = Path(tmp) / "clip.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (64, 64)
    )
    for i in range(16):
      frame = np.full((64, 64, 3), i * 15, dtype=np.uint8)
      writer.write(frame)
    writer.release()

    frames, timestamps = qvl_proc.decode_video_frames_timelens(
        vid_path,
        fps=2.0,
        max_frames=16,
        min_pixels=32 * 32,
        total_pixels=128 * 128 * 8,
    )
    assert len(frames) >= 2 and len(frames) % 2 == 0
    assert len(timestamps) == len(frames)

    task = data.VisionTask(
        task_id="tl:0",
        prompt="<video>When does the brightness change?",
        answer=(1.0, 3.0),
        videos=(vid_path,),
    )
    env = native.QwenVisionEnv(
        task=task,
        kind="timelens",
        model_family="qwen3p5",
        max_images=1,
        video_fps=2.0,
        max_frames=16,
        min_pixels=32 * 32,
        total_pixels=128 * 128 * 8,
    )
    obs, _ = env.reset()
    assert "<|video_pad|>" in obs and "seconds" in obs
    vcfg = _tiny_qwen_vision_cfg(with_deepstack=False)
    tower = qvl_vision.Qwen3VisionTower(vcfg, rngs=nnx.Rngs(0))
    tok = _TinyQwenTokenizer()
    env.processor.image_token_id = 200
    env.processor.video_token_id = 201
    media = env.get_rollout_media(
        prompt_payload=obs, tokenizer=tok, vision_encoder=tower, is_vllm=False
    )
    assert media["visual_embeds"].ndim == 2
    assert media["mrope_positions"].shape[0] == 3
    media_vllm = env.get_rollout_media(
        prompt_payload=obs, tokenizer=tok, vision_encoder=None, is_vllm=True
    )
    assert "videos" in media_vllm and len(media_vllm["videos"]) == 1
    vid_arr, vid_meta = media_vllm["videos"][0]
    assert vid_arr.ndim == 4
    assert vid_meta["do_sample_frames"] is False


def test_qwen_multimodal_vllm_weight_mappings_and_frozen_filter():
  # Qwen3-VL mapping auto-selection + fusion + frozen visual exclusion.
  q3_cfg = _tiny_qwen3_vl_cfg()
  q3 = q3_model.Qwen3(q3_cfg, rngs=nnx.Rngs(0))
  mc3 = mappings_lib.MappingConfig.from_model(q3, backend="vllm_jax")
  assert mc3.to_hf_mappings == q3_map.MULTIMODAL_TO_HF_MAPPINGS
  fused3 = mc3.preprocess_src_state(nnx.state(q3), tp_size=1)
  flat3 = {".".join(str(k) for k in ks): v for ks, v in nnx.to_flat_state(fused3)}
  assert not any(k.startswith("vision_encoder") for k in flat3)
  assert "layers.0.attn.qkv_proj.w" in flat3
  assert "layers.0.mlp.gate_up_proj.kernel" in flat3

  # Qwen3.5 multimodal mapping auto-selection.
  q35_cfg = _tiny_qwen3p5_vl_cfg(moe=False)
  q35 = q35_model.Qwen3p5(q35_cfg, rngs=nnx.Rngs(0))
  mc35 = mappings_lib.MappingConfig.from_model(q35, backend="vllm_jax")
  assert mc35.to_hf_mappings == q35_map.MULTIMODAL_TO_HF_MAPPINGS
  fused35 = mc35.preprocess_src_state(nnx.state(q35), tp_size=1)
  flat35 = {".".join(str(k) for k in ks): v for ks, v in nnx.to_flat_state(fused35)}
  assert not any(k.startswith("vision_encoder") for k in flat35)

  # Frozen multimodal segments are dropped by filter_bindable while keeping LLM weights.
  kept_names, _ = weight_utils.filter_bindable(
      [
          "vllm_model.language_model.model.embed_tokens.weight",
          "vllm_model.visual.blocks.0.attn.qkv.weight",
          "vision_encoder.blocks.0.attn.qkv.kernel",
          "audio_encoder.layers.0.weight",
      ],
      [jnp.ones((4, 4), dtype=jnp.bfloat16) for _ in range(4)],
  )
  assert kept_names == ["vllm_model.language_model.model.embed_tokens.weight"]

  # vllm_model_config multimodal validation allows init_with_random_weights=False.
  vllm_model_config.validate_vllm_rollout_config(
      "Qwen/Qwen3.5-9B",
      sampler_type="inprocess_vllm",
      tp_size=1,
      weight_sync_mode="raiden",
      init_with_random_weights=False,
      multimodal=True,
  )
  assert (
      vllm_model_config.vllm_hf_overrides_for_model(
          "Qwen/Qwen3.5-9B",
          sampler_type="inprocess_vllm",
          weight_sync_mode="raiden",
          init_with_random_weights=False,
          multimodal=True,
      )
      == {}
  )

  # Placeholder run collapsing for vLLM multi-turn.
  collapsed = inprocess_vllm_sampler._collapse_placeholder_runs(
      [10, 151652, 151655, 151655, 151655, 151653, 11]
  )
  assert collapsed == [10, 151652, 151655, 151653, 11]
  collapsed_str = inprocess_vllm_sampler._collapse_placeholder_runs_str(
      "<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>hi"
  )
  assert collapsed_str == "<|vision_start|><|image_pad|><|vision_end|>hi"


def test_vanilla_sampler_qwen3_vl_mrope_prefill_and_decode():
  cfg = _tiny_qwen3_vl_cfg()
  model = q3_model.Qwen3(cfg, rngs=nnx.Rngs(0))
  tok = _TinyQwenTokenizer()
  sampler = vanilla_sampler.VanillaSampler(
      server_id="test",
      config=common_configs.RolloutConfig(
          max_tokens_to_generate=4,
          kv_cache_size=32,
          temperature=0.0,
          return_logprobs=True,
          eos_tokens=[2],
      ),
      transformer=model,
      tokenizer=tok,
  )
  prompt_ids = np.array([10, 198, 200, 200, 200, 200, 199, 11], dtype=np.int32)
  vis = np.ones((4, cfg.embed_dim), dtype=np.float32) * 0.05
  ds = np.ones((2, 4, cfg.embed_dim), dtype=np.float32) * 0.02
  mrope = qvl_proc.compute_mrope_positions(
      prompt_ids,
      image_grid_thw=np.array([[1, 4, 4]], dtype=np.int32),
      image_token_id=200,
      video_token_id=201,
  )
  req = sampler_lib.SamplingRequest(
      request_id="r0",
      prompt=prompt_ids,
      sampling_params=sampler_lib.SamplingParams(
          max_tokens=4, temperature=0.0, return_logprobs=True
      ),
      visual_embeds=vis,
      deepstack_embeds=ds,
      mrope_positions=mrope,
  )
  resp = asyncio.run(sampler.sample(req))
  assert resp.token_ids.size > 0
  assert resp.logprobs is not None and np.isfinite(resp.logprobs).all()


def test_prepare_avqa_resampling_and_clip_disjoint_split():
  with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    wav_src_dir = root / "avqa" / "clips"
    wav_src_dir.mkdir(parents=True)
    # Create 6 stereo 32 kHz clips; 2 questions on clip 0 to verify clip-disjoint holdout.
    rows = []
    for i in range(6):
      clip = wav_src_dir / f"c{i}.wav"
      sr = 32000
      t = np.linspace(0, 0.25, sr // 4, endpoint=False)
      sig = (0.3 * np.sin(2 * np.pi * (440 + 40 * i) * t) * 32767).astype("<i2")
      stereo = np.stack([sig, sig], axis=1)
      with wave.open(str(clip), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
      q_count = 2 if i == 0 else 1
      for q in range(q_count):
        rows.append({
            "audio_path": f"./Joysw909/AVQA/clips/c{i}.wav",
            "question_type": "Which" if i % 2 == 0 else "Where",
            "question_text": f"Q{i}_{q}?",
            "multi_choice": ["a", "b", "c", "d"],
            "answer": q % 4,
        })
    (root / "avqa" / "train_r1aqa_line.json").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    train_p, held_p, n_tr, n_ho = prepare_avqa.prepare_avqa_dataset(
        root, heldout_size=2, seed=0
    )
    assert n_tr + n_ho == 7 and n_ho > 0 and n_tr > 0
    tr_clips = {
        json.loads(line)["prompt"][0]["content"][0]["audio"]
        for line in train_p.read_text().splitlines()
    }
    ho_clips = {
        json.loads(line)["prompt"][0]["content"][0]["audio"]
        for line in held_p.read_text().splitlines()
    }
    assert tr_clips.isdisjoint(ho_clips)
    sample_wav = next(iter(tr_clips))
    with wave.open(sample_wav, "rb") as wf:
      assert wf.getnchannels() == 1
      assert wf.getframerate() == 16000
      assert wf.getsampwidth() == 2


def test_qwen_sft_batch_loss_and_frozen_vision_tower():
  cfg = _tiny_qwen3_vl_cfg()
  model = q3_model.Qwen3(cfg, rngs=nnx.Rngs(0))
  tok = _TinyQwenTokenizer()
  proc = qvl_proc.QwenVLMediaProcessor(
      image_token_id=200,
      video_token_id=201,
      vision_start_token_id=198,
      vision_end_token_id=199,
      min_pixels=32 * 32,
      max_pixels=64 * 64,
  )
  im = Image.fromarray(np.full((64, 64, 3), 90, dtype=np.uint8))
  task = data.VisionTask(
      task_id="g:0",
      prompt="<image>Find x.",
      answer="42",
      images=(im,),
  )
  batch = sft.build_qwen_geo3k_sft_batch(
      [task],
      tok,
      model.vision_encoder,
      proc,
      max_seq_len=64,
      max_visual_tokens=8,
  )
  assert batch.visual_embeds.shape == (1, 8, cfg.embed_dim)
  assert batch.deepstack_embeds.shape == (1, 2, 8, cfg.embed_dim)
  assert batch.mrope_positions.shape == (1, 3, 64)
  assert float(batch.loss_mask.sum()) > 0

  vis_before = jax.tree_util.tree_map(
      np.asarray, nnx.state(model.vision_encoder)
  )
  lm_before = np.asarray(model.embedder.input_embedding.value).copy()

  trainable_filter = nnx.All(nnx.Param, trainer_node._multimodal_language_param)
  sft_cfg = sft_train.load_sft_config(overrides=["max_steps=4", "learning_rate=1e-2"])
  tx = sft_train.create_sft_optimizer(sft_cfg)
  opt = nnx.Optimizer(model, tx, wrt=trainable_filter)
  grad_acc = sft_train.peft_trainer_v2.GradientAccumulator(
      model, trainable_filter, allocate_grads=True, accumulator_dtype=jnp.float32
  )
  (loss, aux), grads = nnx.value_and_grad(
      sft.vlm_sft_loss_fn,
      argnums=nnx.DiffState(0, trainable_filter),
      has_aux=True,
  )(model, batch, pad_id=0, eos_id=2, chunk_size=32)
  grad_acc.add(grads)
  opt.update(model, grad_acc.get())
  grad_acc.reset()
  assert np.isfinite(float(loss)) and float(aux["num_loss_tokens"]) > 0

  # Vision tower MUST remain 100% frozen while LLM weights update!
  vis_after = jax.tree_util.tree_map(
      np.asarray, nnx.state(model.vision_encoder)
  )
  for a, b in zip(
      jax.tree_util.tree_leaves(vis_before),
      jax.tree_util.tree_leaves(vis_after),
      strict=True,
  ):
    np.testing.assert_array_equal(a, b)
  assert not np.allclose(
      lm_before, np.asarray(model.embedder.input_embedding.value)
  )


def test_filter_zero_variance_groups_in_rl_program():
  algo_cfg = algorithm_config.GRPOConfig(
      num_generations=2,
      beta=0.0,
      reward_mode="env",
      use_rollout_logps=False,
      filter_zero_variance_groups=True,
  )
  prog = rl_program.StandardRLProgram(
      algo_config=algo_cfg,
      batch_size=1,
      batch_config=batch_assembly.BatchConfig(
          pad_id=0,
          eos_id=2,
          mini_batch_size=1,
          train_micro_batch_size=1,
          max_prompt_length=8,
          max_response_length=4,
      ),
      sync_weights=False,
  )

  def _make_item(pid: str, g: int, reward: float) -> datatypes.TrajectoryItem:
    return datatypes.TrajectoryItem(
        prompt_id=pid,
        group_index=g,
        start_step=0,
        traj={
            "prompt_tokens": np.array([10, 11], dtype=np.int32),
            "conversation_tokens": np.array([12, 2], dtype=np.int32),
            "conversation_masks": np.array([1.0, 1.0], dtype=np.float32),
            "conversation_text": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            "trajectory_reward": reward,
            "policy_versions": [0],
            "status": datatypes.TrajectoryStatus.SUCCEEDED,
        },
        metadata={"prompt_id": pid, "policy_version": 0},
    )

  async def _run():
    prog.engine = object()
    # Group 0: zero variance (both 1.0) -> must be filtered!
    await prog.raw_q.put(_make_item("p0", 0, 1.0))
    await prog.raw_q.put(_make_item("p0", 1, 1.0))
    # Group 1: mixed (0.0 and 1.0) -> must pass into scored_q!
    await prog.raw_q.put(_make_item("p1", 0, 0.0))
    await prog.raw_q.put(_make_item("p1", 1, 1.0))
    await prog.raw_q.close()
    await prog.critique_stage()
    kept = await prog.scored_q.get()
    nxt = await prog.scored_q.get()
    return kept, nxt

  kept, nxt = asyncio.run(_run())
  assert kept is not None and kept.items[0].prompt_id == "p1"
  assert nxt is None
  assert prog._zero_variance_filtered_groups == 1
  assert "p0" in prog.dispatch_window.skipped_prompt_ids
  assert np.isclose(np.mean(prog._unfiltered_rewards_step), 0.75)


def test_vlm_recipe_yamls_use_float32_master_weights():
  """Regression test: bf16 master weights freeze updates at lr=1e-6."""
  vlm_dir = Path("tunix/dist_rl/examples/vlm_rl")
  for name in (
      "geo3k_qwen3_vl.yaml",
      "geo3k_qwen3_5.yaml",
      "timelens_qwen3_5.yaml",
  ):
    cfg = yaml.safe_load((vlm_dir / name).read_text(encoding="utf-8"))
    assert cfg["model_config"]["dtype"] == "bfloat16", name
    assert cfg["model_config"]["load_dtype"] == "float32", name

  sft_yaml = yaml.safe_load((vlm_dir / "geo3k_sft.yaml").read_text(encoding="utf-8"))
  assert sft_yaml["dtype"] == "bfloat16"
  assert sft_yaml["load_dtype"] == "float32"
  sft_cfg = sft_train.load_sft_config(str(vlm_dir / "geo3k_sft.yaml"))
  assert sft_cfg.load_dtype == "float32"
  assert sft_cfg.max_to_keep == 5

  for name in ("geo3k_multi_qwen3_vl.yaml", "geo3k_multi_qwen3_5.yaml"):
    cfg = yaml.safe_load((vlm_dir / name).read_text(encoding="utf-8"))
    assert cfg["env_kwargs"]["crop"] is False, name
    assert cfg["env_kwargs"]["max_images"] == 1, name


def test_qwen_multi_turn_full_episode_and_truncation_grading():
  """Multi-turn GEO3K grades last \\boxed{} across turns, even on truncation."""
  im = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
  task = data.VisionTask(
      task_id="geo3k-multi:0",
      prompt="<image>Find x.",
      answer="42",
      images=(im,),
  )
  # Case 1: Turn 1 calls calc_score + emits \boxed{42}; Turn 2 omits \boxed{}.
  env = native.QwenVisionEnv(
      task=task,
      kind="geo3k-multi",
      model_family="qwen3_vl",
      max_images=1,
      crop=False,
      max_steps=3,
      min_pixels=32 * 32,
      max_pixels=64 * 64,
  )
  env.reset()
  obs1, rew1, done1, _ = env.step(
      '<tool_call>{"name":"calc_score","arguments":{"answer":"42"}}</tool_call>'
      " Answer: \\boxed{42}"
  )
  assert not done1 and rew1 == 0.0 and "1.0" in str(obs1)
  _, rew2, done2, _ = env.step("Therefore the final answer is 42.")
  assert done2 and rew2 == 1.0
  # Already scored at terminal step -> fallback returns 0.0 (no double count).
  assert env.final_reward_fn is not None and env.final_reward_fn() == 0.0

  # Case 2: Turn 1 emits \boxed{42}, then Turn 2 hits MAX_CONTEXT_LIMIT_REACHED
  # (env.step is skipped on Turn 2) -> final_reward_fn still grades Turn 1!
  env.reset()
  _, rew1, done1, _ = env.step(
      '<tool_call>{"name":"calc_score","arguments":{"answer":"42"}}</tool_call>'
      " Answer: \\boxed{42}"
  )
  assert not done1 and rew1 == 0.0
  assert env.final_reward_fn is not None and env.final_reward_fn() == 1.0
  assert env.final_reward_fn() == 0.0  # Idempotent.


def test_finalize_visual_features_trims_dropped_crop_images():
  """If a cropped image observation is dropped on truncation, trim visual_embeds."""
  im = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
  task = data.VisionTask(
      task_id="geo3k-multi:1",
      prompt="<image>Find x.",
      answer="42",
      images=(im,),
  )
  env = native.QwenVisionEnv(
      task=task,
      kind="geo3k-multi",
      model_family="qwen3_vl",
      max_images=3,
      crop=True,
      max_steps=3,
      min_pixels=32 * 32,
      max_pixels=64 * 64,
  )
  env.reset()
  n_tok_img0 = (
      int(np.prod(env._image_grids[0][0]))
      // (env.processor.spatial_merge_size**2)
  )
  # Trigger crop_image so env now tracks 2 images internally.
  _, _, done1, _ = env.step(
      '<tool_call>{"name":"crop_image","arguments":{"image_index":0,"bbox":[0,0,32,32]}}</tool_call>'
  )
  assert not done1 and len(env._image_grids) == 2

  class _FakeTower:
    def encode_patches(self, pv, grid, jit_fn=None):
      n = int(np.prod(grid[0])) // 4
      return np.ones((n, 16), dtype=np.float32), [np.ones((n, 16), dtype=np.float32)]

  # Simulate MAX_CONTEXT_LIMIT_REACHED dropping the crop observation so full_ids
  # only contains image 0's placeholder tokens.
  img_id = env.processor.image_token_id
  rl_traj = {
      "prompt_tokens": np.array(
          [10, env.processor.vision_start_token_id]
          + [img_id] * n_tok_img0
          + [env.processor.vision_end_token_id, 11],
          dtype=np.int32,
      ),
      "conversation_tokens": np.array([12, 13], dtype=np.int32),
  }
  feats = env.finalize_visual_features(rl_traj=rl_traj, vision_encoder=_FakeTower())
  assert feats["visual_embeds"].shape == (n_tok_img0, 16)
  assert feats["deepstack_embeds"].shape == (1, n_tok_img0, 16)
  assert feats["mrope_positions"].shape == (3, n_tok_img0 + 6)
  assert len(env._image_grids) == 1

