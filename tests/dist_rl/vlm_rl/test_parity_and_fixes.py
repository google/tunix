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

"""Regression tests for VLM RL bug fixes and Miles-parity capabilities."""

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
from safetensors.numpy import save_file
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.examples.vlm_rl import media_refs
from tunix.dist_rl.examples.vlm_rl import native
from tunix.dist_rl.examples.vlm_rl import sft
from tunix.dist_rl.examples.vlm_rl import timelens_reward
from tunix.dist_rl.examples.vlm_rl.tasks import avqa
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.examples.vlm_rl.tasks import geo3k
from tunix.dist_rl.launch.nodes import trainer as trainer_node
from tunix.dist_rl.orchestrator import batch_assembly
from tunix.dist_rl.rollout import collector as collector_lib
from tunix.dist_rl.rollout import sampler as sampler_lib
from tunix.dist_rl.rollout import vanilla_sampler
from tunix.dist_rl.worker import rollout_worker
from tunix.generate import gemma3_vision_tokenizer
from tunix.models.gemma3 import model as g3_model
from tunix.models.gemma3 import params_safetensors as g3_st
from tunix.models.gemma3 import vision as g3_vision
from tunix.rl import common as rl_common
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_parser_lib
from tunix.rl.agentic.trajectory import trajectory_collect_engine as tce
from tunix.rl.rollout import base_rollout


class _FakeHfTokenizer:
  unk_token_id = 1

  def eos_id(self):
    return 106

  def bos_id(self):
    return 2

  def pad_id(self):
    return 0

  def encode(self, text: str, **kwargs):
    del kwargs
    marker = gemma3_vision_tokenizer.IMAGE_SOFT_TOKEN
    eot = "<end_of_turn>"
    out = []
    for part_idx, part in enumerate(text.split(marker)):
      if part_idx > 0:
        out.append(262144)
      for e_idx, seg in enumerate(part.split(eot)):
        if e_idx > 0:
          out.append(106)
        for ch in seg:
          out.append(107 if ch == "\n" else min(ord(ch), 127))
    return out

  def decode(self, ids, **kwargs):
    del kwargs
    chars = []
    for tid in ids:
      if tid == 106:
        chars.append("<end_of_turn>")
      elif tid == 107:
        chars.append("\n")
      elif tid == 219:
        chars.append(gemma3_vision_tokenizer.IMAGE_SOFT_TOKEN)
      elif 0 < tid < 128:
        chars.append(chr(tid))
    return "".join(chars)


def _tiny_gemma3_config(*, param_dtype=jnp.float32) -> g3_model.ModelConfig:
  vcfg = g3_vision.SigLIPConfig(
      num_mm_tokens_per_image_prepool=4,
      num_mm_tokens_per_image=4,
      image_height=4,
      image_width=4,
      patch_size=(2, 2),
      width=8,
      depth=1,
      mlp_dim=16,
      num_heads=2,
  )
  return g3_model.ModelConfig(
      num_layers=1,
      num_embed=256,
      embed_dim=8,
      hidden_dim=16,
      num_heads=2,
      num_kv_heads=1,
      head_dim=4,
      sliding_window_size=16,
      vision_config=vcfg,
      param_dtype=param_dtype,
  )


def test_hf_gemma3_safetensors_loads_2d_pos_embedding_and_preserves_vision_fp32():
  cfg = _tiny_gemma3_config(param_dtype=jnp.bfloat16)
  tensors = {
      "language_model.model.embed_tokens.weight": np.zeros((256, 8), np.float32),
      "language_model.model.norm.weight": np.zeros((8,), np.float32),
      "language_model.model.layers.0.input_layernorm.weight": np.zeros((8,), np.float32),
      "language_model.model.layers.0.post_attention_layernorm.weight": np.zeros((8,), np.float32),
      "language_model.model.layers.0.pre_feedforward_layernorm.weight": np.zeros((8,), np.float32),
      "language_model.model.layers.0.post_feedforward_layernorm.weight": np.zeros((8,), np.float32),
      "language_model.model.layers.0.self_attn.q_proj.weight": np.zeros((8, 8), np.float32),
      "language_model.model.layers.0.self_attn.k_proj.weight": np.zeros((4, 8), np.float32),
      "language_model.model.layers.0.self_attn.v_proj.weight": np.zeros((4, 8), np.float32),
      "language_model.model.layers.0.self_attn.o_proj.weight": np.zeros((8, 8), np.float32),
      "language_model.model.layers.0.self_attn.q_norm.weight": np.zeros((4,), np.float32),
      "language_model.model.layers.0.self_attn.k_norm.weight": np.zeros((4,), np.float32),
      "language_model.model.layers.0.mlp.gate_proj.weight": np.zeros((16, 8), np.float32),
      "language_model.model.layers.0.mlp.up_proj.weight": np.zeros((16, 8), np.float32),
      "language_model.model.layers.0.mlp.down_proj.weight": np.zeros((8, 16), np.float32),
      "multi_modal_projector.mm_input_projection_weight": np.zeros((8, 8), np.float32),
      "multi_modal_projector.mm_soft_emb_norm.weight": np.zeros((8,), np.float32),
      "vision_tower.vision_model.embeddings.patch_embedding.weight": np.zeros((8, 3, 2, 2), np.float32),
      "vision_tower.vision_model.embeddings.patch_embedding.bias": np.zeros((8,), np.float32),
      # Real HF Gemma 3 stores position_embedding.weight as 2D (N, width).
      "vision_tower.vision_model.embeddings.position_embedding.weight": np.arange(32, dtype=np.float32).reshape(4, 8),
      "vision_tower.vision_model.post_layernorm.weight": np.zeros((8,), np.float32),
      "vision_tower.vision_model.post_layernorm.bias": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.layer_norm1.weight": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.layer_norm1.bias": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.layer_norm2.weight": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.layer_norm2.bias": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight": np.zeros((8, 8), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.bias": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight": np.zeros((8, 8), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.bias": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.weight": np.zeros((8, 8), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.bias": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight": np.zeros((8, 8), np.float32),
      "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.bias": np.zeros((8,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight": np.zeros((16, 8), np.float32),
      "vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias": np.zeros((16,), np.float32),
      "vision_tower.vision_model.encoder.layers.0.mlp.fc2.weight": np.zeros((8, 16), np.float32),
      "vision_tower.vision_model.encoder.layers.0.mlp.fc2.bias": np.zeros((8,), np.float32),
  }
  with tempfile.TemporaryDirectory() as tmpdir:
    save_file(tensors, str(Path(tmpdir) / "model.safetensors"))
    m = g3_st.create_model_from_safe_tensors(
        tmpdir, cfg, dtype=jnp.bfloat16, mode="original"
    )
  assert m.vision_encoder.siglip_encoder.pos_embedding.value.shape == (1, 4, 8)
  assert m.vision_encoder.siglip_encoder.pos_embedding.value.dtype == jnp.float32
  assert m.embedder.mm_input_projection.w.value.dtype == jnp.float32
  assert m.embedder.input_embedding.value.dtype == jnp.bfloat16


def test_vision_env_multi_turn_collect_engine_runs_three_turns_with_clean_eos():
  tok = gemma3_vision_tokenizer.Gemma3VisionTokenizer(
      _FakeHfTokenizer(), soft_token_id=219
  )
  cp = chat_parser_lib.GemmaChatTemplateParser(tok)
  task = data.VisionTask(
      "geo3k-multi:0", "<image>Find x", "7", (Image.new("RGB", (8, 8)),)
  )
  env = native.VisionEnv(
      task=task, kind="geo3k-multi", max_images=3, crop=True, max_steps=3
  )
  agent = native.VisionAgent(system_prompt="")
  scripted = [
      '<tool_call>{"name":"crop_image","arguments":{"bbox":[0,0,4,4]}}</tool_call><end_of_turn>',
      '<tool_call>{"name":"calc_score","arguments":{"answer":"6"}}</tool_call><end_of_turn>',
      r"Final Answer: \boxed{7}<end_of_turn>",
  ]
  calls = []

  async def model_call(chat_completions, env=None, max_generation_steps=None, **kw):
    del max_generation_steps
    idx = len(calls)
    calls.append(env.get_rollout_images().shape)
    resp = scripted[idx]
    ptoks = kw.get("prompt_token_ids")
    if ptoks is None:
      pstr = cp.parse(
          chat_completions, add_generation_prompt=True, is_first_msg=True
      )
      ptoks = np.array(tok.encode(pstr), dtype=np.int32)
    ctoks = np.array(tok.encode(resp), dtype=np.int32)
    return base_rollout.RolloutOutput(
        text=[resp],
        logits=None,
        tokens=[ctoks],
        left_padded_prompt_tokens=ptoks[None],
        prompt_lengths=np.array([len(ptoks)], dtype=np.int32),
        logprobs=[np.zeros(len(ctoks), dtype=np.float32)],
    )

  eng = tce.TrajectoryCollectEngine(
      agent=agent,
      env=env,
      model_call=model_call,
      tokenizer=tok,
      chat_parser=cp,
      max_response_length=2048,
  )
  traj = asyncio.run(eng.collect(mode="Token"))
  assert len(calls) == 3
  assert calls == [(1, 896, 896, 3), (2, 896, 896, 3), (2, 896, 896, 3)]
  assert traj["trajectory_reward"] == 1.0
  # Verify 2 images == 512 soft tokens and `<end_of_turn>\n` is preserved.
  all_toks = np.concatenate([traj["prompt_tokens"], traj["conversation_tokens"]])
  assert int(np.count_nonzero(all_toks == 219)) == 512
  decoded_conv = tok.decode(traj["conversation_tokens"].tolist())
  assert "<end_of_turn>\n<start_of_turn>user\n" in decoded_conv


def test_terminal_tool_turn_grades_boxed_answer_and_does_not_crop():
  task = data.VisionTask(
      "geo3k-multi:1", "<image>Find x", "9", (Image.new("RGB", (8, 8)),)
  )
  env = native.VisionEnv(
      task=task, kind="geo3k-multi", max_images=3, crop=True, max_steps=1
  )
  env.reset()
  obs, reward, done, _ = env.step(
      '<tool_call>{"name":"crop_image","arguments":{"bbox":[0,0,4,4]}}</tool_call>'
      r" Answer: \boxed{9}"
  )
  assert done is True
  assert obs is None
  assert reward == 1.0
  assert env.get_rollout_images().shape == (1, 896, 896, 3)


def test_packed_vlm_logprobs_match_unpacked_exact():
  cfg = _tiny_gemma3_config(param_dtype=jnp.float32)
  with jax.set_mesh(
      jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("fsdp", "tp"))
  ):
    policy = g3_model.Gemma3(cfg, rngs=nnx.Rngs(7))
    graphdef, state = nnx.split(policy)

    p1 = np.array([2, 10, 219, 219, 219, 219, 11], dtype=np.int32)
    c1 = np.array([20, 21, 106], dtype=np.int32)
    img1 = np.linspace(-1.0, 0.5, 48, dtype=np.float32).reshape(1, 4, 4, 3)

    p2 = np.array([2, 30, 219, 219, 219, 219, 31], dtype=np.int32)
    c2 = np.array([40, 41, 42, 106], dtype=np.int32)
    img2 = np.linspace(0.2, 1.0, 48, dtype=np.float32).reshape(1, 4, 4, 3)

    # Unpacked logprobs for item 1 and item 2 individually.
    lp1 = np.asarray(
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=jnp.asarray(p1[None]),
            completion_tokens=jnp.asarray(c1[None]),
            pad_id=0,
            eos_id=106,
            images=jnp.asarray(img1[None]),
            token_mask=jnp.ones((1, len(p1) + len(c1)), dtype=jnp.bool_),
        )
    )[0]
    lp2 = np.asarray(
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=jnp.asarray(p2[None]),
            completion_tokens=jnp.asarray(c2[None]),
            pad_id=0,
            eos_id=106,
            images=jnp.asarray(img2[None]),
            token_mask=jnp.ones((1, len(p2) + len(c2)), dtype=jnp.bool_),
        )
    )[0]

    # Pack both visual trajectories into ONE row using SequencePackedBatchAssembler.
    assembler = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        num_generations=1,
        mini_batch_size=2,
        max_packed_len=32,
        pad_id=0,
        image_batch_shape=(3, 4, 4, 3),
    )
    pay1 = datatypes.RLTrainerPayload(
        prompt_ids=p1,
        prompt_mask=np.ones(len(p1), dtype=np.float32),
        completion_ids=c1,
        completion_mask=np.ones(len(c1), dtype=np.float32),
        advantages=np.ones(len(c1), dtype=np.float32),
        images=img1,
    )
    pay2 = datatypes.RLTrainerPayload(
        prompt_ids=p2,
        prompt_mask=np.ones(len(p2), dtype=np.float32),
        completion_ids=c2,
        completion_mask=np.ones(len(c2), dtype=np.float32),
        advantages=np.ones(len(c2), dtype=np.float32),
        images=img2,
    )
    batches = list(assembler.feed([pay1, pay2]))
    assert len(batches) == 1
    packed = batches[0].payload
    assert packed.images.shape == (1, 3, 4, 4, 3)

    packed_lp = np.asarray(
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=jnp.asarray(packed.prompt_ids),
            completion_tokens=jnp.asarray(packed.completion_ids),
            pad_id=0,
            eos_id=106,
            images=jnp.asarray(packed.images),
            segment_ids=jnp.asarray(packed.segment_ids),
            segment_positions=jnp.asarray(packed.segment_positions),
        )
    )[0]

    # Note: FFD sorts longer sequence (pay2: 11 toks) first, then pay1 (10 toks).
    # In packed mode, compute_per_token_logps pads index 0 with 0.0 so logp[t]
    # aligns directly with completion_mask[t].
    seg_ids = packed.segment_ids[0]
    cmask = packed.completion_mask[0]
    seg1_comp_idx = np.where((seg_ids == 1) & (cmask > 0))[0]
    seg2_comp_idx = np.where((seg_ids == 2) & (cmask > 0))[0]
    np.testing.assert_allclose(packed_lp[seg1_comp_idx], lp2, atol=1e-5)
    np.testing.assert_allclose(packed_lp[seg2_comp_idx], lp1, atol=1e-5)


def test_vanilla_sampler_fixed_buckets_and_include_eos():
  cfg = _tiny_gemma3_config(param_dtype=jnp.float32)
  prompt = np.array([2, 219, 219, 219, 219, 50], dtype=np.int32)
  image = np.linspace(-1, 1, 48, dtype=np.float32).reshape(1, 4, 4, 3)
  with jax.set_mesh(
      jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("fsdp", "tp"))
  ):
    policy = g3_model.Gemma3(cfg, rngs=nnx.Rngs(3))
    vs = vanilla_sampler.VanillaSampler(
        "vlm-bucket",
        rollout_worker.RolloutConfig(
            kv_cache_size=24,
            temperature=1.0,
            top_p=1.0,
            return_logprobs=True,
            max_images=3,
        ),
        policy,
        _FakeHfTokenizer(),
    )
    out = asyncio.run(
        vs.sample(
            sampler_lib.SamplingRequest(
                request_id="req1",
                prompt=prompt,
                prepared_images=image,
                sampling_params=sampler_lib.SamplingParams(max_tokens=3),
            ),
            max_prompt_length=12,
            max_images=3,
            include_eos=True,
        )
    )
    assert out.finish_reason in ("stop", "length")
    assert len(out.token_ids) == len(out.logprobs)
    graphdef, state = nnx.split(policy)
    trainer_lp = rl_common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens=jnp.asarray(prompt[None]),
        completion_tokens=jnp.asarray(out.token_ids[None]),
        pad_id=0,
        eos_id=106,
        images=jnp.asarray(image[None]),
        token_mask=jnp.ones((1, len(prompt) + len(out.token_ids)), dtype=bool),
    )
    np.testing.assert_allclose(np.asarray(trainer_lp)[0], out.logprobs, atol=3e-5)


def test_media_ref_store_and_compression_roundtrip():
  with tempfile.TemporaryDirectory() as tmpdir:
    store = media_refs.MediaRefStore(tmpdir, cache_size=8, max_workers=2)
    try:
      im1 = Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8))
      im2 = Image.fromarray(np.full((16, 16, 3), 240, dtype=np.uint8))
      ref1 = store.put_image(im1)
      ref1_dup = store.put_image(im1)
      ref2 = store.put_image(im2)
      assert ref1 == ref1_dup
      loaded = store.load_images_parallel([ref1, ref2])
      assert np.asarray(loaded[0])[0, 0, 0] == 120
      assert np.asarray(loaded[1])[0, 0, 0] == 240
      opened = data.open_image(ref1)
      assert np.asarray(opened)[0, 0, 0] == 120
    finally:
      store.close()
  pixels = np.linspace(-1.0, 1.0, 2 * 16 * 16 * 3, dtype=np.float32).reshape(
      2, 16, 16, 3
  )
  packed = media_refs.compress_pixel_batch(pixels)
  assert sum(len(b) for b in packed) < pixels.nbytes
  restored = media_refs.decompress_pixel_batch(packed, normalize="gemma")
  np.testing.assert_allclose(restored, pixels, atol=0.01)


def test_timelens_eval_mode_does_not_zero_truncated():
  assert timelens_reward.reward_fn(
      [""], ["2-6 seconds"], [(4.0, 6.0)], [True], mode="train"
  ) == [0.0]
  assert timelens_reward.reward_fn(
      [""], ["2-6 seconds"], [(4.0, 6.0)], [True], mode="eval"
  ) == [0.5]


def test_avqa_thinking_strip_and_audio_env():
  # Distractor `(A)` in thinking must be ignored; visible `(C)` must score 1.0.
  resp_qwen = "<think>Option (A) looks possible, wait no.</think>Final answer: (C)"
  assert avqa.avqa_reward(resp_qwen, "C", {"choices": ["dog", "cat", "bird", "car"]}) == 1.0
  resp_gemma4 = "<|channel>thought\nCould be (B)...<channel|>Answer: C"
  assert avqa.avqa_reward(resp_gemma4, "C", {"choices": ["dog", "cat", "bird", "car"]}) == 1.0
  assert avqa.avqa_reward(resp_gemma4, "B", {"choices": ["dog", "cat", "bird", "car"]}) == 0.0

  with tempfile.TemporaryDirectory() as tmpdir:
    wav_path = Path(tmpdir) / "clip.wav"
    with wave.open(str(wav_path), "wb") as wf:
      wf.setnchannels(1)
      wf.setsampwidth(2)
      wf.setframerate(16000)
      wf.writeframes(np.zeros(1600, dtype=np.int16).tobytes())
    jsonl = Path(tmpdir) / "avqa.jsonl"
    jsonl.write_text(
        json.dumps({
            "prompt": "<audio>What instrument is playing? (A) Piano (B) Violin",
            "audios": ["clip.wav"],
            "label": "B",
            "metadata": {"choices": ["Piano", "Violin"]},
        }) + "\n",
        encoding="utf-8",
    )
    tasks = avqa.load_avqa_jsonl(jsonl)
    env = native.AudioEnv(task=tasks[0])
    obs, _ = env.reset()
    assert "<|audio|>" in obs
    assert len(env.get_rollout_audios()) == 1
    assert env.get_rollout_audios()[0].shape == (1600,)
    _, reward, done, _ = env.step("<|channel>thought\nNot A<channel|>The answer is (B).")
    assert done and reward == 1.0


def test_vlm_sft_loss_and_frozen_vision_filter():
  cfg = _tiny_gemma3_config(param_dtype=jnp.float32)
  tok = gemma3_vision_tokenizer.Gemma3VisionTokenizer(
      _FakeHfTokenizer(), soft_token_id=219
  )
  task = data.VisionTask(
      "geo3k:0", "<image>Find x.", "42", (Image.new("RGB", (4, 4)),)
  )
  # Use tiny vision config matching tiny Gemma3 directly!
  batch = sft.build_geo3k_sft_batch(
      [task], tok, max_seq_len=128, max_images=1, vision_config=cfg.vision_config
  )
  assert batch.images.shape == (1, 1, 4, 4, 3)
  assert int(np.count_nonzero(batch.input_tokens == 219)) == 4
  with jax.set_mesh(
      jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("fsdp", "tp"))
  ):
    policy = g3_model.Gemma3(cfg, rngs=nnx.Rngs(11))
    wrt = nnx.All(nnx.Param, trainer_node._gemma3_language_param)  # pylint: disable=protected-access
    trainable_state = nnx.state(policy, wrt)
    trainable_paths = [
        ".".join(str(k.key if hasattr(k, "key") else k) for k in path)
        for path, _ in jax.tree_util.tree_flatten_with_path(
            trainable_state.to_pure_dict()
        )[0]
    ]
    assert trainable_paths
    assert not any(p.startswith("vision_encoder") for p in trainable_paths)
    assert not any(p.startswith("embedder.mm_") for p in trainable_paths)
    (loss, aux), grads = nnx.value_and_grad(
        sft.vlm_sft_loss_fn, argnums=nnx.DiffState(0, wrt), has_aux=True
    )(policy, batch, pad_id=0, eos_id=106)
    assert np.isfinite(float(loss))
    assert float(aux["num_loss_tokens"]) > 0.0
    grad_leaves = jax.tree_util.tree_leaves(grads)
    assert any(np.any(np.asarray(g) != 0) for g in grad_leaves)


def test_standard_rl_program_held_out_eval_routes_and_uses_eval_mode():
  from tunix.dist_rl.orchestrator import rl_program
  from tunix.rl import algorithm_config
  from tunix.rl.agentic.agents import agent_types

  seen_modes = []

  def _eval_reward_fn(prompts, completions, mode="train", **_):
    del prompts
    seen_modes.append(mode)
    return [1.0 if "ok" in c else 0.0 for c in completions]

  class _FakeEvalEngine:

    def __init__(self):
      self.q = asyncio.Queue()

    async def dispatch_rollouts(self, prompts, **kw):
      del kw
      for p in prompts:
        item = agent_types.TrajectoryItem(
            prompt_id=p["prompt_id"],
            traj={
                "prompt_tokens": np.array([2, 10], np.int32),
                "conversation_tokens": np.array([20, 106], np.int32),
                "conversation_masks": np.array([1, 1], np.int32),
                "logprobs": np.array([-0.1, -0.1], np.float32),
                "conversation_text": [
                    {"role": "user", "content": p["prompt"]},
                    {"role": "assistant", "content": "ok"},
                ],
                "trajectory_reward": 0.0,
            },
            metadata=dict(p["metadata"]),
            is_valid=True,
        )
        await self.q.put([item])

    async def poll_rollouts(self):
      return await self.q.get()

  async def _run():
    eng = _FakeEvalEngine()
    prog = rl_program.StandardRLProgram(
        algo_config=algorithm_config.GRPOConfig(
            num_generations=2, reward_mode="reward_fn"
        ),
        dataset=[],
        reward_fns=[_eval_reward_fn],
        batch_config=batch_assembly.BatchConfig(
            pad_id=0,
            eos_id=1,
            max_prompt_length=8,
            max_response_length=8,
            mini_batch_size=1,
            train_micro_batch_size=1,
        ),
        generation_args=datatypes.GenerationArgs(temperature=1.0),
        batch_size=1,
        eval_dataset=[
            {"prompt": "q1", "metadata": {}},
            {"prompt": "q2", "metadata": {}},
        ],
        eval_every_n_steps=1,
    )
    prog.engine = eng
    poll_task = asyncio.create_task(prog.polling_stage())
    try:
      metrics = await prog._run_held_out_eval(1)  # pylint: disable=protected-access
      assert metrics["eval/rewards/mean"] == 1.0
      assert metrics["eval/num_examples"] == 2.0
      assert seen_modes == ["eval"]
    finally:
      prog._dispatch_done.set()  # pylint: disable=protected-access
      poll_task.cancel()
      try:
        await poll_task
      except asyncio.CancelledError:
        pass

  asyncio.run(_run())


def test_vllm_sampler_forwards_multimodal_data():
  from types import SimpleNamespace
  from tunix.dist_rl.rollout import vllm_sampler

  captured = []

  class _FakeEngine:

    def generate(self, prompt, params, request_id):
      captured.append((prompt, params, request_id))

      async def _gen():
        yield SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    text="ok",
                    token_ids=[10, 106],
                    logprobs=[{10: SimpleNamespace(logprob=-0.1)}, {106: SimpleNamespace(logprob=-0.2)}],
                    finish_reason="stop",
                    routed_experts=None,
                )
            ],
            prompt_token_ids=[2, 20],
        )

      return _gen()

  sampler = object.__new__(vllm_sampler.VllmSampler)
  sampler.config = rollout_worker.RolloutConfig(
      kv_cache_size=32, temperature=1.0, top_p=1.0, return_logprobs=True
  )
  sampler._engine = _FakeEngine()
  sampler._is_paused = False
  sampler._is_running = True
  sampler.engine_args = None
  sampler._build_vllm_params = lambda *a, **kw: SimpleNamespace(
      logprobs=1, cache_salt=None
  )
  img = Image.new("RGB", (8, 8))
  wav = np.zeros(1600, dtype=np.float32)
  res = asyncio.run(
      sampler.sample(
          sampler_lib.SamplingRequest(
              request_id="mm1",
              prompt="Describe media",
              images=[img],
              audios=[wav],
          )
      )
  )
  assert res.text == "ok"
  assert len(captured) == 1
  engine_prompt = captured[0][0]
  assert engine_prompt["prompt"] == "Describe media"
  assert engine_prompt["multi_modal_data"]["image"] == [img]
  assert engine_prompt["multi_modal_data"]["audio"] == [wav]


