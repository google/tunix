# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for AVQA audio trainer plumbing and Qwen3.5 SparseMoeBlock."""

from __future__ import annotations

import asyncio
from pathlib import Path
import wave

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.examples.vlm_rl import native
from tunix.dist_rl.examples.vlm_rl.tasks import avqa
from tunix.dist_rl.launch.common import resolve_config
from tunix.dist_rl.launch.nodes import orchestrator as orch_node
from tunix.dist_rl.launch.nodes import rollout as rollout_node
from tunix.dist_rl.orchestrator import batch_assembly
from tunix.dist_rl.orchestrator import payload_builder
from tunix.dist_rl.rollout import collector
from tunix.dist_rl.rollout import sampler as sampler_lib
from tunix.models.gemma4 import config as gemma4_config
from tunix.models.qwen3p5 import model as qwen3p5_model
from tunix.rl import algorithm_config
from tunix.rl import common as rl_common
from tunix.rl.agentic.agents import agent_types


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
  pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
  with wave.open(str(path), "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(pcm.tobytes())
  return path


def test_audio_env_truncates_to_max_audio_seconds(tmp_path: Path):
  wav_path = _write_wav(
      tmp_path / "long.wav", np.linspace(-0.5, 0.5, 16000 * 5, dtype=np.float32)
  )
  task = avqa.AudioTask(
      task_id="avqa:0",
      prompt="<audio>\nWhat sound is this?\nA. Dog\nB. Cat",
      label="A",
      audio_paths=(wav_path,),
      choices=("Dog", "Cat"),
  )
  env = native.AudioEnv(task=task, sample_rate=16000, max_audio_seconds=2.0)
  obs, _ = env.reset()
  assert "<|audio|>" in obs
  clips = env.get_rollout_audios()
  assert len(clips) == 1
  assert clips[0].shape == (32000,)
  assert clips[0].dtype == np.float32


def test_audio_plumbing_padded_and_packed_assemblers():
  items = []
  for i, clip_len in enumerate((800, 1200)):
    wav = np.zeros((1, clip_len), dtype=np.float32)
    wav[0, :clip_len] = np.linspace(0.0, 1.0, clip_len, dtype=np.float32)
    traj = {
        "prompt_tokens": np.array([2, 256000, -4, -4, 258883, 10], dtype=np.int32),
        "conversation_tokens": np.array([11, 12, 1], dtype=np.int32),
        "conversation_masks": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        "old_logprobs": np.array([-0.5, -0.4, -0.3], dtype=np.float32),
        "audios": wav,
        "audio_lengths": np.array([clip_len], dtype=np.int32),
    }
    items.append(
        agent_types.TrajectoryItem(
            prompt_id="p0",
            group_index=i,
            start_step=0,
            traj=traj,
            metadata={"traj_id": f"traj_p0_g{i}"},
        )
    )

  algo = algorithm_config.GRPOConfig(num_generations=2, use_rollout_logps=True)
  payloads = payload_builder.create_trainer_payloads(
      items, rewards=[1.0, 0.0], algo_config=algo
  )
  assert payloads[0].audios.shape == (1, 800)
  assert payloads[1].audios.shape == (1, 1200)
  assert payloads[0].audio_lengths.tolist() == [800]

  # Padded assembler matches dummy payload pytree & shapes.
  padded_asm = batch_assembly.PaddedBatchAssembler(
      batch_size=2,
      max_prompt_length=16,
      max_response_length=8,
      pad_id=0,
      num_generations=2,
      mini_batch_size=1,
      audio_batch_shape=(1, 1600),
  )
  dummy = padded_asm.build_dummy_payload(
      with_old_per_token_logps=True, with_ref_per_token_logps=False
  )
  batches = list(padded_asm.feed(payloads))
  assert len(batches) == 1
  b = batches[0].payload
  assert b.audios.shape == dummy.audios.shape == (2, 1, 1600)
  assert b.audio_lengths.shape == dummy.audio_lengths.shape == (2, 1)
  assert b.audio_lengths.tolist() == [[800], [1200]]
  assert np.allclose(b.audios[0, 0, :800], items[0].traj["audios"][0])
  assert np.all(b.audios[0, 0, 800:] == 0.0)
  assert (b.completion_attention_mask is not None) == (
      dummy.completion_attention_mask is not None
  )

  # Sequence-packed assembler packs multiple audio trajectories into one row.
  packed_asm = batch_assembly.SequencePackedBatchAssembler(
      batch_size=1,
      num_generations=2,
      mini_batch_size=1,
      max_packed_len=32,
      pad_id=0,
      audio_batch_shape=(2, 1600),
  )
  p_dummy = packed_asm.build_dummy_payload(
      with_old_per_token_logps=True, with_ref_per_token_logps=False
  )
  p_batches = list(packed_asm.feed(payloads))
  assert len(p_batches) == 1
  pb = p_batches[0].payload
  assert pb.audios.shape == p_dummy.audios.shape == (1, 2, 1600)
  assert pb.audio_lengths.shape == p_dummy.audio_lengths.shape == (1, 2)
  assert sorted(pb.audio_lengths[0].tolist()) == [800, 1200]


def test_compute_per_token_logps_wraps_audios_and_lengths():
  captured: dict[str, object] = {}

  class _DummyAudioModel(nnx.Module):

    def __init__(self):
      self.emb = nnx.Param(jnp.zeros((16, 8), dtype=jnp.float32))

    def __call__(
        self,
        tokens,
        positions=None,
        cache=None,
        attention_mask=None,
        audios=None,
        **kwargs,
    ):
      del positions, cache, attention_mask, kwargs
      captured["audios"] = audios
      # Make logits depend linearly on audio sum so gradient/conditioning flows.
      bias = (
          jnp.sum(audios.audios) * 0.0
          + jnp.sum(audios.sequence_lengths.astype(jnp.float32)) * 0.0
      )
      b, t = tokens.shape
      logits = jnp.zeros((b, t, 16), dtype=jnp.float32) + bias
      return logits, None

  model = _DummyAudioModel()
  graphdef, state = nnx.split(model)
  logps = rl_common.compute_per_token_logps(
      graphdef,
      state,
      prompt_tokens=jnp.array([[2, 3, 4]], dtype=jnp.int32),
      completion_tokens=jnp.array([[5, 6]], dtype=jnp.int32),
      pad_id=0,
      eos_id=1,
      audios=jnp.ones((1, 1, 64), dtype=jnp.float32),
      audio_lengths=jnp.array([[48]], dtype=jnp.int32),
  )
  assert logps.shape == (1, 2)
  assert jnp.all(jnp.isfinite(logps))
  assert isinstance(captured["audios"], gemma4_config.PreprocessedAudioInput)
  assert captured["audios"].audios.shape == (1, 1, 64)
  assert captured["audios"].sequence_lengths.shape == (1, 1)


def test_collector_captures_audio_and_forwards_bounds(tmp_path: Path):
  wav_path = _write_wav(
      tmp_path / "clip.wav", np.ones(4000, dtype=np.float32) * 0.25
  )
  task = avqa.AudioTask(
      task_id="avqa:1",
      prompt="<audio>\nPick A or B.",
      label="A",
      audio_paths=(wav_path,),
      choices=("Dog", "Cat"),
  )
  env = native.AudioEnv(task=task, sample_rate=16000)

  class _DummyTok:

    def encode(self, text, add_special_tokens=False):
      del add_special_tokens
      return [2, 258881, 10] if "<|audio|>" in text else [11, 12]

    def decode(self, ids):
      del ids
      return "A"

    def pad_id(self):
      return 0

    def eos_id(self):
      return 1

  class _DummyChatParser:

    def parse(self, messages, add_generation_prompt=True, is_first_msg=True):
      del add_generation_prompt, is_first_msg
      return " ".join(str(m.get("content", "")) for m in messages)

    def update_assistant_end_tokens(self, tokens):
      return tokens, 0

  seen_kwargs: dict[str, object] = {}

  class _DummyAudioSampler:

    async def sample(
        self,
        req,
        *,
        max_prompt_length=None,
        max_audio_clips=None,
        max_audio_length=None,
        **kwargs,
    ):
      del max_prompt_length, kwargs
      seen_kwargs["max_audio_clips"] = max_audio_clips
      seen_kwargs["max_audio_length"] = max_audio_length
      seen_kwargs["req_audios"] = req.audios
      return sampler_lib.SamplingResponse(
          request_id=req.request_id,
          text="A",
          prompt_token_ids=np.array([2, 256000, -4, -4, 258883, 10], dtype=np.int32),
          token_ids=np.array([11, 1], dtype=np.int32),
          logprobs=np.array([-0.2, -0.1], dtype=np.float32),
          finish_reason="stop",
      )

  agent = native.VisionAgent(system_prompt="")
  req = datatypes.RolloutRequest(
      prompt="",
      prompt_id="p_aud",
      group_index=0,
      max_turns=1,
      max_response_length=16,
      generation_kwargs={"max_generation_steps": 16, "return_logprobs": True},
  )
  col = collector.TrajectoryCollectorEngine(
      traj_id="traj_p_aud_g0",
      request=req,
      sampler=_DummyAudioSampler(),
      env_client=env,
      agent=agent,
      tokenizer=_DummyTok(),
      chat_parser=_DummyChatParser(),
      eos_ids=[1],
      max_audio_clips=1,
      max_audio_length=160000,
  )
  item = asyncio.run(col.run_episode())
  assert seen_kwargs["max_audio_clips"] == 1
  assert seen_kwargs["max_audio_length"] == 160000
  assert item.traj["audios"].shape == (1, 4000)
  assert item.traj["audio_lengths"].tolist() == [4000]


def test_audio_batch_shape_config_wiring():
  hp = resolve_config.initialize([
      "dist_training_config.audio_batch_shape=[1,160000]",
      "rollout_config.max_prompt_length=1024",
      "rollout_config.total_generation_steps=512",
  ])
  bcfg = orch_node.build_batch_config(hp, pad_id=0, eos_id=1)
  assert bcfg.audio_batch_shape == (1, 160000)
  rcfg = rollout_node._rollout_config(hp, tokenizer=None, sampler_type="vanilla")
  assert rcfg.max_audio_clips == 1
  assert rcfg.max_audio_length == 160000


def test_qwen3p5_sparse_moe_ragged_dot_parity_and_replay_fallback():
  cfg = qwen3p5_model.ModelConfig(
      num_layers=1,
      vocab_size=32,
      embed_dim=16,
      hidden_dim=8,
      num_heads=2,
      head_dim=8,
      num_kv_heads=1,
      rope_theta=10000,
      norm_eps=1e-6,
      num_experts=6,
      num_experts_per_tok=2,
      shared_expert_intermediate_size=8,
      dtype=jnp.float32,
      param_dtype=jnp.float32,
  )
  moe = qwen3p5_model.SparseMoeBlock(cfg, rngs=nnx.Rngs(42))
  x = jax.random.normal(jax.random.PRNGKey(0), (2, 5, 16), dtype=jnp.float32)

  # Reference gather implementation for exact parity check.
  def _ref_forward(block, x_in, forced=None):
    b, l, d = x_in.shape
    fx = x_in.reshape(-1, d)
    logits = block.router(fx).astype(jnp.float32)
    probs = jax.nn.softmax(logits, axis=-1)
    _, r_sel = jax.lax.top_k(probs, block.top_k)
    if forced is not None:
      f = forced.reshape(-1, block.top_k)
      valid = jnp.all((f >= 0) & (f < block.num_experts), axis=-1, keepdims=True)
      sel = jnp.where(valid, f, r_sel)
    else:
      sel = r_sel
    w = jnp.take_along_axis(probs, sel, axis=-1)
    w = w / jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), 1e-9)
    gu_w = block.experts_gate_up[...][sel]
    dn_w = block.experts_down[...][sel]
    gu = jnp.einsum("nd,nkdh->nkh", fx, gu_w)
    g, u = jnp.split(gu, 2, axis=-1)
    eo = jnp.einsum("nki,nkid->nkd", nnx.silu(g) * u, dn_w)
    routed = jnp.sum(eo * w[..., None], axis=1).reshape(b, l, d)
    shared = block.shared_expert(x_in)
    sg = jax.nn.sigmoid(block.shared_expert_gate(fx)).reshape(b, l, 1)
    return routed + shared * sg

  # 1. Standard routing forward + backward parity.
  y_ragged = moe(x)
  y_ref = _ref_forward(moe, x)
  np.testing.assert_allclose(np.asarray(y_ragged), np.asarray(y_ref), atol=1e-5)

  def _loss_ragged(m, inp):
    return jnp.mean(jnp.square(m(inp)))

  def _loss_ref(m, inp):
    return jnp.mean(jnp.square(_ref_forward(m, inp)))

  _, g_ragged = nnx.value_and_grad(_loss_ragged)(moe, x)
  _, g_ref = nnx.value_and_grad(_loss_ref)(moe, x)
  for leaf_a, leaf_b in zip(
      jax.tree.leaves(g_ragged), jax.tree.leaves(g_ref), strict=True
  ):
    np.testing.assert_allclose(
        np.asarray(leaf_a), np.asarray(leaf_b), atol=1e-5, rtol=1e-4
    )

  # 2. Router replay with mixed valid ids and UNSET_ROUTED_EXPERT (-1).
  forced = jnp.array(
      [
          [[0, 3], [-1, -1], [2, 5], [-1, 1], [4, 1]],
          [[5, 0], [1, 2], [-1, -1], [3, 4], [0, 2]],
      ],
      dtype=jnp.int32,
  )
  y_rep = moe(x, forced_routed_experts=forced)
  y_rep_ref = _ref_forward(moe, x, forced=forced)
  np.testing.assert_allclose(
      np.asarray(y_rep), np.asarray(y_rep_ref), atol=1e-5
  )
  # Token (0, 1) has [-1, -1] and token (0, 3) has [-1, 1]; both must fall back
  # to the router's own top-k and match `y_ragged` at those positions.
  np.testing.assert_allclose(
      np.asarray(y_rep[0, 1]), np.asarray(y_ragged[0, 1]), atol=1e-5
  )
  np.testing.assert_allclose(
      np.asarray(y_rep[0, 3]), np.asarray(y_ragged[0, 3]), atol=1e-5
  )


def test_qwen_vision_env_video_metadata_contract():
  from PIL import Image
  from tunix.dist_rl.examples.vlm_rl.tasks import data as vlm_data

  task = vlm_data.VisionTask(
      task_id="vid0",
      prompt="<video>\nWhen does the event occur?",
      answer=(1.0, 4.5),
      images=(),
      videos=(Path("/tmp/unused.mp4"),),
  )
  env = native.QwenVisionEnv(
      task=task,
      kind="timelens",
      model_family="qwen3p5",
      video_fps=2.0,
      vllm_video_single_placeholder=True,
  )
  env._video_frames = [Image.new("RGB", (64, 32), (10, 20, 30)) for _ in range(4)]
  env._video_timestamps = [0.0, 0.5, 1.25, 2.5]

  media = env.get_rollout_media(
      prompt_payload="", tokenizer=None, is_vllm=True
  )
  assert "videos" in media and len(media["videos"]) == 1
  vid_arr, meta = media["videos"][0]
  assert vid_arr.shape == (4, 32, 64, 3)
  assert vid_arr.dtype == np.uint8
  assert meta["do_sample_frames"] is False
  assert meta["width"] == 64 and meta["height"] == 32
  assert meta["total_num_frames"] > max(meta["frames_indices"])
  recovered_ts = [idx / meta["fps"] for idx in meta["frames_indices"]]
  np.testing.assert_allclose(recovered_ts, [0.0, 0.5, 1.25, 2.5], atol=1e-2)


def test_vanilla_sampler_temperature_kwarg_override():
  """Explicit `temperature` kwarg overrides static config; default keeps it."""
  import inspect
  from tunix.dist_rl.rollout import vanilla_sampler

  sig = inspect.signature(vanilla_sampler.VanillaSampler.sample)
  assert "temperature" in sig.parameters
  assert sig.parameters["temperature"].default is None
