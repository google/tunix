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

"""Checks the native VLM recipe's input and reward contracts."""

import asyncio
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import pytest
from tunix.dist_rl.examples.vlm_rl import native
from tunix.dist_rl.examples.vlm_rl import timelens_reward
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.launch.common import resolve_config
from tunix.dist_rl.launch.nodes import orchestrator
from tunix.dist_rl.rollout import sampler
from tunix.dist_rl.rollout import vanilla_sampler
from tunix.dist_rl.worker import rollout_worker
from tunix.generate import gemma3_vision_tokenizer
from tunix.models.gemma3 import model
from tunix.models.gemma3 import vision
from tunix.rl import common
from tunix.rl.agentic import utils as trajectory_utils
from tunix.rl.agentic.parser.chat_template_parser import parser


class _FixtureTokenizer:
  unk_token_id = 1

  def eos_id(self):
    return 2

  def bos_id(self):
    return 3

  def pad_id(self):
    return 0

  def encode(self, text, **kwargs):
    del kwargs
    image_marker = gemma3_vision_tokenizer.IMAGE_SOFT_TOKEN
    return [
        i
        for part in text.split(image_marker)
        for i in [262144, *map(ord, part)]
    ][1:]

  def decode(self, ids, **kwargs):
    del kwargs
    return "".join(chr(i) for i in ids)


def test_gemma3_vision_rollout_logprobs_match_the_trainer():
  vision_config = vision.SigLIPConfig(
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
  config = model.ModelConfig(
      num_layers=1,
      num_embed=256,
      embed_dim=8,
      hidden_dim=16,
      num_heads=2,
      num_kv_heads=1,
      head_dim=4,
      sliding_window_size=16,
      vision_config=vision_config,
      param_dtype=jnp.float32,
  )
  prompt = np.array([3, 219, 219, 219, 219, 90], dtype=np.int32)
  image = np.linspace(-1, 1, 48, dtype=np.float32).reshape(1, 4, 4, 3)
  with jax.set_mesh(
      jax.sharding.Mesh(
          np.asarray(jax.devices()[:1]).reshape(1, 1), ("fsdp", "tp")
      )
  ):
    policy = model.Gemma3(config, rngs=nnx.Rngs(4))
    native_sampler = vanilla_sampler.VanillaSampler(
        "vlm-cpu",
        rollout_worker.RolloutConfig(
            kv_cache_size=16, temperature=1.0, top_p=1.0, return_logprobs=True
        ),
        policy,
        _FixtureTokenizer(),
    )
    sampled = asyncio.run(
        native_sampler.sample(
            sampler.SamplingRequest(
                request_id="image",
                prompt=prompt,
                prepared_images=image,
                sampling_params=sampler.SamplingParams(max_tokens=2),
            )
        )
    )
    assert len(sampled.token_ids)
    graphdef, state = nnx.split(policy)
    logprobs = common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens=jnp.asarray(prompt[None]),
        completion_tokens=jnp.asarray(sampled.token_ids[None]),
        pad_id=0,
        eos_id=2,
        images=jnp.asarray(image[None]),
        token_mask=jnp.ones(
            (1, len(prompt) + len(sampled.token_ids)), dtype=bool
        ),
    )
  np.testing.assert_allclose(
      np.asarray(logprobs)[0], sampled.logprobs, atol=3e-5
  )


def test_crop_adds_exact_image_tokens_to_the_masked_observation():
  task = data.VisionTask(
      "geo3k:0", "<image>What is x?", "7", (Image.new("RGB", (8, 8)),)
  )
  env = native.VisionEnv(
      task=task,
      kind="geo3k-multi",
      max_images=3,
      crop=True,
      group_index=1,
      num_generations=8,
      policy_version=3,
  )
  tokenizer = gemma3_vision_tokenizer.Gemma3VisionTokenizer(
      _FixtureTokenizer(), soft_token_id=219
  )
  chat_parser = parser.GemmaChatTemplateParser(tokenizer)
  question, _ = env.reset()
  before = env.get_rollout_images()
  assert question.count(gemma3_vision_tokenizer.IMAGE_SOFT_TOKEN) == 256
  observation, reward, done, _ = env.step(
      '<tool_call>{"name":"crop_image","arguments":{"bbox":[0,0,2,2]}}</tool_call>'
  )
  assert not done and reward == 0
  images = env.get_rollout_images()
  assert images.shape == (2, 896, 896, 3)
  np.testing.assert_array_equal(images[:1], before)
  tokens, masks = trajectory_utils.tokenize_and_generate_masks(
      [{"role": "user", "content": observation}],
      tokenizer=tokenizer,
      parser=chat_parser,
      contains_first_msg=False,
      contains_generation_msg=True,
  )
  assert np.count_nonzero(np.asarray(tokens) == 219) == 256
  assert not np.any(masks)
  assert env.step(r"The answer is \boxed{7}.")[1:3] == (1.0, True)


@pytest.mark.parametrize(
    ("overlay", "images"), [(None, 1), ("geo3k_multi", 3), ("timelens", 4)]
)
def test_recipe_resolves_model_and_fixed_image_bucket(overlay, images):
  config = Path(native.__file__).resolve().parent
  paths = [config / "geo3k.yaml"]
  if overlay is not None:
    paths.append(config / f"{overlay}.yaml")
  hp = resolve_config.initialize(
      [f"override_config_file={path}" for path in paths]
  )
  settings = orchestrator.build_batch_config(hp, pad_id=0, eos_id=1)
  assert settings.image_batch_shape == (images, 896, 896, 3)
  for role in ("actor", "rollout", "reference"):
    assert hp.config_mapping(f"{role}_model_config")["kwargs"]["multimodal"]
  if overlay == "timelens":
    assert hp.obtain_reward_fn() == [timelens_reward.reward_fn]
    assert timelens_reward.reward_fn(
        ["", ""], ["2-6 seconds", "2-6 seconds"], [(4, 6)] * 2, [False, True]
    ) == [0.5, 0.0]
