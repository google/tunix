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
"""Zero-TIM end to end on TPU: Gemma 4's trainer and sampler agree.

The sampler (the v2 engine) generates completions and their log-probs; the
trainer (`rl.common.compute_per_token_logps`) scores the same tokens from
left-padded prompts. The log-probs must be bitwise equal.

Runs Gemma 4 E2B, and a 6-layer (one attention-pattern period) dense
Gemma 4 26B A4B model (`enable_moe=False`) to verify 26B's attention
(k_eq_v global layers, 8 / 2 KV heads) and dense MLP.
"""

from __future__ import annotations

import dataclasses
import math
import unittest

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
from tunix.common import configs as common_configs
from tunix.experimental.generate import engine as engine_lib
from tunix.experimental.generate import sampler as sampler_lib
from tunix.experimental.generate import testing_utils
from tunix.experimental.zero_tim_hijax import test_utils
from tunix.generate import base_sampler
from tunix.generate import tokenizer_adapter
from tunix.models.gemma4 import model as model_lib
from tunix.rl import common as rl_common
from tunix.rl import reshard

_PAD_ID = 0
_EOS_ID = 1
# Prompts of different lengths, left-padded to `_PROMPT_WIDTH` for the trainer.
# One per FSDP shard: the trainer's attention shards its batch over `fsdp`.
_PROMPT_LENS = (300, 413, 120, 448, 256, 390, 200, 333)
_PROMPT_WIDTH = 448
# Tokens generated per prompt, so the trainer runs 448 + 64 = 512 positions.
_NUM_TOKENS = 64
_TEMPERATURE = 0.7
# Steps per engine call: a prefill, then 3 decode steps in the decode loop.
_NUM_SCHEDULER_STEPS = 4


def _sanitize_spec_for_shape(
    shape: tuple[int, ...],
    spec: jax.sharding.PartitionSpec | None,
    mesh: jax.sharding.Mesh,
) -> jax.sharding.PartitionSpec:
  """Drops axes absent from `mesh` or not dividing `shape`."""
  if spec is None:
    return jax.sharding.PartitionSpec()
  out: list[str | tuple[str, ...] | None] = []
  for dim, entry in zip(shape, spec):
    if entry is None or entry is jax.sharding.PartitionSpec.UNCONSTRAINED:
      out.append(None)
      continue
    axes = (entry,) if isinstance(entry, str) else tuple(entry)
    kept = tuple(a for a in axes if a in mesh.shape)
    if kept and dim % math.prod(mesh.shape[a] for a in kept) == 0:
      out.append(kept[0] if len(kept) == 1 else kept)
    else:
      out.append(None)
  return jax.sharding.PartitionSpec(*out)


def _gemma4_e2b() -> model_lib.ModelConfig:
  return dataclasses.replace(
      model_lib.ModelConfig.gemma4_e2b(),
      dtype=jnp.dtype(jnp.bfloat16),  # The KV cache's; weights stay f32.
      vision_encoder=None,
      audio_encoder=None,
  )


def _gemma4_26b_a4b_dense() -> model_lib.ModelConfig:
  return dataclasses.replace(
      model_lib.ModelConfig.gemma4_26b_a4b(),
      # One attention-pattern period (5 local, 1 global), small enough for
      # the test host.
      num_layers=6,
      enable_moe=False,
      dtype=jnp.dtype(jnp.bfloat16),
      param_dtype=jnp.dtype(jnp.bfloat16),
      vision_encoder=None,
      audio_encoder=None,
  )


class _TestBases:
  """Namespace to hide the abstract base class from unittest discovery."""

  class Gemma4ZeroTimTestBase(parameterized.TestCase):
    """Samples on `sampler_mesh`, reshards, and scores on `trainer_mesh`."""

    # Sampler settings: the longest prefill chunk, top-k / top-p (None: the full
    # vocabulary), and how many generations to run over the same prompts (later
    # ones hit the prefix cache; the last one is scored).
    _MAX_CHUNKED_PREFILL = 512
    _TOP_K: int | None = None
    _TOP_P: float | None = None
    _NUM_GENERATIONS = 1

    @classmethod
    def _model_config(cls) -> model_lib.ModelConfig:
      raise NotImplementedError

    @classmethod
    def setUpClass(cls):
      super().setUpClass()
      if jax.default_backend() != 'tpu':
        raise unittest.SkipTest('Zero-TIM runs on TPU.')
      cls.sampler_mesh = test_utils.mesh((4, 2), ('dp', 'tp'))
      cls.trainer_mesh = test_utils.mesh((8, 1), ('fsdp', 'tp'))
      config = dataclasses.replace(
          cls._model_config(),
          # The trainer's canonical attention is Tokamax splash attention, which
          # runs on sequences at least a flash block long.
          use_flash_attention=True,
          splash_attention_impl=model_lib.SplashAttentionImpl.TOKAMAX,
          is_zero_tim=True,
          flash_attention_block_size=_PROMPT_WIDTH + _NUM_TOKENS,
      )

      @nnx.jit
      def create() -> model_lib.Gemma4:
        model = model_lib.Gemma4(config, rngs=nnx.Rngs(0))
        state = nnx.state(model)
        specs = jax.tree.map(
            lambda x, s: _sanitize_spec_for_shape(
                x.shape, s, cls.sampler_mesh
            ),
            state,
            nnx.get_partition_spec(state),
        )
        nnx.update(model, jax.lax.with_sharding_constraint(state, specs))
        return model

      with cls.sampler_mesh:
        cls.model = create()
      rng = np.random.default_rng(0)
      cls.prompts = [
          rng.integers(_EOS_ID + 1, config.num_embed, n).tolist()
          for n in _PROMPT_LENS
      ]
      cls.sample_output = cls._sample()
      cls.model = reshard.reshard_model_to_mesh(cls.model, cls.trainer_mesh)

    @classmethod
    def _sample(cls) -> base_sampler.SamplerOutput:
      """Samples on `sampler_mesh` (`(4, 2)`) via `Sampler`."""
      sampler = sampler_lib.Sampler(
          engine_lib.LLMEngine(
              cls.model,
              common_configs.RolloutConfig(
                  top_k=cls._TOP_K,
                  return_logprobs=True,
                  # The weights take about 28% of HBM; the KV cache gets the rest
                  # of a 50% budget.
                  rollout_vanilla_v2_hbm_utilization=0.5,
                  rollout_vanilla_v2_kv_cache_page_size=16,
                  rollout_vanilla_v2_max_num_seqs=len(cls.prompts),
                  rollout_vanilla_v2_max_num_batched_tokens=4096,
                  rollout_vanilla_v2_chunked_prefill_length=cls._MAX_CHUNKED_PREFILL,
                  rollout_vanilla_v2_num_scheduler_steps=_NUM_SCHEDULER_STEPS,
                  rollout_vanilla_v2_is_zero_tim=True,
              ),
              mesh=cls.sampler_mesh,
              max_model_len=_PROMPT_WIDTH + _NUM_TOKENS,
          ),
          tokenizer_adapter.TokenizerAdapter(
              testing_utils.WhitespaceTokenizer()
          ),
      )
      try:
        outs = [
            sampler(
                prompt_token_ids=cls.prompts,
                max_generation_steps=_NUM_TOKENS,
                max_prompt_length=_PROMPT_WIDTH,
                temperature=_TEMPERATURE,
                top_k=cls._TOP_K,
                top_p=cls._TOP_P,
                return_logprobs=True,
            )
            for _ in range(cls._NUM_GENERATIONS)
        ]
        return outs[-1]
      finally:
        sampler.delete_cache()
        jax.clear_caches()

    @parameterized.named_parameters(('unchunked', 0), ('chunked', 16))
    def test_trainer_logprobs_match_sampler_bitwise(self, chunk_size: int):
      assert self.sample_output.logprobs is not None
      completions = np.asarray(self.sample_output.tokens, dtype=np.int32)
      self.assertEqual(completions.shape, (len(self.prompts), _NUM_TOKENS))
      # A pad or EOS token would change the trainer's attention mask.
      self.assertFalse(np.isin(completions, (_PAD_ID, _EOS_ID)).any())

      graphdef, state = nnx.split(self.model)
      # The legacy `with mesh:` context `RLEngine` runs the trainer under.
      with self.trainer_mesh:
        logps = rl_common.compute_per_token_logps(
            graphdef,
            state,
            jnp.asarray(self.sample_output.padded_prompt_tokens),
            jnp.asarray(completions),
            pad_id=_PAD_ID,
            eos_id=_EOS_ID,
            temperature=_TEMPERATURE,
            chunk_size=chunk_size,
            is_zero_tim=True,
        )
      test_utils.assert_bitwise_equal(
          logps, np.asarray(self.sample_output.logprobs)
      )


class Gemma4E2BZeroTimTest(_TestBases.Gemma4ZeroTimTestBase):

  @classmethod
  def _model_config(cls) -> model_lib.ModelConfig:
    return _gemma4_e2b()


class Gemma4E2BSamplerFeaturesZeroTimTest(Gemma4E2BZeroTimTest):
  """E2B with chunked prefill, top-k / top-p sampling, and prefix-cache hits.

  Prefills prompts in 128-token chunks and runs a second generation over the
  same prompts (prefix-cache hits). The sampled logprobs are always the full
  temperature-scaled distribution's (as the trainer scores them), so top-k /
  top-p change only which tokens are sampled.
  """

  _MAX_CHUNKED_PREFILL = 128
  _TOP_K = 50
  _TOP_P = 0.9
  _NUM_GENERATIONS = 2


class Gemma4A4BDenseZeroTimTest(_TestBases.Gemma4ZeroTimTestBase):
  """26B's attention (k_eq_v global layers, 8 / 2 KV heads) and dense MLP."""

  @classmethod
  def _model_config(cls) -> model_lib.ModelConfig:
    return _gemma4_26b_a4b_dense()


if __name__ == '__main__':
  absltest.main()
