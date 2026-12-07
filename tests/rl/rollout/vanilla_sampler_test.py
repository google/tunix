# Copyright 2025 Google LLC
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

# Forked from flax/examples/gemma/sampler_test.py

import asyncio
import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.common import configs
from tunix.generate import utils
from tunix.models.gemma3 import model as gemma3_model_lib
from tunix.models.gemma4 import model as gemma4_model_lib
from tunix.rl.rollout import sampler as base_sampler_lib
from tunix.rl.rollout import vanilla_sampler
from tunix.rl.weight_sync import weight_sync
from tunix.tests import test_common as tc


def _make_requests(prompts, max_tokens: int = 10):
  return [
      base_sampler_lib.SamplingRequest(
          request_id=f'req_{i}',
          prompt=p,
          max_tokens=max_tokens,
      )
      for i, p in enumerate(prompts)
  ]


class VanillaSamplerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.vocab = tc.MockVocab()
    self.transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=self.vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    self.config = configs.RolloutConfig(
        kv_cache_size=64,
        temperature=0.0,
        weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
    )
    self.vanilla_sampler = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_01',
        config=self.config,
        transformer=self.transformer,
        tokenizer=self.vocab,
    )
    self.vanilla_sampler.initialize()

  def test_missing_tokenizer_raises(self):
    with self.assertRaises(TypeError):
      vanilla_sampler.VanillaSampler(  # pyrefly: ignore[missing-argument]
          server_id='tpu_slice_01',
          transformer=self.transformer,
          config=self.config,
      )

  def _make_sampler(
      self,
      transformer=None,
      tokenizer=None,
      image_processor=None,
      raiden_sync_delegate=None,
      **config_kwargs,
  ) -> vanilla_sampler.VanillaSampler:
    cfg_kwargs = {'kv_cache_size': 64, 'temperature': 0.0}
    cfg_kwargs.update(config_kwargs)
    sampler = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_test',
        config=configs.RolloutConfig(**cfg_kwargs),
        transformer=transformer if transformer is not None else self.transformer,
        tokenizer=tokenizer if tokenizer is not None else self.vocab,
        image_processor=image_processor,
        raiden_sync_delegate=raiden_sync_delegate,
    )
    sampler.initialize()
    return sampler

  def test_request_without_max_tokens_uses_config_max_tokens_to_generate(self):
    sampler = self._make_sampler(max_tokens_to_generate=3)
    default = asyncio.run(
        sampler.sample(
            base_sampler_lib.SamplingRequest(request_id='r', prompt='input')
        )
    )
    explicit = asyncio.run(
        sampler.sample(
            base_sampler_lib.SamplingRequest(
                request_id='r', prompt='input', max_tokens=3
            )
        )
    )
    self.assertLessEqual(len(default.token_ids), 3)
    np.testing.assert_array_equal(default.token_ids, explicit.token_ids)

  def assertReasonableTensor(self, array, expected_shape=None):
    self.assertIsNotNone(array)
    if expected_shape is not None:
      self.assertEqual(array.shape, expected_shape)

  @parameterized.named_parameters(
      dict(
          testcase_name='default_float32',
          model_dtype=jax.numpy.float32,
      ),
      dict(
          testcase_name='bfloat16',
          model_dtype=jax.numpy.bfloat16,
      ),
  )
  def test_dtype(self, model_dtype):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(
            vocab_size=vocab.GetPieceSize(), dtype=model_dtype
        ),
        rngs=nnx.Rngs(42),
    )
    sampler = self._make_sampler(transformer=transformer, tokenizer=vocab)
    self.assertEqual(sampler.dtype, model_dtype)

  @parameterized.named_parameters(
      dict(
          testcase_name='case1',
          max_prompt_length=None,
          echo=False,
          return_logits=False,
      ),
      dict(
          testcase_name='case2',
          max_prompt_length=4,
          echo=True,
          return_logits=True,
      ),
      dict(
          testcase_name='case3',
          max_prompt_length=4,
          echo=False,
          return_logits=False,
      ),
      dict(
          testcase_name='case4',
          max_prompt_length=1,
          echo=False,
          return_logits=True,
      ),
  )
  def test_samples_padding_output(self, max_prompt_length, echo, return_logits):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logits=return_logits,
    )
    max_generation_steps = 10
    reqs = _make_requests(
        ['input string', 'hello world'], max_tokens=max_generation_steps
    )
    result_padded = asyncio.run(
        sampler.sample(
            reqs,
            max_prompt_length=max_prompt_length,
            echo=echo,
            pad_output=True,
        )
    )
    result_not_padded = asyncio.run(
        sampler.sample(
            reqs,
            max_prompt_length=max_prompt_length,
            echo=echo,
            pad_output=False,
        )
    )

    for i in range(len(result_not_padded)):
      self.assertEqual(result_not_padded[i].text, result_padded[i].text)
      if return_logits:
        valid_length = (
            utils.find_last_non_pad_idx(
                result_padded[i].token_ids, vocab.pad_id()
            )
            + 1
        )
        np.testing.assert_allclose(
            result_not_padded[i].logits,
            result_padded[i].logits[:valid_length],
        )
        np.testing.assert_allclose(
            result_not_padded[i].token_ids,
            result_padded[i].token_ids[:valid_length],
        )
        if not echo:
          np.testing.assert_equal(
              result_padded[i].token_ids.shape[0], max_generation_steps
          )

  def test_multimodal_samples(self):
    vocab = tc.MockVocab(is_multimodal=True)
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(
            vocab_size=vocab.GetPieceSize(), vision_config=tc.VisionConfig()
        ),
        rngs=nnx.Rngs(42),
    )

    class DummyImageProcessor:

      def __call__(self, images):
        # returns dummy processed images
        return np.ones((len(images), 1, 32, 32, 3), dtype=np.float32)

    image_processor = DummyImageProcessor()
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        image_processor=image_processor,
        return_logits=True,
    )
    max_generation_steps = 8

    # We pass in 2 strings and 2 corresponding dummy images
    images = [
        np.zeros((32, 32, 3)),
        np.zeros((32, 32, 3)),
    ]
    reqs = _make_requests(
        [
            'quantization <soi> <img> <img> Tunix',
            '<soi> <img> <img> Parallax distributed',
        ],
        max_tokens=max_generation_steps,
    )
    responses = asyncio.run(
        sampler.sample(
            reqs,
            max_prompt_length=8,
            echo=True,
            images=images,
        )
    )
    self.assertLen(responses, 2)
    tokens = [r.token_ids for r in responses]
    logits = [r.logits for r in responses]
    self.assertReasonableTensor(tokens)
    self.assertReasonableTensor(logits)
    np.testing.assert_allclose(
        tokens,
        np.array([
            [1, 21, 23, 22, 22, 14, 8, 25, 8, 25, 8, 25, 8, 25],
            [1, 23, 22, 22, 15, 18, 8, 25, 8, 25, 8, 25, 8, 25],
        ]),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='case1',
          max_prompt_length=None,
          echo=False,
      ),
      dict(
          testcase_name='case2',
          max_prompt_length=4,
          echo=True,
      ),
      dict(
          testcase_name='case3',
          max_prompt_length=4,
          echo=False,
      ),
      dict(
          testcase_name='case4',
          max_prompt_length=1,
          echo=False,
      ),
  )
  def test_samples(self, max_prompt_length, echo):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logits=True,
    )
    reqs = _make_requests(['input string', 'hello world'], max_tokens=10)
    result = asyncio.run(
        sampler.sample(
            reqs,
            max_prompt_length=max_prompt_length,
            echo=echo,
        )
    )
    self.assertLen(result, 2)
    if echo:
      self.assertEqual(result[0].logits.shape, (13, vocab.GetPieceSize()))
    else:
      self.assertEqual(result[0].logits.shape, (10, vocab.GetPieceSize()))

    # With 1 beam, the beam search result should be the
    # same as the greedy output
    sampler_beam_1 = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logits=True,
        beam_size=1,
    )
    result_beam_search_1 = asyncio.run(
        sampler_beam_1.sample(
            reqs,
            max_prompt_length=max_prompt_length,
            echo=echo,
        )
    )
    self.assertEqual(
        [r.text for r in result_beam_search_1], [r.text for r in result]
    )

    # Check with multiple beams, it still works.
    sampler_beam_2 = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logits=True,
        beam_size=2,
    )
    result_beam_search_2 = asyncio.run(
        sampler_beam_2.sample(
            reqs,
            max_prompt_length=max_prompt_length,
            echo=echo,
        )
    )
    self.assertIsNotNone(result_beam_search_2)

    sampler_top_p = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        temperature=9.0,
        top_p=0.95,
        seed=0,
    )
    top_p_result = asyncio.run(sampler_top_p.sample(reqs, echo=echo))
    self.assertNotEqual(
        [r.text for r in result], [r.text for r in top_p_result]
    )

    sampler_top_p_2 = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        temperature=9.0,
        top_p=0.95,
        seed=42,
    )
    top_p_result_2 = asyncio.run(sampler_top_p_2.sample(reqs, echo=echo))
    self.assertNotEqual(
        [r.text for r in top_p_result], [r.text for r in top_p_result_2]
    )

    sampler_top_k = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        temperature=9.0,
        top_p=0.95,
        top_k=3,
        seed=42,
    )
    top_k_result = asyncio.run(sampler_top_k.sample(reqs, echo=echo))
    self.assertNotEqual(
        [r.text for r in top_p_result_2], [r.text for r in top_k_result]
    )

  def test_logprobs(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    reqs = _make_requests(['input string', 'hello world'], max_tokens=10)
    # Test greedy logprobs
    greedy_sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logprobs=True,
        temperature=0.0,
    )
    greedy_responses = asyncio.run(greedy_sampler.sample(reqs))
    self.assertLen(greedy_responses, 2)
    for resp in greedy_responses:
      self.assertIsNotNone(resp.logprobs)
      self.assertNotEmpty(resp.logprobs)
      self.assertLen(resp.logprobs, resp.token_ids.shape[0])

    # Test top_p logprobs
    top_p_sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logprobs=True,
        temperature=1.0,
        top_p=0.9,
    )
    top_p_responses = asyncio.run(top_p_sampler.sample(reqs))
    self.assertLen(top_p_responses, 2)
    for resp in top_p_responses:
      self.assertIsNotNone(resp.logprobs)
      self.assertNotEmpty(resp.logprobs)
      self.assertLen(resp.logprobs, resp.token_ids.shape[0])

    # Test beam search logprobs
    beam_sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logprobs=True,
        beam_size=2,
    )
    beam_responses = asyncio.run(beam_sampler.sample(reqs))
    self.assertLen(beam_responses, 2)
    for resp in beam_responses:
      self.assertIsNotNone(resp.logprobs)
      self.assertNotEmpty(resp.logprobs)
      self.assertLen(resp.logprobs, resp.token_ids.shape[0])

  @parameterized.named_parameters(
      dict(testcase_name='top_k_only', temperature=1.0, top_p=1.0, top_k=3),
      dict(testcase_name='top_p_only', temperature=1.0, top_p=0.6, top_k=None),
      dict(
          testcase_name='top_k_1_deterministic',
          temperature=1.0,
          top_p=1.0,
          top_k=1,
      ),
      dict(
          testcase_name='temperature_and_top_k_top_p',
          temperature=0.5,
          top_p=0.8,
          top_k=3,
      ),
  )
  def test_sample_top_p_logprobs_filtered(
      self,
      temperature: float,
      top_p: float,
      top_k: int | None,
  ):
    logits = jnp.array(
        [
            [[2.0, 1.5, 1.0, 0.5, 0.0, -1.0]],
            [[0.2, 2.5, -0.5, 1.8, 1.1, 0.9]],
        ],
        dtype=jnp.float32,
    )
    scaled_logits = logits[:, -1].astype(jnp.float32) / temperature
    k = scaled_logits.shape[-1] if top_k is None or top_k <= 0 else top_k
    logits_sorted, indices = jax.lax.top_k(scaled_logits, k=k)
    probs_sorted = jax.nn.softmax(logits_sorted, axis=-1)
    mask = jnp.cumsum(probs_sorted, axis=-1) - probs_sorted > top_p
    filtered_sorted_logprobs = jax.nn.log_softmax(
        jnp.where(mask, -jnp.inf, logits_sorted), axis=-1
    )
    filtered_vocab_logprobs = jnp.full_like(scaled_logits, -jnp.inf)
    batch_idx = jnp.arange(scaled_logits.shape[0])[:, None]
    filtered_vocab_logprobs = filtered_vocab_logprobs.at[
        batch_idx, indices
    ].set(filtered_sorted_logprobs)

    for seed in range(8):
      next_token, logp_sampled = vanilla_sampler.sample_top_p(
          logits,
          key=jax.random.PRNGKey(seed),
          temperature=temperature,
          top_p=top_p,
          top_k=top_k,
          return_logprobs=True,
      )
      self.assertIsNotNone(logp_sampled)
      expected_logp = filtered_vocab_logprobs[
          jnp.arange(scaled_logits.shape[0]), next_token
      ]
      np.testing.assert_allclose(
          np.asarray(logp_sampled),
          np.asarray(expected_logp),
          rtol=1e-6,
          atol=1e-6,
      )
      if top_k == 1:
        np.testing.assert_allclose(
            np.asarray(logp_sampled),
            np.zeros((2,), dtype=np.float32),
            atol=1e-6,
        )

  def test_sample_top_p_rejects_non_positive_temperature(self):
    logits = jnp.zeros((1, 1, 4), dtype=jnp.float32)
    for bad_temp in (0.0, -0.5):
      with self.assertRaisesRegex(
          ValueError, 'Temperature must be strictly positive'
      ):
        vanilla_sampler.sample_top_p(
            logits,
            key=jax.random.PRNGKey(0),
            temperature=bad_temp,
            top_p=0.9,
            top_k=2,
            return_logprobs=True,
        )

  def test_end_to_end_filtered_logprobs_match_step_logits_bf16(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(
            vocab_size=vocab.GetPieceSize(), dtype=jnp.dtype(jnp.bfloat16)
        ),
        rngs=nnx.Rngs(42),
    )
    temperature = 0.8
    top_p = 0.85
    top_k = 4
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=42,
        return_logits=True,
        return_logprobs=True,
    )
    reqs = _make_requests(['input string', 'hello world'], max_tokens=5)
    responses = asyncio.run(sampler.sample(reqs))
    self.assertLen(responses, 2)
    for resp in responses:
      self.assertIsNotNone(resp.logprobs)
      self.assertIsNotNone(resp.logits)
      self.assertLen(resp.logprobs, resp.token_ids.shape[0])
      self.assertEqual(resp.logits.shape[0], resp.token_ids.shape[0])
      for tok, lp, raw_logits in zip(
          resp.token_ids, resp.logprobs, resp.logits
      ):
        scaled = jnp.asarray(raw_logits, dtype=jnp.float32) / temperature
        logits_sorted, indices = jax.lax.top_k(scaled, k=top_k)
        probs_sorted = jax.nn.softmax(logits_sorted, axis=-1)
        mask = jnp.cumsum(probs_sorted, axis=-1) - probs_sorted > top_p
        filtered = jnp.where(mask, -jnp.inf, logits_sorted)
        filtered_lp = jax.nn.log_softmax(filtered, axis=-1)
        pos = int(np.where(np.asarray(indices) == int(tok))[0][0])
        np.testing.assert_allclose(
            float(lp), float(filtered_lp[pos]), rtol=1e-5, atol=1e-5
        )

  def test_prompt_padding_bucketization(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    sampler = self._make_sampler(transformer=transformer, tokenizer=vocab)
    self.assertEqual(sampler._compiled_prefill_fn._cache_size(), 0)
    asyncio.run(sampler.sample(_make_requests(['input', 'hello'], 10)))
    self.assertEqual(sampler._compiled_prefill_fn._cache_size(), 1)

    asyncio.run(
        sampler.sample(
            _make_requests(
                ['input input input input input', 'hello hello'], 10
            )
        )
    )

    asyncio.run(
        sampler.sample(
            _make_requests(
                ['input input input input input input', 'hello hello'], 10
            )
        )
    )
    self.assertEqual(sampler._compiled_prefill_fn._cache_size(), 2)

  def test_decode_stops_after_prefill_for_single_generation_step(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        temperature=0.0,
        top_p=None,
    )
    sampler.eos_ids = jnp.array([vocab.eos_id()])
    max_prompt_length = 4
    max_generation_steps = 1
    prompt_tokens = sampler.tokenize('input string')
    all_input_ids = jnp.array([
        utils.pad_to_length(
            prompt_tokens,
            target_length=max_prompt_length,
            pad_value=vocab.pad_id(),
            left=True,
        )
    ])
    total_sampling_steps = max_prompt_length + max_generation_steps
    sampling_state = sampler.init_sample_state(
        all_input_ids=all_input_ids,
        total_sampling_steps=total_sampling_steps,
        forbidden_token_ids=None,
    )

    after_prefill = sampler._prefill_fn(
        sampler._flattened_transformer_state, sampling_state, None, echo=False
    )
    self.assertEqual(after_prefill.decoding_step, total_sampling_steps - 1)

    after_decode = sampler._decode_fn(
        sampler._flattened_transformer_state, after_prefill
    )
    self.assertEqual(after_decode.decoding_step, total_sampling_steps - 1)
    np.testing.assert_array_equal(
        np.asarray(after_decode.token_buffer),
        np.asarray(after_prefill.token_buffer),
    )

  def test_state_update(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        kv_cache_size=1024,
        return_logits=True,
    )
    reqs = _make_requests(['input string', 'hello world'], max_tokens=10)
    original_logits = [
        r.logits for r in asyncio.run(sampler.sample(reqs))
    ]

    new_transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    sampler.transformer_state = nnx.variables(new_transformer, nnx.Param)
    new_logits = [r.logits for r in asyncio.run(sampler.sample(reqs))]
    with self.assertRaises(AssertionError):
      for orig, new in zip(original_logits, new_logits):
        np.testing.assert_allclose(orig, new, atol=1e-1, rtol=1e-1)

  def test_lora_state_update(self):
    vocab = tc.MockVocab()
    transformer = tc.get_lora_model(
        tc.ToyTransformer(
            config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
            rngs=nnx.Rngs(0),
        )
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        kv_cache_size=1024,
        return_logits=True,
    )
    reqs = _make_requests(['input string', 'hello world'], max_tokens=10)
    original_logits = [
        r.logits for r in asyncio.run(sampler.sample(reqs))
    ]

    new_transformer = tc.get_lora_model(
        tc.ToyTransformer(
            config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
            rngs=nnx.Rngs(42),
        )
    )
    # Since LoRA_b is initialized to 0, we need to add a small perturbation to
    # the LoRA params to make sure that the new params are different from the
    # original params.
    new_lora_params = nnx.variables(new_transformer, nnx.LoRAParam)
    new_lora_params = jax.tree.map(lambda x: x + 0.1, new_lora_params)

    sampler.transformer_state = new_lora_params
    new_logits = [r.logits for r in asyncio.run(sampler.sample(reqs))]
    with self.assertRaises(AssertionError):
      for orig, new in zip(original_logits, new_logits):
        np.testing.assert_allclose(orig, new, atol=1e-1, rtol=1e-1)

  def test_invalid_state_update(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize(), num_layers=4),
        rngs=nnx.Rngs(0),
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        kv_cache_size=1024,
    )
    new_transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize(), num_layers=6),
        rngs=nnx.Rngs(42),
    )
    with self.assertRaisesRegex(ValueError, '.*must have the same structure.*'):
      sampler.transformer_state = nnx.variables(new_transformer, nnx.Param)

  def test_invalid_lora_state_update(self):
    vocab = tc.MockVocab()
    transformer = tc.get_lora_model(
        tc.ToyTransformer(
            config=tc.ModelConfig(
                vocab_size=vocab.GetPieceSize(), num_layers=4
            ),
            rngs=nnx.Rngs(0),
        )
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        kv_cache_size=1024,
    )
    new_transformer = tc.get_lora_model(
        tc.ToyTransformer(
            config=tc.ModelConfig(
                vocab_size=vocab.GetPieceSize(), num_layers=6
            ),
            rngs=nnx.Rngs(42),
        )
    )
    with self.assertRaisesRegex(ValueError, '.*must have the same structure.*'):
      sampler.transformer_state = nnx.variables(new_transformer, nnx.LoRAParam)

  def test_eos_tokens(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        return_logits=True,
        eos_tokens=[7, 21],
        temperature=0.9,
        top_p=1.0,
        seed=0,
    )
    reqs = _make_requests(
        ['input string training', 'hello world'], max_tokens=10
    )
    with mock.patch.object(
        jax.random,
        'split',
        return_value=(jax.random.PRNGKey(0), jax.random.PRNGKey(0)),
    ):
      responses = asyncio.run(sampler.sample(reqs, max_prompt_length=4))
    np.testing.assert_equal(
        [r.token_ids for r in responses],
        [np.array([14]), np.array([12, 1, 17])],
    )

  def test_forbidden_token_ids(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        kv_cache_size=128,
        temperature=1.0,  # Ensure some randomness
        seed=123,
    )
    vocab_size = vocab.GetPieceSize()
    num_allowed_tokens = vocab_size // 4
    forbidden_tokens = set(range(num_allowed_tokens, vocab_size))
    # EOS is forbidden so we are sure to get a full length generation.
    forbidden_tokens.add(vocab.eos_id())
    max_generation_steps = 100

    reqs = _make_requests(['input string'], max_tokens=max_generation_steps)
    responses = asyncio.run(
        sampler.sample(reqs, forbidden_tokens=forbidden_tokens)
    )
    self.assertLen(responses[0].token_ids, max_generation_steps)
    self.assertNoCommonElements(responses[0].token_ids, forbidden_tokens)

  def test_gemma4_smoke_test(self):
    """Runs a sampling call with a dummy Gemma4 config.

    Useful to catch JAX compilation and model implementation errors early.
    """
    config = gemma4_model_lib.ModelConfig(
        num_layers=2,
        num_embed=32,
        embed_dim=16,
        hidden_dim=16,
        num_heads=4,
        head_dim=16,
        num_kv_heads=1,
        per_layer_input_dim=16,
        sliding_window_size=4,
        param_dtype=jnp.bfloat16,
        attention_pattern=(
            gemma4_model_lib.AttentionType.LOCAL_SLIDING,
            gemma4_model_lib.AttentionType.GLOBAL,
        ),
        final_logit_softcap=30.0,
        local_rope_proportion=1.0,
        global_rope_proportion=0.25,
        global_key_size=16,
        k_eq_v_global=False,
        local_base_frequency=10000,
        global_base_frequency=1000000,
        local_scale_factor=1.0,
        global_scale_factor=1.0,
    )
    rngs = nnx.Rngs(0)
    model = gemma4_model_lib.Gemma4(config, rngs=rngs)
    mock_tokenizer = tc.MockVocab()
    mock_tokenizer.DecodeIds = mock.MagicMock()
    mock_tokenizer.DecodeIds.return_value = 'decoded_string'
    sampler = self._make_sampler(
        transformer=model,
        tokenizer=mock_tokenizer,
        kv_cache_size=32,
    )
    asyncio.run(
        sampler.sample(
            _make_requests(['input string', 'hello world'], max_tokens=10),
            max_prompt_length=10,
        )
    )

  def test_gemma3_decode_only_last_token_consistency(self):
    """Verifies that decode_only_last_token yields identical generated tokens and logits."""
    config = gemma3_model_lib.ModelConfig(
        num_layers=2,
        num_embed=32,
        embed_dim=16,
        hidden_dim=16,
        num_heads=4,
        head_dim=16,
        num_kv_heads=1,
        sliding_window_size=4,
        local_base_frequency=10_000,
        global_base_frequency=1_000_000,
    )
    rngs = nnx.Rngs(42)
    model = gemma3_model_lib.Gemma3(config, rngs=rngs)
    mock_tokenizer = tc.MockVocab()
    mock_tokenizer.DecodeIds = mock.MagicMock()
    mock_tokenizer.DecodeIds.return_value = 'decoded_string'
    reqs = _make_requests(['input string', 'hello world'], max_tokens=10)

    # Run 1: Optimized (decode_only_last_token = True)
    sampler_opt = self._make_sampler(
        transformer=model,
        tokenizer=mock_tokenizer,
        kv_cache_size=32,
        return_logits=True,
    )
    self.assertTrue(sampler_opt._supports_decode_only_last_token)
    res_opt = asyncio.run(
        sampler_opt.sample(reqs, max_prompt_length=10, echo=False)
    )

    # Run 2: Unoptimized (force decode_only_last_token = False)
    sampler_unopt = self._make_sampler(
        transformer=model,
        tokenizer=mock_tokenizer,
        kv_cache_size=32,
        return_logits=True,
    )
    sampler_unopt._supports_decode_only_last_token = False
    res_unopt = asyncio.run(
        sampler_unopt.sample(reqs, max_prompt_length=10, echo=False)
    )

    # Verify tokens and generated logits are identical
    self.assertEqual(len(res_opt), len(res_unopt))
    for r_opt, r_unopt in zip(res_opt, res_unopt):
      np.testing.assert_array_equal(r_opt.token_ids, r_unopt.token_ids)
      self.assertEqual(r_opt.logits.shape, r_unopt.logits.shape)
      np.testing.assert_allclose(
          r_opt.logits, r_unopt.logits, atol=1e-5, rtol=1e-5
      )

  def test_gemma4_decode_only_last_token_consistency(self):
    """Verifies that decode_only_last_token yields identical generated tokens and logits."""
    config = gemma4_model_lib.ModelConfig(
        num_layers=2,
        num_embed=32,
        embed_dim=16,
        hidden_dim=16,
        num_heads=4,
        head_dim=16,
        num_kv_heads=1,
        per_layer_input_dim=16,
        sliding_window_size=4,
        param_dtype=jnp.bfloat16,
        attention_pattern=(
            gemma4_model_lib.AttentionType.LOCAL_SLIDING,
            gemma4_model_lib.AttentionType.GLOBAL,
        ),
        final_logit_softcap=30.0,
        local_rope_proportion=1.0,
        global_rope_proportion=0.25,
        global_key_size=16,
        k_eq_v_global=False,
        local_base_frequency=10000,
        global_base_frequency=1000000,
        local_scale_factor=1.0,
        global_scale_factor=1.0,
    )
    rngs = nnx.Rngs(42)
    model = gemma4_model_lib.Gemma4(config, rngs=rngs)
    mock_tokenizer = tc.MockVocab()
    mock_tokenizer.DecodeIds = mock.MagicMock()
    mock_tokenizer.DecodeIds.return_value = 'decoded_string'
    reqs = _make_requests(['input string', 'hello world'], max_tokens=10)

    # Run 1: Optimized (decode_only_last_token = True)
    sampler_opt = self._make_sampler(
        transformer=model,
        tokenizer=mock_tokenizer,
        kv_cache_size=32,
        return_logits=True,
    )
    self.assertTrue(sampler_opt._supports_decode_only_last_token)
    res_opt = asyncio.run(
        sampler_opt.sample(reqs, max_prompt_length=10, echo=False)
    )

    # Run 2: Unoptimized (force decode_only_last_token = False)
    sampler_unopt = self._make_sampler(
        transformer=model,
        tokenizer=mock_tokenizer,
        kv_cache_size=32,
        return_logits=True,
    )
    sampler_unopt._supports_decode_only_last_token = False
    res_unopt = asyncio.run(
        sampler_unopt.sample(reqs, max_prompt_length=10, echo=False)
    )

    # Verify tokens and generated logits are identical
    self.assertEqual(len(res_opt), len(res_unopt))
    for r_opt, r_unopt in zip(res_opt, res_unopt):
      np.testing.assert_array_equal(r_opt.token_ids, r_unopt.token_ids)
      self.assertEqual(r_opt.logits.shape, r_unopt.logits.shape)
      np.testing.assert_allclose(
          r_opt.logits, r_unopt.logits, atol=1e-5, rtol=1e-5
      )

  def test_sampler_gemma4_multimodal(self):
    vocab = tc.MockVocab(
        mapping_text_to_id={
            '<pad>': 0,
            '<s>': 1,
            '</s>': 2,
            'Describe:': 3,
            '<img>': 258880,
            '<soi>': 255999,
            '<eoi>': 258882,
            '<audio>': 258881,
            '<soa>': 256000,
            '<eoa>': 258883,
        }
    )
    # Since there are a lot of holes (missing ids) in our vocab.
    vocab.DecodeIds = mock.MagicMock()
    vocab.DecodeIds.return_value = 'decoded_string'

    config = gemma4_model_lib.ModelConfig.gemma4_e2b()
    config = dataclasses.replace(
        config,
        num_layers=1,
        num_heads=2,
        head_dim=16,
        embed_dim=32,
        hidden_dim=64,
        num_embed=vocab.GetPieceSize(),
        frac_shared_layers=0.0,
    )
    config.vision_encoder = gemma4_model_lib.vision.VisionEncoderConfig(
        d_model=16,
        num_layers=1,
        num_heads=2,
        ffw_hidden=32,
        patch_size=4,
        output_length=5,
    )
    config.audio_encoder = gemma4_model_lib.audio.ConformerConfig(
        num_layers=1,
        model_dims=16,
        atten_num_heads=2,
        lm_model_dims=32,
    )

    rngs = nnx.Rngs(42)
    transformer = gemma4_model_lib.Gemma4(config, rngs=rngs, text_only=False)
    sampler = self._make_sampler(
        transformer=transformer,
        tokenizer=vocab,
        kv_cache_size=128,
    )

    # Let prompt contain image placeholder tag
    prompt = 'Describe: <img> <audio>'
    dummy_image = np.ones((16, 16, 3), dtype=np.uint8)
    dummy_audio = np.zeros(16000, dtype=np.float32)

    responses = asyncio.run(
        sampler.sample(
            _make_requests([prompt], max_tokens=5),
            images=[dummy_image],
            audios=[dummy_audio],
            max_prompt_length=32,
        )
    )
    self.assertLen(responses, 1)
    self.assertGreater(len(responses[0].token_ids), 0)

  def test_update_params(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(0),
    )
    sampler = self._make_sampler(transformer=transformer, tokenizer=vocab)

    source_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(1),
    )
    new_embedding = jnp.ones_like(source_model.emb.embedding.value) * 123.0
    source_model.emb.embedding.value = new_embedding
    new_state = nnx.state(source_model)

    sampler.update_params(new_state)

    state_dict = {
        '.'.join(str(p) for p in path): var
        for path, var in sampler.transformer_state.flat_state()
    }
    np.testing.assert_allclose(
        np.array(state_dict['emb.embedding'].value),
        np.array(new_embedding),
    )

  def test_update_params_with_filter_types(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(0),
    )
    sampler = self._make_sampler(transformer=transformer, tokenizer=vocab)

    source_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(2),
    )
    new_embedding = jnp.ones_like(source_model.emb.embedding.value) * 77.0
    source_model.emb.embedding.value = new_embedding
    new_state = nnx.state(source_model, nnx.Param)

    sampler.update_params(new_state, filter_types=(nnx.Param,))

    state_dict = {
        '.'.join(str(p) for p in path): var
        for path, var in sampler.transformer_state.flat_state()
    }
    np.testing.assert_allclose(
        np.array(state_dict['emb.embedding'].value),
        np.array(new_embedding),
    )

  def test_update_params_with_filter_types_mixed_sharding_and_non_jax_leaves(
      self,
  ):
    vocab = tc.MockVocab()
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('data',))
    named_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(0),
    )
    # Place only one parameter on NamedSharding while leaving the rest on
    # SingleDeviceSharding so `any(...)` would trigger `reshard_pytree` and
    # fail with AttributeError on `SingleDeviceSharding.mesh`.
    transformer.emb.embedding.value = jax.device_put(
        transformer.emb.embedding.value, named_sharding
    )

    sampler = self._make_sampler(transformer=transformer, tokenizer=vocab)

    source_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(0),
    )
    new_embedding = jax.device_put(
        jnp.ones_like(source_model.emb.embedding.value) * 55.0,
        named_sharding,
    )
    source_model.emb.embedding.value = new_embedding
    new_state = nnx.state(source_model, nnx.Param)

    sampler.update_params(new_state, filter_types=(nnx.Param,))

    state_dict = {
        '.'.join(str(p) for p in path): var
        for path, var in sampler.transformer_state.flat_state()
    }
    np.testing.assert_allclose(
        np.array(state_dict['emb.embedding'].value),
        np.array(new_embedding),
    )

    # Also verify non-jax.Array leaves (no `.sharding` attribute) in dst_params
    # do not raise AttributeError when checking shardings.
    with mock.patch.object(
        nnx,
        'state',
        return_value={'non_jax_leaf': np.zeros((2, 2), dtype=np.float32)},
    ):
      sampler.update_params(new_state, filter_types=(nnx.Param,))

  def test_update_params_precision_conversion(self):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(
            vocab_size=vocab.GetPieceSize(), dtype=jnp.float32
        ),
        rngs=nnx.Rngs(0),
    )
    sampler = self._make_sampler(transformer=transformer, tokenizer=vocab)

    source_model = tc.ToyTransformer(
        config=tc.ModelConfig(
            vocab_size=vocab.GetPieceSize(), dtype=jnp.bfloat16
        ),
        rngs=nnx.Rngs(1),
    )
    new_embedding = jnp.ones_like(source_model.emb.embedding.value) * 42.0
    source_model.emb.embedding.value = new_embedding
    new_state = nnx.state(source_model)

    sampler.update_params(new_state)

    state_dict = {
        '.'.join(str(p) for p in path): var
        for path, var in sampler.transformer_state.flat_state()
    }
    self.assertEqual(state_dict['emb.embedding'].value.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.array(state_dict['emb.embedding'].value),
        np.array(jnp.ones_like(state_dict['emb.embedding'].value) * 42.0),
    )

  def test_single_sampling_request(self):
    req = base_sampler_lib.SamplingRequest(
        request_id='req_01',
        prompt='input string',
        max_tokens=10,
    )
    response = asyncio.run(self.vanilla_sampler.sample(req))
    self.assertIsInstance(response, base_sampler_lib.SamplingResponse)
    self.assertEqual(response.request_id, 'req_01')
    self.assertIsNotNone(response.text)
    self.assertGreater(response.prompt_token_ids.size, 0)

  def test_per_request_seed_advances(self):
    stochastic_sampler = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_stochastic',
        config=configs.RolloutConfig(
            kv_cache_size=64,
            temperature=1.0,
            top_p=1.0,
            seed=42,
            weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
        ),
        transformer=self.transformer,
        tokenizer=self.vocab,
    )
    stochastic_sampler.initialize()
    rng_before = np.asarray(stochastic_sampler._rng).copy()
    req1 = base_sampler_lib.SamplingRequest(
        request_id='req_seed_1',
        prompt='input string',
        max_tokens=8,
    )
    req2 = base_sampler_lib.SamplingRequest(
        request_id='req_seed_2',
        prompt='input string',
        max_tokens=8,
    )
    asyncio.run(stochastic_sampler.sample(req1))
    rng_after_1 = np.asarray(stochastic_sampler._rng).copy()
    asyncio.run(stochastic_sampler.sample(req2))
    rng_after_2 = np.asarray(stochastic_sampler._rng).copy()
    self.assertFalse(np.array_equal(rng_before, rng_after_1))
    self.assertFalse(np.array_equal(rng_after_1, rng_after_2))

  def test_sampling_request_with_logprobs(self):
    sampler_with_logprobs = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_logprobs',
        config=configs.RolloutConfig(
            kv_cache_size=64,
            temperature=0.0,
            return_logprobs=True,
            weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
        ),
        transformer=self.transformer,
        tokenizer=self.vocab,
    )
    sampler_with_logprobs.initialize()
    req = base_sampler_lib.SamplingRequest(
        request_id='req_logprobs',
        prompt='input string',
        max_tokens=10,
    )
    response = asyncio.run(sampler_with_logprobs.sample(req))
    self.assertIsInstance(response, base_sampler_lib.SamplingResponse)
    self.assertEqual(response.request_id, 'req_logprobs')
    self.assertIsNotNone(response.logprobs)

  def test_batch_sampling_requests(self):
    reqs = [
        base_sampler_lib.SamplingRequest(
            request_id='req_a',
            prompt='input string 1',
            max_tokens=8,
        ),
        base_sampler_lib.SamplingRequest(
            request_id='req_b',
            prompt='hello world 2',
            max_tokens=8,
        ),
    ]
    responses = asyncio.run(self.vanilla_sampler.sample(reqs))
    self.assertIsInstance(responses, list)
    self.assertLen(responses, 2)
    self.assertEqual(responses[0].request_id, 'req_a')
    self.assertEqual(responses[1].request_id, 'req_b')
    self.assertIsNotNone(responses[0].text)
    self.assertIsNotNone(responses[1].text)
    self.assertGreater(responses[0].prompt_token_ids.size, 0)
    self.assertGreater(responses[1].prompt_token_ids.size, 0)

  def test_declared_capabilities(self):
    self.assertIsInstance(self.vanilla_sampler, base_sampler_lib.Sampler)
    self.assertIs(self.vanilla_sampler.supports_stop_strings, False)
    self.assertIs(self.vanilla_sampler.supports_sampling_overrides, False)
    self.assertIs(
        self.vanilla_sampler.routed_experts_excludes_last_token, False
    )

  def test_empty_stop_tuple_succeeds(self):
    req = base_sampler_lib.SamplingRequest(
        request_id='req_empty_stop',
        prompt='input string',
        max_tokens=4,
        stop=(),
    )
    response = asyncio.run(self.vanilla_sampler.sample(req))
    self.assertEqual(response.request_id, 'req_empty_stop')

  @parameterized.named_parameters(
      dict(
          testcase_name='stop',
          req_overrides=dict(stop=('END',)),
          regex='does not support per-request stop strings',
      ),
      dict(
          testcase_name='temperature',
          req_overrides=dict(temperature=0.5),
          regex='does not support per-request temperature overrides',
      ),
      dict(
          testcase_name='temperature_matching_config',
          req_overrides=dict(temperature=0.0),
          regex='does not support per-request temperature overrides',
      ),
      dict(
          testcase_name='top_p',
          req_overrides=dict(top_p=0.9),
          regex='does not support per-request top_p overrides',
      ),
  )
  def test_unsupported_per_request_override_fails_fast(
      self, req_overrides, regex
  ):
    bad_req = base_sampler_lib.SamplingRequest(
        request_id='req_bad',
        prompt='input string',
        max_tokens=4,
        **req_overrides,
    )
    with self.assertRaisesRegex(NotImplementedError, regex):
      asyncio.run(self.vanilla_sampler.sample(bad_req))

  @parameterized.named_parameters(
      dict(
          testcase_name='stop',
          req_overrides=dict(stop=('</function>',)),
          regex='does not support per-request stop strings',
      ),
      dict(
          testcase_name='temperature',
          req_overrides=dict(temperature=0.8),
          regex='does not support per-request temperature overrides',
      ),
      dict(
          testcase_name='top_p',
          req_overrides=dict(top_p=0.9),
          regex='does not support per-request top_p overrides',
      ),
  )
  def test_unsupported_per_request_override_in_batch_fails_fast(
      self, req_overrides, regex
  ):
    requests = [
        base_sampler_lib.SamplingRequest(
            request_id='req_ok', prompt='hello world', max_tokens=4
        ),
        base_sampler_lib.SamplingRequest(
            request_id='req_bad',
            prompt='input string',
            max_tokens=4,
            **req_overrides,
        ),
    ]
    with self.assertRaisesRegex(NotImplementedError, regex):
      asyncio.run(self.vanilla_sampler.sample(requests))

  def test_weight_sync_without_raiden_delegate(self):
    self.assertIsNone(asyncio.run(self.vanilla_sampler.bind_weight_sync()))
    self.assertTrue(
        asyncio.run(
            self.vanilla_sampler.pre_weight_sync(
                base_sampler_lib.WeightSyncRequest()
            )
        )
    )
    new_state = self.vanilla_sampler.transformer_state
    req = base_sampler_lib.WeightSyncRequest(weights=new_state)
    self.assertIsNone(
        asyncio.run(self.vanilla_sampler.weight_sync(sync_request=req))
    )
    self.assertTrue(
        asyncio.run(
            self.vanilla_sampler.post_weight_sync(
                base_sampler_lib.WeightSyncRequest()
            )
        )
    )
    with self.assertRaises(NotImplementedError):
      asyncio.run(self.vanilla_sampler.get_weight_sync_metadata())

  def test_weight_sync_with_raiden_delegate(self):
    mock_delegate = mock.MagicMock()
    mock_delegate.serving_corrupted = False
    mock_delegate.has_uncommitted_mutation = False
    mock_delegate.is_bounded.return_value = False
    mock_delegate.bind_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.get_weight_sync_metadata = mock.AsyncMock(
        return_value=[{'unit': 'rollout'}]
    )
    mock_delegate.pre_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.weight_sync = mock.AsyncMock(return_value=10)
    mock_delegate.post_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.abort_weight_sync = mock.AsyncMock(return_value=True)

    sampler_with_raiden = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_raiden',
        config=configs.RolloutConfig(
            kv_cache_size=64,
            weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
        ),
        transformer=self.transformer,
        tokenizer=self.vocab,
        raiden_sync_delegate=mock_delegate,
    )
    sampler_with_raiden.initialize()

    sync_req = base_sampler_lib.WeightSyncRequest(policy_version=10)

    # 1. bind_weight_sync
    asyncio.run(sampler_with_raiden.bind_weight_sync(sync_req))
    mock_delegate.bind_weight_sync.assert_awaited_once_with(
        sync_request=sync_req,
        state=sampler_with_raiden.transformer_state,
        sampler=sampler_with_raiden,
    )
    mock_delegate.is_bounded.return_value = True

    # 2. get_weight_sync_metadata
    metadata = asyncio.run(sampler_with_raiden.get_weight_sync_metadata())
    self.assertEqual(metadata, [{'unit': 'rollout'}])

    # 3. pre_weight_sync
    self.assertTrue(asyncio.run(sampler_with_raiden.pre_weight_sync(sync_req)))
    mock_delegate.pre_weight_sync.assert_awaited_once_with(
        sync_request=sync_req
    )

    # 4. weight_sync
    version = asyncio.run(sampler_with_raiden.weight_sync(sync_req))
    self.assertEqual(version, 10)
    mock_delegate.weight_sync.assert_awaited_once_with(sync_request=sync_req)

    # 5. post_weight_sync
    self.assertTrue(asyncio.run(sampler_with_raiden.post_weight_sync(sync_req)))
    mock_delegate.post_weight_sync.assert_awaited_once_with(
        sync_request=sync_req
    )

  def test_real_raiden_delegate_instantiation_and_sync(self):
    sampler_with_raiden = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_raiden',
        config=configs.RolloutConfig(
            kv_cache_size=64,
            weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
        ),
        transformer=self.transformer,
        tokenizer=self.vocab,
    )
    sampler_with_raiden.initialize()
    self.assertTrue(sampler_with_raiden.enable_raiden)
    self.assertIsNotNone(sampler_with_raiden.raiden_sync_delegate)
    self.assertEqual(
        sampler_with_raiden.raiden_sync_delegate._synchronizers[0].job_name,
        'tpu_slice_raiden',
    )
    self.assertFalse(sampler_with_raiden.raiden_sync_delegate.is_bounded())
    self.assertIs(sampler_with_raiden.raiden_sync_delegate._auto_h2d, True)

  def test_weight_sync_auto_h2d_false_wires_to_raiden_delegate(self):
    sampler_deferred = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_raiden_deferred',
        config=configs.RolloutConfig(
            kv_cache_size=64,
            weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
            weight_sync_auto_h2d=False,
        ),
        transformer=self.transformer,
        tokenizer=self.vocab,
    )
    self.assertIsNotNone(sampler_deferred.raiden_sync_delegate)
    self.assertIs(sampler_deferred.raiden_sync_delegate._auto_h2d, False)
    sync = sampler_deferred.raiden_sync_delegate._synchronizers[0]
    self.assertIs(sync._auto_h2d, False)
    self.assertIs(sync._is_destination, True)


class SamplerTokenInputTest(absltest.TestCase):

  def _make_sampler(self, cache_size: int = 16, **config_kwargs):
    vocab = tc.MockVocab()
    transformer = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
        rngs=nnx.Rngs(42),
    )
    cfg_kwargs = {
        'kv_cache_size': cache_size,
        'temperature': 0.0,
        'top_p': None,
        'top_k': 1,
    }
    cfg_kwargs.update(config_kwargs)
    sampler = vanilla_sampler.VanillaSampler(
        server_id='tpu_slice_token_input',
        config=configs.RolloutConfig(**cfg_kwargs),
        transformer=transformer,
        tokenizer=vocab,
    )
    sampler.initialize()
    return sampler

  def test_prompt_token_ids_bypasses_tokenize_and_returns_exact_padded_ids(
      self,
  ):
    sampler = self._make_sampler(cache_size=16)
    with mock.patch.object(
        sampler,
        'tokenize',
        side_effect=AssertionError('tokenize must not be called'),
    ):
      responses = asyncio.run(
          sampler.sample(
              [
                  base_sampler_lib.SamplingRequest(
                      request_id='req_0',
                      prompt=[0, 3],
                      max_tokens=2,
                  ),
                  base_sampler_lib.SamplingRequest(
                      request_id='req_1',
                      prompt=[4, 0, 5],
                      max_tokens=2,
                  ),
              ],
              max_prompt_length=4,
              echo=True,
              pad_output=True,
          )
      )

    np.testing.assert_array_equal(
        responses[0].prompt_token_ids,
        np.array([0, 3], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        responses[1].prompt_token_ids,
        np.array([4, 0, 5], dtype=np.int32),
    )
    # With echo=True, the leading 0 in [0, 3] and middle 0 in [4, 0, 5] must be
    # preserved in the output tokens rather than stripped as pad_id=0.
    np.testing.assert_array_equal(
        responses[0].token_ids[:2], np.array([0, 3], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        responses[1].token_ids[:3], np.array([4, 0, 5], dtype=np.int32)
    )

    # Also verify init_sample_state builds input_mask and positions from
    # prompt_lengths so valid token 0 is not masked out as padding.
    state = sampler.init_sample_state(
        jnp.array([[0, 0, 0, 3], [0, 4, 0, 5]], dtype=jnp.int32),
        total_sampling_steps=6,
        forbidden_token_ids=None,
        prompt_lengths=jnp.array([2, 3], dtype=jnp.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(state.input_mask[:, :4]),
        np.array([[False, False, True, True], [False, True, True, True]]),
    )
    np.testing.assert_array_equal(
        np.asarray(state.positions[:, :4]),
        np.array([[0, 0, 0, 1], [0, 0, 1, 2]], dtype=np.int32),
    )

  def test_input_strings_populates_prompt_lengths(self):
    sampler = self._make_sampler(cache_size=16)
    responses = asyncio.run(
        sampler.sample([
            base_sampler_lib.SamplingRequest(
                request_id='req_0',
                prompt='input string',
                max_tokens=2,
            ),
            base_sampler_lib.SamplingRequest(
                request_id='req_1',
                prompt='hello world',
                max_tokens=2,
            ),
        ])
    )
    expected_lengths = np.array(
        [
            len(sampler.tokenize('input string')),
            len(sampler.tokenize('hello world')),
        ],
        dtype=np.int32,
    )
    actual_lengths = np.array(
        [len(r.prompt_token_ids) for r in responses], dtype=np.int32
    )
    np.testing.assert_array_equal(actual_lengths, expected_lengths)

  def test_rejects_invalid_inputs(self):
    sampler = self._make_sampler(cache_size=5)
    sampler_beam = self._make_sampler(cache_size=5, beam_size=2)
    with self.assertRaisesRegex(ValueError, 'one output per row'):
      asyncio.run(
          sampler_beam.sample(
              [
                  base_sampler_lib.SamplingRequest(
                      prompt=[1],
                      max_tokens=1,
                  )
              ]
          )
      )
    with self.assertRaisesRegex(ValueError, 'exceeds cache_size'):
      asyncio.run(
          sampler.sample([
              base_sampler_lib.SamplingRequest(
                  prompt=[1, 2, 3, 4],
                  max_tokens=2,
              )
          ])
      )
    with self.assertRaisesRegex(ValueError, 'must not be empty'):
      asyncio.run(sampler.sample([]))
    with self.assertRaisesRegex(ValueError, '1-D'):
      asyncio.run(
          sampler.sample([
              base_sampler_lib.SamplingRequest(
                  prompt=np.zeros((1, 2), dtype=np.int32),
                  max_tokens=1,
              )
          ])
      )

  def test_check_prompt_echo(self):
    expected = [np.array([1, 2], dtype=np.int32), np.array([3], dtype=np.int32)]
    utils.check_prompt_echo(
        expected,
        [
            {
                'prompt_token_ids': [1, 2],
                'meta_info': {'id': '0', 'prompt_tokens': 2},
            },
            {'meta_info': {'id': '1', 'prompt_tokens': 1}},
        ],
    )
    with self.assertRaisesRegex(ValueError, 'Expected 2 outputs, got 1'):
      utils.check_prompt_echo(expected, [{'meta_info': {'id': '0'}}])
    with self.assertRaisesRegex(ValueError, 'Duplicate request_id'):
      utils.check_prompt_echo(
          expected,
          [
              {'meta_info': {'id': 'dup', 'prompt_tokens': 2}},
              {'meta_info': {'id': 'dup', 'prompt_tokens': 1}},
          ],
      )
    with self.assertRaisesRegex(ValueError, 'missing request_id'):
      utils.check_prompt_echo(
          [np.array([1, 2], dtype=np.int32)],
          [{'prompt_token_ids': [1, 2]}],
      )
    with self.assertRaisesRegex(ValueError, 'missing prompt echo'):
      utils.check_prompt_echo(
          [np.array([1, 2], dtype=np.int32)],
          [{'meta_info': {'id': '0'}}],
      )
    with self.assertRaisesRegex(
        ValueError, 'prompt_token_ids differed from input'
    ):
      utils.check_prompt_echo(
          [np.array([1, 2], dtype=np.int32)],
          [{'request_id': '0', 'prompt_token_ids': [1, 999]}],
      )
    with self.assertRaisesRegex(
        ValueError, 'prompt_token_ids differed from input'
    ):
      utils.check_prompt_echo(
          [np.array([1, 2], dtype=np.int32)],
          [{'meta_info': {'id': '0', 'prompt_tokens': 3}}],
      )


if __name__ == '__main__':
  absltest.main()
