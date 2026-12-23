# Copyright 2026 The Tunix Authors.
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

import asyncio
from concurrent import futures
import time
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax.numpy as jnp
import numpy as np
from tunix.common import configs as common_configs
from tunix.experimental.generate import request as request_lib
from tunix.experimental.generate import sampler as sampler_lib
from tunix.experimental.generate import testing_utils
from tunix.experimental.generate import utils
from tunix.generate import tokenizer_adapter


def run_on_engine(
    prompt: str | list[int],
    *,
    max_tokens: int = 8,
    offset: float = 0.0,
) -> request_lib.EngineResponse:
  """Returns the output a fresh engine produces for `prompt`."""
  engine = testing_utils.make_engine(
      testing_utils.PagedSumTransformer(offset=offset),
      eos_token_ids=frozenset({testing_utils.WhitespaceTokenizer().eos_id()}),
  )
  prompt_token_ids = (
      [int(t) for t in prompt.split()]
      if isinstance(prompt, str)
      else list(prompt)
  )
  engine.add_request(
      testing_utils.make_request('0', prompt_token_ids, max_tokens=max_tokens)
  )
  outputs = []
  while engine.has_unfinished_requests():
    outputs.extend(engine.step())
  return outputs[0]


class _NoEosTokenizer:
  """Whitespace tokenizer with no EOS token id."""

  def __init__(self):
    self._base = testing_utils.WhitespaceTokenizer()

  def encode(self, text: str) -> list[int]:
    return self._base.encode(text)

  def decode(self, ids: list[int]) -> str:
    return self._base.decode(ids)

  def bos_id(self) -> int | None:
    return self._base.bos_id()

  def eos_id(self) -> int | None:
    return None

  def pad_id(self) -> int:
    return self._base.pad_id()


class _SamplerTests(absltest.TestCase):
  """Tests shared by both modes. Subclasses set `server_mode`."""

  server_mode: bool

  def make_sampler(
      self,
      transformer: nnx.Module | None = None,
      *,
      tokenizer=None,
      max_model_len: int | None = 24,
      max_prompt_length: int = 16,
      max_tokens_to_generate: int = 8,
      max_top_k: int = 4,
      return_logprobs: bool = False,
      return_logits: bool = False,
      num_top_logprobs: int = 0,
      eos_tokens: list[int] | None = None,
      server_submission_threshold: int = 0,
      server_submission_timeout_s: float = 0.0,
      mesh=None,
  ) -> sampler_lib.Sampler:
    device_mesh = mesh if mesh is not None else testing_utils.mesh()
    rollout_config = common_configs.RolloutConfig(
        max_prompt_length=max_prompt_length,
        max_tokens_to_generate=max_tokens_to_generate,
        top_k=max_top_k,
        eos_tokens=eos_tokens,
        return_logprobs=return_logprobs,
        return_logits=return_logits,
        rollout_vanilla_v2_server_mode=self.server_mode,
        rollout_vanilla_v2_server_mode_submission_threshold=server_submission_threshold,
        rollout_vanilla_v2_server_mode_submission_timeout_s=server_submission_timeout_s,
        rollout_vanilla_v2_num_top_logprobs=num_top_logprobs,
        rollout_vanilla_v2_kv_cache_page_size=testing_utils.PAGE_SIZE,
        rollout_vanilla_v2_max_num_seqs=4,
        rollout_vanilla_v2_max_num_batched_tokens=32,
        rollout_vanilla_v2_chunked_prefill_length=32,
    )
    with mock.patch.object(
        utils,
        'resolve_max_device_size_gib',
        return_value=64 * testing_utils.GIB_PER_PAGE,
        autospec=True,
    ):
      sampler = sampler_lib.Sampler(
          transformer
          if transformer is not None
          else testing_utils.PagedSumTransformer(),
          tokenizer
          if tokenizer is not None
          else testing_utils.WhitespaceTokenizer(),
          rollout_config=rollout_config,
          mesh=device_mesh,
          max_model_len=max_model_len,
      )
    self.addCleanup(sampler.stop)
    return sampler

  def test_single_string_prompt(self):
    sampler = self.make_sampler()
    expected = run_on_engine('1 2 3')

    output = sampler('1 2 3', max_generation_steps=8)

    self.assertEqual(
        output.text, [' '.join(str(t) for t in expected.token_ids)]
    )
    self.assertLen(output.tokens, 1)
    self.assertEqual(output.tokens[0].tolist(), expected.token_ids.tolist())
    self.assertIsNotNone(output.prompt_lengths)
    assert output.prompt_lengths is not None
    self.assertEqual(output.prompt_lengths.tolist(), [3])
    self.assertEqual(
        output.padded_prompt_tokens.tolist(), [[0, 1, 2, 3]]
    )

  def test_outputs_follow_prompt_order_and_left_pad_prompts(self):
    sampler = self.make_sampler()
    prompts = ['5', '1 2 3 4 5', '9 8 7']
    expected_outputs = [
        run_on_engine(prompt, max_tokens=3) for prompt in prompts
    ]

    output = sampler(prompts, max_generation_steps=3)

    self.assertEqual(
        output.text,
        [' '.join(str(t) for t in e.token_ids) for e in expected_outputs],
    )
    self.assertEqual(
        [t.tolist() for t in output.tokens],
        [e.token_ids.tolist() for e in expected_outputs],
    )
    self.assertIsNotNone(output.prompt_lengths)
    assert output.prompt_lengths is not None
    self.assertEqual(output.prompt_lengths.tolist(), [1, 5, 3])
    self.assertEqual(
        output.padded_prompt_tokens.tolist(),
        [
            [0, 0, 0, 0, 0, 0, 0, 5],
            [0, 0, 0, 1, 2, 3, 4, 5],
            [0, 0, 0, 0, 0, 9, 8, 7],
        ],
    )

  def test_prompt_token_ids_input(self):
    sampler = self.make_sampler()
    token_ids = [[1, 2, 3], [4, 5]]
    expected_outputs = [run_on_engine(ids) for ids in token_ids]

    output = sampler(prompt_token_ids=token_ids, max_generation_steps=8)

    self.assertEqual(
        output.text,
        [' '.join(str(t) for t in e.token_ids) for e in expected_outputs],
    )
    self.assertEqual(
        [t.tolist() for t in output.tokens],
        [e.token_ids.tolist() for e in expected_outputs],
    )
    self.assertIsNotNone(output.prompt_lengths)
    assert output.prompt_lengths is not None
    self.assertEqual(output.prompt_lengths.tolist(), [3, 2])

  def test_pad_output_right_pads_generated_tokens(self):
    # EOS=6 stops generation early ('1 5' -> [6], '1 2' -> [3, 6]).
    sampler = self.make_sampler(eos_tokens=[6])

    output = sampler(['1 5', '1 2'], max_generation_steps=4, pad_output=True)

    self.assertEqual(
        [t.tolist() for t in output.tokens],
        [[6, 0, 0, 0], [3, 6, 0, 0]],
    )

  def test_return_logits_and_logprobs(self):
    sampler = self.make_sampler(
        eos_tokens=[6], return_logits=True, return_logprobs=True
    )

    unpadded = sampler(
        ['1 5', '1 2'],
        max_generation_steps=4,
        return_logits=True,
        return_logprobs=True,
    )
    self.assertIsNotNone(unpadded.logits)
    self.assertIsNotNone(unpadded.logprobs)
    assert unpadded.logits is not None and unpadded.logprobs is not None
    self.assertEqual(
        [req_logits.shape for req_logits in unpadded.logits],
        [(1, testing_utils.VOCAB_SIZE), (2, testing_utils.VOCAB_SIZE)],
    )
    self.assertEqual([len(lp) for lp in unpadded.logprobs], [1, 2])

    padded = sampler(
        ['1 5', '1 2'],
        max_generation_steps=4,
        pad_output=True,
        echo=True,
        return_logits=True,
        return_logprobs=True,
    )
    self.assertIsNotNone(padded.logits)
    self.assertIsNotNone(padded.logprobs)
    assert padded.logits is not None and padded.logprobs is not None
    # padded_prompt_len is 2, so target_len = 2 + 4 = 6.
    self.assertEqual(
        [req_logits.shape for req_logits in padded.logits],
        [(6, testing_utils.VOCAB_SIZE), (6, testing_utils.VOCAB_SIZE)],
    )
    self.assertEqual([len(lp) for lp in padded.logprobs], [6, 6])

    responses = sampler.generate([
        testing_utils.make_request(
            'req_a',
            [1, 5],
            max_tokens=4,
            return_logits=True,
            return_logprobs=True,
        )
    ])
    self.assertIsNotNone(responses[0].logits)
    self.assertIsNotNone(responses[0].logprobs)
    assert responses[0].logits is not None and responses[0].logprobs is not None
    self.assertEqual(
        responses[0].logits.shape, (1, testing_utils.VOCAB_SIZE)
    )
    self.assertEqual(responses[0].logprobs.shape, (1,))

  def test_returns_the_engine_top_logprobs(self):
    sampler = self.make_sampler(
        eos_tokens=[6], return_logprobs=True, num_top_logprobs=2
    )

    output = sampler(
        ['1 5', '1 2'],
        max_generation_steps=4,
        pad_output=True,
        return_logprobs=True,
    )

    assert output.topk_token_ids is not None
    assert output.topk_logprobs is not None
    self.assertEqual(
        [ids.shape for ids in output.topk_token_ids], [(1, 2), (2, 2)]
    )
    self.assertEqual(
        [logps.shape for logps in output.topk_logprobs], [(1, 2), (2, 2)]
    )
    # The greedy sampled token is the most likely one.
    assert output.logprobs is not None
    for tokens, logprobs, ids, logps in zip(
        output.tokens,
        output.logprobs,
        output.topk_token_ids,
        output.topk_logprobs,
    ):
      num_tokens = ids.shape[0]
      np.testing.assert_array_equal(ids[:, 0], tokens[:num_tokens])
      np.testing.assert_allclose(logps[:, 0], logprobs[:num_tokens], rtol=1e-5)

  def test_generate_returns_the_engine_top_logprobs(self):
    sampler = self.make_sampler(return_logprobs=True, num_top_logprobs=2)

    (response,) = sampler.generate([
        testing_utils.make_request(
            'a', [1, 5], max_tokens=2, return_logprobs=True
        )
    ])

    num_tokens = len(response.token_ids)
    assert response.topk_token_ids is not None
    assert response.topk_logprobs is not None
    assert response.logprobs is not None
    self.assertEqual(response.topk_token_ids.shape, (num_tokens, 2))
    self.assertEqual(response.topk_logprobs.shape, (num_tokens, 2))
    # The greedy sampled token is the most likely one.
    np.testing.assert_array_equal(
        response.topk_token_ids[:, 0], response.token_ids
    )
    np.testing.assert_allclose(
        response.topk_logprobs[:, 0], response.logprobs, rtol=1e-5
    )

  def test_no_num_top_logprobs_returns_no_top_logprobs(self):
    sampler = self.make_sampler(return_logprobs=True)

    output = sampler('1 2', max_generation_steps=2, return_logprobs=True)

    self.assertIsNone(output.topk_token_ids)
    self.assertIsNone(output.topk_logprobs)

  def test_concurrent_calls_all_resolve(self):
    sampler = self.make_sampler()
    prompts = [f'{i + 1} {i + 2}' for i in range(4)]

    with futures.ThreadPoolExecutor(max_workers=4) as pool:
      outputs = list(
          pool.map(lambda p: sampler(p, max_generation_steps=8), prompts)
      )

    for output, prompt in zip(outputs, prompts, strict=True):
      expected = run_on_engine(prompt)
      self.assertEqual(
          output.text, [' '.join(str(t) for t in expected.token_ids)]
      )
      self.assertEqual(output.tokens[0].tolist(), expected.token_ids.tolist())

  def test_mesh_is_the_engine_mesh(self):
    mesh = testing_utils.mesh()

    self.assertEqual(self.make_sampler(mesh=mesh).mesh, mesh)

  def test_update_params_installs_the_new_weights(self):
    sampler = self.make_sampler()
    prompt = ' '.join(str(i) for i in range(1, 10))
    # Fills the prefix cache with KV computed under the old weights.
    sampler(prompt, max_generation_steps=8)

    sampler.update_params(
        nnx.variables(testing_utils.PagedSumTransformer(offset=1.0), nnx.Param)
    )
    output = sampler(prompt, max_generation_steps=8)

    expected = run_on_engine(prompt, offset=1.0)
    self.assertEqual(
        output.text, [' '.join(str(t) for t in expected.token_ids)]
    )
    self.assertEqual(output.tokens[0].tolist(), expected.token_ids.tolist())

  def test_reinitialize_cache_discards_stale_kv_after_in_place_weight_change(
      self,
  ):
    sampler = self.make_sampler()
    prompt = ' '.join(str(i) for i in range(1, 10))
    # Fills the prefix cache with KV computed under the old weights.
    sampler(prompt, max_generation_steps=8)

    sampler.transformer_state['offset'].value = jnp.asarray(1.0)
    sampler.reinitialize_cache()
    output = sampler(prompt, max_generation_steps=8)

    expected = run_on_engine(prompt, offset=1.0)
    self.assertEqual(
        output.text, [' '.join(str(t) for t in expected.token_ids)]
    )
    self.assertEqual(output.tokens[0].tolist(), expected.token_ids.tolist())

  def test_multi_sampling(self):
    sampler = self.make_sampler()
    output = sampler(
        ['1 2 3', '4 5'],
        max_generation_steps=4,
        temperature=1.0,
        multi_sampling=2,
    )

    self.assertLen(output.text, 4)
    self.assertLen(output.tokens, 4)
    self.assertIsNotNone(output.prompt_lengths)
    assert output.prompt_lengths is not None
    self.assertEqual(output.prompt_lengths.tolist(), [3, 3, 2, 2])

  def test_seed_logs_deprecation_warning_and_is_ignored(self):
    sampler = self.make_sampler()
    with self.assertLogs(level='WARNING') as logs:
      output = sampler('1 2 3', max_generation_steps=8, seed=7)

    self.assertTrue(any('deprecated and ignored' in m for m in logs.output))
    self.assertEqual(
        output.tokens[0].tolist(), run_on_engine('1 2 3').token_ids.tolist()
    )

  def test_tokenize_deduplicates_leading_bos_tokens(self):
    tokenizer = tokenizer_adapter.TokenizerAdapter(
        testing_utils.WhitespaceTokenizer()
    )
    tokenizer._tokenizer.bos_id = lambda: 2  # pylint: disable=protected-access
    sampler = self.make_sampler(tokenizer=tokenizer)

    self.assertEqual(sampler.tokenize('2 2 1 3'), [2, 1, 3])
    output = sampler('2 2 1 3', max_generation_steps=2)
    self.assertIsNotNone(output.prompt_lengths)
    assert output.prompt_lengths is not None
    self.assertEqual(output.prompt_lengths.tolist(), [3])
    self.assertEqual(output.padded_prompt_tokens.tolist(), [[0, 2, 1, 3]])

  def test_unseeded_calls_on_the_same_prompt_sample_independently(self):
    sampler = self.make_sampler(
        testing_utils.UniformTransformer(),
        tokenizer=_NoEosTokenizer(),
        max_top_k=-1,
    )

    def sample(_):
      return sampler(
          '1 2 3',
          max_generation_steps=8,
          temperature=0.7,
          top_p=1.0,
      )

    with futures.ThreadPoolExecutor(max_workers=8) as pool:
      outputs = list(pool.map(sample, range(8)))
    completions = {tuple(output.tokens[0].tolist()) for output in outputs}
    self.assertLen(completions, 8)

  def test_a_rejected_request_raises(self):
    sampler = self.make_sampler()

    with self.assertRaisesRegex(ValueError, 'non-empty'):
      sampler('', max_generation_steps=8)
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      sampler([], max_generation_steps=8)
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      sampler(prompt_token_ids=[], max_generation_steps=8)

  def test_exposes_transformer_and_state(self):
    transformer = testing_utils.PagedSumTransformer(offset=2.5)
    sampler = self.make_sampler(transformer)

    np.testing.assert_array_equal(
        nnx.state(sampler.transformer)['offset'].value, 2.5
    )
    np.testing.assert_array_equal(
        sampler.transformer_state['offset'].value, 2.5
    )

  def test_generate_returns_sampling_responses(self):
    sampler = self.make_sampler()
    requests = [
        testing_utils.make_request('a', [1, 2, 3], max_tokens=3),
        testing_utils.make_request('b', [4, 5], max_tokens=2),
    ]

    responses = sampler.generate(requests)

    self.assertEqual([r.request_id for r in responses], ['a', 'b'])
    self.assertEqual(
        responses[0].token_ids.tolist(),
        run_on_engine([1, 2, 3], max_tokens=3).token_ids.tolist(),
    )
    self.assertEqual(
        responses[1].token_ids.tolist(),
        run_on_engine([4, 5], max_tokens=2).token_ids.tolist(),
    )

  def test_sample_returns_single_and_batch_responses(self):
    sampler = self.make_sampler()
    req_a = testing_utils.make_request('a', [1, 2], max_tokens=2)
    req_b = testing_utils.make_request('b', [1, 2], max_tokens=2)
    req_c = testing_utils.make_request('c', [3, 4], max_tokens=2)

    single = asyncio.run(sampler.sample(req_a))
    batch = asyncio.run(sampler.sample([req_b, req_c]))

    self.assertNotIsInstance(single, list)
    self.assertIsInstance(batch, list)
    assert not isinstance(single, list) and isinstance(batch, list)
    self.assertEqual(single.request_id, 'a')
    self.assertEqual([r.request_id for r in batch], ['b', 'c'])
    self.assertEqual(
        single.token_ids.tolist(),
        run_on_engine([1, 2], max_tokens=2).token_ids.tolist(),
    )


  def test_default_max_model_len_uses_rollout_config_sum(self):
    sampler = self.make_sampler(
        max_model_len=None, max_prompt_length=10, max_tokens_to_generate=6
    )

    output = sampler('1 2 3 4 5', max_generation_steps=11)

    self.assertEqual(
        output.tokens[0].tolist(),
        run_on_engine('1 2 3 4 5', max_tokens=11).token_ids.tolist(),
    )
    # Prompt + generation exceeding max_prompt_length + max_tokens_to_generate
    # (16) is rejected by the engine.
    with self.assertRaisesRegex(ValueError, 'max_model_len=16'):
      sampler('1 2 3 4 5', max_generation_steps=12)

  def test_stops_on_tokenizer_eos_id_alone_and_with_config_eos_tokens(self):
    # Prompt '1' generates [1], which matches WhitespaceTokenizer().eos_id().
    sampler_default_eos = self.make_sampler()
    output_default = sampler_default_eos('1', max_generation_steps=4)
    self.assertEqual(output_default.tokens[0].tolist(), [1])

    # Combined with rollout_config.eos_tokens=[6]: '1' stops on [1] and '1 5'
    # stops on [6].
    sampler_merged_eos = self.make_sampler(eos_tokens=[6])
    output_merged = sampler_merged_eos(['1', '1 5'], max_generation_steps=4)
    self.assertEqual([t.tolist() for t in output_merged.tokens], [[1], [6]])


class OfflineSamplerTest(_SamplerTests):

  server_mode = False

  def test_is_server_mode_and_timeout_rejected(self):
    sampler = self.make_sampler()
    self.assertFalse(sampler.is_server_mode)
    with self.assertRaisesRegex(ValueError, 'server mode'):
      sampler('1 2', max_generation_steps=4, timeout=1.0)
    with self.assertRaisesRegex(ValueError, 'server mode'):
      sampler.generate([testing_utils.make_request('0', [1, 2])], timeout=1.0)

  def test_failed_batch_request_aborts_earlier_requests_in_batch(self):
    sampler = self.make_sampler()

    with self.assertRaisesRegex(ValueError, 'empty'):
      sampler(['1 2', ''], max_generation_steps=8)

    output = sampler('1 2', max_generation_steps=8)
    self.assertEqual(
        output.tokens[0].tolist(), run_on_engine('1 2').token_ids.tolist()
    )


class ServerModeSamplerTest(_SamplerTests):

  server_mode = True

  def test_submission_timeout_flushes_partial_batch_in_server_mode(self):
    sampler = self.make_sampler(
        server_submission_threshold=4,
        server_submission_timeout_s=0.05,
    )
    self.assertIsNotNone(sampler._driver)
    assert sampler._driver is not None
    self.assertEqual(sampler._driver._submission_threshold, 4)  # pylint: disable=protected-access
    self.assertEqual(sampler._driver._submission_timeout_s, 0.05)  # pylint: disable=protected-access

    output = sampler('1 2 3', max_generation_steps=4)

    self.assertEqual(
        output.tokens[0].tolist(),
        run_on_engine('1 2 3', max_tokens=4).token_ids.tolist(),
    )

  def test_cancelling_sample_withdraws_requests_from_driver(self):
    sampler = self.make_sampler(server_submission_threshold=2)
    req = testing_utils.make_request('cancelled_req', [1, 2])
    self.assertIsNotNone(sampler._driver)
    assert sampler._driver is not None
    cancel_spy = self.enterContext(
        mock.patch.object(
            sampler._driver, 'cancel', wraps=sampler._driver.cancel
        )
    )

    async def run_and_cancel():
      task = asyncio.create_task(sampler.sample(req))
      await asyncio.sleep(0)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(run_and_cancel())

    cancel_spy.assert_called_once_with('cancelled_req')

  def test_stop_shuts_down_driver_and_rejects_subsequent_calls(self):
    sampler = self.make_sampler()
    self.assertIsNotNone(sampler._driver)
    assert sampler._driver is not None
    self.assertTrue(sampler._driver.is_running)

    sampler.stop()

    self.assertFalse(sampler._driver.is_running)
    with self.assertRaisesRegex(RuntimeError, 'not running'):
      sampler('1 2', max_generation_steps=8)
    with self.assertRaisesRegex(RuntimeError, 'not running'):
      asyncio.run(
          sampler.sample(testing_utils.make_request('after_stop', [1, 2]))
      )

  def test_delete_cache_delivers_in_flight_finished_request_to_sampler(self):
    sampler = self.make_sampler()
    assert sampler._driver is not None
    driver = sampler._driver

    first_step_done, resume_loop = self.enterContext(
        testing_utils.gate_driver_after_step(driver)
    )

    req_short = testing_utils.make_request('short', [1, 2, 3], max_tokens=2)
    req_long = testing_utils.make_request('long', [4, 5, 6], max_tokens=4)

    with futures.ThreadPoolExecutor(max_workers=1) as pool:
      gen_future = pool.submit(sampler.generate, [req_short, req_long])
      self.assertTrue(first_step_done.wait(timeout=60.0))
      sampler.delete_cache()
      sampler.reinitialize_cache()
      resume_loop.set()
      responses = gen_future.result(timeout=60.0)

    self.assertEqual([r.request_id for r in responses], ['short', 'long'])
    self.assertEqual(
        responses[0].token_ids.tolist(),
        run_on_engine([1, 2, 3], max_tokens=2).token_ids.tolist(),
    )
    self.assertEqual(
        responses[1].token_ids.tolist(),
        run_on_engine([4, 5, 6], max_tokens=4).token_ids.tolist(),
    )

  def test_is_server_mode_is_true(self):
    sampler = self.make_sampler()
    self.assertTrue(sampler.is_server_mode)

  def test_timeout_cancels_requests_and_allows_delete_cache(self):
    sampler = self.make_sampler()
    assert sampler._driver is not None
    driver = sampler._driver

    # Warm up JIT so step 1 completes reliably before the timeout below.
    sampler('1 2', max_generation_steps=2)

    first_step_done, resume_loop = self.enterContext(
        testing_utils.gate_driver_after_step(driver)
    )
    cancel_spy = self.enterContext(
        mock.patch.object(driver, 'cancel', wraps=driver.cancel)
    )

    # Multi-prompt in-flight call times out after step 1; both requests are
    # cancelled in the driver so delete_cache() can run without crashing.
    with self.assertRaises(TimeoutError):
      sampler(['1 2 3', '4 5 6'], max_generation_steps=6, timeout=2.0)

    self.assertTrue(first_step_done.is_set())
    self.assertEqual(cancel_spy.call_count, 2)
    self.assertFalse(sampler._engine.has_unfinished_requests())  # pylint: disable=protected-access

    sampler.delete_cache()
    resume_loop.set()
    time.sleep(0.05)
    self.assertTrue(driver.is_running)

    sampler.reinitialize_cache()
    output = sampler('1 2 3', max_generation_steps=4, timeout=5.0)
    self.assertEqual(
        output.tokens[0].tolist(),
        run_on_engine('1 2 3', max_tokens=4).token_ids.tolist(),
    )

    # Queued (pre-engine) requests are also cancelled on generate() timeout.
    queued_sampler = self.make_sampler(server_submission_threshold=4)
    assert queued_sampler._driver is not None
    reqs = [
        testing_utils.make_request('q0', [1, 2]),
        testing_utils.make_request('q1', [3, 4]),
    ]
    with self.assertRaises(TimeoutError):
      queued_sampler.generate(reqs, timeout=0.05)
    self.assertEmpty(queued_sampler._driver._submission_queue)  # pylint: disable=protected-access
    self.assertEmpty(queued_sampler._driver._pending)  # pylint: disable=protected-access

  def test_timeout_validation_and_edge_cases(self):
    sampler = self.make_sampler()
    assert sampler._driver is not None
    submit_spy = self.enterContext(
        mock.patch.object(
            sampler._driver,
            'submit_requests',
            wraps=sampler._driver.submit_requests,
        )
    )

    for bad_timeout in (True, False, float('nan')):
      with self.subTest(bad_timeout=bad_timeout):
        with self.assertRaisesRegex(ValueError, 'timeout'):
          sampler('1 2', max_generation_steps=2, timeout=bad_timeout)

    for expired_timeout in (0.0, -1.0):
      with self.subTest(expired_timeout=expired_timeout):
        with self.assertRaises(TimeoutError):
          sampler('1 2', max_generation_steps=2, timeout=expired_timeout)
    submit_spy.assert_not_called()

    output = sampler('1 2', max_generation_steps=2, timeout=float('inf'))
    self.assertEqual(
        output.tokens[0].tolist(),
        run_on_engine('1 2', max_tokens=2).token_ids.tolist(),
    )

  def test_delete_cache_stays_fail_fast_with_uncancelled_request(self):
    sampler = self.make_sampler()
    assert sampler._driver is not None
    driver = sampler._driver

    first_step_done, resume_loop = self.enterContext(
        testing_utils.gate_driver_after_step(driver)
    )

    # Submitting directly without cancelling leaves an active request when
    # KV caches are deleted; the driver must fail fast rather than pausing.
    req = testing_utils.make_request('leaked', [1, 2, 3], max_tokens=6)
    req_future = driver.submit_request(req)
    self.assertTrue(first_step_done.wait(timeout=60.0))
    sampler.delete_cache()
    resume_loop.set()

    with self.assertRaisesRegex(RuntimeError, 'Array has been deleted'):
      req_future.result(timeout=60.0)


# Only its subclasses run.
del _SamplerTests


if __name__ == '__main__':
  absltest.main()
