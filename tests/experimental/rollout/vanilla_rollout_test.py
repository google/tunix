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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.generate import testing_utils
from tunix.experimental.rollout import vanilla_rollout
from tunix.rl.rollout import base_rollout

_EOS = 31
_MAX_MODEL_LEN = 24


class _FakeDevice:

  def __init__(
      self,
      stats: dict[str, int] | None = None,
      *,
      device_kind: str = 'CPU',
      raise_on_stats: bool = False,
  ):
    self._stats = stats
    self.device_kind = device_kind
    self._raise_on_stats = raise_on_stats

  def memory_stats(self) -> dict[str, int] | None:
    if self._raise_on_stats:
      raise jax.errors.JaxRuntimeError('memory_stats not implemented')
    return self._stats


def _rollout_config(**overrides) -> base_rollout.RolloutConfig:
  return base_rollout.RolloutConfig(
      **{
          'max_tokens_to_generate': 8,
          'temperature': 0.0,
          'max_prompt_length': 8,
          'eos_tokens': [_EOS],
          'rollout_vanilla_v2_hbm_utilization': 0.5,
          'rollout_vanilla_v2_kv_cache_page_size': testing_utils.PAGE_SIZE,
          'rollout_vanilla_v2_max_num_seqs': 4,
          'rollout_vanilla_v2_max_num_batched_tokens': 32,
          'rollout_vanilla_v2_chunked_prefill_length': 32,
          **overrides,
      }
  )


def _expected_tokens(prompt: list[int], offset: float = 0.0) -> list[int]:
  """Returns the tokens a fresh engine generates for `prompt`."""
  engine = testing_utils.make_engine(
      testing_utils.PagedSumTransformer(offset=offset),
      max_model_len=_MAX_MODEL_LEN,
      eos_token_ids=frozenset([_EOS]),
  )
  engine.add_request(testing_utils.make_request('0', prompt))
  outputs = []
  while engine.has_unfinished_requests():
    outputs.extend(engine.step())
  return outputs[0].token_ids.tolist()


class VanillaRolloutTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    fake_device = _FakeDevice(
        {
            'bytes_limit': 200 * testing_utils.BYTES_PER_PAGE,
            'bytes_in_use': 36 * testing_utils.BYTES_PER_PAGE,
        }
    )
    self._local_devices_mock = self.enterContext(
        mock.patch.object(
            jax.sharding.Mesh,
            'local_devices',
            new_callable=mock.PropertyMock,
            return_value=[fake_device],
        )
    )

  def make_rollout(
      self,
      server_mode: bool,
      transformer: nnx.Module | None = None,
      **overrides,
  ):
    rollout = vanilla_rollout.VanillaRollout(
        transformer
        if transformer is not None
        else testing_utils.PagedSumTransformer(),
        testing_utils.WhitespaceTokenizer(),
        rollout_config=_rollout_config(
            rollout_vanilla_v2_server_mode=server_mode, **overrides
        ),
        mesh=testing_utils.mesh(),
        max_model_len=_MAX_MODEL_LEN,
    )
    self.addCleanup(rollout.close)
    return rollout

  @parameterized.parameters(False, True)
  def test_generate_from_text(self, server_mode):
    rollout = self.make_rollout(server_mode)

    output = rollout.generate(['1 2 3', '5'], _rollout_config())

    self.assertEqual(
        [tokens.tolist() for tokens in output.tokens],
        [_expected_tokens([1, 2, 3]), _expected_tokens([5])],
    )
    self.assertEqual(
        output.text,
        [' '.join(map(str, tokens)) for tokens in output.tokens],
    )
    np.testing.assert_array_equal(
        output.left_padded_prompt_tokens,
        [[0, 0, 0, 0, 0, 1, 2, 3], [0, 0, 0, 0, 0, 0, 0, 5]],
    )
    np.testing.assert_array_equal(output.prompt_lengths, [3, 1])
    self.assertIsNone(output.logprobs)

  @parameterized.parameters(False, True)
  def test_generate_returns_logprobs_when_asked(self, server_mode):
    rollout = self.make_rollout(server_mode, return_logprobs=True)

    output = rollout.generate(['1 2 3'], _rollout_config(return_logprobs=True))

    self.assertIsNotNone(output.logprobs)
    self.assertEqual(output.logprobs[0].shape, output.tokens[0].shape)

  @parameterized.parameters(False, True)
  def test_generate_returns_the_engine_top_logprobs(self, server_mode):
    rollout = self.make_rollout(
        server_mode, return_logprobs=True, rollout_vanilla_v2_num_top_logprobs=4
    )

    output = rollout.generate(['1 2 3'], _rollout_config(return_logprobs=True))

    assert output.topk_token_ids is not None
    assert output.topk_logprobs is not None
    num_tokens = output.tokens[0].shape[0]
    self.assertEqual(output.topk_token_ids[0].shape, (num_tokens, 4))
    self.assertEqual(output.topk_logprobs[0].shape, (num_tokens, 4))
    # The greedy sampled token is the most likely one.
    np.testing.assert_array_equal(
        output.topk_token_ids[0][:, 0], output.tokens[0]
    )
    np.testing.assert_allclose(
        output.topk_logprobs[0][:, 0], output.logprobs[0], rtol=1e-5
    )

  @parameterized.parameters(False, True)
  def test_generate_returns_logits_when_asked(self, server_mode):
    rollout = self.make_rollout(server_mode, return_logits=True)

    output = rollout.generate(['1 2 3'], _rollout_config(return_logits=True))

    self.assertIsNotNone(output.logits)
    self.assertEqual(
        output.logits[0].shape,
        (output.tokens[0].shape[0], testing_utils.VOCAB_SIZE),
    )

  @parameterized.parameters(False, True)
  def test_update_params_changes_the_model(self, server_mode):
    rollout = self.make_rollout(server_mode)

    rollout.update_params(nnx.variables(testing_utils.PagedSumTransformer(offset=1.0), nnx.Param))
    output = rollout.generate(['1 2 3'], _rollout_config())

    self.assertEqual(
        output.tokens[0].tolist(), _expected_tokens([1, 2, 3], offset=1.0)
    )
    self.assertEqual(rollout.model().offset.value, jnp.float32(1.0))

  @parameterized.parameters(False, True)
  def test_reinitialize_cache_discards_stale_kv_after_in_place_weight_change(
      self, server_mode
  ):
    rollout = self.make_rollout(server_mode)
    prompt = [' '.join(str(i) for i in range(1, 10))]
    rollout.generate(prompt, _rollout_config())

    rollout._sampler.transformer_state['offset'].value = jnp.asarray(1.0)
    rollout.reinitialize_cache()
    output = rollout.generate(prompt, _rollout_config())

    self.assertEqual(
        output.tokens[0].tolist(),
        _expected_tokens(list(range(1, 10)), offset=1.0),
    )

  @parameterized.parameters(0.0, -0.1, 1.5)
  def test_invalid_rollout_hbm_utilization_raises(self, hbm_utilization):
    with self.assertRaisesRegex(
        ValueError, 'rollout_vanilla_v2_hbm_utilization'
    ):
      self.make_rollout(
          False, rollout_vanilla_v2_hbm_utilization=hbm_utilization
      )

  @parameterized.parameters(False, True)
  def test_combines_tokenizer_eos_and_configured_eos_tokens(self, server_mode):
    unbounded = _expected_tokens([1, 2, 3])
    custom_eos = unbounded[1]
    rollout = self.make_rollout(server_mode, eos_tokens=[custom_eos])

    output = rollout.generate(['1 2 3'], _rollout_config(eos_tokens=[custom_eos]))

    self.assertEqual(output.tokens[0].tolist(), unbounded[:2])

  def test_forwards_route_key_to_the_sampler(self):
    rollout = self.make_rollout(False)
    sampler = self.enterContext(
        mock.patch.object(rollout, '_sampler', wraps=rollout._sampler)
    )

    rollout.generate(['1 2 3'], _rollout_config(), route_key='g3_p5')
    rollout.generate(['1 2 3'], _rollout_config())

    self.assertEqual(
        [call.kwargs['route_key'] for call in sampler.call_args_list],
        ['g3_p5', None],
    )

  def test_seed_seeds_the_engine(self):
    rollout = self.make_rollout(False, seed=7)

    self.assertEqual(rollout._sampler._engine._model_runner.config.seed, 7)

  @parameterized.product(
      server_mode=(False, True), one_call_per_generation=(False, True)
  )
  def test_seeded_group_samples_each_generation_independently(
      self, server_mode, one_call_per_generation
  ):
    # Agentic GRPO makes one call per generation, and GRPO repeats the prompt
    # within one call.
    config = _rollout_config(temperature=0.7, seed=7)
    rollout = self.make_rollout(
        server_mode,
        transformer=testing_utils.UniformTransformer(),
        temperature=0.7,
        seed=7,
    )
    num_generations = 8

    if one_call_per_generation:
      tokens = [
          rollout.generate(['1 2 3'], config).tokens[0]
          for _ in range(num_generations)
      ]
    else:
      tokens = rollout.generate(['1 2 3'] * num_generations, config).tokens

    # Any two samples may still match by chance, since each can stop early on
    # EOS, but a whole group of identical samples cannot.
    self.assertGreater(len({tuple(t.tolist()) for t in tokens}), 1)

  def test_seed_makes_sampling_reproducible(self):
    config = _rollout_config(temperature=0.7, seed=7)

    def sample() -> list[list[int]]:
      rollout = self.make_rollout(
          False,
          transformer=testing_utils.UniformTransformer(),
          temperature=0.7,
          seed=7,
      )
      return [
          rollout.generate(['1 2 3'], config).tokens[0].tolist()
          for _ in range(3)
      ]

    self.assertEqual(sample(), sample())

  def test_release_and_restore_for_training(self):
    rollout = self.make_rollout(False)

    rollout.release_for_training(free_weights=False)
    self.assertFalse(
        rollout._sampler.transformer_state['offset'].value.is_deleted()  # pylint: disable=protected-access
    )

    rollout.restore_after_training()

    output = rollout.generate(['1 2 3'], _rollout_config())
    self.assertEqual(output.tokens[0].tolist(), _expected_tokens([1, 2, 3]))

  def test_get_per_token_logps_forwards_token_mask_when_pad_equals_eos(self):
    class _PositionLogitModel(nnx.Module):

      def __init__(self):
        self.config = testing_utils.PagedSumConfig(dtype=jnp.float32)
        self.scale = nnx.Param(jnp.array(4.0, dtype=jnp.float32))

      def cache_geometries(self):
        return dict(testing_utils.GEOMETRIES)

      @property
      def num_embed(self):
        return 8

      def __call__(self, x, positions=None, cache=None, attention_mask=None):
        del x, attention_mask
        return self.scale[...] * jax.nn.one_hot(positions, 8), cache

    class _PadEqualsEosTokenizer(testing_utils.WhitespaceTokenizer):

      def pad_id(self) -> int:
        return 2

      def eos_id(self) -> int:
        return 2

    class _DistinctPadTokenizer(testing_utils.WhitespaceTokenizer):

      def pad_id(self) -> int:
        return 0

      def eos_id(self) -> int:
        return 2

    rollout_pad2 = vanilla_rollout.VanillaRollout(
        _PositionLogitModel(),
        _PadEqualsEosTokenizer(),
        rollout_config=_rollout_config(rollout_vanilla_v2_server_mode=False),
        mesh=testing_utils.mesh(),
        max_model_len=_MAX_MODEL_LEN,
    )
    self.addCleanup(rollout_pad2.close)
    rollout_pad0 = vanilla_rollout.VanillaRollout(
        _PositionLogitModel(),
        _DistinctPadTokenizer(),
        rollout_config=_rollout_config(rollout_vanilla_v2_server_mode=False),
        mesh=testing_utils.mesh(),
        max_model_len=_MAX_MODEL_LEN,
    )
    self.addCleanup(rollout_pad0.close)

    prompt_pad2 = jnp.array([[2, 3, 2, 4]], dtype=jnp.int32)
    comp_pad2 = jnp.array([[5, 3, 2, 2]], dtype=jnp.int32)
    prompt_pad0 = jnp.array([[0, 3, 2, 4]], dtype=jnp.int32)
    comp_pad0 = jnp.array([[5, 3, 2, 0]], dtype=jnp.int32)
    token_mask = jnp.array([[False, True, True, True, True, True, True, False]])

    logps_with_mask = rollout_pad2.get_per_token_logps(
        prompt_pad2, comp_pad2, token_mask=token_mask
    )
    logps_without_mask = rollout_pad2.get_per_token_logps(
        prompt_pad2, comp_pad2
    )
    logps_ground_truth = rollout_pad0.get_per_token_logps(
        prompt_pad0, comp_pad0
    )
    np.testing.assert_allclose(
        logps_with_mask[:, :3], logps_ground_truth[:, :3], atol=1e-5
    )
    self.assertFalse(
        np.allclose(logps_with_mask[:, :3], logps_without_mask[:, :3])
    )


if __name__ == '__main__':
  absltest.main()
