# Copyright 2025 Google LLC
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

import asyncio
import contextlib
import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from tunix.perf.experimental import constants as perf_constants
from tunix.perf.experimental import tracer as perf_tracer_v2
from tunix.rl.agentic import utils
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.agents import base_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.trajectory import rehydration
from tunix.rl.agentic.trajectory import router_replay_assembler
from tunix.rl.common import packing
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import trajectory_collect_engine
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib

RolloutOutput = base_rollout.RolloutOutput


class TrajectoryCollectEngineTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_agent = mock.create_autospec(
        base_agent.ConversationAgentBase, instance=True
    )
    self.mock_env = mock.create_autospec(
        base_environment.BaseTaskEnv, instance=True
    )

    self.mock_env.max_steps = 10

    self.mock_model_call = mock.Mock()
    self.mock_env.final_reward_fn = mock.Mock(return_value=0.5)
    self.mock_final_reward_fn = self.mock_env.final_reward_fn
    self.mock_tokenizer = mock.Mock()
    self.mock_tokenizer.encode.return_value = [1, 2, 3]
    self.mock_chat_parser = mock.Mock()
    self.mock_chat_parser.update_assistant_end_tokens.side_effect = (
        lambda tokens: (tokens, 0)
    )

    self.trajectory = agent_types.Trajectory()
    self.mock_agent.trajectory = self.trajectory

    self._chat_history = []
    self.mock_agent.chat_completions = self._chat_history

    self.current_step = None

    def _update_from_model(resp):
      self.current_step = agent_types.Step(
          model_response=resp, action=agent_types.Action(action=['action'])
      )
      self.trajectory.steps.append(self.current_step)
      self._chat_history.append({'role': 'assistant', 'content': resp})
      return self.current_step

    def _update_from_env(observation, reward, done, info):
      if self.current_step:
        self.current_step.observation = observation
        self.current_step.reward = reward
        self.current_step.done = done
        self.current_step.info = info
      self._chat_history.append({'role': 'user', 'content': observation})

    def _reset_agent():
      self.trajectory.steps.clear()
      self._chat_history.clear()  # Clear the local list
      self.current_step = None

    self.mock_agent.update_from_model.side_effect = _update_from_model
    self.mock_agent.update_from_env.side_effect = _update_from_env
    self.mock_agent.reset.side_effect = _reset_agent
    self.mock_agent.get_current_step.side_effect = lambda: self.current_step

    # Configure mock env
    self.mock_env.reset.return_value = ('initial_obs', {})
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, False, {}),
        ('obs2', 2.0, True, {}),
    ]
    self.mock_env.task = {'some': 'task'}
    self.mock_env.extra_kwargs = {}
    self.trajectory.task = self.mock_env.task

    responses = [
        ('response1', np.array([201, 202])),
        ('response2', np.array([203, 204])),
        ('response3', np.array([205, 206])),
        ('response4', np.array([207, 208])),
        ('response5', np.array([209, 210])),
    ]
    call_idx = 0

    def _default_model_call(
        chat_completions, env=None, *, prompt_token_ids=None, **kwargs
    ):
      nonlocal call_idx
      del chat_completions, env, kwargs
      text, tokens = responses[call_idx]
      call_idx += 1
      echoed = (
          np.array([101], dtype=np.int32)
          if prompt_token_ids is None
          else np.asarray(prompt_token_ids, dtype=np.int32)
      )
      return RolloutOutput(
          text=[text],
          logits=[jnp.zeros_like(tokens)],
          tokens=[tokens],
          left_padded_prompt_tokens=echoed.reshape(1, -1),
          prompt_lengths=np.array([len(echoed)], dtype=np.int32),
          logprobs=[np.ones_like(tokens)],
      )

    # Configure mock model call
    self.mock_model_call.side_effect = _default_model_call

  async def _run_collect(self, engine, mode='Trajectory'):
    return await engine.collect(mode=mode)

  def test_get_perf_tags(self):
    self.mock_env.extra_kwargs = {
        'group_id': 'test_group',
        'pair_index': 42,
    }
    self.mock_env.task = {
        'policy_version': 'v1.0',
    }
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    tags = engine._get_perf_tags()
    expected_tags = {
        perf_constants.GROUP_ID: 'test_group',
        perf_constants.PAIR_INDEX: 42,
        perf_constants.STEP: 'v1.0',
    }
    self.assertEqual(tags, expected_tags)

  def test_get_perf_tags_missing_attributes(self):
    del self.mock_env.extra_kwargs
    del self.mock_env.task
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    tags = engine._get_perf_tags()
    self.assertEqual(tags, {})

  def test_perf_v2_and_noop_used_by_default(self):
    self.mock_env.max_steps = 1
    self.mock_env.step.return_value = ('obs1', 1.0, True, {})
    self.mock_env.extra_kwargs = {'group_id': 'test_group'}

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    self.assertIsInstance(engine.perf_v2, perf_tracer_v2.NoopTracer)
    with mock.patch.object(engine.perf_v2, 'span', autospec=True) as mock_span:
      mock_span.return_value.__enter__.return_value = (
          perf_tracer_v2.AsyncWaitlist()
      )
      asyncio.run(self._run_collect(engine, mode='Trajectory'))
      mock_span.assert_called_once_with(
          perf_constants.ENVIRONMENT,
          tags={perf_constants.GROUP_ID: 'test_group'},
      )

  def test_collect_trajectory_mode(self):
    self.mock_env.max_steps = 5
    self.mock_env.reward_fn.return_value = 0.5
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        gamma=0.9,
    )
    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.assertLen(result_traj.steps, 2)
    self.assertEqual(self.mock_env.reset.call_count, 1)
    self.assertEqual(self.mock_env.step.call_count, 2)
    self.assertEqual(self.mock_model_call.call_count, 2)
    self.mock_env.final_reward_fn.assert_called_once_with()
    self.mock_env.close.assert_called_once()

    # Check rewards and returns
    # Step 2: reward = 2.0 (from env) + 0.5 (final) = 2.5
    # Step 1: reward = 1.0 (from env)
    self.assertEqual(result_traj.steps[0].reward, 1.0)
    self.assertEqual(result_traj.steps[1].reward, 2.5)

    # Check env_time (mocked thread_time delta)
    self.assertIsInstance(result_traj.env_time, dict)
    self.assertIsInstance(result_traj.env_time['step_latency'], list)
    self.assertGreaterEqual(result_traj.env_time['reset_latency'], 0.0)
    self.assertIsInstance(result_traj.reward_time, dict)
    self.assertGreaterEqual(result_traj.reward_time['reward_latency'], 0.0)

    # Check returns (gamma=0.9)
    # G_2 = 2.5
    # G_1 = 1.0 + 0.9 * 2.5 = 1.0 + 2.25 = 3.25
    self.assertAlmostEqual(result_traj.steps[1].mc_return, 2.5)
    self.assertAlmostEqual(result_traj.steps[0].mc_return, 3.25)
    self.assertAlmostEqual(result_traj.reward, 3.5)  # 1.0 + 2.5

  def test_collect_with_list_logprobs(self):
    # Test that it works with logprobs as a list (which doesn't have .size)
    self.mock_env.max_steps = 1
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, True, {}),
    ]

    def _mock_rollout_output_list_logprobs(text, tokens):
      return RolloutOutput(
          text=[text],
          logits=[jnp.zeros_like(tokens)],
          tokens=[tokens],
          left_padded_prompt_tokens=np.array([1]),
          logprobs=[[0.1] * len(tokens)],  # logprobs as a list
      )

    self.mock_model_call.side_effect = [
        _mock_rollout_output_list_logprobs('resp', np.array([1, 2]))
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    # This should not raise AttributeError: 'list' object has no attribute
    # 'size'
    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    self.assertLen(result_traj.steps, 1)
    self.assertEqual(len(result_traj.steps[0].logprobs), 2)

  def test_collect_with_async_model_call(self):
    """Verifies that TrajectoryCollectEngine supports an async coroutine model_call callback."""
    self.mock_env.max_steps = 1
    self.mock_env.step.side_effect = [
        ('obs_async', 2.0, True, {}),
    ]

    async def _async_model_call(chat_completions, env=None, **kwargs):
      del env, kwargs
      await asyncio.sleep(0.001)
      return RolloutOutput(
          text=['async_resp'],
          logits=[jnp.zeros_like(np.array([10, 20]))],
          tokens=[np.array([10, 20])],
          left_padded_prompt_tokens=np.array([1]),
          logprobs=[[0.5, 0.5]],
      )

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=_async_model_call,
    )
    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    self.assertLen(result_traj.steps, 1)
    self.assertEqual(result_traj.steps[0].reward, 2.5)

  def test_collect_conversation_mode(self):
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        max_response_length=1024,
    )
    conversation = asyncio.run(self._run_collect(engine, mode='Conversation'))

    expected_conversation = [
        {'role': 'user', 'content': 'initial_obs'},
        {'role': 'assistant', 'content': 'response1'},
        {'role': 'user', 'content': 'obs1'},
        {'role': 'assistant', 'content': 'response2'},
        {'role': 'user', 'content': 'obs2'},
    ]
    self.assertEqual(conversation, expected_conversation)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_collect_with_tokenization(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),  # env tokens 1
    ]
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        max_response_length=1024,
    )
    token_data = asyncio.run(self._run_collect(engine, mode='Token'))
    expected_tokens = {
        'conversation_text': [
            {'role': 'user', 'content': 'initial_obs'},
            {'role': 'assistant', 'content': 'response1'},
            {'role': 'user', 'content': 'obs1'},
            {'role': 'assistant', 'content': 'response2'},
            {'role': 'user', 'content': 'obs2'},
        ],
        'prompt_tokens': np.array([101]),
        'prompt_length': 1,
        'conversation_tokens': np.array([201, 202, 301, 302, 203, 204]),
        'conversation_masks': np.array([1, 1, 0, 0, 1, 1]),
        'trajectory_reward': (
            3.5
        ),  # 1.0 + 2.0 + 0.5 (final reward from final_reward_fn)
        'env_time': {
            'reset_latency': 0.0,
            'step_latency': [],
        },
        'reward_time': {
            'reward_latency': 0.0,
        },
        'old_logprobs': np.array([1, 1, 0, 0, 1, 1]),
        'assistant_turn_lengths': [2, 2],
        'policy_versions': None,
        'original_input': {'some': 'task'},
        'group_id': None,
        'status': 'SUCCEEDED',
    }

    for k, v in expected_tokens.items():
      if k in ['env_time', 'reward_time']:
        self.assertIsInstance(token_data[k], dict)
        for sub_k in v:
          val = token_data[k][sub_k]
          if isinstance(val, list):
            self.assertIsInstance(val, list)
          else:
            self.assertGreaterEqual(val, 0.0)
      elif isinstance(v, np.ndarray):
        np.testing.assert_array_equal(token_data[k], v)
      else:
        self.assertEqual(token_data[k], v, msg=f'Failed for key: {k}')

    # Only non-terminal environment observations are tokenized on CPU; the
    # first-turn prompt comes from model_call and turn 1 submits recorded IDs.
    self.assertEqual(mock_convert.call_count, 1)
    self.assertIs(
        mock_convert.call_args.kwargs['parser'], self.mock_chat_parser
    )
    self.assertFalse(mock_convert.call_args.kwargs['contains_first_msg'])
    self.assertTrue(mock_convert.call_args.kwargs['contains_generation_msg'])
    self.assertIsNone(self.mock_model_call.call_args_list[1].args[0])
    np.testing.assert_array_equal(
        self.mock_model_call.call_args_list[1].kwargs['prompt_token_ids'],
        [101, 201, 202, 301, 302],
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_collect_token_mode_empty_steps(self, mock_convert):
    self.mock_env.max_steps = 0  # No steps will be taken
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        max_response_length=1024,
    )
    token_data = asyncio.run(self._run_collect(engine, mode='Token'))
    mock_convert.assert_not_called()
    self.assertEmpty(self.mock_agent.trajectory.steps)
    np.testing.assert_array_equal(
        token_data['conversation_tokens'], np.array([], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        token_data['conversation_masks'], np.array([], dtype=np.int32)
    )
    self.assertIsNone(token_data['old_logprobs'])

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_collect_with_incomplete_tokenizer_config_skips_tokenization(
      self, mock_tokenize
  ):
    # Scenario 1: Tokenizer is missing, but chat parser is present.
    # Tokenization should be skipped as both are required.
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=None,
        chat_parser=self.mock_chat_parser,
    )
    asyncio.run(self._run_collect(engine))
    mock_tokenize.assert_not_called()

    # Reset mocks for the next scenario.
    self.setUp()
    mock_tokenize.reset_mock()

    # Scenario 2: Chat parser is missing, but tokenizer is present.
    # Tokenization should be skipped as both are required.
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=None,
    )
    asyncio.run(self._run_collect(engine))
    mock_tokenize.assert_not_called()

  async def _run_collect_multiple(self, engine_args, pairs):
    results = []
    async for (
        i,
        traj,
    ) in trajectory_collect_engine.TrajectoryCollectEngine.collect_multiple(
        pairs, **engine_args
    ):
      results.append((i, traj))
    return results

  def test_collect_multiple(self):
    # Helper to configure a new mock agent
    def configure_mock_agent(initial_obs):
      agent = mock.create_autospec(
          base_agent.ConversationAgentBase, instance=True
      )
      traj = agent_types.Trajectory()
      agent.trajectory = traj
      agent.chat_completions = []
      current_step = [None]

      def _update_from_model(resp):
        step = agent_types.Step(
            model_response=resp, action=agent_types.Action(action=['action'])
        )
        traj.steps.append(step)
        current_step[0] = step
        agent.chat_completions.append({'role': 'assistant', 'content': resp})
        return step

      def _update_from_env(observation, reward, done, info):
        if current_step[0]:
          current_step[0].observation = observation
          current_step[0].reward = reward
          current_step[0].done = done
          current_step[0].info = info
        agent.chat_completions.append({'role': 'user', 'content': observation})

      agent.update_from_model.side_effect = _update_from_model
      agent.update_from_env.side_effect = _update_from_env
      agent.get_current_step.side_effect = lambda: current_step[0]

      def _reset_agent():
        traj.steps.clear()
        agent.chat_completions.clear()

      agent.reset.side_effect = _reset_agent
      return agent

    agent1 = configure_mock_agent('initial1')
    env1 = mock.create_autospec(base_environment.BaseTaskEnv, instance=True)
    env1.final_reward_fn = mock.Mock(return_value=0.5)
    env1.reset.return_value = ('initial1', {})
    env1.step.return_value = ('obs1', 1.0, True, {})
    env1.task = {}
    env1.extra_kwargs = {}
    env1.max_steps = 5

    agent2 = configure_mock_agent('initial2')
    env2 = mock.create_autospec(base_environment.BaseTaskEnv, instance=True)
    env2.final_reward_fn = mock.Mock(return_value=0.5)
    env2.reset.return_value = ('initial2', {})
    env2.step.side_effect = [
        ('obs2a', 2.0, False, {}),
        ('obs2b', 2.1, True, {}),
    ]
    env2.task = {}
    env2.extra_kwargs = {}
    env2.max_steps = 5

    pairs = [(agent1, env1), (agent2, env2)]
    engine_args = {
        'model_call': self.mock_model_call,
        'mode': 'Conversation',
    }

    results = asyncio.run(self._run_collect_multiple(engine_args, pairs))

    self.assertLen(results, 2)
    results.sort(key=lambda x: x[0])
    # The default mode for collect() is "Conversation", so we check conversation
    # length.
    # Pair 1: reset_obs, model_resp, step_obs -> 3 messages
    self.assertLen(results[0][1], 3)
    # Pair 2: reset_obs, resp1, obs1, resp2, obs2 -> 5 messages
    self.assertLen(results[1][1], 5)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_status_max_context_limit_reached(self, mock_convert):
    # 100 assistant + 100 env = 200 > 150. Should stop after 1 step.
    mock_convert.side_effect = [
        ([1] * 100, [0] * 100),  # env tokens 1
    ]
    # Setup specific for this test
    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['response1'],
            logits=[np.zeros((100,))],
            tokens=[np.array([1] * 100)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.ones((100,))],
        )
    ]
    self.mock_env.max_steps = 5
    self.mock_chat_parser.parse.return_value = 'mock_parsed_text'

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        max_response_length=150,
    )

    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    # Verify status is MAX_CONTEXT_LIMIT_REACHED
    self.assertEqual(
        result_traj.status,
        agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED,
    )
    # 100 step = 100 > 150. Should stop after 1 step.
    self.assertLen(result_traj.steps, 1)

  def _recorded_completion_len(self, traj):
    return sum(
        len(s.assistant_tokens if s.assistant_tokens is not None else [])
        + len(s.env_tokens if s.env_tokens is not None else [])
        for s in traj.steps
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_parser_suffix_counts_toward_response_budget(self, mock_convert):
    # The parser appends one token per assistant turn (like Gemma4's "\n"
    # after the `<turn|>` stop token). The budget must reserve room for it, or
    # a turn that fills the remaining budget overshoots by the suffix length.
    mock_convert.side_effect = [
        ([20, 21], [0, 0]),  # env tokens after turn 1
    ]
    self.mock_chat_parser.update_assistant_end_tokens.side_effect = (
        lambda tokens: (
            np.concatenate([tokens, np.array([90], np.int32)]),
            1,
        )
    )
    requested = []

    def _model_call(
        chat,
        env,
        *,
        max_generation_steps=None,
        prompt_token_ids=None,
        **kwargs,
    ):
      del chat, env, kwargs
      requested.append(max_generation_steps)
      n = 4 if len(requested) == 1 else max_generation_steps
      echoed = (
          np.array([7, 7], dtype=np.int32)
          if prompt_token_ids is None
          else np.asarray(prompt_token_ids, dtype=np.int32)
      )
      return RolloutOutput(
          text=[f'response{len(requested)}'],
          logits=[np.zeros((n,))],
          tokens=[np.arange(1, n + 1, dtype=np.int32)],
          left_padded_prompt_tokens=echoed.reshape(1, -1),
          prompt_lengths=np.array([len(echoed)], dtype=np.int32),
          logprobs=[np.ones((n,))],
      )

    self.mock_model_call.side_effect = _model_call
    self.mock_env.max_steps = 5
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        max_response_length=10,
    )

    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    # Turn 1: 10 - 0 - 1 reserved. Turn 2: 10 - (4 + 1 + 2) - 1 reserved.
    self.assertEqual(requested, [9, 2])
    self.assertEqual(self._recorded_completion_len(result_traj), 10)
    self.assertEqual(
        result_traj.status,
        agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED,
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_env_tokens_overflowing_budget_are_not_recorded(self, mock_convert):
    # 100 assistant tokens fit in 150, but the 100-token observation would
    # not. It is dropped and the trajectory ends within budget.
    mock_convert.side_effect = [
        ([1] * 100, [0] * 100),  # env tokens 1
    ]
    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['response1'],
            logits=[np.zeros((100,))],
            tokens=[np.array([1] * 100)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.ones((100,))],
        )
    ]
    self.mock_env.max_steps = 5
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        max_response_length=150,
    )

    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.assertLen(result_traj.steps, 1)
    self.assertIsNone(result_traj.steps[0].env_tokens)
    self.assertLessEqual(self._recorded_completion_len(result_traj), 150)
    self.assertEqual(
        result_traj.status,
        agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED,
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_env_tokens_leaving_no_room_for_next_turn_suffix_are_not_recorded(
      self, mock_convert
  ):
    # Turn 1 uses 4 sampled + 1 suffix = 5 tokens out of 10. A 4-token
    # observation would bring the total to 9 <= 10, but with 1 token needed
    # for Turn 2's suffix, 0 tokens remain for Turn 2 generation. The
    # observation must be dropped and the trajectory ended immediately.
    mock_convert.side_effect = [
        ([20, 21, 22, 23], [0, 0, 0, 0]),  # 4 env tokens after turn 1
    ]
    self.mock_chat_parser.update_assistant_end_tokens.side_effect = (
        lambda tokens: (
            np.concatenate([tokens, np.array([90], np.int32)]),
            1,
        )
    )
    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['response1'],
            logits=[np.zeros((4,))],
            tokens=[np.array([1, 2, 3, 4], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[7, 7]], dtype=np.int32),
            prompt_lengths=np.array([2], dtype=np.int32),
            logprobs=[np.ones((4,))],
        )
    ]
    self.mock_env.max_steps = 5
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        max_response_length=10,
    )

    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.assertEqual(self.mock_model_call.call_count, 1)
    self.assertLen(result_traj.steps, 1)
    self.assertIsNone(result_traj.steps[0].env_tokens)
    self.assertEqual(self._recorded_completion_len(result_traj), 5)
    self.assertEqual(
        result_traj.status,
        agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED,
    )

  def test_collect_max_steps_reached(self):
    self.mock_env.max_steps = 1
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, True, {}),
    ]
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertLen(result_traj.steps, 1)

  def test_collect_timeout(self):
    self.mock_env.max_steps = 10
    with mock.patch.object(time, 'perf_counter') as mock_perf:
      # Reset: 3 calls
      # Step 1: 3 calls
      # Final reward: 2 calls
      # Close: 2 calls
      mock_perf.side_effect = [
          100.0,
          100.01,
          100.02,  # _reset
          100.025,  # _one_step: first-turn budget check
          100.03,
          100.04,
          100.2,  # _one_step: 100.2 - 100.02 = 0.18 > 0.1
          100.21,
          100.22,
          100.23,  # _append_final_reward
          100.24,
          100.25,  # _close
      ]

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=self.mock_model_call,
          max_response_length=1024,
          timeout=0.1,
      )
      result_traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.assertTrue(result_traj.steps[-1].done)
    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.TIMEOUT)

  def test_model_call_is_bounded_by_episode_timeout(self):
    def sync_call(*args, **kwargs):
      if self.trajectory.steps:  # The second turn hangs.
        time.sleep(1.5)
      return self.mock_model_call(*args, **kwargs)

    async def async_call(*args, **kwargs):
      if self.trajectory.steps:
        await asyncio.sleep(10)
      return self.mock_model_call(*args, **kwargs)

    for model_call in (sync_call, async_call):
      with self.subTest(model_call.__name__):
        self.mock_env.step.side_effect = [('obs1', 1.0, False, {})]
        engine = trajectory_collect_engine.TrajectoryCollectEngine(
            agent=self.mock_agent,
            env=self.mock_env,
            model_call=model_call,
            timeout=0.5,
        )
        result_traj = asyncio.run(self._run_collect(engine))

        self.assertEqual(
            result_traj.status, agent_types.TrajectoryStatus.TIMEOUT
        )
        self.assertLen(result_traj.steps, 1)
        self.assertEqual(result_traj.step_idx, 0)
        # Ended by the model-call deadline, not the post-step check (which
        # would mark the step done).
        self.assertFalse(result_traj.steps[-1].done)

  def test_model_call_timeout_error_is_not_an_episode_timeout(self):
    async def model_call(*args, **kwargs):
      if self.trajectory.steps:
        raise TimeoutError('sampler RPC timed out')
      return self.mock_model_call(*args, **kwargs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=model_call,
        timeout=60.0,
    )
    with self.assertRaisesRegex(TimeoutError, 'sampler RPC timed out'):
      asyncio.run(self._run_collect(engine))

  def test_first_model_call_cut_by_episode_timeout_raises(self):
    async def hanging_first_call(*args, **kwargs):
      await asyncio.sleep(10)
      return self.mock_model_call(*args, **kwargs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=hanging_first_call,
        timeout=0.1,
    )
    started_at = time.perf_counter()
    # An episode that produced nothing raises, like a reset timeout, instead
    # of pinning the rollout forever or returning an empty trajectory.
    with self.assertRaisesRegex(
        asyncio.TimeoutError, 'before the first model turn finished'
    ):
      asyncio.run(self._run_collect(engine))

    self.assertLess(time.perf_counter() - started_at, 5.0)
    self.assertEqual(
        self.trajectory.status, agent_types.TrajectoryStatus.TIMEOUT
    )
    self.assertEmpty(self.trajectory.steps)
    self.assertEqual(self.trajectory.step_idx, -1)
    self.mock_env.step.assert_not_called()
    self.mock_env.final_reward_fn.assert_not_called()
    self.mock_env.close.assert_called_once()

  def test_env_step_outlasting_budget_is_env_timeout(self):
    self.mock_env.step.side_effect = lambda action: time.sleep(0.6)
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        timeout=0.3,
    )
    result_traj = asyncio.run(self._run_collect(engine))

    # env.step started with budget left, so running out is an env hang.
    self.assertEqual(
        result_traj.status, agent_types.TrajectoryStatus.ENV_TIMEOUT
    )
    self.assertTrue(result_traj.steps[-1].done)

  def test_budget_spent_before_first_model_call_raises(self):
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        timeout=60.0,
    )
    reset = engine._reset

    async def reset_then_spend_budget():
      await reset()
      engine._start_ts -= engine.timeout  # Before turn 0's budget check.

    with mock.patch.object(
        engine, '_reset', side_effect=reset_then_spend_budget
    ):
      with self.assertRaisesRegex(
          asyncio.TimeoutError, 'before the first model turn finished'
      ):
        asyncio.run(self._run_collect(engine))

    self.mock_model_call.assert_not_called()
    self.assertEqual(
        self.trajectory.status, agent_types.TrajectoryStatus.TIMEOUT
    )
    self.assertEmpty(self.trajectory.steps)
    self.mock_env.close.assert_called_once()

  def test_spent_budget_skips_next_model_call(self):
    async def instant_call(*args, **kwargs):  # Never yields to the loop.
      return self.mock_model_call(*args, **kwargs)

    self.mock_env.step.side_effect = [('obs1', 1.0, False, {})]
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=instant_call,
        timeout=60.0,
    )
    record_env_step = engine._record_env_step

    def record_then_spend_budget(step):
      record_env_step(step)
      engine._start_ts -= engine.timeout  # After the turn's own budget check.

    with mock.patch.object(
        engine, '_record_env_step', side_effect=record_then_spend_budget
    ):
      result_traj = asyncio.run(self._run_collect(engine))

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.TIMEOUT)
    self.mock_model_call.assert_called_once()
    self.assertLen(result_traj.steps, 1)
    self.assertFalse(result_traj.steps[-1].done)

  def test_pause_during_model_call_extends_episode_deadline(self):
    async def run():
      second_call_started = asyncio.Event()
      release = asyncio.Event()

      async def model_call(*args, **kwargs):
        if self.trajectory.steps:
          second_call_started.set()
          await release.wait()
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.5,
      )
      engine.resume_budget()  # Resuming an unpaused budget is a no-op.
      collect_task = asyncio.create_task(self._run_collect(engine))
      await second_call_started.wait()
      engine.pause_budget()
      await asyncio.sleep(0.5)
      # A repeated pause must not restart the paused interval.
      engine.pause_budget()
      await asyncio.sleep(0.5)  # 1.0 s paused in total: twice the budget.
      engine.resume_budget()
      await asyncio.sleep(0.1)  # The re-armed deadline must not fire.
      release.set()
      return await collect_task

    result_traj = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertLen(result_traj.steps, 2)

  def test_episode_deadline_still_applies_after_resume(self):
    async def run():
      second_call_started = asyncio.Event()

      async def model_call(*args, **kwargs):
        if self.trajectory.steps:
          second_call_started.set()
          await asyncio.sleep(10)
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=1.0,
      )
      collect_task = asyncio.create_task(self._run_collect(engine))
      await second_call_started.wait()
      await asyncio.sleep(0.6)  # Spend most of the budget before pausing.
      engine.pause_budget()
      await asyncio.sleep(0.8)
      self.assertFalse(collect_task.done())
      engine.resume_budget()
      resumed_at = time.perf_counter()
      result = await collect_task
      return result, time.perf_counter() - resumed_at

    result_traj, after_resume_s = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.TIMEOUT)
    self.assertLen(result_traj.steps, 1)
    self.assertFalse(result_traj.steps[-1].done)
    # Only the unspent ~0.4 s of the 1.0 s budget runs after the pause, not a
    # fresh full budget.
    self.assertGreater(after_resume_s, 0.2)
    self.assertLess(after_resume_s, 0.75)

  def test_paused_time_accumulates_across_pauses(self):
    async def run():
      second_call_started = asyncio.Event()

      async def model_call(*args, **kwargs):
        if self.trajectory.steps:
          second_call_started.set()
          await asyncio.sleep(10)
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.5,
      )
      collect_task = asyncio.create_task(self._run_collect(engine))
      await second_call_started.wait()
      for _ in range(2):  # Two weight syncs, 0.8 s paused in total.
        engine.pause_budget()
        await asyncio.sleep(0.4)
        engine.resume_budget()
        await asyncio.sleep(0.02)
      self.assertFalse(collect_task.done())
      resumed_at = time.perf_counter()
      result = await collect_task
      return result, time.perf_counter() - resumed_at

    result_traj, after_resume_s = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.TIMEOUT)
    # Both pauses are excluded, so most of the 0.5 s budget is still left.
    self.assertGreater(after_resume_s, 0.3)

  def test_turn_completing_while_paused_keeps_budget_for_env_step(self):
    async def run():
      second_call_started = asyncio.Event()
      release = asyncio.Event()

      async def model_call(*args, **kwargs):
        if self.trajectory.steps:
          second_call_started.set()
          await release.wait()
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.5,
      )
      collect_task = asyncio.create_task(self._run_collect(engine))
      await second_call_started.wait()
      engine.pause_budget()
      await asyncio.sleep(1.0)
      # As in `RolloutManager.post_weight_sync`, the turn finishes and reaches
      # env.step before the budget is resumed.
      release.set()
      result = await collect_task
      engine.resume_budget()
      return result

    result_traj = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertLen(result_traj.steps, 2)
    self.assertEqual(self.mock_env.step.call_count, 2)

  def test_first_turn_deadline_is_rearmed_after_pause_and_resume(self):
    async def run():
      first_call_started = asyncio.Event()

      async def model_call(*args, **kwargs):
        first_call_started.set()
        await asyncio.sleep(10)
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.3,
      )
      collect_task = asyncio.create_task(self._run_collect(engine))
      await first_call_started.wait()
      engine.pause_budget()
      await asyncio.sleep(0.6)  # Twice the budget, all of it paused.
      self.assertFalse(collect_task.done())
      engine.resume_budget()
      resumed_at = time.perf_counter()
      with self.assertRaises(asyncio.TimeoutError):
        await collect_task
      return time.perf_counter() - resumed_at

    after_resume_s = asyncio.run(run())

    # The paused time is not charged, and the unspent budget still cuts off
    # the hung first turn after resume.
    self.assertEqual(
        self.trajectory.status, agent_types.TrajectoryStatus.TIMEOUT
    )
    self.assertEmpty(self.trajectory.steps)
    self.assertGreater(after_resume_s, 0.15)
    self.assertLess(after_resume_s, 0.6)
    self.mock_env.step.assert_not_called()

  def test_pause_before_episode_start_is_not_counted(self):
    async def run():
      first_call_started = asyncio.Event()
      release = asyncio.Event()

      async def model_call(*args, **kwargs):
        if not self.trajectory.steps:
          first_call_started.set()
          await release.wait()
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.5,
      )
      engine.pause_budget()
      collect_task = asyncio.create_task(self._run_collect(engine))
      await first_call_started.wait()
      await asyncio.sleep(1.0)
      engine.resume_budget()
      release.set()
      return await collect_task

    result_traj = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertLen(result_traj.steps, 2)

  def test_turn_entered_while_paused_waits_for_resume(self):
    async def run():
      loop = asyncio.get_running_loop()
      second_call_started = asyncio.Event()
      release = asyncio.Event()
      engine = None

      def env_step(action):
        del action
        if len(self.trajectory.steps) == 1:
          # Pause lands mid-env.step, so the next turn starts while paused.
          loop.call_soon_threadsafe(engine.pause_budget)
          return ('obs1', 1.0, False, {})
        return ('obs2', 2.0, True, {})

      async def model_call(*args, **kwargs):
        if self.trajectory.steps:
          second_call_started.set()
          await release.wait()
        return self.mock_model_call(*args, **kwargs)

      self.mock_env.step.side_effect = env_step
      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.5,
      )
      collect_task = asyncio.create_task(self._run_collect(engine))
      await second_call_started.wait()
      self.assertIsNotNone(engine._paused_since)
      await asyncio.sleep(1.0)  # Twice the budget, all of it paused.
      self.assertFalse(collect_task.done())
      engine.resume_budget()
      release.set()
      return await collect_task

    result_traj = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertLen(result_traj.steps, 2)

  def test_pause_before_budget_start_is_clipped_to_start(self):
    def slow_reset():
      time.sleep(0.6)  # Paused the whole time, before the budget starts.
      return ('initial_obs', {})

    self.mock_env.reset.side_effect = slow_reset

    async def run():
      first_call_started = asyncio.Event()

      async def model_call(*args, **kwargs):
        if self.trajectory.steps:
          await asyncio.sleep(10)
        else:
          first_call_started.set()
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.5,
      )
      engine.pause_budget()
      collect_task = asyncio.create_task(self._run_collect(engine))
      await first_call_started.wait()
      engine.resume_budget()
      resumed_at = time.perf_counter()
      result = await collect_task
      return result, time.perf_counter() - resumed_at

    result_traj, after_resume_s = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.TIMEOUT)
    # The hanging second turn gets the 0.5 s budget, not 0.5 s plus the 0.6 s
    # paused during env.reset.
    self.assertGreater(after_resume_s, 0.3)
    self.assertLess(after_resume_s, 0.9)

  def test_pause_and_resume_during_reset_do_not_extend_budget(self):
    loop_ref = []
    engine_ref = []

    def slow_reset():
      # A whole weight sync lands during env.reset, before the budget starts.
      loop_ref[0].call_soon_threadsafe(engine_ref[0].pause_budget)
      time.sleep(0.6)
      loop_ref[0].call_soon_threadsafe(engine_ref[0].resume_budget)
      time.sleep(0.05)
      return ('initial_obs', {})

    self.mock_env.reset.side_effect = slow_reset

    async def run():
      first_call_started = asyncio.Event()

      async def model_call(*args, **kwargs):
        if self.trajectory.steps:
          await asyncio.sleep(10)
        else:
          first_call_started.set()
        return self.mock_model_call(*args, **kwargs)

      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=model_call,
          timeout=0.5,
      )
      loop_ref.append(asyncio.get_running_loop())
      engine_ref.append(engine)
      collect_task = asyncio.create_task(self._run_collect(engine))
      await first_call_started.wait()
      started_at = time.perf_counter()
      result = await collect_task
      return result, time.perf_counter() - started_at

    result_traj, after_start_s = asyncio.run(run())

    self.assertEqual(result_traj.status, agent_types.TrajectoryStatus.TIMEOUT)
    # The pre-start pause is not credited to the budget: ~0.5 s, not ~1.1 s.
    self.assertGreater(after_start_s, 0.3)
    self.assertLess(after_start_s, 0.9)

  def test_reset_timeout_raises(self):
    self.mock_env.reset.side_effect = lambda: time.sleep(0.5)
    default_engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    self.assertEqual(default_engine.reset_timeout, 3600.0)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        reset_timeout=0.1,
    )
    with self.assertRaises(asyncio.TimeoutError):
      asyncio.run(self._run_collect(engine))

    self.assertEqual(
        self.trajectory.status, agent_types.TrajectoryStatus.TIMEOUT
    )
    self.mock_model_call.assert_not_called()
    self.mock_env.close.assert_called_once()

  def test_final_reward_timeout_raises(self):
    self.mock_final_reward_fn.side_effect = lambda: time.sleep(0.5)
    default_engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    self.assertEqual(default_engine.final_reward_timeout, 3600.0)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        final_reward_timeout=0.1,
    )
    with self.assertRaises(asyncio.TimeoutError):
      asyncio.run(self._run_collect(engine))

    self.assertEqual(
        self.trajectory.status, agent_types.TrajectoryStatus.TIMEOUT
    )
    self.mock_env.close.assert_called_once()

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_overlong_filter_masks_out_and_skips_reward(self, mock_convert):
    # Setup for MAX_STEPS_REACHED
    self.mock_env.max_steps = 1
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, False, {}),  # Not done, so it hits max_steps
    ]
    mock_convert.side_effect = [
        ([301], [0]),  # env tokens 1
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        overlong_filter=True,
    )

    token_data = asyncio.run(self._run_collect(engine, mode='Token'))

    # Verify status is MAX_STEPS_REACHED
    self.assertEqual(
        token_data['status'],
        agent_types.TrajectoryStatus.MAX_STEPS_REACHED.name,
    )

    # Verify final reward was NOT called and trajectory is marked masked_out
    self.mock_final_reward_fn.assert_not_called()
    self.assertTrue(self.mock_agent.trajectory.masked_out)

    # Verify masks are zeroed out
    # Assistant tokens (201, 202) and Env tokens (301) should have masks
    # [0, 0, 0]
    expected_masks = np.array([0, 0, 0])
    np.testing.assert_array_equal(
        token_data['conversation_masks'], expected_masks
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_overlong_filter_disabled_does_not_mask_out(self, mock_convert):
    # Setup for MAX_STEPS_REACHED but with overlong_filter=False
    self.mock_env.max_steps = 1
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, False, {}),
    ]
    mock_convert.side_effect = [
        ([301], [0]),  # env tokens 1
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        overlong_filter=False,
    )

    token_data = asyncio.run(self._run_collect(engine, mode='Token'))

    # Verify final reward WAS called and trajectory is not masked out
    self.mock_final_reward_fn.assert_called_once()
    self.assertFalse(self.mock_agent.trajectory.masked_out)

    # Verify masks are NOT zeroed out (assistant=1, env=0).
    expected_masks = np.array([1, 1, 0])
    np.testing.assert_array_equal(
        token_data['conversation_masks'], expected_masks
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_overlong_filter_does_not_mask_out_on_success(self, mock_convert):
    # Setup for SUCCEEDED
    self.mock_env.max_steps = 5
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, True, {}),
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        overlong_filter=True,
    )

    token_data = asyncio.run(self._run_collect(engine, mode='Token'))
    mock_convert.assert_not_called()

    # Verify status is SUCCEEDED and trajectory is not masked out
    self.assertEqual(
        token_data['status'], agent_types.TrajectoryStatus.SUCCEEDED.name
    )
    self.assertFalse(self.mock_agent.trajectory.masked_out)

    # Verify masks are NOT zeroed out.
    # Note: Terminal-step env tokens are not appended to the mask.
    # Therefore, we only get the assistant tokens masks (2 tokens, value 1).
    expected_masks = np.array([1, 1])
    np.testing.assert_array_equal(
        token_data['conversation_masks'], expected_masks
    )

  def test_env_time_metrics_close(self):
    self.mock_env.close = mock.Mock()
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    trajectory = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    self.mock_env.close.assert_called_once()
    self.assertIn('reset_latency', trajectory.env_time)
    self.assertIn('step_latency', trajectory.env_time)
    self.assertIsInstance(trajectory.env_time['step_latency'], list)
    self.assertIn('close_latency', trajectory.env_time)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_token_mode_with_routed_experts(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302, 303], [0, 0, 0]),  # env tokens 1
    ]
    num_layers, top_k = 4, 2
    prompt_tokens = np.array([101, 102], dtype=np.int32)
    step1_tokens = np.array([201, 202], dtype=np.int32)
    step2_tokens = np.array([203, 204], dtype=np.int32)
    turn1_prompt_tokens = np.array(
        [101, 102, 201, 202, 301, 302, 303], dtype=np.int32
    )

    # Step 1: prompt (len 2, fill 3) + generation (len 2, fill 5) -> len 4
    step1_routed = np.concatenate(
        [
            np.full((2, num_layers, top_k), 3, dtype=np.int32),
            np.full((2, num_layers, top_k), 5, dtype=np.int32),
        ],
        axis=0,
    )
    # Step 2: env tokens (len 3, fill 6) + generation (len 2, fill 7) -> len 5
    step2_routed = np.concatenate(
        [
            np.full((3, num_layers, top_k), 6, dtype=np.int32),
            np.full((2, num_layers, top_k), 7, dtype=np.int32),
        ],
        axis=0,
    )

    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['resp1'],
            logits=None,
            tokens=[step1_tokens],
            left_padded_prompt_tokens=np.array([prompt_tokens]),
            prompt_lengths=np.array([2], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[step1_routed],
        ),
        RolloutOutput(
            text=['resp2'],
            logits=None,
            tokens=[step2_tokens],
            left_padded_prompt_tokens=np.array([turn1_prompt_tokens]),
            prompt_lengths=np.array([7], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[step2_routed],
        ),
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )

    token_data = asyncio.run(self._run_collect(engine, mode='Token'))

    # Verify routed_experts_prompt_start was passed with cumulative offset on turn 1
    self.assertEqual(len(self.mock_model_call.call_args_list), 2)
    turn0_kwargs = self.mock_model_call.call_args_list[0].kwargs
    self.assertNotIn('routed_experts_prompt_start', turn0_kwargs)
    turn1_kwargs = self.mock_model_call.call_args_list[1].kwargs
    self.assertEqual(turn1_kwargs.get('routed_experts_prompt_start'), 4)

    self.assertIn('routed_experts', token_data)
    routed = token_data['routed_experts']
    self.assertIsNotNone(routed)
    self.assertEqual(routed.dtype, np.int16)

    # 2 prompt + 2 asst1 + 3 env1 + 2 asst2 = 9 tokens total
    prompt_len = len(token_data['prompt_tokens'])
    conv_len = len(token_data['conversation_tokens'])
    self.assertEqual(prompt_len, 2)
    self.assertEqual(conv_len, 7)
    self.assertEqual(routed.shape, (9, num_layers, top_k))

    # Prompt tokens carry value 3
    np.testing.assert_array_equal(routed[:2], 3)
    # Step 1 assistant tokens carry value 5
    np.testing.assert_array_equal(routed[2:4], 5)
    # Step 1 env tokens carry value 6
    np.testing.assert_array_equal(routed[4:7], 6)
    # Step 2 assistant tokens carry value 7
    np.testing.assert_array_equal(routed[7:9], 7)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_steps_mode_with_routed_experts(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302, 303], [0, 0, 0]),  # env tokens 1
    ]
    num_layers, top_k = 4, 2
    prompt_tokens = np.array([101, 102], dtype=np.int32)
    step1_tokens = np.array([201, 202], dtype=np.int32)
    step2_tokens = np.array([203, 204], dtype=np.int32)
    turn1_prompt_tokens = np.array(
        [101, 102, 201, 202, 301, 302, 303], dtype=np.int32
    )

    step1_routed = np.concatenate(
        [
            np.full((2, num_layers, top_k), 3, dtype=np.int32),
            np.full((2, num_layers, top_k), 5, dtype=np.int32),
        ],
        axis=0,
    )
    step2_routed = np.concatenate(
        [
            np.full((3, num_layers, top_k), 6, dtype=np.int32),
            np.full((2, num_layers, top_k), 7, dtype=np.int32),
        ],
        axis=0,
    )

    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['resp1'],
            logits=None,
            tokens=[step1_tokens],
            left_padded_prompt_tokens=np.array([prompt_tokens]),
            prompt_lengths=np.array([2], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[step1_routed],
        ),
        RolloutOutput(
            text=['resp2'],
            logits=None,
            tokens=[step2_tokens],
            left_padded_prompt_tokens=np.array([turn1_prompt_tokens]),
            prompt_lengths=np.array([7], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[step2_routed],
        ),
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )

    steps_data = asyncio.run(self._run_collect(engine, mode='Steps'))
    self.assertEqual(len(steps_data), 2)
    self.assertEqual(steps_data[0]['assistant_routed_experts'].dtype, np.int16)
    self.assertEqual(
        steps_data[0]['assistant_routed_experts'].shape, (2, num_layers, top_k)
    )
    np.testing.assert_array_equal(steps_data[0]['assistant_routed_experts'], 5)
    self.assertEqual(steps_data[0]['env_routed_experts'].dtype, np.int16)
    self.assertEqual(
        steps_data[0]['env_routed_experts'].shape, (3, num_layers, top_k)
    )
    np.testing.assert_array_equal(steps_data[0]['env_routed_experts'], 6)
    self.assertEqual(steps_data[1]['assistant_routed_experts'].dtype, np.int16)
    self.assertEqual(
        steps_data[1]['assistant_routed_experts'].shape, (2, num_layers, top_k)
    )
    np.testing.assert_array_equal(steps_data[1]['assistant_routed_experts'], 7)
    self.assertIsNone(steps_data[1]['env_routed_experts'])

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_token_mode_with_routed_experts_and_end_tokens(self, mock_convert):
    num_layers, top_k = 3, 2
    prompt_tokens = np.array([101], dtype=np.int32)
    step_tokens = np.array([201, 202], dtype=np.int32)
    # Prompt (len 1, fill 3) + generation (len 2, fill 9) -> len 3
    step_routed = np.concatenate(
        [
            np.full((1, num_layers, top_k), 3, dtype=np.int32),
            np.full((2, num_layers, top_k), 9, dtype=np.int32),
        ],
        axis=0,
    )

    # Chat parser appends 1 end token
    self.mock_chat_parser.update_assistant_end_tokens.side_effect = (
        lambda tokens: (np.append(tokens, 999), 1)
    )

    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['resp1'],
            logits=None,
            tokens=[step_tokens],
            left_padded_prompt_tokens=np.array([prompt_tokens]),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[step_routed],
        ),
    ]
    # One step episode
    self.mock_env.step.side_effect = [('obs1', 1.0, True, {})]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )

    token_data = asyncio.run(self._run_collect(engine, mode='Token'))
    mock_convert.assert_not_called()
    routed = token_data['routed_experts']
    self.assertIsNotNone(routed)

    # Prompt (len 1, 3), generated assistant tokens (len 2, 9), appended end token (len 1, -1)
    self.assertEqual(routed.shape, (4, num_layers, top_k))
    np.testing.assert_array_equal(routed[0], 3)
    np.testing.assert_array_equal(routed[1:3], 9)
    np.testing.assert_array_equal(routed[3], agent_types.UNSET_ROUTED_EXPERT)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_token_mode_aligns_topk_with_conversation_tokens(self, mock_convert):
    # The parser appends end token 999 to every assistant turn.
    self.mock_chat_parser.update_assistant_end_tokens.side_effect = (
        lambda tokens: (np.append(tokens, 999), 1)
    )

    def _output(prompt, tokens, topk_ids, topk_logprobs='auto'):
      if topk_logprobs in ('auto', 'ok') and topk_ids is not None:
        lps = [np.tile(np.float32([-0.1, -2.0]), (len(tokens), 1))]
      elif topk_logprobs is None or topk_ids is None:
        lps = None
      else:
        lps = [np.array(topk_logprobs, np.float32)]
      return RolloutOutput(
          text=['resp'],
          logits=None,
          tokens=[np.array(tokens, dtype=np.int32)],
          left_padded_prompt_tokens=np.array([prompt], dtype=np.int32),
          prompt_lengths=np.array([len(prompt)], dtype=np.int32),
          logprobs=[np.full(len(tokens), -0.1, dtype=np.float32)],
          topk_token_ids=(
              None if topk_ids is None else [np.array(topk_ids, np.int32)]
          ),
          topk_logprobs=lps,
      )

    for bad_second in (
        None,
        ([[203, 7, 8]], 'auto'),  # intra-step ids vs logprobs mismatch
        ([[203, 7, 8]], [[-0.1, -2.0, -3.0]]),  # cross-step k=2 vs k=3 mismatch
        ([[203, 7]], None),  # missing topk_logprobs
        ([[203, 7]], 'ok'),
    ):
      with self.subTest(bad_second=bad_second):
        mock_convert.side_effect = [
            ([301, 302], [0, 0]),  # env tokens after turn 1
        ]
        self.mock_env.step.side_effect = [
            ('obs1', 1.0, False, {}),
            ('obs2', 2.0, True, {}),
        ]
        second_ids, second_lps = (
            (None, None) if bad_second is None else bad_second
        )
        self.mock_model_call.side_effect = [
            _output([101], [201, 202], [[201, 5], [202, 6]]),
            _output(
                [101, 201, 202, 999, 301, 302], [203], second_ids, second_lps
            ),
        ]
        engine = trajectory_collect_engine.TrajectoryCollectEngine(
            agent=self.mock_agent,
            env=self.mock_env,
            model_call=self.mock_model_call,
            tokenizer=self.mock_tokenizer,
            chat_parser=self.mock_chat_parser,
        )
        if second_lps != 'ok':
          with self.assertRaisesRegex(ValueError, 'top-k'):
            asyncio.run(self._run_collect(engine, mode='Token'))
          continue
        token_data = asyncio.run(self._run_collect(engine, mode='Token'))
        np.testing.assert_array_equal(
            token_data['conversation_tokens'],
            [201, 202, 999, 301, 302, 203, 999],
        )
        ids = token_data['old_topk_token_ids']
        logps = token_data['old_topk_logprobs']
        sampled = np.array([1, 1, 0, 0, 0, 1, 0], dtype=bool)
        np.testing.assert_array_equal(
            ids[sampled], [[201, 5], [202, 6], [203, 7]]
        )
        np.testing.assert_allclose(logps[sampled], [[-0.1, -2.0]] * 3)
        np.testing.assert_array_equal(ids[~sampled], 0)
        np.testing.assert_array_equal(logps[~sampled], -np.inf)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_env_routed_experts_length_mismatch_raises_error(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302, 303], [0, 0, 0]),  # env tokens len 3
    ]
    num_layers, top_k = 2, 2
    prompt_tokens = np.array([101, 102], dtype=np.int32)
    step1_tokens = np.array([201], dtype=np.int32)
    step2_tokens = np.array([202], dtype=np.int32)
    turn1_prompt_tokens = np.array(
        [101, 102, 201, 301, 302, 303], dtype=np.int32
    )

    # Step 1: prompt (len 2) + gen (len 1) = len 3
    step1_routed = np.full((3, num_layers, top_k), 1, dtype=np.int32)
    # Step 2: only 2 env tokens instead of 3
    step2_routed = np.full((2, num_layers, top_k), 2, dtype=np.int32)

    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['resp1'],
            logits=None,
            tokens=[step1_tokens],
            left_padded_prompt_tokens=np.array([prompt_tokens]),
            prompt_lengths=np.array([2], dtype=np.int32),
            logprobs=[np.ones(1, dtype=np.float32)],
            routed_experts=[step1_routed],
        ),
        RolloutOutput(
            text=['resp2'],
            logits=None,
            tokens=[step2_tokens],
            left_padded_prompt_tokens=np.array([turn1_prompt_tokens]),
            prompt_lengths=np.array([6], dtype=np.int32),
            logprobs=[np.ones(1, dtype=np.float32)],
            routed_experts=[step2_routed],
        ),
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )

    with self.assertRaisesRegex(
        ValueError, 'Mismatch between captured env_routed_experts length'
    ):
      asyncio.run(self._run_collect(engine, mode='Token'))

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_token_mode_with_vllm_autoregressive_routed_experts(
      self, mock_convert
  ):
    mock_convert.side_effect = [
        ([301, 302, 303], [0, 0, 0]),  # env tokens (len 3)
    ]
    num_layers, top_k = 4, 2
    prompt_tokens = np.array([101, 102], dtype=np.int32)
    step1_tokens = np.array([201, 202], dtype=np.int32)
    step2_tokens = np.array([203, 204], dtype=np.int32)
    turn1_prompt_tokens = np.array(
        [101, 102, 201, 202, 301, 302, 303], dtype=np.int32
    )

    # Turn 0: prompt (len 2, fill 3) + generation (len 2 - 1 = 1, fill 5) -> len 3
    # Token 202 is sampled at end of decode and not routed in turn 0.
    step1_routed = np.concatenate(
        [
            np.full((2, num_layers, top_k), 3, dtype=np.uint8),
            np.full((1, num_layers, top_k), 5, dtype=np.uint8),
        ],
        axis=0,
    )
    # Turn 1: delayed assistant token (len 1, fill 5) + env tokens (len 3, fill 6)
    # + generation (len 2 - 1 = 1, fill 7) -> len 5 total
    step2_routed = np.concatenate(
        [
            np.full((1, num_layers, top_k), 5, dtype=np.uint8),
            np.full((3, num_layers, top_k), 6, dtype=np.uint8),
            np.full((1, num_layers, top_k), 7, dtype=np.uint8),
        ],
        axis=0,
    )

    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=['resp1'],
            logits=None,
            tokens=[step1_tokens],
            left_padded_prompt_tokens=np.array([prompt_tokens]),
            prompt_lengths=np.array([2], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[step1_routed],
        ),
        RolloutOutput(
            text=['resp2'],
            logits=None,
            tokens=[step2_tokens],
            left_padded_prompt_tokens=np.array([turn1_prompt_tokens]),
            prompt_lengths=np.array([7], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[step2_routed],
        ),
    ]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )

    token_data = asyncio.run(self._run_collect(engine, mode='Token'))

    # Verify routed_experts_prompt_start was passed with cumulative offset 3 on turn 1
    self.assertEqual(len(self.mock_model_call.call_args_list), 2)
    turn0_kwargs = self.mock_model_call.call_args_list[0].kwargs
    self.assertNotIn('routed_experts_prompt_start', turn0_kwargs)
    turn1_kwargs = self.mock_model_call.call_args_list[1].kwargs
    self.assertEqual(turn1_kwargs.get('routed_experts_prompt_start'), 3)

    self.assertIn('routed_experts', token_data)
    routed = token_data['routed_experts']
    self.assertIsNotNone(routed)
    self.assertEqual(routed.dtype, np.int16)

    # 2 prompt + 2 asst1 + 3 env1 + 2 asst2 = 9 tokens total
    prompt_len = len(token_data['prompt_tokens'])
    conv_len = len(token_data['conversation_tokens'])
    self.assertEqual(prompt_len, 2)
    self.assertEqual(conv_len, 7)
    self.assertEqual(routed.shape, (9, num_layers, top_k))

    # Prompt tokens carry value 3
    np.testing.assert_array_equal(routed[:2], 3)
    # Step 1 assistant tokens carry value 5 (including stitched token from turn 1 prefill)
    np.testing.assert_array_equal(routed[2:4], 5)
    # Step 1 env tokens carry value 6
    np.testing.assert_array_equal(routed[4:7], 6)
    # Step 2 assistant token 0 carries value 7
    np.testing.assert_array_equal(routed[7], 7)
    # Step 2 terminal token padded with UNSET_ROUTED_EXPERT
    np.testing.assert_array_equal(routed[8], agent_types.UNSET_ROUTED_EXPERT)

  def _two_turn_routed_outputs(self, second_routed=True):
    """Model outputs for a 2-turn routed episode (prompt 2, env 3 tokens)."""
    shape = (4, 2)
    turn0 = np.concatenate([np.full((2,) + shape, 3), np.full((1,) + shape, 5)])
    turn1 = np.concatenate([
        np.full((1,) + shape, 5),
        np.full((3,) + shape, 6),
        np.full((1,) + shape, 7),
    ])
    prompts = (
        np.array([[101, 102]], dtype=np.int32),
        np.array([[101, 102, 201, 202, 301, 302, 303]], dtype=np.int32),
    )
    outputs = []
    turns = (
        ([201, 202], turn0),
        ([203, 204], turn1 if second_routed else None),
    )
    for prompt, (tokens, routed) in zip(prompts, turns):
      outputs.append(
          RolloutOutput(
              text=['resp'],
              logits=None,
              tokens=[np.array(tokens, dtype=np.int32)],
              left_padded_prompt_tokens=prompt,
              prompt_lengths=np.array([prompt.shape[1]], dtype=np.int32),
              logprobs=[np.ones(2, dtype=np.float32)],
              routed_experts=None if routed is None else [routed],
          )
      )
    return outputs, turn0, turn1

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_skips_prefill_routed_experts_by_default(
      self, mock_convert
  ):
    with self.assertRaisesRegex(
        ValueError, 'store_routed_experts must be a bool'
    ):
      trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=self.mock_model_call,
          store_routed_experts='yes',  # pyrefly: ignore[bad-argument-type]
      )
    mock_convert.side_effect = [
        ([301, 302, 303], [0, 0, 0]),  # env tokens (len 3)
    ]
    outputs, _, _ = self._two_turn_routed_outputs()
    self.mock_model_call.side_effect = outputs
    store = in_memory_store.InMemoryTrajectoryStore()
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=converter_lib.create_trajectory_metadata(
            traj_id='traj_default_no_routed'
        ),
    )
    traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    # In-memory trajectory still carries routed_experts for training replay.
    self.assertIsNotNone(traj.prompt_routed_experts)
    self.assertIsNotNone(traj.steps[0].assistant_routed_experts)
    self.assertIsNotNone(traj.steps[0].env_routed_experts)

    # Store omits prefill_routed_experts when store_routed_experts is False.
    stored = store.get_trajectories(['traj_default_no_routed'])[
        'traj_default_no_routed'
    ]
    agent_0, agent_1 = stored.steps[1], stored.steps[3]
    self.assertIsNone(agent_0.prefill_routed_experts)
    self.assertIsNone(agent_0.prefill_start)
    self.assertIsNone(agent_0.prefill_num_context)
    self.assertIsNone(agent_1.prefill_routed_experts)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_persists_raw_prefill_routed_experts(
      self, mock_convert
  ):
    mock_convert.side_effect = [
        ([301, 302, 303], [0, 0, 0]),  # env tokens (len 3)
    ]
    outputs, turn0, turn1 = self._two_turn_routed_outputs()
    self.mock_model_call.side_effect = outputs
    store = in_memory_store.InMemoryTrajectoryStore()
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=converter_lib.create_trajectory_metadata(
            traj_id='traj_routed'
        ),
        store_routed_experts=True,
    )
    with mock.patch.object(
        store, 'add_step', wraps=store.add_step
    ) as mock_add_step:
      traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    # Append-only: each agent step (odd step_id) is written exactly once.
    agent_step_ids = [
        c.args[0].step_id
        for c in mock_add_step.call_args_list
        if c.args[0].step_id % 2 == 1
    ]
    self.assertEqual(agent_step_ids, [1, 3])

    stored = store.get_trajectories(['traj_routed'])['traj_routed']
    agent_0, agent_1 = stored.steps[1], stored.steps[3]
    np.testing.assert_array_equal(agent_0.prefill_routed_experts, turn0)
    self.assertEqual(
        (agent_0.prefill_start, agent_0.prefill_num_context), (0, 2)
    )
    np.testing.assert_array_equal(agent_1.prefill_routed_experts, turn1)
    # Turn 1 context: 1 delayed assistant token + 3 env tokens.
    self.assertEqual(
        (agent_1.prefill_start, agent_1.prefill_num_context), (3, 4)
    )

    restored = converter_lib.to_tunix_trajectory(stored)
    np.testing.assert_array_equal(
        traj.to_dict()['prompt_routed_experts'], traj.prompt_routed_experts
    )
    np.testing.assert_array_equal(
        restored.prompt_routed_experts, traj.prompt_routed_experts
    )
    np.testing.assert_array_equal(
        restored.steps[0].assistant_routed_experts,
        traj.steps[0].assistant_routed_experts,
    )
    np.testing.assert_array_equal(
        restored.steps[0].env_routed_experts,
        traj.steps[0].env_routed_experts,
    )
    # In memory, the terminal token is padded; the store leaves it unrouted.
    np.testing.assert_array_equal(
        restored.steps[1].assistant_routed_experts,
        traj.steps[1].assistant_routed_experts[:-1],
    )

  def _make_routed_model_call(self, init_prompt_ids, turns):
    call_idx = 0

    def _model_call(
        chat_completions, env=None, *, prompt_token_ids=None, **kwargs
    ):
      nonlocal call_idx
      del chat_completions, env, kwargs
      tokens, routed = turns[call_idx]
      idx = call_idx
      call_idx += 1
      echoed = (
          np.asarray(init_prompt_ids, dtype=np.int32)
          if prompt_token_ids is None
          else np.asarray(prompt_token_ids, dtype=np.int32)
      )
      tok_arr = np.asarray(tokens, dtype=np.int32)
      return RolloutOutput(
          text=[f'r{idx}'],
          logits=None,
          tokens=[tok_arr],
          left_padded_prompt_tokens=echoed.reshape(1, -1),
          prompt_lengths=np.array([len(echoed)], dtype=np.int32),
          logprobs=[np.ones(len(tok_arr), dtype=np.float32)],
          routed_experts=None if routed is None else [routed],
      )

    return _model_call

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_persists_encoded_prefill_routed_experts(
      self, mock_convert
  ):
    shape = (2, 4)
    turn0 = np.concatenate([
        np.full((2,) + shape, 3, dtype=np.int16),
        np.full((1,) + shape, 5, dtype=np.int16),
    ])
    turn1 = np.concatenate([
        np.full((1,) + shape, 5, dtype=np.int16),
        np.full((3,) + shape, 6, dtype=np.int16),
        np.full((1,) + shape, 7, dtype=np.int16),
    ])

    turn1_high = turn1.copy()
    turn1_high[-1, -1, -1] = 255
    for (
        num_experts,
        turn1_arr,
        expected_turn0_shape,
        expected_turn1_shape,
    ) in (
        (255, turn1, (3, 2, 4), (5, 2, 4)),
        (256, turn1, (3, 2, 1, 5), (5, 2, 1, 5)),
        (None, turn1_high, (3, 2, 4), (5, 2, 1, 5)),
    ):
      with self.subTest(num_experts=num_experts):
        expected_full = np.concatenate(
            [
                turn0,
                turn1_arr,
                np.full(
                    (1, 2, 4), agent_types.UNSET_ROUTED_EXPERT, dtype=np.int16
                ),
            ],
            axis=0,
        )
        self.setUp()
        mock_convert.side_effect = [
            ([301, 302, 303], [0, 0, 0]),
        ]
        self.mock_model_call.side_effect = self._make_routed_model_call(
            [101, 102],
            [([201, 202], turn0), ([203, 204], turn1_arr)],
        )
        store = in_memory_store.InMemoryTrajectoryStore()
        traj_id = f'traj_encoded_{num_experts}'
        engine = trajectory_collect_engine.TrajectoryCollectEngine(
            agent=self.mock_agent,
            env=self.mock_env,
            model_call=self.mock_model_call,
            tokenizer=self.mock_tokenizer,
            chat_parser=self.mock_chat_parser,
            trajectory_store=store,
            metadata=converter_lib.create_trajectory_metadata(traj_id=traj_id),
            store_routed_experts=True,
            routed_experts_encode_mode='auto',
            routed_experts_num_experts=num_experts,
        )
        token_result = asyncio.run(self._run_collect(engine, mode='Token'))
        self.assertEqual(token_result['routed_experts'].dtype, np.uint8)
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                token_result['routed_experts'], batched=False
            ),
            expected_full,
        )

        stored = store.get_trajectories([traj_id])[traj_id]
        agent_0, agent_1 = stored.steps[1], stored.steps[3]
        self.assertEqual(agent_0.prefill_routed_experts.dtype, np.uint8)
        self.assertEqual(
            agent_0.prefill_routed_experts.shape, expected_turn0_shape
        )
        self.assertEqual(agent_1.prefill_routed_experts.dtype, np.uint8)
        self.assertEqual(
            agent_1.prefill_routed_experts.shape, expected_turn1_shape
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                agent_0.prefill_routed_experts, batched=False
            ),
            turn0,
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                agent_1.prefill_routed_experts, batched=False
            ),
            turn1_arr,
        )

        restored = converter_lib.to_tunix_trajectory(stored.to_json_dict())
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.prompt_routed_experts, batched=False
            ),
            turn0[:2],
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.steps[0].assistant_routed_experts, batched=False
            ),
            np.concatenate([turn0[2:], turn1_arr[:1]], axis=0),
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.steps[0].env_routed_experts, batched=False
            ),
            turn1_arr[1:4],
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.steps[1].assistant_routed_experts, batched=False
            ),
            turn1_arr[4:],
        )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_raw_uint8_model_output_with_expert_zero_is_shifted_before_encoding(
      self, mock_convert
  ):
    raw_u8 = np.array(
        [
            [[0, 5, 12, 127], [1, 0, 64, 3]],
            [[2, 3, 4, 0], [0, 8, 9, 10]],
            [[7, 0, 1, 2], [3, 4, 5, 0]],
        ],
        dtype=np.uint8,
    )
    expected_i16 = raw_u8.astype(np.int16)
    expected_full = np.concatenate(
        [
            expected_i16,
            np.full((1, 2, 4), agent_types.UNSET_ROUTED_EXPERT, dtype=np.int16),
        ],
        axis=0,
    )
    for mode, num_experts, expected_dtype, expected_shape in (
        ('auto', None, np.uint8, (3, 2, 4)),
        ('auto', 128, np.uint8, (3, 2, 4)),
        ('auto', 256, np.uint8, (3, 2, 1, 5)),
        ('int16', 128, np.int16, (3, 2, 4)),
    ):
      with self.subTest(mode=mode, num_experts=num_experts):
        self.setUp()
        self.mock_env.max_steps = 1
        self.mock_env.step.side_effect = [('obs', 1.0, True, {})]
        mock_convert.side_effect = []
        self.mock_model_call.side_effect = self._make_routed_model_call(
            [101, 102], [([201, 202], raw_u8)]
        )
        store = in_memory_store.InMemoryTrajectoryStore()
        traj_id = f'traj_raw_u8_{mode}_{num_experts}'
        engine = trajectory_collect_engine.TrajectoryCollectEngine(
            agent=self.mock_agent,
            env=self.mock_env,
            model_call=self.mock_model_call,
            tokenizer=self.mock_tokenizer,
            chat_parser=self.mock_chat_parser,
            trajectory_store=store,
            metadata=converter_lib.create_trajectory_metadata(traj_id=traj_id),
            store_routed_experts=True,
            routed_experts_encode_mode=mode,
            routed_experts_num_experts=num_experts,
        )
        token_result = asyncio.run(self._run_collect(engine, mode='Token'))
        self.assertEqual(token_result['routed_experts'].dtype, expected_dtype)
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                token_result['routed_experts'], batched=False
            ),
            expected_full,
        )
        stored = store.get_trajectories([traj_id])[traj_id]
        prefill_arr = stored.steps[1].prefill_routed_experts
        self.assertEqual(prefill_arr.dtype, expected_dtype)
        self.assertEqual(prefill_arr.shape, expected_shape)
        np.testing.assert_array_equal(
            packing.decode_routed_experts(prefill_arr, batched=False),
            expected_i16,
        )
        restored = converter_lib.to_tunix_trajectory(stored.to_json_dict())
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.prompt_routed_experts, batched=False
            ),
            expected_i16[:2],
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.steps[0].assistant_routed_experts, batched=False
            ),
            expected_i16[2:],
        )

  def test_encode_turn_routed_experts_handles_wide_integer_dtypes_and_overflow(
      self,
  ):
    base = np.array([[[0, 5, 255, 511]]], dtype=np.int16)
    for dt in (np.int32, np.int64, np.uint16):
      encoded, ep_enc, _, _ = (
          router_replay_assembler.encode_turn_routed_experts(
              base.astype(dt), 'auto', None, None, None, ()
          )
      )
      self.assertEqual(ep_enc, 'uint10')
      self.assertEqual(encoded.shape, (1, 1, 1, 5))
      np.testing.assert_array_equal(
          packing.decode_routed_experts(encoded, batched=False), base
      )
    base_k10 = np.array(
        [[[0, 5, 128, 255, 300, 400, 450, 500, 510, 511]]], dtype=np.int16
    )
    encoded_k10, _, _, _ = router_replay_assembler.encode_turn_routed_experts(
        base_k10, 'auto', None, None, None, ()
    )
    self.assertEqual(encoded_k10.shape, (1, 1, 1, 13))
    np.testing.assert_array_equal(
        packing.decode_routed_experts(encoded_k10, batched=False), base_k10
    )
    for bad_arr, err_regex in (
        (
            np.array([[[0, 1, 2, 65535]]], dtype=np.uint16),
            'exceed int16 range',
        ),
        (
            np.array([[[0, 1, 2, 40000]]], dtype=np.int32),
            'exceed int16 range',
        ),
        (
            np.array([[[-40000, 1, 2, 3]]], dtype=np.int64),
            'exceed int16 range',
        ),
        (
            np.ones((1, 1, 4), dtype=np.bool_),
            'must have an integer dtype',
        ),
    ):
      with self.assertRaisesRegex(ValueError, err_regex):
        router_replay_assembler.encode_turn_routed_experts(
            bad_arr, 'auto', None, None, None, ()
        )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_int16_tier_validates_bounds_on_subsequent_turns(self, mock_convert):
    shape = (2, 4)
    for mode, num_experts, turn0_val, turn1_bad_val, err_regex in (
        ('int16', 128, 5, 200, 'num_experts'),
        ('auto', 2048, 5, 3000, 'num_experts'),
        ('auto', None, 1500, -7, 'invalid expert ID < -1'),
        ('int16', None, 5, -7, 'invalid expert ID < -1'),
    ):
      self.setUp()
      self.mock_env.step.side_effect = [
          ('obs1', 1.0, False, {}),
          ('obs2', 2.0, True, {}),
      ]
      mock_convert.side_effect = [
          ([301, 302], [0, 0]),
      ]
      turn0 = np.full((3,) + shape, turn0_val, dtype=np.int16)
      turn1 = np.full((4,) + shape, 5, dtype=np.int16)
      turn1[-1, -1, -1] = turn1_bad_val
      self.mock_model_call.side_effect = self._make_routed_model_call(
          [101, 102],
          [([201, 202], turn0), ([203, 204], turn1)],
      )
      engine = trajectory_collect_engine.TrajectoryCollectEngine(
          agent=self.mock_agent,
          env=self.mock_env,
          model_call=self.mock_model_call,
          tokenizer=self.mock_tokenizer,
          chat_parser=self.mock_chat_parser,
          routed_experts_encode_mode=mode,
          routed_experts_num_experts=num_experts,
      )
      with self.assertRaisesRegex(ValueError, err_regex):
        asyncio.run(self._run_collect(engine, mode='Token'))

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_four_turn_auto_tier_promotion_and_downgrade_with_env_tokens(
      self, mock_convert
  ):
    shape = (2, 4)
    turn0 = np.full((3,) + shape, 3, dtype=np.int16)
    turn1 = np.full((4,) + shape, 5, dtype=np.int16)
    turn3 = np.full((4,) + shape, 9, dtype=np.int16)
    for promoted_max, expected_tier, expected_wide_shape, expected_dtype in (
        (255, 'uint10', (4, 2, 1, 5), np.uint8),
        (1024, 'int16', (4, 2, 4), np.int16),
    ):
      with self.subTest(expected_tier=expected_tier):
        turn2 = np.full((4,) + shape, 7, dtype=np.int16)
        turn2[-1, -1, -1] = promoted_max
        expected_full = np.concatenate(
            [
                turn0,
                turn1,
                turn2,
                turn3,
                np.full(
                    (1, 2, 4), agent_types.UNSET_ROUTED_EXPERT, dtype=np.int16
                ),
            ],
            axis=0,
        )
        self.setUp()
        self.mock_env.max_steps = 4
        self.mock_env.step.side_effect = [
            ('obs0', 0.0, False, {}),
            ('obs1', 0.0, False, {}),
            ('obs2', 0.0, False, {}),
            ('obs3', 1.0, True, {}),
        ]
        mock_convert.side_effect = [
            ([301, 302], [0, 0]),
            ([303, 304], [0, 0]),
            ([305, 306], [0, 0]),
        ]
        self.mock_model_call.side_effect = self._make_routed_model_call(
            [101, 102],
            [
                ([201, 202], turn0),
                ([203, 204], turn1),
                ([205, 206], turn2),
                ([207, 208], turn3),
            ],
        )
        store = in_memory_store.InMemoryTrajectoryStore()
        traj_id = f'traj_4turn_{expected_tier}'
        engine = trajectory_collect_engine.TrajectoryCollectEngine(
            agent=self.mock_agent,
            env=self.mock_env,
            model_call=self.mock_model_call,
            tokenizer=self.mock_tokenizer,
            chat_parser=self.mock_chat_parser,
            trajectory_store=store,
            metadata=converter_lib.create_trajectory_metadata(traj_id=traj_id),
            store_routed_experts=True,
            routed_experts_encode_mode='auto',
            routed_experts_num_experts=None,
        )
        token_result = asyncio.run(self._run_collect(engine, mode='Token'))
        self.assertEqual(token_result['routed_experts'].dtype, expected_dtype)
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                token_result['routed_experts'], batched=False
            ),
            expected_full,
        )
        traj = self.mock_agent.trajectory
        for arr in (
            traj.prompt_routed_experts,
            traj.steps[0].assistant_routed_experts,
            traj.steps[0].env_routed_experts,
            traj.steps[1].assistant_routed_experts,
            traj.steps[1].env_routed_experts,
            traj.steps[2].assistant_routed_experts,
            traj.steps[2].env_routed_experts,
            traj.steps[3].assistant_routed_experts,
        ):
          self.assertEqual(
              packing.routed_experts_encoding(arr, batched=False),
              expected_tier,
          )
        stored = store.get_trajectories([traj_id])[traj_id]
        agent_steps = [s for s in stored.steps if s.source.value == 'agent']
        self.assertEqual(
            [
                packing.routed_experts_encoding(
                    s.prefill_routed_experts, batched=False
                )
                for s in agent_steps
            ],
            ['uint8', 'uint8', expected_tier, expected_tier],
        )
        self.assertEqual(
            agent_steps[3].prefill_routed_experts.shape, expected_wide_shape
        )
        restored = converter_lib.to_tunix_trajectory(stored.to_json_dict())
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.prompt_routed_experts, batched=False
            ),
            turn0[:2],
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.steps[0].env_routed_experts, batched=False
            ),
            turn1[1:3],
        )
        np.testing.assert_array_equal(
            packing.decode_routed_experts(
                restored.steps[2].env_routed_experts, batched=False
            ),
            turn3[1:3],
        )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_token_mode_max_steps_reached_pads_terminal_env_routed_experts(
      self, mock_convert
  ):
    self.mock_env.max_steps = 1
    self.mock_env.step.side_effect = [('obs1', 1.0, False, {})]
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),  # env tokens (len 2)
    ]
    outputs, turn0, _ = self._two_turn_routed_outputs()
    self.mock_model_call.side_effect = [outputs[0]]
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )
    token_data = asyncio.run(self._run_collect(engine, mode='Token'))
    self.assertEqual(
        token_data['status'],
        agent_types.TrajectoryStatus.MAX_STEPS_REACHED.name,
    )
    # 2 prompt + 2 assistant (1 routed + 1 padded) + 2 env (padded) = 6 rows.
    self.assertEqual(token_data['routed_experts'].shape, (6, 4, 2))
    np.testing.assert_array_equal(token_data['routed_experts'][:3], turn0)
    np.testing.assert_array_equal(
        token_data['routed_experts'][3:],
        np.full((3, 4, 2), agent_types.UNSET_ROUTED_EXPERT, dtype=np.int16),
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_token_mode_model_call_timeout_pads_terminal_routed_experts(
      self, mock_convert
  ):
    self.mock_env.step.side_effect = [('obs1', 1.0, False, {})]
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),  # env tokens (len 2)
    ]
    outputs, turn0, _ = self._two_turn_routed_outputs()

    async def model_call(*args, **kwargs):
      del args, kwargs
      if self.trajectory.steps:  # The second turn outlasts the budget.
        await asyncio.sleep(10)
      return outputs[0]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        timeout=0.5,
    )
    token_data = asyncio.run(self._run_collect(engine, mode='Token'))
    self.assertEqual(
        token_data['status'], agent_types.TrajectoryStatus.TIMEOUT.name
    )
    # Same layout as an episode cut by max_steps after the first turn.
    self.assertEqual(token_data['routed_experts'].shape, (6, 4, 2))
    np.testing.assert_array_equal(token_data['routed_experts'][:3], turn0)
    np.testing.assert_array_equal(
        token_data['routed_experts'][3:],
        np.full((3, 4, 2), agent_types.UNSET_ROUTED_EXPERT, dtype=np.int16),
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_routed_experts_encode_runs_off_event_loop_thread(self, mock_convert):
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, False, {}),
        ('obs2', 2.0, True, {}),
    ]
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),
    ]
    shape = (2, 4)
    turn0 = np.full((3,) + shape, 5, dtype=np.int16)
    turn1 = np.full((4,) + shape, 6, dtype=np.int16)
    turn1[-1, -1, -1] = 300  # Promotes episode from uint8 -> uint10.
    self.mock_model_call.side_effect = self._make_routed_model_call(
        [101, 102],
        [([201, 202], turn0), ([203, 204], turn1)],
    )
    real_encode = packing.encode_routed_experts
    encode_tids = []

    def spy_encode(routed, **kwargs):
      encode_tids.append(threading.get_ident())
      return real_encode(routed, **kwargs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        routed_experts_encode_mode='auto',
        routed_experts_num_experts=None,
    )

    async def run():
      loop_tid = threading.get_ident()
      res = await self._run_collect(engine, mode='Token')
      return loop_tid, res

    with mock.patch.object(
        packing, 'encode_routed_experts', side_effect=spy_encode
    ):
      loop_tid, res = asyncio.run(run())

    self.assertEqual(res['status'], agent_types.TrajectoryStatus.SUCCEEDED.name)
    self.assertGreaterEqual(len(encode_tids), 2)
    for worker_tid in encode_tids:
      self.assertNotEqual(worker_tid, loop_tid)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_timeout_during_routed_experts_promotion_is_atomic(
      self, mock_convert
  ):
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, False, {}),
        ('obs2', 2.0, True, {}),
    ]
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),
    ]
    shape = (2, 4)
    turn0 = np.full((3,) + shape, 5, dtype=np.int16)
    turn1 = np.full((4,) + shape, 6, dtype=np.int16)
    turn1[-1, -1, -1] = 300  # Triggers uint8 -> uint10 promotion on turn 1.
    sync_caller = self._make_routed_model_call(
        [101, 102],
        [([201, 202], turn0), ([203, 204], turn1)],
    )

    async def model_call(*args, **kwargs):
      return sync_caller(*args, **kwargs)

    real_encode = packing.encode_routed_experts
    promo_count = 0
    worker_mid_promo = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()

    def slow_promo_encode(
        routed, *, mode='auto', num_experts=None, batched=False
    ):
      nonlocal promo_count
      is_widening = (
          routed is not None
          and np.asarray(routed).dtype == np.uint8
          and mode == 'uint10'
      )
      out = real_encode(
          routed, mode=mode, num_experts=num_experts, batched=batched
      )
      if is_widening:
        promo_count += 1
        if promo_count == 1:
          # Prompt slice was widened; pause before step 0 assistant slice is
          # widened so episode timeout fires mid-promotion on the event loop.
          worker_mid_promo.set()
          release_worker.wait(timeout=5.0)
        elif promo_count == 2:
          worker_finished.set()
      return out

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        timeout=1.0,
        routed_experts_encode_mode='auto',
        routed_experts_num_experts=None,
    )

    async def run_with_controlled_worker():
      data = await self._run_collect(engine, mode='Token')
      self.assertTrue(worker_mid_promo.is_set())
      self.assertFalse(worker_finished.is_set())
      before_release = (
          self.trajectory.prompt_routed_experts.shape,
          self.trajectory.steps[0].assistant_routed_experts.shape,
      )
      release_worker.set()
      finished = await asyncio.to_thread(worker_finished.wait, 5.0)
      self.assertTrue(finished)
      return data, before_release

    with mock.patch.object(
        packing, 'encode_routed_experts', side_effect=slow_promo_encode
    ):
      token_data, snap_shapes = asyncio.run(run_with_controlled_worker())

    self.assertEqual(
        token_data['status'], agent_types.TrajectoryStatus.TIMEOUT.name
    )
    self.assertEqual(token_data['routed_experts'].shape, (6, 2, 4))
    self.assertEqual(token_data['routed_experts'].dtype, np.uint8)
    np.testing.assert_array_equal(
        packing.decode_routed_experts(
            token_data['routed_experts'][:3], batched=False
        ),
        turn0,
    )
    self.assertEqual(
        (
            self.trajectory.prompt_routed_experts.shape,
            self.trajectory.steps[0].assistant_routed_experts.shape,
        ),
        snap_shapes,
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_missing_routed_experts_after_routed_turn_raises(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302, 303], [0, 0, 0]),
    ]
    outputs, _, _ = self._two_turn_routed_outputs(second_routed=False)
    self.mock_model_call.side_effect = outputs
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )
    with self.assertRaisesRegex(ValueError, 'no routed_experts at turn 1'):
      asyncio.run(self._run_collect(engine, mode='Trajectory'))

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_token_mode_with_zero_generated_tokens_and_routed_experts(
      self, mock_convert
  ):
    num_layers, top_k = 2, 2
    prompt_tokens = np.array([101], dtype=np.int32)
    step_tokens = np.array([], dtype=np.int32)
    prompt_routing = np.full((1, num_layers, top_k), 3, dtype=np.int32)

    self.mock_chat_parser.update_assistant_end_tokens.side_effect = (
        lambda tokens: (tokens, 0)
    )

    self.mock_model_call.side_effect = [
        RolloutOutput(
            text=[''],
            logits=None,
            tokens=[step_tokens],
            left_padded_prompt_tokens=np.array([prompt_tokens]),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.zeros(0, dtype=np.float32)],
            routed_experts=[prompt_routing],
        ),
    ]
    self.mock_env.step.side_effect = [('obs1', 1.0, True, {})]

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
    )

    token_data = asyncio.run(self._run_collect(engine, mode='Token'))
    mock_convert.assert_not_called()
    routed = token_data['routed_experts']
    self.assertIsNotNone(routed)

    # Prompt (len 1, carrying prompt_routing 3) and conversation (len 0)
    self.assertEqual(routed.shape, (1, num_layers, top_k))
    np.testing.assert_array_equal(routed[0], 3)

  def test_step_idx_and_close_on_exception_and_cancel(self):
    self.assertEqual(self.trajectory.step_idx, -1)
    self.mock_env.step.side_effect = RuntimeError('env boom')
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    with self.assertRaisesRegex(RuntimeError, 'env boom'):
      asyncio.run(self._run_collect(engine, mode='Trajectory'))
    self.mock_env.close.assert_called_once()
    self.assertEqual(
        self.trajectory.status, agent_types.TrajectoryStatus.FAILED
    )
    self.assertEqual(self.trajectory.step_idx, 0)

    # Next episode on the same engine resets step_idx and succeeds over 2 turns.
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, False, {}),
        ('obs2', 2.0, True, {}),
    ]
    traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    self.assertEqual(traj.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertEqual(traj.step_idx, 1)

    # Cancelling `env.step` marks the trajectory CANCELLED, marks the current
    # step done, and still closes the env.
    self.mock_env.close.reset_mock()
    run_with_timing = engine._run_with_timing

    async def _cancel_env_step(func, *args, timeout=None):
      if func is self.mock_env.step:
        raise asyncio.CancelledError()
      return await run_with_timing(func, *args, timeout=timeout)

    with mock.patch.object(engine, '_run_with_timing', _cancel_env_step):
      with self.assertRaises(asyncio.CancelledError):
        asyncio.run(self._run_collect(engine, mode='Trajectory'))
    self.mock_env.close.assert_called_once()
    self.assertEqual(
        self.trajectory.status, agent_types.TrajectoryStatus.CANCELLED
    )
    self.assertEqual(self.trajectory.step_idx, 0)
    self.assertTrue(self.trajectory.steps[-1].done)

  def test_update_from_model_must_append_exactly_one_step(self):
    def _update_from_model_appending(num_steps):
      def _update_from_model(resp):
        for _ in range(num_steps):
          self.trajectory.steps.append(agent_types.Step(model_response=resp))
        return agent_types.Action(action=['action'])

      return _update_from_model

    for num_appended in (0, 2):
      with self.subTest(num_appended=num_appended):
        self.mock_agent.update_from_model.side_effect = (
            _update_from_model_appending(num_appended)
        )
        engine = trajectory_collect_engine.TrajectoryCollectEngine(
            agent=self.mock_agent,
            env=self.mock_env,
            model_call=self.mock_model_call,
        )
        with self.assertRaisesRegex(
            ValueError,
            r'step_idx=0 is inconsistent with'
            rf' len\(trajectory\.steps\)={num_appended}',
        ):
          asyncio.run(self._run_collect(engine, mode='Trajectory'))
        self.assertEqual(
            self.trajectory.status, agent_types.TrajectoryStatus.FAILED
        )
    # The check fires before the offending turn reaches `env.step`.
    self.mock_env.step.assert_not_called()

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_writes(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),  # env tokens 1
    ]
    self.mock_env.final_reward_fn = lambda: 0.5
    store = in_memory_store.InMemoryTrajectoryStore()
    metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_test_123',
    )
    self.mock_agent.trajectory.task = {'prompts': ['Solve math']}
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=metadata,
        policy_version=42,
    )
    step_meta_jsons: list[str] = []
    step_env_times: list[object] = []
    step_reward_times: list[object] = []
    orig_add_step = store.add_step

    def _recording_add_step(step, meta):
      step_env_times.append(meta.env_time)
      step_reward_times.append(meta.reward_time)
      step_meta_jsons.append(
          meta.to_atif_metadata().model_dump_json(exclude_none=True)
      )
      return orig_add_step(step, meta)

    with (
        mock.patch.object(
            store, 'add_step', side_effect=_recording_add_step
        ) as mock_add_step,
        mock.patch.object(
            engine, 'record_metadata', wraps=engine.record_metadata
        ) as mock_record_metadata,
        mock.patch.object(store, 'flush', wraps=store.flush) as mock_flush,
        mock.patch.object(store, 'close', wraps=store.close) as mock_close,
    ):
      traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
      # Task step emitted once after Turn 0 yields prompt IDs, plus one agent
      # and one env step per turn (zero step upserts; final_reward is persisted
      # on typed metadata.final_reward under `_tunix_extensions`).
      self.assertEqual(mock_add_step.call_count, 5)
      self.assertLen(step_meta_jsons, 5)
      self.assertTrue(all(not t for t in step_env_times))
      self.assertTrue(all(not t for t in step_reward_times))
      # Metadata must remain unchanged across all add_step calls so
      # FileTrajectoryStore only writes metadata.json once at episode start and
      # once on update_metadata at episode end.
      self.assertLen(set(step_meta_jsons), 1)
      mock_record_metadata.assert_called_once()
      mock_flush.assert_not_called()
      mock_close.assert_not_called()

    # Verify trajectory store contains the written steps via public API
    trajs = store.get_trajectories(['traj_test_123'])
    self.assertLen(trajs, 1)
    stored_traj = trajs['traj_test_123']
    self.assertLen(stored_traj.steps, 5)
    self.assertEqual(stored_traj.steps[0].step_id, 0)
    self.assertEqual(stored_traj.steps[0].message, 'Solve math')
    # Step 0 carries the unpadded prompt token ids.
    np.testing.assert_array_equal(stored_traj.steps[0].env_tokens, [101])
    self.assertIsNone(stored_traj.steps[0].env_masks)
    rehydrated_traj = converter_lib.to_tunix_trajectory(stored_traj)
    np.testing.assert_array_equal(
        rehydrated_traj.prompt_tokens,
        traj.prompt_tokens,
    )
    self.assertEqual(rehydrated_traj.prompt_length, 1)
    self.assertFalse(rehydrated_traj.masked_out)
    # Turn 0 agent step (step_id=1) and env step (step_id=2)
    self.assertIsNotNone(stored_traj.steps[1].assistant_tokens)
    self.assertIsNotNone(stored_traj.steps[1].assistant_masks)
    self.assertEqual(stored_traj.steps[2].reward, 1.0)
    self.assertIsNotNone(stored_traj.steps[2].env_tokens)
    self.assertIsNotNone(stored_traj.steps[2].env_masks)
    # Turn 1 agent step (step_id=3) and env step (step_id=4, immediate reward
    # preserved without upsert; final_reward lives in metadata.final_reward).
    self.assertEqual(stored_traj.steps[4].reward, 2.0)
    self.assertTrue(stored_traj.steps[4].done)
    metas = store.get_trajectories_metadata()
    self.assertLen(metas, 1)
    meta = metas['traj_test_123']
    self.assertEqual(meta.trajectory_id, 'traj_test_123')
    self.assertEqual(meta.status, 'SUCCEEDED')
    self.assertEqual(meta.total_reward, 3.5)
    self.assertEqual(meta.final_reward, 0.5)
    self.assertFalse(meta.masked_out)
    self.assertEqual(meta.target_policy_versions, [42])
    self.assertLen(meta.env_time['step_latency'], 2)
    self.assertIn('reward_latency', meta.reward_time)
    # final_metrics is populated once at episode end (not during add_step).
    final_metrics = meta.final_metrics
    self.assertIsNotNone(final_metrics)
    self.assertEqual(final_metrics.total_prompt_tokens, 1)
    self.assertEqual(
        final_metrics.total_completion_tokens,
        sum(len(step.assistant_tokens) for step in traj.steps),
    )
    self.assertEqual(final_metrics.total_steps, 2)
    self.assertEqual([step.reward for step in traj.steps], [1.0, 2.5])
    self.assertEqual(
        [step.reward for step in rehydrated_traj.steps],
        [step.reward for step in traj.steps],
    )
    self.assertEqual(
        [step.mc_return for step in rehydrated_traj.steps],
        [step.mc_return for step in traj.steps],
    )

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_syncs_policy_version_across_turns(
      self, mock_convert
  ):
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),  # env tokens 1
    ]
    store = in_memory_store.InMemoryTrajectoryStore()
    metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_policy_advance',
    )
    self.mock_agent.trajectory.task = {'prompts': ['Solve math']}
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=metadata,
        policy_version=42,
    )
    orig_model_call = self.mock_model_call.side_effect
    call_idx = 0

    def _advancing_model_call(*args, **kwargs):
      nonlocal call_idx
      if call_idx == 1:
        engine.policy_version = 43
      call_idx += 1
      return orig_model_call(*args, **kwargs)

    self.mock_model_call.side_effect = _advancing_model_call
    self.mock_env.step.side_effect = [
        ('obs1', 1.0, False, {}),
        RuntimeError('mid-episode env failure'),
    ]
    recorded_versions_per_step: list[tuple[int, list[int]]] = []
    orig_add_step = store.add_step

    def _recording_add_step(step, meta):
      recorded_versions_per_step.append(
          (step.step_id, list(meta.target_policy_versions or []))
      )
      return orig_add_step(step, meta)

    with mock.patch.object(store, 'add_step', side_effect=_recording_add_step):
      with self.assertRaisesRegex(RuntimeError, 'mid-episode env failure'):
        asyncio.run(self._run_collect(engine, mode='Trajectory'))

    # Mid-episode metadata stays unchanged across all step writes (<= 2
    # metadata writes per attempt); per-turn policy versions are stored on
    # each TunixAgentStep and rolled up into target_policy_versions at episode
    # end. On env.step failure, no partial env step 4 is emitted.
    self.assertEqual(
        recorded_versions_per_step,
        [
            (0, []),  # task step once Turn 0 yields prompt IDs
            (1, []),  # turn 0 agent step
            (2, []),  # turn 0 env step
            (3, []),  # turn 1 agent step (policy_version=43 on step)
        ],
    )
    stored_traj = store.get_trajectories(['traj_policy_advance'])[
        'traj_policy_advance'
    ]
    self.assertEqual(stored_traj.steps[1].policy_version, 42)
    self.assertEqual(stored_traj.steps[3].policy_version, 43)
    stored_meta = store.get_trajectories_metadata(['traj_policy_advance'])[
        'traj_policy_advance'
    ]
    self.assertEqual(stored_meta.target_policy_versions, [42, 43])
    self.assertEqual(stored_meta.status, 'FAILED')

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_collect_token_mode_uses_engine_policy_version_when_task_lacks_it(
      self, mock_convert
  ):
    mock_convert.return_value = ([101], [0])
    self.mock_env.max_steps = 1
    self.mock_env.task = {'question': 'no_version_in_task'}
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        policy_version=7,
    )
    result = asyncio.run(self._run_collect(engine, mode='Token'))
    self.assertNotIn('policy_version', result)
    self.assertEqual(result['policy_versions'], [7])

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_masked_out_skips_final_reward(self, mock_convert):
    mock_convert.return_value = ([101], [0])
    self.mock_env.max_steps = 1
    store = in_memory_store.InMemoryTrajectoryStore()
    metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_masked_out',
    )
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=metadata,
        overlong_filter=True,
    )

    traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.assertEqual(
        traj.status, agent_types.TrajectoryStatus.MAX_STEPS_REACHED
    )
    self.assertTrue(traj.masked_out)
    self.mock_final_reward_fn.assert_not_called()
    meta = store.get_trajectories_metadata(['traj_masked_out'])[
        'traj_masked_out'
    ]
    self.assertEqual(meta.status, 'MAX_STEPS_REACHED')
    self.assertEqual(meta.total_reward, 1.0)
    self.assertTrue(meta.masked_out)
    stored_masked = store.get_trajectories(['traj_masked_out'])[
        'traj_masked_out'
    ]
    self.assertTrue(converter_lib.to_tunix_trajectory(stored_masked).masked_out)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_writes_fallback_step_zero(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),
    ]
    store = in_memory_store.InMemoryTrajectoryStore()
    metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_fallback_0',
    )
    # Task dict without 'prompts' or 'question' keys still writes step_id=0
    self.mock_env.task = {'some': 'task'}
    self.mock_agent.trajectory.task = {'some': 'task'}
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=metadata,
    )
    asyncio.run(self._run_collect(engine, mode='Trajectory'))
    trajs = store.get_trajectories(['traj_fallback_0'])
    self.assertLen(trajs, 1)
    self.assertEqual(trajs['traj_fallback_0'].steps[0].step_id, 0)
    self.assertLen(trajs['traj_fallback_0'].steps, 5)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_close_called_when_one_step_raises_exception(self, mock_convert):
    mock_convert.return_value = ([101], [0])
    store = in_memory_store.InMemoryTrajectoryStore()
    metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_err_close',
    )
    self.mock_env.step.side_effect = RuntimeError('env boom')
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=metadata,
    )
    with self.assertRaisesRegex(RuntimeError, 'env boom'):
      asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.mock_env.close.assert_called_once()
    metas = store.get_trajectories_metadata(['traj_err_close'])
    self.assertEqual(metas['traj_err_close'].status, 'FAILED')
    trajs = store.get_trajectories(['traj_err_close'])
    self.assertLen(trajs['traj_err_close'].steps, 2)
    self.assertEqual(trajs['traj_err_close'].steps[1].step_id, 1)

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_close_called_when_collect_cancelled_sets_cancelled_status(
      self, mock_convert
  ):
    mock_convert.return_value = ([101], [0])
    store = in_memory_store.InMemoryTrajectoryStore()
    metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_cancel_close',
    )

    async def _slow_model_call(*args, **kwargs):
      del args, kwargs
      await asyncio.sleep(10.0)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=_slow_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=metadata,
    )

    async def _cancel_collect():
      task = asyncio.create_task(engine.collect(mode='Trajectory'))
      await asyncio.sleep(0.05)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_cancel_collect())

    self.mock_env.close.assert_called_once()
    metas = store.get_trajectories_metadata(['traj_cancel_close'])
    self.assertEqual(metas['traj_cancel_close'].status, 'CANCELLED')

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_trajectory_store_errors_do_not_terminate_collect(self, mock_convert):
    mock_convert.side_effect = [
        ([301, 302], [0, 0]),
    ]
    store = in_memory_store.InMemoryTrajectoryStore()
    metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_store_err',
    )
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        tokenizer=self.mock_tokenizer,
        chat_parser=self.mock_chat_parser,
        trajectory_store=store,
        metadata=metadata,
    )
    with mock.patch.object(
        converter_lib,
        'create_agent_step',
        side_effect=ValueError('conversion error'),
    ):
      traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    self.assertEqual(
        traj.status,
        agent_types.TrajectoryStatus.SUCCEEDED,
    )

  def test_base_task_env_final_reward_fn_init_and_late_binding(self):
    grader = mock.Mock(return_value=0.6)

    class _LateBoundTaskEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return 'late_bound_task'

      def _step_impl(self, action):
        del action
        self.final_reward_fn = grader
        return base_environment.EnvStepResult(
            observation='done', reward=0.4, done=True, info={}
        )

    bound_env = _LateBoundTaskEnv(final_reward_fn=grader, extra_key='v')
    self.assertIs(bound_env.final_reward_fn, grader)
    self.assertEqual(bound_env.extra_kwargs, {'extra_key': 'v'})
    with self.assertRaisesRegex(TypeError, 'final_reward_fn'):
      _LateBoundTaskEnv(
          final_reward_fn=123  # pyrefly: ignore[bad-argument-type]
      )

    env = _LateBoundTaskEnv(max_steps=2)
    self.assertIsNone(env.final_reward_fn)
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=env,
        model_call=self.mock_model_call,
    )
    traj = asyncio.run(self._run_collect(engine, mode='Trajectory'))
    grader.assert_called_once_with()
    self.assertAlmostEqual(traj.steps[-1].reward, 1.0)
    self.assertAlmostEqual(traj.reward, 1.0)

  def test_non_callable_env_final_reward_fn_raises_type_error(self):
    self.mock_env.max_steps = 1
    self.mock_env.step.side_effect = [('obs1', 1.0, True, {})]
    self.mock_env.final_reward_fn = 123  # pyrefly: ignore[bad-assignment]
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    with self.assertRaisesRegex(
        TypeError, 'env.final_reward_fn must be callable or None'
    ):
      asyncio.run(self._run_collect(engine, mode='Trajectory'))

  @mock.patch.object(utils, 'tokenize_and_generate_masks')
  def test_base_task_env_max_steps_truncation_vs_natural_done(
      self, mock_convert
  ):
    class _StubTaskEnv(base_environment.BaseTaskEnv):

      def __init__(self, *, step_results, **kwargs):
        super().__init__(**kwargs)
        self._step_results = iter(step_results)

      def _initial_observation(self):
        return 'task_prompt'

      def _step_impl(self, action):
        del action
        return next(self._step_results)

    null_info_env = _StubTaskEnv(
        step_results=[
            base_environment.EnvStepResult(
                observation='obs',
                reward=0.0,
                done=False,
                info=None,  # pyrefly: ignore[bad-argument-type]
            )
        ],
        max_steps=1,
    )
    null_info_env.reset()
    _, _, null_done, null_info = null_info_env.step('act')
    self.assertTrue(null_done)
    self.assertEqual(null_info, {'truncated': True})

    mock_convert.side_effect = [
        ([101], [0]),
        ([301], [0]),
        ([101], [0]),
        ([302], [0]),
    ]
    truncated_grader = mock.Mock(return_value=1.0)
    truncated_env = _StubTaskEnv(
        step_results=[
            base_environment.EnvStepResult(
                observation='obs1', reward=0.0, done=False, info={'turn': 1}
            ),
            base_environment.EnvStepResult(
                observation='obs2', reward=0.0, done=False, info={'turn': 2}
            ),
        ],
        max_steps=2,
        final_reward_fn=truncated_grader,
    )
    truncated_data = asyncio.run(
        self._run_collect(
            trajectory_collect_engine.TrajectoryCollectEngine(
                agent=self.mock_agent,
                env=truncated_env,
                model_call=self.mock_model_call,
                tokenizer=self.mock_tokenizer,
                chat_parser=self.mock_chat_parser,
                overlong_filter=True,
            ),
            mode='Token',
        )
    )
    self.assertNotIn('truncated', self.trajectory.steps[0].info)
    self.assertEqual(self.trajectory.steps[-1].info['turn'], 2)
    self.assertTrue(self.trajectory.steps[-1].info['truncated'])
    self.assertEqual(
        truncated_data['status'],
        agent_types.TrajectoryStatus.MAX_STEPS_REACHED.name,
    )
    self.assertTrue(self.trajectory.masked_out)
    truncated_grader.assert_not_called()
    np.testing.assert_array_equal(
        truncated_data['conversation_masks'], np.zeros(5, dtype=np.int32)
    )

    natural_grader = mock.Mock(return_value=1.0)
    natural_env = _StubTaskEnv(
        step_results=[
            base_environment.EnvStepResult(
                observation='obs1',
                reward=0.0,
                done=False,
                info={'turn': 1, 'truncated': True},
            ),
            base_environment.EnvStepResult(
                observation='obs2',
                reward=0.0,
                done=True,
                info={'turn': 2, 'truncated': True},
            ),
        ],
        max_steps=2,
        final_reward_fn=natural_grader,
    )
    natural_data = asyncio.run(
        self._run_collect(
            trajectory_collect_engine.TrajectoryCollectEngine(
                agent=self.mock_agent,
                env=natural_env,
                model_call=self.mock_model_call,
                tokenizer=self.mock_tokenizer,
                chat_parser=self.mock_chat_parser,
                overlong_filter=True,
            ),
            mode='Token',
        )
    )
    self.assertTrue(self.trajectory.steps[0].info['truncated'])
    self.assertFalse(self.trajectory.steps[-1].info['truncated'])
    self.assertEqual(
        natural_data['status'], agent_types.TrajectoryStatus.SUCCEEDED.name
    )
    self.assertFalse(self.trajectory.masked_out)
    natural_grader.assert_called_once_with()
    self.assertAlmostEqual(natural_data['trajectory_reward'], 1.0)
    np.testing.assert_array_equal(
        natural_data['conversation_masks'],
        np.array([1, 1, 0, 1, 1], dtype=np.int32),
    )

  def test_slow_reset_logs_info_only_above_threshold(self):
    threshold = trajectory_collect_engine._SLOW_RESET_LOG_THRESHOLD_SECONDS
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
    )
    with mock.patch.object(
        trajectory_collect_engine, 'time', autospec=True
    ) as mock_time:
      mock_time.perf_counter.side_effect = [
          0.0,
          0.5,
          0.5,
          10.0,
          10.0 + threshold,
          10.0 + threshold,
      ]
      # Restore the raw absl logger level: round-tripping through
      # get_verbosity()/set_verbosity() would pin an inherited (NOTSET) level to
      # the effective one and leak into later tests in the same process.
      absl_logger = trajectory_collect_engine.logging.get_absl_logger()
      orig_level = absl_logger.level
      try:
        trajectory_collect_engine.logging.set_verbosity(
            trajectory_collect_engine.logging.DEBUG
        )
        with (
            self.assertNoLogs(logger='absl', level='INFO'),
            self.assertLogs(logger='absl', level='DEBUG') as debug_cm,
        ):
          asyncio.run(engine._reset())
        self.assertTrue(
            any('env.reset done in 0.5s' in msg for msg in debug_cm.output),
            debug_cm.output,
        )

        trajectory_collect_engine.logging.set_verbosity(
            trajectory_collect_engine.logging.INFO
        )
        with self.assertLogs(logger='absl', level='INFO') as info_cm:
          asyncio.run(engine._reset())
        self.assertTrue(
            any(
                f'[SLOW] env.reset: {threshold:.1f}s'
                f' (threshold={threshold:.1f}s)'
                in msg
                for msg in info_cm.output
            ),
            info_cm.output,
        )
      finally:
        absl_logger.setLevel(orig_level)

  def test_env_op_span_wraps_reset_and_step_exception(self):
    spans: list[tuple[str, int | None, bool]] = []
    self.mock_env.step.side_effect = RuntimeError('env boom')

    @contextlib.contextmanager
    def _span(op: str, turn: int | None):
      ok = False
      try:
        yield
        ok = True
      finally:
        spans.append((op, turn, ok))

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        env_op_span=_span,
    )
    with self.assertRaisesRegex(RuntimeError, 'env boom'):
      asyncio.run(self._run_collect(engine, mode='Trajectory'))

    self.assertEqual(
        spans,
        [
            ('env_reset', None, True),
            ('env_step', 0, False),
            ('env_close', None, True),
        ],
    )

  def test_env_op_span_exits_with_not_ok_on_reset_timeout(self):
    spans: list[tuple[str, int | None, bool]] = []
    release_reset = threading.Event()
    unblocked = [False]
    self.addCleanup(release_reset.set)

    @contextlib.contextmanager
    def _span(op: str, turn: int | None):
      ok = False
      try:
        yield
        ok = True
      finally:
        spans.append((op, turn, ok))

    def _slow_reset():
      unblocked[0] = release_reset.wait(timeout=5.0)
      return ('initial_obs', {})

    self.mock_env.reset.side_effect = _slow_reset
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=self.mock_agent,
        env=self.mock_env,
        model_call=self.mock_model_call,
        reset_timeout=0.05,
        env_op_span=_span,
    )

    async def _run_and_release():
      try:
        await self._run_collect(engine, mode='Trajectory')
      finally:
        # Unblock `_slow_reset` before `asyncio.run()` drains the default
        # executor so the test finishes in ~0.05s instead of waiting 5s.
        release_reset.set()

    with self.assertRaises(asyncio.TimeoutError):
      asyncio.run(_run_and_release())
    self.assertTrue(unblocked[0])
    self.assertEqual(
        spans,
        [('env_reset', None, False), ('env_close', None, True)],
    )


class _FreshTextTokenizer:
  """Only freshly formatted observations are allowed into this encoder."""

  def __init__(self, env_rows):
    self.rows = iter(env_rows)
    self.encoded = []

  def encode(self, text, **kwargs):
    assert text.startswith('fresh-env:'), 'history was re-encoded'
    self.encoded.append(text)
    return next(self.rows)

  def dedup_bos_ids(self, ids):
    return ids


class _FreshTextParser:

  def __init__(self, suffix):
    self.suffix = suffix

  def parse(self, messages, **kwargs):
    assert len(messages) == 1 and messages[0]['role'] in ('user', 'tool')
    return 'fresh-env:' + messages[0]['content']

  def update_assistant_end_tokens(self, tokens):
    return np.concatenate([tokens, np.array(self.suffix, np.int32)]), len(
        self.suffix
    )


class _ToolFixtureEnv(base_environment.BaseTaskEnv):

  def __init__(self):
    super().__init__(task={'policy_version': 7}, max_steps=5)
    self.close = mock.Mock()

  def _initial_observation(self):
    return 'Inspect the repository and fix the fixture bug.'

  def _step_impl(self, action):
    assert 'execute_bash' in action
    return base_environment.EnvStepResult(
        observation=f'tool stdout at turn {self.step_count}',
        reward=0.0,
        done=self.step_count >= 3,
        info={},
    )


class ExactTokenContinuityCollectTest(absltest.TestCase):
  """Later turns submit recorded IDs; the first turn keeps the text route."""

  def _frozenlake(self):
    try:
      from tunix.examples.rl.frozenlake.agent import FrozenLakeAgent  # pylint: disable=g-import-not-at-top
      from tunix.examples.rl.frozenlake.env import FrozenLakeEnv  # pylint: disable=g-import-not-at-top
    except ImportError as e:
      self.skipTest(f'requires tunix[frozenlake]: {e}')
    size = 5
    desc = ['SFFG' + 'F' * (size - 4)] + ['F' * size] * (size - 1)
    env = FrozenLakeEnv(
        {'size': size, 'seed': 0, 'p': 1.0},
        desc=desc,
        is_slippery=False,
        max_steps=5,
    )
    env.task['policy_version'] = 7
    env.close = mock.Mock(wraps=env.close)
    return FrozenLakeAgent(use_multistep_prompt=False), env

  def _collector(
      self, agent, env, *, tool=False, asynchronous=False, poison=None
  ):
    prompt = [200, 201] if tool else [5, 100, 101]
    samples = [[30, 31], [32], [33, 34]] if tool else [[10, 11], [12], [13, 14]]
    suffix = [91, 92] if tool else [90]
    env_rows = [[40, 41, 42], [43, 44]] if tool else [[20, 21], [22]]
    expected_inputs = (
        [
            [200, 201, 30, 31, 91, 92, 40, 41, 42],
            [200, 201, 30, 31, 91, 92, 40, 41, 42, 32, 91, 92, 43, 44],
        ]
        if tool
        else [
            [5, 100, 101, 10, 11, 90, 20, 21],
            [5, 100, 101, 10, 11, 90, 20, 21, 12, 90, 22],
        ]
    )
    calls = []

    def model_call(chat, environment, *, prompt_token_ids=None, **kwargs):
      del environment, kwargs
      index = len(calls)
      if index == 0:
        assert chat is not None and prompt_token_ids is None
        submitted = prompt
      else:
        assert chat is None
        np.testing.assert_array_equal(
            prompt_token_ids, expected_inputs[index - 1]
        )
        submitted = list(prompt_token_ids)
      calls.append(list(submitted))
      echoed = list(submitted)
      if poison == 'echo' and index == 1:
        echoed[-1] += 1
      text = (
          '<function=execute_bash><parameter=command>pwd</parameter></function>'
          if tool
          else '```Right```'
      )
      if poison == 'history' and index == 1:
        agent.chat_completions[-1]['content'] += ' edited'
      return base_rollout.RolloutOutput(
          text=[text],
          logits=None,
          tokens=[np.array(samples[index], np.int32)],
          left_padded_prompt_tokens=np.array([[0, 0] + echoed], np.int32),
          prompt_lengths=(
              None
              if poison == 'missing_prompt_lengths'
              else np.array([len(echoed)], np.int32)
          ),
          logprobs=None
          if poison == 'logprobs'
          else [np.full(len(samples[index]), -0.5)],
      )

    async def async_model_call(*args, **kwargs):
      return model_call(*args, **kwargs)

    tokenizer = _FreshTextTokenizer(env_rows)
    parser = _FreshTextParser(suffix)
    if poison == 'suffix':
      parser.update_assistant_end_tokens = lambda tokens: (
          np.array([9, 9, 9]),
          1,
      )
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        tokenizer=tokenizer,
        chat_parser=parser,
        model_call=async_model_call if asynchronous else model_call,
        max_response_length=64,
    )
    return engine, calls, tokenizer

  def _assert_training_consumer(self, record):
    """Feeds the collector record through actual batch construction/packing."""
    import copy  # pylint: disable=g-import-not-at-top
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top
    from tunix.rl import rl_cluster  # pylint: disable=g-import-not-at-top
    from tunix.rl import utils as rl_utils  # pylint: disable=g-import-not-at-top
    from tunix.rl.agentic import agentic_grpo_learner  # pylint: disable=g-import-not-at-top

    learner = object.__new__(agentic_grpo_learner.GRPOLearner)
    learner.algo_config = agentic_grpo_learner.GRPOConfig(
        max_response_length=24,
        beta=0.0,
        use_rollout_logps=True,
    )
    learner._full_batch_size = 0
    learner.metric_fns = []
    learner._compute_rewards = lambda **kw: np.array([0.0, 1.0])
    learner.rl_engine = SimpleNamespace(
        rollout=SimpleNamespace(pad_id=lambda: 0, eos_id=lambda: 255),
        r2m={rl_cluster.Role.ACTOR: None},
        perf_v2=perf_tracer_v2.NoopTracer(),
        buffer_metrics_async=mock.Mock(),
        log_trajectory_metrics=mock.Mock(),
        cluster_config=SimpleNamespace(
            rollout_config=base_rollout.RolloutConfig(max_prompt_length=5),
            training_config=SimpleNamespace(
                max_seq_tokens_per_device=64,
                compute_logps_micro_batch_size=1,
                mini_batch_size=None,
            ),
        ),
    )
    items = [
        agent_types.TrajectoryItem(traj=copy.deepcopy(record)) for _ in range(2)
    ]
    batch = learner._process_results(items)[0]
    for row in rl_utils.unpad_train_example(batch):
      np.testing.assert_array_equal(
          row['completion_ids'], record['conversation_tokens']
      )
      np.testing.assert_array_equal(
          row['completion_mask'], record['conversation_masks']
      )
      np.testing.assert_array_equal(
          row['old_per_token_logps'], record['old_logprobs']
      )
    packed = list(
        rl_utils.pack_sequences(
            iter([[batch]]), max_token_budget=64, sequences_per_update=2
        )
    )[0][0]
    expected_ids = list(
        record['prompt_tokens'][-record['prompt_length'] :]
    ) + list(record['conversation_tokens'])
    expected_mask = [0] * record['prompt_length'] + list(
        record['conversation_masks']
    )
    for segment in (1, 2):
      valid = np.asarray(packed.segment_ids[0]) == segment
      np.testing.assert_array_equal(
          packed.completion_ids[0][valid], expected_ids
      )
      np.testing.assert_array_equal(
          packed.completion_mask[0][valid], expected_mask
      )

  def test_frozenlake_three_turns_submit_recorded_ids(self):
    for asynchronous in (False, True):
      agent, env = self._frozenlake()
      engine, calls, tokenizer = self._collector(
          agent, env, asynchronous=asynchronous
      )
      result = asyncio.run(engine.collect(mode='Token'))
      self.assertEqual((len(calls), len(tokenizer.encoded)), (3, 2))
      self.assertEqual(
          (result['prompt_length'], result['policy_versions']), (3, [7, 7, 7])
      )
      np.testing.assert_array_equal(result['prompt_tokens'][-3:], [5, 100, 101])
      np.testing.assert_array_equal(
          result['conversation_tokens'],
          [10, 11, 90, 20, 21, 12, 90, 22, 13, 14, 90],
      )
      np.testing.assert_array_equal(
          result['conversation_masks'], [1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0]
      )
      np.testing.assert_array_equal(
          result['old_logprobs'],
          [-0.5, -0.5, 0, 0, 0, -0.5, 0, 0, -0.5, -0.5, 0],
      )
      self.assertEqual(
          engine._response_token_count, len(result['conversation_tokens'])
      )
      env.close.assert_called_once()
      self._assert_training_consumer(result)

  def test_trajectory_store_records_unpadded_prompt_ids(self):
    agent, env = self._frozenlake()
    engine, _, _ = self._collector(agent, env)
    store = in_memory_store.InMemoryTrajectoryStore()
    engine.trajectory_store = store
    engine.metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_exact_prompt'
    )
    with mock.patch.object(
        store, 'add_step', wraps=store.add_step
    ) as mock_add_step:
      result = asyncio.run(engine.collect(mode='Token'))
    step_zero_writes = [
        c.args[0]
        for c in mock_add_step.call_args_list
        if c.args[0].step_id == 0
    ]
    # Written once after the first model_call when prompt token IDs are known.
    self.assertLen(step_zero_writes, 1)
    stored = store.get_trajectories(['traj_exact_prompt'])['traj_exact_prompt']
    expected = result['prompt_tokens'][-result['prompt_length'] :]
    np.testing.assert_array_equal(step_zero_writes[0].env_tokens, expected)
    np.testing.assert_array_equal(stored.steps[0].env_tokens, expected)
    self.assertIsNone(stored.steps[0].env_masks)
    rehydrated = converter_lib.to_tunix_trajectory(stored)
    np.testing.assert_array_equal(rehydrated.prompt_tokens, expected)
    self.assertEqual(rehydrated.prompt_length, result['prompt_length'])

  def test_rehydrate_token_dict_matches_live_collect_with_final_reward(self):
    agent, env = self._frozenlake()
    env.final_reward_fn = lambda: 0.75
    engine, _, _ = self._collector(agent, env)
    store = in_memory_store.InMemoryTrajectoryStore()
    engine.trajectory_store = store
    engine.metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_rehydrate_parity'
    )
    engine.policy_version = 9
    with mock.patch.object(
        store, 'add_step', wraps=store.add_step
    ) as mock_add_step:
      live_dict = asyncio.run(engine.collect(mode='Token'))

    # Strictly 1 write per step_id (zero step upserts).
    written_step_ids = [c.args[0].step_id for c in mock_add_step.call_args_list]
    self.assertEqual(written_step_ids, sorted(set(written_step_ids)))

    stored = store.get_trajectories(['traj_rehydrate_parity'])[
        'traj_rehydrate_parity'
    ]
    rehydrated_dict = rehydration.rehydrate_token_dict(
        stored, group_id=live_dict['group_id']
    )
    expected_prompt = live_dict['prompt_tokens'][-live_dict['prompt_length'] :]
    np.testing.assert_array_equal(
        rehydrated_dict['prompt_tokens'], expected_prompt
    )
    self.assertEqual(
        rehydrated_dict['prompt_length'], live_dict['prompt_length']
    )
    np.testing.assert_array_equal(
        rehydrated_dict['conversation_tokens'], live_dict['conversation_tokens']
    )
    np.testing.assert_array_equal(
        rehydrated_dict['conversation_masks'], live_dict['conversation_masks']
    )
    np.testing.assert_allclose(
        rehydrated_dict['old_logprobs'], live_dict['old_logprobs']
    )
    self.assertEqual(
        rehydrated_dict['assistant_turn_lengths'],
        live_dict['assistant_turn_lengths'],
    )
    self.assertEqual(rehydrated_dict['status'], live_dict['status'])
    self.assertEqual(
        rehydrated_dict['trajectory_reward'], live_dict['trajectory_reward']
    )
    self.assertEqual(
        rehydrated_dict['policy_versions'], live_dict['policy_versions']
    )
    rehydrated_traj = converter_lib.to_tunix_trajectory(stored)
    self.assertEqual(
        [s.reward for s in rehydrated_traj.steps],
        [s.reward for s in agent.trajectory.steps],
    )
    self.assertEqual(
        [s.mc_return for s in rehydrated_traj.steps],
        [s.mc_return for s in agent.trajectory.steps],
    )
    self.assertEqual(rehydrated_traj.steps[-1].reward, 1.75)

  def test_pre_turn0_failure_records_tokenless_step_zero(self):
    agent, env = self._frozenlake()
    engine, _, _ = self._collector(agent, env)
    store = in_memory_store.InMemoryTrajectoryStore()
    engine.trajectory_store = store
    engine.metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_pre_turn0_fail'
    )

    def _boom(*args, **kwargs):
      del args, kwargs
      raise RuntimeError('turn0 model boom')

    engine.model_call = _boom
    with self.assertRaisesRegex(RuntimeError, 'turn0 model boom'):
      asyncio.run(engine.collect(mode='Token'))

    stored = store.get_trajectories(['traj_pre_turn0_fail'])[
        'traj_pre_turn0_fail'
    ]
    self.assertLen(stored.steps, 1)
    self.assertEqual(stored.steps[0].step_id, 0)
    self.assertIsNone(stored.steps[0].env_tokens)
    rehydrated = converter_lib.to_tunix_trajectory(stored)
    self.assertIsNotNone(rehydrated.task)

  def test_rehydrate_routed_experts_uint8_matches_live_collect(self):
    agent, env = self._frozenlake()
    env.max_steps = 2
    tokenizer = _FreshTextTokenizer([[40, 41, 42]])
    parser = _FreshTextParser([91, 92])
    padded_prompt = np.array([[0, 0, 10, 11, 12]], dtype=np.int32)
    init_routed = np.arange(5 * 2 * 2, dtype=np.uint8).reshape(5, 2, 2)
    delta_routed = np.arange(100, 100 + 7 * 2 * 2, dtype=np.uint8).reshape(
        7, 2, 2
    )
    outputs = [
        RolloutOutput(
            text=['```Right```'],
            logits=None,
            tokens=[np.array([30, 31], dtype=np.int32)],
            left_padded_prompt_tokens=padded_prompt,
            prompt_lengths=np.array([3], dtype=np.int32),
            logprobs=[np.array([-0.1, -0.2], dtype=np.float32)],
            routed_experts=[init_routed],
        ),
        RolloutOutput(
            text=['```Right```'],
            logits=None,
            tokens=[np.array([32, 33], dtype=np.int32)],
            left_padded_prompt_tokens=np.array(
                [[10, 11, 12, 30, 31, 91, 92, 40, 41, 42]], dtype=np.int32
            ),
            prompt_lengths=np.array([10], dtype=np.int32),
            logprobs=[np.array([-0.3, -0.4], dtype=np.float32)],
            routed_experts=[delta_routed],
        ),
    ]
    call_idx = 0

    def _model_call(chat_input, env_arg, **kwargs):
      nonlocal call_idx
      del chat_input, env_arg, kwargs
      out = outputs[call_idx]
      call_idx += 1
      return out

    store = in_memory_store.InMemoryTrajectoryStore()
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=tokenizer,
        chat_parser=parser,
        trajectory_store=store,
        store_routed_experts=True,
        routed_experts_encode_mode='uint8',
        metadata=converter_lib.create_trajectory_metadata(
            traj_id='traj_uint8_routing'
        ),
    )
    live_dict = asyncio.run(engine.collect(mode='Token'))
    stored = store.get_trajectories(['traj_uint8_routing'])[
        'traj_uint8_routing'
    ]
    rehydrated_dict = rehydration.rehydrate_token_dict(stored)
    self.assertEqual(live_dict['routed_experts'].dtype, np.uint8)
    self.assertEqual(rehydrated_dict['routed_experts'].dtype, np.uint8)
    np.testing.assert_array_equal(
        rehydrated_dict['routed_experts'], live_dict['routed_experts']
    )
    # Terminal unprefilled suffix rows are padded with 0 in uint8 wire tier.
    self.assertTrue(np.all(rehydrated_dict['routed_experts'][-2:] == 0))

  def test_init_rejects_base_trajectory_metadata(self):
    agent, env = self._frozenlake()
    base_meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id='traj_base_only',
        agent=trajectory_lib.Agent(name='a', version='1'),
    )
    with self.assertRaisesRegex(TypeError, 'TunixTrajectoryMetadata'):
      trajectory_collect_engine.TrajectoryCollectEngine(
          agent=agent,
          env=env,
          model_call=lambda *a, **kw: None,  # pyrefly: ignore[bad-argument-type]
          metadata=base_meta,  # pyrefly: ignore[bad-argument-type]
      )

  def test_failed_turn0_step_zero_is_not_retried_out_of_order_at_teardown(self):
    agent, env = self._frozenlake()
    engine, _, _ = self._collector(agent, env)
    store = in_memory_store.InMemoryTrajectoryStore()
    engine.trajectory_store = store
    engine.metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_step0_fail_once'
    )
    seen_step_ids: list[int] = []
    orig_add_step = store.add_step

    def _fail_step0(step, metadata):
      seen_step_ids.append(step.step_id)
      if step.step_id == 0:
        raise RuntimeError('transient step 0 failure')
      return orig_add_step(step, metadata)

    with mock.patch.object(store, 'add_step', side_effect=_fail_step0):
      asyncio.run(engine.collect(mode='Token'))

    # Step 0 must be attempted once at Turn 0, never retried after steps 1..N.
    self.assertEqual(seen_step_ids.count(0), 1)
    self.assertEqual(seen_step_ids[0], 0)

  def test_turn0_failure_after_agent_update_still_records_step_zero(self):
    agent, env = self._frozenlake()
    engine, _, _ = self._collector(agent, env)
    store = in_memory_store.InMemoryTrajectoryStore()
    engine.trajectory_store = store
    engine.metadata = converter_lib.create_trajectory_metadata(
        traj_id='traj_turn0_mid_fail'
    )
    orig_update = agent.update_from_model

    def _append_then_raise(response):
      orig_update(response)
      raise RuntimeError('failure after agent step append before step 0')

    with mock.patch.object(
        agent, 'update_from_model', side_effect=_append_then_raise
    ):
      with self.assertRaisesRegex(RuntimeError, 'before step 0'):
        asyncio.run(engine.collect(mode='Token'))

    stored = store.get_trajectories(['traj_turn0_mid_fail'])[
        'traj_turn0_mid_fail'
    ]
    self.assertLen(stored.steps, 1)
    self.assertEqual(stored.steps[0].step_id, 0)

  def test_zero_turn_tracked_token_mode_falls_back_to_empty_prompt_tokens(self):
    agent, env = self._frozenlake()
    engine, calls, _ = self._collector(agent, env)
    engine.max_response_length = 0
    result = asyncio.run(engine.collect(mode='Token'))
    self.assertEmpty(calls)
    self.assertEqual(result['prompt_tokens'], [])
    self.assertEqual(result['status'], 'MAX_CONTEXT_LIMIT_REACHED')

  def test_base_task_env_default_recover_and_sweep(self):
    class _StatefulDefaultEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return 'init'

      def _step_impl(self, action):
        del action
        return base_environment.EnvStepResult(
            observation='obs', reward=0.0, done=True, info={}
        )

    class _StatelessEnv(_StatefulDefaultEnv):
      is_stateless = True

    # Default BaseTaskEnv.recover() is fail-safe CLEAN_RESET even with prefix.
    default_env = _StatefulDefaultEnv()
    default_res = default_env.recover(
        env_handle=None, steps_prefix=['s0', 's1', 's2'], own_attempt=2
    )
    self.assertEqual(
        default_res.outcome, base_environment.RecoveryOutcome.CLEAN_RESET
    )
    self.assertEqual(default_res.keep_steps, 0)
    self.assertEqual(default_res.rung, 'clean_reset')

    # Opt-in stateless subclass retains non-empty prefix.
    env = _StatelessEnv()
    empty_res = env.recover(env_handle=None, steps_prefix=[], own_attempt=2)
    self.assertEqual(
        empty_res.outcome, base_environment.RecoveryOutcome.CLEAN_RESET
    )
    self.assertEqual(empty_res.keep_steps, 0)

    res = env.recover(
        env_handle=None, steps_prefix=['s0', 's1', 's2'], own_attempt=2
    )
    self.assertEqual(res.outcome, base_environment.RecoveryOutcome.RECOVERED)
    self.assertEqual(res.keep_steps, 3)
    self.assertEqual(res.rung, 'stateless')
    self.assertEqual(
        env.sweep_stale_sandboxes(own_attempt=2, own_env_handle=None), 0
    )

    # RecoverResult defaults `rung` from `outcome` and enforces invariants.
    self.assertEqual(
        base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.RECOVERED, keep_steps=3
        ).rung,
        'recovered',
    )
    self.assertEqual(
        base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.SUPERSEDED
        ).rung,
        'superseded',
    )
    self.assertEqual(
        base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.CLEAN_RESET
        ).rung,
        'clean_reset',
    )
    with self.assertRaises(ValueError):
      base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.RECOVERED, keep_steps=-1
      )
    with self.assertRaises(ValueError):
      base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.RECOVERED, keep_steps=True
      )
    with self.assertRaises(ValueError):
      base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.CLEAN_RESET, keep_steps=3
      )
    with self.assertRaises(ValueError):
      base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.SUPERSEDED, keep_steps=2
      )

  def test_first_turn_terminal_keeps_suffix_without_env_encoding(self):
    agent, env = self._frozenlake()
    env.max_steps = 1
    engine, calls, tokenizer = self._collector(agent, env)
    result = asyncio.run(engine.collect(mode='Token'))
    self.assertEqual((len(calls), tokenizer.encoded), (1, []))
    np.testing.assert_array_equal(result['conversation_tokens'], [10, 11, 90])
    np.testing.assert_array_equal(result['conversation_masks'], [1, 1, 0])
    self.assertTrue(agent.trajectory.steps[0].done)

  def test_negatives_fail_closed(self):
    for poison, message in (
        ('missing_prompt_lengths', 'prompt_lengths'),
        ('echo', 'differs from recorded history'),
        ('history', 'rewrote previously recorded'),
        ('suffix', 'must only append'),
    ):
      agent, env = self._frozenlake()
      engine, _, _ = self._collector(agent, env, poison=poison)
      with self.assertRaisesRegex(ValueError, message):
        asyncio.run(engine.collect(mode='Token'))

  def test_swe_agent_tool_turns_submit_recorded_ids(self):
    import importlib.util  # pylint: disable=g-import-not-at-top
    import pathlib  # pylint: disable=g-import-not-at-top
    import sys  # pylint: disable=g-import-not-at-top
    import types  # pylint: disable=g-import-not-at-top

    # Only the unavailable R2E action parser is stubbed; the real SWEAgent
    # message/step code runs. This does not certify R2E or a sandbox.
    class FixtureAction:

      @classmethod
      def from_string(cls, text):
        obj = cls()
        obj.text = text
        return obj

      def to_xml_string(self):
        return self.text

    action_module = types.ModuleType('r2egym.agenthub.action')
    action_module.Action = FixtureAction
    fake_modules = {
        'r2egym': types.ModuleType('r2egym'),
        'r2egym.agenthub': types.ModuleType('r2egym.agenthub'),
        'r2egym.agenthub.action': action_module,
    }
    assert base_rollout.__file__ is not None
    swe_path = (
        pathlib.Path(base_rollout.__file__).absolute().parents[2]
        / 'examples/rl/deepswe/swe_agent.py'
    )
    self.assertTrue(swe_path.exists(), f'Missing swe_agent.py: {swe_path}')
    with (
        mock.patch.dict(sys.modules, fake_modules),
        mock.patch.object(
            sys,
            'path',
            [
                str(swe_path.parent),
                str(swe_path.parent.parent.parent),
                *sys.path,
            ],
        ),
    ):
      spec = importlib.util.spec_from_file_location(
          'swe_agent_tito_fixture', swe_path
      )
      module = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(module)
      agent = module.SWEAgent(format_model_response=True)
      env = _ToolFixtureEnv()
      engine, calls, tokenizer = self._collector(agent, env, tool=True)
      result = asyncio.run(engine.collect(mode='Token'))
    self.assertEqual((len(calls), len(tokenizer.encoded)), (3, 2))
    np.testing.assert_array_equal(
        result['conversation_tokens'],
        [30, 31, 91, 92, 40, 41, 42, 32, 91, 92, 43, 44, 33, 34, 91, 92],
    )
    np.testing.assert_array_equal(
        result['conversation_masks'],
        [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
    )
    env.close.assert_called_once()
    self._assert_training_consumer(result)

  def test_prompt_routed_experts_uses_prompt_length(
      self,
  ):
    agent, env = self._frozenlake()
    env.max_steps = 2
    tokenizer = _FreshTextTokenizer([[40, 41, 42]])
    parser = _FreshTextParser([91, 92])

    # Left-padded prompt tokens of length 5, with true prompt_length=3.
    padded_prompt = np.array([[0, 0, 10, 11, 12]], dtype=np.int32)
    # 3 unpadded prompt tokens + 2 assistant tokens -> 5 routed rows:
    # first 3 belong to prompt, last 2 belong to assistant.
    init_routed = np.arange(5 * 2 * 2, dtype=np.int16).reshape(5, 2, 2)
    # Turn 2: 2 assistant suffix tokens ([91, 92]) + 3 env tokens ([40, 41, 42])
    # + 2 new assistant tokens ([32, 33]) -> 7 routed rows.
    delta_routed = np.arange(100, 100 + 7 * 2 * 2, dtype=np.int16).reshape(
        7, 2, 2
    )
    outputs = [
        RolloutOutput(
            text=['```Right```'],
            logits=None,
            tokens=[np.array([30, 31], dtype=np.int32)],
            left_padded_prompt_tokens=padded_prompt,
            prompt_lengths=np.array([3], dtype=np.int32),
            logprobs=[np.array([-0.1, -0.2], dtype=np.float32)],
            routed_experts=[init_routed],
        ),
        RolloutOutput(
            text=['```Right```'],
            logits=None,
            tokens=[np.array([32, 33], dtype=np.int32)],
            left_padded_prompt_tokens=np.array(
                [[10, 11, 12, 30, 31, 91, 92, 40, 41, 42]], dtype=np.int32
            ),
            prompt_lengths=np.array([10], dtype=np.int32),
            logprobs=[np.array([-0.3, -0.4], dtype=np.float32)],
            routed_experts=[delta_routed],
        ),
    ]
    call_idx = 0

    def model_call(chat_input, env_arg, **kwargs):
      nonlocal call_idx
      del chat_input, env_arg, kwargs
      out = outputs[call_idx]
      call_idx += 1
      return out

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=model_call,
        tokenizer=tokenizer,
        chat_parser=parser,
    )
    result = asyncio.run(engine.collect(mode='Token'))
    # Prompt length is 3; conversation_tokens length is 2+2 (turn1+suffix) + 3 (env) + 2+2 (turn2+suffix) = 11.
    # Total routed_experts length must be 3 + 11 = 14.
    self.assertEqual(result['routed_experts'].shape, (14, 2, 2))
    np.testing.assert_array_equal(result['routed_experts'][:3], init_routed[:3])


class _FakeTokenizer:
  """Minimal deterministic tokenizer fake for engine integration tests."""

  def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
    del add_special_tokens
    return [30 + idx for idx, _ in enumerate(text.split())] or [30]

  def dedup_bos_ids(self, token_ids: list[int]) -> list[int]:
    return list(token_ids)


class _FakeChatParser:
  """Minimal deterministic chat parser fake for engine integration tests."""

  def parse(
      self,
      messages: list[dict[str, str]],
      add_generation_prompt: bool = False,
      is_first_msg: bool = False,
  ) -> str:
    del add_generation_prompt, is_first_msg
    return ' '.join(m['content'] for m in messages)

  def update_assistant_end_tokens(
      self, tokens: np.ndarray
  ) -> tuple[np.ndarray, int]:
    return packing.as_token_ids(tokens), 0


class _FakeDeviceArray:
  """Non-NumPy array-like object whose `__array__` tracks host copies."""

  def __init__(self, shape: tuple[int, ...]) -> None:
    self.shape = shape
    self.host_copy_calls = 0

  def __array__(self, dtype=None) -> np.ndarray:
    self.host_copy_calls += 1
    return np.ones(self.shape, dtype=dtype or np.int16)


class TrajectoryCollectEngineTitoIntegrationTest(parameterized.TestCase):
  """Regression tests for `TrajectoryCollectEngine` <-> TITO/R3 components."""

  def _make_agent_and_env(self):
    agent = mock.create_autospec(
        base_agent.ConversationAgentBase, instance=True
    )
    env = mock.create_autospec(base_environment.BaseTaskEnv, instance=True)
    traj = agent_types.Trajectory(task={'q': 'test'})
    history: list[dict[str, str]] = []
    agent.trajectory = traj
    agent.chat_completions = history

    def _update_from_model(resp: str):
      step = agent_types.Step(
          model_response=resp, action=agent_types.Action(action=['act'])
      )
      traj.steps.append(step)
      history.append({'role': 'assistant', 'content': resp})
      return step

    def _update_from_env(observation, reward, done, info):
      if traj.steps:
        traj.steps[-1].observation = observation
        traj.steps[-1].reward = reward
        traj.steps[-1].done = done
        traj.steps[-1].info = info
      history.append({'role': 'user', 'content': str(observation)})

    def _reset():
      traj.steps.clear()
      history.clear()

    agent.update_from_model.side_effect = _update_from_model
    agent.update_from_env.side_effect = _update_from_env
    agent.reset.side_effect = _reset
    agent.get_current_step.side_effect = (
        lambda: traj.steps[-1] if traj.steps else None
    )

    env.max_steps = 3
    env.task = {'q': 'test'}
    env.extra_kwargs = {}
    env.final_reward_fn = None
    env.reset.return_value = ('init_obs', {})
    env.step.side_effect = [
        ('obs1', 1.0, False, {}),
        ('obs2', 2.0, True, {}),
    ]
    return agent, env, traj

  def test_untracked_token_mode_preserves_assistant_turn_lengths(self):
    agent, env, _ = self._make_agent_and_env()
    outputs = [
        RolloutOutput(
            text=['r0'],
            logits=None,
            tokens=[np.array([10, 11], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            logprobs=None,
        ),
        RolloutOutput(
            text=['r1'],
            logits=None,
            tokens=[np.array([20, 21, 22], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            logprobs=None,
        ),
    ]
    output_iter = iter(outputs)

    def _model_call(chat, env_arg=None, **kwargs):
      del chat, env_arg, kwargs
      return next(output_iter)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=None,
        chat_parser=None,
    )
    result = asyncio.run(engine.collect(mode='Token'))
    self.assertEqual(result['assistant_turn_lengths'], [2, 3])
    self.assertEqual(engine._response_token_count, 5)

  def test_untracked_engine_preserves_routed_experts_steps_and_prefill_store(
      self,
  ):
    agent, env, _ = self._make_agent_and_env()
    r0 = np.full((3, 2, 2), 4, dtype=np.int16)
    r1 = np.full((2, 2, 2), 9, dtype=np.int16)
    outputs = [
        RolloutOutput(
            text=['r0'],
            logits=None,
            tokens=[np.array([10, 11], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            logprobs=None,
            routed_experts=[r0],
        ),
        RolloutOutput(
            text=['r1'],
            logits=None,
            tokens=[np.array([20], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            logprobs=None,
            routed_experts=[r1],
        ),
    ]
    seen_prompt_starts: list[int | None] = []
    output_iter = iter(outputs)

    def _model_call(chat, env_arg=None, **kwargs):
      del chat, env_arg
      seen_prompt_starts.append(kwargs.get('routed_experts_prompt_start'))
      return next(output_iter)

    store = in_memory_store.InMemoryTrajectoryStore()
    meta = converter_lib.create_trajectory_metadata(
        traj_id='untracked_r3',
        extra={'group_id': 'g1'},
    )
    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=None,
        chat_parser=None,
        trajectory_store=store,
        metadata=meta,
        store_routed_experts=True,
    )
    steps = asyncio.run(engine.collect(mode='Steps'))
    self.assertEqual(seen_prompt_starts, [None, 3])
    self.assertLen(steps, 2)
    np.testing.assert_array_equal(steps[0]['assistant_routed_experts'], r0)
    np.testing.assert_array_equal(steps[1]['assistant_routed_experts'], r1)
    stored = store.get_trajectories(['untracked_r3'])['untracked_r3']
    self.assertEqual(stored.steps[1].prefill_start, 0)
    self.assertEqual(stored.steps[3].prefill_start, 3)

  def test_untracked_engine_rejects_inconsistent_routed_experts(self):
    agent, env, _ = self._make_agent_and_env()
    outputs = iter([
        RolloutOutput(
            text=['r0'],
            logits=None,
            tokens=[np.array([10], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            logprobs=None,
            routed_experts=[np.ones((2, 2, 2), dtype=np.int16)],
        ),
        RolloutOutput(
            text=['r1'],
            logits=None,
            tokens=[np.array([20], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            logprobs=None,
            routed_experts=None,
        ),
    ])

    def _model_call(chat, env_arg=None, **kwargs):
      del chat, env_arg, kwargs
      return next(outputs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=None,
        chat_parser=None,
    )
    with self.assertRaisesRegex(ValueError, 'no routed_experts at turn 1'):
      asyncio.run(engine.collect(mode='Steps'))

  @parameterized.named_parameters(
      ('tracked_zero', 0, True),
      ('tracked_negative', -3, True),
      ('untracked_zero', 0, False),
  )
  def test_engine_tolerates_non_positive_max_response_length(
      self, max_response_length: int, tracked: bool
  ):
    agent, env, _ = self._make_agent_and_env()
    called = False

    def _model_call(chat, env_arg=None, **kwargs):
      nonlocal called
      del chat, env_arg, kwargs
      called = True
      raise AssertionError('model_call must not run when budget <= 0')

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        max_response_length=max_response_length,
        tokenizer=_FakeTokenizer() if tracked else None,
        chat_parser=_FakeChatParser() if tracked else None,
    )
    result = asyncio.run(engine.collect(mode='Token'))
    self.assertFalse(called)
    self.assertEqual(result['status'], 'MAX_CONTEXT_LIMIT_REACHED')
    self.assertEqual(result['assistant_turn_lengths'], [])

  @parameterized.named_parameters(
      ('echo_mismatch', [1, 10, 11, 999], 2, 'differs from recorded history'),
      ('missing_routed', [1, 10, 11, 30], None, 'no routed_experts at turn 1'),
      (
          'bad_routed_len',
          [1, 10, 11, 30],
          0,
          'Mismatch between captured env_routed_experts length',
      ),
  )
  def test_echo_and_routing_errors_do_not_mutate_agent_or_encode(
      self,
      turn1_echo: list[int],
      turn1_routed_len: int | None,
      err_regex: str,
  ):
    r0 = np.ones((3, 2, 2), dtype=np.int16)
    turn1_routed = (
        None
        if turn1_routed_len is None
        else np.ones((turn1_routed_len, 2, 2), dtype=np.int16)
    )
    agent, env, traj = self._make_agent_and_env()
    outputs = iter([
        RolloutOutput(
            text=['r0'],
            logits=None,
            tokens=[np.array([10, 11], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[r0],
        ),
        RolloutOutput(
            text=['r1'],
            logits=None,
            tokens=[np.array([20], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([turn1_echo], dtype=np.int32),
            prompt_lengths=np.array([len(turn1_echo)], dtype=np.int32),
            logprobs=[np.ones(1, dtype=np.float32)],
            routed_experts=(
                None if turn1_routed is None else [turn1_routed]
            ),
        ),
    ])

    def _model_call(chat, env_arg=None, **kwargs):
      del chat, env_arg, kwargs
      return next(outputs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=_FakeTokenizer(),
        chat_parser=_FakeChatParser(),
    )
    with mock.patch.object(
        router_replay_assembler.RouterReplayAssembler,
        'encode_pure',
        wraps=router_replay_assembler.RouterReplayAssembler.encode_pure,
        autospec=True,
    ) as spy_encode:
      with self.assertRaisesRegex(ValueError, err_regex):
        asyncio.run(engine.collect(mode='Token'))

    self.assertEqual(spy_encode.call_count, 1)
    self.assertEqual(agent.update_from_model.call_count, 1)
    self.assertLen(traj.steps, 1)
    self.assertLen(agent.chat_completions, 3)

  def test_commit_turn_validation_error_does_not_mutate_agent(self):
    agent, env, traj = self._make_agent_and_env()
    outputs = iter([
        RolloutOutput(
            text=['r0'],
            logits=None,
            tokens=[np.array([10, 11], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
        ),
        RolloutOutput(
            text=['r1'],
            logits=None,
            tokens=[np.array([20, 21], dtype=np.int32)],
            left_padded_prompt_tokens=np.array(
                [[1, 10, 11, 30]], dtype=np.int32
            ),
            prompt_lengths=np.array([4], dtype=np.int32),
            logprobs=[np.ones(1, dtype=np.float32)],  # shape (1,) != (2,)
        ),
    ])

    def _model_call(chat, env_arg=None, **kwargs):
      del chat, env_arg, kwargs
      return next(outputs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=_FakeTokenizer(),
        chat_parser=_FakeChatParser(),
    )
    with self.assertRaisesRegex(ValueError, 'sampled_logprobs shape'):
      asyncio.run(engine.collect(mode='Token'))

    self.assertEqual(agent.update_from_model.call_count, 1)
    self.assertLen(traj.steps, 1)
    self.assertLen(agent.chat_completions, 3)

  @parameterized.named_parameters(
      (
          'zero_copy_device_array',
          (0, 2, 2),
          'Mismatch between captured env_routed_experts length',
      ),
      ('zero_dim_rejected', (), 'at least 1 dimension'),
  )
  def test_tracked_routing_bounds_check_avoids_event_loop_copy(
      self, turn1_shape: tuple[int, ...], err_regex: str
  ):
    r0 = np.ones((3, 2, 2), dtype=np.int16)
    device_arr = _FakeDeviceArray(turn1_shape)
    agent, env, _ = self._make_agent_and_env()
    outputs = iter([
        RolloutOutput(
            text=['r0'],
            logits=None,
            tokens=[np.array([10, 11], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
            routed_experts=[r0],
        ),
        RolloutOutput(
            text=['r1'],
            logits=None,
            tokens=[np.array([20], dtype=np.int32)],
            left_padded_prompt_tokens=np.array(
                [[1, 10, 11, 30]], dtype=np.int32
            ),
            prompt_lengths=np.array([4], dtype=np.int32),
            logprobs=[np.ones(1, dtype=np.float32)],
            routed_experts=[device_arr],  # pyrefly: ignore[bad-argument-type]
        ),
    ])

    def _model_call(chat, env_arg=None, **kwargs):
      del chat, env_arg, kwargs
      return next(outputs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=_FakeTokenizer(),
        chat_parser=_FakeChatParser(),
    )
    with self.assertRaisesRegex(ValueError, err_regex):
      asyncio.run(engine.collect(mode='Token'))
    self.assertEqual(device_arr.host_copy_calls, 0)

  def test_init_defers_suffix_probe_and_validates_max_response_length(self):
    agent, env, _ = self._make_agent_and_env()
    parser = mock.Mock(spec=_FakeChatParser)
    parser.update_assistant_end_tokens.side_effect = lambda toks: (
        packing.as_token_ids(toks),
        0,
    )
    trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=lambda *a, **kw: None,  # pyrefly: ignore[bad-argument-type]
        tokenizer=_FakeTokenizer(),
        chat_parser=parser,
    )
    parser.update_assistant_end_tokens.assert_not_called()

    for bad_max_len in (True, False, 1.5, -1.5, '10'):
      with self.assertRaisesRegex(ValueError, 'max_response_length'):
        trajectory_collect_engine.TrajectoryCollectEngine(
            agent=agent,
            env=env,
            model_call=lambda *a, **kw: None,  # pyrefly: ignore[bad-argument-type]
            max_response_length=bad_max_len,  # pyrefly: ignore[bad-argument-type]
        )

  def test_tracked_turn_closes_suffix_even_when_assistant_msg_missing(self):
    agent, env, traj = self._make_agent_and_env()

    def _update_without_chat_append(resp: str):
      step = agent_types.Step(
          model_response=resp, action=agent_types.Action(action=['act'])
      )
      traj.steps.append(step)
      return step

    agent.update_from_model.side_effect = _update_without_chat_append
    env.step.side_effect = [('obs1', 1.0, False, {}), ('obs2', 2.0, True, {})]

    class _SuffixParser(_FakeChatParser):

      def update_assistant_end_tokens(
          self, tokens: np.ndarray
      ) -> tuple[np.ndarray, int]:
        arr = packing.as_token_ids(tokens)
        return np.concatenate([arr, np.array([99], dtype=np.int32)]), 1

    seen_prompts: list[np.ndarray | None] = []
    outputs = iter([
        RolloutOutput(
            text=['r0'],
            logits=None,
            tokens=[np.array([10, 11], dtype=np.int32)],
            left_padded_prompt_tokens=np.array([[1]], dtype=np.int32),
            prompt_lengths=np.array([1], dtype=np.int32),
            logprobs=[np.ones(2, dtype=np.float32)],
        ),
        RolloutOutput(
            text=['r1'],
            logits=None,
            tokens=[np.array([20], dtype=np.int32)],
            left_padded_prompt_tokens=np.array(
                [[1, 10, 11, 99, 30, 30]], dtype=np.int32
            ),
            prompt_lengths=np.array([6], dtype=np.int32),
            logprobs=[np.ones(1, dtype=np.float32)],
        ),
    ])

    def _model_call(chat, env_arg=None, **kwargs):
      del chat, env_arg
      seen_prompts.append(kwargs.get('prompt_token_ids'))
      return next(outputs)

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=agent,
        env=env,
        model_call=_model_call,
        tokenizer=_FakeTokenizer(),
        chat_parser=_SuffixParser(),
    )
    result = asyncio.run(engine.collect(mode='Token'))
    np.testing.assert_array_equal(seen_prompts[1], [1, 10, 11, 99, 30, 30])
    np.testing.assert_array_equal(
        result['conversation_tokens'], [10, 11, 99, 30, 30, 20, 99]
    )
    np.testing.assert_array_equal(
        result['conversation_masks'], [1, 1, 0, 0, 0, 1, 0]
    )


if __name__ == '__main__':
  absltest.main()
