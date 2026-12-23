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

"""Tests for `EpisodeRunner`."""

import asyncio
import dataclasses
import pathlib
import threading
import types
import unittest
from unittest import mock

from absl.testing import absltest
import jax.numpy as jnp
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.rl.agentic.agents import model_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.common import packing
from tunix.rl.common import train_common as rl_common
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import payload_builder
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import episode_runner
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import sampler_turn
from tunix.tests.rl import test_utils as mocks
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import file_store
from tunix.trajectory import in_memory_store
from tunix.trajectory import sql_store


class _MultiStepEnv(base_environment.BaseTaskEnv):

  def _initial_observation(self):
    return {"observation": "start"}

  def _step_impl(self, action):
    return base_environment.EnvStepResult(
        observation={"observation": "step"},
        reward=1.0,
        done=False,
        info={},
    )


class _RecordingParser:

  def __init__(self):
    self.calls = []

  def parse(
      self,
      messages=None,
      add_generation_prompt=False,
      is_first_msg=False,
      **kwargs,
  ):
    msgs = messages if messages is not None else kwargs.get("msgs")
    self.calls.append((msgs, add_generation_prompt, is_first_msg))
    return "PARSED"

  def update_assistant_end_tokens(self, tokens):
    return tokens, 0


class _MockTokenizer:

  def encode(self, text, add_special_tokens=False):
    del add_special_tokens
    return [ord(c) % 1000 for c in text] or [101]

  def dedup_bos_ids(self, tokens):
    return tokens


class _MockSampler(sampler_lib.Sampler):

  def __init__(self, token_lengths=None, routed_experts=None):
    self.sampled_requests = []
    self.released_routes = []
    self.token_lengths = token_lengths or [30, 20]
    self._call_count = 0
    self.routed_experts = routed_experts

  def release_route(self, route_key: str) -> None:
    self.released_routes.append(route_key)

  async def sample(self, req):
    self.sampled_requests.append(req)
    tok_len = (
        self.token_lengths[self._call_count]
        if self._call_count < len(self.token_lengths)
        else 10
    )
    self._call_count += 1
    tokens = np.arange(tok_len, dtype=np.int32)
    req_prompt = getattr(req, "prompt", None)
    prompt_token_ids = (
        np.asarray(req_prompt, dtype=np.int32)
        if isinstance(req_prompt, np.ndarray)
        else np.array([1, 2], dtype=np.int32)
    )
    return sampler_lib.SamplingResponse(
        request_id=getattr(req, "request_id", ""),
        text=f"action_{self._call_count}",
        token_ids=tokens,
        prompt_token_ids=prompt_token_ids,
        routed_experts=self.routed_experts,
    )


class _MockVllmSampler(sampler_lib.Sampler):

  def __init__(self):
    self.calls = []

  async def sample(self, req):
    self.calls.append(req)
    return sampler_lib.SamplingResponse(
        request_id=getattr(req, "request_id", ""),
        text="action_vllm",
        token_ids=np.array([10, 20], dtype=np.int32),
        prompt_token_ids=np.array([1, 2], dtype=np.int32),
    )


class BuildPromptTest(absltest.TestCase):

  def test_chat_messages_are_parsed(self):
    parser = _RecordingParser()
    msgs = [{"role": "user", "content": "hi"}]
    self.assertEqual(episode_runner._build_prompt(parser, msgs), "PARSED")
    self.assertEqual(parser.calls, [(msgs, True, True)])

  def test_string_prompt_passes_through(self):
    parser = _RecordingParser()
    self.assertEqual(episode_runner._build_prompt(parser, "raw"), "raw")
    self.assertEmpty(parser.calls)

  def test_no_parser_passes_through(self):
    msgs = [{"role": "user", "content": "hi"}]
    self.assertIs(episode_runner._build_prompt(None, msgs), msgs)


class EpisodeRunnerTest(absltest.TestCase):

  def test_max_response_length_extraction(self):
    sampler = _MockSampler()
    agent = mock.MagicMock()
    env = mock.MagicMock()
    tokenizer = _MockTokenizer()
    parser = _RecordingParser()

    req1 = datatypes.RolloutRequest(
        prompt_id="p1",
        max_response_length=512,
    )
    engine1 = episode_runner.EpisodeRunner(
        traj_id="t1",
        request=req1,
        sampler=sampler,
        env_client=env,
        agent=agent,
        tokenizer=tokenizer,
        chat_parser=parser,
        config=base_rollout.RolloutConfig(),
    )
    self.assertEqual(engine1.max_response_length, 512)

    # None when absent
    req2 = datatypes.RolloutRequest(prompt_id="p2")
    engine2 = episode_runner.EpisodeRunner(
        traj_id="t2",
        request=req2,
        sampler=sampler,
        env_client=env,
        agent=agent,
        tokenizer=tokenizer,
        chat_parser=parser,
        config=base_rollout.RolloutConfig(),
    )
    self.assertIsNone(engine2.max_response_length)

  def test_episode_options_are_forwarded_to_inner_engine(self):
    request = datatypes.RolloutRequest(
        prompt_id="p1",
        max_response_length=512,
    )
    agent = mock.MagicMock()
    agent.name = "agent"
    engine = episode_runner.EpisodeRunner(
        traj_id="t1",
        request=request,
        sampler=_MockSampler(),
        env_client=mock.MagicMock(),
        agent=agent,
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(
            episode_timeout=10800, overlong_filter=True
        ),
    )

    with mock.patch.object(
        episode_runner.rl_collect_engine, "TrajectoryCollectEngine"
    ) as inner_engine_cls:
      inner_engine_cls.return_value.collect = mock.AsyncMock(return_value={})
      asyncio.run(engine.run_episode())

    self.assertEqual(inner_engine_cls.call_args.kwargs["trajectory_id"], "t1")
    self.assertEqual(inner_engine_cls.call_args.kwargs["timeout"], 10800)
    self.assertTrue(inner_engine_cls.call_args.kwargs["overlong_filter"])

  def test_episode_timeout_invalid_raises_value_error(self):
    req = datatypes.RolloutRequest(prompt_id="p1")
    with self.assertRaises(ValueError):
      episode_runner.EpisodeRunner(
          traj_id="t1",
          request=req,
          sampler=_MockSampler(),
          env_client=mock.MagicMock(),
          agent=mock.MagicMock(),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(episode_timeout=0),
      )

  def test_dynamic_capping_of_max_tokens_across_turns(self):
    async def _run():
      sampler = _MockSampler(token_lengths=[30, 20])
      agent = model_agent.ModelAgent("test_agent")
      task = {"question": "2+2", "answer": "4"}
      env = _MultiStepEnv(task=task, max_steps=3)
      tokenizer = _MockTokenizer()
      parser = _RecordingParser()

      req = datatypes.RolloutRequest(
          prompt_id="p1",
          prompt="What is 2+2?",
          max_response_length=50,
      )
      engine = episode_runner.EpisodeRunner(
          traj_id="t1",
          request=req,
          sampler=sampler,
          env_client=env,
          agent=agent,
          tokenizer=tokenizer,
          chat_parser=parser,
          config=base_rollout.RolloutConfig(),
      )

      await engine.run_episode()
      self.assertTrue(engine.is_done)
      self.assertGreaterEqual(len(sampler.sampled_requests), 2)
      # Turn 1: remaining budget is 50.
      self.assertEqual(sampler.sampled_requests[0].max_tokens, 50)
      # Turn 1 generated 30 tokens, so Turn 2 remaining budget is 50 - 30 = 20.
      self.assertEqual(sampler.sampled_requests[1].max_tokens, 20)

    asyncio.run(_run())

  def test_run_episode_records_sampled_tokens_per_turn(self):
    async def _run():
      engine = episode_runner.EpisodeRunner(
          traj_id="t1",
          request=datatypes.RolloutRequest(
              prompt_id="p1",
              prompt="What is 2+2?",
              max_response_length=50,
          ),
          sampler=_MockSampler(token_lengths=[30, 20]),
          env_client=_MultiStepEnv(
              task={"question": "2+2", "answer": "4"}, max_steps=3
          ),
          agent=model_agent.ModelAgent("test_agent"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(overlong_filter=True),
      )
      return await engine.run_episode()

    with mock.patch.object(sampler_turn, "time") as mock_time:
      mock_time.perf_counter.side_effect = [10.0, 10.45, 20.0, 20.30]
      item = asyncio.run(_run())

    # The second turn uses up the response budget, so the overlong filter
    # zeroes the training mask; the per-turn lengths are recorded regardless.
    self.assertEqual(item.traj["status"], "MAX_CONTEXT_LIMIT_REACHED")
    self.assertFalse(np.any(item.traj["conversation_masks"]))
    self.assertEqual(item.traj["assistant_turn_lengths"], [30, 20])
    self.assertAlmostEqual(item.traj["sampler_time_s"], 0.75)

  def test_run_episode_records_sampler_time_on_timed_out_turn(self):
    never_set = asyncio.Event()

    class _SlowSecondTurnSampler(_MockSampler):

      async def sample(self, req):
        if self._call_count == 1:
          await never_set.wait()
        return await super().sample(req)

    async def _run():
      engine = episode_runner.EpisodeRunner(
          traj_id="t_timeout",
          request=datatypes.RolloutRequest(
              prompt_id="p1",
              prompt="What is 2+2?",
              max_response_length=50,
          ),
          sampler=_SlowSecondTurnSampler(token_lengths=[10, 10]),
          env_client=_MultiStepEnv(
              task={"question": "2+2", "answer": "4"}, max_steps=3
          ),
          agent=model_agent.ModelAgent("test_agent"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(episode_timeout=0.25),
      )
      return await engine.run_episode()

    with mock.patch.object(sampler_turn, "time") as mock_time:
      mock_time.perf_counter.side_effect = [1.0, 1.15, 2.0, 2.05]
      item = asyncio.run(_run())

    self.assertEqual(item.traj["status"], "TIMEOUT")
    self.assertEqual(item.traj["assistant_turn_lengths"], [10])
    self.assertAlmostEqual(item.traj["sampler_time_s"], 0.20)

  def _make_two_turn_runner(
      self, sampler: sampler_lib.Sampler
  ) -> episode_runner.EpisodeRunner:
    return episode_runner.EpisodeRunner(
        traj_id="t_paused",
        request=datatypes.RolloutRequest(
            prompt_id="p1",
            prompt="What is 2+2?",
            max_response_length=50,
        ),
        sampler=sampler,
        env_client=_MultiStepEnv(
            task={"question": "2+2", "answer": "4"}, max_steps=2
        ),
        agent=model_agent.ModelAgent("test_agent"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(episode_timeout=0.25),
    )

  def test_weight_sync_pause_does_not_count_against_episode_timeout(self):
    class _GatedSecondTurnSampler(_MockSampler):

      def __init__(self, started: asyncio.Event, release: asyncio.Event):
        super().__init__(token_lengths=[10, 10])
        self.started = started
        self.release = release

      async def sample(self, req):
        if self._call_count == 1:
          self.started.set()
          await self.release.wait()
        return await super().sample(req)

    async def _run():
      started = asyncio.Event()
      release = asyncio.Event()
      engine = self._make_two_turn_runner(
          _GatedSecondTurnSampler(started, release)
      )
      task = asyncio.create_task(engine.run_episode())
      await started.wait()
      # As `RolloutManager.pre_weight_sync` does while the sampler is frozen
      # mid-turn (`partial_rollout`).
      engine.pause()
      await asyncio.sleep(0.6)
      engine.resume()
      release.set()
      return await task

    item = asyncio.run(_run())

    self.assertEqual(item.traj["status"], "MAX_STEPS_REACHED")
    self.assertEqual(item.traj["assistant_turn_lengths"], [10, 10])

  def test_pause_before_run_episode_does_not_count_against_episode_timeout(
      self,
  ):
    async def _run():
      engine = self._make_two_turn_runner(
          _MockSampler(token_lengths=[10, 10])
      )
      # Paused before the inner engine exists; the first turn then waits at
      # the turn-boundary pause gate.
      engine.pause()
      task = asyncio.create_task(engine.run_episode())
      await asyncio.sleep(0.6)
      self.assertFalse(task.done())
      engine.resume()
      return await task

    item = asyncio.run(_run())

    self.assertEqual(item.traj["status"], "MAX_STEPS_REACHED")
    self.assertEqual(item.traj["assistant_turn_lengths"], [10, 10])

  def test_hung_first_turn_raises_episode_timeout(self):
    class _HungFirstTurnSampler(_MockSampler):

      async def sample(self, req):
        await asyncio.sleep(10)
        return await super().sample(req)

    engine = self._make_two_turn_runner(
        _HungFirstTurnSampler(token_lengths=[10, 10])
    )
    # `RolloutManager` turns the raise into a `TrajectoryError`, so the slot is
    # freed and the rollout is dropped as invalid.
    with self.assertRaisesRegex(
        asyncio.TimeoutError, "before the first model turn finished"
    ):
      asyncio.run(engine.run_episode())

  def test_run_episode_carries_sampler_topk_into_trajectory(self):
    class _TopKSampler(_MockSampler):

      async def sample(self, req):
        res = await super().sample(req)
        res.topk_token_ids = np.full(
            (len(res.token_ids), 2), self._call_count, dtype=np.int32
        )
        res.topk_logprobs = -res.topk_token_ids.astype(np.float32)
        return res

    engine = episode_runner.EpisodeRunner(
        traj_id="t1",
        request=datatypes.RolloutRequest(
            prompt_id="p1", prompt="2+2?", max_response_length=50
        ),
        sampler=_TopKSampler(token_lengths=[30, 20]),
        env_client=_MultiStepEnv(task={"question": "2+2"}, max_steps=3),
        agent=model_agent.ModelAgent("test_agent"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
    )
    traj = asyncio.run(engine.run_episode()).traj
    ids, logps = traj["old_topk_token_ids"], traj["old_topk_logprobs"]
    sampled = np.asarray(traj["conversation_masks"]) > 0
    expected = np.repeat([[1, 1], [2, 2]], [30, 20], axis=0)
    np.testing.assert_array_equal(ids[sampled], expected)
    np.testing.assert_array_equal(logps[sampled], -expected)

  def test_model_call_returns_routed_experts(self):
    async def _run():
      mock_routed = np.ones((10, 4, 8), dtype=np.int32)
      sampler = _MockSampler(routed_experts=mock_routed)
      req = datatypes.RolloutRequest(
          prompt_id="prompt_routed",
          prompt="test prompt",
          group_index=0,
      )
      mock_agent = mock.MagicMock()
      mock_agent.name = "test_agent"
      engine = episode_runner.EpisodeRunner(
          traj_id="traj_1",
          request=req,
          sampler=sampler,
          env_client=mock.MagicMock(),
          agent=mock_agent,
          tokenizer=mock.MagicMock(),
          chat_parser=mock.MagicMock(),
          config=base_rollout.RolloutConfig(),
      )

      with mock.patch(
          "tunix.rl.rollout.trajectory_collect_engine.TrajectoryCollectEngine"
      ) as mock_engine_cls:
        mock_instance = mock.AsyncMock()
        mock_instance.collect.return_value = {}
        mock_engine_cls.return_value = mock_instance

        await engine.run_episode()

        model_call = mock_engine_cls.call_args.kwargs["model_call"]
        output = await model_call("prompt text", env=mock.MagicMock())

      self.assertLen(sampler.sampled_requests, 1)
      self.assertIsNotNone(output.routed_experts)
      np.testing.assert_array_equal(output.routed_experts[0], mock_routed)

    asyncio.run(_run())

  def test_multiturn_episode_forwards_stable_route_key_and_releases(self):
    sampler = _MockSampler(token_lengths=[10, 10, 10])
    req = datatypes.RolloutRequest(
        prompt="multi turn",
        prompt_id="p_mt",
        group_index=0,
        max_turns=3,
        max_response_length=128,
    )
    def _make_engine():
      return episode_runner.EpisodeRunner(
          traj_id="traj_mt_sticky",
          request=req,
          sampler=sampler,
          env_client=_MultiStepEnv(
              task={"question": "mt", "answer": "ok"}, max_steps=3
          ),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(episode_timeout=10.0),
      )

    engine_a = _make_engine()
    engine_b = _make_engine()
    asyncio.run(engine_a.run_episode())

    keys_a = [r.route_key for r in sampler.sampled_requests]
    req_ids_a = [r.request_id for r in sampler.sampled_requests]
    self.assertLen(keys_a, 3)
    self.assertLen(set(keys_a), 1)
    self.assertStartsWith(keys_a[0], "traj_mt_sticky#")
    self.assertEqual(
        req_ids_a,
        [f"{keys_a[0]}:t0:a0", f"{keys_a[0]}:t1:a0", f"{keys_a[0]}:t2:a0"],
    )
    self.assertEqual(sampler.released_routes, [keys_a[0]])

    # A concurrent runner sharing the same traj_id gets a distinct route_key
    # and disjoint per-turn request_ids.
    sampler.sampled_requests.clear()
    sampler.released_routes.clear()
    asyncio.run(engine_b.run_episode())
    keys_b = [r.route_key for r in sampler.sampled_requests]
    req_ids_b = [r.request_id for r in sampler.sampled_requests]
    self.assertNotEqual(keys_b[0], keys_a[0])
    self.assertEqual(
        req_ids_b,
        [f"{keys_b[0]}:t0:a0", f"{keys_b[0]}:t1:a0", f"{keys_b[0]}:t2:a0"],
    )
    self.assertTrue(set(req_ids_a).isdisjoint(req_ids_b))
    self.assertEqual(sampler.released_routes, [keys_b[0]])

  def test_run_episode_releases_route_on_sampler_error(self):
    sampler = _MockSampler()
    sampler.sample = mock.AsyncMock(side_effect=RuntimeError("sampler boom"))
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_err",
        request=datatypes.RolloutRequest(
            prompt="2+2", prompt_id="p_err", max_turns=1, max_response_length=32
        ),
        sampler=sampler,
        env_client=_MultiStepEnv(
            task={"question": "2+2", "answer": "4"}, max_steps=1
        ),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(episode_timeout=10.0),
    )
    with self.assertRaisesRegex(RuntimeError, "sampler boom"):
      asyncio.run(engine.run_episode())
    sent_key = sampler.sample.call_args.args[0].route_key
    self.assertStartsWith(sent_key, "traj_err#")
    self.assertEqual(sampler.released_routes, [sent_key])


class _RecordingSampler:

  def __init__(self):
    self.seen_max_tokens = []
    self.seen_routed_experts_prompt_starts = []

  async def sample(self, sampling_req):
    self.seen_max_tokens.append(sampling_req.max_tokens)
    self.seen_routed_experts_prompt_starts.append(
        sampling_req.routed_experts_prompt_start
    )
    return sampler_lib.SamplingResponse(
        request_id=getattr(sampling_req, "request_id", "req"),
        text="FINAL_ANSWER: 4",
        prompt_token_ids=np.asarray([1, 2, 3], dtype=np.int32),
        token_ids=np.asarray([4, 5], dtype=np.int32),
        logprobs=np.asarray([0.0, 0.0], dtype=np.float32),
    )


class _FakeInnerEngine:

  next_max_generation_steps = None
  next_routed_experts_prompt_start = 0

  def __init__(self, *, model_call, env, **kwargs):
    del kwargs
    self._model_call = model_call
    self._env = env

  async def collect(self, mode="Trajectory"):
    del mode
    await self._model_call(
        [{"role": "user", "content": "hi"}],
        self._env,
        max_generation_steps=self.next_max_generation_steps,
        routed_experts_prompt_start=self.next_routed_experts_prompt_start,
    )
    return {
        "conversation_text": "",
        "prompt_tokens": np.asarray([1, 2, 3], dtype=np.int32),
        "conversation_tokens": np.array([], dtype=np.int32),
        "conversation_masks": np.array([], dtype=np.float32),
        "old_logprobs": np.array([], dtype=np.float32),
        "trajectory_reward": 0.0,
        "status": "COMPLETED",
        "policy_versions": [0],
    }


class RunEpisodeSamplingParamsTest(absltest.TestCase):

  def _make_runner(self, max_tokens_to_generate: int):
    request = datatypes.RolloutRequest(
        request_id="req_0",
        prompt="What is 2+2?",
        prompt_id="prompt_0",
        group_index=0,
    )
    return episode_runner.EpisodeRunner(
        traj_id=request.traj_id,
        request=request,
        sampler=_RecordingSampler(),
        env_client=object(),
        agent=mocks.MockAgent(),
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=base_rollout.RolloutConfig(
            max_tokens_to_generate=max_tokens_to_generate
        ),
    )

  def _run_with_inner_budget(
      self, engine, max_generation_steps, routed_experts_prompt_start=0
  ):
    _FakeInnerEngine.next_max_generation_steps = max_generation_steps
    _FakeInnerEngine.next_routed_experts_prompt_start = (
        routed_experts_prompt_start
    )
    with unittest.mock.patch.object(
        episode_runner.rl_collect_engine,
        "TrajectoryCollectEngine",
        _FakeInnerEngine,
    ):
      asyncio.run(engine.run_episode())

  def test_run_episode_uses_config_max_tokens_when_unbounded(self):
    engine = self._make_runner(max_tokens_to_generate=123)
    self._run_with_inner_budget(engine, None)
    self.assertEqual(engine.sampler.seen_max_tokens, [123])

  def test_run_episode_uses_inner_budget_below_config_max_tokens(self):
    engine = self._make_runner(max_tokens_to_generate=123)
    self._run_with_inner_budget(engine, 17)
    self.assertEqual(engine.sampler.seen_max_tokens, [17])

  def test_run_episode_caps_inner_budget_at_config_max_tokens(self):
    engine = self._make_runner(max_tokens_to_generate=123)
    self._run_with_inner_budget(engine, 500)
    self.assertEqual(engine.sampler.seen_max_tokens, [123])

  def test_run_episode_forwards_routed_experts_prompt_start(self):
    engine = self._make_runner(max_tokens_to_generate=123)
    self._run_with_inner_budget(engine, None, routed_experts_prompt_start=5)
    self.assertEqual(engine.sampler.seen_routed_experts_prompt_starts, [5])


class ConvertTrajectoryItemTest(absltest.TestCase):

  def test_convert_to_trajectory_returns_trajectory_item(self):
    request = datatypes.RolloutRequest(
        request_id="req_test",
        prompt="hello",
        prompt_id="prompt_test",
        group_index=2,
        target_policy_version=5,
        metadata={"custom_key": "custom_val"},
    )
    engine = episode_runner.EpisodeRunner(
        traj_id=request.traj_id,
        request=request,
        sampler=_RecordingSampler(),
        env_client=object(),
        agent=mocks.MockAgent(),
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=base_rollout.RolloutConfig(return_logprobs=True),
    )

    rl_traj = {
        "conversation_text": [
            {"role": "system", "content": "you are a helpful assistant"},
            {"role": "user", "content": "the prompt must not be scored"},
            {"role": "assistant", "content": "first step second step"},
        ],
        "prompt_tokens": np.array([1, 2, 3], dtype=np.int32),
        "conversation_tokens": np.array([10, 11, 12], dtype=np.int32),
        "conversation_masks": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        "old_logprobs": np.array([-0.1, -0.2, -0.3], dtype=np.float32),
        "trajectory_reward": 2.5,
        "status": "COMPLETED",
        "policy_versions": [5],
    }

    item = engine._convert_to_trajectory(rl_traj)
    self.assertIsInstance(item, datatypes.TrajectoryItem)
    self.assertEqual(item.prompt_id, "prompt_test")
    self.assertEqual(item.group_index, 2)
    self.assertEqual(item.policy_versions, [5])
    self.assertEqual(item.metadata.get("custom_key"), "custom_val")
    np.testing.assert_array_equal(item.prompt_tokens, [1, 2, 3])
    np.testing.assert_array_equal(item.conversation_tokens, [10, 11, 12])
    np.testing.assert_array_equal(item.conversation_masks, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(item.old_logprobs, [-0.1, -0.2, -0.3])
    self.assertEqual(item.traj, rl_traj)
    # Episode data must live on `traj` only. Mirroring it into metadata let the
    # copy drift from the original and silently corrupted reward scoring.
    self.assertNotIn("text", item.metadata)
    self.assertNotIn("trajectory_reward", item.metadata)
    self.assertEqual(item.traj["trajectory_reward"], 2.5)
    self.assertEqual(
        datatypes.assistant_text(item.traj["conversation_text"]),
        "first step second step",
    )

  def test_assistant_text_concatenates_assistant_turns_only(self):
    conversation = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    self.assertEqual(datatypes.assistant_text(conversation), "a1a2")

  def test_assistant_text_passes_through_plain_string(self):
    self.assertEqual(
        datatypes.assistant_text("already rendered"), "already rendered"
    )

  def test_assistant_text_handles_empty_and_malformed_entries(self):
    self.assertEqual(datatypes.assistant_text([]), "")
    self.assertEqual(
        datatypes.assistant_text(
            [None, {"role": "assistant"}, {"role": "assistant", "content": "x"}]
        ),
        "x",
    )

  def test_convert_to_trajectory_with_env_tokens_and_masks(self):
    request = datatypes.RolloutRequest(
        request_id="req_multi",
        prompt="hello",
        prompt_id="prompt_multi",
        group_index=0,
        target_policy_version=1,
    )
    engine = episode_runner.EpisodeRunner(
        traj_id=request.traj_id,
        request=request,
        sampler=_RecordingSampler(),
        env_client=object(),
        agent=mocks.MockAgent(),
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=base_rollout.RolloutConfig(return_logprobs=True),
    )

    rl_traj = {
        "conversation_text": "assistant action final response",
        "prompt_tokens": np.array([1, 2], dtype=np.int32),
        "conversation_tokens": np.array([10, 11, 20, 21, 12], dtype=np.int32),
        "conversation_masks": np.array(
            [1.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32
        ),
        "old_logprobs": np.array(
            [-0.1, -0.2, 0.0, 0.0, -0.3], dtype=np.float32
        ),
        "trajectory_reward": 1.0,
        "status": "COMPLETED",
        "policy_versions": [1],
    }

    item = engine._convert_to_trajectory(rl_traj)
    np.testing.assert_array_equal(
        item.conversation_tokens, [10, 11, 20, 21, 12]
    )
    np.testing.assert_array_equal(
        item.conversation_masks, [1.0, 1.0, 0.0, 0.0, 1.0]
    )
    np.testing.assert_allclose(item.old_logprobs, [-0.1, -0.2, 0.0, 0.0, -0.3])

  def test_convert_to_trajectory_drops_logprobs_when_not_returned(self):
    request = datatypes.RolloutRequest(
        request_id="req", prompt_id="prompt", prompt="p"
    )
    engine = episode_runner.EpisodeRunner(
        traj_id=request.traj_id,
        request=request,
        sampler=_RecordingSampler(),
        env_client=object(),
        agent=mocks.MockAgent(),
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=base_rollout.RolloutConfig(return_logprobs=False),
    )
    item = engine._convert_to_trajectory({
        "prompt_tokens": np.array([1], dtype=np.int32),
        "conversation_tokens": np.array([10, 11], dtype=np.int32),
        "conversation_masks": np.array([1.0, 1.0], dtype=np.float32),
        "old_logprobs": np.zeros(2, dtype=np.float32),
    })
    self.assertIsNone(item.traj["old_logprobs"])

  def test_convert_to_trajectory_rejects_non_dict(self):
    request = datatypes.RolloutRequest(
        request_id="req_fallback",
        prompt="hello",
        prompt_id="prompt_fallback",
        group_index=1,
        target_policy_version=3,
    )
    engine = episode_runner.EpisodeRunner(
        traj_id=request.traj_id,
        request=request,
        sampler=_RecordingSampler(),
        env_client=object(),
        agent=mocks.MockAgent(),
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=base_rollout.RolloutConfig(),
    )
    mock_traj = types.SimpleNamespace(
        reward=1.5,
        status="COMPLETED",
        text="mock output",
    )
    with self.assertRaisesRegex(TypeError, "Expected rl_traj to be a dict"):
      engine._convert_to_trajectory(mock_traj)


class ResponseBudgetAnnotationTest(absltest.TestCase):
  """Covers the `clipped` / `raw_length` annotations on collected trajectories."""

  class _EosTokenizer(_MockTokenizer):
    eos_token_id = 7

  def _engine(self, max_response_length, tokenizer=None, eos_ids=(7,)):
    request = datatypes.RolloutRequest(
        prompt_id="p1",
        max_response_length=max_response_length,
    )
    return episode_runner.EpisodeRunner(
        traj_id="t1",
        request=request,
        sampler=_MockSampler(),
        env_client=mock.MagicMock(),
        agent=mock.MagicMock(),
        tokenizer=tokenizer or self._EosTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(eos_tokens=eos_ids),
    )

  def test_truncated_without_eos_is_clipped(self):
    engine = self._engine(max_response_length=4)
    traj = {"conversation_tokens": np.array([1, 2, 3, 4])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertTrue(metadata["clipped"])
    self.assertEqual(metadata["raw_length"], 4)
    self.assertNotIn("clipped", traj)
    self.assertNotIn("raw_length", traj)

  def test_budget_reached_but_ending_on_eos_is_not_clipped(self):
    # The boundary the metric hinges on: filling the budget is not truncation
    # if the model still emitted EOS as its final token.
    engine = self._engine(max_response_length=4)
    traj = {"conversation_tokens": np.array([1, 2, 3, 7])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertFalse(metadata["clipped"])
    self.assertEqual(metadata["raw_length"], 4)

  def test_short_response_is_not_clipped(self):
    engine = self._engine(max_response_length=8)
    traj = {"conversation_tokens": np.array([1, 2, 7])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertFalse(metadata["clipped"])
    self.assertEqual(metadata["raw_length"], 3)

  def test_overlong_response_clamps_raw_length(self):
    engine = self._engine(max_response_length=3)
    traj = {"conversation_tokens": np.array([1, 2, 3, 4, 5])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertTrue(metadata["clipped"])
    self.assertEqual(metadata["raw_length"], 3)

  def test_per_request_budget_overrides_program_default(self):
    # DistributedRLEngine lets a dataset item override max_response_length, so
    # the flag must follow the budget this request actually ran with rather
    # than any program-level default.
    tight = self._engine(max_response_length=4)
    loose = self._engine(max_response_length=64)
    tokens = np.array([1, 2, 3, 4])

    tight_meta = {}
    loose_meta = {}
    tight._annotate_response_budget({"conversation_tokens": tokens}, tight_meta)
    loose._annotate_response_budget({"conversation_tokens": tokens}, loose_meta)

    self.assertTrue(tight_meta["clipped"])
    self.assertFalse(loose_meta["clipped"])

  def test_configured_stop_token_ends_the_rollout_cleanly(self):
    # The case this metric exists to distinguish. A Qwen chat run launched with
    # --eos_tokens='<|im_end|>' terminates on that token, not on the
    # tokenizer's own EOS; scoring against the tokenizer default would call
    # every normal termination at the budget a truncation.
    engine = self._engine(max_response_length=4, eos_ids=[151645])
    traj = {"conversation_tokens": np.array([1, 2, 3, 151645])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertFalse(metadata["clipped"])
    self.assertEqual(metadata["raw_length"], 4)

  def test_configured_stop_set_replaces_the_tokenizer_default(self):
    # The sampler stops on the configured set only, so the tokenizer's EOS
    # (7 here) is just another token and does not end the rollout.
    engine = self._engine(max_response_length=4, eos_ids=[151645])
    traj = {"conversation_tokens": np.array([1, 2, 3, 7])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertTrue(metadata["clipped"])

  def test_any_member_of_the_stop_set_counts(self):
    engine = self._engine(max_response_length=4, eos_ids=[151643, 151645])
    traj = {"conversation_tokens": np.array([1, 2, 3, 151643])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertFalse(metadata["clipped"])

  def test_no_budget_leaves_trajectory_unannotated(self):
    engine = self._engine(max_response_length=None)
    traj = {"conversation_tokens": np.array([1, 2, 3])}
    metadata = {}

    with (
        mock.patch.object(
            episode_runner.logging,
            "_get_next_log_count_per_token",
            return_value=0,
        ),
        self.assertLogs(level="WARNING") as cm,
    ):
      engine._annotate_response_budget(traj, metadata)

    self.assertIn("no max_response_length", cm.output[0])
    self.assertNotIn("clipped", metadata)
    self.assertNotIn("raw_length", metadata)

  def test_non_positive_budget_leaves_trajectory_unannotated(self):
    # Scoring against a zero or negative budget would mark every rollout
    # clipped, which is worse than reporting nothing.
    for invalid_budget in (0, -1):
      engine = self._engine(max_response_length=invalid_budget)
      traj = {"conversation_tokens": np.array([1, 2, 3])}
      metadata = {}

      with (
          mock.patch.object(
              episode_runner.logging,
              "_get_next_log_count_per_token",
              return_value=0,
          ),
          self.assertLogs(level="WARNING") as cm,
      ):
        engine._annotate_response_budget(traj, metadata)

      self.assertIn("not a usable budget", cm.output[0])
      self.assertNotIn("clipped", metadata)
      self.assertNotIn("raw_length", metadata)

  def test_unset_eos_ids_leaves_trajectory_unannotated(self):
    # Even when the tokenizer exposes eos_token_id=7, the framework must not
    # force it when eos_ids is unset/None, because stop tokens are defined at
    # the recipe level (RolloutConfig.eos_tokens).
    engine = self._engine(
        max_response_length=4,
        tokenizer=self._EosTokenizer(),
        eos_ids=None,
    )
    traj = {"conversation_tokens": np.array([1, 2, 3, 7])}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertNotIn("clipped", metadata)
    self.assertNotIn("raw_length", metadata)

  def test_empty_response_is_annotated_as_zero_length(self):
    # A rollout that produced nothing still ran, and must keep its slot in the
    # group denominator; the agentic learner scores it as length 0, unclipped.
    engine = self._engine(max_response_length=4)
    traj = {"conversation_tokens": np.array([], dtype=np.int32)}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertFalse(metadata["clipped"])
    self.assertEqual(metadata["raw_length"], 0)

  def test_raw_length_counts_env_tokens_not_just_assistant_tokens(self):
    # Raw length spans the whole response. `conversation_masks` is the
    # assistant-only loss mask, covering 2 of these 5 tokens; deriving the
    # length from it instead would undercount multi-turn rollouts, which is
    # exactly what rollout/completion_length_mean already does.
    engine = self._engine(max_response_length=8)
    traj = {
        "conversation_tokens": np.array([1, 2, 3, 4, 5]),
        "conversation_masks": np.array([1, 1, 0, 0, 0]),
    }
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertEqual(metadata["raw_length"], 5)

  def test_missing_token_stream_leaves_trajectory_unannotated(self):
    engine = self._engine(max_response_length=4)
    traj = {}
    metadata = {}

    engine._annotate_response_budget(traj, metadata)

    self.assertNotIn("clipped", metadata)
    self.assertNotIn("raw_length", metadata)

  def test_convert_to_trajectory_annotates_metadata_without_mutating_traj(self):
    engine = self._engine(max_response_length=4)
    raw_traj = {"conversation_tokens": np.array([1, 2, 3, 4])}

    item = engine._convert_to_trajectory(raw_traj)

    self.assertTrue(item.metadata["clipped"])
    self.assertEqual(item.metadata["raw_length"], 4)
    self.assertTrue(item.clipped)
    self.assertEqual(item.raw_length, 4)
    self.assertNotIn("clipped", raw_traj)
    self.assertNotIn("raw_length", raw_traj)

  def test_response_budget_facts_helper(self):
    self.assertEqual(
        episode_runner.response_budget_facts([10, 20, 30], 4, {99}),
        (3, False),
    )
    self.assertEqual(
        episode_runner.response_budget_facts([10, 20, 30, 40], 4, {99}),
        (4, True),
    )
    self.assertEqual(
        episode_runner.response_budget_facts([10, 20, 30, 99], 4, {99}),
        (4, False),
    )
    self.assertEqual(
        episode_runner.response_budget_facts(
            np.array([1, 2, 3, 151645], dtype=np.int64), 4, {151643, 151645}
        ),
        (4, False),
    )
    self.assertEqual(
        episode_runner.response_budget_facts([1, 2, 3, 4, 5], 4, {99}),
        (4, True),
    )
    self.assertEqual(
        episode_runner.response_budget_facts([10, 20, 30, 40, 99], 4, {99}),
        (4, True),
    )
    self.assertEqual(
        episode_runner.response_budget_facts([10, 20, 30, 99, 108], 4, {99}),
        (4, True),
    )
    self.assertEqual(
        episode_runner.response_budget_facts([], 4, {99}),
        (0, False),
    )
    with self.assertRaises(ValueError):
      episode_runner.response_budget_facts([], 0, {99})
    with self.assertRaises(ValueError):
      episode_runner.response_budget_facts([1, 2], -1, {99})

  def test_convert_to_trajectory_preserves_routed_experts(self):
    request = datatypes.RolloutRequest(
        request_id="req_routed",
        prompt="hello",
        prompt_id="prompt_routed",
        group_index=0,
    )
    engine = episode_runner.EpisodeRunner(
        traj_id=request.traj_id,
        request=request,
        sampler=_RecordingSampler(),
        env_client=object(),
        agent=mocks.MockAgent(),
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=base_rollout.RolloutConfig(),
    )
    mock_routed = np.ones((10, 4, 8), dtype=np.int32)
    rl_traj = {
        "conversation_text": "step",
        "prompt_tokens": np.array([1, 2], dtype=np.int32),
        "conversation_tokens": np.array([10, 11], dtype=np.int32),
        "conversation_masks": np.array([1.0, 1.0], dtype=np.float32),
        "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
        "routed_experts": mock_routed,
        "trajectory_reward": 1.0,
        "status": "COMPLETED",
        "policy_versions": [1],
    }
    item = engine._convert_to_trajectory(rl_traj)
    self.assertNotIn("routed_experts", item.metadata)
    np.testing.assert_array_equal(item.traj["routed_experts"], mock_routed)
    np.testing.assert_array_equal(item.routed_experts, mock_routed)

  def test_multi_turn_token_continuity_passes_prompt_token_ids(self):
    class _TwoTurnEnv(base_environment.BaseTaskEnv):

      def __init__(self):
        super().__init__(task={"question": "q0"}, max_steps=2)
        self._step_idx = 0

      def _initial_observation(self):
        return "obs0"

      def _step_impl(self, action):
        self._step_idx += 1
        return base_environment.EnvStepResult(
            observation="obs1",
            reward=1.0,
            done=self._step_idx >= 2,
            info={},
        )

    class _TokenAwareSampler(sampler_lib.Sampler):

      def __init__(self):
        self.requests = []

      async def sample(self, req):
        self.requests.append(req)
        turn = len(self.requests)
        prompt_toks = (
            np.asarray(req.prompt, dtype=np.int32)
            if isinstance(req.prompt, np.ndarray)
            else np.array([10, 11], dtype=np.int32)
        )
        return sampler_lib.SamplingResponse(
            request_id=req.request_id,
            text=f"ans_{turn}",
            token_ids=np.array([20 + turn, 21 + turn], dtype=np.int32),
            prompt_token_ids=prompt_toks,
            logprobs=np.array([-0.1, -0.2], dtype=np.float32),
        )

    sampler = _TokenAwareSampler()
    parser = _RecordingParser()
    tokenizer = _MockTokenizer()
    agent = model_agent.ModelAgent("sys")
    env = _TwoTurnEnv()
    req = datatypes.RolloutRequest(
        prompt_id="p_tito",
        prompt="q0",
        max_response_length=64,
    )
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_tito",
        request=req,
        sampler=sampler,
        env_client=env,
        agent=agent,
        tokenizer=tokenizer,
        chat_parser=parser,
        config=base_rollout.RolloutConfig(),
    )
    item = asyncio.run(engine.run_episode())
    self.assertLen(sampler.requests, 2)
    # Turn 0 uses formatted string prompt from _build_prompt.
    self.assertIsInstance(sampler.requests[0].prompt, str)
    # Turn 1 bypasses _build_prompt and passes continuation token IDs directly.
    self.assertIsInstance(sampler.requests[1].prompt, np.ndarray)
    expected_env_tokens = np.asarray(tokenizer.encode("PARSED"), dtype=np.int32)
    expected_turn1_prompt = np.concatenate([
        np.array([10, 11], dtype=np.int32),
        np.array([21, 22], dtype=np.int32),
        expected_env_tokens,
    ])
    np.testing.assert_array_equal(
        sampler.requests[1].prompt, expected_turn1_prompt
    )
    np.testing.assert_array_equal(item.traj["prompt_tokens"], [10, 11])

  def test_partial_rollout_pins_turn1_cache_salt_and_tracks_policy_versions(
      self,
  ):
    class _TwoTurnEnv(base_environment.BaseTaskEnv):

      def __init__(self):
        super().__init__(task={"question": "q0"}, max_steps=2)
        self._step_idx = 0

      def _initial_observation(self):
        return "obs0"

      def _step_impl(self, action):
        self._step_idx += 1
        return base_environment.EnvStepResult(
            observation="obs1",
            reward=1.0,
            done=self._step_idx >= 2,
            info={},
        )

    current_policy_version = [2]

    class _VersionAdvancingSampler(sampler_lib.Sampler):

      def __init__(self):
        self.requests = []

      async def sample(self, req):
        self.requests.append(req)
        turn = len(self.requests)
        if turn == 1:
          # Simulate in-flight weight sync advancing policy version between
          # turns.
          current_policy_version[0] = 3
        prompt_toks = (
            np.asarray(req.prompt, dtype=np.int32)
            if isinstance(req.prompt, np.ndarray)
            else np.array([10, 11], dtype=np.int32)
        )
        return sampler_lib.SamplingResponse(
            request_id=req.request_id,
            text=f"ans_{turn}",
            token_ids=np.array([20 + turn, 21 + turn], dtype=np.int32),
            prompt_token_ids=prompt_toks,
            logprobs=np.array([-0.1, -0.2], dtype=np.float32),
        )

    sampler = _VersionAdvancingSampler()
    req = datatypes.RolloutRequest(
        prompt_id="p_partial",
        prompt="q0",
        target_policy_version=2,
        max_response_length=64,
    )
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_partial",
        request=req,
        sampler=sampler,
        env_client=_TwoTurnEnv(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(partial_rollout=True),
        policy_version_fn=lambda: current_policy_version[0],
    )
    item = asyncio.run(engine.run_episode())
    self.assertLen(sampler.requests, 2)
    # Both Turn 1 and Turn 2 must use the Turn-1 cache_salt ("policy_v2")
    self.assertEqual(sampler.requests[0].cache_salt, "policy_v2")
    self.assertEqual(sampler.requests[1].cache_salt, "policy_v2")
    # Per-turn history is recorded in policy_versions on item.traj (SSOT).
    self.assertEqual(item.policy_versions, [2, 3])
    self.assertNotIn("policy_version", item.traj)
    self.assertEqual(item.traj["policy_versions"], [2, 3])
    self.assertNotIn("policy_version", item.metadata)
    self.assertNotIn("policy_versions", item.metadata)

  def test_partial_rollout_handles_arbitrary_v_first_and_advancing_versions(
      self,
  ):
    class _ThreeTurnEnv(base_environment.BaseTaskEnv):

      def __init__(self):
        super().__init__(task={"question": "q0"}, max_steps=3)
        self._step_idx = 0

      def _initial_observation(self):
        return "obs0"

      def _step_impl(self, action):
        self._step_idx += 1
        return base_environment.EnvStepResult(
            observation=f"obs{self._step_idx}",
            reward=1.0,
            done=self._step_idx >= 3,
            info={},
        )

    # Turn 0 starts at arbitrary v_first=42, Turn 1 advances to 45, Turn 2
    # advances to 48.
    turn_versions = [42, 45, 48]
    current_policy_version = [turn_versions[0]]

    class _DynamicVersionSampler(sampler_lib.Sampler):

      def __init__(self):
        self.requests = []

      async def sample(self, req):
        self.requests.append(req)
        turn = len(self.requests)
        if turn < len(turn_versions):
          current_policy_version[0] = turn_versions[turn]
        prompt_toks = (
            np.asarray(req.prompt, dtype=np.int32)
            if isinstance(req.prompt, np.ndarray)
            else np.array([10, 11], dtype=np.int32)
        )
        return sampler_lib.SamplingResponse(
            request_id=req.request_id,
            text=f"ans_{turn}",
            token_ids=np.array([20 + turn, 21 + turn], dtype=np.int32),
            prompt_token_ids=prompt_toks,
            logprobs=np.array([-0.1, -0.2], dtype=np.float32),
        )

    sampler = _DynamicVersionSampler()
    req = datatypes.RolloutRequest(
        prompt_id="p_arbitrary_start",
        prompt="q0",
        target_policy_version=42,
        max_response_length=64,
    )
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_arbitrary_start",
        request=req,
        sampler=sampler,
        env_client=_ThreeTurnEnv(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(partial_rollout=True),
        policy_version_fn=lambda: current_policy_version[0],
    )
    item = asyncio.run(engine.run_episode())
    self.assertEqual(item.traj["policy_versions"], [42, 45, 48])
    self.assertEqual(item.policy_versions, [42, 45, 48])
    self.assertNotIn("policy_version", item.traj)
    self.assertNotIn("policy_version", item.metadata)

  def test_convert_to_trajectory_preserves_store_recovered_step_versions(self):
    request = datatypes.RolloutRequest(
        request_id="req_recovered",
        prompt="hello",
        prompt_id="prompt_recovered",
        group_index=0,
        target_policy_version=46,
    )
    engine = episode_runner.EpisodeRunner(
        traj_id=request.traj_id,
        request=request,
        sampler=_RecordingSampler(),
        env_client=object(),
        agent=mocks.MockAgent(),
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=base_rollout.RolloutConfig(),
    )
    # Resumed worker invocation only observed Turn 2 live (v=46), while
    # step-backed rl_traj["policy_versions"] carries pre-crash turns [42, 43]
    # restored from TrajectoryStore plus live turn [46].
    rl_traj = {
        "conversation_text": "recovered rollout",
        "prompt_tokens": np.array([1, 2], dtype=np.int32),
        "conversation_tokens": np.array([10, 11], dtype=np.int32),
        "conversation_masks": np.array([1.0, 1.0], dtype=np.float32),
        "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
        "trajectory_reward": 1.0,
        "status": "COMPLETED",
        "policy_versions": [42, 43, 46],
    }
    item = engine._convert_to_trajectory(rl_traj)
    self.assertEqual(item.traj["policy_versions"], [42, 43, 46])
    self.assertEqual(item.policy_versions, [42, 43, 46])
    self.assertNotIn("policy_version", item.traj)
    self.assertNotIn("policy_version", item.metadata)

  def test_pause_blocks_model_call_until_resume(self):
    async def _run():
      sampler = _MockVllmSampler()
      req = datatypes.RolloutRequest(
          prompt_id="p_pause",
          prompt="q0",
      )
      mock_agent = mock.MagicMock()
      mock_agent.name = "test_agent"
      engine = episode_runner.EpisodeRunner(
          traj_id="traj_pause",
          request=req,
          sampler=sampler,
          env_client=mock.MagicMock(),
          agent=mock_agent,
          tokenizer=mock.MagicMock(),
          chat_parser=mock.MagicMock(),
          config=base_rollout.RolloutConfig(),
      )
      with mock.patch(
          "tunix.rl.rollout.trajectory_collect_engine.TrajectoryCollectEngine"
      ) as mock_engine_cls:
        mock_instance = mock.AsyncMock()
        mock_instance.collect.return_value = {}
        mock_engine_cls.return_value = mock_instance
        await engine.run_episode()
        model_call = mock_engine_cls.call_args.kwargs["model_call"]

        engine.pause()
        self.assertTrue(engine.is_paused)
        call_task = asyncio.create_task(model_call("prompt text"))
        await asyncio.sleep(0.02)
        self.assertFalse(call_task.done())
        self.assertEmpty(sampler.calls)

        engine.resume()
        self.assertFalse(engine.is_paused)
        await call_task
        self.assertLen(sampler.calls, 1)

    asyncio.run(_run())


class RolloutCompactRoutedExpertsEncodingTest(absltest.TestCase):
  """Tests rollout-stage compact uint8/uint10 encoding of routed_experts."""

  def _make_single_turn_env(self):
    class _SingleTurnEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return {"observation": "start"}

      def _step_impl(self, action):
        del action
        return base_environment.EnvStepResult(
            observation={"observation": "done"},
            reward=1.0,
            done=True,
            info={},
        )

    return _SingleTurnEnv(task={"question": "q0", "answer": "a0"}, max_steps=1)

  def test_runner_init_validates_routed_experts_encode_config(self):
    req = datatypes.RolloutRequest(prompt_id="p0", prompt="hi")
    with self.assertRaisesRegex(
        ValueError, "routed_experts_encode_mode must be one of"
    ):
      episode_runner.EpisodeRunner(
          traj_id="t0",
          request=req,
          sampler=_MockSampler(),
          env_client=mock.MagicMock(),
          agent=mock.MagicMock(),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(
              routed_experts_encode_mode="bad_mode"
          ),
      )
    for bad_num in (0, -2, True, False):
      with self.assertRaisesRegex(
          ValueError, "routed_experts_num_experts must be a positive int"
      ):
        episode_runner.EpisodeRunner(
            traj_id="t0",
            request=req,
            sampler=_MockSampler(),
            env_client=mock.MagicMock(),
            agent=mock.MagicMock(),
            tokenizer=_MockTokenizer(),
            chat_parser=_RecordingParser(),
            config=base_rollout.RolloutConfig(
                routed_experts_num_experts=bad_num
            ),
        )

  def test_run_episode_encodes_routed_experts_in_rollout_and_preserves_store(
      self,
  ):
    # Prompt has 2 tokens ([1, 2]), response has 3 tokens ([0, 1, 2]), so
    # total_len = 5 and sampler returns 4 R3 steps [4, 2, 4] (2 prefill + 2
    # decode tokens; final generated token is padded with -1 by collect()).
    raw_routed_steps = np.array(
        [
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            [[8, 9, 10, 11], [12, 13, 14, 15]],
            [[16, 17, 18, 19], [20, 21, 22, 23]],
            [[24, 25, 26, 27], [28, 29, 30, 31]],
        ],
        dtype=np.int16,
    )
    expected_full_routed = np.concatenate(
        [raw_routed_steps, np.full((1, 2, 4), -1, dtype=np.int16)], axis=0
    )
    req = datatypes.RolloutRequest(
        prompt_id="p_routed",
        prompt="What is 2+2?",
        group_index=0,
        max_response_length=16,
    )

    # 1. Default mode="auto" with max_val=31 <= 254 produces compact 3D uint8
    # both on TrajectoryItem.routed_experts and in TrajectoryStore's per-turn
    # prefill_routed_experts.
    store = in_memory_store.InMemoryTrajectoryStore()
    engine_u8 = episode_runner.EpisodeRunner(
        traj_id="traj_u8",
        request=req,
        sampler=_MockSampler(
            token_lengths=[3], routed_experts=raw_routed_steps
        ),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(store_routed_experts=True),
        trajectory_store=store,
    )
    item_u8 = asyncio.run(engine_u8.run_episode())
    self.assertEqual(item_u8.routed_experts.dtype, np.uint8)
    self.assertEqual(item_u8.routed_experts.shape, (5, 2, 4))
    np.testing.assert_array_equal(
        packing.decode_routed_experts(item_u8.routed_experts, batched=False),
        expected_full_routed,
    )
    stored_trajs = store.get_trajectories(["traj_u8"])
    self.assertLen(stored_trajs, 1)
    # Step 1 is the TunixAgentStep containing prefill_routed_experts (2 prompt
    # tokens + 2 routed decode tokens).
    agent_steps = [
        s for s in stored_trajs["traj_u8"].steps if s.source.value == "agent"
    ]
    self.assertLen(agent_steps, 1)
    self.assertEqual(agent_steps[0].prefill_routed_experts.dtype, np.uint8)
    self.assertEqual(agent_steps[0].prefill_routed_experts.shape, (4, 2, 4))
    np.testing.assert_array_equal(
        packing.decode_routed_experts(
            agent_steps[0].prefill_routed_experts, batched=False
        ),
        raw_routed_steps,
    )

    # 2. Deterministic tier via routed_experts_num_experts=256 encodes into 4D
    # uint10 [T, L, K//4, 5] both in TrajectoryItem and TrajectoryStore.
    engine_u10 = episode_runner.EpisodeRunner(
        traj_id="traj_u10",
        request=req,
        sampler=_MockSampler(
            token_lengths=[3], routed_experts=raw_routed_steps
        ),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(
            store_routed_experts=True,
            routed_experts_encode_mode="auto",
            routed_experts_num_experts=256,
        ),
        trajectory_store=store,
    )
    item_u10 = asyncio.run(engine_u10.run_episode())
    self.assertEqual(item_u10.routed_experts.dtype, np.uint8)
    self.assertEqual(item_u10.routed_experts.shape, (5, 2, 1, 5))
    np.testing.assert_array_equal(
        packing.decode_routed_experts(item_u10.routed_experts, batched=False),
        expected_full_routed,
    )
    stored_u10 = store.get_trajectories(["traj_u10"])
    agent_steps_u10 = [
        s for s in stored_u10["traj_u10"].steps if s.source.value == "agent"
    ]
    self.assertEqual(agent_steps_u10[0].prefill_routed_experts.dtype, np.uint8)
    self.assertEqual(
        agent_steps_u10[0].prefill_routed_experts.shape, (4, 2, 1, 5)
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(
            agent_steps_u10[0].prefill_routed_experts, batched=False
        ),
        raw_routed_steps,
    )

    # 3. Explicit mode="int16" preserves 3D int16.
    engine_i16 = episode_runner.EpisodeRunner(
        traj_id="traj_i16",
        request=req,
        sampler=_MockSampler(
            token_lengths=[3], routed_experts=raw_routed_steps
        ),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(
            store_routed_experts=True, routed_experts_encode_mode="int16"
        ),
        trajectory_store=store,
    )
    item_i16 = asyncio.run(engine_i16.run_episode())
    self.assertEqual(item_i16.routed_experts.dtype, np.int16)
    self.assertEqual(item_i16.routed_experts.shape, (5, 2, 4))
    np.testing.assert_array_equal(item_i16.routed_experts, expected_full_routed)
    stored_i16 = store.get_trajectories(["traj_i16"])
    agent_steps_i16 = [
        s for s in stored_i16["traj_i16"].steps if s.source.value == "agent"
    ]
    self.assertEqual(agent_steps_i16[0].prefill_routed_experts.dtype, np.int16)
    np.testing.assert_array_equal(
        agent_steps_i16[0].prefill_routed_experts,
        raw_routed_steps,
    )

  def test_end_to_end_rollout_encoded_to_adapter_and_assemblers(self):
    raw_g0 = np.array(
        [
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            [[8, 9, 10, 11], [12, 13, 14, 15]],
            [[16, 17, 18, 19], [20, 21, 22, 23]],
            [[24, 25, 26, 27], [28, 29, 30, 31]],
        ],
        dtype=np.int16,
    )
    raw_g1 = np.array(
        [
            [[100, 101, 102, 103], [104, 105, 106, 107]],
            [[108, 109, 110, 111], [112, 113, 114, 115]],
            [[116, 117, 118, 119], [120, 121, 122, 123]],
            [[124, 125, 126, 127], [250, 251, 252, 254]],
        ],
        dtype=np.int16,
    )
    last_payloads = []
    for num_experts, expected_unbatched_shape, expected_batched_tail in (
        (255, (5, 2, 4), (2, 4)),
        (256, (5, 2, 1, 5), (2, 1, 5)),
    ):
      with self.subTest(num_experts=num_experts):
        items = []
        for g_idx, raw_routed in enumerate((raw_g0, raw_g1)):
          req = datatypes.RolloutRequest(
              prompt_id="p_e2e",
              prompt="What is 2+2?",
              group_index=g_idx,
              max_response_length=16,
          )
          engine = episode_runner.EpisodeRunner(
              traj_id=f"traj_g{g_idx}",
              request=req,
              sampler=_MockSampler(
                  token_lengths=[3], routed_experts=raw_routed
              ),
              env_client=self._make_single_turn_env(),
              agent=model_agent.ModelAgent("sys"),
              tokenizer=_MockTokenizer(),
              chat_parser=_RecordingParser(),
              config=base_rollout.RolloutConfig(
                  routed_experts_encode_mode="auto",
                  routed_experts_num_experts=num_experts,
              ),
          )
          items.append(asyncio.run(engine.run_episode()))
          self.assertEqual(
              items[-1].routed_experts.shape, expected_unbatched_shape
          )

        algo_cfg = algorithm_config.GRPOConfig(
            num_generations=2,
            use_rollout_logps=False,
            routed_experts_encode_mode="auto",
            routed_experts_num_experts=num_experts,
        )
        payloads = payload_builder.create_trainer_payloads(
            items, rewards=[0.0, 1.0], algo_config=algo_cfg
        )
        self.assertTrue(
            np.shares_memory(
                payloads[0].routed_experts, items[0].routed_experts
            )
        )
        self.assertTrue(
            np.shares_memory(
                payloads[1].routed_experts, items[1].routed_experts
            )
        )
        last_payloads = payloads

        # PaddedBatchAssembler
        padded_asm = batch_assembly.PaddedBatchAssembler(
            batch_size=2,
            num_generations=2,
            mini_batch_size=1,
            max_prompt_length=4,
            max_response_length=4,
            pad_id=0,
        )
        padded_batches = list(padded_asm.feed(payloads))
        self.assertLen(padded_batches, 1)
        pb = padded_batches[0].payload
        self.assertEqual(pb.routed_experts.dtype, np.uint8)
        self.assertEqual(
            pb.routed_experts.shape, (2, 8) + expected_batched_tail
        )
        decoded_pb = packing.decode_routed_experts(
            pb.routed_experts, batched=True
        )
        # Left-padded prompt (pad=2, prompt=2) + right-padded completion
        # (3, pad=1): valid R3 steps sit at indices 2..5 (4 steps), index 6 is
        # final token (-1).
        np.testing.assert_array_equal(decoded_pb[0, 2:6], raw_g0)
        np.testing.assert_array_equal(decoded_pb[1, 2:6], raw_g1)
        np.testing.assert_array_equal(decoded_pb[:, :2], -1)
        np.testing.assert_array_equal(decoded_pb[:, 6:], -1)

        # SequencePackedBatchAssembler
        packed_asm = batch_assembly.SequencePackedBatchAssembler(
            batch_size=1,
            num_generations=2,
            mini_batch_size=1,
            max_packed_len=16,
            pad_id=0,
            segment_alignment_boundary=1,
        )
        packed_batches = list(packed_asm.feed(payloads))
        self.assertLen(packed_batches, 1)
        sb = packed_batches[0].payload
        self.assertEqual(sb.routed_experts.dtype, np.uint8)
        self.assertEqual(
            sb.routed_experts.shape, (1, 16) + expected_batched_tail
        )
        decoded_sb = packing.decode_routed_experts(
            sb.routed_experts, batched=True
        )
        # Sequence 0 occupies [0..4] (5 tokens; first 4 have R3 routing, token 4
        # is final token with -1). Sequence 1 occupies [5..9] (first 4 at 5..8).
        np.testing.assert_array_equal(decoded_sb[0, 0:4], raw_g0)
        np.testing.assert_array_equal(decoded_sb[0, 4], -1)
        np.testing.assert_array_equal(decoded_sb[0, 5:9], raw_g1)
        np.testing.assert_array_equal(decoded_sb[0, 9:], -1)

    # Mixed fleet: one int16 item + one uint8 item widens losslessly to int16.
    full_g0 = np.concatenate(
        [raw_g0, np.full((1, 2, 4), -1, dtype=np.int16)], axis=0
    )
    full_g1 = np.concatenate(
        [raw_g1, np.full((1, 2, 4), -1, dtype=np.int16)], axis=0
    )
    payloads_mixed = [
        dataclasses.replace(last_payloads[0], routed_experts=full_g0),
        dataclasses.replace(
            last_payloads[1],
            routed_experts=packing.encode_routed_experts(full_g1),
        ),
    ]
    packed_mixed_asm = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        num_generations=2,
        mini_batch_size=1,
        max_packed_len=16,
        pad_id=0,
        segment_alignment_boundary=1,
    )
    mixed_batch = list(packed_mixed_asm.feed(payloads_mixed))[0].payload
    self.assertEqual(mixed_batch.routed_experts.dtype, np.int16)
    np.testing.assert_array_equal(mixed_batch.routed_experts[0, 0:4], raw_g0)
    np.testing.assert_array_equal(mixed_batch.routed_experts[0, 5:9], raw_g1)

  def test_run_episode_strips_binary_env_config_from_item_store_and_logger(
      self,
  ):
    class _PromptTaskEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return "Solve Q0"

      def _step_impl(self, action):
        del action
        return base_environment.EnvStepResult(
            observation="",
            reward=1.0,
            done=True,
            info={},
        )

    req = datatypes.RolloutRequest(
        prompt_id="p_gsm",
        prompt="",
        group_index=0,
        max_response_length=16,
        metadata={
            "question": "Q0",
            "answer": "0",
            "env_config": {
                "prompt": "Solve Q0",
                "verifier_bytes": b"\x80\xff",
            },
        },
    )
    with file_store.FileTrajectoryStore(
        self.create_tempdir().full_path
    ) as store:
      engine = episode_runner.EpisodeRunner(
          traj_id="traj_bin",
          request=req,
          sampler=_MockSampler(token_lengths=[3]),
          env_client=_PromptTaskEnv(task={}, max_steps=1),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(),
          trajectory_store=store,
      )
      item = asyncio.run(engine.run_episode())
      store.flush()
      stored = store.get_trajectories(["traj_bin"])

    self.assertNotIn("env_config", item.metadata)
    self.assertEqual(item.metadata["question"], "Q0")
    self.assertEqual(item.metadata["answer"], "0")
    self.assertEqual(req.metadata["env_config"]["verifier_bytes"], b"\x80\xff")
    self.assertLen(stored, 1)
    self.assertEqual(
        stored["traj_bin"].extra, {"question": "Q0", "answer": "0"}
    )
    config = base_rollout.RolloutConfig()
    self.assertEqual(
        stored["traj_bin"].hyperparams,
        {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "max_tokens_to_generate": config.max_tokens_to_generate,
        },
    )

  def test_multi_turn_trajectory_store_compression_and_jax_decode_parity(self):
    rng = np.random.default_rng(42)

    class _MultiStepTextEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return "start"

      def _step_impl(self, action):
        del action
        return base_environment.EnvStepResult(
            observation="env_feedback",
            reward=1.0,
            done=False,
            info={},
        )

    class _MultiTurnRoutedSampler(sampler_lib.Sampler):

      def __init__(self, asst_lengths, routed_per_turn):
        self._asst_lengths = asst_lengths
        self._routed_per_turn = routed_per_turn
        self._idx = 0

      async def sample(self, req):
        i = self._idx
        self._idx += 1
        req_prompt = getattr(req, "prompt", None)
        prompt_token_ids = (
            np.asarray(req_prompt, dtype=np.int32)
            if isinstance(req_prompt, np.ndarray)
            else np.asarray([ord(c) % 1000 for c in "PARSED"], dtype=np.int32)
        )
        return sampler_lib.SamplingResponse(
            request_id=getattr(req, "request_id", ""),
            text=f"turn_{i}",
            token_ids=np.arange(1, self._asst_lengths[i] + 1, dtype=np.int32),
            prompt_token_ids=prompt_token_ids,
            routed_experts=self._routed_per_turn[i],
        )

    prompt_len = 6
    env_len = 6
    asst_lengths = [128, 128, 113]
    step_lengths = [
        prompt_len + asst_lengths[0] - 1,
        1 + env_len + asst_lengths[1] - 1,
        1 + env_len + asst_lengths[2] - 1,
    ]

    def _collect_with_mode(
        encode_mode, store_backend, traj_id, routed_turns, num_experts
    ):
      req = datatypes.RolloutRequest(
          prompt_id="p_bench",
          prompt="Solve multi-turn task",
          group_index=0,
          max_response_length=512,
      )
      engine = episode_runner.EpisodeRunner(
          traj_id=traj_id,
          request=req,
          sampler=_MultiTurnRoutedSampler(asst_lengths, routed_turns),
          env_client=_MultiStepTextEnv(task={"q": "1"}, max_steps=3),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(
              store_routed_experts=True,
              routed_experts_encode_mode=encode_mode,
              routed_experts_num_experts=num_experts
              if encode_mode == "auto"
              else None,
          ),
          trajectory_store=store_backend,
      )
      return asyncio.run(engine.run_episode())

    for (
        model_label,
        num_layers,
        top_k,
        num_experts,
        expected_tier,
        expected_ratio,
    ) in (
        ("Qwen3-30B-A3B (E=128, K=8)", 48, 8, 128, "uint8", 0.50),
        ("DeepSeek-V2 (E=160, K=6)", 30, 6, 160, "uint8", 0.50),
        ("DeepSeek-V3 / Qwen3.5 (E=256, K=8)", 60, 8, 256, "uint10", 0.625),
        ("Large-MoE (E=512, K=8)", 60, 8, 512, "uint10", 0.625),
        ("Qwen3.5-397B-A17B (E=512, K=10)", 60, 10, 512, "uint10", 0.65),
    ):
      with self.subTest(model_label=model_label):
        routed_turns = [
            rng.integers(
                0, num_experts, size=(t_len, num_layers, top_k), dtype=np.int16
            )
            for t_len in step_lengths
        ]
        # Inject -1 (UNSET_ROUTED_EXPERT) at periodic slots for sentinel parity.
        routed_turns[0][0, ::4, :] = -1
        routed_turns[1][-1, ::3, -1] = -1

        tmp_root = pathlib.Path(self.create_tempdir().full_path)
        mem_i16 = in_memory_store.InMemoryTrajectoryStore()
        mem_cmp = in_memory_store.InMemoryTrajectoryStore()
        file_i16_dir = tmp_root / "file_i16"
        file_cmp_dir = tmp_root / "file_cmp"
        f_store_i16 = file_store.FileTrajectoryStore(root_dir=str(file_i16_dir))
        f_store_cmp = file_store.FileTrajectoryStore(root_dir=str(file_cmp_dir))
        sql_i16_db = tmp_root / "sql_i16.db"
        sql_cmp_db = tmp_root / "sql_cmp.db"
        s_store_i16 = sql_store.SqlTrajectoryStore(
            run_id="r1", db_url=f"sqlite:///{sql_i16_db}"
        )
        s_store_cmp = sql_store.SqlTrajectoryStore(
            run_id="r1", db_url=f"sqlite:///{sql_cmp_db}"
        )

        try:
          item_i16 = _collect_with_mode(
              "int16", mem_i16, "t_i16", routed_turns, num_experts
          )
          item_cmp = _collect_with_mode(
              "auto", mem_cmp, "t_cmp", routed_turns, num_experts
          )

          _collect_with_mode(
              "int16", f_store_i16, "t_f_i16", routed_turns, num_experts
          )
          f_store_i16.flush()

          _collect_with_mode(
              "auto", f_store_cmp, "t_f_cmp", routed_turns, num_experts
          )
          f_store_cmp.flush()

          _collect_with_mode(
              "int16", s_store_i16, "t_s_i16", routed_turns, num_experts
          )
          s_store_i16.flush()
          _collect_with_mode(
              "auto", s_store_cmp, "t_s_cmp", routed_turns, num_experts
          )
          s_store_cmp.flush()

          stored_f_i16 = f_store_i16.get_trajectories(["t_f_i16"])["t_f_i16"]
          stored_f_cmp = f_store_cmp.get_trajectories(["t_f_cmp"])["t_f_cmp"]

          stored_s_i16 = s_store_i16.get_trajectories(["t_s_i16"])["t_s_i16"]
          stored_s_cmp = s_store_cmp.get_trajectories(["t_s_cmp"])["t_s_cmp"]
        finally:
          f_store_i16.close()
          f_store_cmp.close()
          s_store_i16.close()
          s_store_cmp.close()

        # 1. Storage size measurements across InMemory, File (JSON), and SQLite.
        steps_i16 = [s for s in stored_f_i16.steps if s.source.value == "agent"]
        steps_cmp = [s for s in stored_f_cmp.steps if s.source.value == "agent"]
        self.assertLen(steps_cmp, 3)

        ram_bytes_i16 = sum(s.prefill_routed_experts.nbytes for s in steps_i16)
        ram_bytes_cmp = sum(s.prefill_routed_experts.nbytes for s in steps_cmp)
        self.assertAlmostEqual(
            ram_bytes_cmp / ram_bytes_i16, expected_ratio, places=4
        )

        file_bytes_i16 = sum(
            p.stat().st_size
            for p in (file_i16_dir / "traj_t_f_i16").glob("step*")
        )
        file_bytes_cmp = sum(
            p.stat().st_size
            for p in (file_cmp_dir / "traj_t_f_cmp").glob("step*")
        )
        self.assertGreater(file_bytes_cmp, 0)
        self.assertLess(file_bytes_cmp, file_bytes_i16)

        sql_bytes_i16 = len(
            stored_s_i16.model_dump_json(exclude_none=True).encode("utf-8")
        )
        sql_bytes_cmp = len(
            stored_s_cmp.model_dump_json(exclude_none=True).encode("utf-8")
        )
        self.assertLess(sql_bytes_cmp, sql_bytes_i16)
        sql_db_bytes_i16 = sql_i16_db.stat().st_size
        sql_db_bytes_cmp = sql_cmp_db.stat().st_size
        self.assertLess(sql_db_bytes_cmp, sql_db_bytes_i16)

        # 2. Bitwise parity on stored prefill_routed_experts (File & SQL).
        for idx, raw_turn in enumerate(routed_turns):
          self.assertEqual(
              packing.routed_experts_encoding(
                  steps_cmp[idx].prefill_routed_experts, batched=False
              ),
              expected_tier,
          )
          np.testing.assert_array_equal(
              packing.decode_routed_experts(
                  steps_cmp[idx].prefill_routed_experts, batched=False
              ),
              raw_turn,
          )
        steps_sql_cmp = [
            s for s in stored_s_cmp.steps if s.source.value == "agent"
        ]
        for idx, raw_turn in enumerate(routed_turns):
          np.testing.assert_array_equal(
              packing.decode_routed_experts(
                  steps_sql_cmp[idx].prefill_routed_experts, batched=False
              ),
              raw_turn,
          )

        # 3. Bitwise parity on converter.to_tunix_trajectory rehydration and
        # prefill-context vs decode-token stitching across multi-turn steps.
        rehydrated_i16 = converter_lib.to_tunix_trajectory(stored_f_i16)
        rehydrated_cmp = converter_lib.to_tunix_trajectory(stored_f_cmp)
        decoded_prompt = packing.decode_routed_experts(
            rehydrated_cmp.prompt_routed_experts, batched=False
        )
        np.testing.assert_array_equal(
            decoded_prompt, rehydrated_i16.prompt_routed_experts
        )
        np.testing.assert_array_equal(
            decoded_prompt, routed_turns[0][:prompt_len]
        )
        for turn_idx, (s_i16, s_cmp) in enumerate(
            zip(rehydrated_i16.steps, rehydrated_cmp.steps)
        ):
          decoded_asst = packing.decode_routed_experts(
              s_cmp.assistant_routed_experts, batched=False
          )
          np.testing.assert_array_equal(
              decoded_asst, s_i16.assistant_routed_experts
          )
          own_start = prompt_len if turn_idx == 0 else 1 + env_len
          if turn_idx < 2:
            # Non-final turn: decode prefix from turn_idx stitched with the
            # delayed final decode token prefilled in turn_idx + 1.
            expected_asst = np.concatenate(
                [
                    routed_turns[turn_idx][own_start:],
                    routed_turns[turn_idx + 1][:1],
                ],
                axis=0,
            )
          else:
            # Final turn: decode prefix from turn 2 (last token never
            # prefilled).
            expected_asst = routed_turns[turn_idx][own_start:]
          np.testing.assert_array_equal(decoded_asst, expected_asst)
          if s_i16.env_routed_experts is not None:
            decoded_env = packing.decode_routed_experts(
                s_cmp.env_routed_experts, batched=False
            )
            np.testing.assert_array_equal(decoded_env, s_i16.env_routed_experts)
            np.testing.assert_array_equal(
                decoded_env,
                routed_turns[turn_idx + 1][1 : 1 + env_len],
            )

        # 4. Bitwise parity on TrajectoryItem, BatchAssembly, JAX decode, and
        # direct bit-matching against original raw rollout router indices.
        raw_all_routed = np.concatenate(routed_turns, axis=0)
        decoded_item_routed = packing.decode_routed_experts(
            item_cmp.routed_experts, batched=False
        )
        np.testing.assert_array_equal(
            decoded_item_routed, item_i16.routed_experts
        )
        np.testing.assert_array_equal(decoded_item_routed[:-1], raw_all_routed)
        # Final unprefilled decode token of the trajectory is padded with -1.
        np.testing.assert_array_equal(decoded_item_routed[-1], -1)
        p_i16 = payload_builder.create_trainer_payloads(
            [item_i16, dataclasses.replace(item_i16, group_index=1)],
            rewards=[0.0, 1.0],
            algo_config=algorithm_config.GRPOConfig(
                num_generations=2, use_rollout_logps=False
            ),
        )
        p_cmp = payload_builder.create_trainer_payloads(
            [item_cmp, dataclasses.replace(item_cmp, group_index=1)],
            rewards=[0.0, 1.0],
            algo_config=algorithm_config.GRPOConfig(
                num_generations=2,
                use_rollout_logps=False,
                routed_experts_encode_mode="auto",
                routed_experts_num_experts=num_experts,
            ),
        )
        pad_asm_i16 = batch_assembly.PaddedBatchAssembler(
            batch_size=2,
            num_generations=2,
            mini_batch_size=1,
            max_prompt_length=16,
            max_response_length=400,
            pad_id=0,
        )
        pad_asm_cmp = batch_assembly.PaddedBatchAssembler(
            batch_size=2,
            num_generations=2,
            mini_batch_size=1,
            max_prompt_length=16,
            max_response_length=400,
            pad_id=0,
        )
        pad_payload_i16 = list(pad_asm_i16.feed(p_i16))[0].payload
        pad_payload_cmp = list(pad_asm_cmp.feed(p_cmp))[0].payload
        batch_i16 = pad_payload_i16.routed_experts
        batch_cmp = pad_payload_cmp.routed_experts
        jax_decoded_i16 = np.asarray(
            rl_common.decode_routed_experts_jax(jnp.asarray(batch_i16))
        )
        jax_decoded_cmp = np.asarray(
            rl_common.decode_routed_experts_jax(jnp.asarray(batch_cmp))
        )
        np.testing.assert_array_equal(jax_decoded_cmp, jax_decoded_i16)
        left_pad = 16 - prompt_len
        np.testing.assert_array_equal(
            jax_decoded_cmp[0, left_pad : left_pad + len(raw_all_routed)],
            raw_all_routed,
        )
        self.assertEqual(jax_decoded_cmp.shape[-2:], (num_layers, top_k))

        seq_asm_i16 = batch_assembly.SequencePackedBatchAssembler(
            batch_size=1,
            num_generations=2,
            mini_batch_size=1,
            max_packed_len=800,
            pad_id=0,
            segment_alignment_boundary=1,
        )
        seq_asm_cmp = batch_assembly.SequencePackedBatchAssembler(
            batch_size=1,
            num_generations=2,
            mini_batch_size=1,
            max_packed_len=800,
            pad_id=0,
            segment_alignment_boundary=1,
        )
        seq_batch_i16 = list(seq_asm_i16.feed(p_i16))[0].payload.routed_experts
        seq_batch_cmp = list(seq_asm_cmp.feed(p_cmp))[0].payload.routed_experts
        jax_seq_i16 = np.asarray(
            rl_common.decode_routed_experts_jax(jnp.asarray(seq_batch_i16))
        )
        jax_seq_cmp = np.asarray(
            rl_common.decode_routed_experts_jax(jnp.asarray(seq_batch_cmp))
        )
        np.testing.assert_array_equal(jax_seq_cmp, jax_seq_i16)
        np.testing.assert_array_equal(
            jax_seq_cmp[0, : len(raw_all_routed)], raw_all_routed
        )

    # 5. End-to-end rollout -> store -> batch assembly -> trainer JAX decode
    # with dynamic cross-turn tier promotion (num_experts=None: uint8 -> uint10)
    # for both K % 4 == 0 (K=8) and K % 4 != 0 (K=10).
    for promo_k in (8, 10):
      with self.subTest(dynamic_promotion_top_k=promo_k):
        promo_turns = [
            rng.integers(
                0, 128, size=(step_lengths[0], 16, promo_k), dtype=np.int16
            ),
            rng.integers(
                256, 512, size=(step_lengths[1], 16, promo_k), dtype=np.int16
            ),
            rng.integers(
                0, 64, size=(step_lengths[2], 16, promo_k), dtype=np.int16
            ),
        ]
        raw_promo_all = np.concatenate(promo_turns, axis=0)
        promo_store_i16 = in_memory_store.InMemoryTrajectoryStore()
        promo_store_cmp = in_memory_store.InMemoryTrajectoryStore()
        promo_i16 = _collect_with_mode(
            "int16", promo_store_i16, f"p_i16_{promo_k}", promo_turns, None
        )
        promo_cmp = _collect_with_mode(
            "auto", promo_store_cmp, f"p_cmp_{promo_k}", promo_turns, None
        )
        promo_payloads_i16 = payload_builder.create_trainer_payloads(
            [promo_i16, dataclasses.replace(promo_i16, group_index=1)],
            rewards=[0.0, 1.0],
            algo_config=algorithm_config.GRPOConfig(
                num_generations=2, use_rollout_logps=False
            ),
        )
        promo_payloads_cmp = payload_builder.create_trainer_payloads(
            [promo_cmp, dataclasses.replace(promo_cmp, group_index=1)],
            rewards=[0.0, 1.0],
            algo_config=algorithm_config.GRPOConfig(
                num_generations=2,
                use_rollout_logps=False,
                routed_experts_encode_mode="auto",
            ),
        )
        promo_seq_i16 = list(
            batch_assembly.SequencePackedBatchAssembler(
                batch_size=1,
                num_generations=2,
                mini_batch_size=1,
                max_packed_len=800,
                pad_id=0,
                segment_alignment_boundary=1,
            ).feed(promo_payloads_i16)
        )[0].payload.routed_experts
        promo_seq_cmp = list(
            batch_assembly.SequencePackedBatchAssembler(
                batch_size=1,
                num_generations=2,
                mini_batch_size=1,
                max_packed_len=800,
                pad_id=0,
                segment_alignment_boundary=1,
            ).feed(promo_payloads_cmp)
        )[0].payload.routed_experts
        jax_promo_i16 = np.asarray(
            rl_common.decode_routed_experts_jax(jnp.asarray(promo_seq_i16))
        )
        jax_promo_cmp = np.asarray(
            rl_common.decode_routed_experts_jax(jnp.asarray(promo_seq_cmp))
        )
        np.testing.assert_array_equal(jax_promo_cmp, jax_promo_i16)
        np.testing.assert_array_equal(
            jax_promo_cmp[0, : len(raw_promo_all)], raw_promo_all
        )

  def test_turn0_overlong_prompt_aborts_immediately_when_max_prompt_length_set(
      self,
  ):
    sample_calls = 0

    class _CountingPromptSampler:

      async def sample(self, sampling_requests):
        nonlocal sample_calls
        sample_calls += 1
        return sampler_lib.SamplingResponse(
            request_id=sampling_requests.request_id,
            text="TOOL_CALL: step1",
            prompt_token_ids=np.arange(12, dtype=np.int32),
            token_ids=np.array([101, 102], dtype=np.int32),
            logprobs=np.zeros(2, dtype=np.float32),
            routed_experts=np.zeros((14, 2, 4), dtype=np.int16),
        )

    engine = episode_runner.EpisodeRunner(
        traj_id="traj_overlong_prompt",
        request=datatypes.RolloutRequest(
            prompt="overlong",
            prompt_id="p_over",
            max_turns=3,
            max_response_length=32,
            stage_routed_experts=True,
        ),
        sampler=_CountingPromptSampler(),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(routed_experts_encode_mode="uint10"),
        max_prompt_length=8,
    )
    with self.assertRaisesRegex(ValueError, "Turn-0 prompt length"):
      asyncio.run(engine.run_episode())
    self.assertEqual(sample_calls, 1)

  def test_turn0_sampler_error_fails_episode_without_zero_prompt_fallback(self):
    sample_calls = 0
    seen_actions = []

    class _TrackingEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return {"observation": "start"}

      def _step_impl(self, action):
        seen_actions.append(action)
        return base_environment.EnvStepResult(
            observation={"observation": "next"},
            reward=1.0,
            done=False,
            info={},
        )

    class _Turn0FailingSampler(sampler_lib.Sampler):

      async def sample(self, req):
        nonlocal sample_calls
        sample_calls += 1
        return sampler_lib.SamplingResponse(
            request_id=getattr(req, "request_id", ""),
            text="",
            token_ids=np.zeros(0, dtype=np.int32),
            prompt_token_ids=np.zeros(0, dtype=np.int32),
            finish_reason="error",
            error=datatypes.ErrorInfo(
                error_type="RuntimeError",
                message="transient turn-0 vLLM error",
                retryable=True,
            ),
        )

    engine = episode_runner.EpisodeRunner(
        traj_id="traj_turn0_err",
        request=datatypes.RolloutRequest(
            prompt="solve task",
            prompt_id="p_turn0_err",
            max_turns=3,
            max_response_length=32,
        ),
        sampler=_Turn0FailingSampler(),
        env_client=_TrackingEnv(max_steps=3),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
    )
    with self.assertRaisesRegex(
        RuntimeError, "Sampler returned error \\(RuntimeError\\)"
    ):
      asyncio.run(engine.run_episode())
    self.assertEqual(sample_calls, 1)
    self.assertEmpty(seen_actions)
    self.assertEmpty(engine.agent.trajectory.steps)
    self.assertEqual(engine.agent.trajectory.status.name, "FAILED")

  def test_mid_episode_abort_and_error_finish_reason_fail_without_action(
      self,
  ):
    class _TrackingEnv(base_environment.BaseTaskEnv):

      def __init__(self, recorded_actions, **kwargs):
        super().__init__(**kwargs)
        self._recorded_actions = recorded_actions

      def _initial_observation(self):
        return {"observation": "start"}

      def _step_impl(self, action):
        self._recorded_actions.append(action)
        return base_environment.EnvStepResult(
            observation={"observation": "obs1"},
            reward=1.0,
            done=False,
            info={},
        )

    class _MidEpisodeAbortSampler(sampler_lib.Sampler):

      def __init__(self, finish_reason: str):
        self._calls = 0
        self._finish_reason = finish_reason

      async def sample(self, req):
        self._calls += 1
        if self._calls == 1:
          return sampler_lib.SamplingResponse(
              request_id=req.request_id,
              text="valid_turn0_action",
              token_ids=np.array([10, 11], dtype=np.int32),
              prompt_token_ids=np.array([1, 2, 3], dtype=np.int32),
              finish_reason="stop",
          )
        return sampler_lib.SamplingResponse(
            request_id=req.request_id,
            text="partial_aborted_action",
            token_ids=np.array([12, 13], dtype=np.int32),
            prompt_token_ids=np.asarray(req.prompt, dtype=np.int32),
            finish_reason=self._finish_reason,
            error=None,
        )

    for bad_finish_reason in ("abort", "ABORT", "error", "cancelled"):
      with self.subTest(finish_reason=bad_finish_reason):
        seen_actions = []
        engine = episode_runner.EpisodeRunner(
            traj_id=f"traj_mid_{bad_finish_reason}",
            request=datatypes.RolloutRequest(
                prompt="solve task",
                prompt_id=f"p_mid_{bad_finish_reason}",
                max_turns=3,
                max_response_length=64,
            ),
            sampler=_MidEpisodeAbortSampler(bad_finish_reason),
            env_client=_TrackingEnv(seen_actions, max_steps=3),
            agent=model_agent.ModelAgent("sys"),
            tokenizer=_MockTokenizer(),
            chat_parser=_RecordingParser(),
            config=base_rollout.RolloutConfig(),
        )
        with self.assertRaisesRegex(RuntimeError, "finish_reason="):
          asyncio.run(engine.run_episode())
        self.assertLen(seen_actions, 1)
        self.assertLen(engine.agent.trajectory.steps, 1)
        self.assertEqual(engine.agent.trajectory.status.name, "FAILED")

  def test_turn0_empty_prompt_token_ids_raises_even_without_error(self):
    class _TrackingEnv(base_environment.BaseTaskEnv):

      def __init__(self, recorded_actions, **kwargs):
        super().__init__(**kwargs)
        self._recorded_actions = recorded_actions

      def _initial_observation(self):
        return {"observation": "start"}

      def _step_impl(self, action):
        self._recorded_actions.append(action)
        return base_environment.EnvStepResult(
            observation={"observation": "obs"},
            reward=1.0,
            done=True,
            info={},
        )

    class _EmptyPromptSampler(sampler_lib.Sampler):

      def __init__(self, prompt_token_ids: np.ndarray | None):
        self._prompt_token_ids = prompt_token_ids

      async def sample(self, req):
        return sampler_lib.SamplingResponse(
            request_id=req.request_id,
            text="ok",
            token_ids=np.array([10], dtype=np.int32),
            prompt_token_ids=self._prompt_token_ids,
            finish_reason="stop",
            error=None,
        )

    for bad_prompt in (np.zeros(0, dtype=np.int32), None):
      with self.subTest(prompt_token_ids=bad_prompt):
        seen_actions = []
        engine = episode_runner.EpisodeRunner(
            traj_id="traj_empty_prompt",
            request=datatypes.RolloutRequest(
                prompt="hello", prompt_id="p_empty_prompt", max_turns=1
            ),
            sampler=_EmptyPromptSampler(bad_prompt),
            env_client=_TrackingEnv(seen_actions, max_steps=1),
            agent=model_agent.ModelAgent("sys"),
            tokenizer=_MockTokenizer(),
            chat_parser=_RecordingParser(),
            config=base_rollout.RolloutConfig(),
        )
        with self.assertRaisesRegex(ValueError, "empty prompt_token_ids"):
          asyncio.run(engine.run_episode())
        self.assertEmpty(seen_actions)
        self.assertEqual(engine.agent.trajectory.status.name, "FAILED")

  def test_turn0_valid_length_finish_reason_succeeds(self):
    class _DoneOnStepEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return {"observation": "start"}

      def _step_impl(self, action):
        del action
        return base_environment.EnvStepResult(
            observation={"observation": "done"},
            reward=1.0,
            done=True,
            info={},
        )

    class _LengthFinishSampler(sampler_lib.Sampler):

      async def sample(self, req):
        return sampler_lib.SamplingResponse(
            request_id=req.request_id,
            text="valid_answer",
            token_ids=np.array([10, 11], dtype=np.int32),
            prompt_token_ids=np.array([1, 2, 3], dtype=np.int32),
            finish_reason="length",
            error=None,
        )

    env = _DoneOnStepEnv(task={"question": "q0", "answer": "a0"}, max_steps=1)
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_valid_length",
        request=datatypes.RolloutRequest(
            prompt="hello", prompt_id="p_valid_len", max_turns=1
        ),
        sampler=_LengthFinishSampler(),
        env_client=env,
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
    )
    item = asyncio.run(engine.run_episode())
    self.assertEqual(item.traj["status"], "SUCCEEDED")
    np.testing.assert_array_equal(item.traj["prompt_tokens"], [1, 2, 3])


class EpisodeRunnerOtelEventsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.provider = sdk_logs.LoggerProvider()
    self.provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.exporter)
    )
    self.addCleanup(self.provider.shutdown)

  def _make_event_logger(self):
    return otel_events.OtelEventLogger(
        "tunix.rollout",
        logger_provider=self.provider,
        default_attributes={"worker_id": "rollout_0"},
    )

  def _make_single_turn_env(self):
    return _MultiStepEnv(task={"question": "q0", "answer": "a0"}, max_steps=1)

  def test_run_episode_emits_per_turn_sample_and_env_otel_events(self):
    ctx = lineage.LineageContext(
        tracking_id="traj_turn_test",
        parent_tracking_ids=["p_turn"],
    )
    env = _MultiStepEnv(task={"question": "q0", "answer": "a0"}, max_steps=2)
    env.final_reward_fn = lambda: 1.0
    policy_versions = iter([3, 4])
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_turn_test",
        request=datatypes.RolloutRequest(
            prompt="hello",
            prompt_id="p_turn",
            max_turns=2,
            target_policy_version=3,
            metadata={"lineage": ctx},
        ),
        sampler=_MockSampler(token_lengths=[30, 20]),
        env_client=env,
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
        policy_version_fn=lambda: next(policy_versions),
        event_logger=self._make_event_logger(),
    )
    asyncio.run(engine.run_episode())
    self.assertEmpty(ctx.events)
    ep_recs = [
        r.log_record
        for r in self.exporter.get_finished_logs()
        if r.log_record.attributes["tunix.tracking_id"] == "traj_turn_test"
        and r.log_record.attributes["tunix.component"]
        == "worker.rollout.episode"
    ]
    ops = [r.attributes["tunix.operation"] for r in ep_recs]
    self.assertEqual(
        ops,
        [
            "env_reset_start",
            "env_reset_done",
            "sample_start",
            "sample_done",
            "env_step_start",
            "env_step_done",
            "sample_start",
            "sample_done",
            "env_step_start",
            "env_step_done",
            "env_reward_start",
            "env_reward_done",
            "env_close_start",
            "env_close_done",
        ],
    )

    def _by_op(op: str):
      return [r for r in ep_recs if r.attributes["tunix.operation"] == op]

    for op in (
        "sample_start",
        "sample_done",
        "env_step_start",
        "env_step_done",
    ):
      self.assertEqual([r.attributes["tunix.turn"] for r in _by_op(op)], [0, 1])
    self.assertEqual(
        [r.attributes["tunix.policy_version"] for r in _by_op("sample_start")],
        [3, 4],
    )
    self.assertEqual(
        [r.attributes["tunix.policy_version"] for r in _by_op("sample_done")],
        [3, 4],
    )
    self.assertEqual(
        [
            r.attributes["tunix.completion_tokens"]
            for r in _by_op("sample_done")
        ],
        [30, 20],
    )
    done_recs = [
        r for r in ep_recs if r.attributes["tunix.operation"].endswith("_done")
    ]
    self.assertLen(done_recs, 7)
    for rec in done_recs:
      self.assertIsInstance(rec.attributes["tunix.ok"], bool)
      self.assertTrue(rec.attributes["tunix.ok"])
      self.assertIsInstance(rec.attributes["tunix.duration_s"], float)
      self.assertGreaterEqual(rec.attributes["tunix.duration_s"], 0.0)

  def test_run_episode_marks_sample_done_not_ok_on_error_response(self):
    class _ErrorResponseSampler(sampler_lib.Sampler):

      async def sample(self, req):
        return sampler_lib.SamplingResponse(
            request_id=getattr(req, "request_id", ""),
            text="",
            token_ids=np.zeros(0, dtype=np.int32),
            prompt_token_ids=np.array([1, 2], dtype=np.int32),
            finish_reason="error",
            error=datatypes.ErrorInfo(
                error_type="EmptyOutput",
                message="No output generated by vLLM",
                retryable=False,
            ),
        )

    ctx = lineage.LineageContext(
        tracking_id="traj_err_resp",
        parent_tracking_ids=["p_err_resp"],
    )
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_err_resp",
        request=datatypes.RolloutRequest(
            prompt="hello",
            prompt_id="p_err_resp",
            max_turns=1,
            metadata={"lineage": ctx},
        ),
        sampler=_ErrorResponseSampler(),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
        event_logger=self._make_event_logger(),
    )
    with self.assertRaisesRegex(RuntimeError, "EmptyOutput"):
      asyncio.run(engine.run_episode())
    self.assertEqual(engine.agent.trajectory.status.name, "FAILED")
    self.assertEmpty(engine.agent.trajectory.steps)
    sample_dones = [
        r.log_record
        for r in self.exporter.get_finished_logs()
        if r.log_record.attributes["tunix.tracking_id"] == "traj_err_resp"
        and r.log_record.attributes["tunix.operation"] == "sample_done"
    ]
    self.assertLen(sample_dones, 1)
    self.assertIn("tunix.ok", sample_dones[0].attributes)
    self.assertFalse(sample_dones[0].attributes["tunix.ok"])

  def test_run_episode_marks_sample_done_not_ok_on_aborted_finish_reason(self):
    class _AbortedSampler(sampler_lib.Sampler):

      async def sample(self, req):
        return sampler_lib.SamplingResponse(
            request_id=getattr(req, "request_id", ""),
            text="partial",
            token_ids=np.array([5, 6], dtype=np.int32),
            prompt_token_ids=np.array([1, 2], dtype=np.int32),
            finish_reason="ABORT",
            error=None,
        )

    ctx = lineage.LineageContext(
        tracking_id="traj_abort_resp",
        parent_tracking_ids=["p_abort_resp"],
    )
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_abort_resp",
        request=datatypes.RolloutRequest(
            prompt="hello",
            prompt_id="p_abort_resp",
            max_turns=1,
            metadata={"lineage": ctx},
        ),
        sampler=_AbortedSampler(),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
        event_logger=self._make_event_logger(),
    )
    with self.assertRaisesRegex(RuntimeError, "finish_reason='ABORT'"):
      asyncio.run(engine.run_episode())
    self.assertEqual(engine.agent.trajectory.status.name, "FAILED")
    self.assertEmpty(engine.agent.trajectory.steps)
    sample_dones = [
        r.log_record
        for r in self.exporter.get_finished_logs()
        if r.log_record.attributes["tunix.tracking_id"] == "traj_abort_resp"
        and r.log_record.attributes["tunix.operation"] == "sample_done"
    ]
    self.assertLen(sample_dones, 1)
    self.assertFalse(sample_dones[0].attributes["tunix.ok"])
    self.assertEqual(sample_dones[0].attributes["tunix.completion_tokens"], 2)

  def test_run_episode_marks_sample_done_not_ok_on_empty_prompt_tokens(self):
    class _EmptyPromptSampler(sampler_lib.Sampler):

      def __init__(self, prompt_token_ids: np.ndarray | None):
        self._prompt_token_ids = prompt_token_ids

      async def sample(self, req):
        return sampler_lib.SamplingResponse(
            request_id=getattr(req, "request_id", ""),
            text="ok",
            token_ids=np.array([5], dtype=np.int32),
            prompt_token_ids=self._prompt_token_ids,
            finish_reason="stop",
            error=None,
        )

    for label, bad_prompt in (
        ("empty", np.zeros(0, dtype=np.int32)),
        ("none", None),
    ):
      with self.subTest(prompt_token_ids=label):
        traj_id = f"traj_empty_prompt_{label}"
        ctx = lineage.LineageContext(
            tracking_id=traj_id,
            parent_tracking_ids=[f"p_{label}"],
        )
        engine = episode_runner.EpisodeRunner(
            traj_id=traj_id,
            request=datatypes.RolloutRequest(
                prompt="hello",
                prompt_id=f"p_{label}",
                max_turns=1,
                metadata={"lineage": ctx},
            ),
            sampler=_EmptyPromptSampler(bad_prompt),
            env_client=self._make_single_turn_env(),
            agent=model_agent.ModelAgent("sys"),
            tokenizer=_MockTokenizer(),
            chat_parser=_RecordingParser(),
            config=base_rollout.RolloutConfig(),
            event_logger=self._make_event_logger(),
        )
        with self.assertRaisesRegex(ValueError, "empty prompt_token_ids"):
          asyncio.run(engine.run_episode())
        sample_dones = [
            r.log_record
            for r in self.exporter.get_finished_logs()
            if r.log_record.attributes["tunix.tracking_id"] == traj_id
            and r.log_record.attributes["tunix.operation"] == "sample_done"
        ]
        self.assertLen(sample_dones, 1)
        self.assertFalse(sample_dones[0].attributes["tunix.ok"])

  def test_failing_processor_does_not_abort_episode_or_mask_errors(self):
    class _FailingProcessor(sdk_logs.LogRecordProcessor):

      def __init__(self):
        self.calls = 0

      def on_emit(self, log_record):
        del log_record
        self.calls += 1
        raise RuntimeError("processor boom")

      def shutdown(self, timeout_millis=30000):
        del timeout_millis

      def force_flush(self, timeout_millis=30000):
        del timeout_millis
        return True

    class _RaisingSampler(sampler_lib.Sampler):

      async def sample(self, req):
        del req
        raise RuntimeError("real sampler error")

    processor = _FailingProcessor()
    failing_provider = sdk_logs.LoggerProvider()
    failing_provider.add_log_record_processor(processor)
    self.addCleanup(failing_provider.shutdown)
    event_logger = otel_events.OtelEventLogger(
        "tunix.rollout",
        logger_provider=failing_provider,
        default_attributes={"worker_id": "rollout_0"},
    )
    ctx = lineage.LineageContext(
        tracking_id="traj_emit_fail",
        parent_tracking_ids=["p_emit_fail"],
    )
    req = datatypes.RolloutRequest(
        prompt="hello",
        prompt_id="p_emit_fail",
        max_turns=1,
        metadata={"lineage": ctx},
    )

    # Normal episode completes cleanly even when every OTel emission raises.
    ok_engine = episode_runner.EpisodeRunner(
        traj_id="traj_emit_fail",
        request=req,
        sampler=_MockSampler(),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
        event_logger=event_logger,
    )
    item = asyncio.run(ok_engine.run_episode())
    self.assertTrue(item.is_valid)
    self.assertGreaterEqual(processor.calls, 4)

    # Env error is not masked by `env_step_done` processor failure.
    span_fn = ok_engine._make_env_op_span(ctx)
    self.assertIsNotNone(span_fn)
    with self.assertRaisesRegex(RuntimeError, "real env error"):
      with span_fn("env_step", 0):
        raise RuntimeError("real env error")

    # Sampler exception is not masked by `sample_done` processor failure.
    failing_engine = episode_runner.EpisodeRunner(
        traj_id="traj_emit_fail_exc",
        request=req,
        sampler=_RaisingSampler(),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
        event_logger=event_logger,
    )
    with self.assertRaisesRegex(RuntimeError, "real sampler error"):
      asyncio.run(failing_engine.run_episode())

  def test_run_episode_marks_sample_done_not_ok_on_sampler_exception(self):
    class _RaisingSampler(sampler_lib.Sampler):

      async def sample(self, req):
        del req
        raise RuntimeError("sampler boom")

    ctx = lineage.LineageContext(
        tracking_id="traj_err_exc",
        parent_tracking_ids=["p_err_exc"],
    )
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_err_exc",
        request=datatypes.RolloutRequest(
            prompt="hello",
            prompt_id="p_err_exc",
            max_turns=1,
            metadata={"lineage": ctx},
        ),
        sampler=_RaisingSampler(),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
        event_logger=self._make_event_logger(),
    )
    with self.assertRaisesRegex(RuntimeError, "sampler boom"):
      asyncio.run(engine.run_episode())
    sample_dones = [
        r.log_record
        for r in self.exporter.get_finished_logs()
        if r.log_record.attributes["tunix.tracking_id"] == "traj_err_exc"
        and r.log_record.attributes["tunix.operation"] == "sample_done"
    ]
    self.assertLen(sample_dones, 1)
    self.assertIn("tunix.ok", sample_dones[0].attributes)
    self.assertFalse(sample_dones[0].attributes["tunix.ok"])
    self.assertGreaterEqual(sample_dones[0].attributes["tunix.duration_s"], 0.0)
    self.assertLess(sample_dones[0].attributes["tunix.duration_s"], 60.0)
    self.assertNotIn("tunix.completion_tokens", sample_dones[0].attributes)

  def test_run_episode_with_default_event_logger_and_lineage_succeeds(self):
    ctx = lineage.LineageContext(
        tracking_id="traj_default_logger",
        parent_tracking_ids=["p_default"],
    )
    engine = episode_runner.EpisodeRunner(
        traj_id="traj_default_logger",
        request=datatypes.RolloutRequest(
            prompt="hello",
            prompt_id="p_default",
            max_turns=1,
            metadata={"lineage": ctx},
        ),
        sampler=_MockSampler(),
        env_client=self._make_single_turn_env(),
        agent=model_agent.ModelAgent("sys"),
        tokenizer=_MockTokenizer(),
        chat_parser=_RecordingParser(),
        config=base_rollout.RolloutConfig(),
    )
    item = asyncio.run(engine.run_episode())
    self.assertTrue(item.is_valid)
    self.assertEmpty(ctx.events)
    self.assertEmpty(self.exporter.get_finished_logs())


class EpisodeRunnerInflightPhaseTest(absltest.TestCase):

  def _make_gated_sampler(
      self,
      sample_entered: list[asyncio.Event],
      sample_release: list[asyncio.Event],
  ):
    class _GatedSampler(sampler_lib.Sampler):

      def __init__(self):
        self._turn = 0

      async def sample(self, req):
        idx = self._turn
        self._turn += 1
        sample_entered[idx].set()
        await sample_release[idx].wait()
        prompt_token_ids = (
            np.asarray(req.prompt, dtype=np.int32)
            if isinstance(req.prompt, np.ndarray)
            else np.array([1, 2], dtype=np.int32)
        )
        return sampler_lib.SamplingResponse(
            request_id=req.request_id,
            text=f"turn_{idx}",
            token_ids=np.array([10, 11], dtype=np.int32),
            prompt_token_ids=prompt_token_ids,
            logprobs=np.zeros(2, dtype=np.float32),
        )

    return _GatedSampler()

  def _make_single_turn_env(self):
    class _OneTurnEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self):
        return {"observation": "start"}

      def _step_impl(self, action):
        del action
        return base_environment.EnvStepResult(
            observation={"observation": "done"},
            reward=1.0,
            done=True,
            info={},
        )

    return _OneTurnEnv()

  def test_inflight_phase_transitions_across_env_decode_and_pause(self):
    reset_entered = threading.Event()
    reset_release = threading.Event()
    step_entered = threading.Event()
    step_release = threading.Event()
    sample_entered: list[asyncio.Event] = []
    sample_release: list[asyncio.Event] = []

    class _GatedTwoTurnEnv(base_environment.BaseTaskEnv):

      def __init__(self):
        super().__init__()
        self.max_steps = 2
        self._steps = 0

      def _initial_observation(self):
        reset_entered.set()
        reset_release.wait(timeout=5.0)
        return {"observation": "start"}

      def _step_impl(self, action):
        del action
        self._steps += 1
        if self._steps == 1:
          step_entered.set()
          step_release.wait(timeout=5.0)
        return base_environment.EnvStepResult(
            observation={"observation": f"step_{self._steps}"},
            reward=1.0,
            done=self._steps >= 2,
            info={},
        )

    async def _run():
      sample_entered.extend([asyncio.Event(), asyncio.Event()])
      sample_release.extend([asyncio.Event(), asyncio.Event()])
      engine = episode_runner.EpisodeRunner(
          traj_id="traj_phase_transitions",
          request=datatypes.RolloutRequest(
              prompt="solve",
              prompt_id="p_phase",
              max_turns=2,
              max_response_length=32,
          ),
          sampler=self._make_gated_sampler(sample_entered, sample_release),
          env_client=_GatedTwoTurnEnv(),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(),
      )
      self.assertEqual(engine.inflight_phase, "env")
      task = asyncio.create_task(engine.run_episode())
      try:
        self.assertTrue(await asyncio.to_thread(reset_entered.wait, 5.0))
        self.assertEqual(engine.inflight_phase, "env")
        reset_release.set()

        await asyncio.wait_for(sample_entered[0].wait(), timeout=5.0)
        self.assertEqual(engine.inflight_phase, "sampling")
        sample_release[0].set()

        self.assertTrue(await asyncio.to_thread(step_entered.wait, 5.0))
        self.assertEqual(engine.inflight_phase, "env")
        engine.pause()
        # Still executing env.step(); phase stays env until turn 2
        # blocks on the pause gate.
        self.assertEqual(engine.inflight_phase, "env")
        step_release.set()

        await mocks.wait_until(lambda: engine.inflight_phase == "paused")
        self.assertEqual(engine.inflight_phase, "paused")
        self.assertFalse(sample_entered[1].is_set())

        engine.resume()
        await asyncio.wait_for(sample_entered[1].wait(), timeout=5.0)
        self.assertEqual(engine.inflight_phase, "sampling")
        sample_release[1].set()

        await asyncio.wait_for(task, timeout=5.0)
        self.assertEqual(engine.inflight_phase, "env")
      finally:
        reset_release.set()
        step_release.set()
        for ev in sample_release:
          ev.set()
        if not task.done():
          task.cancel()
          try:
            await task
          except BaseException:  # pylint: disable=broad-exception-caught
            pass

    asyncio.run(_run())

  def test_inflight_phase_restores_env_on_error_and_cancel(self):
    async def _run():
      # 1. Exception raised inside sampler.sample() restores env.
      observed_phases: list[str] = []

      class _FailingSampler(sampler_lib.Sampler):

        async def sample(self, req):
          del req
          observed_phases.append(failing_engine.inflight_phase)
          raise RuntimeError("sampler failed")

      failing_engine = episode_runner.EpisodeRunner(
          traj_id="traj_fail_phase",
          request=datatypes.RolloutRequest(
              prompt="fail", prompt_id="p_fail", max_turns=1
          ),
          sampler=_FailingSampler(),
          env_client=self._make_single_turn_env(),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(),
      )
      with self.assertRaisesRegex(RuntimeError, "sampler failed"):
        await failing_engine.run_episode()
      self.assertEqual(observed_phases, ["sampling"])
      self.assertEqual(failing_engine.inflight_phase, "env")

      # 2. Cancellation inside sampler.sample() restores env.
      entered_decode = asyncio.Event()

      class _NeverReturningSampler(sampler_lib.Sampler):

        async def sample(self, req):
          del req
          entered_decode.set()
          await asyncio.Future()

      cancel_decode_engine = episode_runner.EpisodeRunner(
          traj_id="traj_cancel_decode",
          request=datatypes.RolloutRequest(
              prompt="cancel", prompt_id="p_cancel_decode", max_turns=1
          ),
          sampler=_NeverReturningSampler(),
          env_client=self._make_single_turn_env(),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(),
      )
      t_decode = asyncio.create_task(cancel_decode_engine.run_episode())
      await asyncio.wait_for(entered_decode.wait(), timeout=5.0)
      self.assertEqual(cancel_decode_engine.inflight_phase, "sampling")
      t_decode.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await t_decode
      self.assertEqual(cancel_decode_engine.inflight_phase, "env")

      # 3. Cancellation while blocked in paused restores env.
      cancel_pause_engine = episode_runner.EpisodeRunner(
          traj_id="traj_cancel_pause",
          request=datatypes.RolloutRequest(
              prompt="pause", prompt_id="p_cancel_pause", max_turns=1
          ),
          sampler=_NeverReturningSampler(),
          env_client=self._make_single_turn_env(),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(),
      )
      cancel_pause_engine.pause()
      t_pause = asyncio.create_task(cancel_pause_engine.run_episode())
      await mocks.wait_until(
          lambda: cancel_pause_engine.inflight_phase == "paused"
      )
      self.assertEqual(cancel_pause_engine.inflight_phase, "paused")
      t_pause.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await t_pause
      self.assertEqual(cancel_pause_engine.inflight_phase, "env")

    asyncio.run(_run())

  def test_inflight_phase_pause_during_decode_stays_sampling_until_next_turn(
      self,
  ):
    sample_entered: list[asyncio.Event] = []
    sample_release: list[asyncio.Event] = []

    class _TwoTurnEnv(base_environment.BaseTaskEnv):

      def __init__(self):
        super().__init__()
        self.max_steps = 2
        self._steps = 0

      def _initial_observation(self):
        return {"observation": "start"}

      def _step_impl(self, action):
        del action
        self._steps += 1
        return base_environment.EnvStepResult(
            observation={"observation": f"step_{self._steps}"},
            reward=1.0,
            done=self._steps >= 2,
            info={},
        )

    async def _run():
      sample_entered.extend([asyncio.Event(), asyncio.Event()])
      sample_release.extend([asyncio.Event(), asyncio.Event()])
      engine = episode_runner.EpisodeRunner(
          traj_id="traj_pause_during_decode",
          request=datatypes.RolloutRequest(
              prompt="solve",
              prompt_id="p_pause_decode",
              max_turns=2,
              max_response_length=32,
          ),
          sampler=self._make_gated_sampler(sample_entered, sample_release),
          env_client=_TwoTurnEnv(),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(partial_rollout=True),
      )
      task = asyncio.create_task(engine.run_episode())
      try:
        # Pause arrives while turn 1 is mid-sample (e.g. partial-rollout
        # weight sync). Phase stays `sampling` at the runner level;
        # RolloutManager counts it as `paused` while the sampler is frozen.
        await asyncio.wait_for(sample_entered[0].wait(), timeout=5.0)
        self.assertEqual(engine.inflight_phase, "sampling")
        engine.pause()
        await asyncio.sleep(0.01)
        self.assertEqual(engine.inflight_phase, "sampling")

        # Once turn 1 finishes sampling and env.step() completes, turn 2 parks
        # at the runner's turn-boundary pause gate.
        sample_release[0].set()
        await mocks.wait_until(lambda: engine.inflight_phase == "paused")
        self.assertFalse(sample_entered[1].is_set())

        engine.resume()
        await asyncio.wait_for(sample_entered[1].wait(), timeout=5.0)
        self.assertEqual(engine.inflight_phase, "sampling")
        sample_release[1].set()
        await asyncio.wait_for(task, timeout=5.0)
        self.assertEqual(engine.inflight_phase, "env")
      finally:
        engine.resume()
        for ev in sample_release:
          ev.set()
        if not task.done():
          task.cancel()
          try:
            await task
          except BaseException:  # pylint: disable=broad-exception-caught
            pass

    asyncio.run(_run())

  def test_unpaused_turn_never_transitions_through_paused(self):
    observed_phases: list[str] = []
    orig_set_phase = sampler_turn.SamplerTurnExecutor._set_inflight_phase

    def _recording_set_phase(executor, phase):
      observed_phases.append(phase)
      orig_set_phase(executor, phase)

    async def _run():
      sample_entered = [asyncio.Event()]
      sample_release = [asyncio.Event()]
      sample_release[0].set()
      engine = episode_runner.EpisodeRunner(
          traj_id="traj_no_pause_blip",
          request=datatypes.RolloutRequest(
              prompt="solve", prompt_id="p_no_blip", max_turns=1
          ),
          sampler=self._make_gated_sampler(sample_entered, sample_release),
          env_client=self._make_single_turn_env(),
          agent=model_agent.ModelAgent("sys"),
          tokenizer=_MockTokenizer(),
          chat_parser=_RecordingParser(),
          config=base_rollout.RolloutConfig(),
      )
      observed_phases.append(engine.inflight_phase)
      with mock.patch.object(
          sampler_turn.SamplerTurnExecutor,
          "_set_inflight_phase",
          _recording_set_phase,
      ):
        await engine.run_episode()

    asyncio.run(_run())
    self.assertEqual(observed_phases, ["env", "sampling", "env"])


if __name__ == "__main__":
  absltest.main()
