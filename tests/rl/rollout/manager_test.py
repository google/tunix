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

import asyncio
import contextlib
import threading
import types
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
import numpy as np
from tunix.rl.agentic.environments import base_environment
from tunix.rl.common import datatypes
from tunix.rl.common import packing
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.infra.worker import staging_buffer as sb_lib
from tunix.rl.rollout import episode_runner as episode_runner_lib
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.rollout import sampler as sampler_lib
from tunix.tests.rl import test_utils
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


class _StatelessMockEnvironment(test_utils.MockEnvironment):
  is_stateless = True


def _sync_req(policy_version: int = 0) -> sampler_lib.WeightSyncRequest:
  return sampler_lib.WeightSyncRequest(policy_version=policy_version)


class _FakeSampler(sampler_lib.Sampler):

  def __init__(self, metadata):
    self._metadata = metadata
    self.calls = []

  async def get_weight_sync_metadata(self, **kwargs):
    self.calls.append(kwargs)
    return self._metadata

  async def bind_weight_sync(self, **kwargs):
    self.calls.append(("bind", kwargs))
    return None

  async def pre_weight_sync(self, sync_request=None, **kwargs):
    return "ok"


class GetWeightSyncMetadataTest(unittest.IsolatedAsyncioTestCase):

  async def test_delegates_to_sampler(self):
    sampler = _FakeSampler([{"unit": "sampler0"}])
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    result = await manager.get_weight_sync_metadata()
    self.assertEqual(result, [{"unit": "sampler0"}])

  async def test_forwards_kwargs(self):
    sampler = _FakeSampler([])
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    await manager.get_weight_sync_metadata(timeout_s=5)
    self.assertEqual(sampler.calls, [{"timeout_s": 5}])

  async def test_missing_sampler_raises(self):
    with self.assertRaises(TypeError):
      manager_lib.RolloutManager(
          config=rollout_worker.RolloutConfig(),  # pyrefly: ignore[missing-argument]
          tokenizer="mock",
          chat_parser="mock",
          env_factory=_CaptureEnv,
          agent_factory=test_utils.MockAgent,
      )

  async def test_missing_tokenizer_raises(self):
    with self.assertRaises(TypeError):
      manager_lib.RolloutManager(
          config=rollout_worker.RolloutConfig(),  # pyrefly: ignore[missing-argument]
          sampler=_FakeSampler([]),
          chat_parser="mock",
          env_factory=_CaptureEnv,
          agent_factory=test_utils.MockAgent,
      )


class _FakeSyncSampler(_FakeSampler):

  async def pre_weight_sync(self, sync_request=None, **kwargs):
    return "ok"

  async def post_weight_sync(self, sync_request=None, **kwargs):
    return "ok"


class _CaptureEnv(test_utils.MockEnvironment):

  last_init_kwargs = None

  def __init__(self, **kwargs):
    super().__init__()
    self.init_kwargs = dict(kwargs)
    _CaptureEnv.last_init_kwargs = self.init_kwargs


class _NoopCollector:

  def __init__(
      self,
      traj_id,
      request,
      sampler,
      env_client,
      agent,
      tokenizer,
      chat_parser,
      config=None,
      policy_version_fn=None,
      policy_version_bounds_fn=None,
      trajectory_store=None,
      max_prompt_length=None,
      event_logger=None,
      preflight=None,
      env_reset_factory=None,
  ):
    del (
        request,
        sampler,
        agent,
        tokenizer,
        chat_parser,
        config,
        policy_version_fn,
        policy_version_bounds_fn,
        env_reset_factory,
        trajectory_store,
        max_prompt_length,
        event_logger,
        preflight,
    )
    self.traj_id = traj_id
    self.env = env_client

  async def run_episode(self):
    return datatypes.TrajectoryItem(
        prompt_id=self.traj_id,
        group_index=0,
        traj={},
    )


class RegisteredEnvMetadataTest(unittest.IsolatedAsyncioTestCase):

  async def test_generate_forwards_request_metadata_to_registered_env(self):
    _CaptureEnv.last_init_kwargs = None
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
        tokenizer="mock",
        chat_parser="mock",
    )
    request = datatypes.RolloutRequest(
        request_id="req_1",
        prompt="prompt text",
        prompt_id="prompt_1",
        group_index=2,
        target_policy_version=7,
        metadata={
            "question": "ignored top level",
            "answer": "ignored top level",
            "gold_answer": "ignored top level",
            "env_config": {
                "prompt": "prompt text",
                "prompt_id": "prompt_1",
                "question": "How many?",
                "answer": "42",
                "gold_answer": "42",
                "max_steps": 3,
            },
        },
    )

    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _NoopCollector,
    ):
      await manager.generate(request)

    self.assertIsNotNone(_CaptureEnv.last_init_kwargs)
    self.assertEqual(_CaptureEnv.last_init_kwargs["prompt"], "prompt text")
    self.assertEqual(_CaptureEnv.last_init_kwargs["prompt_id"], "prompt_1")
    self.assertEqual(_CaptureEnv.last_init_kwargs["group_index"], 2)
    self.assertEqual(_CaptureEnv.last_init_kwargs["policy_version"], 7)
    self.assertEqual(_CaptureEnv.last_init_kwargs["question"], "How many?")
    self.assertEqual(_CaptureEnv.last_init_kwargs["answer"], "42")
    self.assertEqual(_CaptureEnv.last_init_kwargs["gold_answer"], "42")
    self.assertEqual(_CaptureEnv.last_init_kwargs["max_steps"], 3)

  async def test_worker_env_config_shallow_merged_with_request_and_overrides_defaults(
      self,
  ):
    _CaptureEnv.last_init_kwargs = None
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
        env_config={
            "backend": "k8s",
            "max_steps": 10,
            "group_index": 99,
        },
        tokenizer="mock",
        chat_parser="mock",
    )
    request = datatypes.RolloutRequest(
        request_id="req_merge",
        prompt="prompt text",
        prompt_id="prompt_merge",
        group_index=2,
        target_policy_version=7,
        metadata={
            "env_config": {
                "max_steps": 3,
            },
        },
    )

    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _NoopCollector,
    ):
      await manager.generate(request)

    self.assertEqual(
        _CaptureEnv.last_init_kwargs,
        {
            "backend": "k8s",
            "max_steps": 3,
            "group_index": 99,
            "policy_version": 7,
        },
    )

  async def test_failed_episode_strips_env_config_from_trajectory_error(self):
    class _FailingCollector(_NoopCollector):

      async def run_episode(self):
        raise RuntimeError("sandbox boom")

    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
        tokenizer="mock",
        chat_parser="mock",
    )
    request = datatypes.RolloutRequest(
        request_id="req_err",
        prompt="",
        prompt_id="prompt_err",
        group_index=1,
        target_policy_version=3,
        metadata={
            "question": "Q0",
            "env_config": {"verifier_bytes": b"\x80\xff"},
        },
    )

    with (
        mock.patch.object(
            manager_lib.episode_runner_lib,
            "EpisodeRunner",
            _FailingCollector,
        ),
        self.assertLogs(level="ERROR") as logs,
    ):
      err = await manager.generate(request)

    self.assertNotIn("env_config", err.metadata)
    self.assertEqual(err.metadata["question"], "Q0")
    self.assertIn("env_config", request.metadata)
    exc_entries = [
        (r, o)
        for r, o in zip(logs.records, logs.output)
        if r.exc_info is not None
    ]
    self.assertEqual(len(exc_entries), 1)
    exc_record, exc_output = exc_entries[0]
    self.assertIsInstance(exc_record.exc_info[1], RuntimeError)
    self.assertIn("prompt_err", exc_record.getMessage())
    self.assertIn(err.trajectory_id, exc_record.getMessage())
    self.assertIn("sandbox boom", exc_output)


class AdmissionGateTest(unittest.IsolatedAsyncioTestCase):

  def _manager(self, **kwargs):
    return manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
        **kwargs,
    )

  async def test_pre_closes_admission(self):
    manager = self._manager()
    await manager.pre_weight_sync(_sync_req())
    self.assertFalse(manager._traffic.is_admission_open())

  async def test_post_reopens_admission(self):
    manager = self._manager()
    await manager.pre_weight_sync(_sync_req())
    await manager.post_weight_sync(_sync_req())
    self.assertTrue(manager._traffic.is_admission_open())

  async def test_reopen_admission_after_abort(self):
    manager = self._manager()
    await manager.pre_weight_sync(_sync_req())
    self.assertTrue(manager.reopen_admission())
    self.assertTrue(manager._traffic.is_admission_open())

  async def test_bind_delegates_to_sampler(self):
    sampler = _FakeSyncSampler([])
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    await manager.bind_weight_sync()
    await manager.bind_weight_sync(delta_layers=None)
    delta_layers = {"moe/wi": {"capacity": 64, "trainer_shards": [4, 8]}}
    await manager.bind_weight_sync(delta_layers=delta_layers)
    self.assertEqual(
        sampler.calls,
        [("bind", {}), ("bind", {}), ("bind", {"delta_layers": delta_layers})],
    )

  async def test_get_weight_mesh_shapes_delegates_to_sampler(self):
    default_sampler = _FakeSyncSampler([])
    default_manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=default_sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    self.assertIsNone(await default_manager.get_weight_mesh_shapes())

    class _MeshShapesSampler(_FakeSyncSampler):

      async def get_weight_mesh_shapes(self) -> dict[str, list[int]] | None:
        return {"token_embedder.embedding": [8, 1]}

    shapes_manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_MeshShapesSampler([]),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    self.assertEqual(
        await shapes_manager.get_weight_mesh_shapes(),
        {"token_embedder.embedding": [8, 1]},
    )

  async def test_abort_weight_sync_delegates_and_reopens_admission(self):
    sampler = mock.AsyncMock(spec=sampler_lib.Sampler)
    sampler.abort_weight_sync.return_value = "aborted"
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    manager._traffic.transition_to_syncing()
    res = await manager.abort_weight_sync(_sync_req())
    self.assertEqual(res, "aborted")
    sampler.abort_weight_sync.assert_awaited_once()
    self.assertTrue(manager._traffic.is_admission_open())

  async def test_repeated_pre_is_allowed(self):
    manager = self._manager()
    await manager.pre_weight_sync(_sync_req())
    await manager.pre_weight_sync(_sync_req())
    self.assertFalse(manager._traffic.is_admission_open())

  async def test_pre_waits_for_inflight_work(self):
    manager = self._manager()
    done = asyncio.Event()

    async def work():
      await done.wait()

    task = asyncio.create_task(work())
    manager._active_tasks["t0"] = task
    manager._traffic.track(task)
    pre = asyncio.create_task(manager.pre_weight_sync(_sync_req()))
    await asyncio.sleep(0.01)
    self.assertFalse(pre.done())
    done.set()
    await task
    manager._active_tasks.pop("t0", None)
    await pre

  async def test_drain_timeout_returns(self):
    manager = self._manager(drain_timeout_s=0.05)
    task = asyncio.create_task(asyncio.Event().wait())
    manager._active_tasks["t0"] = task
    manager._traffic.track(task)
    await manager.pre_weight_sync(_sync_req())
    task.cancel()
    manager._active_tasks.pop("t0", None)


class AgentConfigTest(unittest.IsolatedAsyncioTestCase):

  async def test_request_agent_config_overrides_worker_config(self):
    created_configs = []

    class FakeAgent(test_utils.MockAgent):

      def __init__(self, **kwargs):
        super().__init__()
        created_configs.append(kwargs)

    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        env_factory=_CaptureEnv,
        agent_factory=FakeAgent,
        agent_config={"source": "worker", "worker_only": True},
        tokenizer="mock",
        chat_parser="mock",
    )
    request = datatypes.RolloutRequest(
        prompt="prompt",
        prompt_id="p0",
        metadata={
            "agent_config": {"source": "request", "scaffold": "r2egym"},
        },
    )

    expected_item = datatypes.TrajectoryItem(prompt_id="p0")
    with mock.patch.object(
        manager_lib.episode_runner_lib, "EpisodeRunner"
    ) as collector_cls:
      collector = collector_cls.return_value
      collector.traj_id = request.traj_id
      collector.env = None
      collector.run_episode = mock.AsyncMock(return_value=expected_item)

      result = await manager._generate_one(request)

    self.assertIs(result, expected_item)
    self.assertEqual(
        created_configs, [{"source": "request", "scaffold": "r2egym"}]
    )

  async def test_worker_agent_config_is_fallback(self):
    created_configs = []

    class FakeAgent(test_utils.MockAgent):

      def __init__(self, **kwargs):
        super().__init__()
        created_configs.append(kwargs)

    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        env_factory=_CaptureEnv,
        agent_factory=FakeAgent,
        agent_config={"source": "worker"},
        tokenizer="mock",
        chat_parser="mock",
    )
    request = datatypes.RolloutRequest(prompt="prompt", prompt_id="p0")

    expected_item = datatypes.TrajectoryItem(prompt_id="p0")
    with mock.patch.object(
        manager_lib.episode_runner_lib, "EpisodeRunner"
    ) as collector_cls:
      collector = collector_cls.return_value
      collector.traj_id = request.traj_id
      collector.env = None
      collector.run_episode = mock.AsyncMock(return_value=expected_item)

      result = await manager._generate_one(request)

    self.assertIs(result, expected_item)
    self.assertEqual(created_configs, [{"source": "worker"}])

  async def test_configured_eos_tokens_reach_the_collector(self):
    # The collector scores truncation against this set. If it stops arriving,
    # the collector silently falls back to the tokenizer's own EOS and
    # clip_ratio starts counting normal terminations as truncations.
    config = rollout_worker.RolloutConfig(eos_tokens=[151643, 151645])
    manager = manager_lib.RolloutManager(
        config=config,
        sampler=_FakeSyncSampler([]),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    request = datatypes.RolloutRequest(prompt="prompt", prompt_id="p0")

    with mock.patch.object(
        manager_lib.episode_runner_lib, "EpisodeRunner"
    ) as collector_cls:
      collector = collector_cls.return_value
      collector.traj_id = request.traj_id
      collector.env = None
      collector.run_episode = mock.AsyncMock(
          return_value=datatypes.TrajectoryItem(prompt_id="p0")
      )

      await manager._generate_one(request)

    self.assertEqual(
        collector_cls.call_args.kwargs["config"].eos_tokens, [151643, 151645]
    )

  async def test_unset_eos_tokens_leave_the_collector_on_its_default(self):
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    request = datatypes.RolloutRequest(prompt="prompt", prompt_id="p0")

    with mock.patch.object(
        manager_lib.episode_runner_lib, "EpisodeRunner"
    ) as collector_cls:
      collector = collector_cls.return_value
      collector.traj_id = request.traj_id
      collector.env = None
      collector.run_episode = mock.AsyncMock(
          return_value=datatypes.TrajectoryItem(prompt_id="p0")
      )

      await manager._generate_one(request)

    self.assertIsNone(collector_cls.call_args.kwargs["config"].eos_tokens)

  async def test_generate_stamps_request_metadata_on_trajectory_error(self):
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_FakeSyncSampler([]),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    request = datatypes.RolloutRequest(
        prompt="prompt",
        prompt_id="prompt_7",
        group_index=3,
        target_policy_version=5,
        metadata={
            "batch_idx": 1,
            "prompt_idx": 7,
            "intra_batch_idx": 3,
        },
    )

    with mock.patch.object(
        manager_lib.episode_runner_lib, "EpisodeRunner"
    ) as collector_cls:
      collector = collector_cls.return_value
      collector.traj_id = request.traj_id
      collector.env = None
      collector.run_episode = mock.AsyncMock(
          side_effect=RuntimeError("sandbox crashed")
      )

      result = await manager._generate_one(request)

    self.assertEqual(result.prompt_id, "prompt_7")
    self.assertEqual(result.error_message, "sandbox crashed")
    self.assertEqual(result.error_type, "RuntimeError")
    self.assertEqual(
        result.metadata,
        {
            "batch_idx": 1,
            "prompt_idx": 7,
            "intra_batch_idx": 3,
            "prompt_id": "prompt_7",
            "group_index": 3,
            "policy_version": 5,
        },
    )


class PartialRolloutTest(unittest.IsolatedAsyncioTestCase):

  async def test_pre_weight_sync_skips_drain_when_partial_rollout_enabled(self):
    sampler = mock.AsyncMock(spec=sampler_lib.Sampler)
    sampler.pre_weight_sync.return_value = "ok"
    sampler.weight_sync.return_value = 3
    sampler.post_weight_sync.return_value = 3
    config = rollout_worker.RolloutConfig(partial_rollout=True)
    manager = manager_lib.RolloutManager(
        config=config,
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
        drain_timeout_s=10.0,
    )

    never_done = asyncio.Event()
    task = asyncio.create_task(never_done.wait())
    manager._active_tasks["t0"] = task
    manager._traffic.track(task)
    fake_collector = mock.MagicMock()
    manager._active_collectors["t0"] = fake_collector

    sync_req = _sync_req(3)
    try:
      await asyncio.wait_for(manager.pre_weight_sync(sync_req), timeout=0.5)
      fake_collector.pause.assert_called_once()
      sampler.pre_weight_sync.assert_awaited_once_with(sync_req)

      self.assertEqual(await manager.weight_sync(sync_req), 3)
      # The version is recorded only once post publishes the weights.
      self.assertEqual(manager._policy_version, 0)

      await manager.post_weight_sync(sync_req)
      fake_collector.resume.assert_called_once()
      self.assertEqual(manager._policy_version, 3)
    finally:
      task.cancel()
      manager._active_tasks.pop("t0", None)
      manager._active_collectors.pop("t0", None)


class _PauseTrackingSampler(_FakeSyncSampler):

  def __init__(self, partial_rollout: bool = False):
    super().__init__([])
    self.config = rollout_worker.RolloutConfig(partial_rollout=partial_rollout)
    self.policy_version = 0
    self.pause_calls = []
    self.resume_calls = 0
    self.pre_kwargs = []
    self.sync_kwargs = []
    self.post_kwargs = []
    self._unpaused = asyncio.Event()
    self._unpaused.set()

  async def pause(
      self, mode: str = "keep", *, clear_cache: bool = False, **kwargs
  ):
    del kwargs
    self.pause_calls.append((mode, clear_cache))
    self._unpaused.clear()

  async def resume(self, **kwargs):
    del kwargs
    self.resume_calls += 1
    self._unpaused.set()

  async def pre_weight_sync(self, sync_request=None, **kwargs):
    del sync_request
    use_partial = self.config.partial_rollout
    await self.pause(
        mode="keep" if use_partial else "wait",
        clear_cache=not use_partial,
    )
    self.pre_kwargs.append(dict(kwargs))
    return "ok"

  async def weight_sync(self, sync_request=None, **kwargs):
    self.sync_kwargs.append(dict(kwargs))
    if sync_request is not None and sync_request.policy_version is not None:
      self.policy_version = int(sync_request.policy_version)
    else:
      self.policy_version += 1
    return self.policy_version

  async def post_weight_sync(self, sync_request=None, **kwargs):
    del sync_request
    self.post_kwargs.append(dict(kwargs))
    await self.resume()
    return "ok"


class PartialRolloutWeightSyncCasesTest(unittest.IsolatedAsyncioTestCase):

  async def test_queued_admission_during_syncing_does_not_raise(self):
    sampler = _PauseTrackingSampler(partial_rollout=True)
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(partial_rollout=True),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )

    await manager.pre_weight_sync(_sync_req())
    self.assertFalse(manager._traffic.is_admission_open())

    entered_episode = asyncio.Event()
    observed_target_versions = []

    class _RecordingCollector(_NoopCollector):

      def __init__(self, traj_id, request, *args, **kwargs):
        super().__init__(traj_id, request, *args, **kwargs)
        self.request = request

      async def run_episode(self):
        observed_target_versions.append(self.request.target_policy_version)
        entered_episode.set()
        return datatypes.TrajectoryItem(
            prompt_id=self.request.prompt_id,
            group_index=self.request.group_index,
            traj={},
            policy_version=self.request.target_policy_version,
        )

    req = datatypes.RolloutRequest(
        prompt="queued prompt",
        prompt_id="p_queued",
        group_index=0,
        target_policy_version=0,
    )
    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _RecordingCollector,
    ):
      gen_task = asyncio.create_task(manager.generate(req))
      await asyncio.sleep(0.02)
      # Must stay queued on wait_for_admission() without raising
      # AdmissionClosedError.
      self.assertFalse(gen_task.done())
      self.assertFalse(entered_episode.is_set())

      await manager.weight_sync(_sync_req(2))
      await manager.post_weight_sync(_sync_req(2))
      result = await asyncio.wait_for(gen_task, timeout=2.0)

    self.assertTrue(entered_episode.is_set())
    self.assertEqual(observed_target_versions, [2])
    self.assertEqual(result.policy_version, 2)

  async def test_case1_single_turn_partial_rollout_off_drains_and_pauses_wait(
      self,
  ):
    sampler = _PauseTrackingSampler()
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(partial_rollout=False),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    finish_turn = asyncio.Event()

    class _SlowTurnCollector(_NoopCollector):

      def __init__(self, traj_id, request, *args, **kwargs):
        super().__init__(traj_id, request, *args, **kwargs)
        self.paused = False

      def pause(self):
        self.paused = True

      def resume(self):
        self.paused = False

      async def run_episode(self):
        await finish_turn.wait()
        return datatypes.TrajectoryItem(
            prompt_id="p0", group_index=0, traj={}, policy_version=0
        )

    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _SlowTurnCollector,
    ):
      gen_task = asyncio.create_task(
          manager.generate(datatypes.RolloutRequest(prompt="p", prompt_id="p0"))
      )
      await asyncio.sleep(0.01)

      pre_task = asyncio.create_task(manager.pre_weight_sync(_sync_req()))
      await asyncio.sleep(0.02)
      # Case 1 must wait for the in-flight turn to drain before pausing sampler.
      self.assertFalse(pre_task.done())
      self.assertEqual(sampler.pause_calls, [])

      finish_turn.set()
      await asyncio.wait_for(pre_task, timeout=2.0)
      traj = await asyncio.wait_for(gen_task, timeout=2.0)

    self.assertEqual(traj.policy_version, 0)
    self.assertEqual(sampler.pause_calls, [("wait", True)])
    await manager.post_weight_sync(_sync_req())
    self.assertEqual(sampler.resume_calls, 1)

  async def test_case2_single_turn_partial_rollout_on_skips_drain_and_preserves_kv(
      self,
  ):
    sampler = _PauseTrackingSampler(partial_rollout=True)
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(partial_rollout=True),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    turn_started = asyncio.Event()

    class _StitchedSingleTurnCollector(_NoopCollector):

      def __init__(self, traj_id, request, *args, **kwargs):
        super().__init__(traj_id, request, *args, **kwargs)
        self.paused = False

      def pause(self):
        self.paused = True

      def resume(self):
        self.paused = False

      async def run_episode(self):
        start_v = sampler.policy_version
        turn_started.set()
        # Simulate mid-decode pause/resume across weight sync: waits until
        # weight_sync + post_weight_sync have updated weights and resumed.
        while (
            sampler.policy_version == start_v or not sampler._unpaused.is_set()
        ):
          await asyncio.sleep(0.005)
        return datatypes.TrajectoryItem(
            prompt_id="p0",
            group_index=0,
            traj={},
            policy_version=start_v,
        )

    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _StitchedSingleTurnCollector,
    ):
      gen_task = asyncio.create_task(
          manager.generate(datatypes.RolloutRequest(prompt="p", prompt_id="p0"))
      )
      await asyncio.wait_for(turn_started.wait(), timeout=2.0)

      # Case 2: pre_weight_sync returns immediately without draining in-flight
      # turn.
      await asyncio.wait_for(manager.pre_weight_sync(_sync_req()), timeout=0.5)
      self.assertEqual(sampler.pause_calls, [("keep", False)])
      self.assertEqual(sampler.pre_kwargs, [{}])
      self.assertFalse(gen_task.done())

      await manager.weight_sync(_sync_req(1))
      await manager.post_weight_sync(_sync_req(1))
      self.assertEqual(sampler.resume_calls, 1)

      traj = await asyncio.wait_for(gen_task, timeout=2.0)
      # Start-of-turn stamping: started under v0, resumed under v1 -> v0.
      self.assertEqual(traj.policy_version, 0)

  async def test_case3_multi_turn_partial_rollout_off_drains_full_episode(self):
    sampler = _PauseTrackingSampler()
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(partial_rollout=False),
        sampler=sampler,
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    in_env_step = asyncio.Event()
    finish_turn2 = asyncio.Event()

    class _MultiTurnCollector(_NoopCollector):

      def pause(self):
        pass

      def resume(self):
        pass

      async def run_episode(self):
        v1 = sampler.policy_version
        in_env_step.set()
        await finish_turn2.wait()
        v2 = sampler.policy_version
        return datatypes.TrajectoryItem(
            prompt_id="p0",
            group_index=0,
            traj={},
            policy_version=min(v1, v2),
        )

    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _MultiTurnCollector,
    ):
      gen_task = asyncio.create_task(
          manager.generate(datatypes.RolloutRequest(prompt="p", prompt_id="p0"))
      )
      await asyncio.wait_for(in_env_step.wait(), timeout=2.0)

      pre_task = asyncio.create_task(manager.pre_weight_sync(_sync_req()))
      await asyncio.sleep(0.02)
      self.assertFalse(pre_task.done())

      finish_turn2.set()
      await asyncio.wait_for(pre_task, timeout=2.0)
      await manager.weight_sync(_sync_req(1))
      await manager.post_weight_sync(_sync_req(1))
      traj = await asyncio.wait_for(gen_task, timeout=2.0)

    self.assertEqual(traj.policy_version, 0)
    self.assertEqual(sampler.pause_calls, [("wait", True)])

  async def test_case4_multi_turn_partial_rollout_on_parks_mid_env_at_turn_boundary(
      self,
  ):
    sampler = _PauseTrackingSampler(partial_rollout=True)
    in_env_step = asyncio.Event()
    release_env_step = asyncio.Event()
    turn2_called_sampler = asyncio.Event()
    turn_versions_seen = []

    async def _sample_fn(req, **kwargs):
      del req, kwargs
      v = sampler.policy_version
      turn_versions_seen.append(v)
      if len(turn_versions_seen) == 2:
        turn2_called_sampler.set()
      return sampler_lib.SamplingResponse(
          request_id="req",
          text="ans",
          prompt_token_ids=np.array([1, 2], dtype=np.int32),
      )

    sampler.sample = _sample_fn

    budget_events: list[str] = []

    class _FakeInnerCollectEngine:

      def __init__(self, *, model_call, policy_version=0, **kwargs):
        del kwargs
        self._model_call = model_call
        self.policy_version = policy_version
        self._policy_versions = []

      def pause_budget(self) -> None:
        budget_events.append("pause")

      def resume_budget(self) -> None:
        budget_events.append("resume")

      async def collect(self, mode="Token"):
        del mode
        # Turn 1 under v0
        await self._model_call([{"role": "user", "content": "q1"}])
        self._policy_versions.append(self.policy_version)
        # Environment step in progress when weight sync begins
        in_env_step.set()
        await release_env_step.wait()
        # Turn 2 must block on the runner's pause gate until post_weight_sync
        await self._model_call([{"role": "user", "content": "q2"}])
        self._policy_versions.append(self.policy_version)
        return {
            "conversation_tokens": [1, 2, 3, 4],
            "status": "DONE",
            "policy_versions": self._policy_versions,
        }

    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(partial_rollout=True),
        sampler=sampler,
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
        tokenizer=types.SimpleNamespace(eos_token_id=2),
        chat_parser=types.SimpleNamespace(
            parse=lambda msgs, **kw: "prompt_str"
        ),
    )

    with mock.patch.object(
        manager_lib.episode_runner_lib.rl_collect_engine,
        "TrajectoryCollectEngine",
        _FakeInnerCollectEngine,
    ), mock.patch.object(
        manager_lib.episode_runner_lib,
        "_build_prompt",
        return_value=[1, 2],
    ):
      req = datatypes.RolloutRequest(
          prompt="multi-turn q",
          prompt_id="p_case4",
          group_index=0,
          max_response_length=32,
      )
      gen_task = asyncio.create_task(manager.generate(req))
      await asyncio.wait_for(in_env_step.wait(), timeout=2.0)

      # Trigger pre_weight_sync while episode is inside env.step().
      await asyncio.wait_for(manager.pre_weight_sync(_sync_req()), timeout=0.5)
      self.assertEqual(sampler.pause_calls, [("keep", False)])

      # Let env.step() finish while still in SYNCING; Turn 2 must park at the
      # runner's pause gate before calling sampler.sample().
      release_env_step.set()
      await asyncio.sleep(0.02)
      self.assertFalse(turn2_called_sampler.is_set())

      # Complete weight sync to v1 and resume.
      await manager.weight_sync(_sync_req(1))
      await manager.post_weight_sync(_sync_req(1))

      traj = await asyncio.wait_for(gen_task, timeout=2.0)

    self.assertTrue(turn2_called_sampler.is_set())
    self.assertEqual(turn_versions_seen, [0, 1])
    self.assertEqual(traj.policy_versions, [0, 1])
    # The weight-sync pause stops the episode timeout clock until resume.
    self.assertEqual(budget_events, ["pause", "resume"])

  async def test_fr1_synthetic_straggler_ab_benchmark(self):

    async def _run_scenario(partial_rollout: bool) -> list[int]:
      straggler_entered = asyncio.Event()
      release_straggler = asyncio.Event()

      sampler = _PauseTrackingSampler(partial_rollout=partial_rollout)
      manager = manager_lib.RolloutManager(
          config=rollout_worker.RolloutConfig(partial_rollout=partial_rollout),
          sampler=sampler,
          tokenizer="mock",
          chat_parser="mock",
          env_factory=_CaptureEnv,
          agent_factory=test_utils.MockAgent,
      )

      class _StragglerCollector(_NoopCollector):

        def __init__(self, traj_id, request, *args, **kwargs):
          super().__init__(traj_id, request, *args, **kwargs)
          self.request = request

        def pause(self):
          pass

        def resume(self):
          pass

        async def run_episode(self):
          start_v = sampler.policy_version
          if self.request.metadata.get("is_straggler", False):
            straggler_entered.set()
            await release_straggler.wait()
          while not sampler._unpaused.is_set():
            await asyncio.sleep(0.001)
          return datatypes.TrajectoryItem(
              prompt_id=self.request.prompt_id,
              group_index=self.request.group_index,
              traj={},
              policy_version=start_v,
          )

      requests = []
      # Group 0: 4 fast rollouts
      for g_idx in range(4):
        requests.append(
            datatypes.RolloutRequest(
                prompt="g0",
                prompt_id="group_0",
                group_index=g_idx,
                metadata={},
            )
        )
      # Group 1: 3 fast rollouts + 1 straggler rollout
      for g_idx in range(4):
        requests.append(
            datatypes.RolloutRequest(
                prompt="g1",
                prompt_id="group_1",
                group_index=g_idx,
                metadata={"is_straggler": True} if g_idx == 3 else {},
            )
        )

      with mock.patch.object(
          manager_lib.episode_runner_lib,
          "EpisodeRunner",
          _StragglerCollector,
      ):
        tasks = [asyncio.create_task(manager.generate(r)) for r in requests]
        # Wait for the 7 fast tasks to complete and the straggler to enter.
        await asyncio.gather(*tasks[:7])
        await straggler_entered.wait()

        if not partial_rollout:
          # Wait mode (partial_rollout=False): pre_weight_sync drains all
          # in-flight work before returning.
          pre_sync_task = asyncio.create_task(
              manager.pre_weight_sync(_sync_req())
          )
          for _ in range(3):
            await asyncio.sleep(0)
          self.assertFalse(pre_sync_task.done())
          release_straggler.set()
          await asyncio.wait_for(pre_sync_task, timeout=5.0)
          self.assertTrue(tasks[7].done())
          self.assertEqual(sampler.pause_calls, [("wait", True)])
          await manager.weight_sync(_sync_req(1))
          await manager.post_weight_sync(_sync_req(1))
          self.assertEqual(sampler.resume_calls, 1)
        else:
          # Keep mode (partial_rollout=True): pre_weight_sync completes
          # immediately while the straggler stays in-flight and is held by
          # the paused sampler until post_weight_sync resumes it.
          pre_sync_task = asyncio.create_task(
              manager.pre_weight_sync(_sync_req())
          )
          for _ in range(3):
            await asyncio.sleep(0)
          self.assertTrue(pre_sync_task.done())
          await pre_sync_task
          self.assertEqual(sampler.pause_calls, [("keep", False)])
          self.assertFalse(sampler._unpaused.is_set())
          release_straggler.set()
          for _ in range(3):
            await asyncio.sleep(0.002)
          self.assertFalse(tasks[7].done())
          await manager.weight_sync(_sync_req(1))
          await manager.post_weight_sync(_sync_req(1))
          self.assertEqual(sampler.resume_calls, 1)

        results = await asyncio.gather(*tasks)
        return [r.policy_version for r in results]

    wait_versions = await _run_scenario(partial_rollout=False)
    keep_versions = await _run_scenario(partial_rollout=True)

    self.assertEqual(wait_versions, [0] * 8)
    self.assertEqual(keep_versions, [0] * 8)

  async def test_routed_experts_encode_config_plumbed_to_collector(self):
    with self.assertRaisesRegex(
        ValueError, "routed_experts_encode_mode must be one of"
    ):
      rollout_worker.RolloutConfig(routed_experts_encode_mode="bad")

    for bad_num in (0, -3, True, False):
      with self.assertRaisesRegex(
          ValueError, "routed_experts_num_experts must be a positive int"
      ):
        rollout_worker.RolloutConfig(routed_experts_num_experts=bad_num)

    cfg = rollout_worker.RolloutConfig(
        routed_experts_encode_mode="uint10",
        routed_experts_num_experts=384,
    )
    manager = manager_lib.RolloutManager(
        config=cfg,
        sampler=_PauseTrackingSampler(),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    captured_kwargs = {}

    class _CapturingCollector(_NoopCollector):

      def __init__(self, traj_id, request, *args, **kwargs):
        super().__init__(traj_id, request, *args, **kwargs)
        captured_kwargs.update(kwargs)

    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _CapturingCollector,
    ):
      await manager.generate(
          datatypes.RolloutRequest(prompt="p", prompt_id="p0", group_index=0)
      )

    self.assertEqual(
        captured_kwargs["config"].routed_experts_encode_mode, "uint10"
    )
    self.assertEqual(captured_kwargs["config"].routed_experts_num_experts, 384)

  async def test_drain_timeout_default_and_validation(self):
    manager = manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_PauseTrackingSampler(),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=_CaptureEnv,
        agent_factory=test_utils.MockAgent,
    )
    self.assertEqual(manager.drain_timeout_s, 660.0)
    self.assertFalse(manager.partial_rollout)

    for invalid in (0, -5.0, float("nan"), float("inf"), True, False):
      with self.assertRaisesRegex(
          ValueError, "drain_timeout_s must be a positive finite number"
      ):
        manager_lib.RolloutManager(
            config=rollout_worker.RolloutConfig(),
            sampler=_PauseTrackingSampler(),
            tokenizer="mock",
            chat_parser="mock",
            env_factory=_CaptureEnv,
            agent_factory=test_utils.MockAgent,
            drain_timeout_s=invalid,
        )


class StagingReservationManagerTest(unittest.IsolatedAsyncioTestCase):

  def _make_staged_manager(
      self,
      *,
      max_bytes: int = 1024,
      sampler: Any = None,
      max_prompt_length: int = 16,
  ):
    cfg = rollout_worker.RolloutConfig(
        max_prompt_length=max_prompt_length,
        max_tokens_to_generate=16,
        return_routed_experts=True,
        routed_experts_encode_mode="uint10",
        routed_experts_num_experts=384,
    )
    buf = sb_lib.RolloutStagingBuffer(
        "rollout-0", "inst-0", max_bytes=max_bytes
    )
    active_sampler = sampler or test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        response_tokens_per_turn=8,
        min_turns=0,
        routed_experts_shape_spec=(2, 4),
        num_experts=384,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=active_sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
        staging_buffer=buf,
    )
    return mgr, buf

  async def test_missing_max_response_length_fails_fast(self):
    mgr, buf = self._make_staged_manager()
    with self.assertRaisesRegex(ValueError, "max_response_length"):
      await mgr.generate(
          datatypes.RolloutRequest(
              prompt="hi",
              prompt_id="p0",
              max_response_length=None,
              stage_routed_experts=True,
          )
      )
    self.assertEqual(buf.reserved_bytes, 0)

  async def test_done_callback_reclaims_reservation_on_pre_step_and_mid_cancel(
      self,
  ):
    entered = asyncio.Event()
    unblock = asyncio.Event()

    class _BlockingSampler(test_utils.MockBaseSamplerImpl):

      async def sample(self, sampling_requests):
        entered.set()
        await unblock.wait()
        return await super().sample(sampling_requests)

    mgr, buf = self._make_staged_manager(
        sampler=_BlockingSampler(
            default_delay=0.0, routed_experts_shape_spec=(2, 4)
        )
    )
    req = datatypes.RolloutRequest(
        prompt="hi",
        prompt_id="p_cancel",
        max_turns=1,
        max_response_length=16,
        stage_routed_experts=True,
    )

    # 1. Cancel mid-sampling after `sample()` has started.
    gen_mid = asyncio.create_task(mgr.generate(req))
    await entered.wait()
    self.assertEqual(buf.reserved_bytes, (16 + 16) * 10)
    mgr.cancel_all()
    with self.assertRaises(asyncio.CancelledError):
      await gen_mid
    self.assertEqual(buf.reserved_bytes, 0)

    # 2. Cancel BEFORE `_run_and_enqueue` executes its first coroutine step!
    entered.clear()
    gen_pre = asyncio.create_task(mgr.generate(req))
    # One event-loop turn lets `_generate_one` pass `reserve()` and
    # `wait_for_admission()` and schedule `task`, then cancel immediately.
    await asyncio.sleep(0)
    mgr.cancel_all()
    with self.assertRaises(asyncio.CancelledError):
      await gen_pre
    self.assertEqual(buf.reserved_bytes, 0)
    self.assertEqual(mgr.active_tasks, ())

  async def test_holding_reservation_across_sync_preserves_fifo_order(self):
    admitted: list[str] = []

    class _OrderRecordingCollector:

      def __init__(self, traj_id, request, **kwargs):
        del kwargs
        self.traj_id = traj_id
        self.request = request
        self.is_done = False
        self.is_paused = False

      def pause(self):
        self.is_paused = True

      def resume(self):
        self.is_paused = False

      def cancel(self):
        self.is_done = True

      async def run_episode(self):
        admitted.append(self.request.prompt_id)
        return datatypes.TrajectoryItem(
            prompt_id=self.request.prompt_id,
            group_index=0,
            traj={
                "status": "SUCCEEDED",
                "prompt_tokens": np.array([1, 2], dtype=np.int32),
                "conversation_tokens": np.array([3, 4], dtype=np.int32),
                "conversation_masks": np.array([1.0, 1.0], dtype=np.float32),
                "routed_experts": np.ones((4, 2, 1, 5), dtype=np.uint8),
            },
        )

    # Capacity 320 bytes = exactly 1 slot of (16 + 16) * 10 = 320 bytes.
    mgr, buf = self._make_staged_manager(max_bytes=320)
    await mgr.pre_weight_sync(_sync_req())  # Close admission (SYNCING).

    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _OrderRecordingCollector,
    ):
      t_first = asyncio.create_task(
          mgr.generate(
              datatypes.RolloutRequest(
                  prompt="p",
                  prompt_id="first",
                  max_response_length=16,
                  stage_routed_experts=True,
              )
          )
      )
      await asyncio.sleep(0.01)
      # `t_first` holds the sole 320B reservation across SYNCING without
      # blocking `drain()`, while `t_second` queues behind it in `reserve()`.
      self.assertEqual(buf.reserved_bytes, 320)
      t_second = asyncio.create_task(
          mgr.generate(
              datatypes.RolloutRequest(
                  prompt="p",
                  prompt_id="second",
                  max_response_length=16,
                  stage_routed_experts=True,
              )
          )
      )
      await asyncio.sleep(0.01)

      await mgr.post_weight_sync(datatypes.WeightSyncRequest(policy_version=1))
      item_first = await t_first
      assert isinstance(item_first, datatypes.TrajectoryItem)
      assert item_first.routed_experts_ref is not None
      buf.release_staged([item_first.routed_experts_ref.ref_id])
      item_second = await t_second
      assert isinstance(item_second, datatypes.TrajectoryItem)
      assert item_second.routed_experts_ref is not None
      buf.release_staged([item_second.routed_experts_ref.ref_id])

    self.assertEqual(admitted, ["first", "second"])
    self.assertEqual(buf.used_bytes, 0)
    self.assertEqual(buf.reserved_bytes, 0)

  async def test_invalid_zero_mask_trajectory_skips_staging_and_cancels_quota(
      self,
  ):
    class _ZeroMaskCollector:

      def __init__(self, traj_id, request, **kwargs):
        del kwargs
        self.traj_id = traj_id
        self.request = request
        self.is_done = False
        self.is_paused = False

      async def run_episode(self):
        return datatypes.TrajectoryItem(
            prompt_id=self.request.prompt_id,
            group_index=0,
            traj={
                "status": "MAX_CONTEXT_LIMIT_REACHED",
                "prompt_tokens": np.array([1, 2], dtype=np.int32),
                "conversation_tokens": np.array([3, 4], dtype=np.int32),
                "conversation_masks": np.zeros(2, dtype=np.float32),
                "routed_experts": np.ones((4, 2, 1, 5), dtype=np.uint8),
            },
        )

    mgr, buf = self._make_staged_manager(max_bytes=640)
    with mock.patch.object(
        manager_lib.episode_runner_lib,
        "EpisodeRunner",
        _ZeroMaskCollector,
    ):
      item = await mgr.generate(
          datatypes.RolloutRequest(
              prompt="p",
              prompt_id="overlong",
              max_response_length=16,
              stage_routed_experts=True,
          )
      )
    assert isinstance(item, datatypes.TrajectoryItem)
    self.assertFalse(item.is_valid)
    self.assertIsNone(item.routed_experts_ref)
    self.assertNotIn("routed_experts", item.traj)
    self.assertEqual(buf.used_bytes, 0)
    self.assertEqual(buf.reserved_bytes, 0)

  async def test_stage_routed_experts_without_routed_output_returns_tombstone(
      self,
  ):
    # The sampler's own config does not ask for routed experts.
    mgr, buf = self._make_staged_manager(
        max_bytes=2048,
        max_prompt_length=128,
        sampler=test_utils.MockBaseSamplerImpl(
            default_delay=0.0,
            response_tokens_per_turn=8,
            min_turns=0,
            routed_experts_shape_spec=(2, 4),
            num_experts=384,
        ),
    )
    res = await mgr.generate(
        datatypes.RolloutRequest(
            prompt="p",
            prompt_id="missing_routed",
            max_turns=1,
            max_response_length=16,
            stage_routed_experts=True,
        )
    )
    self.assertIsInstance(res, trajectory_types.TrajectoryError)
    assert isinstance(res, trajectory_types.TrajectoryError)
    self.assertIn("produced no routed_experts", res.error_message)
    self.assertEqual(buf.used_bytes, 0)
    self.assertEqual(buf.reserved_bytes, 0)

  async def test_cancellation_duplicate_traj_id_and_post_weight_sync_order(
      self,
  ):
    mgr, buf = self._make_staged_manager(max_bytes=4096, max_prompt_length=128)
    gate = asyncio.Event()
    orig_sample = mgr.sampler.sample
    seen_dup_req_ids: list[str] = []

    async def _gated_sample(req):
      if req.request_id == "traj_dup_g0" or req.request_id.startswith(
          ("traj_dup_g0#", "traj_dup_g0:")
      ):
        seen_dup_req_ids.append(req.request_id)
        await gate.wait()
      return await orig_sample(req)

    mgr.sampler.sample = _gated_sample

    # Duplicate traj_id ("traj_dup_g0") requests remain independently tracked.
    req_dup = datatypes.RolloutRequest(
        prompt="p",
        prompt_id="dup",
        group_index=0,
        max_turns=1,
        max_response_length=16,
        stage_routed_experts=True,
    )
    t1 = asyncio.create_task(mgr.generate(req_dup))
    t2 = asyncio.create_task(mgr.generate(req_dup))
    await asyncio.sleep(0.02)
    self.assertEqual(len(mgr.active_tasks), 2)
    self.assertEqual(len(seen_dup_req_ids), 2)
    self.assertEqual(len(set(seen_dup_req_ids)), 2)
    gate.set()
    r1, r2 = await asyncio.gather(t1, t2)
    self.assertEqual(mgr.active_tasks, ())
    buf.release_staged(
        [r1.routed_experts_ref.ref_id, r2.routed_experts_ref.ref_id]
    )
    self.assertEqual(buf.used_bytes, 0)

    # Batch generate failure cancels siblings and reclaims completed refs.
    req_ok = datatypes.RolloutRequest(
        prompt="p",
        prompt_id="ok_sib",
        group_index=0,
        max_turns=1,
        max_response_length=16,
        stage_routed_experts=True,
    )
    req_bad = datatypes.RolloutRequest(
        prompt="p",
        prompt_id="bad_sib",
        group_index=0,
        max_turns=1,
        max_response_length=0,
        stage_routed_experts=True,
    )
    with self.assertRaisesRegex(ValueError, "max_response_length"):
      await mgr.generate([req_ok, req_bad])
    self.assertEqual(buf.used_bytes, 0)
    self.assertEqual(buf.reserved_bytes, 0)

    # RolloutManager.post_weight_sync updates staging buffer version before
    # reopening admission.
    sync_req = datatypes.WeightSyncRequest(controller_id="c", policy_version=2)
    await mgr.pre_weight_sync(sync_req)
    await mgr.weight_sync(sync_req)
    await mgr.post_weight_sync(sync_req)
    self.assertEqual(mgr._policy_version, 2)
    item = await mgr.generate(req_ok)
    assert isinstance(item, datatypes.TrajectoryItem)
    assert item.routed_experts_ref is not None
    evicted = buf.on_post_weight_sync(3, min_retained_policy_version=3)
    self.assertEqual(evicted, 1)


class InflightPhaseCountsTest(unittest.IsolatedAsyncioTestCase):

  def _make_manager(
      self,
      *,
      partial_rollout: bool = False,
      sampler: sampler_lib.Sampler | None = None,
      env_factory: Any = test_utils.MockEnvironment,
      drain_timeout_s: float = 5.0,
  ) -> manager_lib.RolloutManager:
    return manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(partial_rollout=partial_rollout),
        sampler=sampler
        or test_utils.MockBaseSamplerImpl(
            sampler_name="phase_sampler", default_delay=0.0
        ),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=env_factory,
        agent_factory=test_utils.MockAgent,
        drain_timeout_s=drain_timeout_s,
    )

  @contextlib.asynccontextmanager
  async def _running_decode_and_env(
      self,
      *,
      partial_rollout: bool = False,
      drain_timeout_s: float = 5.0,
  ):
    decode_entered = asyncio.Event()
    decode_release = asyncio.Event()
    env_entered = threading.Event()
    env_release = threading.Event()
    pause_reset_entered = threading.Event()
    pause_reset_release = threading.Event()
    pre_sync_entered = asyncio.Event()
    pre_sync_release = asyncio.Event()

    class _PhaseEnv(test_utils.MockEnvironment):

      def __init__(self, reset_gate: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self._reset_gate = reset_gate

      def reset(self, seed=None, options=None):
        if self._reset_gate == "env":
          env_entered.set()
          env_release.wait(timeout=5.0)
        elif self._reset_gate == "pause":
          pause_reset_entered.set()
          pause_reset_release.wait(timeout=5.0)
        return super().reset(seed=seed, options=options)

    class _PhaseSampler(test_utils.MockBaseSamplerImpl):

      def __init__(self):
        super().__init__(sampler_name="phase_sampler", default_delay=0.0)
        self.fail_pre = False
        self.gate_pre = False

      async def sample(self, req):
        if req.request_id == "traj_dec_g0" or req.request_id.startswith(
            ("traj_dec_g0#", "traj_dec_g0:")
        ):
          decode_entered.set()
          await decode_release.wait()
        return await super().sample(req)

      async def pre_weight_sync(self, sync_request=None, **kwargs):
        del sync_request, kwargs
        if self.gate_pre:
          pre_sync_entered.set()
          await pre_sync_release.wait()
        if self.fail_pre:
          raise RuntimeError("pre_weight_sync failed")
        return "ok"

    sampler = _PhaseSampler()
    mgr = self._make_manager(
        partial_rollout=partial_rollout,
        sampler=sampler,
        env_factory=_PhaseEnv,
        drain_timeout_s=drain_timeout_s,
    )
    req_dec = datatypes.RolloutRequest(
        prompt="dec", prompt_id="dec", group_index=0, max_turns=1
    )
    req_env = datatypes.RolloutRequest(
        prompt="env",
        prompt_id="env",
        group_index=0,
        max_turns=1,
        metadata={"env_config": {"reset_gate": "env"}},
    )
    t_dec = asyncio.create_task(mgr.generate(req_dec))
    t_env = asyncio.create_task(mgr.generate(req_env))
    try:
      await asyncio.wait_for(decode_entered.wait(), timeout=5.0)
      self.assertTrue(await asyncio.to_thread(env_entered.wait, 5.0))
      yield types.SimpleNamespace(
          mgr=mgr,
          sampler=sampler,
          pre_sync_entered=pre_sync_entered,
          pre_sync_release=pre_sync_release,
          pause_reset_entered=pause_reset_entered,
          pause_reset_release=pause_reset_release,
      )
    finally:
      pre_sync_release.set()
      pause_reset_release.set()
      decode_release.set()
      env_release.set()
      mgr.resume_all()
      await asyncio.gather(t_dec, t_env)

  async def test_idle_returns_all_zero_phases(self):
    mgr = self._make_manager()
    self.assertEqual(
        mgr.inflight_phase_counts(),
        {"sampling": 0, "env": 0, "paused": 0},
    )

  async def test_concurrent_sampling_env_and_paused_counts(self):
    req_pause = datatypes.RolloutRequest(
        prompt="pause",
        prompt_id="pause",
        group_index=0,
        max_turns=1,
        metadata={"env_config": {"reset_gate": "pause"}},
    )
    async with self._running_decode_and_env() as ctx:
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 1, "env": 1, "paused": 0},
      )

      # Hold a third request in reset(), pause via the public `pause_all()`
      # seam (active decode stays in `sampling` and held env stays in
      # `env`), then release reset() so it parks in `paused`.
      t_pause = asyncio.create_task(ctx.mgr.generate(req_pause))
      try:
        self.assertTrue(
            await asyncio.to_thread(ctx.pause_reset_entered.wait, 5.0)
        )
        ctx.mgr.pause_all()
        ctx.pause_reset_release.set()
        await test_utils.wait_until(
            lambda: ctx.mgr.inflight_phase_counts()["paused"] == 1
        )
        self.assertEqual(
            ctx.mgr.inflight_phase_counts(),
            {"sampling": 1, "env": 1, "paused": 1},
        )
      finally:
        ctx.pause_reset_release.set()
        ctx.mgr.resume_all()
        await t_pause

    self.assertEqual(
        ctx.mgr.inflight_phase_counts(),
        {"sampling": 0, "env": 0, "paused": 0},
    )

  async def test_unknown_collector_phase_raises_key_error(self):
    async with self._running_decode_and_env() as ctx:
      with mock.patch.object(
          episode_runner_lib.EpisodeRunner,
          "inflight_phase",
          new_callable=mock.PropertyMock,
          return_value="bogus_phase",
      ):
        with self.assertRaises(KeyError):
          ctx.mgr.inflight_phase_counts()

  async def test_create_task_failure_does_not_leak_inflight_collector(self):
    mgr = self._make_manager()
    req = datatypes.RolloutRequest(
        prompt="boom", prompt_id="boom", group_index=0, max_turns=1
    )

    def _fail_create_task(coro, *args, **kwargs):
      del args, kwargs
      coro.close()
      raise RuntimeError("create_task failed")

    with mock.patch.object(
        manager_lib.asyncio, "create_task", side_effect=_fail_create_task
    ):
      with self.assertRaisesRegex(RuntimeError, "create_task failed"):
        await mgr.generate(req)
    self.assertEqual(
        mgr.inflight_phase_counts(),
        {"sampling": 0, "env": 0, "paused": 0},
    )

  async def test_inflight_phase_counts_zero_inside_on_complete_callback(self):
    mgr = self._make_manager()
    req = datatypes.RolloutRequest(
        prompt="done", prompt_id="done", group_index=0, max_turns=1
    )
    counts_during_callback: list[dict[str, int]] = []
    await mgr.generate(
        req,
        on_complete=lambda _: counts_during_callback.append(
            mgr.inflight_phase_counts()
        ),
    )
    self.assertEqual(
        counts_during_callback,
        [{"sampling": 0, "env": 0, "paused": 0}],
    )

  async def test_cancel_all_before_task_starts_clears_inflight_collector(self):
    mgr = self._make_manager()
    req = datatypes.RolloutRequest(
        prompt="cancel", prompt_id="cancel", group_index=0, max_turns=1
    )
    counts_before_cancel: list[dict[str, int]] = []

    def _cancel_before_episode_starts():
      counts_before_cancel.append(mgr.inflight_phase_counts())
      mgr.cancel_all()

    gen_task = asyncio.create_task(mgr.generate(req))
    asyncio.get_running_loop().call_soon(_cancel_before_episode_starts)
    with self.assertRaises(asyncio.CancelledError):
      await gen_task
    self.assertEqual(
        counts_before_cancel,
        [{"sampling": 0, "env": 1, "paused": 0}],
    )
    self.assertEqual(
        mgr.inflight_phase_counts(),
        {"sampling": 0, "env": 0, "paused": 0},
    )

  async def test_inflight_phase_counts_blocks_on_collectors_lock(self):
    # `partial_rollout=True` on a fresh manager (with `_traffic_inst is None`)
    # also verifies that off-loop OTel scrapes do not lazily construct a
    # TrafficController (which requires a running event loop).
    mgr = self._make_manager(partial_rollout=True)
    entered = threading.Event()
    finished = threading.Event()
    result: list[dict[str, int]] = []

    def _reader():
      entered.set()
      result.append(mgr.inflight_phase_counts())
      finished.set()

    with mgr._collectors_lock:
      reader = threading.Thread(target=_reader, daemon=True)
      reader.start()
      self.assertTrue(entered.wait(timeout=5.0))
      self.assertFalse(finished.wait(timeout=0.05))
    self.assertTrue(finished.wait(timeout=5.0))
    reader.join(timeout=5.0)
    self.assertEqual(result, [{"sampling": 0, "env": 0, "paused": 0}])

  async def test_partial_rollout_weight_sync_reclassifies_sampling_as_paused(
      self,
  ):
    async with self._running_decode_and_env(partial_rollout=True) as ctx:
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 1, "env": 1, "paused": 0},
      )
      sync_req = _sync_req(2)
      ctx.sampler.gate_pre = True
      pre_task = asyncio.create_task(ctx.mgr.pre_weight_sync(sync_req))
      await asyncio.wait_for(ctx.pre_sync_entered.wait(), timeout=5.0)
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 0, "env": 1, "paused": 1},
      )
      ctx.pre_sync_release.set()
      await asyncio.wait_for(pre_task, timeout=5.0)
      await ctx.mgr.weight_sync(sync_req)
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 0, "env": 1, "paused": 1},
      )
      await ctx.mgr.post_weight_sync(sync_req)
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 1, "env": 1, "paused": 0},
      )

  async def test_partial_rollout_duplicate_pre_sync_failure_preserves_paused(
      self,
  ):
    async with self._running_decode_and_env(partial_rollout=True) as ctx:
      sync_req = _sync_req(2)
      await ctx.mgr.pre_weight_sync(sync_req)
      ctx.sampler.fail_pre = True
      with self.assertRaisesRegex(RuntimeError, "pre_weight_sync failed"):
        await ctx.mgr.pre_weight_sync(sync_req)
      ctx.sampler.fail_pre = False
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 0, "env": 1, "paused": 1},
      )
      await ctx.mgr.post_weight_sync(sync_req)
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 1, "env": 1, "paused": 0},
      )

  async def test_partial_rollout_failed_pre_sync_recovers_on_abort(self):
    async with self._running_decode_and_env(partial_rollout=True) as ctx:
      ctx.sampler.fail_pre = True
      with self.assertRaisesRegex(RuntimeError, "pre_weight_sync failed"):
        await ctx.mgr.pre_weight_sync(_sync_req(3))
      ctx.sampler.fail_pre = False
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 0, "env": 1, "paused": 1},
      )
      await ctx.mgr.abort_weight_sync(_sync_req(3))
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 1, "env": 1, "paused": 0},
      )

  async def test_non_partial_rollout_weight_sync_preserves_sampling_phase(self):
    async with self._running_decode_and_env(
        partial_rollout=False, drain_timeout_s=0.01
    ) as ctx:
      await ctx.mgr.pre_weight_sync(_sync_req(4))
      self.assertEqual(
          ctx.mgr.inflight_phase_counts(),
          {"sampling": 1, "env": 1, "paused": 0},
      )
      await ctx.mgr.post_weight_sync(_sync_req(4))


class RolloutManagerWeightSyncMetricsTest(unittest.IsolatedAsyncioTestCase):

  def _make_manager(
      self, weight_sync_return: Any
  ) -> manager_lib.RolloutManager:
    class _MetricsSampler(_FakeSampler):

      async def weight_sync(self, sync_request=None, **kwargs):
        del sync_request, kwargs
        return weight_sync_return

    return manager_lib.RolloutManager(
        config=rollout_worker.RolloutConfig(),
        sampler=_MetricsSampler([]),
        tokenizer="mock",
        chat_parser="mock",
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
    )

  async def test_weight_sync_forwards_non_empty_weight_sync_metrics(self):
    metrics = {"h2h_recv_span_ms": 42.5, "h2d_active_ms": 88.0}
    mgr = self._make_manager({"weight_sync_metrics": metrics})
    res = await mgr.weight_sync(_sync_req(5))
    self.assertEqual(
        res,
        {
            "policy_version": 5,
            "weight_sync_metrics": {
                "h2h_recv_span_ms": 42.5,
                "h2d_active_ms": 88.0,
            },
        },
    )

  async def test_weight_sync_returns_plain_policy_version_when_no_metrics(self):
    for sampler_return in (
        None,
        5,
        {},
        {"other_key": 1},
        {"weight_sync_metrics": {}},
        {"weight_sync_metrics": None},
        {"weight_sync_metrics": "not_a_mapping"},
        {"weight_sync_metrics": 1},
        {"weight_sync_metrics": [1, 2]},
    ):
      with self.subTest(sampler_return=sampler_return):
        mgr = self._make_manager(sampler_return)
        self.assertEqual(await mgr.weight_sync(_sync_req(5)), 5)


class ResumePreflightRoutedExpertsTest(unittest.IsolatedAsyncioTestCase):

  def _make_manager(
      self,
      *,
      store: in_memory_store.InMemoryTrajectoryStore[Any],
      return_routed_experts: bool = True,
      store_routed_experts: bool = False,
      routed_experts_shape_spec: tuple[int, int] | None = (2, 4),
      use_staging_buffer: bool = True,
      max_prompt_length: int = 128,
      min_turns: int = 0,
  ) -> tuple[
      manager_lib.RolloutManager,
      test_utils.MockBaseSamplerImpl,
      sb_lib.RolloutStagingBuffer | None,
  ]:
    cfg = rollout_worker.RolloutConfig(
        max_prompt_length=max_prompt_length,
        max_tokens_to_generate=16,
        return_routed_experts=return_routed_experts,
        store_routed_experts=store_routed_experts,
        routed_experts_encode_mode="uint10",
        routed_experts_num_experts=384,
    )
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        response_tokens_per_turn=4,
        min_turns=min_turns,
        routed_experts_shape_spec=routed_experts_shape_spec,
        num_experts=384,
        config=cfg,
    )
    buf = (
        sb_lib.RolloutStagingBuffer("rollout-0", "inst-0", max_bytes=4096)
        if use_staging_buffer
        else None
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=_StatelessMockEnvironment,
        agent_factory=test_utils.MockAgent,
        trajectory_store=store,
        staging_buffer=buf,
    )
    return mgr, sampler, buf

  def _seed_attempt(
      self,
      store: in_memory_store.InMemoryTrajectoryStore[Any],
      traj_id: str,
      *,
      status: str,
      include_routed: bool,
      prompt_len: int = 2,
      asst_len: int = 4,
      env_len: int = 3,
  ) -> None:
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=traj_id,
        attempt=1,
        agent=trajectory_lib.Agent(name="mock_agent", version="1"),
        status=status,
        total_reward=1.0 if status == "SUCCEEDED" else None,
    )
    prompt_tokens = np.arange(10, 10 + prompt_len, dtype=np.int32)
    asst_tokens = np.arange(100, 100 + asst_len, dtype=np.int32)
    asst_masks = np.ones(asst_len, dtype=np.int32)
    prefill = None
    if include_routed:
      prefill = packing.encode_routed_experts(
          np.ones((prompt_len + asst_len - 1, 2, 4), dtype=np.int16),
          mode="uint10",
          num_experts=384,
          batched=False,
      )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="Solve",
            env_tokens=prompt_tokens,
        ),
        meta,
    )
    store.add_step(
        trajectory_types.TunixAgentStep(
            step_id=1,
            source=trajectory_lib.Source.AGENT,
            message="a0",
            assistant_tokens=asst_tokens,
            assistant_masks=asst_masks,
            logprobs=np.zeros(asst_len, dtype=np.float32),
            policy_version=0,
            prefill_routed_experts=prefill,
            prefill_start=0 if include_routed else None,
            prefill_num_context=prompt_len if include_routed else None,
        ),
        meta,
    )
    is_done = status == "SUCCEEDED"
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="o0",
            reward=1.0 if is_done else 0.1,
            done=is_done,
            env_tokens=(
                None
                if is_done
                else np.arange(200, 200 + env_len, dtype=np.int32)
            ),
            env_masks=None if is_done else np.zeros(env_len, dtype=np.int32),
        ),
        meta,
    )

  async def test_completed_without_routed_resets_when_stage_or_sampler_r3(
      self,
  ):
    for name, stage_routed, use_buf in (
        ("relay_staged", True, True),
        ("sampler_r3_unstaged", False, False),
    ):
      with self.subTest(name=name):
        store = in_memory_store.InMemoryTrajectoryStore()
        mgr, sampler, buf = self._make_manager(
            store=store,
            store_routed_experts=False,
            use_staging_buffer=use_buf,
        )
        req = datatypes.RolloutRequest(
            prompt="Solve",
            prompt_id=f"p_comp_{name}",
            rollout_attempt=1,
            resume=True,
            max_turns=1,
            max_response_length=16,
            stage_routed_experts=stage_routed,
        )
        self._seed_attempt(
            store, req.traj_id, status="SUCCEEDED", include_routed=False
        )

        item = await mgr.generate(req)
        self.assertIsInstance(item, datatypes.TrajectoryItem)
        assert isinstance(item, datatypes.TrajectoryItem)
        self.assertTrue(item.is_valid)
        self.assertEqual(sampler.sample_calls, 1)
        if stage_routed:
          assert buf is not None
          self.assertIsNotNone(item.routed_experts_ref)
          assert item.routed_experts_ref is not None
          self.assertGreater(buf.used_bytes, 0)
          self.assertEqual(buf.reserved_bytes, 0)
          buf.release_staged([item.routed_experts_ref.ref_id])
          self.assertEqual(buf.used_bytes, 0)
        else:
          self.assertIsNotNone(item.traj["routed_experts"])

  async def test_running_prefix_without_routed_resets_when_stage_or_sampler_r3(
      self,
  ):
    for name, stage_routed, use_buf in (
        ("relay_staged", True, True),
        ("sampler_r3_unstaged", False, False),
    ):
      with self.subTest(name=name):
        store = in_memory_store.InMemoryTrajectoryStore()
        mgr, sampler, buf = self._make_manager(
            store=store,
            store_routed_experts=False,
            use_staging_buffer=use_buf,
            min_turns=0,
        )
        req = datatypes.RolloutRequest(
            prompt="Solve",
            prompt_id=f"p_run_{name}",
            rollout_attempt=1,
            resume=True,
            max_turns=2,
            max_response_length=16,
            stage_routed_experts=stage_routed,
            metadata={"env_config": {"max_steps": 2}},
        )
        self._seed_attempt(
            store, req.traj_id, status="RUNNING", include_routed=False
        )

        item = await mgr.generate(req)
        self.assertIsInstance(item, datatypes.TrajectoryItem)
        assert isinstance(item, datatypes.TrajectoryItem)
        self.assertTrue(item.is_valid)
        self.assertEqual(sampler.sample_calls, 1)
        if stage_routed:
          assert buf is not None
          self.assertIsNotNone(item.routed_experts_ref)
          assert item.routed_experts_ref is not None
          self.assertEqual(buf.reserved_bytes, 0)
          buf.release_staged([item.routed_experts_ref.ref_id])
        else:
          self.assertIsNotNone(item.traj["routed_experts"])

  async def test_completed_with_routed_rehydrates_and_stages(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    mgr, sampler, buf = self._make_manager(
        store=store,
        store_routed_experts=False,
        use_staging_buffer=True,
    )
    assert buf is not None
    req = datatypes.RolloutRequest(
        prompt="Solve",
        prompt_id="p_comp_present",
        rollout_attempt=1,
        resume=True,
        max_turns=1,
        max_response_length=16,
        stage_routed_experts=True,
    )
    self._seed_attempt(
        store, req.traj_id, status="SUCCEEDED", include_routed=True
    )

    item = await mgr.generate(req)
    self.assertIsInstance(item, datatypes.TrajectoryItem)
    assert isinstance(item, datatypes.TrajectoryItem)
    self.assertEqual(sampler.sample_calls, 0)
    self.assertIsNotNone(item.routed_experts_ref)
    assert item.routed_experts_ref is not None
    self.assertGreater(buf.used_bytes, 0)
    self.assertEqual(buf.reserved_bytes, 0)
    buf.release_staged([item.routed_experts_ref.ref_id])
    self.assertEqual(buf.used_bytes, 0)

  async def test_dense_non_r3_completed_rehydrates_without_routed_experts(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    mgr, sampler, _ = self._make_manager(
        store=store,
        return_routed_experts=False,
        store_routed_experts=False,
        routed_experts_shape_spec=None,
        use_staging_buffer=False,
    )
    req = datatypes.RolloutRequest(
        prompt="Solve",
        prompt_id="p_dense",
        rollout_attempt=1,
        resume=True,
        max_turns=1,
        max_response_length=16,
        stage_routed_experts=False,
    )
    self._seed_attempt(
        store, req.traj_id, status="SUCCEEDED", include_routed=False
    )

    item = await mgr.generate(req)
    self.assertIsInstance(item, datatypes.TrajectoryItem)
    assert isinstance(item, datatypes.TrajectoryItem)
    self.assertEqual(sampler.sample_calls, 0)
    self.assertIsNone(item.traj["routed_experts"])

  async def test_running_prefix_with_routed_resumes_past_max_prompt_length(
      self,
  ):
    store = in_memory_store.InMemoryTrajectoryStore()
    # Turn-0 prompt (4 tokens) <= max_prompt_length (8), while Turn-0 prompt +
    # inherited assistant/env prefix (4 + 4 + 3 = 11 tokens) > 8.
    mgr, sampler, buf = self._make_manager(
        store=store,
        store_routed_experts=True,
        use_staging_buffer=True,
        max_prompt_length=8,
        min_turns=0,
    )
    assert buf is not None
    req = datatypes.RolloutRequest(
        prompt="Solve",
        prompt_id="p_resume_cont",
        rollout_attempt=1,
        resume=True,
        max_turns=2,
        max_response_length=16,
        stage_routed_experts=True,
        metadata={"env_config": {"max_steps": 2}},
    )
    self._seed_attempt(
        store,
        req.traj_id,
        status="RUNNING",
        include_routed=True,
        prompt_len=4,
        asst_len=4,
        env_len=3,
    )

    item = await mgr.generate(req)
    self.assertIsInstance(item, datatypes.TrajectoryItem)
    assert isinstance(item, datatypes.TrajectoryItem)
    self.assertTrue(item.is_valid)
    self.assertEqual(sampler.sample_calls, 1)
    self.assertIsNotNone(item.routed_experts_ref)
    assert item.routed_experts_ref is not None
    self.assertEqual(buf.reserved_bytes, 0)
    buf.release_staged([item.routed_experts_ref.ref_id])


class RolloutManagerTopkPreflightTest(unittest.IsolatedAsyncioTestCase):

  def _seed_attempt(
      self,
      store: in_memory_store.InMemoryTrajectoryStore[Any],
      traj_id: str,
      *,
      status: str,
  ) -> None:
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=traj_id,
        attempt=1,
        agent=trajectory_lib.Agent(name="mock_agent", version="1"),
        status=status,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="Solve",
            env_tokens=np.array([10, 11], dtype=np.int32),
        ),
        meta,
    )
    store.add_step(
        trajectory_types.TunixAgentStep(
            step_id=1,
            source=trajectory_lib.Source.AGENT,
            message="step0",
            assistant_tokens=np.array([20, 21], dtype=np.int32),
            assistant_masks=np.array([1, 1], dtype=np.int32),
            logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            policy_version=0,
        ),
        meta,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="obs0",
            reward=1.0,
            done=(status == "SUCCEEDED"),
            env_tokens=(
                None
                if status == "SUCCEEDED"
                else np.array([30, 31], dtype=np.int32)
            ),
            env_masks=(
                None
                if status == "SUCCEEDED"
                else np.array([0, 0], dtype=np.int32)
            ),
        ),
        meta,
    )

  def _make_topk_manager(
      self,
      store: in_memory_store.InMemoryTrajectoryStore[Any],
      *,
      num_logprobs: int,
  ) -> tuple[manager_lib.RolloutManager, test_utils.MockBaseSamplerImpl]:
    cfg = rollout_worker.RolloutConfig(
        num_logprobs=num_logprobs,
        return_logprobs=False,
        max_tokens_to_generate=4,
    )

    class _TopkSampler(test_utils.MockBaseSamplerImpl):

      def _sample_single(self, req: sampler_lib.SamplingRequest):
        resp = super()._sample_single(req)
        if self.config.num_logprobs > 1:
          n = int(resp.token_ids.shape[0])
          k = self.config.num_logprobs
          resp.topk_token_ids = np.tile(np.arange(k, dtype=np.int32), (n, 1))
          resp.topk_logprobs = np.full((n, k), -0.5, dtype=np.float32)
        return resp

    sampler = _TopkSampler(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=_StatelessMockEnvironment,
        agent_factory=test_utils.MockAgent,
        env_config={"max_steps": 2},
        trajectory_store=store,
    )
    return mgr, sampler

  async def test_completed_trajectory_clean_resets_when_num_logprobs_gt_1(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req_reset = datatypes.RolloutRequest(
        request_id="req_completed_topk",
        prompt="Solve",
        prompt_id="p_completed_topk",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    self._seed_attempt(store, req_reset.traj_id, status="SUCCEEDED")
    mgr_topk, sampler_topk = self._make_topk_manager(store, num_logprobs=2)
    item = await mgr_topk.generate(req_reset)
    self.assertIsInstance(item, datatypes.TrajectoryItem)
    assert isinstance(item, datatypes.TrajectoryItem)
    self.assertEqual(sampler_topk.sample_calls, 1)
    self.assertIsNotNone(item.traj["old_topk_token_ids"])
    self.assertIsNotNone(item.traj["old_topk_logprobs"])

    # Control: num_logprobs=1 preserves zero-sandbox Stage 1 rehydration.
    req_rehydrate = datatypes.RolloutRequest(
        request_id="req_completed_no_topk",
        prompt="Solve",
        prompt_id="p_completed_no_topk",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    self._seed_attempt(store, req_rehydrate.traj_id, status="SUCCEEDED")
    mgr_plain, sampler_plain = self._make_topk_manager(store, num_logprobs=1)
    rehydrated = await mgr_plain.generate(req_rehydrate)
    self.assertIsInstance(rehydrated, datatypes.TrajectoryItem)
    assert isinstance(rehydrated, datatypes.TrajectoryItem)
    self.assertEqual(sampler_plain.sample_calls, 0)
    self.assertIsNone(rehydrated.traj["old_topk_token_ids"])

  async def test_running_trajectory_clean_resets_when_num_logprobs_gt_1(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req_reset = datatypes.RolloutRequest(
        request_id="req_running_topk",
        prompt="Solve",
        prompt_id="p_running_topk",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    self._seed_attempt(store, req_reset.traj_id, status="RUNNING")
    mgr_topk, sampler_topk = self._make_topk_manager(store, num_logprobs=2)
    item = await mgr_topk.generate(req_reset)
    self.assertIsInstance(item, datatypes.TrajectoryItem)
    assert isinstance(item, datatypes.TrajectoryItem)
    self.assertEqual(sampler_topk.sample_calls, 1)
    self.assertIsNotNone(item.traj["old_topk_token_ids"])
    self.assertIsNotNone(item.traj["old_topk_logprobs"])
    self.assertEqual(store.get_attempt_caps(req_reset.traj_id, 2), [])

    # Control: num_logprobs=1 preserves Stage 3a prefix resumption.
    req_resume = datatypes.RolloutRequest(
        request_id="req_running_no_topk",
        prompt="Solve",
        prompt_id="p_running_no_topk",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    self._seed_attempt(store, req_resume.traj_id, status="RUNNING")
    mgr_plain, sampler_plain = self._make_topk_manager(store, num_logprobs=1)
    resumed = await mgr_plain.generate(req_resume)
    self.assertIsInstance(resumed, datatypes.TrajectoryItem)
    assert isinstance(resumed, datatypes.TrajectoryItem)
    self.assertEqual(sampler_plain.sample_calls, 1)
    self.assertEqual(store.get_attempt_caps(req_resume.traj_id, 2), [(1, 3)])


class EnvIdentityForwardingTest(unittest.IsolatedAsyncioTestCase):

  async def test_forwards_traj_id_and_own_attempt_only_when_declared(self):
    captured: dict[str, Any] = {}

    class _SandboxedLikeEnv(test_utils.MockEnvironment):

      def __init__(
          self,
          *,
          traj_id: str,
          own_attempt: int,
          group_index: int = 0,
          policy_version: int = 0,
      ):
        super().__init__()
        captured["traj_id"] = traj_id
        captured["own_attempt"] = own_attempt
        captured["group_index"] = group_index
        captured["policy_version"] = policy_version

    class _StrictNoKwargsEnv(test_utils.MockEnvironment):

      def __init__(self, group_index: int = 0, policy_version: int = 0):
        super().__init__()
        self.group_index = group_index
        self.policy_version = policy_version

    req = datatypes.RolloutRequest(
        request_id="req_id_fwd",
        prompt="hi",
        prompt_id="p_fwd",
        group_index=1,
        target_policy_version=4,
        orch_epoch=1,
        rollout_attempt=1,
    )

    with mock.patch.object(
        manager_lib.episode_runner_lib, "EpisodeRunner", _NoopCollector
    ):
      mgr_sandboxed = manager_lib.RolloutManager(
          config=rollout_worker.RolloutConfig(),
          sampler=_FakeSyncSampler([]),
          env_factory=_SandboxedLikeEnv,
          agent_factory=test_utils.MockAgent,
          tokenizer="mock",
          chat_parser="mock",
      )
      await mgr_sandboxed.generate(req)
      self.assertEqual(
          captured,
          {
              "traj_id": "traj_p_fwd_g1",
              "own_attempt": 1_000_002,
              "group_index": 1,
              "policy_version": 4,
          },
      )

      mgr_strict = manager_lib.RolloutManager(
          config=rollout_worker.RolloutConfig(),
          sampler=_FakeSyncSampler([]),
          env_factory=_StrictNoKwargsEnv,
          agent_factory=test_utils.MockAgent,
          tokenizer="mock",
          chat_parser="mock",
      )
      res = await mgr_strict.generate(req)
      self.assertIsInstance(res, datatypes.TrajectoryItem)

      # Generic **kwargs factories do NOT receive unexpected recovery keys
      # unless they declare named `traj_id` / `own_attempt` parameters.
      captured_kw: dict[str, Any] = {}

      def _var_kw_factory(**kwargs):
        captured_kw.update(kwargs)
        return test_utils.MockEnvironment()

      mgr_varkw = manager_lib.RolloutManager(
          config=rollout_worker.RolloutConfig(),
          sampler=_FakeSyncSampler([]),
          env_factory=_var_kw_factory,
          agent_factory=test_utils.MockAgent,
          tokenizer="mock",
          chat_parser="mock",
      )
      await mgr_varkw.generate(req)
      self.assertNotIn("traj_id", captured_kw)
      self.assertNotIn("own_attempt", captured_kw)


class ResumePreflightBoundaryTest(unittest.IsolatedAsyncioTestCase):

  def _seed_completed(
      self,
      store: in_memory_store.InMemoryTrajectoryStore[Any],
      traj_id: str,
      *,
      attempt: int = 1,
      pv: int = 0,
      status: str = "SUCCEEDED",
  ) -> None:
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=traj_id,
        attempt=attempt,
        agent=trajectory_lib.Agent(name="mock_agent", version="1"),
        status=status,
        total_reward=1.0 if status == "SUCCEEDED" else None,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="Solve",
            env_tokens=np.array([10, 11], dtype=np.int32),
        ),
        meta,
    )
    store.add_step(
        trajectory_types.TunixAgentStep(
            step_id=1,
            source=trajectory_lib.Source.AGENT,
            message="a0",
            assistant_tokens=np.array([20, 21], dtype=np.int32),
            assistant_masks=np.array([1, 1], dtype=np.int32),
            logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            policy_version=pv,
        ),
        meta,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="o0",
            reward=1.0,
            done=(status == "SUCCEEDED"),
            env_tokens=(
                None
                if status == "SUCCEEDED"
                else np.array([30, 31], dtype=np.int32)
            ),
            env_masks=(
                None
                if status == "SUCCEEDED"
                else np.array([0, 0], dtype=np.int32)
            ),
        ),
        meta,
    )

  async def test_resume_preflight_rollback_and_mid_queue_weight_sync_min_pv(
      self,
  ):
    store = in_memory_store.InMemoryTrajectoryStore()
    cfg = rollout_worker.RolloutConfig(max_tokens_to_generate=4)
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
        trajectory_store=store,
    )

    # 1. Advance to pv=5 (min_pv=4), then roll back to pv=3 (min_pv=2).
    #    Overwrite lowers the worker floor (4 -> 2, NOT max()), so stored pv=2
    #    is accepted via 0-sandbox rehydration while future pv=5 is rejected
    #    even if the request carries a pre-rollback target_policy_version=5.
    await mgr.post_weight_sync(
        datatypes.WeightSyncRequest(policy_version=5, min_policy_version=4)
    )
    await mgr.post_weight_sync(
        datatypes.WeightSyncRequest(policy_version=3, min_policy_version=2)
    )

    req_fresh = datatypes.RolloutRequest(
        request_id="req_rb_fresh",
        prompt="Solve",
        prompt_id="p_rb_fresh",
        group_index=0,
        rollout_attempt=1,
        resume=True,
        target_policy_version=3,
    )
    self._seed_completed(store, req_fresh.traj_id, pv=2)
    item_fresh = await mgr.generate(req_fresh)
    self.assertIsInstance(item_fresh, datatypes.TrajectoryItem)
    self.assertEqual(sampler.sample_calls, 0)

    # Pre-rollback stamped request (target_policy_version=5) is still bounded
    # by worker's post-rollback policy_version=3 -> stored pv=5 NOT rehydrated.
    req_future = datatypes.RolloutRequest(
        request_id="req_rb_future",
        prompt="Solve",
        prompt_id="p_rb_future",
        group_index=0,
        rollout_attempt=1,
        resume=True,
        target_policy_version=5,
    )
    self._seed_completed(store, req_future.traj_id, pv=5)
    item_future = await mgr.generate(req_future)
    self.assertIsInstance(item_future, datatypes.TrajectoryItem)
    self.assertEqual(sampler.sample_calls, 1)

    # 2. Mid-queue weight sync refreshes worker floor: a request queued during
    #    pre_weight_sync waits for post_weight_sync (pv=6, min_pv=5) and
    #    rejects stored pv=3 as stale.
    req_queued = datatypes.RolloutRequest(
        request_id="req_mid_sync",
        prompt="Solve",
        prompt_id="p_mid_sync",
        group_index=0,
        rollout_attempt=1,
        resume=True,
        target_policy_version=3,
    )
    self._seed_completed(store, req_queued.traj_id, pv=3)
    sync_req = datatypes.WeightSyncRequest(
        policy_version=6, min_policy_version=5
    )
    await mgr.pre_weight_sync(sync_req)
    gen_task = asyncio.create_task(mgr.generate(req_queued))
    await asyncio.sleep(0.01)
    self.assertFalse(gen_task.done())
    await mgr.post_weight_sync(sync_req)
    item_queued = await gen_task
    self.assertIsInstance(item_queued, datatypes.TrajectoryItem)
    self.assertEqual(sampler.sample_calls, 2)

  async def test_stage1_fenced_returns_rollout_response_and_releases_staging(
      self,
  ):
    store = in_memory_store.InMemoryTrajectoryStore()
    cfg = rollout_worker.RolloutConfig(
        max_prompt_length=16,
        max_tokens_to_generate=16,
        return_routed_experts=True,
        routed_experts_encode_mode="uint10",
        routed_experts_num_experts=384,
    )
    buf = sb_lib.RolloutStagingBuffer("r0", "inst-0", max_bytes=2048)
    env_created = 0

    def _counting_env(**kwargs):
      nonlocal env_created
      env_created += 1
      return test_utils.MockEnvironment(**kwargs)

    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=4,
        routed_experts_shape_spec=(2, 4),
        num_experts=384,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=_counting_env,
        agent_factory=test_utils.MockAgent,
        staging_buffer=buf,
        trajectory_store=store,
    )

    for stored_attempt, expected_status in (
        (2, datatypes.RolloutStatus.ATTEMPT_COLLISION),
        (5, datatypes.RolloutStatus.SUPERSEDED),
    ):
      with self.subTest(expected_status=expected_status):
        req = datatypes.RolloutRequest(
            request_id=f"req_fence_{stored_attempt}",
            prompt="Solve",
            prompt_id=f"p_fence_{stored_attempt}",
            group_index=0,
            rollout_attempt=1,  # packed attempt=2
            resume=True,
            max_response_length=16,
            stage_routed_experts=True,
        )
        self._seed_completed(
            store, req.traj_id, attempt=stored_attempt, status="RUNNING"
        )
        delivered: list[Any] = []
        res = await mgr.generate(req, on_complete=delivered.append)
        self.assertIsInstance(res, datatypes.RolloutResponse)
        assert isinstance(res, datatypes.RolloutResponse)
        self.assertEqual(res.status, expected_status)
        self.assertEqual(delivered, [res])
        self.assertEqual(buf.reserved_bytes, 0)
        self.assertEqual(buf.used_bytes, 0)
    self.assertEqual(env_created, 0)
    self.assertEqual(sampler.sample_calls, 0)

  async def test_recover_superseded_and_stage3b_collision_close_env_zero_samples(
      self,
  ):
    closed_envs: list[str] = []

    class _SupersededEnv(test_utils.MockEnvironment):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.SUPERSEDED,
            keep_steps=0,
            rung="lease_fenced",
        )

      def close(self):
        closed_envs.append("superseded")

    store = in_memory_store.InMemoryTrajectoryStore()
    cfg = rollout_worker.RolloutConfig(max_tokens_to_generate=4)
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    req_sup = datatypes.RolloutRequest(
        request_id="req_rec_sup",
        prompt="Solve",
        prompt_id="p_rec_sup",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    self._seed_completed(store, req_sup.traj_id, attempt=1, status="RUNNING")
    mgr_sup = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=_SupersededEnv,
        agent_factory=test_utils.MockAgent,
        trajectory_store=store,
    )
    res_sup = await mgr_sup.generate(req_sup)
    self.assertIsInstance(res_sup, datatypes.RolloutResponse)
    assert isinstance(res_sup, datatypes.RolloutResponse)
    self.assertEqual(res_sup.status, datatypes.RolloutStatus.SUPERSEDED)
    self.assertEqual(closed_envs, ["superseded"])
    self.assertEqual(sampler.sample_calls, 0)

    # Stage 3b AttemptCollisionError from store.resume_attempt closes env.
    class _CollidingStore(in_memory_store.InMemoryTrajectoryStore[Any]):

      def resume_attempt(self, metadata, *, parent_attempt=None, keep_steps=0):
        del parent_attempt, keep_steps
        raise store_lib.AttemptCollisionError(
            str(metadata.trajectory_id), int(metadata.attempt)
        )

    class _TrackingCloseEnv(test_utils.MockEnvironment):

      def close(self):
        closed_envs.append("collision")

    col_store = _CollidingStore()
    req_col = datatypes.RolloutRequest(
        request_id="req_stage3b_col",
        prompt="Solve",
        prompt_id="p_stage3b_col",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    self._seed_completed(
        col_store, req_col.traj_id, attempt=1, status="RUNNING"
    )
    mgr_col = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=_TrackingCloseEnv,
        agent_factory=test_utils.MockAgent,
        trajectory_store=col_store,
    )
    res_col = await mgr_col.generate(req_col)
    self.assertIsInstance(res_col, datatypes.RolloutResponse)
    assert isinstance(res_col, datatypes.RolloutResponse)
    self.assertEqual(res_col.status, datatypes.RolloutStatus.ATTEMPT_COLLISION)
    self.assertEqual(closed_envs, ["superseded", "collision"])
    self.assertEqual(sampler.sample_calls, 0)

  async def test_preflight_during_non_partial_weight_sync_does_not_stall_drain(
      self,
  ):
    preflight_entered = threading.Event()
    release_preflight = threading.Event()

    class _BlockingPreflightStore(in_memory_store.InMemoryTrajectoryStore[Any]):

      def get_attempt_ids(self, traj_id: str) -> list[int]:
        preflight_entered.set()
        release_preflight.wait(timeout=5.0)
        return super().get_attempt_ids(traj_id)

    store = _BlockingPreflightStore()
    cfg = rollout_worker.RolloutConfig(
        max_tokens_to_generate=4, partial_rollout=False
    )
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
        trajectory_store=store,
        drain_timeout_s=5.0,
    )
    req = datatypes.RolloutRequest(
        request_id="req_sync_drain",
        prompt="Solve",
        prompt_id="p_sync_drain",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    gen_task = asyncio.create_task(mgr.generate(req))
    self.assertTrue(await asyncio.to_thread(preflight_entered.wait, 5.0))

    sync_req = sampler_lib.WeightSyncRequest(policy_version=1)
    sync_task = asyncio.create_task(mgr.pre_weight_sync(sync_req))
    await test_utils.wait_until(
        lambda: mgr._traffic.state == datatypes.WorkerState.SYNCING
    )
    # pre_weight_sync is now in SYNCING waiting on drain(); releasing preflight
    # must let the admitted task finish instead of pausing and stalling drain.
    release_preflight.set()
    res, _ = await asyncio.wait_for(
        asyncio.gather(gen_task, sync_task), timeout=2.0
    )
    self.assertIsInstance(res, datatypes.TrajectoryItem)
    await mgr.post_weight_sync(sync_req)

  async def test_preflight_value_error_falls_back_to_clean_reset(self):
    class _CorruptStore(in_memory_store.InMemoryTrajectoryStore[Any]):

      def get_trajectories(
          self, traj_ids, *, ignore_missing=False, strict=True
      ):
        del traj_ids, ignore_missing, strict
        raise ValueError("corrupt stored trajectory")

    cfg = rollout_worker.RolloutConfig(max_tokens_to_generate=4)
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
        trajectory_store=_CorruptStore(),
    )
    req = datatypes.RolloutRequest(
        request_id="req_corrupt_preflight",
        prompt="Solve",
        prompt_id="p_corrupt_preflight",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    res = await mgr.generate(req)
    self.assertIsInstance(res, datatypes.TrajectoryItem)

  async def test_rehydrated_preflight_rechecks_live_bounds_and_falls_back(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    cfg = rollout_worker.RolloutConfig(max_tokens_to_generate=4)
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
        trajectory_store=store,
    )
    sync_init = sampler_lib.WeightSyncRequest(
        policy_version=2, min_policy_version=0
    )
    await mgr.post_weight_sync(sync_init)

    entered = threading.Event()
    release = threading.Event()

    def _stub_preflight(*args, **kwargs):
      del args, kwargs
      entered.set()
      release.wait(timeout=5.0)
      return manager_lib.attempt_recovery.PreflightDecision(
          rehydrated_token_dict={
              "status": "SUCCEEDED",
              "prompt_tokens": np.array([1, 2], dtype=np.int32),
              "conversation_tokens": np.array([3, 4], dtype=np.int32),
              "conversation_masks": np.array([1, 1], dtype=np.int32),
              "policy_versions": [1],
          }
      )

    req = datatypes.RolloutRequest(
        request_id="req_stale_rehydrate",
        prompt="Solve",
        prompt_id="p_stale_rehydrate",
        group_index=0,
        rollout_attempt=1,
        resume=True,
        target_policy_version=2,
    )
    with mock.patch.object(
        manager_lib.attempt_recovery,
        "evaluate_resume_preflight",
        side_effect=_stub_preflight,
    ):
      task = asyncio.create_task(mgr._run_resume_preflight(req))
      self.assertTrue(await asyncio.to_thread(entered.wait, 5.0))
      # Bump live min_policy_version to 2 while preflight is reading the store.
      await mgr.post_weight_sync(
          sampler_lib.WeightSyncRequest(policy_version=3, min_policy_version=2)
      )
      release.set()
      preflight, early = await task
    # Stale rehydrated dict [pv=1] must fall back to clean reset (early=None).
    self.assertIsNone(early)
    self.assertIsNone(preflight.rehydrated_token_dict)

  async def test_partial_rollout_collector_built_after_pre_sync_starts_paused(
      self,
  ):
    preflight_entered = threading.Event()
    release_preflight = threading.Event()

    class _GatedStore(in_memory_store.InMemoryTrajectoryStore[Any]):

      def get_attempt_ids(self, trajectory_id: str) -> list[int]:
        del trajectory_id
        preflight_entered.set()
        release_preflight.wait(timeout=5.0)
        return []

    cfg = rollout_worker.RolloutConfig(
        max_tokens_to_generate=4, partial_rollout=True
    )
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
        trajectory_store=_GatedStore(),
    )
    req = datatypes.RolloutRequest(
        request_id="req_partial_sync_pause",
        prompt="Solve",
        prompt_id="p_partial_sync_pause",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    gen_task = asyncio.create_task(mgr.generate(req))
    self.assertTrue(await asyncio.to_thread(preflight_entered.wait, 5.0))

    sync_req = sampler_lib.WeightSyncRequest(policy_version=1)
    await mgr.pre_weight_sync(sync_req)
    release_preflight.set()
    # Collector is constructed while paused and must park at the pause gate so
    # sampling stays blocked until post_weight_sync.
    await test_utils.wait_until(
        lambda: mgr.inflight_phase_counts()["paused"] == 1
    )
    self.assertIn(req.traj_id, mgr._active_collectors)
    self.assertTrue(mgr._active_collectors[req.traj_id].is_paused)
    self.assertEqual(sampler.sample_calls, 0)

    await mgr.post_weight_sync(sync_req)
    res = await asyncio.wait_for(gen_task, timeout=5.0)
    self.assertIsInstance(res, datatypes.TrajectoryItem)
    self.assertGreater(sampler.sample_calls, 0)

    # pause_all() + reopen_admission() keeps newly built collectors consistently
    # paused until resume_all() / abort_weight_sync().
    mgr.pause_all()
    mgr.reopen_admission()
    self.assertTrue(mgr._build_collector(req.traj_id, req).is_paused)
    await mgr.abort_weight_sync(sync_req)
    self.assertFalse(mgr._build_collector(req.traj_id, req).is_paused)

  async def test_collector_policy_version_bounds_capped_at_request_pv_after_sync(
      self,
  ):
    cfg = rollout_worker.RolloutConfig(max_tokens_to_generate=4)
    sampler = test_utils.MockBaseSamplerImpl(
        default_delay=0.0,
        min_turns=0,
        response_tokens_per_turn=2,
        config=cfg,
    )
    mgr = manager_lib.RolloutManager(
        config=cfg,
        sampler=sampler,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        env_factory=test_utils.MockEnvironment,
        agent_factory=test_utils.MockAgent,
    )
    await mgr.post_weight_sync(
        sampler_lib.WeightSyncRequest(policy_version=2, min_policy_version=0)
    )
    req = datatypes.RolloutRequest(
        request_id="req_bounds_cap",
        prompt="Solve",
        prompt_id="p_bounds_cap",
        group_index=0,
        rollout_attempt=1,
        resume=True,
        target_policy_version=2,
    )
    collector = mgr._build_collector(req.traj_id, req)
    bounds_fn = collector._policy_version_bounds_fn
    self.assertIsNotNone(bounds_fn)
    assert bounds_fn is not None
    # Forward sync advances min_policy_version to 1, while upper bound stays
    # capped at req_pv=2 (never raised to 5).
    await mgr.post_weight_sync(
        sampler_lib.WeightSyncRequest(policy_version=5, min_policy_version=1)
    )
    self.assertEqual(bounds_fn(), (1, 2))
    # Rollback lowers the live upper bound to min(req_pv=2, policy_version=1).
    await mgr.post_weight_sync(
        sampler_lib.WeightSyncRequest(policy_version=1, min_policy_version=0)
    )
    self.assertEqual(bounds_fn(), (0, 1))


if __name__ == "__main__":
  absltest.main()
