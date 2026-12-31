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

"""Unit tests for RolloutWorker, lineage telemetry, and Trajectory Store."""

import asyncio
import collections
import dataclasses
import json
import tempfile
import threading
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk import resources as sdk_resources
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
import portpicker
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import lineage_otel
from tunix.rl.common import otel_jsonl_exporter
from tunix.rl.common import registry
from tunix.rl.infra.worker import otel_metrics
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.infra.worker import task_session
from tunix.rl.infra.worker import traffic_controller
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests.rl import otel_testing
from tunix.tests.rl import test_utils as mocks
from tunix.trajectory import file_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing


class RolloutWorkerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.tokenizer = mocks.MockTokenizer()
    self.chat_parser = mocks.MockChatParser()
    self.sampler = mocks.MockBaseSamplerImpl(
        sampler_name="test_sampler", default_delay=0.0
    )
    self.worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_worker_42",
        sampler=self.sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
    )

  def test_missing_tokenizer_raises(self):
    with self.assertRaises(TypeError):
      rollout_worker.RolloutWorker(
          config=rollout_worker.RolloutConfig(),  # pyrefly: ignore[missing-argument]
          worker_id="rollout_worker_42",
          sampler=self.sampler,
          env_name="mock_env",
          agent_name="mock_agent",
          chat_parser=self.chat_parser,
      )

  def test_generate_appends_lineage_telemetry_event(self):
    async def _run():
      ctx = lineage.LineageContext(
          tracking_id="traj_prompt_1_0",
          parent_tracking_ids=["prompt_1"],
      )
      ctx.add_event(
          component="engine.dispatch",
          operation="rollout",
          attributes={"policy_version": 0, "group_index": 0},
      )

      req = datatypes.RolloutRequest(
          request_id="req_prompt_1_0",
          prompt="What is 2+2?",
          prompt_id="prompt_1",
          group_index=0,
          metadata={"lineage": ctx},
      )

      resp = await self.worker.generate(requests=req)
      self.assertIsInstance(resp, datatypes.RolloutResponse)
      self.assertIn("lineage", resp.metadata)
      resp_ctx = resp.metadata["lineage"]
      self.assertIs(resp_ctx, ctx)
      self.assertLen(resp_ctx.events, 3)

      dispatch_event = resp_ctx.events[0]
      self.assertEqual(dispatch_event.component, "engine.dispatch")
      self.assertEqual(dispatch_event.operation, "rollout")

      received_event = resp_ctx.events[1]
      self.assertEqual(received_event.component, "worker.received")
      self.assertEqual(received_event.operation, "generate")
      self.assertEqual(
          received_event.attributes.get("worker_id"), "rollout_worker_42"
      )
      self.assertNotIn("execution_time_s", received_event.attributes)
      self.assertGreaterEqual(
          received_event.timestamp_s, dispatch_event.timestamp_s
      )

      worker_event = resp_ctx.events[2]
      self.assertEqual(worker_event.component, "worker.rollout")
      self.assertEqual(worker_event.operation, "generate")
      self.assertEqual(
          worker_event.attributes.get("worker_id"), "rollout_worker_42"
      )
      self.assertGreaterEqual(
          worker_event.timestamp_s, received_event.timestamp_s
      )
      self.assertGreaterEqual(
          worker_event.attributes.get("execution_time_s", -1.0), 0.0
      )

      # Batched `generate([req_1, req_2])` also stamps `worker.received` and
      # `worker.rollout` on each request's lineage context.
      batch_ctxs = [
          lineage.LineageContext(tracking_id=f"traj_batch_{idx}")
          for idx in range(2)
      ]
      for b_ctx in batch_ctxs:
        b_ctx.add_event(component="engine.dispatch", operation="rollout")
      batch_reqs = [
          datatypes.RolloutRequest(
              request_id=f"req_batch_{idx}",
              prompt=f"Prompt {idx}",
              prompt_id=f"prompt_batch_{idx}",
              group_index=idx,
              metadata={"lineage": batch_ctxs[idx]},
          )
          for idx in range(2)
      ]
      batch_resps = await self.worker.generate(requests=batch_reqs)
      self.assertLen(batch_resps, 2)
      for idx, b_resp in enumerate(batch_resps):
        self.assertEqual(
            [e.component for e in batch_ctxs[idx].events],
            ["engine.dispatch", "worker.received", "worker.rollout"],
        )
        self.assertIs(b_resp.metadata["lineage"], batch_ctxs[idx])

    asyncio.run(_run())

  def test_initialize_only_runs_sampler_once_under_concurrency(self):
    enter_init = threading.Event()
    release_init = threading.Event()

    def _initialize():
      enter_init.set()
      release_init.wait(timeout=1.0)

    responses = []

    def _call_initialize():
      responses.append(self.worker.initialize())

    t1 = threading.Thread(target=_call_initialize)
    t2 = threading.Thread(target=_call_initialize)
    with mock.patch.object(
        self.sampler, "initialize", side_effect=_initialize
    ) as init_mock:
      t1.start()
      self.assertTrue(enter_init.wait(timeout=1.0))
      t2.start()
      release_init.set()
      t1.join(timeout=1.0)
      t2.join(timeout=1.0)

    self.assertFalse(t1.is_alive())
    self.assertFalse(t2.is_alive())
    self.assertEqual(init_mock.call_count, 1)
    self.assertEqual(self.worker.state, datatypes.WorkerState.READY)
    self.assertLen(responses, 2)
    self.assertEqual(sum(bool(r.metadata.get("ready")) for r in responses), 1)

  def test_to_rollout_response_trajectory_error(self):
    ctx = lineage.LineageContext(
        tracking_id="traj_p1_3",
        parent_tracking_ids=["p1"],
    )
    err = trajectory_types.TrajectoryError(
        trajectory_id="err_traj_1",
        prompt_id="p1",
        error_message="episode failed",
        error_type="RuntimeError",
        metadata={
            "batch_idx": 2,
            "prompt_idx": 9,
            "intra_batch_idx": 1,
            "group_index": 3,
            "policy_version": 4,
            "lineage": ctx,
        },
    )
    resp = self.worker._to_rollout_response(err)
    self.assertEqual(resp.status, "ERROR")
    self.assertEqual(resp.request_id, "err_traj_1")
    self.assertIsNone(resp.payload)
    self.assertIsNotNone(resp.error)
    self.assertEqual(resp.error.message, "episode failed")
    self.assertEqual(resp.error.error_type, "TrajectoryError")
    self.assertEqual(
        resp.metadata,
        {
            "prompt_id": "p1",
            "batch_idx": 2,
            "prompt_idx": 9,
            "intra_batch_idx": 1,
            "group_index": 3,
            "policy_version": 4,
            "lineage": ctx,
        },
    )
    self.assertLen(ctx.events, 1)
    self.assertEqual(ctx.events[0].component, "worker.rollout")
    self.assertEqual(
        ctx.events[0].attributes.get("worker_id"), "rollout_worker_42"
    )

  def test_to_rollout_response_trajectory_item(self):
    item = datatypes.TrajectoryItem(
        prompt_id="p1",
        group_index=0,
        traj={"status": "SUCCEEDED"},
        prompt_tokens=np.array([1, 2], dtype=np.int32),
        completion_tokens=np.array([10, 20], dtype=np.int32),
        action_mask=np.array([1.0, 1.0], dtype=np.float32),
        logprobs=[np.array([-0.1, -0.2], dtype=np.float32)],
        metadata={"foo": "bar"},
    )
    resp = self.worker._to_rollout_response(item)
    self.assertEqual(resp.status, "COMPLETED")
    self.assertEqual(resp.request_id, item.traj_id)
    self.assertIs(resp.payload, item)
    self.assertEqual(resp.metadata.get("foo"), "bar")

  def test_to_rollout_response_unsupported_type_raises(self):
    with self.assertRaises(TypeError):
      self.worker._to_rollout_response("not_a_trajectory")  # pyrefly: ignore[bad-argument-type]
    traj = trajectory_lib.Trajectory(
        trajectory_id="traj_1",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
    )
    with self.assertRaises(TypeError):
      self.worker._to_rollout_response(traj)

  def test_generate_rejects_non_rollout_requests(self):
    async def _run():
      with self.assertRaises(TypeError):
        await self.worker.generate("raw string prompt")  # pyrefly: ignore[bad-argument-type]
      with self.assertRaises(TypeError):
        await self.worker.generate(["raw string prompt"])  # pyrefly: ignore[bad-argument-type]

    asyncio.run(_run())

  def test_generate_accepts_non_list_sequence(self):
    async def _run():
      req = datatypes.RolloutRequest(
          request_id="req_deque_1",
          prompt="What is 2+2?",
          prompt_id="prompt_1",
          group_index=0,
      )
      responses = await self.worker.generate(collections.deque([req]))
      self.assertIsInstance(responses, list)
      self.assertLen(responses, 1)
      self.assertIsInstance(responses[0], datatypes.RolloutResponse)

    asyncio.run(_run())

  def test_start_async_starts_sampler_without_binding_weight_sync(self):
    class _AsyncSampler(mocks.MockBaseSamplerImpl):

      def __init__(self):
        super().__init__(sampler_name="async_sampler")
        self.started = False
        self.warmed = False

      async def start(self):
        self.started = True

      async def bind_weight_sync(self):
        self.warmed = True

    async_sampler = _AsyncSampler()
    worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_async",
        sampler=async_sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
    )

    async def _run():
      resp = await worker.start()
      self.assertEqual(resp.metadata["worker_id"], "rollout_async")
      self.assertTrue(resp.metadata["started"])
      self.assertTrue(async_sampler.started)
      self.assertFalse(async_sampler.warmed)

    asyncio.run(_run())

  def test_initialize_failure_sets_error_state(self):
    with mock.patch.object(
        self.sampler, "initialize", side_effect=RuntimeError("vllm init boom")
    ):
      with self.assertRaisesRegex(RuntimeError, "vllm init boom"):
        self.worker.initialize()
    self.assertEqual(self.worker.state, datatypes.WorkerState.ERROR)

  def test_start_failure_sets_error_state(self):
    with mock.patch.object(
        self.sampler, "start", side_effect=RuntimeError("vllm start boom")
    ):
      with self.assertRaisesRegex(RuntimeError, "vllm start boom"):
        asyncio.run(self.worker.start())
    self.assertEqual(self.worker.state, datatypes.WorkerState.ERROR)

  def test_bind_and_get_weight_sync_metadata_auto_initialize_from_pending(self):
    worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_pending_sync",
        sampler=self.sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
    )
    self.assertEqual(worker.state, datatypes.WorkerState.PENDING)
    asyncio.run(worker.bind_weight_sync())
    self.assertEqual(worker.state, datatypes.WorkerState.READY)

    worker2 = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_pending_meta",
        sampler=self.sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
    )
    self.assertEqual(worker2.state, datatypes.WorkerState.PENDING)
    with mock.patch.object(
        self.sampler,
        "get_weight_sync_metadata",
        new=mock.AsyncMock(return_value=[]),
    ):
      asyncio.run(worker2.get_weight_sync_metadata())
    self.assertEqual(worker2.state, datatypes.WorkerState.READY)

  def test_abort_after_commit_still_reports_committed(self):
    request = datatypes.WeightSyncRequest(
        controller_id="c",
        policy_version=1,
        extra_config={"req_id": "wsync-v1-r0", "uuid": 1},
    )

    async def _run():
      await self.worker.bind_weight_sync()
      await self.worker.pre_weight_sync(request)
      await self.worker.weight_sync(request)
      await self.worker.post_weight_sync(request)
      # A rollback abort racing a late commit must not hide the commit, nor may
      # an abort for an older round or one without a round key.
      await self.worker.abort_weight_sync(request)
      await self.worker.abort_weight_sync(
          dataclasses.replace(
              request, extra_config={"req_id": "wsync-v0-r0", "uuid": 0}
          )
      )
      await self.worker.abort_weight_sync(
          dataclasses.replace(request, extra_config={})
      )
      return await self.worker.get_weight_sync_status()

    status = asyncio.run(_run())
    self.assertEqual(status["phase"], "committed")
    self.assertEqual(status["req_id"], "wsync-v1-r0")
    self.assertEqual(status["uuid"], 1)

  def test_get_weight_mesh_shapes_initializes_and_delegates_to_sampler(self):
    # Default Sampler implementation returns None and auto-initializes.
    pending_worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_pending_shapes",
        sampler=self.sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
    )
    self.assertEqual(pending_worker.state, datatypes.WorkerState.PENDING)
    self.assertIsNone(asyncio.run(pending_worker.get_weight_mesh_shapes()))
    self.assertEqual(pending_worker.state, datatypes.WorkerState.READY)

    expected = {"token_embedder.embedding": [8, 1]}
    with mock.patch.object(
        self.worker.sampler,
        "get_weight_mesh_shapes",
        new=mock.AsyncMock(return_value=expected),
    ) as mock_get:
      self.assertEqual(
          asyncio.run(self.worker.get_weight_mesh_shapes()), expected
      )
      mock_get.assert_awaited_once_with()

  def test_get_target_metadata_initializes_from_pending_and_delegates(self):
    pending_worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_pending_target_meta",
        sampler=self.sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
    )
    self.assertEqual(pending_worker.state, datatypes.WorkerState.PENDING)
    expected = datatypes.WeightSyncTargetMetadata(
        state=None,
        hf_manifest='{"rules": []}',
        param_dtypes=(("w", "bfloat16"),),
    )
    with mock.patch.object(
        self.sampler,
        "get_target_metadata",
        new=mock.AsyncMock(return_value=expected),
    ) as mock_get:
      self.assertEqual(
          asyncio.run(pending_worker.get_target_metadata()), expected
      )
      mock_get.assert_awaited_once_with()
    self.assertEqual(pending_worker.state, datatypes.WorkerState.READY)

  def test_weight_sync_status_prefers_sampler_round_tracker(self):
    tracker_report = {"req_id": "wsync-v2-r1", "uuid": 2, "phase": "committed"}
    with mock.patch.object(
        self.sampler,
        "get_weight_sync_status",
        new=mock.AsyncMock(return_value=tracker_report),
        create=True,
    ):
      status = asyncio.run(self.worker.get_weight_sync_status())
    self.assertEqual(status, dict(tracker_report, policy_version=0))

  def test_weight_sync_status_falls_back_when_tracker_never_opened_round(self):
    unopened_report = {
        "req_id": None,
        "uuid": -1,
        "phase": "idle",
        "policy_version": -1,
    }
    request = datatypes.WeightSyncRequest(
        controller_id="c",
        policy_version=1,
        extra_config={"req_id": "wsync-v1-r0", "uuid": 1},
    )
    asyncio.run(self.worker.pre_weight_sync(request))
    with mock.patch.object(
        self.sampler,
        "get_weight_sync_status",
        new=mock.AsyncMock(return_value=unopened_report),
        create=True,
    ):
      status = asyncio.run(self.worker.get_weight_sync_status())
    self.assertEqual(
        status,
        {
            "req_id": "wsync-v1-r0",
            "uuid": 1,
            "phase": "prepared",
            "policy_version": 0,
        },
    )

  def _tracker_report_at(
      self,
      phase: str | None,
      *,
      req_id: str = "wsync-v1-r0",
      uuid: int = 1,
      policy_version: int = 1,
  ) -> dict[str, object]:
    """Builds a real `WorkerRoundTracker.report()` at `phase` (or unopened)."""
    tracker = weight_sync_coordinator.WorkerRoundTracker()
    if phase is None:
      return tracker.report()
    req = datatypes.WeightSyncRequest(
        controller_id="c",
        policy_version=policy_version,
        extra_config={"req_id": req_id, "uuid": uuid},
    )
    if phase == "aborted":
      # Exercises the abort-before-pre opening path on a fresh tracker.
      tracker.admit(req, "aborted")
      tracker.complete(req, "aborted")
    else:
      tracker.admit(req, "prepared")
      if phase != "idle":
        for step in ("prepared", "h2d_done", "committed"):
          tracker.admit(req, step)
          tracker.complete(req, step)
          if step == phase:
            break
    return tracker.report()

  def _pre_with_round_tracker_on(self, tracker_report, request):
    """Runs pre on a fresh worker whose sampler reports `tracker_report`.

    Args:
      tracker_report: The report the sampler's round tracker returns.
      request: The pre's weight sync request.

    Returns:
      `(outcome, worker, manager_pre, otel_pre_start, admission_open)`: what
      pre returned or raised, the fresh worker, spies on
      `RolloutManager.pre_weight_sync` and OTel pre start recording, and
      whether admission is open after pre.
    """
    worker = _worker()

    async def _run():
      await worker.bind_weight_sync()
      traffic = worker.manager._traffic  # pylint: disable=protected-access
      with (
          mock.patch.object(
              worker.manager.sampler,
              "get_weight_sync_status",
              new=mock.AsyncMock(return_value=tracker_report),
              create=True,
          ),
          mock.patch.object(
              worker.manager,
              "pre_weight_sync",
              wraps=worker.manager.pre_weight_sync,
          ) as manager_pre,
          mock.patch.object(
              worker._otel,  # pylint: disable=protected-access
              "record_pre_weight_sync_start",
              wraps=worker._otel.record_pre_weight_sync_start,  # pylint: disable=protected-access
          ) as otel_pre_start,
      ):
        try:
          outcome = await worker.pre_weight_sync(request)
        except RuntimeError as e:
          outcome = e
      return (
          outcome,
          worker,
          manager_pre,
          otel_pre_start,
          traffic.is_admission_open(),
      )

    return asyncio.run(_run())

  @parameterized.named_parameters(
      (
          "older_round_far",
          "committed",
          {"req_id": "wsync-v1-r0", "uuid": 1},
          "stale",
      ),
      (
          "older_round_boundary",
          "committed",
          {"req_id": "wsync-v19-r0", "uuid": 19},
          "stale",
      ),
      (
          "reused_uuid",
          "committed",
          {"req_id": "wsync-v20-r9", "uuid": 20},
          "reused uuid",
      ),
      (
          "aborted_same_round",
          "aborted",
          {"req_id": "wsync-v20-r0", "uuid": 20},
          "aborted",
      ),
  )
  def test_stale_pre_is_rejected_before_quiescing(
      self, tracker_phase, extra, expected_msg
  ):
    tracker_report = self._tracker_report_at(
        tracker_phase, req_id="wsync-v20-r0", uuid=20, policy_version=20
    )
    request = datatypes.WeightSyncRequest(
        controller_id="c", policy_version=1, extra_config=extra
    )
    outcome, worker, manager_pre, otel_pre_start, admission_open = (
        self._pre_with_round_tracker_on(tracker_report, request)
    )
    self.assertIsInstance(outcome, RuntimeError)
    self.assertIn("pre_weight_sync", str(outcome))
    self.assertIn(expected_msg, str(outcome))
    manager_pre.assert_not_called()
    otel_pre_start.assert_not_called()
    self.assertTrue(admission_open)
    self.assertEqual(worker.state, datatypes.WorkerState.READY)

  @parameterized.named_parameters(
      ("prepared", "prepared"),
      ("h2d_done", "h2d_done"),
      ("committed", "committed"),
  )
  def test_duplicate_pre_for_started_round_is_noop(self, phase):
    request = datatypes.WeightSyncRequest(
        controller_id="c",
        policy_version=1,
        extra_config={"req_id": "wsync-v1-r0", "uuid": 1},
    )
    tracker_report = self._tracker_report_at(
        phase, req_id="wsync-v1-r0", uuid=1, policy_version=1
    )
    outcome, worker, manager_pre, otel_pre_start, admission_open = (
        self._pre_with_round_tracker_on(tracker_report, request)
    )
    self.assertIs(outcome, True)
    manager_pre.assert_not_called()
    otel_pre_start.assert_not_called()
    self.assertTrue(admission_open)
    self.assertEqual(worker.state, datatypes.WorkerState.READY)

  @parameterized.named_parameters(
      (
          "newer_round",
          "committed",
          "wsync-v1-r0",
          1,
          1,
          {"req_id": "wsync-v2-r0", "uuid": 2},
      ),
      (
          "newer_round_after_aborted",
          "aborted",
          "wsync-v1-r0",
          1,
          1,
          {"req_id": "wsync-v2-r0", "uuid": 2},
      ),
      (
          "same_round_still_idle",
          "idle",
          "wsync-v1-r0",
          1,
          1,
          {"req_id": "wsync-v1-r0", "uuid": 1},
      ),
      (
          "unopened_tracker",
          None,
          "wsync-v1-r0",
          1,
          1,
          {"req_id": "wsync-v1-r0", "uuid": 1},
      ),
      (
          "unkeyed_request",
          "committed",
          "wsync-v5-r0",
          5,
          5,
          {},
      ),
      (
          "extra_config_none",
          "committed",
          "wsync-v5-r0",
          5,
          5,
          None,
      ),
  )
  def test_pre_quiesces_for_newer_idle_unopened_or_unkeyed_rounds(
      self,
      tracker_phase,
      tracker_req_id,
      tracker_uuid,
      tracker_version,
      extra,
  ):
    tracker_report = self._tracker_report_at(
        tracker_phase,
        req_id=tracker_req_id,
        uuid=tracker_uuid,
        policy_version=tracker_version,
    )
    request = datatypes.WeightSyncRequest(
        controller_id="c", policy_version=2, extra_config=extra
    )
    outcome, worker, manager_pre, otel_pre_start, admission_open = (
        self._pre_with_round_tracker_on(tracker_report, request)
    )
    self.assertEqual(outcome, 2)
    manager_pre.assert_called_once()
    otel_pre_start.assert_called_once()
    self.assertFalse(admission_open)
    self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)

  def test_none_sampler_status_report_falls_back_in_pre_and_status(self):
    request = datatypes.WeightSyncRequest(
        controller_id="c",
        policy_version=2,
        extra_config={"req_id": "wsync-v2-r0", "uuid": 2},
    )
    worker = _worker()

    async def _run():
      await worker.bind_weight_sync()
      with mock.patch.object(
          worker.manager.sampler,
          "get_weight_sync_status",
          new=mock.AsyncMock(return_value=None),
          create=True,
      ):
        outcome = await worker.pre_weight_sync(request)
        status = await worker.get_weight_sync_status()
      return outcome, status

    outcome, status = asyncio.run(_run())
    self.assertEqual(outcome, 2)
    self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)
    self.assertEqual(status["req_id"], "wsync-v2-r0")
    self.assertEqual(status["uuid"], 2)
    self.assertEqual(status["phase"], "prepared")


def _worker(config: rollout_worker.RolloutConfig | None = None):
  return rollout_worker.RolloutWorker(
      worker_id="w0",
      config=config if config is not None else rollout_worker.RolloutConfig(),
      sampler=mocks.MockBaseSamplerImpl(sampler_name="mock_sampler"),
      env_name="mock_env",
      agent_name="mock_agent",
      tokenizer="mock",
      chat_parser="mock",
  )


class RolloutWorkerTrajectoryStoreTest(absltest.TestCase):

  def test_config_without_trajectory_store_config_means_no_store(self):
    worker = _worker(config=rollout_worker.RolloutConfig())
    self.assertIsNone(worker.trajectory_store)

  def test_enabled_file_backend_builds_store_once(self):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    config = rollout_worker.RolloutConfig(
        trajectory_store_config={
            "backend": "file",
            "root_dir": str(tmp_dir),
            "run_id": "worker_run",
        }
    )
    worker = _worker(config=config)
    self.assertIsInstance(
        worker.trajectory_store, file_store.FileTrajectoryStore
    )
    self.assertIs(
        worker.trajectory_store.bound_metadata_cls,
        trajectory_types.TunixTrajectoryMetadata,
    )
    worker.stop()

  def test_two_workers_get_two_independent_store_instances(self):
    # Each process constructs its own store; two RolloutWorker instances in
    # this test process stand in for two separate worker pods, each of which
    # would build its own store exactly once, in its own __init__.
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    config = {
        "backend": "file",
        "root_dir": str(tmp_dir),
        "run_id": "shared",
    }
    worker_a = _worker(
        config=rollout_worker.RolloutConfig(trajectory_store_config=config)
    )
    worker_b = _worker(
        config=rollout_worker.RolloutConfig(trajectory_store_config=config)
    )
    self.assertIsNot(worker_a.trajectory_store, worker_b.trajectory_store)
    worker_a.stop()
    worker_b.stop()

  def test_stop_closes_the_store(self):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    config = rollout_worker.RolloutConfig(
        trajectory_store_config={
            "backend": "file",
            "root_dir": str(tmp_dir),
            "run_id": "worker_run",
        }
    )
    worker = _worker(config=config)
    store = worker.trajectory_store
    assert store is not None
    worker.stop()
    with self.assertRaises(RuntimeError):
      store.add_step(
          trajectory_types_testing.TUNIX_ENV_STEP_0,
          trajectory_types_testing.TUNIX_METADATA_1,
      )

  def test_stop_closes_the_store_even_when_cancel_all_raises(self):
    worker = _worker()
    worker._trajectory_store = mock.MagicMock()  # pylint: disable=protected-access
    worker.manager.cancel_all = mock.MagicMock(
        side_effect=RuntimeError("cancel_all failed")
    )
    with self.assertRaises(RuntimeError):
      worker.stop()
    worker._trajectory_store.close.assert_called_once()  # pylint: disable=protected-access

  def test_stop_without_a_store_does_not_raise(self):
    worker = _worker()
    worker.stop()

  def test_stop_is_idempotent_and_invokes_on_stop_callback(self):
    worker = _worker()
    mock_store = mock.MagicMock()
    worker._trajectory_store = mock_store  # pylint: disable=protected-access
    worker.manager.cancel_all = mock.MagicMock()
    observed_aborts = []
    worker.set_on_stop(observed_aborts.append)

    first = worker.stop(abort=True)
    second = worker.stop(abort=False)

    self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)
    self.assertEqual(
        first.metadata,
        {
            "worker_id": "w0",
            "policy_version": 0,
            "state": "STOPPED",
            "stopped": True,
            "abort": True,
        },
    )
    self.assertEqual(
        second.metadata,
        {
            "worker_id": "w0",
            "policy_version": 0,
            "state": "STOPPED",
            "stopped": True,
            "already_stopped": True,
            "abort": False,
        },
    )
    worker.manager.cancel_all.assert_called_once_with()
    mock_store.close.assert_called_once_with()
    # The callback's abort flag stays latched after a later non-abort stop.
    self.assertEqual(observed_aborts, [True, True])

  def test_stop_keeps_failure_signal_without_recleaning_if_cleanup_raises(
      self,
  ):
    worker = _worker()
    mock_store = mock.MagicMock()
    worker._trajectory_store = mock_store  # pylint: disable=protected-access
    worker.manager.cancel_all = mock.MagicMock(
        side_effect=RuntimeError("cancel_all failed")
    )
    observed_aborts = []
    worker.set_on_stop(observed_aborts.append)

    # A clean (non-abort) stop whose cleanup fails is escalated to an abort.
    with self.assertRaisesRegex(RuntimeError, "cancel_all failed"):
      worker.stop()

    self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)
    mock_store.close.assert_called_once_with()
    self.assertEqual(observed_aborts, [True])

    # Local teardown does not re-run cleanup, but still surfaces the earlier
    # failure with the abort flag latched.
    with self.assertRaisesRegex(
        RuntimeError, "failed to stop cleanly earlier: cancel_all failed"
    ):
      worker.stop()
    worker.manager.cancel_all.assert_called_once_with()
    mock_store.close.assert_called_once_with()
    self.assertEqual(observed_aborts, [True, True])

  def test_info_and_initialize_report_trajectory_store_config(self):
    worker_disabled = _worker()
    self.assertIsNone(
        worker_disabled.info().resources["trajectory_store_config"]
    )
    self.assertIsNone(
        worker_disabled.initialize().metadata["trajectory_store_config"]
    )
    worker_disabled.stop()

    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    input_cfg = {
        "backend": "file",
        "root_dir": str(tmp_dir),
        "run_id": "handshake_run",
    }
    worker_enabled = _worker(
        config=rollout_worker.RolloutConfig(trajectory_store_config=input_cfg)
    )
    self.assertEqual(
        worker_enabled.info().resources["trajectory_store_config"],
        input_cfg,
    )
    self.assertEqual(
        worker_enabled.initialize().metadata["trajectory_store_config"],
        input_cfg,
    )
    worker_enabled.stop()

  def test_rollout_config_drain_timeout_forwarded_and_reported(self):
    worker_default = _worker()
    self.assertEqual(worker_default.manager.drain_timeout_s, 660.0)
    self.assertEqual(worker_default.info().resources["drain_timeout_s"], 660.0)
    self.assertFalse(worker_default.info().resources["partial_rollout"])
    init_meta = worker_default.initialize().metadata
    self.assertEqual(init_meta["drain_timeout_s"], 660.0)
    self.assertFalse(init_meta["partial_rollout"])
    worker_default.stop()

    worker_custom = _worker(
        config=rollout_worker.RolloutConfig(
            drain_timeout_s=1860.0,
            partial_rollout=True,
        )
    )
    self.assertEqual(worker_custom.manager.drain_timeout_s, 1860.0)
    self.assertEqual(worker_custom.info().resources["drain_timeout_s"], 1860.0)
    self.assertTrue(worker_custom.info().resources["partial_rollout"])
    custom_meta = worker_custom.initialize().metadata
    self.assertEqual(custom_meta["drain_timeout_s"], 1860.0)
    self.assertTrue(custom_meta["partial_rollout"])
    worker_custom.stop()

    for invalid in (0, -10.0, float("nan"), float("inf"), True, False):
      with self.assertRaisesRegex(
          ValueError, "drain_timeout_s must be a positive finite number"
      ):
        rollout_worker.RolloutConfig(drain_timeout_s=invalid)

  def test_resolves_registered_env_and_agent_with_configs(self):
    class _FakeEnv(mocks.MockEnvironment):

      def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs

    class _FakeAgent(mocks.MockAgent):

      def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs

    env_cfg = {"backend": "k8s"}
    agent_cfg = {"scaffold": "r2egym", "source": "worker"}
    with (
        mock.patch.object(
            registry.ENV_REGISTRY, "get", return_value=_FakeEnv
        ) as mock_env_get,
        mock.patch.object(
            registry.AGENT_REGISTRY, "get", return_value=_FakeAgent
        ) as mock_agent_get,
    ):
      worker = rollout_worker.RolloutWorker(
          worker_id="rollout_worker_reg",
          config=rollout_worker.RolloutConfig(),
          sampler=mocks.MockBaseSamplerImpl(
              sampler_name="test_sampler", default_delay=0.0
          ),
          tokenizer=mocks.MockTokenizer(),
          chat_parser=mocks.MockChatParser(),
          env_name="test_env",
          agent_name="test_agent",
          env_config=env_cfg,
          agent_config=agent_cfg,
      )

    mock_env_get.assert_called_once_with("test_env")
    mock_agent_get.assert_called_once_with("test_agent")
    self.assertIs(worker.manager.env_factory, _FakeEnv)
    self.assertIs(worker.manager.agent_factory, _FakeAgent)
    self.assertIsInstance(worker.manager.env_config, types.MappingProxyType)
    self.assertIsInstance(worker.manager.agent_config, types.MappingProxyType)
    env_cfg["backend"] = "mutated"
    agent_cfg["source"] = "mutated"
    self.assertEqual(worker.manager.env_config, {"backend": "k8s"})
    self.assertEqual(
        worker.manager.agent_config,
        {"scaffold": "r2egym", "source": "worker"},
    )

  def test_unregistered_env_or_agent_raises_key_error(self):
    with self.assertRaises(KeyError):
      rollout_worker.RolloutWorker(
          config=rollout_worker.RolloutConfig(),
          worker_id="rollout_worker_bad_env",
          sampler=mocks.MockBaseSamplerImpl(
              sampler_name="test_sampler", default_delay=0.0
          ),
          tokenizer=mocks.MockTokenizer(),
          chat_parser=mocks.MockChatParser(),
          env_name="unregistered_env_xyz",
          agent_name="mock_agent",
      )
    with self.assertRaises(KeyError):
      rollout_worker.RolloutWorker(
          config=rollout_worker.RolloutConfig(),
          worker_id="rollout_worker_bad_agent",
          sampler=mocks.MockBaseSamplerImpl(
              sampler_name="test_sampler", default_delay=0.0
          ),
          tokenizer=mocks.MockTokenizer(),
          chat_parser=mocks.MockChatParser(),
          env_name="mock_env",
          agent_name="unregistered_agent_xyz",
      )


class RolloutWorkerOTelMetricsTest(absltest.TestCase):
  """Verifies direct OpenTelemetry SDK instruments emitted by RolloutWorker."""

  def setUp(self):
    super().setUp()
    self.reader = sdk_metrics_export.InMemoryMetricReader()
    self.meter_provider = sdk_metrics.MeterProvider(
        metric_readers=[self.reader]
    )
    self.addCleanup(self.meter_provider.shutdown)
    self.sampler = mocks.MockBaseSamplerImpl(
        sampler_name="test_sampler", default_delay=0.0
    )
    self.worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_otel_0",
        sampler=self.sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        otel_meter_provider=self.meter_provider,
    )

  def test_emits_all_rollout_worker_otel_instruments_from_trajectory_item(self):
    ctx = lineage.LineageContext(
        tracking_id="traj_p1_0",
        task_name="swe_bench",
        parent_tracking_ids=["p1"],
    )
    item = datatypes.TrajectoryItem(
        prompt_id="p1",
        group_index=0,
        traj={
            "status": "SUCCEEDED",
            "prompt_tokens": np.array([1, 2, 3, 4], dtype=np.int32),
            "conversation_tokens": np.array(
                [10, 11, 12, 13, 98, 99, 14, 15], dtype=np.int32
            ),
            "assistant_turn_lengths": [4, 2],
            "execution_time_s": 1.25,
            "sampler_time_s": 0.75,
            "env_time": {
                "reset_latency": 0.10,
                "step_latency": [0.20, 0.30],
                "close_latency": 0.05,
            },
            "reward_time": {
                "reward_latency": 0.15,
            },
        },
        metadata={
            "clipped": False,
            "lineage": ctx,
        },
    )

    resp = self.worker._to_rollout_response(item)
    self.assertEqual(resp.status, "COMPLETED")
    metrics = otel_testing.collect_metrics(self.reader)

    self.assertEqual(
        metrics["tunix.worker.trajectories.completed"],
        [(
            1,
            None,
            {
                "worker_id": "rollout_otel_0",
                "task_name": "swe_bench",
                "status": "SUCCEEDED",
                "clipped": "false",
                "has_error": "false",
            },
        )],
    )
    self.assertEqual(
        metrics["tunix.worker.turns.total"],
        [(
            2,
            None,
            {
                "worker_id": "rollout_otel_0",
                "task_name": "swe_bench",
            },
        )],
    )
    self.assertEqual(
        metrics["tunix.worker.prompt_tokens"],
        [(
            4,
            1,
            {
                "worker_id": "rollout_otel_0",
                "task_name": "swe_bench",
                "status": "SUCCEEDED",
            },
        )],
    )
    self.assertEqual(
        metrics["tunix.worker.completion_tokens"],
        [(
            6,
            1,
            {
                "worker_id": "rollout_otel_0",
                "task_name": "swe_bench",
                "status": "SUCCEEDED",
                "clipped": "false",
            },
        )],
    )
    exec_pts = metrics["tunix.worker.execution_sec"]
    self.assertLen(exec_pts, 1)
    self.assertAlmostEqual(exec_pts[0][0], 1.25)
    self.assertEqual(exec_pts[0][1], 1)
    self.assertEqual(
        exec_pts[0][2],
        {
            "worker_id": "rollout_otel_0",
            "task_name": "swe_bench",
            "status": "SUCCEEDED",
        },
    )

    sampler_pts = metrics["tunix.worker.sampler_time_s"]
    self.assertLen(sampler_pts, 1)
    self.assertAlmostEqual(sampler_pts[0][0], 0.75)
    self.assertEqual(sampler_pts[0][1], 1)
    self.assertEqual(
        sampler_pts[0][2],
        {
            "worker_id": "rollout_otel_0",
            "task_name": "swe_bench",
        },
    )

    env_by_op = {
        attrs["op"]: (val, cnt, attrs)
        for val, cnt, attrs in metrics["tunix.worker.env_time_sec"]
    }
    self.assertCountEqual(env_by_op.keys(), ["reset", "step", "close"])
    self.assertAlmostEqual(env_by_op["reset"][0], 0.10)
    self.assertEqual(env_by_op["reset"][1], 1)
    self.assertAlmostEqual(env_by_op["step"][0], 0.50)
    self.assertEqual(env_by_op["step"][1], 2)
    self.assertAlmostEqual(env_by_op["close"][0], 0.05)
    self.assertEqual(env_by_op["close"][1], 1)

    reward_pts = metrics["tunix.worker.reward_time_sec"]
    self.assertLen(reward_pts, 1)
    self.assertAlmostEqual(reward_pts[0][0], 0.15)
    self.assertEqual(reward_pts[0][1], 1)
    self.assertEqual(
        reward_pts[0][2],
        {
            "worker_id": "rollout_otel_0",
            "task_name": "swe_bench",
        },
    )

  def test_emits_clipped_error_and_single_count_with_on_complete(self):
    # 1. TrajectoryError without lineage uses task_name="" and status="ERROR".
    err = trajectory_types.TrajectoryError(
        trajectory_id="err_1",
        prompt_id="p_err",
        error_message="boom",
        error_type="RuntimeError",
    )
    self.worker._to_rollout_response(err)

    # 2. Clipped TrajectoryItem with TIMEOUT status and prompt_length override.
    clipped_item = datatypes.TrajectoryItem(
        prompt_id="p_clip",
        group_index=1,
        traj={
            "status": "TIMEOUT",
            "prompt_tokens": np.array([0, 0, 1, 2, 3], dtype=np.int32),
            "prompt_length": 3,
            "assistant_turn_lengths": [4],
        },
        metadata={"clipped": True},
    )
    self.worker._to_rollout_response(clipped_item)

    # 3. Budget termination (MAX_CONTEXT_LIMIT_REACHED) sets has_error="false";
    # untokenized empty prompt_tokens=[], timed-out close_latency=0.0, and
    # unexecuted pre-seeded reward_latency=0.0 are skipped rather than recorded
    # as spurious 0 observations.
    budget_item = datatypes.TrajectoryItem(
        prompt_id="p_budget",
        group_index=0,
        traj={
            "status": "MAX_CONTEXT_LIMIT_REACHED",
            "prompt_tokens": [],
            "assistant_turn_lengths": [3, 2],
            "env_time": {
                "reset_latency": 0.12,
                "step_latency": [],
                "close_latency": 0.0,
            },
            "reward_time": {
                "reward_latency": 0.0,
            },
        },
        metadata={"clipped": True},
    )
    self.worker._to_rollout_response(budget_item)

    # 4. End-to-end generate() with on_complete callback must record once.
    callback_responses = []
    req = datatypes.RolloutRequest(
        request_id="req_gen_1",
        prompt="What is 2+2?",
        prompt_id="prompt_gen_1",
        group_index=0,
    )
    resp = asyncio.run(
        self.worker.generate(req, on_complete=callback_responses.append)
    )
    self.assertLen(callback_responses, 1)
    self.assertIs(callback_responses[0], resp)

    metrics = otel_testing.collect_metrics(self.reader)
    completed_by_status = {
        attrs["status"]: (val, attrs)
        for val, _, attrs in metrics["tunix.worker.trajectories.completed"]
    }
    self.assertEqual(
        completed_by_status["ERROR"],
        (
            1,
            {
                "worker_id": "rollout_otel_0",
                "task_name": "",
                "status": "ERROR",
                "clipped": "false",
                "has_error": "true",
            },
        ),
    )
    self.assertEqual(
        completed_by_status["TIMEOUT"],
        (
            1,
            {
                "worker_id": "rollout_otel_0",
                "task_name": "",
                "status": "TIMEOUT",
                "clipped": "true",
                "has_error": "true",
            },
        ),
    )
    self.assertEqual(
        completed_by_status["MAX_CONTEXT_LIMIT_REACHED"],
        (
            1,
            {
                "worker_id": "rollout_otel_0",
                "task_name": "",
                "status": "MAX_CONTEXT_LIMIT_REACHED",
                "clipped": "true",
                "has_error": "false",
            },
        ),
    )
    gen_status = str(resp.payload.traj["status"])
    self.assertEqual(completed_by_status[gen_status][0], 1)

    prompt_by_status = {
        attrs["status"]: val
        for val, _, attrs in metrics["tunix.worker.prompt_tokens"]
    }
    # Uses unpadded prompt_length=3 rather than len(prompt_tokens)=5, and skips
    # untokenized empty prompt_tokens=[] on MAX_CONTEXT_LIMIT_REACHED.
    self.assertEqual(prompt_by_status["TIMEOUT"], 3)
    self.assertNotIn("MAX_CONTEXT_LIMIT_REACHED", prompt_by_status)

    env_ops_recorded = {
        attrs["op"] for _, _, attrs in metrics["tunix.worker.env_time_sec"]
    }
    # budget_item had reset=0.12, close=0.0 (timed-out), while generate() used
    # MockEnvironment with positive reset/step/close; verify budget_item did not
    # add a second close observation if only generate() closed cleanly.
    close_cnt = sum(
        cnt
        for _, cnt, attrs in metrics["tunix.worker.env_time_sec"]
        if attrs["op"] == "close"
    )
    self.assertIn("reset", env_ops_recorded)
    self.assertLessEqual(close_cnt, 1)
    # Neither budget_item (masked_out reward_latency=0.0) nor MockEnvironment
    # (final_reward_fn=None -> pre-seeded reward_latency=0.0) ran a final reward
    # callback, so reward_time_sec must record zero observations.
    self.assertNotIn("tunix.worker.reward_time_sec", metrics)

    completion_by_status = {
        attrs["status"]: val
        for val, _, attrs in metrics["tunix.worker.completion_tokens"]
    }
    self.assertEqual(completion_by_status["TIMEOUT"], 4)
    self.assertEqual(completion_by_status["MAX_CONTEXT_LIMIT_REACHED"], 5)

    # 5. Store-rehydrated empty timing dicts `{}` emit zero timing points, and
    # contract violations fail loudly before mutating counters and when OTel is
    # disabled.
    rehydrated_item = datatypes.TrajectoryItem(
        prompt_id="p_rehydrated",
        group_index=0,
        traj={"status": "SUCCEEDED", "env_time": {}, "reward_time": {}},
    )
    self.worker._to_rollout_response(rehydrated_item)
    with self.assertRaises(TypeError):
      asyncio.run(
          self.worker.generate(
              datatypes.RolloutRequest(
                  request_id="req_bad_lineage",
                  prompt="bad",
                  prompt_id="p_bad",
                  metadata={"lineage": "not_a_lineage_context"},
              )
          )
      )
    with self.assertRaises(TypeError):
      self.worker._to_rollout_response(
          datatypes.TrajectoryItem(
              prompt_id="p",
              group_index=0,
              traj={"status": datatypes.TrajectoryStatus.SUCCEEDED},
          )
      )
    with self.assertRaises(TypeError):
      self.worker._to_rollout_response(
          datatypes.TrajectoryItem(
              prompt_id="p",
              group_index=0,
              traj={"status": "SUCCEEDED", "env_time": 0.5},
          )
      )
    with self.assertRaises(TypeError):
      self.worker._to_rollout_response(
          datatypes.TrajectoryItem(
              prompt_id="p",
              group_index=0,
              traj={"status": "SUCCEEDED", "reward_time": 0.5},
          )
      )
    with mock.patch.object(self.worker._otel, "_enabled", False):
      with self.assertRaises(TypeError):
        self.worker._to_rollout_response(
            datatypes.TrajectoryItem(prompt_id="p", group_index=0, traj=None)  # pyrefly: ignore[bad-argument-type]
        )
      with self.assertRaises(KeyError):
        self.worker._to_rollout_response(
            datatypes.TrajectoryItem(prompt_id="p", group_index=0, traj={})
        )
      with self.assertRaises(TypeError):
        self.worker._to_rollout_response(
            datatypes.TrajectoryItem(
                prompt_id="p",
                group_index=0,
                traj={"status": "SUCCEEDED", "reward_time": 0.5},
            )
        )
      with self.assertRaises(TypeError):
        self.worker._to_rollout_response(
            datatypes.TrajectoryItem(
                prompt_id="p",
                group_index=0,
                traj={"status": "SUCCEEDED"},
                metadata={"lineage": "not_a_lineage_context"},
            )
        )

  def test_emits_weight_sync_durations_and_requests_inflight_gauge(self):
    enter_sample = asyncio.Event()
    release_sample = asyncio.Event()

    class _BlockingSampler(mocks.MockBaseSamplerImpl):

      async def sample(self, req):
        enter_sample.set()
        await release_sample.wait()
        return await super().sample(req)

    worker_1 = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_otel_1",
        sampler=_BlockingSampler(sampler_name="blocking_sampler"),
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        otel_meter_provider=self.meter_provider,
    )

    async def _run_sync_and_inflight():
      req_sync = datatypes.WeightSyncRequest(
          controller_id="c",
          policy_version=2,
          extra_config={"req_id": "wsync-v2-r0", "uuid": 1},
      )
      await self.worker.pre_weight_sync(req_sync)
      # Idempotent duplicate pre_weight_sync must not overwrite pause start.
      first_pause_start = self.worker._otel._sync_pause_start_s  # pylint: disable=protected-access
      await self.worker.pre_weight_sync(req_sync)
      self.assertEqual(
          self.worker._otel._sync_pause_start_s, first_pause_start  # pylint: disable=protected-access
      )
      await self.worker.weight_sync(req_sync)
      await self.worker.post_weight_sync(req_sync)
      # Stale abort for an already-committed round must not emit aborted_paused.
      await self.worker.abort_weight_sync(req_sync)

      # Second round: genuine abort emits aborted_paused.
      req_abort = datatypes.WeightSyncRequest(
          controller_id="c",
          policy_version=3,
          extra_config={"req_id": "wsync-v3-r0", "uuid": 2},
      )
      await self.worker.pre_weight_sync(req_abort)
      await self.worker.abort_weight_sync(req_abort)

      # Observe live inflight gauge across both workers while worker_1 has 1
      # active request suspended in sampler.sample().
      gen_task = asyncio.create_task(
          worker_1.generate(
              datatypes.RolloutRequest(
                  request_id="req_inflight_1",
                  prompt="What is 2+2?",
                  prompt_id="p_inflight",
                  group_index=0,
              )
          )
      )
      await enter_sample.wait()
      active_metrics = otel_testing.collect_metrics(self.reader)
      release_sample.set()
      await gen_task
      idle_metrics = otel_testing.collect_metrics(self.reader)
      return active_metrics, idle_metrics

    active_metrics, idle_metrics = asyncio.run(_run_sync_and_inflight())

    ws_by_phase = {
        attrs["phase"]: (val, cnt, attrs)
        for val, cnt, attrs in idle_metrics["tunix.worker.weight_sync.duration"]
    }
    self.assertCountEqual(
        ws_by_phase.keys(),
        ["pre", "h2d", "post", "total_paused", "aborted_paused"],
    )
    self.assertEqual(ws_by_phase["pre"][1], 3)
    self.assertEqual(ws_by_phase["h2d"][1], 1)
    self.assertEqual(ws_by_phase["post"][1], 1)
    self.assertEqual(ws_by_phase["total_paused"][1], 1)
    self.assertEqual(ws_by_phase["aborted_paused"][1], 1)
    for val, _, attrs in ws_by_phase.values():
      self.assertGreaterEqual(val, 0.0)
      self.assertEqual(attrs["worker_id"], "rollout_otel_0")

    active_inflight = {
        (attrs["worker_id"], attrs["phase"]): val
        for val, _, attrs in active_metrics["tunix.worker.requests_inflight"]
    }
    self.assertEqual(
        active_inflight,
        {
            ("rollout_otel_0", "sampling"): 0,
            ("rollout_otel_0", "env"): 0,
            ("rollout_otel_0", "paused"): 0,
            ("rollout_otel_1", "sampling"): 1,
            ("rollout_otel_1", "env"): 0,
            ("rollout_otel_1", "paused"): 0,
        },
    )
    idle_inflight = {
        (attrs["worker_id"], attrs["phase"]): val
        for val, _, attrs in idle_metrics["tunix.worker.requests_inflight"]
    }
    self.assertEqual(
        idle_inflight,
        {
            ("rollout_otel_0", "sampling"): 0,
            ("rollout_otel_0", "env"): 0,
            ("rollout_otel_0", "paused"): 0,
            ("rollout_otel_1", "sampling"): 0,
            ("rollout_otel_1", "env"): 0,
            ("rollout_otel_1", "paused"): 0,
        },
    )

    worker_1.stop()
    post_stop_metrics = otel_testing.collect_metrics(self.reader)
    post_stop_inflight = {
        (attrs["worker_id"], attrs["phase"]): val
        for val, _, attrs in post_stop_metrics["tunix.worker.requests_inflight"]
    }
    self.assertEqual(
        post_stop_inflight,
        {
            ("rollout_otel_0", "sampling"): 0,
            ("rollout_otel_0", "env"): 0,
            ("rollout_otel_0", "paused"): 0,
        },
    )

  def test_requests_inflight_gauge_tracks_sampling_env_and_paused(
      self,
  ):
    step_entered = threading.Event()
    step_release = threading.Event()
    sample_entered: list[asyncio.Event] = []
    sample_release: list[asyncio.Event] = []

    class _GatedEnv(mocks.MockEnvironment):

      def __init__(self, **kwargs):
        super().__init__(max_steps=2, **kwargs)

      def step(self, action):
        self.step_count += 1
        if self.step_count == 1:
          step_entered.set()
          step_release.wait(timeout=5.0)
          return ("step_1_obs", 0.1, False, {})
        return ("done_obs", 1.0, True, {})

    env_name = "mock_gated_phase_env"
    registry.ENV_REGISTRY.register(env_name)(_GatedEnv)
    reg = registry.ENV_REGISTRY._registry  # pylint: disable=protected-access
    self.addCleanup(reg.pop, env_name, None)

    class _TwoTurnBlockingSampler(mocks.MockBaseSamplerImpl):

      def __init__(self):
        super().__init__(sampler_name="two_turn_sampler", default_delay=0.0)
        self._turn = 0

      async def sample(self, req):
        idx = self._turn
        self._turn += 1
        sample_entered[idx].set()
        await sample_release[idx].wait()
        return await super().sample(req)

    phase_worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(partial_rollout=True),
        worker_id="rollout_phase_e2e",
        sampler=_TwoTurnBlockingSampler(),
        env_name=env_name,
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        otel_meter_provider=self.meter_provider,
    )
    self.addCleanup(phase_worker.stop)

    def _worker_phases() -> dict[str, int]:
      collected = otel_testing.collect_metrics(self.reader)
      return {
          attrs["phase"]: int(val)
          for val, _, attrs in collected["tunix.worker.requests_inflight"]
          if attrs["worker_id"] == "rollout_phase_e2e"
      }

    async def _run():
      sample_entered.extend([asyncio.Event(), asyncio.Event()])
      sample_release.extend([asyncio.Event(), asyncio.Event()])
      gen_task = asyncio.create_task(
          phase_worker.generate(
              datatypes.RolloutRequest(
                  request_id="req_phase_e2e",
                  prompt="Solve multi-turn task",
                  prompt_id="p_phase_e2e",
                  group_index=0,
                  max_turns=2,
              )
          )
      )
      try:
        # Turn 1 sampling inside sampler.sample().
        await asyncio.wait_for(sample_entered[0].wait(), timeout=5.0)
        self.assertEqual(
            _worker_phases(),
            {"sampling": 1, "env": 0, "paused": 0},
        )
        sample_release[0].set()

        # Turn 1 environment execution inside env.step().
        self.assertTrue(await asyncio.to_thread(step_entered.wait, 5.0))
        self.assertEqual(
            _worker_phases(),
            {"sampling": 0, "env": 1, "paused": 0},
        )

        # Weight sync pauses the collector before turn 2 model_call().
        sync_req = datatypes.WeightSyncRequest(
            controller_id="c",
            policy_version=2,
            extra_config={"req_id": "wsync-phase-v2", "uuid": 10},
        )
        await phase_worker.pre_weight_sync(sync_req)
        step_release.set()
        await mocks.wait_until(
            lambda: _worker_phases()["paused"] == 1,
            message="Timed out waiting for paused phase observation.",
        )
        self.assertEqual(
            _worker_phases(),
            {"sampling": 0, "env": 0, "paused": 1},
        )

        # Completing weight sync resumes turn 2 sampling, then returns to idle.
        await phase_worker.weight_sync(sync_req)
        await phase_worker.post_weight_sync(sync_req)
        await asyncio.wait_for(sample_entered[1].wait(), timeout=5.0)
        self.assertEqual(
            _worker_phases(),
            {"sampling": 1, "env": 0, "paused": 0},
        )
        sample_release[1].set()
        await asyncio.wait_for(gen_task, timeout=5.0)
        self.assertEqual(
            _worker_phases(),
            {"sampling": 0, "env": 0, "paused": 0},
        )
      finally:
        step_release.set()
        for ev in sample_release:
          ev.set()
        if not gen_task.done():
          gen_task.cancel()
          try:
            await gen_task
          except BaseException:  # pylint: disable=broad-exception-caught
            pass

    asyncio.run(_run())

  def test_records_nothing_when_opentelemetry_is_not_installed(self):
    with mock.patch.object(otel_metrics, "otel_api", None):
      disabled_worker = rollout_worker.RolloutWorker(
          config=rollout_worker.RolloutConfig(),
          worker_id="rollout_otel_disabled",
          sampler=self.sampler,
          env_name="mock_env",
          agent_name="mock_agent",
          tokenizer=mocks.MockTokenizer(),
          chat_parser=mocks.MockChatParser(),
          otel_meter_provider=self.meter_provider,
      )
    self.assertFalse(disabled_worker._otel._enabled)

    resp = disabled_worker._to_rollout_response(
        datatypes.TrajectoryItem(
            prompt_id="p",
            group_index=0,
            traj={"status": "SUCCEEDED", "assistant_turn_lengths": [2]},
        )
    )
    self.assertEqual(resp.status, "COMPLETED")

    async def _run_sync_round():
      req_sync = datatypes.WeightSyncRequest(
          controller_id="c",
          policy_version=2,
          extra_config={"req_id": "wsync-v2-r0", "uuid": 1},
      )
      await disabled_worker.pre_weight_sync(req_sync)
      await disabled_worker.weight_sync(req_sync)
      await disabled_worker.post_weight_sync(req_sync)

    asyncio.run(_run_sync_round())
    disabled_worker._otel.unregister_inflight()

    # Only the enabled worker from `setUp` is observed, and only through the
    # `requests_inflight` gauge it registered.
    metrics = otel_testing.collect_metrics(self.reader)
    self.assertNotIn("tunix.worker.trajectories.completed", metrics)
    self.assertNotIn("tunix.worker.weight_sync.duration", metrics)
    self.assertCountEqual(
        [attrs for _, _, attrs in metrics["tunix.worker.requests_inflight"]],
        [
            {"worker_id": "rollout_otel_0", "phase": "sampling"},
            {"worker_id": "rollout_otel_0", "phase": "env"},
            {"worker_id": "rollout_otel_0", "phase": "paused"},
        ],
    )

  def test_forwards_vllm_stats_reader_to_otel_metrics_and_detaches_on_stop(
      self,
  ):
    samples = (
        types.SimpleNamespace(
            name="vllm:num_requests_running", value=2.0, labels={}
        ),
        types.SimpleNamespace(
            name="vllm:num_requests_waiting", value=3.0, labels={}
        ),
        types.SimpleNamespace(
            name="vllm:kv_cache_usage_perc", value=0.45, labels={}
        ),
        types.SimpleNamespace(
            name="vllm:generation_tokens_total", value=120.0, labels={}
        ),
    )

    class _FakeRegistry:
      """Minimal `CollectorRegistry` stand-in avoiding optional OSS CI dep."""

      def restricted_registry(self, names):
        wanted = frozenset(names)
        matched = tuple(s for s in samples if s.name in wanted)
        return types.SimpleNamespace(
            collect=lambda: (types.SimpleNamespace(samples=matched),)
        )

    prom_registry = _FakeRegistry()

    worker_reader = sdk_metrics_export.InMemoryMetricReader()
    worker_provider = sdk_metrics.MeterProvider(metric_readers=[worker_reader])
    self.addCleanup(worker_provider.shutdown)

    worker = rollout_worker.RolloutWorker(
        config=rollout_worker.RolloutConfig(),
        worker_id="rollout_vllm_di_0",
        sampler=self.sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        otel_meter_provider=worker_provider,
        vllm_stats_reader=otel_metrics.VllmPrometheusStatsReader(
            registry=prom_registry
        ),
    )
    self.addCleanup(worker.stop)

    metrics = otel_testing.collect_metrics(worker_reader)
    vllm_reqs = {
        attrs["state"]: val
        for val, _, attrs in metrics["tunix.worker.vllm.requests"]
    }
    self.assertEqual(vllm_reqs, {"running": 2, "waiting": 3})
    self.assertEqual(
        metrics["tunix.worker.kv_cache_usage_ratio"],
        [(0.45, None, {"worker_id": "rollout_vllm_di_0"})],
    )
    self.assertEqual(
        metrics["tunix.worker.decode_tokens.total"],
        [(120, None, {"worker_id": "rollout_vllm_di_0"})],
    )

    # Stopping the worker unregisters its observable vLLM and inflight metrics.
    worker.stop()
    post_stop = otel_testing.collect_metrics(worker_reader)
    self.assertNotIn("tunix.worker.vllm.requests", post_stop)
    self.assertNotIn("tunix.worker.kv_cache_usage_ratio", post_stop)
    self.assertNotIn("tunix.worker.decode_tokens.total", post_stop)
    self.assertNotIn("tunix.worker.requests_inflight", post_stop)

  def test_emits_rollout_worker_otel_events_without_mutating_lineage(self):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    worker = rollout_worker.RolloutWorker(
        worker_id="rollout_ev_0",
        sampler=mocks.MockBaseSamplerImpl(
            sampler_name="test_sampler", default_delay=0.0
        ),
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=rollout_worker.RolloutConfig(),
        otel_logger_provider=provider,
    )
    worker.initialize()
    ctx = lineage.LineageContext(
        tracking_id="traj_ev_0", parent_tracking_ids=["p_ev"]
    )
    ctx.add_event("engine.dispatch", "rollout")
    req = datatypes.RolloutRequest(
        prompt="hi",
        prompt_id="p_ev",
        target_policy_version=0,
        metadata={"lineage": ctx},
    )

    async def _run():
      return await worker.generate(requests=req)

    resp = asyncio.run(_run())
    # LineageContext.events stays strictly at the 3 provenance milestones.
    self.assertEqual(
        [(e.component, e.operation) for e in resp.metadata["lineage"].events],
        [
            ("engine.dispatch", "rollout"),
            ("worker.received", "generate"),
            ("worker.rollout", "generate"),
        ],
    )
    records = [r.log_record for r in exporter.get_finished_logs()]
    names = [r.event_name for r in records]
    self.assertIn("tunix.event.worker.rollout.episode.start", names)
    self.assertIn("tunix.event.worker.rollout.episode.env_reset_done", names)
    self.assertIn("tunix.event.worker.rollout.episode.sample_done", names)
    self.assertIn("tunix.event.worker.rollout.episode.env_step_done", names)
    for rec in records:
      self.assertEqual(rec.attributes.get("tunix.tracking_id"), "traj_ev_0")
      self.assertEqual(
          rec.attributes.get("tunix.parent_tracking_ids"), ("p_ev",)
      )
      self.assertEqual(rec.attributes.get("tunix.worker_id"), "rollout_ev_0")
    ep_start = next(
        r
        for r in records
        if r.event_name == "tunix.event.worker.rollout.episode.start"
    )
    self.assertEqual(ep_start.attributes.get("tunix.policy_version"), 0)

  def test_exports_rollout_otel_events_to_jsonl_on_disk(self):
    export_dir = epath.Path(self.create_tempdir().full_path) / "otel_export"
    resource = sdk_resources.Resource.create({
        "service.name": "tunix-rollout",
        "tunix.role": "rollout",
        "tunix.run_id": "run_rollout_disk_test",
        "tunix.worker_id": "rollout_disk_0",
    })
    exporter = otel_jsonl_exporter.ChunkedJsonlLogExporter(
        export_dir, role="rollout", worker_id="rollout_disk_0"
    )
    provider = sdk_logs.LoggerProvider(resource=resource)
    provider.add_log_record_processor(
        sdk_logs_export.BatchLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    lineage_otel.install(provider)
    self.addCleanup(lineage.set_event_sink, None)

    worker = rollout_worker.RolloutWorker(
        worker_id="rollout_disk_0",
        sampler=mocks.MockBaseSamplerImpl(
            sampler_name="test_sampler", default_delay=0.0
        ),
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=rollout_worker.RolloutConfig(),
        otel_logger_provider=provider,
    )
    worker.initialize()
    ctx = lineage.LineageContext(
        tracking_id="traj_disk_0", parent_tracking_ids=["p_disk"]
    )
    req = datatypes.RolloutRequest(
        prompt="hi",
        prompt_id="p_disk",
        target_policy_version=1,
        metadata={"lineage": ctx},
    )

    asyncio.run(worker.generate(requests=req))
    self.assertTrue(provider.force_flush())

    self.assertEmpty(list(export_dir.glob(".*.tmp")))
    jsonl_files = sorted(export_dir.glob("events_rollout_rollout_disk_0_*.jsonl"))
    self.assertNotEmpty(jsonl_files)
    rows = [
        json.loads(line)
        for path in jsonl_files
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    names = [row["event_name"] for row in rows]
    self.assertEqual(
        names,
        [
            "tunix.lineage.worker.received.generate",
            "tunix.event.worker.rollout.episode.start",
            "tunix.event.worker.rollout.episode.env_reset_start",
            "tunix.event.worker.rollout.episode.env_reset_done",
            "tunix.event.worker.rollout.episode.sample_start",
            "tunix.event.worker.rollout.episode.sample_done",
            "tunix.event.worker.rollout.episode.env_step_start",
            "tunix.event.worker.rollout.episode.env_step_done",
            "tunix.event.worker.rollout.episode.env_close_start",
            "tunix.event.worker.rollout.episode.env_close_done",
            "tunix.lineage.worker.rollout.generate",
        ],
    )
    for row in rows:
      self.assertEqual(
          row["resource"]["attributes"]["tunix.run_id"],
          "run_rollout_disk_test",
      )
      self.assertEqual(row["resource"]["attributes"]["tunix.role"], "rollout")
      self.assertEqual(row["attributes"]["tunix.tracking_id"], "traj_disk_0")
      self.assertEqual(
          row["attributes"]["tunix.parent_tracking_ids"], ["p_disk"]
      )
      self.assertIsInstance(row["body"]["timestamp_s"], float)
      self.assertTrue(row["timestamp"])


class RolloutWorkerStagingRpcTest(parameterized.TestCase):

  def _make_moe_worker(
      self,
      *,
      staging_max_bytes: int = 8 * 1024 * 1024,
      max_prompt_length: int = 64,
      response_tokens_per_turn: int = 16,
      num_layers: int = 4,
      top_k: int = 8,
      decode_sleep_s: float = 0.0,
  ) -> rollout_worker.RolloutWorker:
    cfg = rollout_worker.RolloutConfig(
        max_prompt_length=max_prompt_length,
        max_tokens_to_generate=response_tokens_per_turn,
        return_routed_experts=True,
        routed_experts_encode_mode="uint10",
        routed_experts_num_experts=384,
        staging_max_bytes=staging_max_bytes,
    )
    sampler = mocks.MockBaseSamplerImpl(
        sampler_name="moe_sampler",
        default_delay=decode_sleep_s,
        response_tokens_per_turn=response_tokens_per_turn,
        min_turns=0,
        routed_experts_shape_spec=(num_layers, top_k),
        num_experts=384,
        config=cfg,
    )
    return rollout_worker.RolloutWorker(
        worker_id="rollout-moe-0",
        config=cfg,
        sampler=sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
    )

  def test_inline_default_vs_staged_ref_and_info_resources(self):
    worker = self._make_moe_worker()
    info = worker.info()
    self.assertEqual(info.resources["routed_experts_shape"], (4, 8))
    self.assertEqual(info.resources["staging_max_bytes"], 8 * 1024 * 1024)
    init_resp = worker.initialize()
    self.assertEqual(init_resp.metadata["routed_experts_shape"], (4, 8))
    self.assertEqual(init_resp.metadata["staging_max_bytes"], 8 * 1024 * 1024)
    init_resp_idempotent = worker.initialize()
    self.assertEqual(
        init_resp_idempotent.metadata["routed_experts_shape"], (4, 8)
    )
    self.assertEqual(
        init_resp_idempotent.metadata["staging_max_bytes"], 8 * 1024 * 1024
    )

    # Default stage_routed_experts=False keeps inline routed_experts.
    inline_resp = asyncio.run(
        worker.generate(
            datatypes.RolloutRequest(
                prompt="short",
                prompt_id="p_inline",
                max_turns=1,
                max_response_length=16,
                metadata={"env_config": {"env_id": "e", "max_steps": 1}},
            )
        )
    )
    assert isinstance(inline_resp, datatypes.RolloutResponse)
    assert inline_resp.payload is not None
    self.assertIsNone(inline_resp.payload.routed_experts_ref)
    self.assertIn("routed_experts", inline_resp.payload.traj)
    self.assertEqual(worker.get_metrics()["staging/used_bytes"], 0)

    # stage_routed_experts=True returns RoutedExpertsRef with zero inline bytes.
    staged_resp = asyncio.run(
        worker.generate(
            datatypes.RolloutRequest(
                prompt="short",
                prompt_id="p_staged",
                max_turns=1,
                max_response_length=16,
                stage_routed_experts=True,
                metadata={"env_config": {"env_id": "e", "max_steps": 1}},
            )
        )
    )
    assert isinstance(staged_resp, datatypes.RolloutResponse)
    assert staged_resp.payload is not None
    ref = staged_resp.payload.routed_experts_ref
    self.assertIsNotNone(ref)
    assert ref is not None
    self.assertNotIn("routed_experts", staged_resp.payload.traj)
    self.assertGreater(worker.get_metrics()["staging/used_bytes"], 0)

    fetched_map = worker.fetch_staged(
        [ref.ref_id], expected_instance_id=ref.instance_id
    )
    assert fetched_map is not None
    fetched = fetched_map[ref.ref_id]
    self.assertEqual(fetched.shape[1:], (4, 2, 5))
    freed = worker.release_staged([ref.ref_id])
    self.assertEqual(freed, fetched.nbytes)
    self.assertEqual(worker.get_metrics()["staging/used_bytes"], 0)
    self.assertEqual(worker.get_metrics()["staging/reserved_bytes"], 0)

  def test_post_weight_sync_bool_safety_and_clear_staged_drains_all(self):
    worker = self._make_moe_worker(decode_sleep_s=0.05)

    async def _run():
      # Stage an entry at policy_version=0.
      r0 = await worker.generate(
          datatypes.RolloutRequest(
              prompt="a",
              prompt_id="p_v0",
              max_turns=1,
              max_response_length=16,
              stage_routed_experts=True,
              metadata={"env_config": {"env_id": "e", "max_steps": 1}},
          )
      )
      assert isinstance(r0, datatypes.RolloutResponse)
      assert (
          r0.payload is not None and r0.payload.routed_experts_ref is not None
      )

      # MockBaseSamplerImpl.post_weight_sync returns `True` (bool!): verify
      # policy_version=5 is recorded cleanly and min_retained=1 evicts v0!
      sync_req = datatypes.WeightSyncRequest(
          policy_version=5, min_retained_policy_version=1
      )
      await worker.pre_weight_sync(sync_req)
      await worker.weight_sync(sync_req)
      await worker.post_weight_sync(sync_req)
      self.assertEqual(worker.heartbeat().policy_version, 5)
      metrics = worker.get_metrics()
      self.assertEqual(metrics["staging/zombie_evictions_total"], 1)
      self.assertEqual(metrics["staging/used_bytes"], 0)

      # Stage one completed entry and one in-flight rollout, then clear_staged.
      _ = await worker.generate(
          datatypes.RolloutRequest(
              prompt="b",
              prompt_id="p_v5",
              max_turns=1,
              max_response_length=16,
              stage_routed_experts=True,
              metadata={"env_config": {"env_id": "e", "max_steps": 1}},
          )
      )
      inflight = asyncio.create_task(
          worker.generate(
              datatypes.RolloutRequest(
                  prompt="c",
                  prompt_id="p_inflight",
                  max_turns=1,
                  max_response_length=16,
                  stage_routed_experts=True,
                  metadata={"env_config": {"env_id": "e", "max_steps": 1}},
              )
          )
      )
      await asyncio.sleep(0.01)
      self.assertGreater(worker.get_metrics()["staging/reserved_bytes"], 0)
      cleared = await worker.clear_staged()
      self.assertEqual(cleared, 1)
      with self.assertRaises(asyncio.CancelledError):
        await inflight
      self.assertEqual(worker.get_metrics()["staging/used_bytes"], 0)
      self.assertEqual(worker.get_metrics()["staging/reserved_bytes"], 0)

    asyncio.run(_run())

  def test_grpc_bulk_tcp_fetch_and_release_staged_over_wire(self):
    # 61 layers * top-8 uint10 (610 B/tok) * 1024 tokens > 620 KiB (> 512 KiB
    # Bulk TCP threshold), exercising out-of-band Bulk TCP + LZ4 pull!
    worker = self._make_moe_worker(
        staging_max_bytes=16 * 1024 * 1024,
        response_tokens_per_turn=1024,
        num_layers=61,
        top_k=8,
    )

    async def _run():
      server = remote_execution.GrpcRemoteExecutionServer(
          worker, enable_bulk_transport=True
      )
      port = portpicker.pick_unused_port()
      await server.start_serving_async(port=port)
      handle = remote_execution.GrpcRemoteActorHandle(
          target_address=f"grpc://127.0.0.1:{port}",
          enable_bulk_transport=True,
      )
      try:
        resp = await handle.asubmit(
            "generate",
            datatypes.RolloutRequest(
                prompt="wire",
                prompt_id="p_wire",
                max_turns=1,
                max_response_length=1024,
                stage_routed_experts=True,
                metadata={"env_config": {"env_id": "e", "max_steps": 1}},
            ),
        )
        assert isinstance(resp, datatypes.RolloutResponse)
        assert resp.payload is not None
        ref = resp.payload.routed_experts_ref
        self.assertIsNotNone(ref)
        assert ref is not None

        fetched_map = await handle.asubmit(
            "fetch_staged", [ref.ref_id], expected_instance_id=ref.instance_id
        )
        arr = fetched_map[ref.ref_id]
        self.assertGreater(arr.nbytes, 512 * 1024)
        self.assertEqual(arr.shape[1:], (61, 2, 5))

        freed = await handle.asubmit("release_staged", [ref.ref_id])
        self.assertEqual(freed, arr.nbytes)
        metrics = await handle.asubmit("get_metrics")
        self.assertEqual(metrics["staging/used_bytes"], 0)
        self.assertEqual(metrics["staging/reserved_bytes"], 0)
      finally:
        await handle.close()
        await server.stop_serving(grace=0.0)

    asyncio.run(_run())

  def test_concurrent_and_cancelled_clear_staged_recovers_cleanly(self):
    worker = self._make_moe_worker(decode_sleep_s=0.04)

    async def _run():
      _ = await worker.generate(
          datatypes.RolloutRequest(
              prompt="staged_0",
              prompt_id="p_c0",
              max_turns=1,
              max_response_length=16,
              stage_routed_experts=True,
              metadata={"env_config": {"env_id": "e", "max_steps": 1}},
          )
      )
      c1, c2 = await asyncio.gather(
          worker.clear_staged(), worker.clear_staged()
      )
      self.assertEqual(c1 + c2, 1)
      self.assertEqual(worker.get_metrics()["staging/used_bytes"], 0)

      # Cancelling clear_staged() mid-drain must reopen the buffer so subsequent
      # staged rollouts and clear_staged() calls still succeed.
      inflight = asyncio.create_task(
          worker.generate(
              datatypes.RolloutRequest(
                  prompt="inflight",
                  prompt_id="p_c_inflight",
                  max_turns=1,
                  max_response_length=16,
                  stage_routed_experts=True,
                  metadata={"env_config": {"env_id": "e", "max_steps": 1}},
              )
          )
      )
      await asyncio.sleep(0.01)
      clear_task = asyncio.create_task(worker.clear_staged())
      await asyncio.sleep(0)
      clear_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await clear_task
      with self.assertRaises(asyncio.CancelledError):
        await inflight

      # Buffer is reopened and accepts fresh staged requests cleanly.
      fresh = await worker.generate(
          datatypes.RolloutRequest(
              prompt="fresh",
              prompt_id="p_fresh",
              max_turns=1,
              max_response_length=16,
              stage_routed_experts=True,
              metadata={"env_config": {"env_id": "e", "max_steps": 1}},
          )
      )
      assert isinstance(fresh, datatypes.RolloutResponse)
      assert (
          fresh.payload is not None
          and fresh.payload.routed_experts_ref is not None
      )
      self.assertEqual(await worker.clear_staged(), 1)
      self.assertEqual(worker.get_metrics()["staging/used_bytes"], 0)
      self.assertEqual(worker.get_metrics()["staging/reserved_bytes"], 0)

    asyncio.run(_run())

  def test_auto_encode_mode_without_num_experts_allows_inline_and_rejects_staged(
      self,
  ):
    cfg = rollout_worker.RolloutConfig(
        max_prompt_length=16,
        return_routed_experts=True,
        routed_experts_encode_mode="auto",
        routed_experts_num_experts=None,
    )
    worker = rollout_worker.RolloutWorker(
        worker_id="rollout-moe-auto",
        config=cfg,
        sampler=mocks.MockBaseSamplerImpl(
            sampler_name="moe_auto",
            routed_experts_shape_spec=(4, 8),
            response_tokens_per_turn=4,
            min_turns=0,
            config=cfg,
        ),
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
    )
    init_resp = worker.initialize()
    self.assertEqual(worker.state, datatypes.WorkerState.READY)
    self.assertEqual(init_resp.metadata["routed_experts_shape"], (4, 8))

    inline_resp = asyncio.run(
        worker.generate(
            datatypes.RolloutRequest(
                prompt="inline",
                prompt_id="p_auto_inline",
                max_turns=1,
                max_response_length=8,
                metadata={"env_config": {"env_id": "e", "max_steps": 1}},
            )
        )
    )
    assert isinstance(inline_resp, datatypes.RolloutResponse)
    assert inline_resp.payload is not None
    self.assertIn("routed_experts", inline_resp.payload.traj)
    self.assertIsNone(inline_resp.payload.routed_experts_ref)

    with self.assertRaisesRegex(
        ValueError, "requires a positive routed_experts_num_experts"
    ):
      asyncio.run(
          worker.generate(
              datatypes.RolloutRequest(
                  prompt="staged",
                  prompt_id="p_auto_staged",
                  max_turns=1,
                  max_response_length=8,
                  stage_routed_experts=True,
                  metadata={"env_config": {"env_id": "e", "max_steps": 1}},
              )
          )
      )

  def test_stop_closes_staging_buffer_and_clear_staged_recovers_on_error(self):
    worker = rollout_worker.RolloutWorker(
        worker_id="rollout-lifecycle",
        sampler=mocks.MockBaseSamplerImpl(
            sampler_name="mock_sampler",
            routed_experts_shape_spec=(2, 4),
        ),
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=rollout_worker.RolloutConfig(
            max_prompt_length=32,
            routed_experts_encode_mode="uint8",
            routed_experts_num_experts=128,
        ),
    )
    worker.initialize()

    async def _run():
      req_sync = datatypes.WeightSyncRequest(
          controller_id="c", policy_version=2
      )
      await worker.pre_weight_sync(req_sync)
      await worker.weight_sync(req_sync)
      await worker.post_weight_sync(req_sync)
      self.assertEqual(worker.info().resources["policy_version"], 2)

      with absltest.mock.patch.object(
          worker._staging_buffer,
          "finish_clear",
          side_effect=RuntimeError("boom"),
      ):
        with self.assertRaisesRegex(RuntimeError, "boom"):
          await worker.clear_staged()
      self.assertFalse(worker._staging_buffer.is_clearing)

      res = await worker._staging_buffer.reserve(
          worker._staging_buffer.max_bytes
      )
      waiter = asyncio.create_task(worker._staging_buffer.reserve(64))
      await asyncio.sleep(0.01)
      worker.stop()
      with self.assertRaisesRegex(RuntimeError, "clearing"):
        await asyncio.wait_for(waiter, timeout=1.0)
      del res

    asyncio.run(_run())

  def test_fetch_staged_returns_none_on_mismatched_instance_before_initialize(
      self,
  ):
    restarted = rollout_worker.RolloutWorker(
        worker_id="rollout-0",
        sampler=mocks.MockBaseSamplerImpl(
            sampler_name="moe_restarted", routed_experts_shape_spec=(4, 8)
        ),
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer=mocks.MockTokenizer(),
        chat_parser=mocks.MockChatParser(),
        config=rollout_worker.RolloutConfig(max_prompt_length=32),
    )
    self.assertIsNone(
        restarted.fetch_staged([1], expected_instance_id="stale-instance")
    )
    self.assertEqual(restarted.state, datatypes.WorkerState.PENDING)

  def _make_drain_worker(
      self,
  ) -> tuple[rollout_worker.RolloutWorker, mock.MagicMock]:
    worker = _worker()
    mock_store = mock.MagicMock()
    worker._trajectory_store = mock_store  # pylint: disable=protected-access
    worker.initialize()
    return worker, mock_store

  def _track_synthetic_task(
      self,
      worker: rollout_worker.RolloutWorker,
      task_id: str,
      coro,
  ) -> asyncio.Task[object]:
    task = asyncio.create_task(coro)
    worker.manager._active_tasks[task_id] = task  # pylint: disable=protected-access
    task.add_done_callback(
        lambda _: worker.manager._active_tasks.pop(task_id, None)  # pylint: disable=protected-access
    )
    return task

  async def _wait_for_staging_waiter(self, buf) -> None:
    for _ in range(100):
      if buf._waiters:  # pylint: disable=protected-access
        break
      await asyncio.sleep(0)
    self.assertLen(buf._waiters, 1)  # pylint: disable=protected-access

  def test_drain_closes_admission_waits_inflight_flushes_and_allows_stop(self):
    async def _run():
      worker, mock_store = self._make_drain_worker()
      gate, started = asyncio.Event(), asyncio.Event()

      async def _inflight():
        started.set()
        await gate.wait()

      self._track_synthetic_task(worker, "traj-0", _inflight())
      await started.wait()

      # timeout_s=None waits indefinitely until the active episode finishes.
      drain_task = asyncio.create_task(worker.drain())
      await asyncio.sleep(0.01)
      self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
      self.assertFalse(drain_task.done())

      with self.assertRaisesRegex(
          traffic_controller.WorkerDrainingError, "rollout worker is draining"
      ):
        await worker.generate(
            datatypes.RolloutRequest(
                request_id="req-new", prompt="hi", prompt_id="p-new"
            )
        )

      gate.set()
      resp = await asyncio.wait_for(drain_task, timeout=2.0)
      self.assertTrue(resp.metadata["drained"])
      self.assertEqual(resp.metadata["remaining"], 0)
      self.assertEqual(
          resp.metadata["state"], datatypes.WorkerState.DRAINING.value
      )
      mock_store.flush.assert_called_once()

      # Idempotent when already DRAINING; stop() succeeds afterwards.
      self.assertTrue((await worker.drain(timeout_s=0.0)).metadata["drained"])
      self.assertTrue(worker.stop().metadata["stopped"])
      self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)

    asyncio.run(_run())

  def test_drain_timeout_and_invalid_timeout_or_state(self):
    async def _run():
      worker = _worker()
      with self.assertRaisesRegex(
          RuntimeError, "Invalid transition from PENDING to DRAINING"
      ):
        await worker.drain()
      self.assertEqual(worker.state, datatypes.WorkerState.PENDING)

      mock_store = mock.MagicMock()
      worker._trajectory_store = mock_store  # pylint: disable=protected-access
      worker.initialize()
      for bad_timeout in (-1.0, float("nan"), float("inf"), True):
        with self.assertRaisesRegex(ValueError, "timeout_s"):
          await worker.drain(timeout_s=bad_timeout)  # pyrefly: ignore[bad-argument-type]

      gate = asyncio.Event()
      task = self._track_synthetic_task(worker, "stuck", gate.wait())
      try:
        resp = await worker.drain(timeout_s=0.02)
        self.assertFalse(resp.metadata["drained"])
        self.assertEqual(resp.metadata["remaining"], 1)
        mock_store.flush.assert_not_called()

        # Late pre/weight_sync reject with WorkerDrainingError without leaving
        # DRAINING (even if _pre_already_handled would return True).
        with mock.patch.object(
            worker,
            "_pre_already_handled",
            new=mock.AsyncMock(return_value=True),
        ) as mock_check:
          for op in (worker.pre_weight_sync, worker.weight_sync):
            with self.assertRaises(traffic_controller.WorkerDrainingError):
              await op(datatypes.WeightSyncRequest())
            self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
          mock_check.assert_not_called()
        for op in (worker.post_weight_sync, worker.abort_weight_sync):
          await op(datatypes.WeightSyncRequest())
          self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
        self.assertFalse(
            (await worker.drain(timeout_s=0.0)).metadata["drained"]
        )
      finally:
        gate.set()
        await task
        worker.stop()

      with self.assertRaisesRegex(
          RuntimeError, "Invalid transition from STOPPED to DRAINING"
      ):
        await worker.drain()
      # Drained-then-stopped still raises WorkerDrainingError so late RPCs
      # during shutdown stay graceful.
      for op in (worker.pre_weight_sync, worker.weight_sync):
        with self.assertRaises(traffic_controller.WorkerDrainingError):
          await op(datatypes.WeightSyncRequest())
        self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)

    asyncio.run(_run())

  def test_stop_before_first_generate_rejects_late_generate(self):
    async def _run():
      worker = _worker()
      self.assertEqual(worker.state, datatypes.WorkerState.PENDING)
      worker.stop()
      self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)
      with self.assertRaisesRegex(
          traffic_controller.AdmissionClosedError, "rollout worker is stopped"
      ) as ctx:
        await worker.generate(
            datatypes.RolloutRequest(
                request_id="req-late", prompt="hi", prompt_id="p-late"
            )
        )
      self.assertNotIsInstance(
          ctx.exception, traffic_controller.WorkerDrainingError
      )
      for op in (worker.pre_weight_sync, worker.weight_sync):
        with self.assertRaises(traffic_controller.AdmissionClosedError) as ctx:
          await op(datatypes.WeightSyncRequest())
        self.assertNotIsInstance(
            ctx.exception, traffic_controller.WorkerDrainingError
        )
      self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)

      # A worker left in ERROR after failed initialization also rejects
      # generate() instead of bypassing admission.
      err_worker = _worker()
      err_worker.state = datatypes.WorkerState.INITIALIZING
      err_worker.state = datatypes.WorkerState.ERROR
      with self.assertRaisesRegex(
          traffic_controller.AdmissionClosedError, r"not ready \(state=ERROR\)"
      ) as ctx:
        await err_worker.generate(
            datatypes.RolloutRequest(
                request_id="req-err", prompt="hi", prompt_id="p-err"
            )
        )
      self.assertNotIsInstance(
          ctx.exception, traffic_controller.WorkerDrainingError
      )

    asyncio.run(_run())

  def test_cross_thread_stop_wakes_syncing_generate_and_cancels_active_task(
      self,
  ):
    async def _run():
      worker, _ = self._make_drain_worker()
      await worker.pre_weight_sync(datatypes.WeightSyncRequest())
      active_task = self._track_synthetic_task(
          worker, "active-0", asyncio.Event().wait()
      )
      gen_task = asyncio.create_task(
          worker.generate(
              datatypes.RolloutRequest(
                  request_id="req-sync-wait", prompt="hi", prompt_id="p-wait"
              )
          )
      )
      await asyncio.sleep(0.01)
      self.assertFalse(gen_task.done())
      self.assertFalse(active_task.done())

      stop_errors: list[BaseException] = []

      def _stop_off_loop():
        try:
          worker.stop()
        except BaseException as exc:  # pylint: disable=broad-except
          stop_errors.append(exc)

      stopper = threading.Thread(target=_stop_off_loop, daemon=True)
      stopper.start()
      try:
        with self.assertRaisesRegex(
            traffic_controller.AdmissionClosedError, "rollout worker is stopped"
        ) as ctx:
          await asyncio.wait_for(gen_task, timeout=2.0)
        self.assertNotIsInstance(
            ctx.exception, traffic_controller.WorkerDrainingError
        )
        with self.assertRaises(asyncio.CancelledError):
          await asyncio.wait_for(active_task, timeout=2.0)
      finally:
        stopper.join(timeout=2.0)
      self.assertFalse(stopper.is_alive())
      self.assertEmpty(stop_errors)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("post_weight_sync", "post"),
      ("abort_weight_sync", "abort"),
  )
  def test_out_of_order_weight_sync_followed_by_drain_exits_cleanly(
      self, exit_op: str
  ):
    async def _run():
      worker, mock_store = self._make_drain_worker()
      req = datatypes.WeightSyncRequest(policy_version=1)
      # Out-of-order weight_sync() without prior pre_weight_sync() must still
      # transition the single TrafficController owner to SYNCING.
      await worker.weight_sync(req)
      self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)
      self.assertFalse((await worker.drain(timeout_s=0.0)).metadata["drained"])
      self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)

      drain_task = asyncio.create_task(worker.drain(timeout_s=5.0))
      await asyncio.sleep(0)
      self.assertFalse(drain_task.done())
      await (
          worker.post_weight_sync(req)
          if exit_op == "post"
          else worker.abort_weight_sync(req)
      )
      resp = await asyncio.wait_for(drain_task, timeout=2.0)
      self.assertTrue(resp.metadata["drained"])
      self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
      mock_store.flush.assert_called_once()
      worker.stop()

    asyncio.run(_run())

  def test_drain_wakes_and_rejects_generate_waiting_in_reserve(self):
    async def _run():
      worker = self._make_moe_worker()
      worker.initialize()
      buf = worker._staging_buffer  # pylint: disable=protected-access
      r_staged = await buf.reserve(16)
      ref = buf.commit(r_staged, np.ones(16, dtype=np.uint8), traj_id="done-0")
      held = await buf.reserve(buf.max_bytes - 16)
      self.assertTrue(held.attach_to_task())
      try:
        gen_task = asyncio.create_task(
            worker.generate(
                datatypes.RolloutRequest(
                    request_id="req-wait",
                    prompt="hi",
                    prompt_id="p-wait",
                    max_response_length=16,
                    stage_routed_experts=True,
                )
            )
        )
        await self._wait_for_staging_waiter(buf)
        await worker.drain(timeout_s=0.0)
        with self.assertRaisesRegex(
            traffic_controller.WorkerDrainingError,
            "rollout worker is draining",
        ):
          await asyncio.wait_for(gen_task, timeout=1.0)
        self.assertEmpty(buf._waiters)  # pylint: disable=protected-access
        self.assertFalse(held.is_revoked)
        self.assertEqual(buf.reserved_bytes, held.nbytes)
        self.assertIn(ref.ref_id, buf.fetch_staged([ref.ref_id]))
      finally:
        held.cancel()
        self.assertEqual(buf.reserved_bytes, 0)
        worker.stop()

    asyncio.run(_run())

  def test_pre_weight_sync_rejects_if_drain_starts_mid_check(self):
    async def _run():
      worker, _ = self._make_drain_worker()
      entered, release = asyncio.Event(), asyncio.Event()

      async def _slow_check(sync_request):
        del sync_request
        entered.set()
        await release.wait()
        return False

      with mock.patch.object(
          worker, "_pre_already_handled", side_effect=_slow_check
      ):
        pre_task = asyncio.create_task(
            worker.pre_weight_sync(datatypes.WeightSyncRequest())
        )
        await entered.wait()
        await worker.drain(timeout_s=0.0)
        release.set()
        with self.assertRaisesRegex(
            traffic_controller.WorkerDrainingError,
            "Invalid transition from DRAINING to SYNCING",
        ):
          await pre_task
      self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
      await worker.abort_weight_sync(datatypes.WeightSyncRequest())
      self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
      worker.stop()

    asyncio.run(_run())

  def test_pre_weight_sync_survives_drain_latch_after_entering_syncing(self):
    async def _run():
      worker, _ = self._make_drain_worker()
      req = datatypes.WeightSyncRequest(
          policy_version=1, extra_config={"req_id": "r1", "uuid": 1}
      )
      orig_record = worker._record_round  # pylint: disable=protected-access

      def _latch_drain_after_sync_entry(sync_request, phase):
        orig_record(sync_request, phase)
        if phase == "idle":
          # Simulate concurrent drain latching between worker transition to
          # SYNCING and manager.pre_weight_sync().
          self.assertFalse(worker._traffic.request_drain())  # pylint: disable=protected-access

      with mock.patch.object(
          worker, "_record_round", side_effect=_latch_drain_after_sync_entry
      ):
        await worker.pre_weight_sync(req)
      self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)
      await worker.weight_sync(req)
      await worker.post_weight_sync(req)
      self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
      worker.stop()

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("during_ready_with_task", False),
      ("during_syncing", True),
  )
  def test_concurrent_stop_wakes_drain_without_flushing(
      self, while_syncing: bool
  ):
    async def _run():
      worker, mock_store = self._make_drain_worker()
      if while_syncing:
        await worker.pre_weight_sync(datatypes.WeightSyncRequest())
      else:
        self._track_synthetic_task(worker, "t0", asyncio.Event().wait())
      drain_task = asyncio.create_task(worker.drain(timeout_s=5.0))
      await asyncio.sleep(0.01)
      self.assertFalse(drain_task.done())
      worker.stop()
      resp = await asyncio.wait_for(drain_task, timeout=2.0)
      self.assertFalse(resp.metadata["drained"])
      self.assertEqual(resp.metadata["remaining"], 0)
      self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)
      self.assertEqual(
          worker.manager._traffic.state, datatypes.WorkerState.STOPPED  # pylint: disable=protected-access
      )
      mock_store.flush.assert_not_called()

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("post_weight_sync", "post"),
      ("abort_weight_sync", "abort"),
  )
  def test_drain_during_syncing_exits_atomically_and_drains_episodes(
      self, exit_op: str
  ):
    async def _run():
      worker, mock_store = self._make_drain_worker()
      worker.manager._drain_timeout_s = 0.01  # pylint: disable=protected-access
      req = datatypes.WeightSyncRequest(
          policy_version=1, extra_config={"req_id": "r1", "uuid": 1}
      )
      await worker.pre_weight_sync(req)
      self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)

      ep_gate = asyncio.Event()
      self._track_synthetic_task(worker, "ep-0", ep_gate.wait())
      try:
        # Short/zero timeouts mid-SYNCING return drained=False, skip flush, and
        # keep drain latched while remaining in SYNCING.
        for timeout_s in (0.0, 0.01):
          resp = await worker.drain(timeout_s=timeout_s)
          self.assertFalse(resp.metadata["drained"])
          self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)
        mock_store.flush.assert_not_called()

        # Concurrent idempotent drain() calls wait for sync exit + ep-0.
        drains = [
            asyncio.create_task(worker.drain(timeout_s=5.0)) for _ in range(2)
        ]
        await asyncio.sleep(0.01)
        self.assertTrue(all(not d.done() for d in drains))

        with self.assertRaisesRegex(
            traffic_controller.WorkerDrainingError, "draining"
        ):
          await worker.generate(
              datatypes.RolloutRequest(
                  request_id="req-sync", prompt="hi", prompt_id="p-sync"
              )
          )
        for mismatched_req in (
            datatypes.WeightSyncRequest(
                policy_version=2, extra_config={"req_id": "r2", "uuid": 2}
            ),
            datatypes.WeightSyncRequest(
                policy_version=2, extra_config={"req_id": "r1", "uuid": 2}
            ),
            datatypes.WeightSyncRequest(),
        ):
          with self.assertRaisesRegex(
              traffic_controller.WorkerDrainingError,
              r"SYNCING \(drain requested\)",
          ):
            await worker.pre_weight_sync(mismatched_req)
        status = await worker.get_weight_sync_status()
        self.assertEqual(
            (status["req_id"], status["uuid"], status["phase"]),
            ("r1", 1, "prepared"),
        )
        # Same-round pre_weight_sync retry after drain latch is allowed (avoids
        # stranding the worker in SYNCING on transient RPC retry).
        await worker.pre_weight_sync(req)
        self.assertEqual(worker.state, datatypes.WorkerState.SYNCING)
        await worker.weight_sync(req)
        await (
            worker.post_weight_sync(req)
            if exit_op == "post"
            else worker.abort_weight_sync(req)
        )

        # Atomically SYNCING -> DRAINING (never READY); still waiting on ep-0.
        self.assertEqual(worker.state, datatypes.WorkerState.DRAINING)
        with self.assertRaises(traffic_controller.WorkerDrainingError):
          await worker.pre_weight_sync(datatypes.WeightSyncRequest())
        await asyncio.sleep(0.01)
        self.assertTrue(all(not d.done() for d in drains))

        ep_gate.set()
        resp1, resp2 = await asyncio.wait_for(
            asyncio.gather(*drains), timeout=2.0
        )
        self.assertTrue(resp1.metadata["drained"] and resp2.metadata["drained"])
        self.assertEqual(resp1.metadata["remaining"], 0)
        self.assertEqual(
            resp1.metadata["state"], datatypes.WorkerState.DRAINING.value
        )
        self.assertGreaterEqual(mock_store.flush.call_count, 1)
      finally:
        ep_gate.set()
        worker.stop()

    asyncio.run(_run())

  def test_drain_fails_over_queued_reserve_via_task_session(self):
    async def _run():
      draining = self._make_moe_worker(max_prompt_length=128)
      survivor = self._make_moe_worker(max_prompt_length=128)
      draining.initialize()
      survivor.initialize()
      buf = draining._staging_buffer  # pylint: disable=protected-access
      held = await buf.reserve(buf.max_bytes)
      h_drain = remote_execution.InProcessActorHandle(
          remote_execution.InProcessRemoteExecutionServer(draining)
      )
      h_surv = remote_execution.InProcessActorHandle(
          remote_execution.InProcessRemoteExecutionServer(survivor)
      )
      routable, retained = [h_drain], [h_drain, h_surv]
      unreachable: list[remote_execution.ActorHandle] = []
      marked_draining: list[remote_execution.ActorHandle] = []

      def _on_draining(actor: remote_execution.ActorHandle) -> None:
        marked_draining.append(actor)
        if actor in routable:
          routable.remove(actor)
        if h_surv not in routable:
          routable.append(h_surv)

      try:
        async with task_session.TaskSession(
            lambda: list(routable),
            retained_actors=lambda: list(retained),
            on_actor_draining=_on_draining,
            fault_tolerance_config=(
                task_session.TaskSessionFaultToleranceConfig(
                    max_task_retries=1,
                    on_worker_unreachable=lambda a, _: unreachable.append(a),
                )
            ),
        ) as session:
          req = datatypes.RolloutRequest(
              request_id="req-failover",
              prompt="hi",
              prompt_id="p-failover",
              max_response_length=16,
              stage_routed_experts=True,
          )
          await session.submit("req-failover", "generate", [req])
          for _ in range(200):
            if buf._waiters:  # pylint: disable=protected-access
              break
            await asyncio.sleep(0.005)
          self.assertLen(buf._waiters, 1)  # pylint: disable=protected-access
          # Worker-first drain without prior control-plane mark.
          await draining.drain(timeout_s=0.0)
          outcomes = [item async for item in session.as_completed()]
          self.assertLen(outcomes, 1)
          self.assertIsNone(outcomes[0][1])
          self.assertEqual(outcomes[0][0][0].status, "COMPLETED")
          self.assertEqual(marked_draining, [h_drain])
          self.assertEmpty(unreachable)
          self.assertEqual(session.task_retries_total, 1)
      finally:
        held.cancel()
        draining.stop()
        survivor.stop()

    asyncio.run(asyncio.wait_for(_run(), timeout=10.0))


if __name__ == "__main__":
  absltest.main()
