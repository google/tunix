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

import asyncio
import builtins
from collections.abc import Sequence
import dataclasses
import itertools
import threading
import types
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import metrax.logging as metrax_logging
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl import rl_program
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry
from tunix.rl.common import train_common as rl_common
from tunix.rl.inference import inference_worker as rl_inference_worker
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import distributed_rl_engine
from tunix.rl.infra.orchestrator import otel_events
from tunix.rl.infra.orchestrator import payload_builder
from tunix.rl.infra.orchestrator import relay_coordinator
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl.infra.orchestrator import step_telemetry
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import inference_worker as exp_inference_worker
from tunix.rl.infra.worker import remote_execution
from tunix.sft import metrics_logger as metrics_logger_lib
from tunix.sft import utils as sft_utils
from tunix.tests import test_common
from tunix.tests.rl import otel_testing
from tunix.tests.rl import worker_registry_testing
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


def _padding_stats(
    row_valid_tokens: Sequence[int] = (3, 1),
    row_capacity: int = 4,
) -> batch_assembly.PaddingStats:
  """Returns a valid `PaddingStats` for hand-built `AssembledBatch` fakes."""
  valid = np.asarray(row_valid_tokens, dtype=np.int64)
  return batch_assembly.PaddingStats(
      row_valid_tokens=valid,
      row_num_sequences=(valid > 0).astype(np.int64),
      row_capacity=row_capacity,
  )


class _MockWorkerHandle(mock.MagicMock):
  """Mock remote worker handle (used for rollout and trainer workers).

  Simulates remote ActorHandle execution:
  - Rollout responses: `responses` is a FIFO queue of batches
    (`list[list[RolloutResponse]]`). `poll_responses()` pops and returns the
    next batch inside an `ExecutionResponse`. When `responses` is empty (all
    queued rollouts consumed), it returns `None` to emulate an idle long-polling
    worker awaiting new dispatch requests.
  - Trainer execution: `fwd_bwd`, `update`, and `get_metrics` are handled via
    `asubmit()`.
  """

  def __init__(self, role: str = "rollout", *args: Any, **kwargs: Any):
    super().__init__(spec=remote_execution.ActorHandle, *args, **kwargs)
    self.role = role
    self.responses: list[list[datatypes.RolloutResponse]] = []
    self.metrics_buffer: datatypes.MetricsBuffer | None = None
    self.train_step_count: int = 0
    self.dispatched_requests: list[Any] = []
    self._pending_request_ids: list[str] = []

  async def dispatch_task(
      self,
      request_id: str | None = None,
      method_name: str | None = None,
      *args: Any,
      **kwargs: Any,
  ) -> str:
    self.dispatched_requests.append((request_id, method_name, args, kwargs))
    if request_id is not None:
      self._pending_request_ids.append(request_id)
    if method_name == "generate":
      reqs = kwargs.get("requests", [])
      if reqs:
        resps = [
            _create_rollout_response(
                request_id=req.request_id,
                prompt_id=req.prompt_id,
                group_index=req.group_index,
                policy_version=req.target_policy_version,
                reward=1.0 + float(req.group_index or 0),
            )
            for req in reqs
        ]
        self.responses.append(resps)
    return request_id or "task_ack"

  async def poll_responses(
      self, timeout_s: float = remote_execution.LONG_POLL_TIMEOUT_S
  ) -> Any:
    """Pops queued rollout responses, or returns None if no responses are ready."""
    del timeout_s
    if self.responses and self._pending_request_ids:
      items = self.responses.pop(0)
      req_id = self._pending_request_ids.pop(0)
      return remote_execution.ExecutionResponse(request_id=req_id, result=items)
    await asyncio.sleep(0.01)
    return None

  async def asubmit(
      self, method_name: str | None = None, *args: Any, **kwargs: Any
  ) -> Any:
    if method_name == "fwd_bwd":
      return datatypes.Response(request_id="step", metadata={"loss": 0.5})
    elif method_name == "update":
      self.train_step_count += 1
      return self.train_step_count, self.metrics_buffer
    elif method_name == "get_metrics":
      return self.metrics_buffer
    elif method_name == "get_target_metadata":
      return datatypes.WeightSyncTargetMetadata()
    elif method_name == "generate":
      if self.responses:
        return self.responses.pop(0)
      return []
    return None


def _create_rollout_response(
    request_id: str,
    prompt_id: str,
    group_index: int = 0,
    policy_version: int = 0,
    reward: float = 1.0,
) -> datatypes.RolloutResponse:
  traj_item = datatypes.TrajectoryItem(
      prompt_id=prompt_id,
      group_index=group_index,
      start_step=0,
      traj={
          "policy_versions": [policy_version],
          "trajectory_reward": reward,
          "status": datatypes.TrajectoryStatus.SUCCEEDED,
          "conversation_text": [
              {"role": "user", "content": "question"},
              {"role": "assistant", "content": "answer"},
          ],
      },
      prompt_tokens=np.array([1, 2], dtype=np.int32),
      completion_tokens=np.array([3, 4], dtype=np.int32),
      action_mask=np.array([1, 1], dtype=np.float32),
      metadata={"prompt_id": prompt_id, "group_index": group_index},
  )
  return datatypes.RolloutResponse(
      request_id=request_id,
      status="COMPLETED",
      payload=traj_item,
      metadata={},
  )


def _make_trajectory_group(
    prompt_id: str = "prompt_0",
    num_generations: int = 2,
    reward: float = 1.0,
    policy_version: int = 0,
) -> list[datatypes.TrajectoryItem]:
  return [
      distributed_rl_engine._response_to_trajectory_item(
          _create_rollout_response(
              f"req_{prompt_id}_{idx}",
              prompt_id,
              group_index=idx,
              policy_version=policy_version,
              reward=reward,
          )
      )
      for idx in range(num_generations)
  ]


def _set_mock_poll_batches(
    mock_engine: mock.MagicMock,
    *batches: Sequence[datatypes.TrajectoryItem],
) -> None:
  call_idx = 0
  batch_list = list(batches)

  async def _mock_poll(timeout_s=0.1):
    del timeout_s
    nonlocal call_idx
    if call_idx < len(batch_list):
      res = list(batch_list[call_idx])
      call_idx += 1
      return res
    await asyncio.sleep(0.01)
    return []

  mock_engine.poll_rollouts.side_effect = _mock_poll


def _rollout_lineage(
    dispatch_s: float, finish_s: float, worker_id: str = "rollout-0"
) -> lineage.LineageContext:
  """Lineage as a rollout carries it back: dispatched, then finished."""
  return lineage.LineageContext(
      tracking_id="traj",
      events=[
          lineage.LineageEvent(
              component="engine.dispatch",
              operation="rollout",
              timestamp_s=dispatch_s,
          ),
          lineage.LineageEvent(
              component="worker.rollout",
              operation="generate",
              timestamp_s=finish_s,
              attributes={"worker_id": worker_id},
          ),
      ],
  )


def _scored_traj(reward: float = 1.0) -> dict[str, Any]:
  """A trajectory dict as `critique_stage` hands it to the train stage."""
  return {
      "trajectory_reward": reward,
      "status": datatypes.TrajectoryStatus.SUCCEEDED,
      # `critique_stage` preserves the rollout's sampled versions on the
      # trajectory it hands over; valid items always have `policy_versions`.
      "policy_versions": [0],
  }


def _make_engine(
    *,
    rollout_workers=(),
    trainer_workers=None,
    inference_workers=None,
    weight_sync_coordinator=None,
) -> distributed_rl_engine.DistributedRLEngine:
  registry = worker_registry.WorkerRegistry()
  for idx, handle in enumerate(rollout_workers):
    registry.register_handle(f"rollout-{idx}", [datatypes.Role.ROLLOUT], handle)
  for role, handle in (trainer_workers or {}).items():
    registry.register_handle(f"trainer-{role}", [role], handle)
  for role, handle in (inference_workers or {}).items():
    registry.register_handle(f"inference-{role}", [role], handle)
  for wid in registry.worker_ids():
    worker_registry_testing.set_status(
        registry, wid, worker_registry.AdmissionStatus.ACTIVE
    )
  return distributed_rl_engine.DistributedRLEngine(
      registry=registry,
      weight_sync_coordinator=weight_sync_coordinator,
  )


def _dispatched_prompts(mock_engine: Any) -> list[Any]:
  return list(
      itertools.chain.from_iterable(
          call.args[0] for call in mock_engine.dispatch_rollouts.call_args_list
      )
  )


class RLProgramTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_engine = mock.MagicMock(
        spec=distributed_rl_engine.DistributedRLEngine
    )
    self.mock_engine.dispatch_rollouts = mock.AsyncMock()
    self.mock_engine.train_step = mock.AsyncMock(return_value="step_done")
    self.mock_engine.save_checkpoint = mock.AsyncMock(
        return_value={"checkpoint_saved": True}
    )
    self.mock_engine.restore_checkpoint = mock.AsyncMock(
        return_value={"step": 0}
    )
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=0)

    async def _mock_poll(*args, **kwargs):
      del args, kwargs
      await asyncio.sleep(0.01)
      return []

    async def _mock_get_metrics(
        role: datatypes.Role = datatypes.Role.ACTOR, **kwargs
    ):
      del kwargs
      if role == datatypes.Role.ROLLOUT:
        return [{
            "staging/used_bytes": 0,
            "staging/reserved_bytes": 0,
            "staging/zombie_evictions_total": 0,
        }]
      return None

    self.mock_engine.prepare_rollout_policy = mock.AsyncMock(return_value=0)
    self.mock_engine.sync_weights = mock.AsyncMock(return_value=1)
    self.mock_engine.get_metrics = mock.AsyncMock(side_effect=_mock_get_metrics)
    self.mock_engine.poll_rollouts = mock.AsyncMock(side_effect=_mock_poll)
    self.mock_engine.routed_experts_spec = mock.MagicMock(
        return_value=batch_assembly.RoutedExpertsSpec(
            num_layers=2, top_k=2, encoding="uint8"
        )
    )
    self.mock_engine.configure_staging_liveness = mock.MagicMock()
    self.mock_engine.fetch_routed_experts = mock.AsyncMock(
        return_value=rl_engine_interface.RoutedExpertsFetchResult(
            fetched={}, failed_refs=frozenset()
        )
    )
    self.mock_engine.release_routed_experts = mock.AsyncMock(return_value=None)
    self.mock_engine.clear_all_staged_routed_experts = mock.AsyncMock(
        return_value=None
    )
    self.algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        beta=0.0,
        use_rollout_logps=True,
    )
    self.batch_config = batch_assembly.BatchConfig(
        mini_batch_size=1,
        train_micro_batch_size=1,
        max_seq_tokens_per_device=16,
        max_response_length=1024,
    )

    mock_payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([1, 2], dtype=np.int32),
        prompt_mask=np.array([1, 1], dtype=np.float32),
        completion_ids=np.array([3, 4], dtype=np.int32),
        completion_mask=np.array([1, 1], dtype=np.float32),
        advantages=np.array([1.0, 1.0], dtype=np.float32),
    )
    self._orig_create_trainer_payloads = payload_builder.create_trainer_payloads
    self.mock_create_trainer_payloads = self.enterContext(
        mock.patch.object(
            payload_builder,
            "create_trainer_payloads",
            return_value=[mock_payload, mock_payload],
        )
    )
    self.assembler = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        num_generations=2,
        mini_batch_size=1,
        max_packed_len=16,
    )

  def tearDown(self):
    super().tearDown()
    try:
      import jax._src.monitoring as jax_monitoring  # pyrefly: ignore[import-error]

      jax_monitoring._scalar_listeners.clear()
    except Exception:
      pass

  def _create_program(
      self,
      dataset: Any = ("prompt_0",),
      max_steps: int | None = 1,
      reward_fns: Any = None,
      assembler: Any = None,
      batch_config: batch_assembly.BatchConfig | None = None,
      rollout_temperature: float = 0.9,
      rollout_returns_routed_experts: bool = False,
      **kwargs: Any,
  ) -> rl_program.StandardRLProgram:
    effective_batch_config = (
        batch_config if batch_config is not None else self.batch_config
    )
    if assembler is None:
      self.assembler.num_generations = self.algo_config.num_generations
      self.assembler.mini_batch_size = effective_batch_config.mini_batch_size
    # `StandardRLProgram` sets `algo_config.temperature` from
    # `rollout_temperature`.
    self.algo_config.temperature = None
    program = rl_program.StandardRLProgram(
        dataset=dataset,
        max_steps=max_steps,
        algo_config=self.algo_config,
        rollout_temperature=rollout_temperature,
        rollout_returns_routed_experts=rollout_returns_routed_experts,
        reward_fns=(
            reward_fns
            if reward_fns is not None
            else [lambda prompts, completions, **_: [1.0] * len(prompts)]
        ),
        assembler=assembler if assembler is not None else self.assembler,
        batch_config=effective_batch_config,
        **kwargs,
    )
    # Hold the dispatch window open. Most tests run `rollout_dispatch_stage`
    # with no trainer to advance `_next_batch`, so the real gate would park the
    # dispatcher `max_staleness` batches in and never let it reach the end of
    # the dataset. Mocking `admit` also bypasses resume `prompt_id` filtering;
    # the window and resume tests build `StandardRLProgram` directly.
    program.dispatch_window.admit = mock.create_autospec(
        program.dispatch_window.admit, return_value=True
    )
    return program

  def test_dataset_exhausted_before_max_steps(self):
    async def _run():
      _set_mock_poll_batches(
          self.mock_engine,
          _make_trajectory_group(prompt_id="p0", num_generations=2),
          [],
      )

      p = self._create_program(
          dataset=(
              "p0",
          ),  # Just 1 prompt. Dispatches 2 rollouts since num_generations=2.
          max_steps=10,
      )

      # Since group size is 2, it dispatches 2 rollouts.
      # These 2 rollouts will form 1 group.
      # Train stage needs 1 minibatches = 1 group per step.
      # Step 0 will process 1 group.
      # Step 1 will ask for a group, but dataset is exhausted and dispatch loop finished!
      # It should cleanly break and exit run_async!

      await p.run_async(engine=self.mock_engine)
      self.assertEqual(p.step, 1)

    asyncio.run(_run())

  def test_initialization(self):
    program = rl_program.StandardRLProgram(
        dataset=["prompt_1"],
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=self.assembler,
        batch_config=self.batch_config,
    )
    self.assertEqual(program.step, 0)
    self.assertEqual(program.num_generations, 2)
    self.assertEqual(program.mini_batch_size, 1)
    self.assertEqual(program.full_batch_size, 1)
    self.assertIsNotNone(program.raw_q)
    self.assertIsNotNone(program.scored_q)

  def test_default_assembler_inherits_batch_config_train_micro_batch_size(self):
    self.batch_config.train_micro_batch_size = 2
    program = rl_program.StandardRLProgram(
        dataset=["prompt_1"],
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
    )
    self.assertIsInstance(
        program.assembler, batch_assembly.SequencePackedBatchAssembler
    )
    self.assertEqual(program.assembler.batch_size, 2)

  def test_program_inherits_num_generations_and_mini_batch_size_from_configs(
      self,
  ):
    self.algo_config.num_generations = 5
    self.batch_config.mini_batch_size = 3
    self.algo_config.reward_mode = "env"
    program = rl_program.StandardRLProgram(
        dataset=["prompt_1"],
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
    )
    self.assertEqual(program.num_generations, 5)
    self.assertEqual(program.mini_batch_size, 3)

  def test_unexpected_num_generations_argument_raises_type_error(self):
    with self.assertRaises(TypeError):
      rl_program.StandardRLProgram(  # pyrefly: ignore[unexpected-keyword-arg]
          dataset=["prompt_1"],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          num_generations=4,
      )

  def test_unexpected_mini_batch_size_argument_raises_type_error(self):
    with self.assertRaises(TypeError):
      rl_program.StandardRLProgram(  # pyrefly: ignore[unexpected-keyword-arg]
          dataset=["prompt_1"],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          mini_batch_size=3,
      )

  def test_run_async_four_stages_with_long_polling(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])

      begin_steps = []
      end_steps = []

      def on_begin(step):
        begin_steps.append(step)

      def on_end(step, result):
        end_steps.append((step, result))

      program = self._create_program(
          dataset=["prompt_data_0"],
          max_steps=1,
          on_step_begin=on_begin,
          on_step_end=on_end,
      )

      await program.run_async(self.mock_engine)

      self.assertEqual(program.step, 1)
      self.assertEqual(begin_steps, [0])
      self.assertEqual(end_steps, [(0, "step_done")])
      self.mock_engine.prepare_rollout_policy.assert_called_once_with(
          role=datatypes.Role.ACTOR,
          sync_weights=True,
          policy_version=0,
          min_policy_version=0,
      )
      self.mock_engine.dispatch_rollouts.assert_called_once_with(
          [{
              "prompt": "prompt_data_0",
              "prompt_id": "prompt_0",
              "max_response_length": 1024,
              "metadata": {
                  "prompt_idx": 0,
                  "batch_idx": 0,
                  "intra_batch_idx": 0,
              },
          }],
          num_generations=2,
          policy_version=0,
      )
      self.mock_engine.train_step.assert_called_once()
      self.mock_engine.save_checkpoint.assert_called_once_with(
          role=datatypes.Role.ACTOR,
          metadata={
              "step": 1,
              "global_step": 1,
              "policy_version": 1,
              "num_rollouts": 2,
              "num_microbatches": 1,
          },
      )
      self.mock_engine.sync_weights.assert_called_once_with(
          role=datatypes.Role.ACTOR,
          min_retained_policy_version=None,
          min_policy_version=1,
          source_prepared=mock.ANY,
      )
      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.num_rollouts, 2)
      self.assertEqual(program.last_step_result.num_microbatches, 1)
      self.assertEqual(program.last_step_result.reward_mean, 1.0)
      self.assertEqual(program.last_step_result.policy_version, 1)
      self.assertEqual(program.last_step_result.train_result, "step_done")

    asyncio.run(_run())

  def test_step_can_skip_weight_sync(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program(sync_weights=False)

      await program.run_async(self.mock_engine)

      self.assertEqual(program.step, 1)
      self.mock_engine.save_checkpoint.assert_called_once()
      self.mock_engine.prepare_rollout_policy.assert_not_called()
      self.mock_engine.sync_weights.assert_not_called()
      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.policy_version, 0)

    asyncio.run(_run())

  def test_policy_version_incremented_after_weight_sync(self):
    async def _run():
      self.mock_engine.sync_weights = mock.AsyncMock(return_value=None)
      pending_batches: list[list[datatypes.TrajectoryItem]] = []
      dispatched_versions: list[int] = []

      async def _mock_dispatch(prompts, *, policy_version: int = 0, **kwargs):
        del kwargs
        for prompt_dict in prompts:
          dispatched_versions.append(policy_version)
          prompt_id = prompt_dict["prompt_id"]
          pending_batches.append(
              _make_trajectory_group(prompt_id, policy_version=policy_version)
          )

      async def _mock_poll(timeout_s=0.1):
        del timeout_s
        if pending_batches:
          return pending_batches.pop(0)
        await asyncio.sleep(0.005)
        return []

      self.mock_engine.dispatch_rollouts.side_effect = _mock_dispatch
      self.mock_engine.poll_rollouts.side_effect = _mock_poll
      program = rl_program.StandardRLProgram(
          dataset=["prompt_data_0", "prompt_data_1"],
          max_steps=2,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=self.assembler,
          batch_config=self.batch_config,
          sync_weights=True,
          max_staleness=0,
      )

      self.assertEqual(program.policy_version, 0)
      await program.run_async(self.mock_engine)

      self.assertEqual(dispatched_versions, [0, 1])
      self.assertEqual(self.mock_engine.sync_weights.call_count, 2)
      self.assertEqual(program.policy_version, 2)
      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.policy_version, 2)

    asyncio.run(_run())

  def test_policy_version_updated_with_explicit_version_after_weight_sync(self):
    async def _run():
      self.mock_engine.sync_weights = mock.AsyncMock(return_value=5)
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program(sync_weights=True)

      self.assertEqual(program.policy_version, 0)
      await program.run_async(self.mock_engine, num_steps=1)

      self.mock_engine.sync_weights.assert_called_once_with(
          role=datatypes.Role.ACTOR,
          min_retained_policy_version=None,
          min_policy_version=1,
          source_prepared=mock.ANY,
      )
      self.assertEqual(program.policy_version, 5)
      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.policy_version, 5)

    asyncio.run(_run())

  def _serve_dispatched_rollouts(self) -> list[int]:
    """Answers every dispatched prompt with a group at the dispatched version.

    Returns:
      The `batch_idx` of each dispatched prompt, appended as dispatch happens.
    """
    pending_groups: list[list[datatypes.TrajectoryItem]] = []
    dispatched_batches: list[int] = []

    async def _dispatch(prompts, *, policy_version: int = 0, **kwargs):
      del kwargs
      for prompt_item in prompts:
        batch_idx = prompt_item["metadata"]["batch_idx"]
        dispatched_batches.append(batch_idx)
        pending_groups.append([
            dataclasses.replace(
                item, metadata={**item.metadata, "batch_idx": batch_idx}
            )
            for item in _make_trajectory_group(
                prompt_item["prompt_id"], policy_version=policy_version
            )
        ])

    async def _poll(timeout_s=0.1):
      del timeout_s
      if pending_groups:
        return pending_groups.pop(0)
      await asyncio.sleep(0.005)
      return []

    self.mock_engine.dispatch_rollouts.side_effect = _dispatch
    self.mock_engine.poll_rollouts.side_effect = _poll
    return dispatched_batches

  def _assert_trainer_overlaps_in_flight_weight_sync(
      self, group_order: rl_program.GroupOrder
  ) -> None:
    async def _run():
      dispatched_batches = self._serve_dispatched_rollouts()
      sync_may_commit = asyncio.Event()
      events: list[str] = []
      seen_at_second_train: dict[str, Any] = {}
      committed_versions = iter((1, 2))
      checkpoint_versions: list[int] = []
      step_result_versions: list[int] = []

      async def _sync(*, role, source_prepared, **_):
        del role
        events.append("sync_staged")
        source_prepared.set()
        await sync_may_commit.wait()
        events.append("sync_committed")
        return next(committed_versions)

      async def _train(*args, **kwargs):
        del args, kwargs
        events.append("train")
        if events.count("train") == 2:
          seen_at_second_train["dispatched"] = list(dispatched_batches)
          seen_at_second_train["rollout_version"] = program.policy_version
          seen_at_second_train["trainer_version"] = (
              program.trainer_policy_version
          )
        return "step_done"

      async def _save_checkpoint(*, metadata, **_):
        checkpoint_versions.append(metadata["policy_version"])
        # Step 0's round stays open through step 1's checkpoint.
        if len(checkpoint_versions) == 2:
          sync_may_commit.set()
        return {"checkpoint_saved": True}

      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync)
      self.mock_engine.train_step.side_effect = _train
      self.mock_engine.save_checkpoint = mock.AsyncMock(
          side_effect=_save_checkpoint
      )
      program = rl_program.StandardRLProgram(
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          dataset=[f"prompt_data_{i}" for i in range(4)],
          max_steps=2,
          algo_config=self.algo_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=self.assembler,
          batch_config=self.batch_config,
          sync_weights=True,
          max_staleness=1,
          group_order=group_order,
          on_step_end=lambda step, result: step_result_versions.append(
              program.last_step_result.policy_version
          ),
      )

      with mock.patch.object(
          program, "_log_metric", wraps=program._log_metric
      ) as log_metric:
        await asyncio.wait_for(program.run_async(self.mock_engine), timeout=30)
      logged = {
          (call.args[0], call.args[2]): call.args[1]
          for call in log_metric.call_args_list
      }

      # Step 1 trains between step 0's round staging the weights and that
      # round committing.
      self.assertEqual(
          events,
          [
              "train",
              "sync_staged",
              "train",
              "sync_committed",
              "sync_staged",
              "sync_committed",
          ],
      )
      # While that round is open the rollouts still serve version 0, so the
      # dispatcher must not admit batch 2: it would be sampled at version 0
      # and consumed at version 2, past `max_staleness=1`.
      self.assertEqual(
          seen_at_second_train,
          {"dispatched": [0, 1], "rollout_version": 0, "trainer_version": 1},
      )
      self.assertEqual(program.policy_version, 2)
      self.assertEqual(program.trainer_policy_version, 2)
      # Everything a step reports is the trainer's version, although the
      # rollouts still served version 0 until step 1's checkpoint was written.
      self.assertEqual(step_result_versions, [1, 2])
      self.assertEqual(checkpoint_versions, [1, 2])
      self.assertEqual(logged[("orchestrator/policy_version", 0)], 1.0)
      self.assertEqual(logged[("rollout/staleness_mean", 1)], 1.0)

    asyncio.run(_run())

  def test_trainer_overlaps_in_flight_weight_sync_in_completion_order(self):
    self._assert_trainer_overlaps_in_flight_weight_sync(
        rl_program.GroupOrder.TRAJECTORY_COMPLETION
    )

  def test_trainer_overlaps_in_flight_weight_sync_in_prompt_order(self):
    self._assert_trainer_overlaps_in_flight_weight_sync(
        rl_program.GroupOrder.PROMPT_ARRIVAL
    )

  def test_on_policy_step_waits_for_weight_sync_to_commit(self):
    async def _run():
      self._serve_dispatched_rollouts()
      events: list[str] = []
      committed_versions = iter((1, 2))

      async def _sync(*, role, source_prepared, **_):
        del role
        # No early signal is offered: nothing could be trained on before the
        # rollouts serve the new version.
        self.assertIsNone(source_prepared)
        events.append("sync_started")
        await asyncio.sleep(0.05)
        events.append("sync_committed")
        return next(committed_versions)

      async def _train(*args, **kwargs):
        del args, kwargs
        events.append("train")
        return "step_done"

      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync)
      self.mock_engine.train_step.side_effect = _train
      program = rl_program.StandardRLProgram(
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          dataset=["prompt_data_0", "prompt_data_1"],
          max_steps=2,
          algo_config=self.algo_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=self.assembler,
          batch_config=self.batch_config,
          sync_weights=True,
          max_staleness=0,
      )

      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=30)

      self.assertEqual(
          events,
          [
              "train",
              "sync_started",
              "sync_committed",
              "train",
              "sync_started",
              "sync_committed",
          ],
      )
      self.assertEqual(program.last_step_result.policy_version, 2)

    asyncio.run(_run())

  def test_in_flight_weight_sync_failure_ends_the_wait_for_rollouts(self):
    async def _run():
      # Only the first batch ever comes back, so step 1 waits on `scored_q`.
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())

      async def _sync(*, role, source_prepared, **_):
        del role
        source_prepared.set()
        await asyncio.sleep(0.05)
        raise RuntimeError("transfer lost")

      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync)
      program = self._create_program(
          dataset=("prompt_0", "prompt_1"),
          max_steps=2,
          sync_weights=True,
          max_staleness=1,
      )

      with self.assertRaisesRegex(RuntimeError, "transfer lost"):
        await asyncio.wait_for(program.run_async(self.mock_engine), timeout=30)

    asyncio.run(_run())

  def _overlap_program(self, *, max_steps: int) -> rl_program.StandardRLProgram:
    return rl_program.StandardRLProgram(
        rollout_temperature=1.0,
        rollout_returns_routed_experts=False,
        dataset=[f"prompt_data_{i}" for i in range(4)],
        max_steps=max_steps,
        algo_config=self.algo_config,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=self.assembler,
        batch_config=self.batch_config,
        sync_weights=True,
        max_staleness=1,
    )

  def test_in_flight_round_judges_staleness_at_the_trainer_version(self):
    async def _run():
      self.algo_config.reward_mode = "env"
      program = rl_program.StandardRLProgram(
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          algo_config=self.algo_config,
          batch_config=self.batch_config,
          dataset=["p0"],
          reward_fns=[],
          max_staleness=1,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      )
      program.policy_version = 1
      # A round is open: the trainer holds version 2, so a version-0 rollout
      # would be two versions stale by the time it is trained on.
      program._inflight_sync = asyncio.get_running_loop().create_future()
      try:
        for group_index in range(2):
          await program.raw_q.put(
              datatypes.TrajectoryItem(
                  prompt_id="p_stale",
                  group_index=group_index,
                  start_step=0,
                  traj={**_scored_traj(1.0), "policy_versions": [0]},
              )
          )
        self.assertEqual(program.raw_q.ready_groups_count, 0)
        self.assertEqual(program.raw_q.filtered_groups_count, 1)
      finally:
        program._inflight_sync = None
        program.close()

    asyncio.run(_run())

  def test_committed_round_publishes_version_and_wakes_the_dispatcher(self):
    async def _run():
      program = self._overlap_program(max_steps=1)
      committed = asyncio.get_running_loop().create_future()
      committed.set_result(7)
      program._inflight_sync = committed

      with mock.patch.object(program.dispatch_window, "release") as release:
        program._commit_completed_sync(committed)

      self.assertEqual(program.policy_version, 7)
      self.assertEqual(program.trainer_policy_version, 7)
      release.assert_called_once_with()
      program.close()

    asyncio.run(_run())

  def test_round_failing_during_the_next_step_fails_that_step(self):
    async def _run():
      self._serve_dispatched_rollouts()
      second_train_started = asyncio.Event()
      trains = []

      async def _sync(*, role, source_prepared, **_):
        del role
        source_prepared.set()
        await second_train_started.wait()
        raise RuntimeError("transfer lost")

      async def _train(*args, **kwargs):
        del args, kwargs
        trains.append("train")
        if len(trains) == 2:
          second_train_started.set()
        return "step_done"

      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync)
      self.mock_engine.train_step.side_effect = _train
      program = self._overlap_program(max_steps=3)

      with self.assertRaisesRegex(RuntimeError, "transfer lost"):
        await asyncio.wait_for(program.run_async(self.mock_engine), timeout=30)

      # Step 1 had its data, so only its own end could surface the failure;
      # step 2 must not have started on top of a failed round.
      self.assertLen(trains, 2)
      self.assertEqual(self.mock_engine.sync_weights.await_count, 1)

    asyncio.run(_run())

  def test_last_round_failing_after_staging_fails_the_program(self):
    async def _run():
      self._serve_dispatched_rollouts()

      async def _sync(*, role, source_prepared, **_):
        del role
        source_prepared.set()
        await asyncio.sleep(0.05)
        raise RuntimeError("transfer lost")

      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync)
      program = self._overlap_program(max_steps=1)

      # No later step is left to notice: the join after the loop must.
      with self.assertRaisesRegex(RuntimeError, "transfer lost"):
        await asyncio.wait_for(program.run_async(self.mock_engine), timeout=30)

    asyncio.run(_run())

  def test_cancelling_the_program_cancels_the_in_flight_round(self):
    async def _run():
      self._serve_dispatched_rollouts()
      round_open = asyncio.Event()
      round_cancelled = asyncio.Event()

      async def _sync(*, role, source_prepared, **_):
        del role
        source_prepared.set()
        round_open.set()
        try:
          await asyncio.Event().wait()
        except asyncio.CancelledError:
          round_cancelled.set()
          raise

      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync)
      program = self._overlap_program(max_steps=1)
      run_task = asyncio.create_task(program.run_async(self.mock_engine))
      await asyncio.wait_for(round_open.wait(), timeout=30)

      run_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=30)

      # No round outlives the program.
      self.assertTrue(round_cancelled.is_set())
      self.assertIsNone(program._inflight_sync)

    asyncio.run(_run())

  def test_checkpoint_called_before_sync_weights(self):
    async def _run():
      call_order = []

      async def mock_save_checkpoint(*args, **kwargs):
        del args, kwargs
        call_order.append("save_checkpoint")
        return {"checkpoint_saved": True}

      async def mock_sync_weights(*args, **kwargs):
        del args, kwargs
        call_order.append("sync_weights")
        return 1

      self.mock_engine.save_checkpoint.side_effect = mock_save_checkpoint
      self.mock_engine.sync_weights.side_effect = mock_sync_weights

      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program(sync_weights=True)

      await program.run_async(self.mock_engine, num_steps=1)

      self.assertEqual(call_order, ["save_checkpoint", "sync_weights"])

    asyncio.run(_run())

  def test_resume_sets_step_and_policy_version_from_engine(self):
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=3)
    program = self._create_program(dataset=["p0"], max_steps=5)

    async def _run():
      program.engine = self.mock_engine
      await program._resume_from_checkpoint()

    asyncio.run(_run())
    self.mock_engine.resume_from_checkpoint.assert_called_once_with(
        role=datatypes.Role.ACTOR
    )
    self.assertEqual(program.step, 3)
    self.assertEqual(program.policy_version, 3)

  def test_resume_warns_when_sync_weights_disabled(self):
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=2)
    program = self._create_program(
        dataset=["p0"], max_steps=5, sync_weights=False
    )

    async def _run():
      program.engine = self.mock_engine
      await program._resume_from_checkpoint()

    with self.assertLogs(level="WARNING") as logs:
      asyncio.run(_run())
    self.assertEqual(program.step, 2)
    self.assertEqual(program.policy_version, 2)
    self.assertTrue(
        any("base weights" in line for line in logs.output), logs.output
    )

  def _resume_with_engine_metadata(
      self, metadata: dict[str, Any]
  ) -> tuple[
      rl_program.StandardRLProgram, distributed_rl_engine.DistributedRLEngine
  ]:
    actor_handle = mock.MagicMock(spec=remote_execution.ActorHandle)

    async def _asubmit(method, **unused_kwargs):
      self.assertEqual(method, "restore_checkpoint")
      return dict(metadata)

    actor_handle.asubmit.side_effect = _asubmit
    engine = _make_engine(trainer_workers={datatypes.Role.ACTOR: actor_handle})
    program = self._create_program(dataset=["p0", "p1"], max_steps=5)

    async def _run():
      program.engine = engine
      await program._resume_from_checkpoint()

    asyncio.run(_run())
    return program, engine

  def test_resume_uses_step_boundary_policy_version_without_off_policy_state(
      self,
  ):
    program, engine = self._resume_with_engine_metadata(
        {"step": 3, "policy_version": 5}
    )

    self.assertEqual(program.step, 3)
    self.assertEqual(program.policy_version, 3)
    self.assertEqual(program.policy_version, engine._policy_version)

  def test_resume_uses_recorded_policy_version_with_off_policy_state(self):
    program, engine = self._resume_with_engine_metadata({
        "step": 3,
        "policy_version": 5,
        "committed_prompt_ids": ["p0"],
        "skipped_prompt_ids": [],
    })

    self.assertEqual(program.step, 3)
    self.assertEqual(program.policy_version, 5)
    self.assertEqual(program.policy_version, engine._policy_version)

  def test_resume_defers_rollout_weight_resync_to_prepare_rollout_policy(self):
    events: list[tuple[str, object]] = []
    actor_handle = mock.MagicMock(spec=remote_execution.ActorHandle)

    async def _asubmit(method, **unused_kwargs):
      if method == "restore_checkpoint":
        events.append(("restore_checkpoint", None))
        return {"step": 3, "policy_version": 3}
      return datatypes.Response()

    def _submit(method, *unused_args, **unused_kwargs):
      events.append((method, None))
      return datatypes.Response()

    actor_handle.asubmit.side_effect = _asubmit
    actor_handle.submit.side_effect = _submit

    coordinator = mock.MagicMock()

    async def _sync(
        *,
        policy_version,
        destination_statuses,
        min_retained_policy_version=None,
        min_policy_version=None,
        source_prepared=None,
    ):
      del (
          destination_statuses,
          min_retained_policy_version,
          min_policy_version,
          source_prepared,
      )
      events.append(("sync", policy_version))
      return mock.MagicMock(policy_version=policy_version, workers=())

    coordinator.sync = mock.AsyncMock(side_effect=_sync)
    engine = _make_engine(
        trainer_workers={datatypes.Role.ACTOR: actor_handle},
        weight_sync_coordinator=coordinator,
    )
    program = self._create_program(
        dataset=["p0", "p1", "p2"],
        max_steps=3,
        sync_weights=True,
        precompile_trainer=True,
        rollout_temperature=1.0,
    )

    asyncio.run(program.run_async(engine))

    self.assertEqual(
        events,
        [
            ("restore_checkpoint", None),
            ("configure", None),
            ("sync", 3),
        ],
    )

  def test_resume_skips_already_consumed_dataset_prefix(self):
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=3)
    dataset = [f"p{i}" for i in range(5)]
    program = self._create_program(
        dataset=dataset,
        max_steps=5,
    )

    async def _run():
      program.engine = self.mock_engine
      await program._resume_from_checkpoint()
      await program.rollout_dispatch_stage()

    asyncio.run(_run())
    dispatched = [
        prompt_item["prompt_id"]
        for prompt_item in _dispatched_prompts(self.mock_engine)
    ]
    self.assertEqual(
        dispatched,
        [
            "prompt_3",
            "prompt_4",
        ],
    )

  def test_resume_skip_uses_full_batch_size(self):
    self.batch_config.mini_batch_size = 2
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)
    dataset = [f"p{i}" for i in range(8)]
    program = self._create_program(
        dataset=dataset,
        max_steps=2,
        batch_size=4,
    )

    async def _run():
      program.engine = self.mock_engine
      await program._resume_from_checkpoint()
      await program.rollout_dispatch_stage()

    asyncio.run(_run())
    dispatched = [
        prompt_item["prompt_id"]
        for prompt_item in _dispatched_prompts(self.mock_engine)
    ]
    self.assertEqual(
        dispatched, ["prompt_4", "prompt_5", "prompt_6", "prompt_7"]
    )

  def test_fresh_run_does_not_skip_dataset(self):
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=0)
    dataset = [f"p{i}" for i in range(5)]
    program = self._create_program(
        dataset=dataset,
        max_steps=5,
    )

    async def _run():
      program.engine = self.mock_engine
      await program._resume_from_checkpoint()
      await program.rollout_dispatch_stage()

    asyncio.run(_run())
    self.assertEqual(program.step, 0)
    self.assertEqual(self.mock_engine.dispatch_rollouts.call_count, 5)

  def test_resume_runs_before_first_dispatch(self):
    call_order = []
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)

    async def _resume(*args, **kwargs):
      del args, kwargs
      call_order.append("resume_from_checkpoint")
      return 1

    async def _dispatch(*args, **kwargs):
      del args, kwargs
      call_order.append("dispatch_rollouts")

    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(
        side_effect=_resume
    )
    self.mock_engine.dispatch_rollouts = mock.AsyncMock(side_effect=_dispatch)
    program = self._create_program(
        dataset=["p0", "p1", "p2"], max_steps=3, sync_weights=True
    )

    async def _run():
      program.engine = self.mock_engine
      await program._resume_from_checkpoint()
      await program.rollout_dispatch_stage()

    asyncio.run(_run())
    self.assertEqual(call_order[0], "resume_from_checkpoint")
    self.assertIn("dispatch_rollouts", call_order)

  def _dispatched_prompts(self) -> list[Any]:
    return _dispatched_prompts(self.mock_engine)

  def _run_dispatch(self, program: rl_program.StandardRLProgram) -> None:
    async def _run():
      program.engine = self.mock_engine
      await program.rollout_dispatch_stage()

    asyncio.run(_run())

  def test_dispatch_tags_dataset_coordinates(self):
    program = self._create_program(
        dataset=[f"p{i}" for i in range(5)], max_steps=3, batch_size=2
    )

    self._run_dispatch(program)

    coordinates = [
        (
            prompt["metadata"]["prompt_idx"],
            prompt["metadata"]["batch_idx"],
            prompt["metadata"]["intra_batch_idx"],
        )
        for prompt in self._dispatched_prompts()
    ]
    self.assertEqual(
        coordinates, [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1), (4, 2, 0)]
    )

  def test_dispatch_merges_coordinates_into_existing_metadata(self):
    program = self._create_program(
        dataset=[{"prompt": "p0", "metadata": {"env_config": {"id": 7}}}],
        max_steps=1,
    )

    self._run_dispatch(program)

    metadata = self._dispatched_prompts()[0]["metadata"]
    self.assertEqual(metadata["env_config"], {"id": 7})
    self.assertEqual(metadata["prompt_idx"], 0)

  def test_dispatch_coordinates_override_stale_dataset_tags(self):
    program = self._create_program(
        dataset=[{"prompt": "p0", "metadata": {"batch_idx": 99}}],
        max_steps=1,
    )

    self._run_dispatch(program)

    self.assertEqual(self._dispatched_prompts()[0]["metadata"]["batch_idx"], 0)

  def test_dispatch_does_not_mutate_dataset_items(self):
    dataset_item = {"prompt": "p0"}
    program = self._create_program(dataset=[dataset_item], max_steps=1)

    self._run_dispatch(program)

    self.assertEqual(dataset_item, {"prompt": "p0"})
    self.assertIn("metadata", self._dispatched_prompts()[0])

  def test_dispatch_tags_object_prompt_items_without_mutating_them(self):
    prompt_item = types.SimpleNamespace(
        prompt="p0", prompt_id="custom_0", metadata={"env_config": {"id": 7}}
    )
    program = self._create_program(dataset=[prompt_item], max_steps=1)

    self._run_dispatch(program)

    dispatched = self._dispatched_prompts()[0]
    self.assertEqual(dispatched.prompt_id, "custom_0")
    self.assertEqual(dispatched.metadata["batch_idx"], 0)
    self.assertEqual(dispatched.metadata["env_config"], {"id": 7})
    self.assertEqual(prompt_item.metadata, {"env_config": {"id": 7}})

  def test_dispatch_tags_frozen_dataclass_prompt_items(self):
    @dataclasses.dataclass(frozen=True)
    class _FrozenPrompt:
      prompt: str
      prompt_id: str
      metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    prompt_item = _FrozenPrompt(prompt="p0", prompt_id="frozen_0")
    program = self._create_program(dataset=[prompt_item], max_steps=1)

    self._run_dispatch(program)

    dispatched = self._dispatched_prompts()[0]
    self.assertEqual(dispatched.prompt_id, "frozen_0")
    self.assertEqual(dispatched.metadata["batch_idx"], 0)
    self.assertEmpty(prompt_item.metadata)

  def test_dispatch_dispatches_untagged_when_metadata_cannot_be_set(self):
    class _SlottedPrompt:
      __slots__ = ("prompt", "prompt_id")

      def __init__(self):
        self.prompt = "p0"
        self.prompt_id = "slotted_0"

    prompt_item = _SlottedPrompt()
    program = self._create_program(dataset=[prompt_item], max_steps=1)

    with self.assertLogs(level="WARNING") as logs:
      self._run_dispatch(program)

    self.assertIs(self._dispatched_prompts()[0], prompt_item)
    self.assertIn("_SlottedPrompt", "".join(logs.output))

  def test_resumed_dispatch_tags_continue_from_dataset_position(self):
    self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)
    program = self._create_program(
        dataset=[f"p{i}" for i in range(4)], max_steps=2, batch_size=2
    )

    async def _run():
      program.engine = self.mock_engine
      await program._resume_from_checkpoint()
      await program.rollout_dispatch_stage()

    asyncio.run(_run())

    coordinates = [
        (
            prompt["metadata"]["prompt_idx"],
            prompt["metadata"]["batch_idx"],
            prompt["metadata"]["intra_batch_idx"],
        )
        for prompt in self._dispatched_prompts()
    ]
    self.assertEqual(coordinates, [(2, 1, 0), (3, 1, 1)])

  def test_dataset_coordinates_reach_rollout_requests(self):
    mock_rollout = _MockWorkerHandle(role=datatypes.Role.ROLLOUT)
    engine = _make_engine(
        rollout_workers=[mock_rollout],
        trainer_workers={
            datatypes.Role.ACTOR: _MockWorkerHandle(role=datatypes.Role.ACTOR)
        },
        weight_sync_coordinator=mock.MagicMock(),
    )
    program = self._create_program(
        dataset=["a", "b", "c"], max_steps=2, batch_size=2
    )

    async def _run():
      program.engine = engine
      await program.rollout_dispatch_stage()

    asyncio.run(_run())

    requests = [
        call[3]["requests"][0] for call in mock_rollout.dispatched_requests
    ]
    # num_generations=2, so each prompt fans out to two requests that must
    # carry identical coordinates.
    self.assertEqual(
        [
            (req.metadata["batch_idx"], req.metadata["intra_batch_idx"])
            for req in requests
        ],
        [(0, 0), (0, 0), (0, 1), (0, 1), (1, 0), (1, 0)],
    )
    self.assertEqual(
        [req.metadata["prompt_idx"] for req in requests], [0, 0, 1, 1, 2, 2]
    )

  def test_zero_staleness_dispatches_only_one_batch_ahead(self):
    async def _run():
      dispatched = []

      async def mock_dispatch(prompts, **kwargs):
        for prompt_item in prompts:
          dispatched.append((prompt_item, kwargs["policy_version"]))
        return [f"{p}_{kwargs['policy_version']}" for p in prompts]

      self.mock_engine.dispatch_rollouts.side_effect = mock_dispatch

      program = rl_program.StandardRLProgram(
          dataset=["prompt_0", "prompt_1"],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=self.assembler,
          max_staleness=0,
      )
      program.engine = self.mock_engine

      dispatch_task = asyncio.create_task(program.rollout_dispatch_stage())

      for _ in range(50):
        if dispatched:
          break
        await asyncio.sleep(0.01)

      expected_p0 = {
          "prompt": "prompt_0",
          "prompt_id": "prompt_0",
          "max_response_length": 1024,
          "metadata": {
              "prompt_idx": 0,
              "batch_idx": 0,
              "intra_batch_idx": 0,
          },
      }
      expected_p1 = {
          "prompt": "prompt_1",
          "prompt_id": "prompt_1",
          "max_response_length": 1024,
          "metadata": {
              "prompt_idx": 1,
              "batch_idx": 1,
              "intra_batch_idx": 0,
          },
      }
      self.assertEqual(
          dispatched,
          [(expected_p0, 0)],
      )

      await asyncio.sleep(0.1)
      self.assertEqual(
          dispatched,
          [(expected_p0, 0)],
      )

      program.policy_version = 1
      program._step = 1
      program.dispatch_window.release()
      await asyncio.wait_for(dispatch_task, timeout=1.0)
      self.assertEqual(
          dispatched,
          [
              (expected_p0, 0),
              (expected_p1, 1),
          ],
      )

    asyncio.run(_run())

  def test_rollout_dispatch_stage_preserves_integer_zero_prompt_id(self):
    async def _run():
      dispatched = []

      async def mock_dispatch(prompts, **kwargs):
        del kwargs
        dispatched.extend(prompt_item["prompt_id"] for prompt_item in prompts)
        return ["rollout"] * len(prompts)

      self.mock_engine.dispatch_rollouts.side_effect = mock_dispatch
      dataset = [
          types.MappingProxyType({"prompt": "p0", "prompt_id": 0}),
          {"prompt": "p1", "prompt_id": 1},
      ]
      program = self._window_program()
      program.dataset = dataset
      await program.rollout_dispatch_stage()
      self.assertEqual(dispatched, [0, 1])
      program.close()

      dispatched.clear()
      resumed = self._window_program()
      resumed.dataset = dataset
      resumed.dispatch_window.restore_checkpoint_metadata(
          {"committed_prompt_ids": ["0"], "skipped_prompt_ids": []}
      )
      await resumed.rollout_dispatch_stage()
      self.assertEqual(dispatched, [1])
      resumed.close()

    asyncio.run(_run())

  def test_normalize_prompt_item(self):
    normalize = rl_program._normalize_prompt_item

    with self.subTest("raw_prompt"):
      self.assertEqual(
          normalize(3, "q", 16),
          (
              "prompt_3",
              {
                  "prompt": "q",
                  "prompt_id": "prompt_3",
                  "max_response_length": 16,
              },
          ),
      )
      self.assertEqual(
          normalize(3, "q", None),
          ("prompt_3", {"prompt": "q", "prompt_id": "prompt_3"}),
      )

    with self.subTest("mapping"):
      source = types.MappingProxyType({"prompt": "q"})
      self.assertEqual(
          normalize(3, source, 16),
          (
              "prompt_3",
              {
                  "prompt": "q",
                  "prompt_id": "prompt_3",
                  "max_response_length": 16,
              },
          ),
      )
      self.assertEqual(
          normalize(3, source, None),
          ("prompt_3", {"prompt": "q", "prompt_id": "prompt_3"}),
      )
      # The item's own id and response cap win over the defaults.
      self.assertEqual(
          normalize(3, {"prompt_id": 0, "max_response_length": 4}, 16),
          (0, {"prompt_id": 0, "max_response_length": 4}),
      )

    with self.subTest("has_prompt_id"):
      item = types.SimpleNamespace(prompt_id="custom")
      prompt_id, normalized = normalize(3, item, 16)
      self.assertEqual(prompt_id, "custom")
      self.assertIs(normalized, item)

    with self.subTest("unhashable_prompt_id"):
      for bad_item in (
          {"prompt": "bad", "prompt_id": ["unhashable"]},
          types.SimpleNamespace(prompt_id=["unhashable"]),
      ):
        with self.assertRaisesRegex(TypeError, "prompt_id must be hashable"):
          normalize(0, bad_item, None)

  def _window_program(self, **kwargs: Any) -> rl_program.StandardRLProgram:
    """A program whose full batch is two single-rollout groups."""
    self.algo_config.temperature = None
    self.algo_config.num_generations = 1
    self.batch_config.mini_batch_size = 1
    program = rl_program.StandardRLProgram(
        dataset=[],
        max_steps=1,
        batch_size=2,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=batch_assembly.PaddedBatchAssembler(
            batch_size=1,
            max_prompt_length=4,
            max_response_length=4,
            pad_id=0,
            num_generations=1,
            mini_batch_size=1,
        ),
        sync_weights=False,
        **kwargs,
    )
    program.engine = self.mock_engine
    return program

  def _scored_item(self, group_idx: int) -> rl_program.ScoredGroup:
    item = datatypes.TrajectoryItem(
        group_index=0,
        prompt_id=f"prompt_{group_idx}",
        start_step=0,
        traj=_scored_traj(),
    )
    payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([1, 2], dtype=np.int32),
        prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
        completion_ids=np.array([3, 4], dtype=np.int32),
        completion_mask=np.array([1.0, 1.0], dtype=np.float32),
        advantages=np.array([1.0, 1.0], dtype=np.float32),
    )
    return rl_program.ScoredGroup(
        payloads=(payload,), items=(item,), rewards=(1.0,)
    )

  def test_dispatch_window_admits_max_staleness_batches_ahead(self):
    async def _run():
      dispatched = []

      async def mock_dispatch(prompts, **kwargs):
        del kwargs
        dispatched.extend(
            prompt_item["metadata"]["batch_idx"] for prompt_item in prompts
        )
        return ["rollout"] * len(prompts)

      self.mock_engine.dispatch_rollouts.side_effect = mock_dispatch

      program = rl_program.StandardRLProgram(
          dataset=[f"prompt_{i}" for i in range(8)],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=self.assembler,
          batch_size=2,
          max_staleness=1,
      )
      program.engine = self.mock_engine

      dispatch_task = asyncio.create_task(program.rollout_dispatch_stage())
      for _ in range(50):
        if len(dispatched) >= 4:
          break
        await asyncio.sleep(0.01)

      # `_step` is 0, so batches 0 and 1 are inside the window and batch 2 is
      # not. The dispatcher parks mid-dataset rather than running to the end.
      await asyncio.sleep(0.05)
      self.assertEqual(dispatched, [0, 0, 1, 1])

      program._step = 1
      program.dispatch_window.release()
      for _ in range(50):
        if len(dispatched) >= 6:
          break
        await asyncio.sleep(0.01)

      await asyncio.sleep(0.05)
      self.assertEqual(dispatched, [0, 0, 1, 1, 2, 2])

      dispatch_task.cancel()
      await asyncio.gather(dispatch_task, return_exceptions=True)

    asyncio.run(_run())

  def _zero_variance_program(self, group_rewards, **kwargs):
    """Builds a program whose i-th dispatched prompt gets `group_rewards[i]`."""
    dispatched: list[str] = []
    ready: list[list[datatypes.TrajectoryItem]] = []
    item_mutator = kwargs.pop("item_mutator", None)

    async def mock_dispatch(prompts, **dispatch_kwargs):
      for prompt in prompts:
        prompt_id = prompt["prompt_id"]
        dispatched.append(prompt_id)
        group = _make_trajectory_group(
            prompt_id=prompt_id,
            num_generations=dispatch_kwargs["num_generations"],
            policy_version=dispatch_kwargs["policy_version"],
        )
        if item_mutator is not None:
          item_mutator(prompt_id, group)
        ready.append(group)

    async def mock_poll(timeout_s=0.1):
      del timeout_s
      if ready:
        return ready.pop(0)
      await asyncio.sleep(0.01)
      return []

    self.mock_engine.dispatch_rollouts.side_effect = mock_dispatch
    self.mock_engine.poll_rollouts.side_effect = mock_poll
    batch_config = kwargs.pop("batch_config", self.batch_config)
    assembler = kwargs.pop("assembler", self.assembler)
    reward_fns = kwargs.pop("reward_fns", None)
    if reward_fns is None and group_rewards is not None:
      rewards_iter = iter(group_rewards)
      reward_fns = [lambda prompts, completions, **_: next(rewards_iter)]
    program = rl_program.StandardRLProgram(
        algo_config=dataclasses.replace(
            self.algo_config,
            drop_zero_variance_groups=kwargs.pop(
                "drop_zero_variance_groups", True
            ),
            max_consecutive_filtered_groups=kwargs.pop(
                "max_consecutive_filtered_groups", None
            ),
        ),
        rollout_temperature=0.9,
        rollout_returns_routed_experts=kwargs.pop(
            "rollout_returns_routed_experts", False
        ),
        batch_config=batch_config,
        reward_fns=reward_fns,
        assembler=assembler,
        **kwargs,
    )
    self.addCleanup(program.close)
    return program, dispatched

  async def _run_and_capture_metrics(
      self, program: rl_program.StandardRLProgram
  ) -> dict[tuple[str, int], float]:
    logged: dict[tuple[str, int], float] = {}
    log_metric = program._log_metric

    def _record(name, value, step, **kwargs):
      logged[(name, step)] = value
      log_metric(name, value, step, **kwargs)

    program._log_metric = _record
    await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)
    return logged

  def test_zero_variance_group_is_dropped_and_replaced(self):
    async def _run():
      program, dispatched = self._zero_variance_program(
          [[1.0, 1.0], [0.0, 1.0]],
          dataset=["prompt_0", "prompt_1"],
          max_steps=1,
      )
      logged = {}
      log_metric = program._log_metric

      def _record_metric(name, value, step, **kwargs):
        logged[(name, step)] = value
        log_metric(name, value, step, **kwargs)

      program._log_metric = _record_metric
      dropped_groups = []
      drop_filtered_group = program._drop_filtered_group

      def _record_drop(group, *, reason, rewards=()):
        dropped_groups.append((group, reason))
        drop_filtered_group(group, reason=reason, rewards=rewards)

      program._drop_filtered_group = _record_drop

      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)

      # The tied `prompt_0` was dropped before any trainer payload was built for
      # it, and only scalar counters were tracked across the step.
      self.assertLen(dropped_groups, 1)
      self.assertEqual(
          [item.prompt_id for item in dropped_groups[0][0]],
          ["prompt_0", "prompt_0"],
      )
      self.assertEqual(dropped_groups[0][1], "tied_rewards")
      self.mock_create_trainer_payloads.assert_called_once()
      self.assertEmpty(program._filtered_drops.groups_by_reason)
      self.assertEqual(program._filtered_drops.trajectories, 0)
      self.assertEqual(program._filtered_drops.tied_reward_sum, 0.0)
      self.assertEqual(program._filtered_drops.tied_reward_count, 0)
      # It freed its dispatch slot for `prompt_1`, which is the only group
      # trained.
      self.assertEqual(dispatched, ["prompt_0", "prompt_1"])
      self.assertEqual(program.step, 1)
      self.mock_engine.train_step.assert_called_once()
      # `rewards/mean` stays kept-only (0.5), `rewards/unfiltered_mean` tracks
      # dropped `[1.0, 1.0]` + kept `[0.0, 1.0]` = 0.75, and
      # `rollout/tied_rewards_dropped_mean` tracks dropped groups (1.0).
      self.assertAlmostEqual(program.last_step_result.reward_mean, 0.5)
      self.assertAlmostEqual(logged[("rewards/mean", 0)], 0.5)
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 0)], 0.75)
      self.assertAlmostEqual(
          logged[("rollout/tied_rewards_dropped_mean", 0)], 1.0
      )
      # The dropped group is counted with the step's other filtered groups.
      self.assertEqual(
          logged[("rollout/tied_rewards_dropped_groups_count", 0)], 1.0
      )
      self.assertEqual(logged[("rollout/filtered_groups_count", 0)], 1.0)
      self.assertEqual(logged[("rollout/filtered_trajectories_count", 0)], 2.0)
      # A resumed run skips the dropped prompt as well as the trained one.
      metadata = self.mock_engine.save_checkpoint.call_args.kwargs["metadata"]
      self.assertEqual(metadata["skipped_prompt_ids"], ["prompt_0"])
      self.assertEqual(metadata["committed_prompt_ids"], ["prompt_1"])

      # Multi-prompt wave (`batch_size=2`): both `prompt_0` and `prompt_1`
      # dispatch together, tied `prompt_0` replenishes `prompt_2`.
      self.mock_engine.train_step.reset_mock()
      batch_cfg_2 = batch_assembly.BatchConfig(mini_batch_size=2)
      program_b2, dispatched_b2 = self._zero_variance_program(
          [[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
          dataset=["prompt_0", "prompt_1", "prompt_2"],
          batch_size=2,
          batch_config=batch_cfg_2,
          assembler=None,
          max_steps=1,
      )
      await asyncio.wait_for(
          program_b2.run_async(self.mock_engine), timeout=10.0
      )
      self.assertEqual(dispatched_b2, ["prompt_0", "prompt_1", "prompt_2"])
      self.assertEqual(program_b2.step, 1)

    asyncio.run(_run())

  def test_zero_variance_drop_releases_staged_routed_experts_refs(self):
    async def _run():
      self.algo_config.routed_experts_encode_mode = "uint8"
      self.mock_create_trainer_payloads.side_effect = (
          self._orig_create_trainer_payloads
      )
      refs_by_prompt = {
          "prompt_0": (
              datatypes.RoutedExpertsRef(
                  worker_id="w0", instance_id="inst0", ref_id=11
              ),
              datatypes.RoutedExpertsRef(
                  worker_id="w0", instance_id="inst0", ref_id=12
              ),
          ),
          "prompt_1": (
              datatypes.RoutedExpertsRef(
                  worker_id="w0", instance_id="inst0", ref_id=21
              ),
              datatypes.RoutedExpertsRef(
                  worker_id="w0", instance_id="inst0", ref_id=22
              ),
          ),
      }
      ref2, ref3 = refs_by_prompt["prompt_1"]
      arr = np.full((4, 2, 2), 3, dtype=np.uint8)
      self.mock_engine.fetch_routed_experts.return_value = (
          rl_engine_interface.RoutedExpertsFetchResult(
              fetched={ref2: arr, ref3: arr}, failed_refs=frozenset()
          )
      )
      self.mock_engine.get_metrics = mock.AsyncMock(
          return_value=[{
              "staging/used_bytes": 0,
              "staging/reserved_bytes": 0,
              "staging/zombie_evictions_total": 0,
          }]
      )

      def _attach_refs(prompt_id, group):
        for idx, item in enumerate(group):
          item.routed_experts_ref = refs_by_prompt[prompt_id][idx]
          item.prompt_tokens = np.array([1, 2], dtype=np.int32)
          item.completion_tokens = np.array([3, 4], dtype=np.int32)
          item.traj["prompt_tokens"] = np.array([1, 2], dtype=np.int32)
          item.traj["conversation_tokens"] = np.array([3, 4], dtype=np.int32)
          item.traj["conversation_masks"] = np.array([1, 1], dtype=np.int32)
          item.traj["old_logprobs"] = np.array([-0.2, -0.3], dtype=np.float32)

      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=1,
          train_micro_batch_size=1,
          max_seq_token_per_tpu=16,
          max_prompt_length=8,
          max_response_length=8,
      )
      assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=1,
          num_generations=2,
          mini_batch_size=1,
          max_packed_len=16,
      )
      program, dispatched = self._zero_variance_program(
          [[1.0, 1.0], [0.0, 1.0]],
          dataset=["prompt_0", "prompt_1"],
          max_steps=1,
          rollout_returns_routed_experts=True,
          batch_config=batch_cfg,
          assembler=assembler,
          item_mutator=_attach_refs,
      )
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)

      self.assertEqual(dispatched, ["prompt_0", "prompt_1"])
      # Dropped `prompt_0` is never fetched into trainer payloads.
      self.mock_engine.fetch_routed_experts.assert_awaited_once_with(
          (ref2, ref3)
      )
      released: set[datatypes.RoutedExpertsRef] = set()
      for call in self.mock_engine.release_routed_experts.await_args_list:
        released.update(call.args[0])
      self.assertEqual(
          released,
          {*refs_by_prompt["prompt_0"], *refs_by_prompt["prompt_1"]},
      )

    asyncio.run(_run())

  def test_max_staleness_zero_two_restarts_with_drop_on_second_run_never_replays_step_zero(
      self,
  ):
    async def _run():
      dataset = [f"prompt_{i}" for i in range(5)]
      rewards_by_prompt = {
          "prompt_0": [1.0, 0.0],  # Step 0 (Run 1): kept, 0 drops -> ckpt={}
          "prompt_1": [1.0, 1.0],  # Step 1 (Run 2): tied -> dropped!
          "prompt_2": [0.0, 1.0],  # Step 1 (Run 2): kept -> ckpt has skip=1
          "prompt_3": [1.0, 0.0],  # Step 2 (Run 3): kept
      }

      async def _run_segment(
          *, max_steps: int, restored_step: int, ckpt_meta: dict[str, Any]
      ) -> tuple[list[str], dict[str, Any]]:
        scored_prompts: list[str] = []
        ready: list[list[datatypes.TrajectoryItem]] = []
        engine = mock.create_autospec(
            rl_program.rl_engine_interface.AbstractRLEngine, instance=True
        )
        engine.resume_from_checkpoint = mock.AsyncMock(
            return_value=restored_step
        )
        engine.restored_checkpoint_metadata = ckpt_meta
        engine.prepare_rollout_policy = mock.AsyncMock(
            return_value=restored_step
        )
        engine.sync_weights = mock.AsyncMock(return_value=restored_step + 1)
        engine.save_checkpoint = mock.AsyncMock()
        engine.train_step = mock.AsyncMock(return_value={"metrics": {}})

        async def _dispatch(prompts, **dispatch_kwargs):
          for prompt in prompts:
            pid = prompt["prompt_id"]
            group = _make_trajectory_group(
                prompt_id=pid,
                policy_version=dispatch_kwargs["policy_version"],
            )
            for item in group:
              item.traj["conversation_text"][0]["content"] = pid
            ready.append(group)

        async def _poll(timeout_s=0.1):
          del timeout_s
          if ready:
            return ready.pop(0)
          await asyncio.sleep(0.01)
          return []

        engine.dispatch_rollouts = mock.AsyncMock(side_effect=_dispatch)
        engine.poll_rollouts = mock.AsyncMock(side_effect=_poll)

        def _score_by_prompt(prompts, completions, **_):
          del completions
          pid = prompts[0]
          scored_prompts.append(pid)
          return rewards_by_prompt[pid]

        prog = rl_program.StandardRLProgram(
            dataset=dataset,
            max_steps=max_steps,
            batch_size=1,
            max_staleness=0,
            algo_config=dataclasses.replace(
                self.algo_config, drop_zero_variance_groups=True
            ),
            rollout_temperature=0.9,
            rollout_returns_routed_experts=False,
            batch_config=batch_assembly.BatchConfig(mini_batch_size=1),
            reward_fns=[_score_by_prompt],
        )
        try:
          await asyncio.wait_for(prog.run_async(engine), timeout=10.0)
          saved = dict(engine.save_checkpoint.call_args.kwargs["metadata"])
          return scored_prompts, saved
        finally:
          prog.close()

      # Run 1 completes step 0 cleanly with zero drops (prefix-only ckpt).
      scored_1, ckpt_1 = await _run_segment(
          max_steps=1, restored_step=0, ckpt_meta={}
      )
      self.assertIn("prompt_0", scored_1)
      self.assertNotIn("committed_prompt_ids", ckpt_1)
      self.assertNotIn("skipped_prompt_ids", ckpt_1)

      # Run 2 resumes at step 1, drops prompt_1, commits prompt_2, and persists
      # resume_skip_count=1 alongside prompt_id sets.
      scored_2, ckpt_2 = await _run_segment(
          max_steps=2, restored_step=1, ckpt_meta=ckpt_1
      )
      self.assertNotIn("prompt_0", scored_2)
      self.assertEqual(ckpt_2["skipped_prompt_ids"], ["prompt_1"])
      self.assertEqual(ckpt_2["committed_prompt_ids"], ["prompt_2"])
      self.assertEqual(ckpt_2["resume_skip_count"], 1)

      # Run 3 resumes at step 2: must NOT replay prompt_0 from step 0!
      scored_3, ckpt_3 = await _run_segment(
          max_steps=3, restored_step=2, ckpt_meta=ckpt_2
      )
      self.assertNotIn("prompt_0", scored_3)
      self.assertNotIn("prompt_1", scored_3)
      self.assertNotIn("prompt_2", scored_3)
      self.assertEqual(ckpt_3["committed_prompt_ids"], ["prompt_2", "prompt_3"])
      self.assertEqual(ckpt_3["resume_skip_count"], 1)

    asyncio.run(_run())

  def test_raises_after_max_consecutive_zero_variance_groups(self):
    async def _run():
      # Dataset has exactly `limit=2` prompts so an off-by-one `>` guard would
      # exhaust the dataset without raising.
      program_fail, dispatched_fail = self._zero_variance_program(
          [[1.0, 1.0]] * 2,
          dataset=["prompt_0", "prompt_1"],
          max_steps=1,
          max_consecutive_filtered_groups=2,
      )
      with self.assertRaisesRegex(
          RuntimeError, "Dropped 2 zero-variance groups in a row"
      ):
        await asyncio.wait_for(
            program_fail.run_async(self.mock_engine), timeout=10.0
        )
      self.assertEqual(dispatched_fail, ["prompt_0", "prompt_1"])

      # A kept group in between resets the count.
      program_ok, dispatched = self._zero_variance_program(
          [[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
          dataset=[f"prompt_{i}" for i in range(4)],
          max_steps=2,
          max_consecutive_filtered_groups=2,
      )
      await asyncio.wait_for(
          program_ok.run_async(self.mock_engine), timeout=10.0
      )
      self.assertEqual(program_ok.step, 2)
      self.assertEqual(
          dispatched, ["prompt_0", "prompt_1", "prompt_2", "prompt_3"]
      )

    asyncio.run(_run())

  def test_zero_variance_group_keeps_partial_outage_group_via_is_valid_mask(
      self,
  ):
    async def _run():
      # Invalid item gets a 0.0 placeholder reward, matching the single valid
      # item's 0.0 reward (`rewards == [0.0, 0.0]`). Passing `item.is_valid` to
      # `tied_rewards` keeps this partial-outage group visible to rollout health
      # instead of dropping it as tied.
      def _invalidate_second(prompt_id, group):
        del prompt_id
        group[1].is_valid = False

      program, dispatched = self._zero_variance_program(
          [[0.0]],
          dataset=["prompt_0"],
          max_steps=1,
          item_mutator=_invalidate_second,
      )
      logged = {}
      log_metric = program._log_metric

      def _record_metric(name, value, step, **kwargs):
        logged[(name, step)] = value
        log_metric(name, value, step, **kwargs)

      program._log_metric = _record_metric
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)
      self.assertEqual(dispatched, ["prompt_0"])
      self.assertEqual(program.step, 1)
      self.mock_engine.train_step.assert_called_once()
      self.assertEqual(
          logged[("rollout/tied_rewards_dropped_groups_count", 0)], 0.0
      )
      self.assertNotIn(("rollout/tied_rewards_dropped_mean", 0), logged)
      self.assertAlmostEqual(logged[("rewards/mean", 0)], 0.0)
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 0)], 0.0)

    asyncio.run(_run())

  def test_zero_variance_unfiltered_reward_metrics_reset_across_steps(self):
    async def _run():
      # Step 0: two all-1.0 dropped + kept [0.0, 1.0] -> mean=5/6, dropped=1.0.
      # Step 1: one all-0.2 dropped + kept [0.2, 0.8] -> mean=0.35, dropped=0.2.
      # Step 2: zero dropped + kept [0.4, 0.6] -> mean=0.5, dropped omitted.
      program, _ = self._zero_variance_program(
          [
              [1.0, 1.0],
              [1.0, 1.0],
              [0.0, 1.0],
              [0.2, 0.2],
              [0.2, 0.8],
              [0.4, 0.6],
          ],
          dataset=[f"prompt_{i}" for i in range(6)],
          max_steps=3,
      )
      logged = await self._run_and_capture_metrics(program)

      self.assertEqual(program.step, 3)
      self.assertAlmostEqual(logged[("rewards/mean", 0)], 0.5)
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 0)], 5.0 / 6.0)
      self.assertAlmostEqual(
          logged[("rollout/tied_rewards_dropped_mean", 0)], 1.0
      )
      self.assertAlmostEqual(logged[("rewards/mean", 1)], 0.5)
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 1)], 0.35)
      self.assertAlmostEqual(
          logged[("rollout/tied_rewards_dropped_mean", 1)], 0.2
      )
      self.assertAlmostEqual(logged[("rewards/mean", 2)], 0.5)
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 2)], 0.5)
      self.assertNotIn(("rollout/tied_rewards_dropped_mean", 2), logged)
      self.assertEqual(program._filtered_drops.tied_reward_sum, 0.0)
      self.assertEqual(program._filtered_drops.tied_reward_count, 0)

    asyncio.run(_run())

  def test_zero_variance_tied_drop_during_final_train_attributed_to_next_step(
      self,
  ):
    async def _run():
      program, _ = self._zero_variance_program(
          [[0.0, 1.0], [0.2, 0.8]],
          dataset=["prompt_0", "prompt_1"],
          max_steps=2,
          max_staleness=1,
      )
      train_calls = 0

      async def _train_step_with_concurrent_drop(*args, **kwargs):
        del args, kwargs
        nonlocal train_calls
        train_calls += 1
        if train_calls == 1:
          # Simulate a next-step tied drop arriving while step 0 awaits
          # `_drain_pending_trains` on its final group.
          tied_group = _make_trajectory_group(
              prompt_id="prompt_next_tied",
              num_generations=2,
          )
          program._drop_filtered_group(
              tied_group,
              reason=otel_events.FILTER_REASON_TIED_REWARDS,
              rewards=[1.0, 1.0],
          )
        return "step_done"

      self.mock_engine.train_step.side_effect = _train_step_with_concurrent_drop
      logged = await self._run_and_capture_metrics(program)

      self.assertEqual(program.step, 2)
      self.assertEqual(
          logged[("rollout/tied_rewards_dropped_groups_count", 0)], 0.0
      )
      self.assertNotIn(("rollout/tied_rewards_dropped_mean", 0), logged)
      self.assertAlmostEqual(logged[("rewards/mean", 0)], 0.5)
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 0)], 0.5)

      self.assertEqual(
          logged[("rollout/tied_rewards_dropped_groups_count", 1)], 1.0
      )
      self.assertAlmostEqual(
          logged[("rollout/tied_rewards_dropped_mean", 1)], 1.0
      )
      self.assertAlmostEqual(logged[("rewards/mean", 1)], 0.5)
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 1)], 0.75)
      self.assertEqual(program._filtered_drops.tied_reward_sum, 0.0)
      self.assertEqual(program._filtered_drops.tied_reward_count, 0)

    asyncio.run(_run())

  def test_zero_variance_unfiltered_reward_metrics_ignore_invalid_and_nonfinite(
      self,
  ):
    async def _run():
      self.algo_config = algorithm_config.GRPOConfig(
          num_generations=3,
          beta=0.0,
          reward_mode="env",
          drop_zero_variance_groups=True,
      )
      self.mock_create_trainer_payloads.return_value = [
          self.mock_create_trainer_payloads.return_value[0]
      ] * 3
      # prompt_0 (dropped): [1, 1, nan] -> sum=2, count=2.
      # prompt_1 (dropped): [1, 1, 0] w/ 3rd invalid -> sum=2, count=2.
      # prompt_2 (kept): [0, 0.4, nan] -> sum=0.4, count=2.
      rewards_by_prompt = {
          "prompt_0": [1.0, 1.0, float("nan")],
          "prompt_1": [1.0, 1.0, 0.0],
          "prompt_2": [0.0, 0.4, float("nan")],
      }

      def _mutate(prompt_id, group):
        for idx, (item, rew) in enumerate(
            zip(group, rewards_by_prompt[prompt_id], strict=True)
        ):
          item.traj["trajectory_reward"] = rew
          if prompt_id == "prompt_1" and idx == 2:
            item.is_valid = False

      program, _ = self._zero_variance_program(
          None,
          dataset=["prompt_0", "prompt_1", "prompt_2"],
          max_steps=1,
          item_mutator=_mutate,
          assembler=batch_assembly.SequencePackedBatchAssembler(
              batch_size=1,
              num_generations=3,
              mini_batch_size=1,
              max_packed_len=24,
          ),
      )
      logged = await self._run_and_capture_metrics(program)

      self.assertAlmostEqual(logged[("rewards/mean", 0)], 0.2)
      self.assertAlmostEqual(program.last_step_result.reward_mean, 0.2)
      self.assertAlmostEqual(
          logged[("rollout/tied_rewards_dropped_mean", 0)], 1.0
      )
      self.assertAlmostEqual(logged[("rewards/unfiltered_mean", 0)], 4.4 / 6.0)

    asyncio.run(_run())

  def test_drop_zero_variance_groups_false_omits_unfiltered_reward_metrics(
      self,
  ):
    async def _run():
      program, _ = self._zero_variance_program(
          [[1.0, 1.0]],
          dataset=["prompt_0"],
          max_steps=1,
          drop_zero_variance_groups=False,
      )
      logged = await self._run_and_capture_metrics(program)

      self.assertAlmostEqual(logged[("rewards/mean", 0)], 1.0)
      self.assertNotIn(("rewards/unfiltered_mean", 0), logged)
      self.assertNotIn(("rollout/tied_rewards_dropped_mean", 0), logged)

    asyncio.run(_run())

  @parameterized.named_parameters(
      dict(
          testcase_name="with_dropped_group",
          group_rewards=[[1.0, 1.0]],
          dataset=["prompt_0", "prompt_1"],
          invalid_prompt="prompt_1",
          expected_unfiltered_mean=1.0,
      ),
      dict(
          testcase_name="without_dropped_group",
          group_rewards=[],
          dataset=["prompt_0"],
          invalid_prompt="prompt_0",
          expected_unfiltered_mean=None,
      ),
  )
  def test_zero_variance_unfiltered_reward_metrics_when_kept_group_all_invalid(
      self, group_rewards, dataset, invalid_prompt, expected_unfiltered_mean
  ):
    async def _run():
      def _invalidate(prompt_id, group):
        if prompt_id == invalid_prompt:
          for item in group:
            item.is_valid = False

      program, _ = self._zero_variance_program(
          group_rewards,
          dataset=dataset,
          max_steps=1,
          item_mutator=_invalidate,
      )
      logged = await self._run_and_capture_metrics(program)

      self.assertNotIn(("rewards/mean", 0), logged)
      self.assertAlmostEqual(program.last_step_result.reward_mean, 0.0)
      self.assertAlmostEqual(program.last_step_result.reward_std, 0.0)
      if expected_unfiltered_mean is None:
        self.assertNotIn(("rewards/unfiltered_mean", 0), logged)
        self.assertNotIn(("rollout/tied_rewards_dropped_mean", 0), logged)
      else:
        self.assertAlmostEqual(
            logged[("rewards/unfiltered_mean", 0)], expected_unfiltered_mean
        )
        self.assertAlmostEqual(
            logged[("rollout/tied_rewards_dropped_mean", 0)],
            expected_unfiltered_mean,
        )

    asyncio.run(_run())

  def _mark_infra_failed(
      self,
      group,
      statuses=(
          datatypes.TrajectoryStatus.FAILED,
          "ENV_TIMEOUT",
      ),
  ):
    for i, item in enumerate(group):
      item.traj["status"] = statuses[i % len(statuses)]
      item.is_valid = False

  def test_all_invalid_group_is_dropped_and_replaced(self):
    async def _run():
      def _fail_first_prompt(prompt_id, group):
        if prompt_id == "prompt_0":
          self._mark_infra_failed(group)

      program, dispatched = self._zero_variance_program(
          [[0.0, 1.0]],
          dataset=["prompt_0", "prompt_1"],
          max_steps=1,
          item_mutator=_fail_first_prompt,
      )
      logged = {}
      log_metric = program._log_metric

      def _record_metric(name, value, step, **kwargs):
        logged[(name, step)] = value
        log_metric(name, value, step, **kwargs)

      program._log_metric = _record_metric
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)

      # All-infra-failed `prompt_0` was dropped before critique and replaced by
      # `prompt_1` so the step trains on a full valid group.
      self.assertEqual(dispatched, ["prompt_0", "prompt_1"])
      self.assertEqual(program.step, 1)
      self.mock_engine.train_step.assert_called_once()
      self.assertEqual(program.last_step_result.reward_mean, 0.5)
      self.assertEqual(logged[("rollout/invalid_dropped_groups_count", 0)], 1.0)
      self.assertEqual(logged[("rollout/filtered_groups_count", 0)], 1.0)
      self.assertEqual(logged[("rollout/filtered_trajectories_count", 0)], 2.0)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("overlong_max_steps", datatypes.TrajectoryStatus.MAX_STEPS_REACHED),
      ("episode_timeout", datatypes.TrajectoryStatus.TIMEOUT),
  )
  def test_overlong_and_timeout_groups_are_not_dropped(self, status):
    async def _run():
      def _mark_non_infra_invalid(prompt_id, group):
        if prompt_id == "prompt_0":
          for item in group:
            item.traj["status"] = status
            item.traj["conversation_masks"] = np.zeros(2, dtype=np.float32)
            item.is_valid = False

      program, _ = self._zero_variance_program(
          [],
          dataset=["prompt_0"],
          max_steps=1,
          item_mutator=_mark_non_infra_invalid,
      )
      logged = {}
      log_metric = program._log_metric
      program._log_metric = lambda name, val, step, **kw: (
          logged.__setitem__((name, step), val),
          log_metric(name, val, step, **kw),
      )
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)

      # Non-infra invalid groups (`overlong_filter=True` and `TIMEOUT`) are kept
      # instead of silently dropped as infra failures.
      self.assertEqual(program.step, 1)
      self.mock_create_trainer_payloads.assert_called_once()
      critiqued_group = self.mock_create_trainer_payloads.call_args.args[0]
      self.assertEqual(
          [item.prompt_id for item in critiqued_group],
          ["prompt_0", "prompt_0"],
      )
      self.assertEqual(logged[("rollout/invalid_dropped_groups_count", 0)], 0.0)

    asyncio.run(_run())

  def test_consecutive_all_invalid_groups_raises_circuit_breaker(self):
    async def _run():
      program, _ = self._zero_variance_program(
          [],
          dataset=["prompt_0", "prompt_1", "prompt_2"],
          max_steps=1,
          max_consecutive_filtered_groups=2,
          item_mutator=lambda _, g: self._mark_infra_failed(g),
      )
      with self.assertRaisesRegex(
          RuntimeError, "Dropped 2 all-invalid groups in a row"
      ):
        await asyncio.wait_for(
            program.run_async(self.mock_engine), timeout=10.0
        )

    asyncio.run(_run())

  def test_all_invalid_group_not_dropped_and_metric_omitted_in_prompt_arrival(
      self,
  ):
    async def _run():
      dispatched_batches = self._serve_dispatched_rollouts()
      orig_poll = self.mock_engine.poll_rollouts.side_effect

      async def _poll_with_invalid(timeout_s=0.1):
        items = await orig_poll(timeout_s=timeout_s)
        failed = [item for item in items if item.prompt_id == "prompt_0"]
        self._mark_infra_failed(failed)
        return items

      self.mock_engine.poll_rollouts.side_effect = _poll_with_invalid
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          dataset=["prompt_0", "prompt_1"],
          max_steps=2,
          batch_size=1,
          max_staleness=0,
          group_order=rl_program.GroupOrder.PROMPT_ARRIVAL,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [0.0, 1.0]],
          assembler=self.assembler,
      )
      self.addCleanup(program.close)
      logged = set()
      log_metric = program._log_metric
      program._log_metric = lambda name, val, step, **kw: (
          logged.add(name),
          log_metric(name, val, step, **kw),
      )
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)

      self.assertEqual(dispatched_batches, [0, 1])
      self.assertEqual(program.step, 2)
      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      self.assertNotIn("rollout/invalid_dropped_groups_count", logged)

    asyncio.run(_run())

  def test_all_invalid_group_not_dropped_and_metric_omitted_in_eval(self):
    async def _run():
      self._serve_dispatched_rollouts()
      orig_poll = self.mock_engine.poll_rollouts.side_effect

      async def _poll_with_invalid(timeout_s=0.1):
        items = await orig_poll(timeout_s=timeout_s)
        self._mark_infra_failed(items)
        return items

      self.mock_engine.poll_rollouts.side_effect = _poll_with_invalid
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          dataset=["prompt_0"],
          max_steps=1,
          batch_size=1,
          max_staleness=0,
          mode=rl_program.Mode.EVAL,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [0.5, 0.5]],
          assembler=self.assembler,
      )
      self.addCleanup(program.close)
      logged = set()
      log_metric = program._log_metric
      program._log_metric = lambda name, val, step, **kw: (
          logged.add(name),
          log_metric(name, val, step, **kw),
      )
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)
      self.mock_create_trainer_payloads.assert_called_once()
      self.assertNotIn("rollout/invalid_dropped_groups_count", logged)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("tied_then_invalid", "prompt_1"),
      ("invalid_then_tied", "prompt_0"),
  )
  def test_alternating_tied_and_all_invalid_groups_trip_circuit_breaker(
      self, invalid_prompt
  ):
    async def _run():
      def _fail_one(prompt_id, group):
        if prompt_id == invalid_prompt:
          self._mark_infra_failed(group)

      program, dispatched = self._zero_variance_program(
          [[1.0, 1.0], [0.0, 1.0]],
          dataset=["prompt_0", "prompt_1"],
          max_steps=1,
          max_consecutive_filtered_groups=2,
          item_mutator=_fail_one,
      )
      with self.assertRaisesRegex(
          RuntimeError,
          r"Dropped 2 filtered groups in a row \(1 zero-variance, 1"
          r" all-invalid\)",
      ):
        await asyncio.wait_for(
            program.run_async(self.mock_engine), timeout=10.0
        )
      self.assertEqual(dispatched, ["prompt_0", "prompt_1"])

    asyncio.run(_run())

  def test_invalid_streak_resets_on_admission_across_steps(self):
    async def _run():
      def _fail_even(prompt_id, group):
        if prompt_id in ("prompt_0", "prompt_2"):
          self._mark_infra_failed(group)

      program, dispatched = self._zero_variance_program(
          [[0.0, 1.0], [0.0, 1.0]],
          dataset=["prompt_0", "prompt_1", "prompt_2", "prompt_3"],
          max_steps=2,
          max_consecutive_filtered_groups=2,
          item_mutator=_fail_even,
      )
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)
      self.assertEqual(
          dispatched, ["prompt_0", "prompt_1", "prompt_2", "prompt_3"]
      )
      self.assertEqual(program.step, 2)

    asyncio.run(_run())

  def test_consecutive_all_invalid_groups_raises_default_circuit_breaker(self):
    async def _run():
      n_default = rl_program._DEFAULT_MAX_CONSECUTIVE_INVALID_GROUPS
      program, _ = self._zero_variance_program(
          [],
          dataset=[f"prompt_{i}" for i in range(n_default + 2)],
          max_steps=1,
          max_consecutive_filtered_groups=None,
          item_mutator=lambda _, g: self._mark_infra_failed(g),
      )
      with self.assertRaisesRegex(
          RuntimeError, f"Dropped {n_default} all-invalid groups in a row"
      ):
        await asyncio.wait_for(
            program.run_async(self.mock_engine), timeout=10.0
        )

    asyncio.run(_run())

  def test_interleaved_tied_and_invalid_with_no_limit_caps_invalid_only(self):
    async def _run():
      n_default = rl_program._DEFAULT_MAX_CONSECUTIVE_INVALID_GROUPS
      tied_indices = {0, 2, 5}
      n_tied = len(tied_indices)

      def _fail_non_tied(prompt_id, group):
        if int(prompt_id.removeprefix("prompt_")) not in tied_indices:
          self._mark_infra_failed(group)

      program, dispatched = self._zero_variance_program(
          [[1.0, 1.0]] * n_tied,
          dataset=[f"prompt_{i}" for i in range(n_default + n_tied)],
          max_steps=1,
          max_consecutive_filtered_groups=None,
          item_mutator=_fail_non_tied,
      )
      with self.assertRaisesRegex(
          RuntimeError,
          rf"Dropped {n_default} all-invalid groups since last admitted group"
          rf" \({n_tied} zero-variance also dropped",
      ):
        await asyncio.wait_for(
            program.run_async(self.mock_engine), timeout=10.0
        )
      self.assertLen(dispatched, n_default + n_tied)

    asyncio.run(_run())

  def test_dataset_exhausted_with_filtered_drops_logs_error(self):
    async def _run():
      program, _ = self._zero_variance_program(
          [],
          dataset=["prompt_0"],
          max_steps=1,
          max_consecutive_filtered_groups=5,
          item_mutator=lambda _, g: self._mark_infra_failed(
              g, statuses=(datatypes.TrajectoryStatus.CANCELLED,)
          ),
      )
      with self.assertLogs(level="ERROR") as logs:
        await asyncio.wait_for(
            program.run_async(self.mock_engine), timeout=10.0
        )
      self.assertTrue(
          any("0 committed groups" in msg for msg in logs.output),
          msg=f"Expected dataset exhaustion error log, got: {logs.output}",
      )

    asyncio.run(_run())

  def test_run_async_finally_resets_invalid_group_counters_on_error(self):
    async def _run():
      program, _ = self._zero_variance_program(
          [],
          dataset=["prompt_0", "prompt_1"],
          max_steps=1,
          max_consecutive_filtered_groups=2,
          item_mutator=lambda _, g: self._mark_infra_failed(g),
      )
      with self.assertRaisesRegex(
          RuntimeError, "Dropped 2 all-invalid groups in a row"
      ):
        await asyncio.wait_for(
            program.run_async(self.mock_engine), timeout=10.0
        )

      self.assertEmpty(program._filtered_drops.groups_by_reason)
      self.assertEqual(program._filtered_drops.trajectories, 0)
      self.assertEmpty(program._filtered_drops.trajectory_ids)
      self.assertEmpty(program._filtered_drops.consecutive_by_reason)

    asyncio.run(_run())

  def test_on_prompt_finished_tracks_skipped_non_admitted_dropped_and_completed(
      self,
  ):
    async def _run():
      finished: list[int] = []

      def _attach_prompt_idx(prompt_id, group):
        idx = int(prompt_id.removeprefix("prompt_"))
        for item in group:
          item.metadata["prompt_idx"] = idx

      self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)
      self.mock_engine.restored_checkpoint_metadata = {
          "resume_skip_count": 1,
          "committed_prompt_ids": ["prompt_1"],
          "skipped_prompt_ids": [],
      }
      program, dispatched = self._zero_variance_program(
          [[1.0, 1.0], [0.0, 1.0]],
          dataset=[f"prompt_{i}" for i in range(4)],
          max_steps=2,
          batch_size=1,
          max_staleness=0,
          item_mutator=_attach_prompt_idx,
          on_prompt_finished=finished.append,
      )
      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=10.0)
      # prompt_0 skipped on resume, prompt_1 rejected by dispatch_window as
      # already committed, prompt_2 dropped as zero-variance, prompt_3 scored.
      self.assertEqual(dispatched, ["prompt_2", "prompt_3"])
      self.assertEqual(finished, [0, 1, 2, 3])

      # Stale-group filtering also invokes on_prompt_finished.
      stale_group = _make_trajectory_group(prompt_id="prompt_4")
      _attach_prompt_idx("prompt_4", stale_group)
      program._on_raw_group_filtered(stale_group)
      self.assertEqual(finished, [0, 1, 2, 3, 4])

    asyncio.run(_run())

  def test_drop_zero_variance_groups_requires_train_and_completion_order(self):
    for kwargs in (
        {"group_order": rl_program.GroupOrder.PROMPT_ARRIVAL},
        {"mode": rl_program.Mode.EVAL},
    ):
      algo_cfg = dataclasses.replace(
          self.algo_config, drop_zero_variance_groups=True
      )
      with self.assertRaisesRegex(
          ValueError, "drop_zero_variance_groups requires"
      ):
        rl_program.StandardRLProgram(
            dataset=["p0"],
            algo_config=algo_cfg,
            rollout_temperature=0.9,
            rollout_returns_routed_experts=False,
            batch_config=self.batch_config,
            reward_fns=[lambda prompts, completions, **_: [1.0, 1.0]],
            **kwargs,
        )

  def test_window_advances_a_whole_batch_when_a_group_goes_missing(self):
    async def _run():
      program = self._window_program()

      # Only one of the batch's two prompts yielded a group the trainer could
      # consume: the other was dropped by the filter, or its rollouts never
      # completed.
      await program.scored_q.put(self._scored_item(0))
      await program.scored_q.close()

      await program.train_stage()

      # The window's lower edge moves by a batch, not by the number of groups
      # that happened to arrive, so a lost group cannot narrow it.
      self.assertEqual(program._step, 1)
      self.assertTrue(program.dispatch_window.is_released)

    asyncio.run(_run())

  def test_train_stage_updates_only_on_last_microbatch(self):
    class TwoMicrobatchAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0

      def feed(self, items):
        del items
        return iter([
            batch_assembly.AssembledBatch(
                payload="microbatch_0",
                is_final_batch=False,
                padding_stats=_padding_stats(),
            ),
            batch_assembly.AssembledBatch(
                payload="microbatch_1",
                is_final_batch=True,
                padding_stats=_padding_stats(),
            ),
        ])

      def flush(self):
        return iter(())

      def reset(self):
        pass

      def pack(self, items):
        del items
        return ["microbatch_0", "microbatch_1"]

    async def _run():
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=TwoMicrobatchAssembler(),
          sync_weights=False,
      )
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      await program.train_stage()

      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      self.assertEqual(
          [
              call.kwargs["apply_optimizer"]
              for call in self.mock_engine.train_step.call_args_list
          ],
          [False, True],
      )
      self.mock_engine.sync_weights.assert_not_called()

    asyncio.run(_run())

  def test_train_stage_pipelines_non_final_microbatch_with_next_packing_and_ref_kl(
      self,
  ):
    events: list[str] = []
    pack_threads: list[int] = []
    in_flight_train_steps = 0
    max_in_flight_train_steps = 0
    mb0_started = asyncio.Event()
    mb1_ref_scored = asyncio.Event()

    def _make_mb_payload(val: int) -> datatypes.RLTrainerPayload:
      return datatypes.RLTrainerPayload(
          prompt_ids=np.array([[val, val]], dtype=np.int32),
          prompt_mask=np.ones((1, 2), dtype=np.float32),
          completion_ids=np.array([[val + 10, val + 20]], dtype=np.int32),
          completion_mask=np.ones((1, 2), dtype=np.float32),
          advantages=np.ones((1, 2), dtype=np.float32),
      )

    class LazyPipelinedAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0
      groups_per_assembly_batch: int = 1

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        pack_threads.append(threading.get_ident())
        events.append("pack_mb0")
        yield batch_assembly.AssembledBatch(
            payload=_make_mb_payload(1),
            is_final_batch=False,
            padding_stats=_padding_stats(),
        )
        pack_threads.append(threading.get_ident())
        events.append("pack_mb1")
        yield batch_assembly.AssembledBatch(
            payload=_make_mb_payload(2),
            is_final_batch=True,
            padding_stats=_padding_stats(),
        )

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      nonlocal in_flight_train_steps, max_in_flight_train_steps
      self.algo_config.force_compute_kl = True
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=LazyPipelinedAssembler(),
          sync_weights=False,
      )

      async def _fake_per_token_logps(role, items, **kwargs):
        del role, kwargs
        mb_id = int(items.prompt_tokens[0, 0])
        if mb_id == 2:
          # mb0 train_step must already be in flight when mb1 is packed &
          # ref-scored!
          await asyncio.wait_for(mb0_started.wait(), timeout=2.0)
          self.assertEqual(in_flight_train_steps, 1)
          events.append("ref_mb1_during_train_mb0")
          mb1_ref_scored.set()
        else:
          events.append("ref_mb0")
        return np.array([[-0.1, -0.2]], dtype=np.float32)

      async def _fake_train_step(batch, *, apply_optimizer=True, **_):
        nonlocal in_flight_train_steps, max_in_flight_train_steps
        mb_id = int(batch.prompt_ids[0, 0])
        in_flight_train_steps += 1
        max_in_flight_train_steps = max(
            max_in_flight_train_steps, in_flight_train_steps
        )
        try:
          if mb_id == 1:
            self.assertFalse(apply_optimizer)
            events.append("train_mb0_start")
            mb0_started.set()
            await asyncio.wait_for(mb1_ref_scored.wait(), timeout=2.0)
            events.append("train_mb0_end")
            return None
          self.assertTrue(apply_optimizer)
          events.append("train_mb1")
          return {"updated": True}
        finally:
          in_flight_train_steps -= 1

      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_fake_per_token_logps
      )
      self.mock_engine.train_step = mock.AsyncMock(side_effect=_fake_train_step)
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      main_tid = threading.get_ident()
      await program.train_stage()

      # Both microbatch pack calls ran on worker threads (not the event loop
      # thread).
      self.assertLen(pack_threads, 2)
      for tid in pack_threads:
        self.assertNotEqual(tid, main_tid)
      # Bounded in-flight depth (<= _MAX_INFLIGHT_TRAIN_STEPS); in this test
      # mb_0's wake-up on mb1_ref_scored is scheduled before mb_1's task starts,
      # so mb_0 completes before mb_1 enters _fake_train_step.
      self.assertLessEqual(
          max_in_flight_train_steps, rl_program._MAX_INFLIGHT_TRAIN_STEPS
      )
      self.assertEqual(max_in_flight_train_steps, 1)
      # Verify mb1 packing (on worker thread) and reference scoring overlapped
      # with mb0 train_step (on event loop).
      self.assertEqual(events[:2], ["pack_mb0", "ref_mb0"])
      self.assertCountEqual(events[2:4], ["train_mb0_start", "pack_mb1"])
      self.assertEqual(
          events[4:],
          [
              "ref_mb1_during_train_mb0",
              "train_mb0_end",
              "train_mb1",
          ],
      )

    asyncio.run(_run())

  def test_train_stage_three_way_overlap_pack_reference_and_train(self):
    events: list[str] = []
    ref_mb0_started = threading.Event()
    mb1_packed = asyncio.Event()
    train_mb0_started = threading.Event()
    ref_mb1_started = threading.Event()
    mb2_packed = asyncio.Event()

    def _make_mb_payload(val: int) -> datatypes.RLTrainerPayload:
      return datatypes.RLTrainerPayload(
          prompt_ids=np.array([[val, val]], dtype=np.int32),
          prompt_mask=np.ones((1, 2), dtype=np.float32),
          completion_ids=np.array([[val + 10, val + 20]], dtype=np.int32),
          completion_mask=np.ones((1, 2), dtype=np.float32),
          advantages=np.ones((1, 2), dtype=np.float32),
      )

    class ThreeStageOverlapAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0
      groups_per_assembly_batch: int = 1

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        events.append("pack_mb0")
        yield batch_assembly.AssembledBatch(
            payload=_make_mb_payload(0),
            is_final_batch=False,
            padding_stats=_padding_stats(),
        )
        # Pack(mb_1) runs while Reference(mb_0) is already in flight.
        if not ref_mb0_started.wait(timeout=2.0):
          raise TimeoutError("Reference(mb_0) did not start before Pack(mb_1)")
        events.append("pack_mb1_during_ref_mb0")
        loop.call_soon_threadsafe(mb1_packed.set)
        yield batch_assembly.AssembledBatch(
            payload=_make_mb_payload(1),
            is_final_batch=False,
            padding_stats=_padding_stats(),
        )
        # Pack(mb_2) runs while BOTH Trainer(mb_0) and Reference(mb_1) are in
        # flight concurrently.
        if not train_mb0_started.wait(timeout=2.0):
          raise TimeoutError("Trainer(mb_0) did not start before Pack(mb_2)")
        if not ref_mb1_started.wait(timeout=2.0):
          raise TimeoutError("Reference(mb_1) did not start before Pack(mb_2)")
        events.append("pack_mb2_during_ref_mb1_and_train_mb0")
        loop.call_soon_threadsafe(mb2_packed.set)
        yield batch_assembly.AssembledBatch(
            payload=_make_mb_payload(2),
            is_final_batch=True,
            padding_stats=_padding_stats(),
        )

      def flush(self):
        return iter(())

      def reset(self):
        pass

    loop: asyncio.AbstractEventLoop

    async def _run():
      nonlocal loop
      loop = asyncio.get_running_loop()
      self.algo_config.force_compute_kl = True
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=ThreeStageOverlapAssembler(),
          sync_weights=False,
      )

      async def _fake_per_token_logps(role, items, **kwargs):
        del role, kwargs
        mb_id = int(items.prompt_tokens[0, 0])
        if mb_id == 0:
          events.append("ref_mb0_start")
          ref_mb0_started.set()
          await asyncio.wait_for(mb1_packed.wait(), timeout=2.0)
          events.append("ref_mb0_end")
        elif mb_id == 1:
          events.append("ref_mb1_start")
          ref_mb1_started.set()
          await asyncio.wait_for(mb2_packed.wait(), timeout=2.0)
          events.append("ref_mb1_end")
        else:
          events.append("ref_mb2")
        return np.array([[-0.1, -0.2]], dtype=np.float32)

      async def _fake_train_step(batch, *, apply_optimizer=True, **_):
        mb_id = int(batch.prompt_ids[0, 0])
        if mb_id == 0:
          self.assertFalse(apply_optimizer)
          events.append("train_mb0_start")
          train_mb0_started.set()
          await asyncio.wait_for(mb2_packed.wait(), timeout=2.0)
          events.append("train_mb0_end")
          return None
        if mb_id == 1:
          self.assertFalse(apply_optimizer)
          events.append("train_mb1")
          return None
        self.assertTrue(apply_optimizer)
        events.append("train_mb2")
        return {"updated": True}

      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_fake_per_token_logps
      )
      self.mock_engine.train_step = mock.AsyncMock(side_effect=_fake_train_step)
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      await program.train_stage()

      self.assertIn("pack_mb1_during_ref_mb0", events)
      self.assertIn("pack_mb2_during_ref_mb1_and_train_mb0", events)
      self.assertLess(
          events.index("ref_mb0_start"),
          events.index("pack_mb1_during_ref_mb0"),
      )
      self.assertLess(
          events.index("pack_mb1_during_ref_mb0"),
          events.index("ref_mb0_end"),
      )
      self.assertLess(
          events.index("train_mb0_start"),
          events.index("pack_mb2_during_ref_mb1_and_train_mb0"),
      )
      self.assertLess(
          events.index("ref_mb1_start"),
          events.index("pack_mb2_during_ref_mb1_and_train_mb0"),
      )
      self.assertLess(
          events.index("pack_mb2_during_ref_mb1_and_train_mb0"),
          events.index("ref_mb1_end"),
      )
      self.assertLess(
          events.index("pack_mb2_during_ref_mb1_and_train_mb0"),
          events.index("train_mb0_end"),
      )

    asyncio.run(_run())

  def test_train_stage_surfaces_pending_prep_error_while_waiting_for_next_group(
      self,
  ):
    class SingleMicrobatchPerGroupAssembler:
      num_generations: int = 2
      mini_batch_size: int = 2
      pad_id: int = 0
      groups_per_assembly_batch: int = 1
      _calls: int = 0

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        self._calls += 1
        yield batch_assembly.AssembledBatch(
            payload=datatypes.RLTrainerPayload(
                prompt_ids=np.array([[1, 2]], dtype=np.int32),
                prompt_mask=np.ones((1, 2), dtype=np.float32),
                completion_ids=np.array([[3, 4]], dtype=np.int32),
                completion_mask=np.ones((1, 2), dtype=np.float32),
                advantages=np.ones((1, 2), dtype=np.float32),
            ),
            is_final_batch=(self._calls == 2),
            padding_stats=_padding_stats(),
        )

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      self.batch_config.mini_batch_size = 2
      self.algo_config.force_compute_kl = True
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=SingleMicrobatchPerGroupAssembler(),
          sync_weights=False,
      )

      async def _failing_ref_logps(role, items, **kwargs):
        del role, items, kwargs
        await asyncio.sleep(0.01)
        raise RuntimeError("reference RPC failed on mb_0")

      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_failing_ref_logps
      )
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      # Only enqueue group 0 (not closing scored_q and never enqueueing group 1)
      # so `train_stage` blocks waiting for group 1 on `scored_q.get()`.
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      with self.assertRaisesRegex(RuntimeError, "reference RPC failed on mb_0"):
        await asyncio.wait_for(program.train_stage(), timeout=2.0)

    asyncio.run(_run())

  def test_train_stage_awaits_pending_train_before_sampler_trainer_agreement(
      self,
  ):
    events: list[str] = []
    mb0_started = asyncio.Event()

    def _make_agreement_payload(mb_idx: int) -> datatypes.RLTrainerPayload:
      return datatypes.RLTrainerPayload(
          prompt_ids=np.array([[mb_idx, mb_idx]], dtype=np.int32),
          prompt_mask=np.ones((1, 2), dtype=np.float32),
          completion_ids=np.array([[3, 4]], dtype=np.int32),
          completion_mask=np.ones((1, 2), dtype=np.float32),
          advantages=np.ones((1, 2), dtype=np.float32),
          old_per_token_logps=np.array([[-0.5, -0.2]], dtype=np.float32),
      )

    class TwoGroupPipelinedAssembler:
      num_generations: int = 2
      mini_batch_size: int = 2
      pad_id: int = 0
      groups_per_assembly_batch: int = 1
      _calls: int = 0

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        mb_idx = self._calls
        self._calls += 1
        is_final = self._calls == 2
        yield batch_assembly.AssembledBatch(
            payload=_make_agreement_payload(mb_idx),
            is_final_batch=is_final,
            padding_stats=_padding_stats(),
        )

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      self.batch_config.mini_batch_size = 2
      self.algo_config.use_rollout_logps = True
      self.algo_config.num_iterations = 2
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=TwoGroupPipelinedAssembler(),
          sync_weights=False,
      )

      async def _fake_train_step(batch, *, apply_optimizer=True, **_):
        del apply_optimizer
        mb_idx = int(batch.prompt_ids[0, 0])
        events.append(f"train_mb_{mb_idx}_start")
        if mb_idx == 0:
          mb0_started.set()
          await asyncio.sleep(0.02)
        events.append(f"train_mb_{mb_idx}_end")
        return {"updated": mb_idx == 1}

      async def _fake_per_token_logps(role, *, items, **kwargs):
        del kwargs
        self.assertEqual(role, datatypes.Role.ACTOR)
        events.append("actor_logps")
        return datatypes.LogprobsResponse(
            per_token_logps=np.full_like(
                items.completion_tokens, -0.5, dtype=np.float32
            ),
            model_version=1,
        )

      self.mock_engine.train_step = mock.AsyncMock(side_effect=_fake_train_step)
      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_fake_per_token_logps
      )
      program.engine = self.mock_engine

      for prompt_idx in range(2):
        items = []
        payloads = []
        for group_index in range(2):
          items.append(
              datatypes.TrajectoryItem(
                  group_index=group_index,
                  prompt_id=f"prompt_{prompt_idx}",
                  start_step=0,
                  traj={
                      **_scored_traj(),
                      "logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                  },
                  prompt_tokens=np.array([1, 2], dtype=np.int32),
                  completion_tokens=np.array([3, 4], dtype=np.int32),
              )
          )
          payloads.append(
              datatypes.RLTrainerPayload(
                  prompt_ids=np.array([1, 2], dtype=np.int32),
                  prompt_mask=np.ones(2, dtype=np.float32),
                  completion_ids=np.array([3, 4], dtype=np.int32),
                  completion_mask=np.ones(2, dtype=np.float32),
                  advantages=np.ones(2, dtype=np.float32),
                  old_per_token_logps=np.array([-0.1, -0.2], dtype=np.float32),
              )
          )
        await program.scored_q.put(
            rl_program.ScoredGroup(
                payloads=tuple(payloads),
                items=tuple(items),
                rewards=(1.0, 1.0),
            )
        )
      await program.scored_q.close()

      await program.train_stage()

      # Group 1's actor_logps must wait for Group 0's pending_train (mb_0) to
      # finish.
      self.assertEqual(
          events,
          [
              "actor_logps",
              "train_mb_0_start",
              "train_mb_0_end",
              "actor_logps",
              "train_mb_1_start",
              "train_mb_1_end",
          ],
      )

    asyncio.run(_run())

  def test_train_stage_cancels_pending_train_on_exception(self):
    mb0_started = threading.Event()
    mb0_cancelled = False

    class FailingSecondMicrobatchAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0
      groups_per_assembly_batch: int = 1

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        yield batch_assembly.AssembledBatch(
            payload="mb_0",
            is_final_batch=False,
            padding_stats=_padding_stats(),
        )
        if not mb0_started.wait(timeout=2.0):
          raise TimeoutError("mb0 train_step did not start in time")
        raise RuntimeError("packing failed on mb_1")

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      nonlocal mb0_cancelled
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=FailingSecondMicrobatchAssembler(),
          sync_weights=False,
      )

      async def _slow_train_step(batch, *, apply_optimizer=True, **_):
        nonlocal mb0_cancelled
        del batch, apply_optimizer
        try:
          mb0_started.set()
          await asyncio.sleep(10.0)
        except asyncio.CancelledError:
          mb0_cancelled = True
          raise

      self.mock_engine.train_step = mock.AsyncMock(side_effect=_slow_train_step)
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      with self.assertRaisesRegex(RuntimeError, "packing failed on mb_1"):
        await program.train_stage()
      self.assertTrue(mb0_cancelled)

    asyncio.run(_run())

  def test_train_stage_double_buffers_microbatch_dispatch_up_to_depth_2(self):
    events: list[str] = []
    in_flight_train_steps = 0
    max_in_flight_train_steps = 0
    mb1_started = asyncio.Event()

    class FourMicrobatchAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0
      groups_per_assembly_batch: int = 1

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        for mb_idx in range(4):
          events.append(f"pack_mb_{mb_idx}")
          yield batch_assembly.AssembledBatch(
              payload=f"mb_{mb_idx}",
              is_final_batch=(mb_idx == 3),
              padding_stats=_padding_stats(),
          )

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      nonlocal in_flight_train_steps, max_in_flight_train_steps
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda *_: 1.0],
          assembler=FourMicrobatchAssembler(),
          sync_weights=False,
      )

      async def _fake_train_step(batch, *, apply_optimizer=True, **_):
        nonlocal in_flight_train_steps, max_in_flight_train_steps
        mb_idx = int(batch.split("_")[1])
        in_flight_train_steps += 1
        max_in_flight_train_steps = max(
            max_in_flight_train_steps, in_flight_train_steps
        )
        events.append(f"train_mb_{mb_idx}_start")
        try:
          if mb_idx == 0:
            self.assertFalse(apply_optimizer)
            # mb_0 stays in-flight until mb_1 has already been dispatched!
            await asyncio.wait_for(mb1_started.wait(), timeout=2.0)
            await asyncio.sleep(0.01)
          elif mb_idx == 1:
            self.assertFalse(apply_optimizer)
            mb1_started.set()
            await asyncio.sleep(0.02)
          elif mb_idx == 2:
            self.assertFalse(apply_optimizer)
            await asyncio.sleep(0.01)
          else:
            self.assertTrue(apply_optimizer)
            await asyncio.sleep(0.01)
            return {"updated": True, "train_step": 1}
          return None
        finally:
          events.append(f"train_mb_{mb_idx}_end")
          in_flight_train_steps -= 1

      self.mock_engine.train_step = mock.AsyncMock(side_effect=_fake_train_step)
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      await program.train_stage()

      # Double-buffered bound: mb_1 starts while mb_0 is in-flight, and depth
      # never exceeds _MAX_INFLIGHT_TRAIN_STEPS == 2.
      self.assertEqual(max_in_flight_train_steps, 2)
      self.assertLess(
          events.index("train_mb_1_start"),
          events.index("train_mb_0_end"),
      )
      self.assertLess(
          events.index("train_mb_0_end"),
          events.index("train_mb_2_start"),
      )
      self.assertEqual(
          [events.index(f"train_mb_{i}_start") for i in range(4)],
          sorted(events.index(f"train_mb_{i}_start") for i in range(4)),
      )

    asyncio.run(_run())

  def test_train_stage_cancels_all_queued_pending_trains_on_exception(self):
    mb0_started = threading.Event()
    mb1_started = threading.Event()
    cancelled_mbs: list[str] = []

    class FailingThirdMicrobatchAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0
      groups_per_assembly_batch: int = 1

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        yield batch_assembly.AssembledBatch(
            payload="mb_0",
            is_final_batch=False,
            padding_stats=_padding_stats(),
        )
        if not mb0_started.wait(timeout=2.0):
          raise TimeoutError("mb0 train_step did not start in time")
        yield batch_assembly.AssembledBatch(
            payload="mb_1",
            is_final_batch=False,
            padding_stats=_padding_stats(),
        )
        if not mb1_started.wait(timeout=2.0):
          raise TimeoutError("mb1 train_step did not start in time")
        raise RuntimeError("packing failed on mb_2")

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda *_: 1.0],
          assembler=FailingThirdMicrobatchAssembler(),
          sync_weights=False,
      )

      async def _slow_train_step(batch, *, apply_optimizer=True, **_):
        del apply_optimizer
        try:
          if batch == "mb_0":
            mb0_started.set()
          elif batch == "mb_1":
            mb1_started.set()
          await asyncio.sleep(10.0)
        except asyncio.CancelledError:
          cancelled_mbs.append(batch)
          raise

      self.mock_engine.train_step = mock.AsyncMock(side_effect=_slow_train_step)
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      with self.assertRaisesRegex(RuntimeError, "packing failed on mb_2"):
        await program.train_stage()
      self.assertEqual(cancelled_mbs, ["mb_0", "mb_1"])

    asyncio.run(_run())

  def test_train_stage_policy_training_time_measures_non_overlapping_union(
      self,
  ):
    mb1_started = asyncio.Event()

    class TwoOverlappingMicrobatchAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0
      groups_per_assembly_batch: int = 1

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        yield batch_assembly.AssembledBatch(
            payload="mb_0",
            is_final_batch=False,
            padding_stats=_padding_stats(),
        )
        yield batch_assembly.AssembledBatch(
            payload="mb_1",
            is_final_batch=True,
            padding_stats=_padding_stats(),
        )

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda *_: 1.0],
          assembler=TwoOverlappingMicrobatchAssembler(),
          sync_weights=False,
      )

      clock = [100.0]

      def _fake_monotonic() -> float:
        return clock[0]

      async def _overlapping_train_step(batch, *, apply_optimizer=True, **_):
        del apply_optimizer
        if batch == "mb_0":
          # mb_0 starts at t=100.00s, overlaps with mb_1 starting at t=100.02s,
          # and finishes at t=100.08s (duration 0.08s).
          await asyncio.wait_for(mb1_started.wait(), timeout=2.0)
          clock[0] = 100.08
          return None
        # mb_1 starts at t=100.02s while mb_0 is in flight, and finishes at
        # t=100.12s (duration 0.10s; union of [100.00, 100.08] and
        # [100.02, 100.12] is 0.12s, strictly less than 0.08 + 0.10 = 0.18s).
        clock[0] = 100.02
        mb1_started.set()
        await asyncio.sleep(0)
        clock[0] = 100.12
        return {"updated": True}

      self.mock_engine.train_step = mock.AsyncMock(
          side_effect=_overlapping_train_step
      )
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )
      await program.scored_q.close()

      with mock.patch.object(
          rl_program.time, "monotonic", side_effect=_fake_monotonic
      ):
        await program.train_stage()

      # Both mb_0 (0.08 s) and mb_1 (0.10 s) run concurrently; the union of
      # [100.00, 100.08] and [100.02, 100.12] is 0.12 s (< 0.18 s sum).
      policy_time = program.metrics_logger.get_metric(
          "perf", "policy_training_time", "train"
      )
      self.assertAlmostEqual(policy_time, 0.12, places=6)

    asyncio.run(_run())

  def test_train_stage_streaming_padded_batch_assembler(self):
    async def _run():
      self.batch_config.mini_batch_size = 4
      padded_assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=4,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=4,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=padded_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      def _make_group(group_idx):
        payloads = []
        items = []
        for item_idx in range(2):
          payloads.append(
              datatypes.RLTrainerPayload(
                  prompt_ids=np.array([1, 2], dtype=np.int32),
                  prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
                  completion_ids=np.array([3, 4], dtype=np.int32),
                  completion_mask=np.array([1.0, 1.0], dtype=np.float32),
                  advantages=np.array([1.0, 1.0], dtype=np.float32),
              )
          )
          items.append(
              datatypes.TrajectoryItem(
                  group_index=item_idx,
                  prompt_id=f"prompt_{group_idx}",
                  start_step=0,
                  traj=_scored_traj(),
              )
          )
        return rl_program.ScoredGroup(
            payloads=tuple(payloads),
            items=tuple(items),
            rewards=(1.0, 1.0),
        )

      # Enqueue 4 groups of 2 rollouts each = 8 rollouts
      for g in range(4):
        await program.scored_q.put(_make_group(g))

      await program.train_stage()

      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      self.assertEqual(
          [
              call.kwargs["apply_optimizer"]
              for call in self.mock_engine.train_step.call_args_list
          ],
          [False, True],
      )
      self.assertEqual(program.last_step_result.num_microbatches, 2)
      self.assertEqual(program.last_step_result.num_rollouts, 8)

    asyncio.run(_run())

  def test_full_batch_contains_multiple_optimizer_updates_and_one_sync(self):
    async def _run():
      self.algo_config.num_generations = 2
      self.batch_config.mini_batch_size = 2
      self.mock_engine.train_step.side_effect = [
          "queued",
          {"train_step": 1},
          "queued",
          {"train_step": 2},
      ]
      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=2,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=2,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          batch_size=4,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=assembler,
          sync_weights=True,
      )
      program.engine = self.mock_engine

      for group_idx in range(4):
        payloads = []
        items = []
        for item_idx in range(2):
          payloads.append(
              datatypes.RLTrainerPayload(
                  prompt_ids=np.array([1, 2], dtype=np.int32),
                  prompt_mask=np.ones(2, dtype=np.float32),
                  completion_ids=np.array([3, 4], dtype=np.int32),
                  completion_mask=np.ones(2, dtype=np.float32),
                  advantages=np.ones(2, dtype=np.float32),
              )
          )
          items.append(
              datatypes.TrajectoryItem(
                  group_index=item_idx,
                  prompt_id=f"prompt_{group_idx}",
                  start_step=0,
                  traj=_scored_traj(),
              )
          )
        await program.scored_q.put(
            rl_program.ScoredGroup(
                payloads=tuple(payloads),
                items=tuple(items),
                rewards=(1.0, 1.0),
            )
        )

      await program.train_stage()

      self.assertEqual(
          [
              call.kwargs["apply_optimizer"]
              for call in self.mock_engine.train_step.call_args_list
          ],
          [False, True, False, True],
      )
      self.mock_engine.sync_weights.assert_called_once_with(
          role=datatypes.Role.ACTOR,
          min_retained_policy_version=None,
          min_policy_version=1,
          source_prepared=mock.ANY,
      )
      self.mock_engine.save_checkpoint.assert_called_once()
      checkpoint_metadata = self.mock_engine.save_checkpoint.call_args.kwargs[
          "metadata"
      ]
      self.assertEqual(checkpoint_metadata["step"], 2)
      self.assertEqual(checkpoint_metadata["global_step"], 1)
      self.assertEqual(checkpoint_metadata["policy_version"], 1)
      self.assertEqual(program.last_step_result.num_rollouts, 8)
      self.assertEqual(program.last_step_result.num_microbatches, 4)

    asyncio.run(_run())

  def test_full_batch_size_must_be_divisible_by_mini_batch_size(self):
    self.batch_config.mini_batch_size = 2
    with self.assertRaisesRegex(ValueError, "batch_size must be divisible"):
      self._create_program(batch_size=3)

  def test_train_stage_mid_step_dataset_exhaustion_flushes_and_saves_checkpoint(
      self,
  ):
    async def _run():
      self.algo_config.num_generations = 1
      self.batch_config.mini_batch_size = 4
      padded_assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=4,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=1,
          mini_batch_size=4,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=padded_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      def _make_item(group_idx):
        payload = datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1.0, 1.0], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
        )
        item = datatypes.TrajectoryItem(
            group_index=0,
            prompt_id=f"prompt_{group_idx}",
            start_step=0,
            traj=_scored_traj(),
        )
        return rl_program.ScoredGroup(
            payloads=(payload,), items=(item,), rewards=(1.0,)
        )

      # Only 3 groups available (3 rollouts) instead of mini_batch_size=4 (4 rollouts)
      # Since batch_size=4, feed() buffers all 3 without emitting.
      for g in range(3):
        await program.scored_q.put(_make_item(g))
      await program.scored_q.close()

      await program.train_stage()

      # Flushed and trained the partial microbatch with apply_optimizer=True
      self.assertEqual(self.mock_engine.train_step.call_count, 1)
      self.assertTrue(
          self.mock_engine.train_step.call_args_list[0].kwargs[
              "apply_optimizer"
          ]
      )
      # Checkpoint is executed on the flushed batch; metrics come from
      # train_step.
      self.mock_engine.get_metrics.assert_not_called()
      self.mock_engine.save_checkpoint.assert_called_once()
      self.assertEqual(program.last_step_result.num_microbatches, 1)
      self.assertEqual(program.last_step_result.num_rollouts, 3)

    asyncio.run(_run())

  def test_train_stage_mid_step_dataset_exhaustion_on_mini_batch_boundary_saves_checkpoint(
      self,
  ):
    async def _run():
      self.algo_config.num_generations = 1
      self.batch_config.mini_batch_size = 2
      padded_assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=2,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=1,
          mini_batch_size=2,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          batch_size=4,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=padded_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      def _make_item(group_idx):
        payload = datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1.0, 1.0], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
        )
        item = datatypes.TrajectoryItem(
            group_index=0,
            prompt_id=f"prompt_{group_idx}",
            start_step=0,
            traj=_scored_traj(),
        )
        return rl_program.ScoredGroup(
            payloads=(payload,), items=(item,), rewards=(1.0,)
        )

      # 2 groups available = exactly 1 mini-batch (mini_batch_size=2).
      # full_batch_size=4, so groups_consumed (2) < full_batch_size (4).
      # On the next iteration, queue is empty, flush() returns [], and
      # save_checkpoint must still be called.
      for g in range(2):
        await program.scored_q.put(_make_item(g))
      await program.scored_q.close()

      await program.train_stage()

      self.mock_engine.train_step.assert_called_once()
      self.assertTrue(
          self.mock_engine.train_step.call_args.kwargs["apply_optimizer"]
      )
      self.mock_engine.save_checkpoint.assert_called_once()
      checkpoint_metadata = self.mock_engine.save_checkpoint.call_args.kwargs[
          "metadata"
      ]
      self.assertEqual(checkpoint_metadata["step"], 1)
      self.assertEqual(checkpoint_metadata["global_step"], 1)
      self.assertEqual(checkpoint_metadata["num_rollouts"], 2)
      self.assertEqual(checkpoint_metadata["num_microbatches"], 1)

    asyncio.run(_run())

  def test_train_stage_save_checkpoint_handles_none_train_step(self):
    async def _run():
      self.algo_config.num_generations = 1
      self.batch_config.mini_batch_size = 1
      self.mock_engine.train_step.return_value = {"train_step": None}
      program = self._create_program(batch_size=1)
      program.engine = self.mock_engine

      payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1.0, 1.0], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
      )
      item = datatypes.TrajectoryItem(
          group_index=0,
          prompt_id="prompt_0",
          start_step=0,
          traj=_scored_traj(),
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=(payload,), items=(item,), rewards=(1.0,)
          )
      )
      await program.scored_q.close()

      await program.train_stage()

      self.mock_engine.save_checkpoint.assert_called_once()
      checkpoint_metadata = self.mock_engine.save_checkpoint.call_args.kwargs[
          "metadata"
      ]
      self.assertEqual(checkpoint_metadata["step"], 1)

    asyncio.run(_run())

  def test_train_stage_sequence_packed_final_batch_broken_down_into_multiple_microbatches(
      self,
  ):
    async def _run():
      self.algo_config.num_generations = 3
      self.batch_config.mini_batch_size = 1
      packed_assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=1,
          max_packed_len=16,
          pad_id=0,
          num_generations=3,
          mini_batch_size=1,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=packed_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      # Enqueue 1 prompt group with 3 rollouts of length 7 each (total 21 tokens > 16)
      payloads = []
      items = []
      for item_idx in range(3):
        payloads.append(
            datatypes.RLTrainerPayload(
                prompt_ids=np.array([1, 2, 3], dtype=np.int32),
                prompt_mask=np.ones(3, dtype=np.float32),
                completion_ids=np.array([4, 5, 6, 7], dtype=np.int32),
                completion_mask=np.ones(4, dtype=np.float32),
                advantages=np.ones(4, dtype=np.float32),
            )
        )
        items.append(
            datatypes.TrajectoryItem(
                group_index=item_idx,
                prompt_id="prompt_0",
                start_step=0,
                traj=_scored_traj(),
            )
        )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(payloads),
              items=tuple(items),
              rewards=(1.0, 1.0, 1.0),
          )
      )

      await program.train_stage()

      # Must break down into 2 microbatches: [apply_optimizer=False] and [apply_optimizer=True]
      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      self.assertEqual(
          [
              call.kwargs["apply_optimizer"]
              for call in self.mock_engine.train_step.call_args_list
          ],
          [False, True],
      )
      self.assertEqual(program.last_step_result.num_microbatches, 2)
      self.assertEqual(program.last_step_result.num_rollouts, 3)

    asyncio.run(_run())

  def test_train_stage_streaming_sequence_packed_across_input_batch_boundaries(
      self,
  ):
    async def _run():
      self.algo_config.num_generations = 2
      self.batch_config.mini_batch_size = 2
      packed_assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=1,
          max_packed_len=16,
          pad_id=0,
          num_generations=2,
          mini_batch_size=2,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=packed_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      def _make_group(group_idx, length):
        payloads = []
        items = []
        for item_idx in range(2):
          payloads.append(
              datatypes.RLTrainerPayload(
                  prompt_ids=np.full(1, group_idx + 1, dtype=np.int32),
                  prompt_mask=np.ones(1, dtype=np.float32),
                  completion_ids=np.full(
                      length - 1, group_idx + 1, dtype=np.int32
                  ),
                  completion_mask=np.ones(length - 1, dtype=np.float32),
                  advantages=np.ones(length - 1, dtype=np.float32),
              )
          )
          items.append(
              datatypes.TrajectoryItem(
                  group_index=item_idx,
                  prompt_id=f"prompt_{group_idx}",
                  start_step=0,
                  traj=_scored_traj(),
              )
          )
        return rl_program.ScoredGroup(
            payloads=tuple(payloads),
            items=tuple(items),
            rewards=(1.0, 1.0),
        )

      # Group 0: 2 items of 2 tokens = 4 tokens
      await program.scored_q.put(_make_group(0, length=2))
      # Group 1: 2 items of 3 tokens = 6 tokens
      await program.scored_q.put(_make_group(1, length=3))

      await program.train_stage()

      # Combined into 1 packed sequence (4 + 6 = 10 tokens <= 16)
      self.assertEqual(self.mock_engine.train_step.call_count, 1)
      self.assertTrue(
          self.mock_engine.train_step.call_args_list[0].kwargs[
              "apply_optimizer"
          ]
      )
      self.assertEqual(program.last_step_result.num_microbatches, 1)
      self.assertEqual(program.last_step_result.num_rollouts, 4)

    asyncio.run(_run())

  def test_train_stage_sequence_packed_with_batch_size_greater_than_one(self):
    async def _run():
      self.batch_config.train_micro_batch_size = 2
      self.algo_config.num_generations = 2
      self.batch_config.mini_batch_size = 2
      packed_assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=2,
          max_packed_len=16,
          pad_id=0,
          num_generations=2,
          mini_batch_size=2,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=packed_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      def _make_group(prompt_id, length):
        payloads = []
        items = []
        for idx in range(2):
          payloads.append(
              datatypes.RLTrainerPayload(
                  prompt_ids=np.full(1, idx + 1, dtype=np.int32),
                  prompt_mask=np.ones(1, dtype=np.float32),
                  completion_ids=np.full(length - 1, idx + 1, dtype=np.int32),
                  completion_mask=np.ones(length - 1, dtype=np.float32),
                  advantages=np.ones(length - 1, dtype=np.float32),
              )
          )
          items.append(
              datatypes.TrajectoryItem(
                  group_index=idx,
                  prompt_id=prompt_id,
                  start_step=0,
                  traj=_scored_traj(),
              )
          )
        return rl_program.ScoredGroup(
            payloads=tuple(payloads),
            items=tuple(items),
            rewards=(1.0, 1.0),
        )

      # Each item has 10 tokens. Since 10 + 10 = 20 > 16, each item requires its own bin.
      # 4 items -> 4 bins.
      # With batch_size=2, these 4 bins form 2 microbatches of shape [2, 16].
      await program.scored_q.put(_make_group("prompt_0", length=10))
      await program.scored_q.put(_make_group("prompt_1", length=10))

      await program.train_stage()

      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      calls = self.mock_engine.train_step.call_args_list
      # Microbatch 0: batch_size=2, apply_optimizer=False
      mb0 = calls[0].args[0]
      self.assertEqual(mb0.completion_ids.shape, (2, 16))
      self.assertFalse(calls[0].kwargs["apply_optimizer"])
      self.assertTrue(calls[0].kwargs["accumulate_gradients"])
      # Microbatch 1: batch_size=2, apply_optimizer=True
      mb1 = calls[1].args[0]
      self.assertEqual(mb1.completion_ids.shape, (2, 16))
      self.assertTrue(calls[1].kwargs["apply_optimizer"])
      self.assertTrue(calls[1].kwargs["accumulate_gradients"])

      self.assertEqual(program.last_step_result.num_microbatches, 2)
      self.assertEqual(program.last_step_result.num_rollouts, 4)

    asyncio.run(_run())

  def test_train_stage_sequence_packed_pads_trailing_microbatch_to_batch_size(
      self,
  ):
    async def _run():
      self.batch_config.train_micro_batch_size = 2
      self.algo_config.num_generations = 3
      self.batch_config.mini_batch_size = 1
      packed_assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=2,
          max_packed_len=16,
          pad_id=0,
          num_generations=3,
          mini_batch_size=1,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=packed_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      # 3 items of 10 tokens each. Each requires its own bin.
      # 3 bins with batch_size=2 produces:
      # Microbatch 0: 2 bins (shape [2, 16])
      # Microbatch 1: 1 bin + 1 zero-padded trailing row (shape [2, 16])
      payloads = []
      items = []
      for idx in range(3):
        payloads.append(
            datatypes.RLTrainerPayload(
                prompt_ids=np.full(1, idx + 1, dtype=np.int32),
                prompt_mask=np.ones(1, dtype=np.float32),
                completion_ids=np.full(9, idx + 1, dtype=np.int32),
                completion_mask=np.ones(9, dtype=np.float32),
                advantages=np.ones(9, dtype=np.float32),
            )
        )
        items.append(
            datatypes.TrajectoryItem(
                group_index=idx,
                prompt_id="prompt_0",
                start_step=0,
                traj=_scored_traj(),
            )
        )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(payloads),
              items=tuple(items),
              rewards=(1.0, 1.0, 1.0),
          )
      )

      await program.train_stage()

      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      calls = self.mock_engine.train_step.call_args_list
      mb0 = calls[0].args[0]
      mb1 = calls[1].args[0]
      self.assertEqual(mb0.completion_ids.shape, (2, 16))
      self.assertEqual(mb1.completion_ids.shape, (2, 16))

      # Trailing row in mb1 is zero-padded
      self.assertTrue(np.all(mb1.segment_ids[1] == 0))
      self.assertTrue(np.all(mb1.completion_mask[1] == 0.0))
      self.assertTrue(np.all(mb1.completion_ids[1] == 0))

      self.assertEqual(program.last_step_result.num_microbatches, 2)
      self.assertEqual(program.last_step_result.num_rollouts, 3)

    asyncio.run(_run())

  def test_train_stage_logs_prompt_ids(self):
    class TwoMicrobatchAssembler:
      num_generations: int = 2
      mini_batch_size: int = 1
      pad_id: int = 0
      groups_per_assembly_batch: int = 1

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        return iter([
            batch_assembly.AssembledBatch(
                payload="microbatch_0",
                is_final_batch=False,
                padding_stats=_padding_stats(),
                trajectory_ids=("traj_prompt_0_g0",),
            ),
            batch_assembly.AssembledBatch(
                payload="microbatch_1",
                is_final_batch=True,
                padding_stats=_padding_stats(),
                trajectory_ids=("traj_prompt_0_g1",),
            ),
        ])

      def flush(self):
        return iter(())

      def reset(self):
        pass

      def pack(self, items):
        del items
        return ["microbatch_0", "microbatch_1"]

    async def _run():
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=TwoMicrobatchAssembler(),
          sync_weights=False,
      )
      program.engine = self.mock_engine

      items = tuple(
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj=_scored_traj(),
          )
          for group_index in range(2)
      )
      await program.scored_q.put(
          rl_program.ScoredGroup(
              payloads=tuple(
                  self.mock_create_trainer_payloads.return_value[:2]
              ),
              items=items,
              rewards=(1.0, 1.0),
          )
      )

      with self.assertLogs(level="INFO") as logs:
        await program.train_stage()

      self.assertTrue(
          any(
              "Packed 1 trajectories into microbatch: [traj_prompt_0_g0]" in log
              for log in logs.output
          )
      )
      self.assertTrue(
          any(
              "Packed 1 trajectories into microbatch: [traj_prompt_0_g1]" in log
              for log in logs.output
          )
      )

    asyncio.run(_run())

  def test_train_stage_logs_multi_group_packed_microbatch(self):
    async def _run():
      self.algo_config.num_generations = 2
      self.batch_config.mini_batch_size = 2
      padded_assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=4,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=2,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=padded_assembler,
          sync_weights=False,
      )
      program.engine = self.mock_engine

      def _make_group(group_idx):
        payloads = []
        items = []
        for item_idx in range(2):
          payloads.append(
              datatypes.RLTrainerPayload(
                  prompt_ids=np.array([1, 2], dtype=np.int32),
                  prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
                  completion_ids=np.array([3, 4], dtype=np.int32),
                  completion_mask=np.array([1.0, 1.0], dtype=np.float32),
                  advantages=np.array([1.0, 1.0], dtype=np.float32),
              )
          )
          items.append(
              datatypes.TrajectoryItem(
                  group_index=item_idx,
                  prompt_id=f"prompt_{group_idx}",
                  start_step=0,
                  traj=_scored_traj(),
              )
          )
        return rl_program.ScoredGroup(
            payloads=tuple(payloads),
            items=tuple(items),
            rewards=(1.0, 1.0),
        )

      # Group 0: 2 items
      await program.scored_q.put(_make_group(0))
      # Group 1: 2 items
      await program.scored_q.put(_make_group(1))

      with self.assertLogs(level="INFO") as logs:
        await program.train_stage()

      self.assertTrue(
          any(
              "Packed 4 trajectories into microbatch: [traj_prompt_0_g0,"
              " traj_prompt_0_g1, traj_prompt_1_g0, traj_prompt_1_g1]"
              in log
              for log in logs.output
          )
      )

    asyncio.run(_run())

  def test_stage_exception_aborts_queue_and_propagates(self):
    class FailingProgram(rl_program.StandardRLProgram):

      async def rollout_dispatch_stage(self, train_dataset=None):
        del train_dataset
        raise RuntimeError("Rollout worker cluster down!")

    async def _run():
      self.algo_config.reward_mode = "env"
      prog = FailingProgram(
          dataset=["prompt"],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          assembler=self.assembler,
      )
      with self.assertRaises(RuntimeError) as cm:
        await prog.run_async(self.mock_engine)
      self.assertIn("Rollout worker cluster down!", str(cm.exception))

    asyncio.run(_run())

  def test_run_synchronous_entry_point(self):
    _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
    program = self._create_program(
        reward_fns=[lambda prompts, completions, **_: [2.0] * len(prompts)],
        dataset=["sync_prompt"],
    )

    program.run(self.mock_engine)

    self.assertEqual(program.step, 1)
    self.assertIsNotNone(program.last_step_result)
    self.assertEqual(program.last_step_result.num_rollouts, 2)
    self.assertEqual(program.last_step_result.reward_mean, 2.0)

  def test_run_with_existing_running_loop(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program(dataset=["async_prompt"])

      program.run(self.mock_engine)
      self.assertIsNotNone(program._bg_task)
      await program._bg_task
      self.assertEqual(program.step, 1)

    asyncio.run(_run())

  def test_missing_dataset_raises_value_error(self):
    async def _run():
      self.algo_config.reward_mode = "env"
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          assembler=self.assembler,
      )
      program.engine = self.mock_engine
      with self.assertRaises(ValueError) as cm:
        await program.run_async(self.mock_engine)
      self.assertIn("requires a dataset", str(cm.exception))

    asyncio.run(_run())

  def test_prompt_dictionary_id_and_group_extraction(self):
    async def _run():
      _set_mock_poll_batches(
          self.mock_engine,
          _make_trajectory_group(prompt_id="custom_p0"),
      )
      dict_item = {
          "prompt_id": "custom_p0",
          "data": "test",
      }
      program = self._create_program(dataset=[dict_item])

      await program.run_async(self.mock_engine)

      self.mock_engine.dispatch_rollouts.assert_called_once_with(
          [{
              **dict_item,
              "max_response_length": 1024,
              "metadata": {
                  "prompt_idx": 0,
                  "batch_idx": 0,
                  "intra_batch_idx": 0,
              },
          }],
          num_generations=2,
          policy_version=0,
      )

    asyncio.run(_run())

  def test_prompt_id_and_group_index_propagation_end_to_end(self):
    """Verifies that prompt_id and group_index are automatically built and propagated:

    1. Raw dataset string prompt (without manual prompt_id) -> RLProgram builds
    prompt_0
    2. Engine dispatch -> assigns group_index (0, 1) and creates deterministic
    request_ids
    3. Rollout worker -> creates RolloutResponse inheriting prompt_id and
    group_index
    4. Queue manager -> groups by prompt_0, delivers complete group
    5. Reward function -> receives items with prompt_id='prompt_0' and
    group_index=(0, 1)
    6. Batch assembly -> receives reconstructed items with prompt_id and
    group_index preserved
    7. Trainer step -> executed with batch
    """

    async def _run():
      mock_rollout = _MockWorkerHandle(role=datatypes.Role.ROLLOUT)
      mock_actor = _MockWorkerHandle(role=datatypes.Role.ACTOR)
      mock_coordinator = mock.MagicMock()
      mock_coordinator.sync = mock.AsyncMock(
          return_value=mock.MagicMock(policy_version=1)
      )
      engine = _make_engine(
          rollout_workers=[mock_rollout],
          trainer_workers={datatypes.Role.ACTOR: mock_actor},
          weight_sync_coordinator=mock_coordinator,
      )

      # 1. Raw prompt dataset (prompt_id not preconfigured; built automatically by program)
      dataset = ["What is 2+2?"]

      # 2. Track items observed in reward_fn
      observed_in_reward = []

      def tracking_reward_fn(
          prompts: Sequence[str],
          completions: Sequence[str],
          prompt_id: Sequence[str],
          group_index: Sequence[int],
          **kwargs: Any,
      ) -> list[float]:
        del prompts, completions, kwargs
        for pid, gidx in zip(prompt_id, group_index):
          observed_in_reward.append({
              "prompt_id": pid,
              "group_index": gidx,
          })
        return [1.0] * len(prompt_id)

      # 3. Track items passed to algo.create_trainer_payloads
      passed_to_algo = []

      def tracking_create_payloads(step_items, **kwargs):
        del kwargs
        for it in step_items:
          passed_to_algo.append({
              "prompt_id": it.prompt_id,
              "group_index": it.group_index,
          })
        mock_p = datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1, 1], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1, 1], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
        )
        return [mock_p, mock_p]

      self.mock_create_trainer_payloads.side_effect = tracking_create_payloads

      program = self._create_program(
          dataset=dataset,
          reward_fns=[tracking_reward_fn],
          max_steps=1,
          rollout_temperature=1.0,
      )

      await program.run_async(engine)

      # 4. Verify RolloutRequests dispatched to worker
      self.assertEqual(len(mock_rollout.dispatched_requests), 2)
      req_0 = mock_rollout.dispatched_requests[0][3]["requests"][0]
      req_1 = mock_rollout.dispatched_requests[1][3]["requests"][0]
      self.assertEqual(req_0.prompt_id, "prompt_0")
      self.assertEqual(req_0.group_index, 0)
      self.assertEqual(req_0.request_id, "req_prompt_0_g0_v0")
      self.assertEqual(req_1.prompt_id, "prompt_0")
      self.assertEqual(req_1.group_index, 1)
      self.assertEqual(req_1.request_id, "req_prompt_0_g1_v0")

      # 5. Verify items observed in reward_fn
      self.assertEqual(
          observed_in_reward,
          [
              {"prompt_id": "prompt_0", "group_index": 0},
              {"prompt_id": "prompt_0", "group_index": 1},
          ],
      )

      # 6. Verify items passed to payload_builder.create_trainer_payloads
      self.assertEqual(
          passed_to_algo,
          [
              {"prompt_id": "prompt_0", "group_index": 0},
              {"prompt_id": "prompt_0", "group_index": 1},
          ],
      )

      # 7. Verify trainer step executed
      self.assertEqual(mock_actor.train_step_count, 1)

    asyncio.run(_run())

  def test_multi_group_mini_batch_gradient_accumulation(self):
    async def _run():
      self.batch_config.mini_batch_size = 2
      _set_mock_poll_batches(
          self.mock_engine,
          _make_trajectory_group("prompt_0"),
          _make_trajectory_group("prompt_1"),
      )
      assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=1,
          num_generations=2,
          mini_batch_size=2,
          max_packed_len=8,
      )
      program = self._create_program(dataset=["p0", "p1"], assembler=assembler)

      await program.run_async(self.mock_engine)

      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      calls = self.mock_engine.train_step.call_args_list
      # First group: accumulate_gradients=True, apply_optimizer=False
      self.assertTrue(calls[0].kwargs["accumulate_gradients"])
      self.assertFalse(calls[0].kwargs["apply_optimizer"])
      # Second group: accumulate_gradients=True, apply_optimizer=True
      self.assertTrue(calls[1].kwargs["accumulate_gradients"])
      self.assertTrue(calls[1].kwargs["apply_optimizer"])
      self.assertEqual(program.last_step_result.num_rollouts, 4)
      self.assertEqual(program.last_step_result.num_microbatches, 2)

    asyncio.run(_run())

  def test_multi_group_sequence_packed_with_batch_size_greater_than_one(self):
    async def _run():
      self.batch_config.train_micro_batch_size = 2
      self.batch_config.mini_batch_size = 2
      _set_mock_poll_batches(
          self.mock_engine,
          _make_trajectory_group("prompt_0"),
          _make_trajectory_group("prompt_1"),
      )
      assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=2,
          num_generations=2,
          mini_batch_size=2,
          max_packed_len=8,
      )
      program = self._create_program(dataset=["p0", "p1"], assembler=assembler)

      await program.run_async(self.mock_engine)

      # 2 groups of 8 tokens each form 2 bins. With batch_size=2, they form 1 microbatch of shape [2, 8].
      self.assertEqual(self.mock_engine.train_step.call_count, 1)
      calls = self.mock_engine.train_step.call_args_list
      self.assertEqual(calls[0].args[0].completion_ids.shape, (2, 8))
      self.assertTrue(calls[0].kwargs["accumulate_gradients"])
      self.assertTrue(calls[0].kwargs["apply_optimizer"])
      self.assertEqual(program.last_step_result.num_rollouts, 4)
      self.assertEqual(program.last_step_result.num_microbatches, 1)

    asyncio.run(_run())

  def test_reference_kl_logprobs_scoring_in_train_stage(self):
    async def _run():
      self.algo_config.force_compute_kl = True
      mock_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.ones((1, 2), dtype=np.float32),
          completion_ids=np.array([[3, 4]], dtype=np.int32),
          completion_mask=np.ones((1, 2), dtype=np.float32),
          advantages=np.ones((1, 2), dtype=np.float32),
          completion_attention_mask=np.array([[True, False]]),
          ref_per_token_logps=None,
          old_per_token_logps=None,
          routed_experts=np.ones((1, 4, 2, 2), dtype=np.int16),
      )
      self.assembler.feed = mock.MagicMock(
          side_effect=lambda _: iter([
              batch_assembly.AssembledBatch(
                  payload=mock_payload,
                  is_final_batch=True,
                  padding_stats=_padding_stats(),
                  trajectory_ids=(),
              )
          ])
      )
      self.mock_engine.per_token_logps = mock.AsyncMock(
          return_value=np.array([[-0.1, -0.2]], dtype=np.float32)
      )

      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program(dataset=["prompt_0"])

      await program.run_async(self.mock_engine)

      self.mock_engine.per_token_logps.assert_called_once()
      call = self.mock_engine.per_token_logps.call_args
      self.assertEqual(call.args, (datatypes.Role.REFERENCE,))
      self.assertEqual(set(call.kwargs), {"items"})
      sent_req = call.kwargs["items"]
      self.assertIsInstance(sent_req, datatypes.LogprobsRequest)
      self.assertEqual(sent_req.temperature, 0.9)
      np.testing.assert_array_equal(
          sent_req.prompt_tokens, mock_payload.prompt_ids
      )
      np.testing.assert_array_equal(
          sent_req.completion_tokens, mock_payload.completion_ids
      )
      # Length-based validity reaches the reference scorer.
      np.testing.assert_array_equal(
          sent_req.token_mask, [[True, True, True, False]]
      )
      self.assertIsNone(sent_req.routed_experts)
      self.assertEqual(program.step, 1)

    asyncio.run(_run())

  def test_reference_kl_logprobs_forwards_temperature_in_train_stage(self):
    async def _run():
      self.algo_config.force_compute_kl = True
      mock_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.ones((1, 2), dtype=np.float32),
          completion_ids=np.array([[3, 4]], dtype=np.int32),
          completion_mask=np.ones((1, 2), dtype=np.float32),
          advantages=np.ones((1, 2), dtype=np.float32),
          ref_per_token_logps=None,
          old_per_token_logps=None,
      )
      self.assembler.feed = mock.MagicMock(
          side_effect=lambda _: iter([
              batch_assembly.AssembledBatch(
                  payload=mock_payload,
                  is_final_batch=True,
                  padding_stats=_padding_stats(),
                  trajectory_ids=(),
              )
          ])
      )
      self.mock_engine.per_token_logps = mock.AsyncMock(
          return_value=np.array([[-0.1, -0.2]], dtype=np.float32)
      )

      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program(
          dataset=["prompt_0"],
          rollout_temperature=0.6,
      )

      await program.run_async(self.mock_engine)

      self.mock_engine.per_token_logps.assert_called_once()
      call = self.mock_engine.per_token_logps.call_args
      self.assertEqual(call.args, (datatypes.Role.REFERENCE,))
      self.assertEqual(set(call.kwargs), {"items"})
      sent_req = call.kwargs["items"]
      self.assertIsInstance(sent_req, datatypes.LogprobsRequest)
      self.assertEqual(sent_req.temperature, 0.6)
      np.testing.assert_array_equal(
          sent_req.prompt_tokens, mock_payload.prompt_ids
      )
      np.testing.assert_array_equal(
          sent_req.completion_tokens, mock_payload.completion_ids
      )
      self.assertEqual(program.step, 1)

    asyncio.run(_run())

  async def _run_toy_reference_kl_program(
      self,
      *,
      batch_config: batch_assembly.BatchConfig,
  ):
    self.mock_create_trainer_payloads.side_effect = (
        self._orig_create_trainer_payloads
    )
    config = test_common.ModelConfig(vocab_size=32, num_layers=2)
    actor_model = test_common.ToyTransformer(config=config, rngs=nnx.Rngs(42))
    ref_model = test_common.ToyTransformer(config=config, rngs=nnx.Rngs(42))

    ref_worker = exp_inference_worker.InferenceWorker(
        rl_inference_worker.InferenceWorker({"reference": ref_model}),
        worker_id="ref_0",
        pad_id=0,
        eos_id=2,
    )
    ref_worker.initialize()
    ref_worker.start()

    algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        num_iterations=1,
        beta=0.04,
        kl_loss_mode="low_var_kl",
        use_rollout_logps=False,
        reward_mode="env",
    )

    async def _score_ref(role, items):
      self.assertEqual(role, datatypes.Role.REFERENCE)
      return ref_worker.per_token_logps(items)

    trained_batches: list[datatypes.RLTrainerPayload] = []

    async def _capture_train_step(batch, **kwargs):
      del kwargs
      trained_batches.append(batch)
      return "step_done"

    self.mock_engine.per_token_logps = mock.AsyncMock(side_effect=_score_ref)
    self.mock_engine.train_step = mock.AsyncMock(
        side_effect=_capture_train_step
    )
    group = [
        datatypes.TrajectoryItem(
            prompt_id="prompt_0",
            group_index=idx,
            start_step=0,
            traj={
                "policy_versions": [0],
                "trajectory_reward": reward,
                "status": datatypes.TrajectoryStatus.SUCCEEDED,
                "prompt_tokens": np.array([3, 4], dtype=np.int32),
                "conversation_tokens": np.array(comp_tokens, dtype=np.int32),
                "conversation_masks": np.ones(3, dtype=np.float32),
                "conversation_text": [
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"},
                ],
            },
            prompt_tokens=np.array([3, 4], dtype=np.int32),
            completion_tokens=np.array(comp_tokens, dtype=np.int32),
            action_mask=np.ones(3, dtype=np.float32),
        )
        for idx, (reward, comp_tokens) in enumerate(
            [(1.0, [5, 6, 7]), (0.0, [8, 9, 10])]
        )
    ]
    _set_mock_poll_batches(self.mock_engine, group)

    program = rl_program.StandardRLProgram(
        algo_config=algo_config,
        dataset=["prompt_0"],
        max_steps=1,
        rollout_temperature=0.7,
        rollout_returns_routed_experts=False,
        batch_size=1,
        batch_config=batch_config,
        sync_weights=False,
    )
    await program.run_async(self.mock_engine)
    program.close()
    return trained_batches, program.algo_config, actor_model, ref_worker

  def test_reference_kl_logprobs_temperature_matches_actor_kl_term(self):
    async def _run():
      trained_batches, algo_config, actor_model, ref_worker = (
          await self._run_toy_reference_kl_program(
              batch_config=batch_assembly.BatchConfig(
                  pad_id=0,
                  max_prompt_length=4,
                  max_response_length=4,
                  mini_batch_size=1,
                  train_micro_batch_size=2,
              ),
          )
      )
      self.assertLen(trained_batches, 1)
      loss_fn = function_registry.get_policy_loss_fn(algo_config.policy_loss_fn)
      gen_input_fn = algo_core.build_gen_model_input_fn(
          algo_config, pad_id=0, eos_id=2
      )

      # Post-fix: train_stage forwards temperature=0.7 to Role.REFERENCE, so
      # identical actor & reference weights yield zero KL divergence.
      loss_out_matched = loss_fn(
          actor_model, **gen_input_fn(trained_batches[0])
      )
      kl_matched = float(loss_out_matched.aux_metrics["kl"].compute())
      kl_loss_matched = float(loss_out_matched.aux_metrics["kl_loss"].compute())
      self.assertAlmostEqual(kl_matched, 0.0, places=5)
      self.assertAlmostEqual(kl_loss_matched, 0.0, places=5)

      # Pre-fix regression check: scoring Role.REFERENCE with temperature=1.0
      # instead of the program's temperature (0.7) produces a spurious
      # positive KL even when actor and reference weights are identical.
      unmatched_ref_logps = ref_worker.per_token_logps(
          datatypes.LogprobsRequest(
              prompt_tokens=trained_batches[0].prompt_ids,
              completion_tokens=trained_batches[0].completion_ids,
              temperature=1.0,
          )
      )
      unmatched_batch = batch_assembly.with_ref_per_token_logps(
          trained_batches[0], unmatched_ref_logps
      )
      loss_out_unmatched = loss_fn(actor_model, **gen_input_fn(unmatched_batch))
      kl_unmatched = float(loss_out_unmatched.aux_metrics["kl"].compute())
      self.assertGreater(kl_unmatched, 1e-2)

    asyncio.run(_run())

  def test_reference_kl_logprobs_sequence_packed_matches_actor_kl_term(self):
    async def _run():
      trained_batches, algo_config, actor_model, _ = (
          await self._run_toy_reference_kl_program(
              batch_config=batch_assembly.BatchConfig(
                  pad_id=0,
                  max_seq_tokens_per_device=12,
                  max_prompt_length=4,
                  max_response_length=4,
                  mini_batch_size=1,
                  train_micro_batch_size=1,
              ),
          )
      )
      self.assertLen(trained_batches, 1)
      packed_batch = trained_batches[0]
      self.assertEqual(packed_batch.prompt_ids.shape, (1, 0))
      self.assertEqual(packed_batch.completion_ids.shape, (1, 12))
      self.assertIsNotNone(packed_batch.segment_ids)
      self.assertIsNotNone(packed_batch.segment_positions)
      # Both trajectories (5 tokens each) pack into row 0 as segments 1 and 2.
      self.assertIn(1, packed_batch.segment_ids[0])
      self.assertIn(2, packed_batch.segment_ids[0])

      loss_fn = function_registry.get_policy_loss_fn(algo_config.policy_loss_fn)
      gen_input_fn = algo_core.build_gen_model_input_fn(
          algo_config, pad_id=0, eos_id=2
      )
      loss_out_matched = loss_fn(actor_model, **gen_input_fn(packed_batch))
      kl_matched = float(loss_out_matched.aux_metrics["kl"].compute())
      kl_loss_matched = float(loss_out_matched.aux_metrics["kl_loss"].compute())
      self.assertAlmostEqual(kl_matched, 0.0, places=5)
      self.assertAlmostEqual(kl_loss_matched, 0.0, places=5)

    asyncio.run(_run())

  def test_critique_stage_offloads_create_trainer_payloads_to_worker_thread(
      self,
  ):
    async def _run():
      loop_thread_id = threading.get_ident()
      payload_thread_ids: list[int] = []
      orig_create = self.mock_create_trainer_payloads.side_effect

      def _recording_create_payloads(group, rewards=None, **kwargs):
        del rewards, kwargs
        payload_thread_ids.append(threading.get_ident())
        return [
            datatypes.RLTrainerPayload(
                prompt_ids=np.array([1, 2], dtype=np.int32),
                prompt_mask=np.ones(2, dtype=np.float32),
                completion_ids=np.array([3, 4], dtype=np.int32),
                completion_mask=np.ones(2, dtype=np.float32),
                advantages=np.ones(2, dtype=np.float32),
            )
            for _ in group
        ]

      self.mock_create_trainer_payloads.side_effect = _recording_create_payloads
      try:
        _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
        program = self._create_program(dataset=["prompt_0"])
        await program.run_async(self.mock_engine)
      finally:
        self.mock_create_trainer_payloads.side_effect = orig_create

      self.assertLen(payload_thread_ids, 1)
      self.assertNotEqual(payload_thread_ids[0], loop_thread_id)

    asyncio.run(_run())

  def test_reference_kl_raises_type_error_for_invalid_microbatch(self):
    async def _run():
      self.algo_config.force_compute_kl = True
      # Returning a raw dict instead of RLTrainerPayload
      self.assembler.feed = mock.MagicMock(
          side_effect=lambda _: iter([
              batch_assembly.AssembledBatch(
                  payload={"raw": "batch"},  # pyrefly: ignore[bad-argument-type]
                  is_final_batch=True,
                  padding_stats=_padding_stats(),
                  trajectory_ids=(),
              )
          ])
      )
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program(dataset=["prompt_0"])

      with self.assertRaises(TypeError) as cm:
        await program.run_async(self.mock_engine)
      self.assertIn("Reference KL requires an assembler", str(cm.exception))

    asyncio.run(_run())

  def test_run_async_handles_early_dispatch_completion(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      program = self._create_program()
      await program.run_async(self.mock_engine)
      self.assertEqual(program.step, 1)

    asyncio.run(_run())

  def test_run_async_propagates_train_stage_exception(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      self.mock_engine.train_step.side_effect = RuntimeError(
          "Training worker OOM"
      )
      program = self._create_program(max_steps=1)

      with self.assertRaises(RuntimeError) as cm:
        await program.run_async(self.mock_engine)
      self.assertIn("Training worker OOM", str(cm.exception))

    asyncio.run(_run())

  def test_run_async_propagates_save_checkpoint_exception_and_skips_weight_sync(
      self,
  ):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      self.mock_engine.save_checkpoint.side_effect = RuntimeError(
          "Checkpoint save failed: disk full"
      )
      self.mock_engine.sync_weights = mock.AsyncMock()

      end_steps = []

      def on_end(step, result):
        end_steps.append((step, result))

      program = self._create_program(
          max_steps=1,
          sync_weights=True,
          on_step_end=on_end,
      )

      with self.assertRaises(RuntimeError) as cm:
        await program.run_async(self.mock_engine)

      self.assertIn("Checkpoint save failed: disk full", str(cm.exception))
      self.mock_engine.save_checkpoint.assert_called_once()
      self.mock_engine.sync_weights.assert_not_called()
      self.assertEqual(program.step, 0)
      self.assertIsNone(program.last_step_result)
      self.assertEmpty(end_steps)

    asyncio.run(_run())

  def test_run_async_save_checkpoint_io_error(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())
      self.mock_engine.save_checkpoint.side_effect = IOError(
          "Storage quota exceeded"
      )
      self.mock_engine.sync_weights = mock.AsyncMock()

      program = self._create_program(max_steps=1, sync_weights=True)

      with self.assertRaises(IOError) as cm:
        await program.run_async(self.mock_engine)

      self.assertIn("Storage quota exceeded", str(cm.exception))
      self.mock_engine.sync_weights.assert_not_called()
      self.assertEqual(program.step, 0)

    asyncio.run(_run())

  def test_run_async_propagates_critique_stage_exception(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group())

      def failing_reward_fn(prompts, completions, **_):
        del prompts, completions
        raise ValueError("Reward model computation failed")

      program = self._create_program(reward_fns=[failing_reward_fn])

      with self.assertRaises(ValueError) as cm:
        await program.run_async(self.mock_engine)
      self.assertIn("Reward model computation failed", str(cm.exception))

    asyncio.run(_run())

  def test_reward_manager_routing_modes(self):
    async def _run_critique_and_get_rewards(
        program: rl_program.StandardRLProgram,
    ) -> list[float]:
      program.engine = self.mock_engine
      for idx, r in enumerate([1.5, 2.5]):
        await program.raw_q.put(
            distributed_rl_engine._response_to_trajectory_item(
                _create_rollout_response(
                    f"req_{idx}", "prompt_0", group_index=idx, reward=r
                )
            )
        )
      await program.raw_q.close()
      await program.critique_stage()
      scored_group = await program.scored_q.get()
      self.assertIsNotNone(scored_group)
      assert scored_group is not None
      return [item.traj["trajectory_reward"] for item in scored_group.items]

    async def _run():
      # 1. env mode: algo_config.reward_mode="env" with no
      # reward_fns -> AgenticSequenceRewardManager uses trajectory_reward only.
      self.algo_config.reward_mode = "env"
      prog_env = rl_program.StandardRLProgram(
          dataset=["prompt_0"],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=None,
          assembler=self.assembler,
      )
      np.testing.assert_allclose(
          await _run_critique_and_get_rewards(prog_env),
          np.array([1.5, 2.5]),
      )
      prog_env.close()

      # 2. reward_fn mode: reward_fns with default
      # algo_config.reward_mode="reward_fn" -> SequenceRewardManager
      # uses reward_fns only and ignores trajectory_reward.
      self.algo_config.reward_mode = "reward_fn"
      self.algo_config.temperature = None
      prog_fn = rl_program.StandardRLProgram(
          dataset=["prompt_0"],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [10.0, 20.0]],
          assembler=self.assembler,
      )
      np.testing.assert_allclose(
          await _run_critique_and_get_rewards(prog_fn),
          np.array([10.0, 20.0]),
      )
      prog_fn.close()

      # 3. env + reward_fns: reward_fns with
      # algo_config.reward_mode="env" ->
      # AgenticSequenceRewardManager sums trajectory_reward + reward_fns.
      self.algo_config.reward_mode = "env"
      self.algo_config.temperature = None
      prog_both = rl_program.StandardRLProgram(
          dataset=["prompt_0"],
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [10.0, 20.0]],
          assembler=self.assembler,
      )
      np.testing.assert_allclose(
          await _run_critique_and_get_rewards(prog_both),
          np.array([11.5, 22.5]),
      )
      prog_both.close()

      # 4. Negative control: algo_config.reward_mode="reward_fn" without
      # reward_fns raises ValueError instead of silently falling back.
      self.algo_config.reward_mode = "reward_fn"
      self.algo_config.temperature = None
      with self.assertRaisesRegex(ValueError, "reward_fns cannot be empty"):
        rl_program.StandardRLProgram(
            dataset=["prompt_0"],
            algo_config=self.algo_config,
            rollout_temperature=0.9,
            rollout_returns_routed_experts=False,
            batch_config=self.batch_config,
            reward_fns=None,
            assembler=self.assembler,
        )

    asyncio.run(_run())

  def test_reward_manager_multi_fn_both_mode_and_masked_first_item_metrics(
      self,
  ):
    def fn_a(prompts, completions, **_):
      del completions
      return [10.0 * (i + 1) for i in range(len(prompts))]

    def fn_b(prompts, completions, **_):
      del completions
      return [1.0 * (i + 1) for i in range(len(prompts))]

    async def _run():
      # 1 & 2 & 3. Multiple reward_fns in "both" mode across a 2-group step:
      # Group 0 has env rewards [1.0, 2.0] + fn_a [10.0, 20.0] + fn_b [1.0, 2.0]
      # -> combined rewards [12.0, 24.0].
      # Group 1 has env rewards [3.0, 4.0] + fn_a [10.0, 20.0] + fn_b [1.0, 2.0]
      # -> combined rewards [14.0, 26.0].
      self.algo_config.reward_mode = "env"
      prog = self._create_program(
          dataset=["prompt_0", "prompt_1"],
          batch_size=2,
          reward_fns=[fn_a, fn_b],
      )
      prog.engine = self.mock_engine
      for idx, r in enumerate([1.0, 2.0]):
        await prog.raw_q.put(
            distributed_rl_engine._response_to_trajectory_item(
                _create_rollout_response(
                    f"req_g0_{idx}", "prompt_0", group_index=idx, reward=r
                )
            )
        )
      for idx, r in enumerate([3.0, 4.0]):
        await prog.raw_q.put(
            distributed_rl_engine._response_to_trajectory_item(
                _create_rollout_response(
                    f"req_g1_{idx}", "prompt_1", group_index=idx, reward=r
                )
            )
        )
      await prog.raw_q.close()
      await prog.critique_stage()

      g0 = await prog.scored_q.get()
      g1 = await prog.scored_q.get()
      assert g0 is not None and g1 is not None
      all_items = list(g0.items) + list(g1.items)
      step_rewards = [item.traj["trajectory_reward"] for item in all_items]
      np.testing.assert_allclose(step_rewards, [12.0, 24.0, 14.0, 26.0])

      prog._collect_and_log_step_metrics(
          all_step_items=all_items,
          step_advantages=[0.0, 0.0, 0.0, 0.0],
          generation_metrics={},
          step_result={"loss": 0.1},
          trainer_metrics=None,
          num_rollouts=4,
          num_microbatches=2,
          padding_stats=[],
          packing_time_sec=0.0,
          step_time_sec=0.1,
          consumed_policy_version=0,
          log_step=0,
          sampler_agreement={},
          filtered_groups=[],
          step_times=None,
          reward_log_metrics=[
              g0.reward_log_metrics,
              g1.reward_log_metrics,
          ],
      )
      logger = prog.metrics_logger
      self.assertAlmostEqual(
          logger.get_metric("rewards", "mean", "train"), 19.0
      )
      self.assertAlmostEqual(logger.get_metric("rewards", "min", "train"), 12.0)
      self.assertAlmostEqual(logger.get_metric("rewards", "max", "train"), 26.0)
      self.assertAlmostEqual(logger.get_metric("rewards", "sum", "train"), 76.0)
      self.assertAlmostEqual(
          logger.get_metric("rewards", "std", "train"),
          float(np.std([12.0, 24.0, 14.0, 26.0])),
      )
      self.assertAlmostEqual(
          logger.get_metric("rewards", "fn_a", "train"), 15.0
      )
      self.assertAlmostEqual(logger.get_metric("rewards", "fn_b", "train"), 1.5)
      self.assertAlmostEqual(logger.get_metric("rewards", "env", "train"), 2.5)
      self.assertFalse(
          logger.metric_exists("trajectory_rewards", "mean", "train")
      )
      prog.close()

      # 4. Two groups with unequal valid counts (Group 0 has 1 invalid + 1 valid
      # item with trajectory_reward=1.0; Group 1 has 2 valid items with
      # trajectory_rewards=[3.0, 5.0]): invalid items are not scored, and
      # `rewards/env` concatenates per-trajectory env rewards across all valid
      # items so mean([1.0, 3.0, 5.0]) = 3.0.
      self.algo_config.reward_mode = "env"
      prog_unequal = self._create_program(
          dataset=["prompt_0", "prompt_1"],
          batch_size=2,
          reward_fns=[lambda prompts, completions, **_: [5.0] * len(prompts)],
      )
      prog_unequal.engine = self.mock_engine
      invalid_first = datatypes.TrajectoryItem(
          prompt_id="prompt_0",
          group_index=0,
          is_valid=False,
          traj={
              "status": datatypes.TrajectoryStatus.FAILED,
              "conversation_masks": np.zeros(2, dtype=np.float32),
          },
      )
      valid_second = distributed_rl_engine._response_to_trajectory_item(
          _create_rollout_response(
              "req_g0_1", "prompt_0", group_index=1, reward=1.0
          )
      )
      await prog_unequal.raw_q.put(invalid_first)
      await prog_unequal.raw_q.put(valid_second)
      for idx, r in enumerate([3.0, 5.0]):
        await prog_unequal.raw_q.put(
            distributed_rl_engine._response_to_trajectory_item(
                _create_rollout_response(
                    f"req_g1_{idx}", "prompt_1", group_index=idx, reward=r
                )
            )
        )
      await prog_unequal.raw_q.close()
      await prog_unequal.critique_stage()

      ug0 = await prog_unequal.scored_q.get()
      ug1 = await prog_unequal.scored_q.get()
      assert ug0 is not None and ug1 is not None
      self.assertTrue(ug0.reward_log_metrics)
      self.assertTrue(ug1.reward_log_metrics)
      unequal_items = list(ug0.items) + list(ug1.items)
      unequal_rewards = list(ug0.rewards) + list(ug1.rewards)
      np.testing.assert_allclose(unequal_rewards, [0.0, 6.0, 8.0, 10.0])

      prog_unequal._collect_and_log_step_metrics(
          all_step_items=unequal_items,
          step_advantages=[0.0, 0.0, 0.0, 0.0],
          generation_metrics={},
          step_result={"loss": 0.1},
          trainer_metrics=None,
          num_rollouts=4,
          num_microbatches=2,
          padding_stats=[],
          packing_time_sec=0.0,
          step_time_sec=0.1,
          consumed_policy_version=0,
          log_step=0,
          sampler_agreement={},
          filtered_groups=[],
          step_times=None,
          reward_log_metrics=[
              ug0.reward_log_metrics,
              ug1.reward_log_metrics,
          ],
      )
      unequal_logger = prog_unequal.metrics_logger
      self.assertAlmostEqual(
          unequal_logger.get_metric("rewards", "mean", "train"), 8.0
      )
      self.assertAlmostEqual(
          unequal_logger.get_metric("rewards", "env", "train"), 3.0
      )
      self.assertFalse(
          unequal_logger.metric_exists("trajectory_rewards", "mean", "train")
      )
      prog_unequal.close()

    asyncio.run(_run())

  def test_nan_env_reward_trajectory_excluded_from_step_reward_metrics(self):
    async def _run():
      # Env rewards [NaN, 2.0] and [4.0, 6.0] across two groups: the NaN
      # trajectory is masked out of training, so the step's reward metrics
      # skip it (only its own trajectory, not its group) instead of becoming
      # NaN.
      self.algo_config.reward_mode = "env"
      prog = self._create_program(
          dataset=["prompt_0", "prompt_1"], batch_size=2, reward_fns=[]
      )
      prog.engine = self.mock_engine
      for prompt_id, group_rewards in (
          ("prompt_0", [np.nan, 2.0]),
          ("prompt_1", [4.0, 6.0]),
      ):
        for idx, r in enumerate(group_rewards):
          await prog.raw_q.put(
              distributed_rl_engine._response_to_trajectory_item(
                  _create_rollout_response(
                      f"req_{prompt_id}_{idx}",
                      prompt_id,
                      group_index=idx,
                      reward=r,
                  )
              )
          )
      await prog.raw_q.close()
      await prog.critique_stage()
      g0 = await prog.scored_q.get()
      g1 = await prog.scored_q.get()
      assert g0 is not None and g1 is not None

      summary = prog._collect_and_log_step_metrics(
          all_step_items=list(g0.items) + list(g1.items),
          step_advantages=[0.0, 0.0, 0.0, 0.0],
          num_rollouts=4,
          num_microbatches=1,
          padding_stats=[],
          packing_time_sec=0.0,
          step_time_sec=0.1,
          consumed_policy_version=0,
          log_step=0,
          reward_log_metrics=[g0.reward_log_metrics, g1.reward_log_metrics],
      )
      logger = prog.metrics_logger
      self.assertAlmostEqual(logger.get_metric("rewards", "mean", "train"), 4.0)
      self.assertAlmostEqual(logger.get_metric("rewards", "min", "train"), 2.0)
      self.assertAlmostEqual(logger.get_metric("rewards", "max", "train"), 6.0)
      self.assertAlmostEqual(logger.get_metric("rewards", "sum", "train"), 12.0)
      self.assertAlmostEqual(
          logger.get_metric("rewards", "nonfinite_frac", "train"), 0.25
      )
      self.assertAlmostEqual(summary["reward_mean"], 4.0)
      prog.close()

    asyncio.run(_run())

  def test_run_async_cancels_background_stages_on_external_cancellation(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine)  # Yields empty and sleeps
      program = self._create_program()

      task = asyncio.create_task(program.run_async(self.mock_engine))
      await asyncio.sleep(0.02)
      task.cancel()

      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())

  def test_metrics_logging_full_pipeline(self):
    async def _run():
      mock_buffer = datatypes.MetricsBuffer(
          id=0,
          scalar_metrics={
              "loss": 0.5,
              "learning_rate": 1e-4,
              "grad_norm": 0.25,
          },
          weighted_metrics={
              "kl": sft_utils.WeightedMetric(
                  unreduced_sum=np.array(0.04), denominator=np.array(2.0)
              ),
          },
          mode="train",
      )
      rollout_worker = _MockWorkerHandle(role="rollout")
      rollout_worker.responses = [
          [
              _create_rollout_response(
                  "req_0",
                  "prompt_data_0",
                  group_index=0,
                  reward=2.5,
              ),
              _create_rollout_response(
                  "req_1",
                  "prompt_data_0",
                  group_index=1,
                  reward=2.5,
              ),
          ],
      ]
      trainer_worker = _MockWorkerHandle(role="trainer")
      trainer_worker.metrics_buffer = mock_buffer

      engine = _make_engine(
          rollout_workers=[rollout_worker],
          trainer_workers={datatypes.Role.ACTOR: trainer_worker},
      )

      self.algo_config.reward_mode = "env"
      program = self._create_program(
          dataset=["prompt_data_0"],
          reward_fns=[],
          sync_weights=False,
          rollout_temperature=1.0,
      )
      await program.run_async(engine, max_steps=1)

      logger = program.metrics_logger
      self.assertIsNotNone(logger)
      self.assertNotIn("", logger._metrics)

      # 1. Actor Trainer Metrics (retrieved from TrainerWorker.get_metrics)
      self.assertTrue(logger.metric_exists("actor", "loss", "train"))
      self.assertAlmostEqual(logger.get_metric("actor", "loss", "train"), 0.5)
      self.assertTrue(logger.metric_exists("actor", "perplexity", "train"))
      self.assertAlmostEqual(
          logger.get_metric("actor", "perplexity", "train"),
          float(np.exp(0.5)),
          places=5,
      )
      self.assertTrue(logger.metric_exists("actor", "learning_rate", "train"))
      self.assertAlmostEqual(
          logger.get_metric("actor", "learning_rate", "train"), 1e-4
      )
      self.assertTrue(logger.metric_exists("actor", "grad_norm", "train"))
      self.assertAlmostEqual(
          logger.get_metric("actor", "grad_norm", "train"), 0.25
      )
      self.assertTrue(logger.metric_exists("actor", "kl", "train"))
      self.assertAlmostEqual(logger.get_metric("actor", "kl", "train"), 0.02)

      # 2. Reward Metrics
      self.assertTrue(logger.metric_exists("rewards", "mean", "train"))
      self.assertAlmostEqual(logger.get_metric("rewards", "mean", "train"), 2.5)
      self.assertTrue(logger.metric_exists("rewards", "std", "train"))
      self.assertAlmostEqual(logger.get_metric("rewards", "std", "train"), 0.0)
      self.assertTrue(logger.metric_exists("rewards", "min", "train"))
      self.assertAlmostEqual(logger.get_metric("rewards", "min", "train"), 2.5)
      self.assertTrue(logger.metric_exists("rewards", "max", "train"))
      self.assertAlmostEqual(logger.get_metric("rewards", "max", "train"), 2.5)
      self.assertTrue(logger.metric_exists("rewards", "sum", "train"))
      self.assertAlmostEqual(logger.get_metric("rewards", "sum", "train"), 5.0)
      self.assertFalse(logger.metric_exists("rewards", "env", "train"))
      self.assertFalse(
          logger.metric_exists("trajectory_rewards", "mean", "train")
      )
      self.assertFalse(
          logger.metric_exists("trajectory_rewards", "sum", "train")
      )

      # Advantage Metrics
      self.assertTrue(
          logger.metric_exists("rewards", "advantage/mean", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/mean", "train"), 1.0
      )
      self.assertTrue(logger.metric_exists("rewards", "advantage/max", "train"))
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/max", "train"), 1.0
      )
      self.assertTrue(logger.metric_exists("rewards", "advantage/min", "train"))
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/min", "train"), 1.0
      )
      self.assertTrue(logger.metric_exists("rewards", "advantage/std", "train"))
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/std", "train"), 0.0
      )
      self.assertAlmostEqual(program.last_step_result.advantage_mean, 1.0)
      self.assertAlmostEqual(program.last_step_result.advantage_std, 0.0)

      # 3. Generation & Rollout Metrics (collected from RolloutWorker responses)
      self.assertTrue(
          logger.metric_exists("rollout", "prompts/mean_length", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "prompts/mean_length", "train"), 2.0
      )
      self.assertTrue(
          logger.metric_exists("rollout", "prompts/max_length", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "prompts/max_length", "train"), 2.0
      )
      self.assertTrue(
          logger.metric_exists("rollout", "prompts/min_length", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "prompts/min_length", "train"), 2.0
      )
      self.assertTrue(
          logger.metric_exists("rollout", "completions/mean_length", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "completions/mean_length", "train"),
          2.0,
      )
      self.assertTrue(
          logger.metric_exists("rollout", "completions/max_length", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "completions/max_length", "train"),
          2.0,
      )
      self.assertTrue(
          logger.metric_exists("rollout", "completions/min_length", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "completions/min_length", "train"),
          2.0,
      )
      self.assertTrue(
          logger.metric_exists("rollout", "total_tokens_mean", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "total_tokens_mean", "train"), 4.0
      )

      self.assertAlmostEqual(
          logger.get_metric("rollout", "status/succeeded_frac", "train"), 1.0
      )
      self.assertFalse(logger.metric_exists("rollout", "success_rate", "train"))
      # `max_staleness=0` admits only current-version rollouts, so staleness
      # is 0 by construction and not logged; version span still is.
      for tag in ("staleness_mean", "staleness_max", "staleness_min"):
        self.assertFalse(logger.metric_exists("rollout", tag, "train"))
      self.assertTrue(
          logger.metric_exists("rollout", "version_span_mean", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "version_span_mean", "train"), 0.0
      )
      self.assertNotIn("generation", logger._metrics)

      # 4. Perf & Orchestrator Metrics
      self.mock_engine.sync_weights.assert_not_called()
      self.assertTrue(logger.metric_exists("perf", "global_step_time", "train"))
      self.assertTrue(
          logger.metric_exists("orchestrator", "policy_version", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("orchestrator", "policy_version", "train"), 0.0
      )
      self.assertTrue(
          logger.metric_exists("orchestrator", "num_rollouts", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("orchestrator", "num_rollouts", "train"), 2.0
      )
      self.assertTrue(
          logger.metric_exists("orchestrator", "num_microbatches", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("orchestrator", "num_microbatches", "train"), 1.0
      )
      # Step time is logged once, as `perf/global_step_time`.
      self.assertFalse(
          logger.metric_exists("orchestrator", "step_time_sec", "train")
      )

    asyncio.run(_run())

  def test_advantage_metrics_logging(self):
    async def _run():
      rollout_worker = _MockWorkerHandle(role="rollout")
      rollout_worker.responses = [
          [
              _create_rollout_response(
                  "req_0", "prompt_0", group_index=0, reward=1.0
              ),
              _create_rollout_response(
                  "req_1", "prompt_0", group_index=1, reward=2.0
              ),
          ],
      ]
      trainer_worker = _MockWorkerHandle(role="trainer")
      trainer_worker.metrics_buffer = datatypes.MetricsBuffer(
          id=1, scalar_metrics={"loss": 0.1}
      )
      engine = _make_engine(
          rollout_workers=[rollout_worker],
          trainer_workers={datatypes.Role.ACTOR: trainer_worker},
      )
      payload_0 = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.full(2, 1.5, dtype=np.float32),
      )
      payload_1 = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([5, 6], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.full(2, -0.5, dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_0,
          payload_1,
      ]

      self.algo_config.reward_mode = "env"
      program = self._create_program(
          dataset=["prompt_0"],
          reward_fns=[],
          sync_weights=False,
          rollout_temperature=1.0,
      )
      await program.run_async(engine, max_steps=1)

      logger = program.metrics_logger
      self.assertIsNotNone(logger)
      self.assertTrue(
          logger.metric_exists("rewards", "advantage/mean", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/mean", "train"), 0.5
      )
      self.assertTrue(logger.metric_exists("rewards", "advantage/max", "train"))
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/max", "train"), 1.5
      )
      self.assertTrue(logger.metric_exists("rewards", "advantage/min", "train"))
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/min", "train"), -0.5
      )
      self.assertTrue(logger.metric_exists("rewards", "advantage/std", "train"))
      self.assertAlmostEqual(
          logger.get_metric("rewards", "advantage/std", "train"), 1.0
      )
      self.assertAlmostEqual(program.last_step_result.advantage_mean, 0.5)
      self.assertAlmostEqual(program.last_step_result.advantage_std, 1.0)

    asyncio.run(_run())

  def test_engine_get_metrics_across_roles(self):
    async def _run():
      actor_worker = _MockWorkerHandle(role="actor")
      actor_worker.metrics_buffer = datatypes.MetricsBuffer(
          id=1, scalar_metrics={"loss": 0.4}
      )
      critic_worker = _MockWorkerHandle(role="critic")
      critic_worker.metrics_buffer = datatypes.MetricsBuffer(
          id=1, scalar_metrics={"vf_loss": 0.15}
      )
      ref_worker = _MockWorkerHandle(role="reference")
      ref_worker.metrics_buffer = {"throughput": 120.0}
      rollout_worker_1 = _MockWorkerHandle(role="rollout")
      rollout_worker_1.metrics_buffer = {"rollouts_completed": 10}
      rollout_worker_2 = _MockWorkerHandle(role="rollout")
      rollout_worker_2.metrics_buffer = {"rollouts_completed": 12}

      engine = _make_engine(
          rollout_workers=[rollout_worker_1, rollout_worker_2],
          trainer_workers={
              datatypes.Role.ACTOR: actor_worker,
              datatypes.Role.CRITIC: critic_worker,
          },
          inference_workers={
              datatypes.Role.REFERENCE: ref_worker,
          },
      )

      # 1. Trainer Role (Actor)
      actor_metrics = await engine.get_metrics(role=datatypes.Role.ACTOR)
      self.assertEqual(actor_metrics.scalar_metrics["loss"], 0.4)

      # 2. Trainer Role (Critic)
      critic_metrics = await engine.get_metrics(role=datatypes.Role.CRITIC)
      self.assertEqual(critic_metrics.scalar_metrics["vf_loss"], 0.15)

      # 3. Inference Role (Reference)
      ref_metrics = await engine.get_metrics(role=datatypes.Role.REFERENCE)
      self.assertEqual(ref_metrics["throughput"], 120.0)

      # 4. Rollout Role (Aggregated over all rollout workers)
      rollout_metrics = await engine.get_metrics(role=datatypes.Role.ROLLOUT)
      self.assertLen(rollout_metrics, 2)
      self.assertEqual(
          rollout_metrics,
          [{"rollouts_completed": 10}, {"rollouts_completed": 12}],
      )

    asyncio.run(_run())

  def test_metrics_logging_with_prefix_and_eval_mode(self):
    async def _run():
      _set_mock_poll_batches(
          self.mock_engine, _make_trajectory_group(reward=3.0), []
      )
      self.mock_engine.train_step.return_value = {
          "updated": True,
          "metrics": {"loss": 0.2},
      }

      self.algo_config.reward_mode = "env"
      program = self._create_program(
          dataset=["prompt_0"],
          reward_fns=[],
          metrics_prefix="actor_mesh",
          mode=metrics_logger_lib.Mode.EVAL,
      )
      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      self.assertTrue(
          logger.metric_exists("actor_mesh/rewards", "mean", "eval")
      )
      self.assertAlmostEqual(
          logger.get_metric("actor_mesh/rewards", "mean", "eval"), 3.0
      )
      self.assertFalse(
          logger.metric_exists("actor_mesh/rewards", "env", "eval")
      )
      self.assertFalse(
          logger.metric_exists("actor_mesh/trajectory_rewards", "mean", "eval")
      )
      self.assertTrue(logger.metric_exists("actor_mesh/actor", "loss", "eval"))
      self.assertAlmostEqual(
          logger.get_metric("actor_mesh/actor", "loss", "eval"), 0.2
      )

    asyncio.run(_run())

  def test_program_close_flushes_metrics_logger(self):
    program = self._create_program()
    internal_logger = program.metrics_logger
    internal_logger.close = mock.MagicMock()
    program.close()
    internal_logger.close.assert_called_once()

  def test_distributed_engine_train_step_and_get_metrics(self):
    async def _run():
      metrics_buf = datatypes.MetricsBuffer(id=1, scalar_metrics={"loss": 0.1})
      mock_worker = mock.MagicMock(spec=remote_execution.ActorHandle)
      mock_worker.asubmit.side_effect = lambda method, *args, **kwargs: {
          "fwd_bwd": "fwd_bwd_done",
          "update": (1, metrics_buf),
          "get_metrics": metrics_buf,
      }[method]

      engine = _make_engine(
          rollout_workers=[],
          trainer_workers={datatypes.Role.ACTOR: mock_worker},
      )
      payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1], dtype=np.int32),
          prompt_mask=np.array([1], dtype=np.float32),
          completion_ids=np.array([2], dtype=np.int32),
          completion_mask=np.array([1], dtype=np.float32),
          advantages=np.array([1.0], dtype=np.float32),
      )
      res = await engine.train_step(
          payload, role=datatypes.Role.ACTOR, apply_optimizer=True
      )
      self.assertTrue(res["updated"])
      self.assertIs(res["metrics"], metrics_buf)

      metrics = await engine.get_metrics(role=datatypes.Role.ACTOR)
      self.assertEqual(metrics.scalar_metrics["loss"], 0.1)

    asyncio.run(_run())

  def test_staleness_computation_with_nonzero_policy_version(self):
    async def _run():
      resp_v3_0 = _create_rollout_response(
          "req_0", "prompt_0", group_index=0, policy_version=3
      )
      resp_v3_1 = _create_rollout_response(
          "req_1", "prompt_0", group_index=1, policy_version=3
      )
      _set_mock_poll_batches(
          self.mock_engine,
          [
              distributed_rl_engine._response_to_trajectory_item(resp_v3_0),
              distributed_rl_engine._response_to_trajectory_item(resp_v3_1),
          ],
          [],
      )
      self.algo_config.reward_mode = "env"
      program = self._create_program(
          dataset=["prompt_0"], reward_fns=[], max_staleness=2
      )
      program.policy_version = 5

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      self.assertTrue(
          logger.metric_exists("rollout", "staleness_mean", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "staleness_mean", "train"), 2.0
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "staleness_max", "train"), 2.0
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "staleness_min", "train"), 2.0
      )

    asyncio.run(_run())

  def test_staleness_metrics_ignore_invalid_zero_turn_tombstones(self):
    async def _run():
      resp_v4 = _create_rollout_response(
          "req_valid", "prompt_0", group_index=0, policy_version=4
      )
      valid_item = distributed_rl_engine._response_to_trajectory_item(resp_v4)
      # The real 0-turn shape: a worker-level error response with no payload,
      # whose metadata never recorded a sampled policy version.
      failed_tombstone = distributed_rl_engine._response_to_trajectory_item(
          datatypes.RolloutResponse(
              request_id="req_failed",
              status="ERROR",
              error=datatypes.ErrorInfo(
                  error_type="TrajectoryError", message="env reset failed"
              ),
              metadata={"prompt_id": "prompt_0", "group_index": 1},
          )
      )
      self.assertFalse(failed_tombstone.is_valid)
      self.assertFalse(
          rl_program.trajectory_queue_manager.has_policy_version(
              failed_tombstone
          )
      )
      _set_mock_poll_batches(
          self.mock_engine,
          [valid_item, failed_tombstone],
          [],
      )
      self.algo_config.reward_mode = "env"
      program = self._create_program(
          dataset=["prompt_0"], reward_fns=[], max_staleness=2
      )
      program.policy_version = 5
      mock_traj_logger = mock.MagicMock()
      program.trajectory_logger = mock_traj_logger

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      # Consumed policy_version is 5; valid sibling is v4 (staleness=1.0).
      # 0-turn FAILED tombstone has policy_version=None and must not inject 5.
      self.assertAlmostEqual(
          logger.get_metric("rollout", "staleness_mean", "train"), 1.0
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "staleness_max", "train"), 1.0
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "staleness_min", "train"), 1.0
      )
      # The scored-group re-wrap must carry the version through unchanged:
      # 4 for the valid rollout and None (not 0) for the tombstone.
      rows = [
          call.args[0]
          for call in mock_traj_logger.log_item_async.call_args_list
      ]
      self.assertEqual(
          {row["group_index"]: row["rollout_policy_version"] for row in rows},
          {0: 4, 1: None},
      )

    asyncio.run(_run())

  def test_token_mask_and_loss_mask_fallback(self):
    async def _run():
      payload_0 = datatypes.RLTrainerPayload(
          prompt_ids=np.arange(4, dtype=np.int32),
          prompt_mask=np.ones(4, dtype=np.float32),
          completion_ids=np.arange(6, dtype=np.int32),
          completion_mask=np.ones(6, dtype=np.float32),
          advantages=np.ones(6, dtype=np.float32),
      )
      payload_1 = datatypes.RLTrainerPayload(
          prompt_ids=np.arange(4, dtype=np.int32),
          prompt_mask=np.ones(4, dtype=np.float32),
          completion_ids=np.arange(6, dtype=np.int32),
          completion_mask=np.ones(6, dtype=np.float32),
          advantages=np.ones(6, dtype=np.float32),
      )
      traj_item_0 = datatypes.TrajectoryItem(
          group_index=0,
          prompt_id="prompt_0",
          start_step=0,
          prompt_tokens=None,
          completion_tokens=None,
          traj={
              "policy_versions": [0],
              "trajectory_reward": 1.0,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
      )
      traj_item_1 = datatypes.TrajectoryItem(
          group_index=1,
          prompt_id="prompt_0",
          start_step=0,
          prompt_tokens=None,
          completion_tokens=None,
          traj={
              "policy_versions": [0],
              "trajectory_reward": 1.0,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_0,
          payload_1,
      ]

      _set_mock_poll_batches(self.mock_engine, [traj_item_0, traj_item_1], [])
      self.algo_config.reward_mode = "env"
      program = self._create_program(dataset=["prompt_0"], reward_fns=[])

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      self.assertAlmostEqual(
          logger.get_metric("rollout", "prompts/mean_length", "train"), 4.0
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "completions/mean_length", "train"),
          6.0,
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "total_tokens_mean", "train"), 10.0
      )

    asyncio.run(_run())

  def test_sequence_packed_payload_metric_computation(self):
    async def _run():
      # Payloads produced by critique_stage before sequence packing have
      # unbatched prompt_mask (2 active tokens) and completion_mask (3 active
      # tokens, 2 masked tokens).
      payload_0 = datatypes.RLTrainerPayload(
          prompt_ids=np.arange(2, dtype=np.int32),
          prompt_mask=np.ones(2, dtype=np.float32),
          completion_ids=np.arange(5, dtype=np.int32),
          completion_mask=np.array([1, 1, 1, 0, 0], dtype=np.float32),
          advantages=np.ones(5, dtype=np.float32),
      )
      payload_1 = datatypes.RLTrainerPayload(
          prompt_ids=np.arange(2, dtype=np.int32),
          prompt_mask=np.ones(2, dtype=np.float32),
          completion_ids=np.arange(5, dtype=np.int32),
          completion_mask=np.array([1, 1, 1, 0, 0], dtype=np.float32),
          advantages=np.ones(5, dtype=np.float32),
      )
      traj_item_0 = datatypes.TrajectoryItem(
          group_index=0,
          prompt_id="prompt_0",
          start_step=0,
          prompt_tokens=None,
          completion_tokens=None,
          traj={
              "policy_versions": [0],
              "trajectory_reward": 1.0,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
      )
      traj_item_1 = datatypes.TrajectoryItem(
          group_index=1,
          prompt_id="prompt_0",
          start_step=0,
          prompt_tokens=None,
          completion_tokens=None,
          traj={
              "policy_versions": [0],
              "trajectory_reward": 1.0,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_0,
          payload_1,
      ]

      _set_mock_poll_batches(self.mock_engine, [traj_item_0, traj_item_1], [])
      self.algo_config.reward_mode = "env"
      program = self._create_program(dataset=["prompt_0"], reward_fns=[])

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      self.assertAlmostEqual(
          logger.get_metric("rollout", "prompts/mean_length", "train"), 2.0
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "completions/mean_length", "train"),
          3.0,
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "total_tokens_mean", "train"), 5.0
      )

    asyncio.run(_run())

  def test_rollouts_without_status_count_toward_no_reported_status(self):
    async def _run():
      traj_item_0 = datatypes.TrajectoryItem(
          group_index=0,
          prompt_id="prompt_0",
          start_step=0,
          prompt_tokens=np.array([1, 2], dtype=np.int32),
          completion_tokens=np.array([3, 4], dtype=np.int32),
          traj={
              "policy_versions": [0],
              "trajectory_reward": 1.0,
              "status": None,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
      )
      traj_item_1 = datatypes.TrajectoryItem(
          group_index=1,
          prompt_id="prompt_0",
          start_step=0,
          prompt_tokens=np.array([1, 2], dtype=np.int32),
          completion_tokens=np.array([3, 4], dtype=np.int32),
          traj={
              "policy_versions": [0],
              "trajectory_reward": 1.0,
              "status": None,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
      )
      _set_mock_poll_batches(self.mock_engine, [traj_item_0, traj_item_1], [])
      self.algo_config.reward_mode = "env"
      program = self._create_program(dataset=["prompt_0"], reward_fns=[])

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      # A missing producer status is mapped to RUNNING, which is not reported.
      self.assertAlmostEqual(
          logger.get_metric("rollout", "status/succeeded_frac", "train"), 0.0
      )
      self.assertFalse(
          logger.metric_exists("rollout", "status/running_frac", "train")
      )

    asyncio.run(_run())

  def test_nested_dict_metrics_buffer_ingestion(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])
      self.mock_engine.train_step.return_value = {
          "updated": True,
          "metrics": {
              "scalar_metrics": {"loss": 0.35, "learning_rate": 5e-5},
              "weighted_metrics": {"kl": 0.01},
          },
      }
      self.algo_config.reward_mode = "env"
      program = self._create_program(dataset=["prompt_0"], reward_fns=[])

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      self.assertAlmostEqual(logger.get_metric("actor", "loss", "train"), 0.35)
      self.assertAlmostEqual(
          logger.get_metric("actor", "learning_rate", "train"), 5e-5
      )
      self.assertAlmostEqual(logger.get_metric("actor", "kl", "train"), 0.01)

    asyncio.run(_run())

  def test_engine_get_metrics_empty_workers_raises_value_error(self):
    async def _run():
      actor_worker = _MockWorkerHandle(role="actor")
      actor_worker.metrics_buffer = datatypes.MetricsBuffer(
          id=1, scalar_metrics={"loss": 0.25}
      )

      engine = _make_engine(
          rollout_workers=[],
          trainer_workers={datatypes.Role.ACTOR: actor_worker},
      )

      # Querying empty rollout workers raises ValueError
      with self.assertRaises(ValueError) as ctx:
        await engine.get_metrics(role=datatypes.Role.ROLLOUT)
      self.assertIn("No rollout workers registered", str(ctx.exception))

      # Querying unregistered role raises ValueError
      with self.assertRaises(ValueError) as ctx:
        await engine.get_metrics(role=datatypes.Role.CRITIC)
      self.assertIn("No worker registered for role", str(ctx.exception))

    asyncio.run(_run())

  def test_rollouts_log_assistant_turns_from_conversation(self):
    async def _run():
      # Token-mode rollouts carry no `steps`; their turns live in
      # `conversation_text`.
      def _conversation(num_turns):
        return [{"role": "user", "content": "task"}] + [
            {"role": "assistant", "content": "act"},
            {"role": "user", "content": "observation"},
        ] * num_turns

      traj_items = [
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              prompt_tokens=np.array([1, 2], dtype=np.int32),
              completion_tokens=np.array([3, 4], dtype=np.int32),
              traj={
                  "policy_versions": [0],
                  "trajectory_reward": 1.0,
                  "conversation_text": _conversation(num_turns),
              },
          )
          for group_index, num_turns in enumerate([2, 4])
      ]
      _set_mock_poll_batches(self.mock_engine, traj_items, [])
      self.algo_config.reward_mode = "env"
      program = self._create_program(dataset=["prompt_0"], reward_fns=[])

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      # (2 + 4) / 2 = 3.0
      self.assertAlmostEqual(
          logger.get_metric("rollout", "num_turns_mean", "train"), 3.0
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout", "num_turns_max", "train"), 4.0
      )

    asyncio.run(_run())

  def test_train_stage_logs_step_time_breakdown(self):
    async def _run():
      async def _train_step(*args, **kwargs):
        del args, kwargs
        await asyncio.sleep(0.05)
        return "step_done"

      async def _save_checkpoint(*args, **kwargs):
        del args, kwargs
        await asyncio.sleep(0.05)
        return {"checkpoint_saved": True}

      async def _sync_weights(*args, **kwargs):
        del args, kwargs
        await asyncio.sleep(0.05)
        return 1

      self.mock_engine.train_step = mock.AsyncMock(side_effect=_train_step)
      self.mock_engine.save_checkpoint = mock.AsyncMock(
          side_effect=_save_checkpoint
      )
      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync_weights)
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])
      self.algo_config.reward_mode = "env"
      program = self._create_program(dataset=["prompt_0"], reward_fns=[])

      await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      for name in (
          "policy_training_time",
          "checkpoint_time",
          "weight_sync_time",
      ):
        self.assertGreaterEqual(
            logger.get_metric("perf", name, "train"), 0.04, msg=name
        )
      self.assertTrue(
          logger.metric_exists("perf", "exposed_generation_time", "train")
      )
      # No reference model is configured, and the sampler/trainer agreement is
      # fused into the loss here, so neither standalone pass runs.
      for name in ("reference_logps_time", "sampler_agreement_time"):
        self.assertEqual(
            logger.get_metric("perf", name, "train"), 0.0, msg=name
        )

    asyncio.run(_run())

  def test_train_stage_times_microbatches_and_logprob_passes(self):
    def _payload(mb_idx):
      return datatypes.RLTrainerPayload(
          prompt_ids=np.array([[mb_idx, mb_idx]], dtype=np.int32),
          prompt_mask=np.ones((1, 2), dtype=np.float32),
          completion_ids=np.array([[3, 4]], dtype=np.int32),
          completion_mask=np.ones((1, 2), dtype=np.float32),
          advantages=np.ones((1, 2), dtype=np.float32),
          old_per_token_logps=np.array([[-0.5, -0.2]], dtype=np.float32),
      )

    class TwoMicrobatchAssembler:
      num_generations: int = 2
      mini_batch_size: int = 2
      pad_id: int = 0
      groups_per_assembly_batch: int = 1
      _calls: int = 0

      @property
      def assembly_batch_size(self) -> int:
        return self.groups_per_assembly_batch * self.num_generations

      def feed(self, items):
        del items
        mb_idx = self._calls
        self._calls += 1
        yield batch_assembly.AssembledBatch(
            payload=_payload(mb_idx),
            is_final_batch=self._calls == 2,
            padding_stats=_padding_stats(),
        )

      def flush(self):
        return iter(())

      def reset(self):
        pass

    async def _run():
      # Each of the two microbatches gets a reference pass, a standalone
      # sampler/trainer agreement pass (not fused: num_iterations > 1) and a
      # train step, each taking 0.05 s.
      self.batch_config.mini_batch_size = 2
      self.algo_config.force_compute_kl = True
      self.algo_config.num_iterations = 2
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=TwoMicrobatchAssembler(),
          sync_weights=False,
      )

      async def _train_step(*args, **kwargs):
        del args, kwargs
        await asyncio.sleep(0.05)
        return {"updated": True}

      async def _per_token_logps(role, *, items, **kwargs):
        del kwargs
        await asyncio.sleep(0.05)
        if role == datatypes.Role.REFERENCE:
          return np.full((1, 2), -0.1, dtype=np.float32)
        return datatypes.LogprobsResponse(
            per_token_logps=np.full_like(
                items.completion_tokens, -0.5, dtype=np.float32
            ),
            model_version=1,
        )

      self.mock_engine.train_step = mock.AsyncMock(side_effect=_train_step)
      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_per_token_logps
      )
      program.engine = self.mock_engine
      for prompt_idx in range(2):
        items = tuple(
            datatypes.TrajectoryItem(
                group_index=group_index,
                prompt_id=f"prompt_{prompt_idx}",
                start_step=0,
                traj=_scored_traj(),
            )
            for group_index in range(2)
        )
        await program.scored_q.put(
            rl_program.ScoredGroup(
                payloads=tuple(
                    self.mock_create_trainer_payloads.return_value[:2]
                ),
                items=items,
                rewards=(1.0, 1.0),
            )
        )
      await program.scored_q.close()

      await program.train_stage()

      logger = program.metrics_logger
      self.assertEqual(
          logger.get_metric("orchestrator", "num_microbatches", "train"), 2.0
      )
      # Times accumulate over both microbatches: 2 x 0.05 s per phase.
      for name in (
          "policy_training_time",
          "reference_logps_time",
          "sampler_agreement_time",
      ):
        self.assertGreaterEqual(
            logger.get_metric("perf", name, "train"), 0.09, msg=name
        )

    asyncio.run(_run())

  def test_collect_and_log_step_metrics_logs_step_times(self):
    program = self._create_program()

    program._collect_and_log_step_metrics(
        all_step_items=[],
        num_rollouts=0,
        num_microbatches=0,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=10.0,
        consumed_policy_version=0,
        log_step=0,
        step_times=step_telemetry.StepTimes(
            exposed_generation_time=6.0,
            policy_training_time=2.0,
            reference_logps_time=0.75,
            sampler_agreement_time=0.5,
            checkpoint_time=0.25,
            weight_sync_time=1.0,
        ),
    )

    logger = program.metrics_logger
    expected = {
        "exposed_generation_time": 6.0,
        "policy_training_time": 2.0,
        "reference_logps_time": 0.75,
        "sampler_agreement_time": 0.5,
        "checkpoint_time": 0.25,
        "weight_sync_time": 1.0,
    }
    for name, value in expected.items():
      self.assertEqual(
          logger.get_metric("perf", name, "train"), value, msg=name
      )
    program.close()

  def test_collect_and_log_step_metrics_does_not_log_fault_tolerance_metrics(
      self,
  ):
    program = self._create_program()
    self.addCleanup(program.close)
    program.engine = mock.MagicMock(
        spec=distributed_rl_engine.DistributedRLEngine
    )
    program.engine.fault_tolerance_metrics.return_value = {
        "ft/fleet/rollout_active": 3.0,
        "ft/evictions_total/task_session": 1.0,
    }

    program._collect_and_log_step_metrics(
        all_step_items=[],
        num_rollouts=0,
        num_microbatches=0,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=1.0,
        consumed_policy_version=0,
        log_step=0,
    )

    program.engine.fault_tolerance_metrics.assert_not_called()
    self.assertFalse(
        program.metrics_logger.metric_exists(
            "ft", "fleet/rollout_active", "train"
        )
    )
    self.assertFalse(
        program.metrics_logger.metric_exists(
            "ft", "evictions_total/task_session", "train"
        )
    )

  def test_run_logs_rollout_health_and_slowest_rollouts(self):
    async def _run():
      conversation = [
          {"role": "user", "content": "task"},
          {"role": "assistant", "content": "ls"},
          {"role": "user", "content": "a.py"},
          {"role": "assistant", "content": "done"},
      ]
      traj_items = [
          datatypes.TrajectoryItem(
              group_index=group_index,
              prompt_id="prompt_0",
              start_step=0,
              traj={
                  "policy_versions": [0],
                  "trajectory_reward": 1.0,
                  # The collector reports the status by name.
                  "status": status_name,
                  "conversation_text": conversation,
                  "conversation_masks": np.array(
                      [1, 1, 0, 1, 1, 1], dtype=np.float32
                  ),
                  "assistant_turn_lengths": [2, 3],
              },
              metadata={
                  "lineage": _rollout_lineage(
                      100.0, finish_s, worker_id=f"rollout-{group_index}"
                  )
              },
          )
          for group_index, (status_name, finish_s) in enumerate(
              [("SUCCEEDED", 130.0), ("MAX_CONTEXT_LIMIT_REACHED", 400.0)]
          )
      ]
      _set_mock_poll_batches(self.mock_engine, traj_items, [])
      self.algo_config.reward_mode = "env"
      program = self._create_program(dataset=["prompt_0"], reward_fns=[])

      with self.assertLogs(level="INFO") as logs:
        await program.run_async(self.mock_engine)

      logger = program.metrics_logger
      self.assertEqual(
          logger.get_metric("rollout", "status/succeeded_frac", "train"), 0.5
      )
      self.assertEqual(
          logger.get_metric(
              "rollout", "status/max_context_limit_reached_frac", "train"
          ),
          0.5,
      )
      self.assertEqual(
          logger.get_metric("rollout", "num_turns_mean", "train"), 2.0
      )
      self.assertEqual(
          logger.get_metric("rollout", "turn_length/max", "train"), 3.0
      )
      self.assertEqual(
          logger.get_metric("rollout", "duration_sec/max", "train"), 300.0
      )
      self.assertEqual(
          logger.get_metric("rollout", "batch_wall_sec", "train"), 300.0
      )
      self.assertTrue(
          any(
              "[rollout] step=0 slowest 2 of 2: traj_prompt_0_g1 dur=300.0s"
              " status=MAX_CONTEXT_LIMIT_REACHED turns=2 max_turn_length=3"
              " worker=rollout-1 | traj_prompt_0_g0 dur=30.0s"
              in line
              for line in logs.output
          ),
          msg=logs.output,
      )

    asyncio.run(_run())

  def test_extract_scalar_compute_failure_returns_none(self):
    class FailingMetric:

      def compute(self):
        raise RuntimeError("Metric compute failed")

    self.assertIsNone(rl_program._extract_scalar(FailingMetric()))

  def test_stacked_multi_microbatch_trainer_metrics_reduction(self):
    async def _run():
      # 2-microbatch stacked PearsonMetric (shape (2, 3)): within-microbatch
      # correlation is 0.0 and naive sum/sum is 0.2, while Chan's global
      # Pearson across means (0, 0) and (4, 4) is 16 / 18 = 8/9.
      stacked_pearson = rl_common.PearsonMetric(
          unreduced_sum=np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]),
          denominator=np.array([[2.0, 0.0, 0.0], [2.0, 4.0, 4.0]]),
          min_denom=1e-12,
      )

      mock_buffer = datatypes.MetricsBuffer(
          id=0,
          scalar_metrics={
              "loss": np.array([0.4, 0.8]),
              "rollout_corr/logp_diff_max": np.array([0.8, 28.4, 1.1, 0.9]),
              "rollout_corr/seq_error_masked_count": np.array(
                  [0.0, 3.0, 1.0, 0.0]
              ),
              "rollout_corr/is_weight_min": np.array(
                  [0.95, 2.0e-9, 0.88, 0.91]
              ),
              "custom/override_max": np.array([10.0, 2.0, 5.0]),
              "custom/p90": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
          },
          weighted_metrics={
              "kl": sft_utils.WeightedMetric(
                  unreduced_sum=np.array([1.0, 3.0]),
                  denominator=np.array([2.0, 6.0]),
                  min_denom=1.0,
              ),
              "rollout_corr/logp_diff_mean": sft_utils.WeightedMetric(
                  unreduced_sum=np.array([0.5, 9.5]),
                  denominator=np.array([10.0, 990.0]),
                  min_denom=1.0,
              ),
              "rollout_corr/probs_pearson_corr": stacked_pearson,
              "rollout_corr/score_centering/head_mass_q_mean": (
                  sft_utils.WeightedMetric(
                      unreduced_sum=np.array([0.2, 0.8]),
                      denominator=np.array([1.0, 3.0]),
                      min_denom=1.0,
                  )
              ),
          },
          aggregation_fns={
              "custom/override_max": np.min,
              "custom/p90": lambda xs: float(np.percentile(xs, 90)),
          },
          mode="train",
      )
      rollout_worker = _MockWorkerHandle(role="rollout")
      rollout_worker.responses = [[
          _create_rollout_response(
              "req_0", "prompt_data_0", group_index=0, reward=2.0
          ),
          _create_rollout_response(
              "req_1", "prompt_data_0", group_index=1, reward=1.0
          ),
      ]]
      trainer_worker = _MockWorkerHandle(role="trainer")
      trainer_worker.metrics_buffer = mock_buffer

      engine = _make_engine(
          rollout_workers=[rollout_worker],
          trainer_workers={datatypes.Role.ACTOR: trainer_worker},
      )
      self.algo_config.reward_mode = "env"
      program = self._create_program(
          dataset=["prompt_data_0"],
          reward_fns=[],
          sync_weights=False,
          rollout_temperature=1.0,
      )
      await program.run_async(engine, max_steps=1)

      logger = program.metrics_logger
      self.assertAlmostEqual(
          logger.get_metric("rollout_corr", "logp_diff_max", "train"), 28.4
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout_corr", "seq_error_masked_count", "train"),
          4.0,
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout_corr", "is_weight_min", "train"),
          2.0e-9,
          places=12,
      )
      self.assertAlmostEqual(
          logger.get_metric("actor", "custom/override_max", "train"), 2.0
      )
      self.assertAlmostEqual(
          logger.get_metric("actor", "custom/p90", "train"), 4.6
      )
      self.assertAlmostEqual(
          logger.get_metric("actor", "kl", "train"),
          0.5,
          places=6,
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout_corr", "logp_diff_mean", "train"),
          0.01,
          places=6,
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout_corr", "probs_pearson_corr", "train"),
          16.0 / 18.0,
          places=6,
      )
      self.assertAlmostEqual(
          logger.get_metric(
              "rollout_corr", "score_centering/head_mass_q_mean", "train"
          ),
          0.25,
          places=6,
      )

    asyncio.run(_run())

  def test_generate_mock_dashboard_events(self):
    async def _run():
      log_dir = "/tmp/tunix_rl_dashboard_demo"
      options = metrics_logger_lib.MetricsLoggerOptions(
          log_dir=log_dir, flush_every_n_steps=1
      )

      batches = []
      for step_idx in range(1, 21):
        r1 = _create_rollout_response(
            f"req_{step_idx}_0",
            "p0",
            group_index=0,
            reward=float(1.5 + 2.5 * (1.0 - np.exp(-step_idx / 6.0))),
            policy_version=0,
        )
        r2 = _create_rollout_response(
            f"req_{step_idx}_1",
            "p0",
            group_index=1,
            reward=float(1.5 + 2.5 * (1.0 - np.exp(-step_idx / 6.0))),
            policy_version=0,
        )
        batches.append([
            distributed_rl_engine._response_to_trajectory_item(r1),
            distributed_rl_engine._response_to_trajectory_item(r2),
        ])
      _set_mock_poll_batches(self.mock_engine, *batches)

      def _mock_train_step(payload, role=None, apply_optimizer=True, **kwargs):
        del payload, role, kwargs
        step_num = self.mock_engine.train_step.call_count
        loss = float(0.3 + 1.8 * np.exp(-step_num / 5.0))
        lr = float(1e-4 * max(0.1, 1.0 - (step_num / 20.0)))
        grad_norm = float(0.2 + 0.8 * np.exp(-step_num / 8.0))
        metrics = None
        if apply_optimizer:
          metrics = datatypes.MetricsBuffer(
              id=step_num,
              scalar_metrics={
                  "loss": loss,
                  "learning_rate": lr,
                  "grad_norm": grad_norm,
              },
              weighted_metrics={"kl": float(0.01 + 0.02 * (step_num / 20.0))},
          )
        return {
            "updated": apply_optimizer,
            "metrics": metrics,
        }

      self.mock_engine.train_step.side_effect = _mock_train_step
      self.algo_config.reward_mode = "env"
      program = self._create_program(
          dataset=["p0"] * 20,
          reward_fns=[],
          max_steps=20,
          metrics_logging_options=options,
          sync_weights=False,
      )
      await program.run_async(self.mock_engine)
      program.close()
      self.assertEqual(program.step, 20)

    asyncio.run(_run())

  def test_program_logs_to_wandb_backend(self):
    async def _run():
      mock_wandb = mock.Mock()
      mock_wandb.run = mock.Mock()
      mock_wandb.run.url = "https://wandb.ai/my-org/my-project/runs/mock123"

      with mock.patch("jax.process_index", return_value=0), mock.patch.dict(
          "sys.modules", {"wandb": mock_wandb}
      ):
        wandb_backend = metrax_logging.WandbBackend(
            project="test-rl-project", name="rl-run-1"
        )
        options = metrics_logger_lib.MetricsLoggerOptions(
            log_dir="/tmp/test_wandb_dir",
            backend_kwargs={"custom_backend": [lambda: wandb_backend]},
        )

        r1 = _create_rollout_response(
            "req_0", "p0", group_index=0, reward=2.5, policy_version=0
        )
        r2 = _create_rollout_response(
            "req_1", "p0", group_index=1, reward=1.5, policy_version=0
        )
        _set_mock_poll_batches(
            self.mock_engine,
            [
                distributed_rl_engine._response_to_trajectory_item(r1),
                distributed_rl_engine._response_to_trajectory_item(r2),
            ],
        )

        self.mock_engine.train_step.return_value = {
            "updated": True,
            "metrics": datatypes.MetricsBuffer(
                id=1,
                scalar_metrics={"loss": 0.42, "learning_rate": 1e-4},
            ),
        }

        self.algo_config.reward_mode = "env"
        program = self._create_program(
            dataset=["p0"],
            reward_fns=[],
            metrics_logging_options=options,
            sync_weights=False,
        )
        await program.run_async(self.mock_engine)
        program.close()

        # Verify wandb initialization
        mock_wandb.init.assert_called_once_with(
            project="test-rl-project", name="rl-run-1", anonymous="allow"
        )

        # Verify wandb logged the RL scalar metrics with agentic_grpo_learner structure:
        # '<prefix>/<mode>/<metric_name>'
        logged_dicts = [call.args[0] for call in mock_wandb.log.call_args_list]
        logged_keys = {k for d in logged_dicts for k in d.keys()}

        self.assertIn("actor/train/loss", logged_keys)
        self.assertIn("actor/train/learning_rate", logged_keys)
        self.assertIn("rewards/train/mean", logged_keys)
        self.assertNotIn("rewards/train/env", logged_keys)
        self.assertFalse(
            any(k.startswith("trajectory_rewards/") for k in logged_keys)
        )
        self.assertIn("rewards/train/advantage/abs_mean", logged_keys)
        self.assertIn("rewards/train/advantage/nonzero_frac", logged_keys)
        self.assertIn("rollout/train/prompts/mean_length", logged_keys)
        self.assertIn("rollout/train/completions/mean_length", logged_keys)
        self.assertIn("rollout/train/total_tokens_mean", logged_keys)
        self.assertNotIn("rollout/train/staleness_mean", logged_keys)
        self.assertIn("rollout/train/version_span_mean", logged_keys)
        self.assertIn("perf/train/global_step_time", logged_keys)
        self.assertIn("orchestrator/train/policy_version", logged_keys)
        self.assertFalse(any(k.startswith("generation/") for k in logged_keys))

        # Verify wandb.finish was called on close
        mock_wandb.finish.assert_called_once()

    asyncio.run(_run())

  def test_pipelined_multi_prompt_microbatch_execution(self):
    async def _run():
      self.algo_config.num_generations = 2
      self.batch_config.mini_batch_size = 4
      mock_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.side_effect = lambda group, **kwargs: [
          mock_payload
      ] * len(group)

      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=4,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=4,
      )

      _set_mock_poll_batches(
          self.mock_engine,
          _make_trajectory_group("prompt_0", num_generations=2),
          _make_trajectory_group("prompt_1", num_generations=2),
          _make_trajectory_group("prompt_2", num_generations=2),
          _make_trajectory_group("prompt_3", num_generations=2),
      )

      program = self._create_program(
          dataset=["p0", "p1", "p2", "p3"],
          assembler=assembler,
          sync_weights=False,
      )

      await program.run_async(self.mock_engine)

      # 4 groups of 2 rollouts = 8 rollouts total.
      # train_micro_batch_size = 4 rollouts (2 groups per microbatch).
      # Total microbatches = 2.
      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      calls = self.mock_engine.train_step.call_args_list

      # First microbatch (groups 0 & 1): accumulate_gradients=True,
      # apply_optimizer=False
      self.assertTrue(calls[0].kwargs["accumulate_gradients"])
      self.assertFalse(calls[0].kwargs["apply_optimizer"])
      # Second microbatch (groups 2 & 3): accumulate_gradients=True,
      # apply_optimizer=True
      self.assertTrue(calls[1].kwargs["accumulate_gradients"])
      self.assertTrue(calls[1].kwargs["apply_optimizer"])

      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.num_rollouts, 8)
      self.assertEqual(program.last_step_result.num_microbatches, 2)

    asyncio.run(_run())

  def test_pipelined_sub_prompt_microbatch_execution(self):
    async def _run():
      self.algo_config.num_generations = 4
      self.batch_config.mini_batch_size = 1
      mock_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.side_effect = lambda group, **kwargs: [
          mock_payload
      ] * len(group)

      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=2,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=4,
          mini_batch_size=1,
      )

      _set_mock_poll_batches(
          self.mock_engine,
          _make_trajectory_group("prompt_0", num_generations=4),
      )

      program = self._create_program(
          dataset=["p0"],
          assembler=assembler,
          sync_weights=False,
      )

      await program.run_async(self.mock_engine)

      # 1 group of 4 rollouts = 4 rollouts total.
      # train_micro_batch_size = 2 rollouts (2 microbatches for the group).
      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      calls = self.mock_engine.train_step.call_args_list

      # First microbatch: accumulate_gradients=True, apply_optimizer=False
      self.assertTrue(calls[0].kwargs["accumulate_gradients"])
      self.assertFalse(calls[0].kwargs["apply_optimizer"])
      # Second microbatch: accumulate_gradients=True, apply_optimizer=True
      self.assertTrue(calls[1].kwargs["accumulate_gradients"])
      self.assertTrue(calls[1].kwargs["apply_optimizer"])

      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.num_rollouts, 4)
      self.assertEqual(program.last_step_result.num_microbatches, 2)

    asyncio.run(_run())

  def test_assembler_pad_id_must_match_batch_config(self):
    self.batch_config.pad_id = 5
    with self.assertRaisesRegex(
        ValueError, "assembler.pad_id must match batch_config.pad_id"
    ):
      self._create_program()  # self.assembler pads with 0.

  def test_assembler_dimensions_must_match_configs(self):
    mismatched_gen = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        num_generations=4,
        mini_batch_size=self.batch_config.mini_batch_size,
        max_packed_len=16,
    )
    with self.assertRaisesRegex(
        ValueError,
        "assembler.num_generations must match algo_config.num_generations",
    ):
      self._create_program(assembler=mismatched_gen)

    mismatched_mbs = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        num_generations=self.algo_config.num_generations,
        mini_batch_size=8,
        max_packed_len=16,
    )
    with self.assertRaisesRegex(
        ValueError,
        "assembler.mini_batch_size must match batch_config.mini_batch_size",
    ):
      self._create_program(assembler=mismatched_mbs)

  def test_non_positive_batch_dimensions_rejected(self):
    self.batch_config.mini_batch_size = 0
    with self.assertRaisesRegex(
        ValueError, "mini_batch_size and num_generations must be positive"
    ):
      self._create_program()

    self.batch_config.mini_batch_size = 1
    self.algo_config.num_generations = 0
    with self.assertRaisesRegex(
        ValueError, "mini_batch_size and num_generations must be positive"
    ):
      self._create_program()

  def test_program_passes_max_response_length_to_dispatch_rollouts(self):
    async def _run():
      self.batch_config.max_response_length = 512
      _set_mock_poll_batches(
          self.mock_engine,
          _make_trajectory_group(prompt_id="p0", num_generations=2),
          [],
      )
      p = self._create_program(dataset=("p0",), sync_weights=False)
      await p.run_async(self.mock_engine)
      self.mock_engine.dispatch_rollouts.assert_called_once()
      args, kwargs = self.mock_engine.dispatch_rollouts.call_args
      self.assertEqual(kwargs, {"num_generations": 2, "policy_version": 0})
      self.assertEqual(args[0][0].get("max_response_length"), 512)

    asyncio.run(_run())

  def test_weight_sync_and_prepare_rollout_policy_pass_min_policy_version(self):
    async def _run():
      # 1. On-policy (max_staleness=0) pushes min_policy_version=0 on startup
      #    and 1, 2 on subsequent weight syncs (never on dispatch_rollouts).
      pending_batches: list[list[datatypes.TrajectoryItem]] = []
      sync_calls: list[dict[str, Any]] = []
      prep_calls: list[dict[str, Any]] = []

      async def _mock_prepare(**kwargs):
        prep_calls.append(dict(kwargs))
        return kwargs["policy_version"]

      async def _mock_sync(**kwargs):
        sync_calls.append(dict(kwargs))
        return len(sync_calls)

      async def _mock_dispatch(prompts, **kwargs):
        self.assertNotIn("min_policy_version", kwargs)
        pv = kwargs["policy_version"]
        for p in prompts:
          pending_batches.append(
              _make_trajectory_group(p["prompt_id"], policy_version=pv)
          )

      async def _mock_poll(timeout_s=0.1):
        del timeout_s
        if pending_batches:
          return pending_batches.pop(0)
        await asyncio.sleep(0.005)
        return []

      self.mock_engine.prepare_rollout_policy = mock.AsyncMock(
          side_effect=_mock_prepare
      )
      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_mock_sync)
      self.mock_engine.dispatch_rollouts.side_effect = _mock_dispatch
      self.mock_engine.poll_rollouts.side_effect = _mock_poll

      self.algo_config.temperature = None
      prog_on_policy = rl_program.StandardRLProgram(
          dataset=["p0", "p1"],
          max_steps=2,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=self.assembler,
          batch_config=self.batch_config,
          sync_weights=True,
          max_staleness=0,
      )
      try:
        await prog_on_policy.run_async(self.mock_engine)
      finally:
        prog_on_policy.close()
      self.assertEqual(
          [(c["policy_version"], c["min_policy_version"]) for c in prep_calls],
          [(0, 0)],
      )
      self.assertEqual(
          [c["min_policy_version"] for c in sync_calls],
          [1, 2],
      )

      # 2. Off-policy (max_staleness=2) with relay passes tight
      #    min_policy_version = next_version - max_staleness separately from
      #    loose min_retained_policy_version = next_version - (2*S + span + 2).
      sync_calls.clear()
      relay_algo = algorithm_config.GRPOConfig(
          num_generations=2,
          beta=0.0,
          use_rollout_logps=True,
          routed_experts_encode_mode="uint8",
      )
      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=1,
          pad_id=0,
          eos_id=2,
          max_prompt_length=8,
          max_response_length=8,
      )
      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=1,
          max_prompt_length=8,
          max_response_length=8,
          pad_id=0,
          num_generations=2,
          mini_batch_size=1,
      )
      prog_relay = rl_program.StandardRLProgram(
          dataset=["p0"],
          max_steps=1,
          algo_config=relay_algo,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
          use_routed_experts_relay=True,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=assembler,
          batch_config=batch_cfg,
          max_staleness=2,
      )
      prog_relay.engine = self.mock_engine
      prog_relay.policy_version = 5
      await prog_relay._start_weight_sync()
      await prog_relay._join_inflight_sync()
      self.assertLen(sync_calls, 1)
      # next_version=6, max_staleness=2: min_policy_version=4,
      # min_retained_policy_version=6 - (4 + 0 + 2) = 0.
      self.assertEqual(sync_calls[0]["min_policy_version"], 4)
      self.assertEqual(sync_calls[0]["min_retained_policy_version"], 0)
      prog_relay.close()

    asyncio.run(_run())

  def test_program_raises_if_algo_config_temperature_is_set(self):
    algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        use_rollout_logps=False,
        reward_mode="env",
    )
    algo_config.temperature = 0.8

    with self.assertRaisesRegex(
        ValueError,
        "Do not set temperature on AlgorithmConfig",
    ):
      rl_program.StandardRLProgram(
          dataset=("p0",),
          algo_config=algo_config,
          rollout_temperature=0.8,
          rollout_returns_routed_experts=False,
      )

  def test_program_rejects_non_positive_rollout_temperature(self):
    for temperature in (0.0, -1.0, float("nan")):
      with self.subTest(temperature=temperature):
        algo_config = algorithm_config.GRPOConfig(
            num_generations=2,
            use_rollout_logps=False,
            reward_mode="env",
        )
        with self.assertRaisesRegex(ValueError, "must be positive"):
          rl_program.StandardRLProgram(
              dataset=("p0",),
              algo_config=algo_config,
              rollout_temperature=temperature,
              rollout_returns_routed_experts=False,
          )

  def test_program_sets_algo_config_temperature(self):
    algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        use_rollout_logps=False,
        reward_mode="env",
    )

    program = rl_program.StandardRLProgram(
        dataset=("p0",),
        algo_config=algo_config,
        rollout_temperature=0.8,
        rollout_returns_routed_experts=False,
    )
    self.assertIs(program.algo_config, algo_config)
    self.assertEqual(algo_config.temperature, 0.8)
    program.close()

  def test_critique_stage_forwards_algo_config_to_create_trainer_payloads(self):
    async def _run():
      program = self._create_program(
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
      )
      program.engine = self.mock_engine
      await program.raw_q.put(self._scoring_item(0))
      await program.raw_q.put(self._scoring_item(1))
      await program.raw_q.close()

      await program.critique_stage()

      self.mock_create_trainer_payloads.assert_called_once()
      self.assertIs(
          self.mock_create_trainer_payloads.call_args.kwargs["algo_config"],
          program.algo_config,
      )
      program.close()

    asyncio.run(_run())

  def test_run_async_auto_configures_worker_on_engine(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])
      mock_assembler = mock.MagicMock()
      mock_assembler.pad_id = self.batch_config.pad_id
      mock_assembler.num_generations = self.algo_config.num_generations
      mock_assembler.mini_batch_size = self.batch_config.mini_batch_size
      mock_assembler.assembly_batch_size = 2
      mock_assembler.groups_per_assembly_batch = 1
      mock_assembler.pack.return_value = [
          mock.MagicMock(spec=datatypes.RLTrainerPayload)
      ]

      program = self._create_program(
          dataset=["prompt_data_0"],
          max_steps=1,
          assembler=mock_assembler,
      )
      await program.run_async(self.mock_engine)

      self.mock_engine.configure_worker.assert_called_once_with(
          role=datatypes.Role.ACTOR,
          algo_config=program.algo_config,
          assembler=mock_assembler,
          pad_id=program.batch_config.pad_id,
          eos_id=program.eos_id,
      )
      self.assertIs(
          self.mock_engine.configure_worker.call_args.kwargs["algo_config"],
          program.algo_config,
      )

      non_fused_program = self._create_program(
          dataset=["prompt_data_0", "prompt_data_1"],
          max_steps=1,
          batch_size=2,
          assembler=mock_assembler,
      )
      self.assertFalse(non_fused_program.can_fuse_agreement_in_loss)

    asyncio.run(_run())

  def test_loss_fn_forwarded_to_configure_worker_when_set(self):
    def _custom_loss(inputs, cfg):
      del cfg
      return algorithm_config.PolicyLossOutput(
          loss_sum=-inputs.per_token_logps.sum(),
          denominator=inputs.completion_mask.sum(),
      )

    for loss_fn in (None, "grpo", _custom_loss):
      with self.subTest(loss_fn=loss_fn):
        self.mock_engine.configure_worker.reset_mock()
        program = self._create_program(
            dataset=[],
            max_steps=0,
            loss_fn=loss_fn,
            sync_weights=False,
        )
        asyncio.run(program.run_async(self.mock_engine))
        expected_kwargs = dict(
            role=datatypes.Role.ACTOR,
            algo_config=program.algo_config,
            assembler=program.assembler,
            pad_id=program.batch_config.pad_id,
            eos_id=program.eos_id,
        )
        if loss_fn is not None:
          expected_kwargs["loss_fn"] = loss_fn
        self.mock_engine.configure_worker.assert_called_once_with(
            **expected_kwargs
        )

  def test_can_fuse_agreement_in_loss_respects_effective_loss_fn(self):
    def _custom_loss(inputs, cfg):
      del cfg
      return algorithm_config.PolicyLossOutput(
          loss_sum=-inputs.per_token_logps.sum(),
          denominator=inputs.completion_mask.sum(),
      )

    for loss_fn, expected_fused in (
        (None, True),
        ("grpo", True),
        ("ppo", False),
        (_custom_loss, False),
    ):
      with self.subTest(loss_fn=loss_fn):
        program = self._create_program(
            dataset=[],
            max_steps=0,
            loss_fn=loss_fn,
            sync_weights=False,
        )
        self.assertEqual(program.algo_config.policy_loss_fn, "grpo")
        self.assertEqual(program.can_fuse_agreement_in_loss, expected_fused)

  def test_run_async_configures_worker_before_prepare_rollout_policy(self):
    async def _run():
      call_order = []
      self.mock_engine.configure_worker.side_effect = (
          lambda **kwargs: call_order.append("configure_worker")
      )
      self.mock_engine.prepare_rollout_policy = mock.AsyncMock(
          side_effect=lambda **kwargs: call_order.append(
              "prepare_rollout_policy"
          )
      )
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])

      program = self._create_program(
          dataset=["prompt_data_0"],
          max_steps=1,
          sync_weights=True,
      )
      await program.run_async(self.mock_engine)

      self.assertEqual(
          call_order, ["configure_worker", "prepare_rollout_policy"]
      )

    asyncio.run(_run())

  def test_run_async_propagates_configure_worker_failure(self):
    async def _run():
      self.mock_engine.configure_worker.side_effect = ValueError(
          "Worker configuration failed"
      )

      program = self._create_program(
          dataset=["prompt_data_0"],
          max_steps=1,
      )
      with self.assertRaisesRegex(ValueError, "Worker configuration failed"):
        await program.run_async(self.mock_engine)

      self.mock_engine.prepare_rollout_policy.assert_not_called()
      self.mock_engine.dispatch_rollouts.assert_not_called()

    asyncio.run(_run())

  def test_program_creates_sequence_packed_assembler(self):
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=None,
        batch_config=batch_assembly.BatchConfig(
            max_seq_tokens_per_device=1024,
            max_segments_per_packed_row=4,
            num_data_shards=4,
        ),
    )
    self.assertIsInstance(
        program.assembler, batch_assembly.SequencePackedBatchAssembler
    )
    self.assertEqual(program.assembler.max_packed_len, 1024)
    self.assertEqual(program.assembler.batch_size, 4)
    self.assertEqual(program.assembler.max_segments_per_packed_row, 4)

  def test_program_creates_padded_assembler(self):
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=None,
        batch_config=batch_assembly.BatchConfig(
            max_prompt_length=128,
            max_response_length=2048,
            pad_id=5,
        ),
    )
    self.assertIsInstance(
        program.assembler, batch_assembly.PaddedBatchAssembler
    )
    self.assertEqual(program.assembler.max_prompt_length, 128)
    self.assertEqual(program.assembler.max_response_length, 2048)
    self.assertEqual(program.assembler.pad_id, 5)

    self.algo_config.temperature = None
    program_override = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=None,
        batch_config=batch_assembly.BatchConfig(
            max_prompt_length=128,
            max_response_length=512,
            pad_id=5,
        ),
    )
    self.assertEqual(program_override.assembler.max_response_length, 512)

  def test_program_creates_default_assembler(self):
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=None,
    )
    self.assertIsInstance(
        program.assembler, batch_assembly.SequencePackedBatchAssembler
    )
    self.assertEqual(program.assembler.max_packed_len, 8192)

  # --- Sampler/trainer agreement (Phase 4) ---

  def test_sampler_trainer_agreement_skipped_when_use_rollout_logps_false(self):
    """When use_rollout_logps is False, agreement is skipped even with old logps."""

    async def _run():
      self.algo_config.use_rollout_logps = False
      payload_with_old_logps = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
          old_per_token_logps=np.array([-0.5, -0.2], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_with_old_logps,
          payload_with_old_logps,
      ]
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])
      program = self._create_program(dataset=["prompt_data_0"])
      await program.run_async(self.mock_engine)
      self.mock_engine.per_token_logps.assert_not_called()

    asyncio.run(_run())

  def test_sampler_trainer_agreement_fused_into_train_step_by_default(self):
    """By default with GRPO, agreement is fused into train_step without extra per_token_logps RPC."""

    async def _run():
      self.algo_config.use_rollout_logps = True
      payload_with_old_logps = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
          old_per_token_logps=np.array([-0.5, -0.2], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_with_old_logps,
          payload_with_old_logps,
      ]
      self.mock_engine.per_token_logps = mock.AsyncMock()
      self.mock_engine.train_step.return_value = {
          "updated": True,
          "metrics": datatypes.MetricsBuffer(
              id=1,
              scalar_metrics={
                  "loss": 0.5,
                  "rollout_corr/logp_diff_mean": 0.15,
              },
          ),
      }
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])
      program = self._create_program(dataset=["prompt_data_0"])
      await program.run_async(self.mock_engine)
      self.mock_engine.per_token_logps.assert_not_awaited()
      logger = program.metrics_logger
      self.assertTrue(
          logger.metric_exists("rollout_corr", "logp_diff_mean", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout_corr", "logp_diff_mean", "train"),
          0.15,
          places=5,
      )

    asyncio.run(_run())

  def test_sampler_trainer_agreement_triggered_in_train_stage(self):
    """When use_rollout_logps is True and num_iterations > 1, pre-step agreement runs."""

    async def _run():
      self.algo_config.use_rollout_logps = True
      self.algo_config.num_iterations = 2
      payload_with_old_logps = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
          old_per_token_logps=np.array([-0.5, -0.2], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_with_old_logps,
          payload_with_old_logps,
      ]

      async def _fake_per_token_logps(role, *, items, **kwargs):
        del role, kwargs
        return datatypes.LogprobsResponse(
            per_token_logps=np.full_like(
                items.completion_tokens, -0.5, dtype=np.float32
            ),
            model_version=1,
        )

      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_fake_per_token_logps
      )
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])
      program = self._create_program(dataset=["prompt_data_0"])
      await program.run_async(self.mock_engine)
      self.mock_engine.per_token_logps.assert_awaited()
      logger = program.metrics_logger
      self.assertTrue(
          logger.metric_exists("rollout_corr", "logp_diff_mean", "train")
      )
      self.assertAlmostEqual(
          logger.get_metric("rollout_corr", "logp_diff_mean", "train"),
          0.15,
          places=5,
      )

    asyncio.run(_run())

  def test_apply_sampler_trainer_agreement_records_metrics(self):
    """Helper scores actor logps and records namespaced agreement metrics."""

    async def _run():
      self.algo_config.use_rollout_logps = True
      self.algo_config.sampler_is = None
      self.algo_config.sampler_is_threshold = 2.0
      program = self._create_program()
      trainer_logps = np.array([[-0.5, -1.0, -0.2]], dtype=np.float32)
      program.engine = mock.MagicMock()
      program.engine.per_token_logps = mock.AsyncMock(
          return_value=datatypes.LogprobsResponse(
              per_token_logps=trainer_logps, model_version=1
          )
      )
      batch = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1]], dtype=np.float32),
          completion_ids=np.array([[3, 4, 5]], dtype=np.int32),
          completion_mask=np.array([[1, 1, 1]], dtype=np.float32),
          advantages=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
          completion_attention_mask=np.array([[True, True, False]]),
          old_per_token_logps=np.array([[-0.4, -1.2, -0.1]], dtype=np.float32),
      )
      acc: dict[str, Any] = {}
      out = await program._apply_sampler_trainer_agreement(batch, acc)

      program.engine.per_token_logps.assert_awaited_once()
      await_args = program.engine.per_token_logps.await_args
      self.assertEqual(await_args.args[0], datatypes.Role.ACTOR)
      req = await_args.kwargs["items"]
      self.assertIsInstance(req, datatypes.LogprobsRequest)
      self.assertEqual(req.model_role, "actor")
      self.assertEqual(req.pad_id, program.batch_config.pad_id)
      # Length-based validity reaches the actor re-scoring request.
      np.testing.assert_array_equal(
          req.token_mask, [[True, True, True, True, False]]
      )
      # BatchConfig leaves eos_id unset here, so it must resolve to pad_id
      # rather than None (TrainerWorker rejects a None eos_id).
      self.assertIsNone(program.batch_config.eos_id)
      self.assertEqual(req.eos_id, program.batch_config.pad_id)
      self.assertIn("rollout_corr/logp_diff_mean", acc)
      diff_mean_fn, diff_mean_vals = acc["rollout_corr/logp_diff_mean"]
      self.assertAlmostEqual(
          float(diff_mean_fn(diff_mean_vals)), 0.4 / 3, places=5
      )
      self.assertIn("rollout_corr/probs_pearson_corr", acc)
      # sampler_is is None -> marks agreement applied without mutating logps/weights.
      self.assertTrue(out.sampler_agreement_applied)
      self.assertIs(out.old_per_token_logps, batch.old_per_token_logps)
      self.assertIsNone(out.sampler_is_weights)
      self.assertIsNone(req.routed_experts)

    asyncio.run(_run())

  def test_apply_sampler_trainer_agreement_uses_batch_config_eos_id(self):
    """An explicit BatchConfig.eos_id reaches the actor re-scoring request."""

    async def _run():
      self.algo_config.use_rollout_logps = True
      self.algo_config.sampler_is = None
      self.batch_config.pad_id = 3
      self.batch_config.eos_id = 7
      program = self._create_program(
          assembler=batch_assembly.SequencePackedBatchAssembler(
              batch_size=1,
              num_generations=2,
              mini_batch_size=1,
              max_packed_len=16,
              pad_id=3,
          )
      )
      program.engine = mock.MagicMock()
      program.engine.per_token_logps = mock.AsyncMock(
          return_value=datatypes.LogprobsResponse(
              per_token_logps=np.array([[-0.5, -1.0]], dtype=np.float32),
              model_version=1,
          )
      )
      batch = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1]], dtype=np.float32),
          completion_ids=np.array([[4, 5]], dtype=np.int32),
          completion_mask=np.array([[1, 1]], dtype=np.float32),
          advantages=np.array([[1.0, 1.0]], dtype=np.float32),
          old_per_token_logps=np.array([[-0.4, -1.2]], dtype=np.float32),
      )
      await program._apply_sampler_trainer_agreement(batch, {})

      req = program.engine.per_token_logps.await_args.kwargs["items"]
      self.assertEqual(req.pad_id, 3)
      self.assertEqual(req.eos_id, 7)

    asyncio.run(_run())

  def test_apply_sampler_trainer_agreement_forwards_routed_experts(self):
    """Actor re-scoring must replay the same routing the loss will use."""

    async def _run():
      self.algo_config.use_rollout_logps = True
      self.algo_config.sampler_is = None
      self.algo_config.sampler_is_threshold = 2.0
      program = self._create_program()
      program.engine = mock.MagicMock()
      program.engine.per_token_logps = mock.AsyncMock(
          return_value=datatypes.LogprobsResponse(
              per_token_logps=np.array([[-0.5, -1.0, -0.2]], dtype=np.float32),
              model_version=1,
          )
      )
      routed = np.arange(5 * 2 * 2, dtype=np.int16).reshape(1, 5, 2, 2)
      batch = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1]], dtype=np.float32),
          completion_ids=np.array([[3, 4, 5]], dtype=np.int32),
          completion_mask=np.array([[1, 1, 1]], dtype=np.float32),
          advantages=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
          old_per_token_logps=np.array([[-0.4, -1.2, -0.1]], dtype=np.float32),
          routed_experts=routed,
      )
      await program._apply_sampler_trainer_agreement(batch, {})

      req = program.engine.per_token_logps.await_args.kwargs["items"]
      np.testing.assert_array_equal(req.routed_experts, routed)

    asyncio.run(_run())

  def test_apply_sampler_trainer_agreement_token_is_feeds_weights(self):
    """With sampler_is='token' the helper feeds TIS weights and trainer logps."""

    async def _run():
      self.algo_config.sampler_is = "token"
      self.algo_config.sampler_is_threshold = 2.0
      program = self._create_program()
      self.assertEqual(program.sampler_is, "token")
      self.assertEqual(program.sampler_is_threshold, 2.0)
      trainer_logps = np.array([[-0.5, -1.0, -0.2]], dtype=np.float32)
      program.engine = mock.MagicMock()
      program.engine.per_token_logps = mock.AsyncMock(
          return_value=datatypes.LogprobsResponse(
              per_token_logps=trainer_logps, model_version=1
          )
      )
      batch = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1]], dtype=np.float32),
          completion_ids=np.array([[3, 4, 5]], dtype=np.int32),
          completion_mask=np.array([[1, 1, 1]], dtype=np.float32),
          advantages=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
          old_per_token_logps=np.array([[-0.4, -1.2, -0.1]], dtype=np.float32),
      )
      acc: dict[str, Any] = {}
      out = await program._apply_sampler_trainer_agreement(batch, acc)

      self.assertTrue(out.sampler_agreement_applied)
      self.assertIsNotNone(out.sampler_is_weights)
      # old_per_token_logps is overwritten with the trainer logps.
      np.testing.assert_allclose(
          np.asarray(out.old_per_token_logps), trainer_logps
      )
      self.assertIn("rollout_corr/is_weight_mean", acc)
      self.assertIn("rollout_corr/is_weight_max", acc)
      self.assertIn("rollout_corr/is_clipped_frac", acc)

    asyncio.run(_run())

  def test_apply_sampler_trainer_agreement_sampler_rs_feeds_weights(self):
    """With sampler_rs='geometric' the helper feeds RS weights and trainer logps."""

    async def _run():
      self.algo_config.sampler_is = None
      self.algo_config.sampler_rs = "geometric"
      self.algo_config.sampler_rs_min = 0.8
      self.algo_config.sampler_rs_max = 1.25
      program = self._create_program()
      self.assertEqual(program.sampler_rs, "geometric")
      self.assertEqual(program.sampler_rs_min, 0.8)
      self.assertEqual(program.sampler_rs_max, 1.25)
      trainer_logps = np.array(
          [[-0.5, -0.5, -0.5], [-2.0, -2.0, -2.0]], dtype=np.float32
      )
      program.engine = mock.MagicMock()
      program.engine.per_token_logps = mock.AsyncMock(
          return_value=datatypes.LogprobsResponse(
              per_token_logps=trainer_logps, model_version=1
          )
      )
      batch = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2], [1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1], [1, 1]], dtype=np.float32),
          completion_ids=np.array([[3, 4, 5], [3, 4, 5]], dtype=np.int32),
          completion_mask=np.array([[1, 1, 1], [1, 1, 1]], dtype=np.float32),
          advantages=np.array(
              [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float32
          ),
          old_per_token_logps=np.array(
              [[-0.5, -0.5, -0.5], [-0.5, -0.5, -0.5]], dtype=np.float32
          ),
      )
      acc: dict[str, Any] = {}
      out = await program._apply_sampler_trainer_agreement(batch, acc)

      self.assertTrue(out.sampler_agreement_applied)
      self.assertIsNotNone(out.sampler_is_weights)
      np.testing.assert_allclose(
          np.asarray(out.sampler_is_weights),
          np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32),
      )
      np.testing.assert_allclose(
          np.asarray(out.old_per_token_logps), trainer_logps
      )
      self.assertIn("rollout_corr/rs_rejected_frac", acc)

    asyncio.run(_run())

  def test_apply_sampler_trainer_agreement_seq_logprob_error_threshold(self):
    """Sequences exceeding seq_logprob_error_threshold have completion_mask zeroed."""

    async def _run():
      self.algo_config.sampler_is = None
      self.algo_config.seq_logprob_error_threshold = 2.0
      program = self._create_program()
      self.assertEqual(program.seq_logprob_error_threshold, 2.0)
      trainer_logps = np.array(
          [[-0.5, -0.5, -0.5], [-2.0, -2.0, -2.0]], dtype=np.float32
      )
      program.engine = mock.MagicMock()
      program.engine.per_token_logps = mock.AsyncMock(
          return_value=datatypes.LogprobsResponse(
              per_token_logps=trainer_logps, model_version=1
          )
      )
      batch = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2], [1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1], [1, 1]], dtype=np.float32),
          completion_ids=np.array([[3, 4, 5], [3, 4, 5]], dtype=np.int32),
          completion_mask=np.array([[1, 1, 1], [1, 1, 1]], dtype=np.float32),
          advantages=np.array(
              [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float32
          ),
          old_per_token_logps=np.array(
              [[-0.5, -0.5, -0.5], [-0.5, -0.5, -0.5]], dtype=np.float32
          ),
      )
      acc: dict[str, Any] = {}
      out = await program._apply_sampler_trainer_agreement(batch, acc)

      np.testing.assert_array_equal(
          np.asarray(out.completion_mask),
          np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32),
      )
      np.testing.assert_allclose(
          np.asarray(out.old_per_token_logps), trainer_logps
      )
      self.assertIn("rollout_corr/seq_error_masked_frac", acc)
      masked_frac_fn, masked_frac_vals = acc[
          "rollout_corr/seq_error_masked_frac"
      ]
      self.assertAlmostEqual(
          float(masked_frac_fn(masked_frac_vals)), 0.5, places=5
      )

    asyncio.run(_run())

  def test_apply_sampler_trainer_agreement_multi_microbatch_token_weighted_and_chan_pearson(
      self,
  ):
    """Non-fused path reduces multi-microbatch metrics with token weighting and Chan's Pearson."""

    async def _run():
      self.algo_config.use_rollout_logps = True
      self.algo_config.sampler_is = "token"
      self.algo_config.sampler_is_threshold = 2.0
      program = self._create_program()

      # Microbatch 1: 4 active tokens, near-deterministic easy prompt (~ -0.01)
      # with small drift.
      mb1_old = np.array([[-0.010, -0.012, -0.010, -0.012]], dtype=np.float32)
      mb1_trainer = np.array(
          [[-0.011, -0.013, -0.011, -0.013]], dtype=np.float32
      )
      mb1_mask = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)

      # Microbatch 2: only 1 active token + 3 padded tokens, higher entropy
      # prompt (~ -0.80) with larger drift.
      mb2_old = np.array([[-0.800, 0.0, 0.0, 0.0]], dtype=np.float32)
      mb2_trainer = np.array([[-0.500, 0.0, 0.0, 0.0]], dtype=np.float32)
      mb2_mask = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

      responses = [
          datatypes.LogprobsResponse(
              per_token_logps=mb1_trainer, model_version=1
          ),
          datatypes.LogprobsResponse(
              per_token_logps=mb2_trainer, model_version=1
          ),
      ]
      program.engine = mock.MagicMock()
      program.engine.per_token_logps = mock.AsyncMock(side_effect=responses)

      batch1 = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1]], dtype=np.float32),
          completion_ids=np.array([[3, 4, 5, 6]], dtype=np.int32),
          completion_mask=mb1_mask,
          advantages=np.ones((1, 4), dtype=np.float32),
          old_per_token_logps=mb1_old,
      )
      batch2 = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[1, 2]], dtype=np.int32),
          prompt_mask=np.array([[1, 1]], dtype=np.float32),
          completion_ids=np.array([[7, 0, 0, 0]], dtype=np.int32),
          completion_mask=mb2_mask,
          advantages=np.ones((1, 4), dtype=np.float32),
          old_per_token_logps=mb2_old,
      )

      acc: dict[str, Any] = {}
      await program._apply_sampler_trainer_agreement(batch1, acc)
      await program._apply_sampler_trainer_agreement(batch2, acc)

      program._collect_and_log_step_metrics(
          all_step_items=[],
          step_advantages=[],
          step_result=None,
          trainer_metrics=None,
          num_rollouts=2,
          num_microbatches=2,
          padding_stats=[],
          packing_time_sec=0.0,
          step_time_sec=1.0,
          consumed_policy_version=1,
          log_step=0,
          sampler_agreement=acc,
      )

      # Ground-truth global metrics over the combined 5 active tokens (matching
      # the fused loss path).
      global_metrics, _, _ = rl_program.rl_common.sampler_trainer_agreement(
          np.concatenate([mb1_old, mb2_old], axis=0),
          np.concatenate([mb1_trainer, mb2_trainer], axis=0),
          np.concatenate([mb1_mask, mb2_mask], axis=0),
          sampler_is="token",
          sampler_is_threshold=2.0,
      )
      logger = program.metrics_logger
      for full_name, (expected_val, _) in global_metrics.items():
        prefix, metric_name = full_name.split("/", 1)
        logged_val = logger.get_metric(prefix, metric_name, "train")
        expected_scalar = float(
            rl_program.rl_common._metric_scalar(expected_val)
        )
        self.assertAlmostEqual(
            logged_val,
            expected_scalar,
            places=5,
            msg=f"Mismatch for {full_name}: {logged_val} vs {expected_scalar}",
        )

    asyncio.run(_run())

  def test_collect_and_log_step_metrics_logs_sampler_agreement(self):
    """Accumulated agreement metrics are reduced by their agg fn and logged."""
    program = self._create_program()
    program._collect_and_log_step_metrics(
        all_step_items=[],
        step_advantages=[],
        step_result=None,
        trainer_metrics=None,
        num_rollouts=0,
        num_microbatches=0,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=0.0,
        consumed_policy_version=0,
        log_step=0,
        sampler_agreement={
            "rollout_corr/logp_diff_mean": (np.mean, [0.2, 0.4]),
            "rollout_corr/logp_diff_max": (np.max, [0.5, 0.9]),
        },
    )
    logger = program.metrics_logger
    self.assertTrue(
        logger.metric_exists("rollout_corr", "logp_diff_mean", "train")
    )
    self.assertAlmostEqual(
        logger.get_metric("rollout_corr", "logp_diff_mean", "train"), 0.3
    )
    self.assertAlmostEqual(
        logger.get_metric("rollout_corr", "logp_diff_max", "train"), 0.9
    )

  def test_collect_and_log_step_metrics_rejects_valid_item_without_version(
      self,
  ):
    """Valid rollout without policy_version is a producer bug, not staleness 0.

    This is the only place that enforces it in PROMPT_ARRIVAL mode, whose
    `raw_q` has no staleness filter.
    """
    program = self._create_program()
    unversioned = datatypes.TrajectoryItem(
        prompt_id="p0",
        group_index=0,
        traj={
            "status": datatypes.TrajectoryStatus.SUCCEEDED,
            "trajectory_reward": 1.0,
        },
    )
    self.assertTrue(unversioned.is_valid)
    self.assertFalse(
        rl_program.trajectory_queue_manager.has_policy_version(unversioned)
    )

    with self.assertRaisesRegex(ValueError, "is missing policy_version"):
      program._collect_and_log_step_metrics(
          all_step_items=[unversioned],
          num_rollouts=1,
          num_microbatches=0,
          padding_stats=[],
          packing_time_sec=0.0,
          step_time_sec=0.0,
          consumed_policy_version=0,
          log_step=0,
      )

    # The same item as an invalid tombstone is skipped, not rejected.
    tombstone = datatypes.TrajectoryItem(
        prompt_id="p0",
        group_index=1,
        traj={"status": datatypes.TrajectoryStatus.FAILED},
    )
    program._collect_and_log_step_metrics(
        all_step_items=[tombstone],
        num_rollouts=1,
        num_microbatches=0,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=0.0,
        consumed_policy_version=0,
        log_step=0,
    )
    self.assertFalse(
        program.metrics_logger.metric_exists(
            "rollout", "staleness_mean", "train"
        )
    )

  def _scoring_item(self, group_index, *, masked=False, failed=False):
    """A Token-mode trajectory as the collector hands it to critique."""
    return datatypes.TrajectoryItem(
        prompt_id="p0",
        group_index=group_index,
        start_step=0,
        traj={
            "policy_versions": [0],
            "status": (
                datatypes.TrajectoryStatus.FAILED
                if failed
                else datatypes.TrajectoryStatus.SUCCEEDED
            ),
            "trajectory_reward": 0.0,
            "conversation_text": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
            ],
            "conversation_masks": (
                np.zeros(2, dtype=np.float32)
                if masked
                else np.ones(2, dtype=np.float32)
            ),
        },
        metadata={"group_index": group_index},
    )

  def test_critique_stage_skips_reward_fns_for_masked_items(self):
    async def _run():
      scored_group_indices = []

      def reward_fn(prompts, completions, group_index, **_):
        del prompts, completions
        scored_group_indices.extend(group_index)
        return [1.0] * len(group_index)

      program = self._create_program(reward_fns=[reward_fn])
      program.engine = self.mock_engine
      await program.raw_q.put(self._scoring_item(0))
      await program.raw_q.put(self._scoring_item(1, masked=True))
      await program.raw_q.close()

      await program.critique_stage()

      # The masked rollout is scored 0.0 outright: running the reward function
      # over its truncated conversation would grade a broken trajectory.
      self.assertEqual(scored_group_indices, [0])
      rewards = self.mock_create_trainer_payloads.call_args.kwargs["rewards"]
      self.assertEqual(rewards, [1.0, 0.0])
      program.close()

    asyncio.run(_run())

  def test_critique_stage_skips_reward_fns_for_failed_items(self):
    async def _run():
      reward_fn = mock.MagicMock(
          __name__="reward_fn",
          side_effect=lambda prompts, completions, **_: [1.0] * len(prompts),
      )
      program = self._create_program(reward_fns=[reward_fn])
      program.engine = self.mock_engine
      await program.raw_q.put(self._scoring_item(0))
      await program.raw_q.put(self._scoring_item(1, failed=True))
      await program.raw_q.close()

      await program.critique_stage()

      reward_fn.assert_called_once()
      rewards = self.mock_create_trainer_payloads.call_args.kwargs["rewards"]
      self.assertEqual(rewards, [1.0, 0.0])
      program.close()

    asyncio.run(_run())

  def test_critique_stage_adds_no_steps_to_token_mode_trajectories(self):
    async def _run():
      self.algo_config.reward_mode = "env"
      program = self._create_program(reward_fns=[])
      program.engine = self.mock_engine
      await program.raw_q.put(self._scoring_item(0))
      await program.raw_q.put(self._scoring_item(1))
      await program.raw_q.close()

      await program.critique_stage()
      scored_group = await program.scored_q.get()
      self.assertIsNotNone(scored_group)
      assert scored_group is not None

      # Token-mode turns live in `conversation_text`; an empty `steps` list
      # would read as a rollout with no turns.
      for item in scored_group.items:
        self.assertNotIn("steps", item.traj)
      program.close()

    asyncio.run(_run())

  def test_critique_stage_skips_extract_reward_for_invalid_items_when_no_reward_fns(
      self,
  ):
    async def _run():
      self.algo_config.reward_mode = "env"
      program = self._create_program(reward_fns=[])
      program.engine = self.mock_engine
      valid_item = datatypes.TrajectoryItem(
          prompt_id="p0",
          group_index=0,
          traj={
              "policy_versions": [0],
              "status": datatypes.TrajectoryStatus.SUCCEEDED,
              "trajectory_reward": 2.5,
              "conversation_masks": np.ones(2, dtype=np.float32),
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
      )
      # Invalid item missing 'trajectory_reward' (or traj=None) should not raise
      # KeyError/TypeError in _extract_reward.
      invalid_item = datatypes.TrajectoryItem(
          prompt_id="p0",
          group_index=1,
          traj={
              "status": datatypes.TrajectoryStatus.FAILED,
              "conversation_masks": np.zeros(2, dtype=np.float32),
          },
      )
      await program.raw_q.put(valid_item)
      await program.raw_q.put(invalid_item)
      await program.raw_q.close()

      await program.critique_stage()

      rewards = self.mock_create_trainer_payloads.call_args.kwargs["rewards"]
      self.assertEqual(rewards, [2.5, 0.0])
      program.close()

    asyncio.run(_run())

  def test_critique_stage_evaluates_unmasked_max_steps_and_skips_timeout(
      self,
  ):
    async def _run():
      reward_fn = mock.MagicMock(
          __name__="reward_fn",
          side_effect=lambda prompts, completions, **_: [0.75] * len(prompts),
      )
      program = self._create_program(reward_fns=[reward_fn])
      program.engine = self.mock_engine
      unmasked_max_steps_item = datatypes.TrajectoryItem(
          prompt_id="p0",
          group_index=0,
          traj={
              "policy_versions": [0],
              "trajectory_reward": 0.0,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
              "status": datatypes.TrajectoryStatus.MAX_STEPS_REACHED,
              "prompt_tokens": np.array([1, 2], dtype=np.int32),
              "conversation_tokens": np.array([3, 4], dtype=np.int32),
              "conversation_masks": np.ones(2, dtype=np.float32),
          },
          metadata={"group_index": 0},
      )
      unmasked_timeout_item = datatypes.TrajectoryItem(
          prompt_id="p0",
          group_index=1,
          traj={
              "trajectory_reward": 0.0,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
              "status": datatypes.TrajectoryStatus.TIMEOUT,
              "prompt_tokens": np.array([1, 2], dtype=np.int32),
              "conversation_tokens": np.array([3, 4], dtype=np.int32),
              "conversation_masks": np.ones(2, dtype=np.float32),
          },
          metadata={"group_index": 1},
      )
      await program.raw_q.put(unmasked_max_steps_item)
      await program.raw_q.put(unmasked_timeout_item)
      await program.raw_q.close()

      await program.critique_stage()

      # MAX_STEPS_REACHED with non-zero masks (overlong_filter=False) is valid
      # and scored, whereas TIMEOUT is always invalid and skipped.
      self.assertEqual(reward_fn.call_count, 1)
      rewards = self.mock_create_trainer_payloads.call_args.kwargs["rewards"]
      self.assertEqual(rewards, [0.75, 0.0])
      program.close()

    asyncio.run(_run())

  def _masked_metrics_items(self):
    """One healthy and one masked-out item."""
    items = []
    for group_index, mask in enumerate([np.ones(2), np.zeros(2)]):
      item = self._scoring_item(group_index, masked=not mask.any())
      items.append(item)
    return items

  def test_collect_and_log_step_metrics_logs_invalid_trajectory_frac(self):
    program = self._create_program()
    items = self._masked_metrics_items()
    _, reward_log_metrics = rl_program.score_group(
        items, reward_manager=program.reward_manager, mode=program.mode
    )

    program._collect_and_log_step_metrics(
        all_step_items=items,
        reward_log_metrics=[reward_log_metrics],
        step_advantages=[0.5, 0.0],
        step_result=None,
        trainer_metrics=None,
        num_rollouts=2,
        num_microbatches=1,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=0.0,
        consumed_policy_version=0,
        log_step=0,
    )

    logger = program.metrics_logger
    self.assertAlmostEqual(
        logger.get_metric("rollout", "invalid_trajectory_frac", "train"), 0.5
    )
    # Reward metrics reflect only valid trajectories.
    self.assertAlmostEqual(logger.get_metric("rewards", "mean", "train"), 1.0)
    self.assertFalse(logger.metric_exists("rewards", "valid_mean", "train"))
    program.close()

  def test_collect_and_log_step_metrics_skips_rewards_when_all_invalid(self):
    program = self._create_program()
    all_invalid_items = [
        self._scoring_item(0, masked=True),
        self._scoring_item(1, failed=True),
    ]

    program._collect_and_log_step_metrics(
        all_step_items=all_invalid_items,
        step_advantages=[0.0, 0.0],
        step_result=None,
        trainer_metrics=None,
        num_rollouts=2,
        num_microbatches=1,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=0.0,
        consumed_policy_version=0,
        log_step=0,
    )

    logger = program.metrics_logger
    self.assertAlmostEqual(
        logger.get_metric("rollout", "invalid_trajectory_frac", "train"), 1.0
    )
    self.assertFalse(logger.metric_exists("rewards", "mean", "train"))
    program.close()

  def test_collect_and_log_step_metrics_logs_filtered_groups_metrics(self):
    program = self._create_program()

    filtered_groups = [
        [self._scoring_item(0), self._scoring_item(1)],
        [self._scoring_item(2)],
    ]

    metrics_summary = program._collect_and_log_step_metrics(
        all_step_items=[],
        step_advantages=[],
        step_result=None,
        trainer_metrics=None,
        num_rollouts=0,
        num_microbatches=1,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=0.0,
        consumed_policy_version=0,
        log_step=0,
        filtered_groups=filtered_groups,
    )

    logger = program.metrics_logger
    self.assertEqual(
        logger.get_metric("rollout", "filtered_groups_count", "train"), 2.0
    )
    self.assertEqual(
        logger.get_metric("rollout", "filtered_trajectories_count", "train"),
        3.0,
    )
    self.assertEqual(metrics_summary["filtered_groups_count"], 2)
    self.assertEqual(metrics_summary["filtered_trajectories_count"], 3)
    program.close()

  def test_drain_filtered_groups_drains_raw_queue(self):
    program = self._create_program()

    item0 = self._scoring_item(0)

    async def _test():
      program.raw_q._filtered_groups.append([item0])

      drained = await program._drain_filtered_groups()
      self.assertEqual(drained, [[item0]])

      # Subsequent drain should be empty
      drained_again = await program._drain_filtered_groups()
      self.assertEqual(drained_again, [])

    asyncio.run(_test())
    program.close()

  def test_train_loop_drains_and_logs_filtered_groups(self):
    async def _run():
      _set_mock_poll_batches(self.mock_engine, _make_trajectory_group(), [])
      program = self._create_program(
          dataset=["prompt_data_0"],
          max_steps=1,
      )

      # Inject a filtered group into raw_q
      filtered_item = self._scoring_item(99)
      program.raw_q._filtered_groups.append([filtered_item])

      await program.run_async(self.mock_engine)

      # Verify that raw_q._filtered_groups was drained
      self.assertEqual(len(program.raw_q._filtered_groups), 0)

      # Verify metric was logged
      logger = program.metrics_logger
      self.assertEqual(
          logger.get_metric("rollout", "filtered_groups_count", "train"), 1.0
      )
      self.assertEqual(
          logger.get_metric("rollout", "filtered_trajectories_count", "train"),
          1.0,
      )
      program.close()

    asyncio.run(_run())

  def test_critique_stage_preserves_is_valid_for_degenerate_group_survivor(
      self,
  ):
    async def _run():
      # Simulate a degenerate group (1 valid + 1 masked) where both trainer
      # payloads receive zeroed completion_mask.
      zero_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.ones(2, dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.zeros(2, dtype=np.float32),
          advantages=np.zeros(2, dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          zero_payload,
          zero_payload,
      ]
      program = self._create_program(
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)]
      )
      program.engine = self.mock_engine
      await program.raw_q.put(self._scoring_item(0))
      await program.raw_q.put(self._scoring_item(1, masked=True))
      await program.raw_q.close()

      await program.critique_stage()
      scored_group = await program.scored_q.get()
      self.assertIsNotNone(scored_group)
      assert scored_group is not None

      self.assertTrue(scored_group.items[0].is_valid)
      self.assertFalse(scored_group.items[1].is_valid)

      program._collect_and_log_step_metrics(
          all_step_items=list(scored_group.items),
          reward_log_metrics=[scored_group.reward_log_metrics],
          step_advantages=[0.0, 0.0],
          step_result=None,
          trainer_metrics=None,
          num_rollouts=2,
          num_microbatches=1,
          padding_stats=[],
          packing_time_sec=0.0,
          step_time_sec=0.0,
          consumed_policy_version=0,
          log_step=0,
      )
      logger = program.metrics_logger
      self.assertAlmostEqual(
          logger.get_metric("rollout", "invalid_trajectory_frac", "train"), 0.5
      )
      self.assertAlmostEqual(logger.get_metric("rewards", "mean", "train"), 1.0)
      program.close()

    asyncio.run(_run())

  def test_critique_stage_raises_on_payload_count_mismatch_without_enqueuing(
      self,
  ):
    async def _run():
      self.mock_create_trainer_payloads.return_value = [
          self.mock_create_trainer_payloads.return_value[0]
      ]
      self.algo_config.reward_mode = "env"
      program = self._create_program(reward_fns=[])
      program.engine = self.mock_engine
      await program.raw_q.put(self._scoring_item(0))
      await program.raw_q.put(self._scoring_item(1))
      await program.raw_q.close()

      with self.assertRaisesRegex(
          ValueError,
          r"create_trainer_payloads returned 1 payloads for a group of 2 items",
      ):
        await program.critique_stage()

      await program.scored_q.close()
      self.assertIsNone(await program.scored_q.get())
      program.close()

    asyncio.run(_run())

  def test_critique_stage_raises_on_raw_group_size_mismatch_without_enqueuing(
      self,
  ):
    async def _run():
      self.algo_config.reward_mode = "env"
      program = self._create_program(reward_fns=[])
      program.engine = self.mock_engine
      program.raw_q = rl_program.TrajectoryQueueManager.create(
          num_generations=2,
          filter_fn=lambda g: g[:1],
      )
      await program.raw_q.put(self._scoring_item(0))
      await program.raw_q.put(self._scoring_item(1))
      await program.raw_q.close()

      with self.assertRaisesRegex(
          ValueError,
          r"raw_q returned a group of 1 items; expected num_generations=2",
      ):
        await program.critique_stage()

      await program.scored_q.close()
      self.assertIsNone(await program.scored_q.get())
      program.close()

    asyncio.run(_run())

  def test_trajectory_logger_initialization(self):
    self.algo_config.reward_mode = "env"
    with mock.patch(
        "tunix.utils.trajectory_logger.AsyncTrajectoryLogger"
    ) as mock_logger_cls:
      mock_logger_inst = mock.MagicMock()
      mock_logger_cls.return_value = mock_logger_inst

      # Case 1: derived from metrics_logging_options.log_dir
      program1 = rl_program.StandardRLProgram(
          dataset=["prompt_0"],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          metrics_logging_options=metrics_logger_lib.MetricsLoggerOptions(
              log_dir="/tmp/metrics_dir"
          ),
      )
      mock_logger_cls.assert_called_with("/tmp/metrics_dir/trajectories")
      self.assertIs(program1.trajectory_logger, mock_logger_inst)

      # Case 2: explicit trajectory_log_dir
      mock_logger_cls.reset_mock()
      self.algo_config.temperature = None
      program2 = rl_program.StandardRLProgram(
          dataset=["prompt_0"],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          trajectory_log_dir="/custom/trajectories",
      )
      mock_logger_cls.assert_called_with("/custom/trajectories")
      self.assertIs(program2.trajectory_logger, mock_logger_inst)

      # Case 3: disabled when no log_dir provided
      self.algo_config.temperature = None
      program3 = rl_program.StandardRLProgram(
          dataset=["prompt_0"],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
      )
      self.assertIsNone(program3.trajectory_logger)

  def test_log_consumed_trajectories(self):
    self.algo_config.reward_mode = "env"
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
    )
    mock_traj_logger = mock.MagicMock()
    program.trajectory_logger = mock_traj_logger

    # A real Token-mode trajectory dict, matching what the collector produces.
    # A MagicMock here would make the reward assertion pass for the wrong
    # reason, since float(MagicMock()) happens to return 1.0.
    traj = {
        "policy_versions": [2],
        "status": datatypes.TrajectoryStatus.SUCCEEDED,
        "trajectory_reward": 1.0,
        "conversation_text": [
            {"role": "user", "content": "Q: What is 2+2?\nA:"},
            {"role": "assistant", "content": "4"},
        ],
    }
    item = datatypes.TrajectoryItem(
        traj_id="traj_1",
        prompt_id="prompt_1",
        group_index=0,
        prompt_tokens=[1, 2],
        completion_tokens=[3, 4],
        metadata={
            "question": "What is 2+2?",
            "prompt": "Q: What is 2+2?\nA:",
            "gold_answer": "4",
        },
        traj=traj,
    )

    program._log_consumed_trajectories(
        [item],
        log_step=3,
        consumed_policy_version=3,
    )

    mock_traj_logger.log_item_async.assert_called_once()
    row = mock_traj_logger.log_item_async.call_args[0][0]
    self.assertEqual(row["global_step"], 3)
    self.assertEqual(row["consumed_policy_version"], 3)
    self.assertEqual(row["prompt_id"], "prompt_1")
    self.assertEqual(row["group_index"], 0)
    self.assertEqual(row["rollout_policy_version"], 2)
    self.assertEqual(row["status"], "SUCCEEDED")
    self.assertEqual(row["reward"], 1.0)
    self.assertEqual(row["question"], "What is 2+2?")
    self.assertEqual(row["prompt"], "Q: What is 2+2?\nA:")
    # Only the assistant turn, never the prompt that precedes it.
    self.assertEqual(row["completion"], "4")
    self.assertEqual(row["gold_answer"], "4")
    self.assertEqual(row["prompt_tokens"], [1, 2])
    self.assertEqual(row["completion_tokens"], [3, 4])
    self.assertEqual(row["metadata"], item.metadata)
    self.assertEqual(row["trajectory"], traj)

    multi_turn_item = datatypes.TrajectoryItem(
        traj_id="traj_multi",
        prompt_id="prompt_multi",
        group_index=1,
        prompt_tokens=[1, 2],
        completion_tokens=[3, 4],
        metadata={
            "question": "What is 2+2?",
        },
        traj={**traj, "policy_versions": [1, 4]},
    )
    program._log_consumed_trajectories(
        [multi_turn_item],
        log_step=4,
        consumed_policy_version=5,
    )
    multi_row = mock_traj_logger.log_item_async.call_args[0][0]
    self.assertEqual(multi_row["rollout_policy_version"], 4)

    program.close()
    mock_traj_logger.stop.assert_called_once()

  def test_log_consumed_trajectories_reward_distinction(self):
    self.algo_config.reward_mode = "env"
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
    )
    mock_traj_logger = mock.MagicMock()
    program.trajectory_logger = mock_traj_logger

    # Case 1: Actual zero reward (should log 0.0)
    zero_reward_item = datatypes.TrajectoryItem(
        prompt_id="p_zero",
        group_index=0,
        traj={"status": "FAILED", "trajectory_reward": 0.0},
    )
    # Case 2: Reward not available / None (should log None, not 0.0)
    none_reward_item = datatypes.TrajectoryItem(
        prompt_id="p_none",
        group_index=1,
        traj={"status": "RUNNING"},
    )
    # Case 3: No traj object at all (should log None, not 0.0)
    no_traj_item = datatypes.TrajectoryItem(
        prompt_id="p_notraj",
        group_index=2,
        traj=None,
    )

    program._log_consumed_trajectories(
        [zero_reward_item, none_reward_item, no_traj_item],
        log_step=1,
        consumed_policy_version=1,
    )

    self.assertEqual(mock_traj_logger.log_item_async.call_count, 3)
    rows = [
        call[0][0] for call in mock_traj_logger.log_item_async.call_args_list
    ]

    self.assertEqual(rows[0]["reward"], 0.0)
    self.assertIsNone(rows[1]["reward"])
    self.assertIsNone(rows[2]["reward"])

    program.close()

  def test_log_consumed_trajectories_multi_turn_includes_env_messages(self):
    self.algo_config.reward_mode = "env"
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
    )
    mock_traj_logger = mock.MagicMock()
    program.trajectory_logger = mock_traj_logger

    traj = {
        "status": datatypes.TrajectoryStatus.SUCCEEDED,
        "trajectory_reward": 1.0,
        "conversation_text": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix bug in foo.py"},
            {"role": "assistant", "content": "ls -l"},
            {"role": "user", "content": "foo.py bar.py"},
            {"role": "assistant", "content": "done"},
        ],
    }
    item = datatypes.TrajectoryItem(
        prompt_id="prompt_multi",
        group_index=0,
        traj=traj,
    )

    program._log_consumed_trajectories(
        [item], log_step=1, consumed_policy_version=1
    )

    mock_traj_logger.log_item_async.assert_called_once()
    row = mock_traj_logger.log_item_async.call_args[0][0]
    expected_completion = (
        "[assistant]: ls -l\n[environment]: foo.py bar.py\n[assistant]: done"
    )
    self.assertEqual(row["completion"], expected_completion)
    self.assertEqual(row["prompt"], "Fix bug in foo.py")
    program.close()

  def test_log_consumed_trajectories_extracts_prompt_and_gold_without_env_config(
      self,
  ):
    self.algo_config.reward_mode = "env"
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
    )
    mock_traj_logger = mock.MagicMock()
    program.trajectory_logger = mock_traj_logger

    item = datatypes.TrajectoryItem(
        prompt_id="prompt_gsm",
        group_index=0,
        metadata={
            "question": "Q0",
            "answer": "0",
            "env_config": {"question": "stale", "gold_answer": "stale"},
        },
        traj={
            "status": datatypes.TrajectoryStatus.SUCCEEDED,
            "trajectory_reward": 1.0,
            "conversation_text": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Solve Q0"},
                {"role": "assistant", "content": "0"},
            ],
        },
    )

    program._log_consumed_trajectories(
        [item], log_step=1, consumed_policy_version=1
    )

    row = mock_traj_logger.log_item_async.call_args[0][0]
    self.assertEqual(row["prompt"], "Solve Q0")
    self.assertEqual(row["question"], "Q0")
    self.assertEqual(row["gold_answer"], "0")
    self.assertNotIn("env_config", row["metadata"])
    program.close()

    self.assertEqual(
        rl_program._extract_rollout_prompt({"prompt": "Explicit"}, []),
        "Explicit",
    )
    self.assertEqual(rl_program._extract_rollout_prompt({}, "raw_string"), "")
    self.assertEqual(
        rl_program._extract_rollout_prompt(
            {}, [{"role": "system", "content": "sys"}]
        ),
        "",
    )
    self.assertEqual(
        rl_program._extract_rollout_prompt(
            {}, ["non_dict_entry", {"role": "user", "content": "Solve Q1"}]
        ),
        "Solve Q1",
    )

  def test_critique_stage_passes_concatenated_assistant_text_and_metadata(
      self,
  ):
    async def _run():
      expected_prompt = (
          "Put your reasoning inside <reasoning>...</reasoning> tags and your"
          " answer inside <answer>\\boxed{}</answer> tags."
      )
      items = [
          datatypes.TrajectoryItem(
              prompt_id="p_math",
              group_index=0,
              traj={
                  "policy_versions": [0],
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "trajectory_reward": 0.0,
                  "conversation_masks": np.ones(2, dtype=np.float32),
                  "conversation_text": [
                      {"role": "system", "content": "you are a math tutor"},
                      {
                          "role": "user",
                          "content": expected_prompt,
                      },
                      {
                          "role": "assistant",
                          "content": "<reasoning>2+2=4.</reasoning>",
                      },
                      {"role": "user", "content": "continue"},
                      {
                          "role": "assistant",
                          "content": "<answer>\\boxed{4}</answer>",
                      },
                  ],
              },
              metadata={
                  "gold_answer": "4",
                  "num_generations": 999,
                  "routed_experts": "ignored",
                  "env_config": {"id": 1},
                  "lineage": "ignored",
                  "opd_teacher": "ignored",
                  "trajectory_rewards": [999.0],
                  "only_on_first": "dropped",
              },
          ),
          datatypes.TrajectoryItem(
              prompt_id="p_math",
              group_index=1,
              traj={
                  "policy_versions": [0],
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "trajectory_reward": 0.0,
                  "conversation_masks": np.ones(2, dtype=np.float32),
                  "conversation_text": [
                      {
                          "role": "user",
                          "content": expected_prompt,
                      },
                      {
                          "role": "assistant",
                          "content": "<answer>\\boxed{5}</answer>",
                      },
                  ],
              },
              metadata={
                  "gold_answer": "4",
                  "num_generations": 999,
                  "routed_experts": "ignored",
                  "env_config": {"id": 1},
                  "lineage": "ignored",
                  "opd_teacher": "ignored",
                  "trajectory_rewards": [999.0],
              },
          ),
      ]
      captured = {}

      def reward_fn(
          prompts: Sequence[str],
          completions: Sequence[str],
          gold_answer: Sequence[str],
          num_generations: int,
          **kwargs: Any,
      ) -> list[float]:
        captured["prompts"] = list(prompts)
        captured["completions"] = list(completions)
        captured["gold_answer"] = list(gold_answer)
        captured["num_generations"] = num_generations
        captured["extra_kwargs"] = dict(kwargs)
        return [1.0, 0.0]

      self.algo_config.num_generations = 2
      program = self._create_program(reward_fns=[reward_fn])
      program.engine = self.mock_engine
      for item in items:
        await program.raw_q.put(item)
      await program.raw_q.close()
      await program.critique_stage()

      scored_group = await program.scored_q.get()
      self.assertIsNotNone(scored_group)
      assert scored_group is not None
      self.assertEqual(
          [it.traj["trajectory_reward"] for it in scored_group.items],
          [1.0, 0.0],
      )
      self.assertEqual(captured["prompts"], [expected_prompt, expected_prompt])
      self.assertEqual(
          captured["completions"],
          [
              "<reasoning>2+2=4.</reasoning><answer>\\boxed{4}</answer>",
              "<answer>\\boxed{5}</answer>",
          ],
      )
      self.assertEqual(captured["gold_answer"], ["4", "4"])
      # num_generations comes from algo_config (2), not item.metadata (999).
      self.assertEqual(captured["num_generations"], 2)
      # trajectory_rewards comes from item.traj (0.0), not
      # item.metadata (999.0).
      self.assertEqual(
          captured["extra_kwargs"]["trajectory_rewards"], [0.0, 0.0]
      )
      for excluded_key in (
          "prompts",
          "completions",
          "routed_experts",
          "num_generations",
          "env_config",
          "lineage",
          "opd_teacher",
      ):
        self.assertNotIn(excluded_key, captured["extra_kwargs"])
      self.assertNotIn("only_on_first", captured["extra_kwargs"])
      program.close()

      # A reward_fn that declares only (prompts, completions) without **kwargs
      # succeeds cleanly, while a trajectory without a "user" role turn fails
      # loudly in datatypes.prompt_text.
      def prompts_completions_only_fn(
          prompts: Sequence[str],
          completions: Sequence[str],
      ) -> list[float]:
        self.assertEqual(list(prompts), [expected_prompt, expected_prompt])
        return [float(len(c)) for c in completions]

      prog_simple = self._create_program(
          reward_fns=[prompts_completions_only_fn]
      )
      prog_simple.engine = self.mock_engine
      for item in items:
        await prog_simple.raw_q.put(item)
      await prog_simple.raw_q.close()
      await prog_simple.critique_stage()
      scored_simple = await prog_simple.scored_q.get()
      assert scored_simple is not None
      self.assertEqual(
          [it.traj["trajectory_reward"] for it in scored_simple.items],
          [
              float(
                  len(
                      "<reasoning>2+2=4.</reasoning><answer>\\boxed{4}</answer>"
                  )
              ),
              float(len("<answer>\\boxed{5}</answer>")),
          ],
      )
      prog_simple.close()

      no_user_items = [
          datatypes.TrajectoryItem(
              prompt_id="p_env",
              group_index=idx,
              traj={
                  "policy_versions": [0],
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "trajectory_reward": 0.0,
                  "conversation_masks": np.ones(2, dtype=np.float32),
                  "conversation_text": [
                      {"role": "assistant", "content": "act" * (idx + 1)},
                  ],
              },
              metadata={"extra_col": "unused"},
          )
          for idx in range(2)
      ]
      prog_no_user = self._create_program(
          reward_fns=[prompts_completions_only_fn]
      )
      with self.assertRaisesRegex(
          ValueError,
          "Expected conversation_text to contain at least one 'user' message",
      ):
        rl_program.score_group(
            no_user_items,
            reward_manager=prog_no_user.reward_manager,
            mode=prog_no_user.mode,
        )
      prog_no_user.close()

    asyncio.run(_run())

  def test_staleness_filtered_groups_release_dispatch_capacity_and_avoid_deadlock(
      self,
  ):
    async def _run():
      # Configure batch_size=1, max_staleness=1 -> max_groups_ahead = 2.
      # With 3 prompts in dataset, prompts 0 and 1 saturate _dispatch_capacity.
      # When prompts 0 and 1 return stale trajectories (policy_version=0 while
      # program.policy_version=5), raw_q filters both groups out and releases
      # their 2 tokens so prompt_2 can be dispatched to complete step 0.
      self.algo_config.reward_mode = "env"
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=["prompt_0", "prompt_1", "prompt_2"],
          reward_fns=[],
          assembler=self.assembler,
          batch_size=1,
          max_staleness=1,
          max_steps=1,
      )
      program.policy_version = 5

      pending_responses: list[datatypes.TrajectoryItem] = []

      async def _mock_dispatch(prompts, **kwargs):
        del kwargs
        for prompt_item in prompts:
          prompt_id = prompt_item["prompt_id"]
          ver = 0 if prompt_id in ("prompt_0", "prompt_1") else 5
          for g_idx in range(2):
            resp = _create_rollout_response(
                f"{prompt_id}_{g_idx}",
                prompt_id,
                group_index=g_idx,
                policy_version=ver,
            )
            pending_responses.append(
                distributed_rl_engine._response_to_trajectory_item(resp)
            )

      async def _mock_poll():
        if pending_responses:
          batch = list(pending_responses)
          pending_responses.clear()
          return batch
        await asyncio.sleep(0.005)
        return []

      self.mock_engine.dispatch_rollouts.side_effect = _mock_dispatch
      self.mock_engine.poll_rollouts.side_effect = _mock_poll

      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=5.0)

      self.assertEqual(self.mock_engine.dispatch_rollouts.call_count, 3)
      self.assertEqual(program.raw_q.filtered_groups_count, 0)
      self.assertEqual(
          program.metrics_logger.get_metric(
              "rollout", "filtered_groups_count", "train"
          ),
          2.0,
      )
      self.assertEqual(
          program.metrics_logger.get_metric(
              "rollout", "filtered_trajectories_count", "train"
          ),
          4.0,
      )
      self.assertTrue(program.dispatch_window.is_released)
      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.step, 0)
      self.assertEqual(program.last_step_result.num_rollouts, 2)
      program.close()

    asyncio.run(_run())

  def test_relay_batch_config_requires_explicit_prompt_and_response_lengths(
      self,
  ):
    relay_algo = algorithm_config.GRPOConfig(
        num_generations=2,
        beta=0.0,
        routed_experts_encode_mode="int16",
    )
    with self.assertRaisesRegex(
        ValueError, "BatchConfig.max_prompt_length must be positive"
    ):
      rl_program.StandardRLProgram(
          algo_config=relay_algo,
          dataset=["p0"],
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=1,
              max_prompt_length=None,
              max_response_length=8,
          ),
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
      )
    relay_algo.temperature = None
    with self.assertRaisesRegex(
        ValueError, "BatchConfig.max_response_length must be positive"
    ):
      rl_program.StandardRLProgram(
          algo_config=relay_algo,
          dataset=["p0"],
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=1,
              max_prompt_length=8,
              max_response_length=None,
          ),
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
      )

  def test_relay_two_phase_pipeline_plumbs_spec_fetch_release_and_sync_bound(
      self,
  ):
    async def _run():
      self.algo_config.routed_experts_encode_mode = "uint8"
      self.mock_create_trainer_payloads.side_effect = (
          self._orig_create_trainer_payloads
      )
      ref0 = datatypes.RoutedExpertsRef(
          worker_id="w0", instance_id="inst0", ref_id=11
      )
      ref1 = datatypes.RoutedExpertsRef(
          worker_id="w1", instance_id="inst1", ref_id=22
      )
      arr0 = np.full((6, 2, 2), 3, dtype=np.uint8)
      arr1 = np.full((6, 2, 2), 5, dtype=np.uint8)
      self.mock_engine.fetch_routed_experts.return_value = (
          rl_engine_interface.RoutedExpertsFetchResult(
              fetched={ref0: arr0, ref1: arr1}, failed_refs=frozenset()
          )
      )
      self.mock_engine.get_metrics = mock.AsyncMock(
          return_value=[{
              "staging/used_bytes": 0,
              "staging/reserved_bytes": 0,
              "staging/zombie_evictions_total": 1,
          }]
      )

      group = [
          datatypes.TrajectoryItem(
              prompt_id="prompt_0",
              group_index=g,
              traj={
                  "conversation_text": [
                      {"role": "user", "content": "q"},
                      {"role": "assistant", "content": f"a{g}"},
                  ],
                  "prompt_tokens": np.array([1, 2], dtype=np.int32),
                  "conversation_tokens": np.array([3, 4], dtype=np.int32),
                  "conversation_masks": np.array([1, 1], dtype=np.int32),
                  "old_logprobs": np.array([-0.2, -0.3], dtype=np.float32),
                  "trajectory_reward": 1.0 if g == 0 else -1.0,
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "policy_versions": [0],
              },
              prompt_tokens=np.array([1, 2], dtype=np.int32),
              completion_tokens=np.array([3, 4], dtype=np.int32),
              routed_experts_ref=ref0 if g == 0 else ref1,
              metadata={
                  "prompt_idx": 0,
                  "batch_idx": 0,
                  "intra_batch_idx": 0,
              },
          )
          for g in range(2)
      ]
      _set_mock_poll_batches(self.mock_engine, group, [])

      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=1,
          train_micro_batch_size=1,
          max_seq_token_per_tpu=16,
          max_prompt_length=8,
          max_response_length=8,
      )
      assembler = batch_assembly.SequencePackedBatchAssembler(
          batch_size=1,
          num_generations=2,
          mini_batch_size=1,
          max_packed_len=16,
      )
      reader = sdk_metrics_export.InMemoryMetricReader()
      provider = sdk_metrics.MeterProvider(metric_readers=[reader])
      self.addCleanup(provider.shutdown)
      program = self._create_program(
          dataset=["prompt_data_0"],
          max_steps=1,
          assembler=assembler,
          batch_config=batch_cfg,
          reward_fns=[
              lambda prompts, completions, **_: [1.0, -1.0][: len(prompts)]
          ],
          rollout_returns_routed_experts=True,
          max_staleness=2,
          max_version_span=1,
          otel_meter_provider=provider,
      )
      try:
        await program.run_async(self.mock_engine)
        self.mock_engine.routed_experts_spec.assert_called_once_with(
            encode_mode="uint8",
            num_experts=None,
        )
        self.mock_engine.configure_staging_liveness.assert_called_once_with(
            worst_case_bytes=64,
            required_slots=8,
            overcommit_factor=1.0,
        )
        dispatch_kwargs = self.mock_engine.dispatch_rollouts.call_args.kwargs
        self.assertTrue(dispatch_kwargs["stage_routed_experts"])
        self.assertEqual(dispatch_kwargs["max_response_length"], 8)

        self.mock_engine.fetch_routed_experts.assert_awaited_once_with(
            (ref0, ref1)
        )
        trained_batch = self.mock_engine.train_step.call_args.args[0]
        self.assertIsNone(trained_batch.routed_experts_ref)
        self.assertEqual(trained_batch.routed_experts.shape, (1, 16, 2, 2))
        self.assertEqual(trained_batch.routed_experts.dtype, np.uint8)

        self.mock_engine.release_routed_experts.assert_awaited_once_with(
            (ref0, ref1)
        )
        # V_new = 1: min_retained = 1 - (2*2 + 1 + 2) = -6, min_pv = 1 - 2 = -1.
        self.mock_engine.sync_weights.assert_awaited_once_with(
            role=datatypes.Role.ACTOR,
            min_retained_policy_version=-6,
            min_policy_version=-1,
            source_prepared=mock.ANY,
        )
        self.mock_engine.clear_all_staged_routed_experts.assert_awaited_once()
        self.assertAlmostEqual(
            program.metrics_logger.get_metric(
                "rollout", "staging_zombie_evictions_total", "train"
            ),
            1.0,
        )
        self.assertTrue(
            program.metrics_logger.metric_exists(
                "perf", "routed_experts_fetch_time", "train"
            )
        )
        _, collected = otel_testing.collect_metric_kinds_and_points(reader)
        phases = otel_testing.points_by_attr(
            collected, otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC, "phase"
        )
        self.assertIn("routed_experts_fetch", phases)
        self.assertGreater(phases["routed_experts_fetch"], 0.0)
        self.assertAlmostEqual(
            phases["routed_experts_fetch"],
            program.metrics_logger.get_metric(
                "perf", "routed_experts_fetch_time", "train"
            ),
        )
      finally:
        program.close()

    asyncio.run(_run())

  def test_relay_releases_refs_on_critique_stale_filter_and_queue_drop(
      self,
  ):
    async def _run():
      self.algo_config.routed_experts_encode_mode = "uint8"
      self.mock_create_trainer_payloads.side_effect = (
          self._orig_create_trainer_payloads
      )
      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=1,
          train_micro_batch_size=1,
          max_seq_token_per_tpu=16,
          max_prompt_length=8,
          max_response_length=8,
      )

      def _make_item(
          pid: str, g: int, ref_id: int, version: int, batch_idx: int
      ):
        return datatypes.TrajectoryItem(
            prompt_id=pid,
            group_index=g,
            traj={
                "conversation_text": [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "a"},
                ],
                "prompt_tokens": np.array([1, 2], dtype=np.int32),
                "conversation_tokens": np.array([3, 4], dtype=np.int32),
                "conversation_masks": np.array([1, 1], dtype=np.int32),
                "old_logprobs": np.array([-0.1, -0.1], dtype=np.float32),
                "trajectory_reward": 1.0,
                "status": datatypes.TrajectoryStatus.SUCCEEDED,
                "policy_versions": [version],
            },
            prompt_tokens=np.array([1, 2], dtype=np.int32),
            completion_tokens=np.array([3, 4], dtype=np.int32),
            routed_experts_ref=datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=ref_id
            ),
            metadata={
                "prompt_idx": batch_idx,
                "batch_idx": batch_idx,
                "intra_batch_idx": 0,
            },
        )

      # 1. Stale raw group filtered in `raw_q` + degenerate critique group.
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          dataset=["p0"],
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          batch_config=batch_cfg,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
          max_staleness=0,
      )
      try:
        assert program._relay is not None
        program.engine = self.mock_engine
        program._relay.bind_engine(
            self.mock_engine,
            assembler=program.assembler,
            encode_mode="uint8",
            num_experts=None,
            batch_config=batch_cfg,
            max_staleness=0,
            full_batch_size=1,
            num_generations=2,
        )
        program.policy_version = 2
        await program.raw_q.put(_make_item("stale_p", 0, 100, 0, 0))
        await program.raw_q.put(_make_item("stale_p", 1, 101, 0, 0))
        await program._relay.flush_releases()
        self.mock_engine.release_routed_experts.assert_awaited_once_with((
            datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=100
            ),
            datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=101
            ),
        ))
        self.mock_engine.release_routed_experts.reset_mock()

        # Degenerate `< 2` valid group (`g=1` is an invalid tombstone, so
        # `payload_builder` zeroes `valid_mask` and clears `g=0`'s ref).
        await program.raw_q.put(_make_item("degen_p", 0, 200, 2, 1))
        tombstone = datatypes.TrajectoryItem(
            prompt_id="degen_p",
            group_index=1,
            traj={
                "prompt_tokens": np.array([1], dtype=np.int32),
                "conversation_tokens": np.array([2], dtype=np.int32),
                "conversation_masks": np.array([0], dtype=np.int32),
                "old_logprobs": np.array([0.0], dtype=np.float32),
                "trajectory_reward": 0.0,
                "status": datatypes.TrajectoryStatus.FAILED,
            },
            is_valid=False,
            metadata={
                "prompt_idx": 1,
                "batch_idx": 1,
                "intra_batch_idx": 0,
            },
        )
        await program.raw_q.put(tombstone)
        await program.raw_q.close()
        await program.critique_stage()
        await program._relay.flush_releases()
        self.mock_engine.release_routed_experts.assert_awaited_once_with((
            datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=200
            ),
        ))
      finally:
        program.close()

      # 2. Late group dropped in `BatchOrderedGroupQueue` (`PROMPT_ARRIVAL`).
      self.mock_engine.release_routed_experts.reset_mock()
      self.algo_config.temperature = None
      ordered_prog = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          dataset=["p0"],
          reward_fns=[
              lambda prompts, completions, **_: [1.0, -1.0][: len(prompts)]
          ],
          batch_config=batch_cfg,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
          group_order=rl_program.GroupOrder.PROMPT_ARRIVAL,
      )
      try:
        assert ordered_prog._relay is not None
        ordered_prog.engine = self.mock_engine
        ordered_prog._relay.bind_engine(
            self.mock_engine,
            assembler=ordered_prog.assembler,
            encode_mode="uint8",
            num_experts=None,
            batch_config=batch_cfg,
            max_staleness=0,
            full_batch_size=1,
            num_generations=2,
        )
        assert isinstance(
            ordered_prog.scored_q, rl_program.BatchOrderedGroupQueue
        )
        ordered_prog.scored_q.skip(0, 1)
        late_group = ordered_prog._critique_group([
            _make_item("late_p", 0, 300, 0, 0),
            _make_item("late_p", 1, 301, 0, 0),
        ])
        await ordered_prog.scored_q.put(late_group)
        await ordered_prog._relay.flush_releases()
        self.mock_engine.release_routed_experts.assert_awaited_once_with((
            datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=300
            ),
            datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=301
            ),
        ))
      finally:
        ordered_prog.close()

      # 3. `critique_stage` releases `scored_group` refs when `scored_q.put`
      # raises (e.g. closed `scored_q`).
      self.mock_engine.release_routed_experts.reset_mock()
      self.algo_config.temperature = None
      put_fail_prog = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          dataset=["p0"],
          reward_fns=[
              lambda prompts, completions, **_: [1.0, -1.0][: len(prompts)]
          ],
          batch_config=batch_cfg,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
      )
      try:
        assert put_fail_prog._relay is not None
        put_fail_prog.engine = self.mock_engine
        put_fail_prog._relay.bind_engine(
            self.mock_engine,
            assembler=put_fail_prog.assembler,
            encode_mode="uint8",
            num_experts=None,
            batch_config=batch_cfg,
            max_staleness=0,
            full_batch_size=1,
            num_generations=2,
        )
        await put_fail_prog.raw_q.put(_make_item("put_err_p", 0, 400, 0, 0))
        await put_fail_prog.raw_q.put(_make_item("put_err_p", 1, 401, 0, 0))
        await put_fail_prog.raw_q.close()
        await put_fail_prog.scored_q.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
          await put_fail_prog.critique_stage()
        await put_fail_prog._relay.flush_releases()
        self.mock_engine.release_routed_experts.assert_awaited_once_with((
            datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=400
            ),
            datatypes.RoutedExpertsRef(
                worker_id="w0", instance_id="inst0", ref_id=401
            ),
        ))
      finally:
        put_fail_prog.close()

    asyncio.run(_run())

  def test_relay_surfaces_release_error_and_preserves_primary_exception(self):
    async def _run():
      self.algo_config.routed_experts_encode_mode = "uint8"
      self.mock_create_trainer_payloads.side_effect = (
          self._orig_create_trainer_payloads
      )
      ref0 = datatypes.RoutedExpertsRef(
          worker_id="w0", instance_id="inst0", ref_id=1
      )
      ref1 = datatypes.RoutedExpertsRef(
          worker_id="w0", instance_id="inst0", ref_id=2
      )
      arr = np.ones((4, 2, 2), dtype=np.uint8)
      self.mock_engine.fetch_routed_experts.return_value = (
          rl_engine_interface.RoutedExpertsFetchResult(
              fetched={ref0: arr, ref1: arr}, failed_refs=frozenset()
          )
      )
      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=1,
          train_micro_batch_size=1,
          max_seq_token_per_tpu=16,
          max_prompt_length=8,
          max_response_length=8,
      )

      def _group():
        return [
            datatypes.TrajectoryItem(
                prompt_id="p0",
                group_index=g,
                traj={
                    "conversation_text": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "a"},
                    ],
                    "prompt_tokens": np.array([1, 2], dtype=np.int32),
                    "conversation_tokens": np.array([3, 4], dtype=np.int32),
                    "conversation_masks": np.array([1, 1], dtype=np.int32),
                    "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                    "trajectory_reward": 1.0 if g == 0 else -1.0,
                    "status": datatypes.TrajectoryStatus.SUCCEEDED,
                    "policy_versions": [0],
                },
                prompt_tokens=np.array([1, 2], dtype=np.int32),
                completion_tokens=np.array([3, 4], dtype=np.int32),
                routed_experts_ref=ref0 if g == 0 else ref1,
            )
            for g in range(2)
        ]

      # 1. Clean run with failing `release_routed_experts` raises release error
      # AND still runs `clear_all_staged_routed_experts`.
      self.mock_engine.release_routed_experts.side_effect = RuntimeError(
          "release RPC boom"
      )
      _set_mock_poll_batches(self.mock_engine, _group(), [])
      prog1 = self._create_program(
          dataset=["p0"],
          max_steps=1,
          batch_config=batch_cfg,
          reward_fns=[
              lambda prompts, completions, **_: [1.0, -1.0][: len(prompts)]
          ],
          rollout_returns_routed_experts=True,
      )
      try:
        with self.assertRaisesRegex(RuntimeError, "release RPC boom"):
          await prog1.run_async(self.mock_engine)
        self.mock_engine.clear_all_staged_routed_experts.assert_awaited_once()
      finally:
        prog1.close()

      # 2. Primary `train_step` failure is never masked by secondary teardown
      # errors.
      self.mock_engine.release_routed_experts.side_effect = None
      self.mock_engine.clear_all_staged_routed_experts.reset_mock()
      self.mock_engine.clear_all_staged_routed_experts.side_effect = (
          RuntimeError("secondary clear boom")
      )
      self.mock_engine.train_step.side_effect = ValueError("primary train boom")
      _set_mock_poll_batches(self.mock_engine, _group(), [])
      prog2 = self._create_program(
          dataset=["p0"],
          max_steps=1,
          batch_config=batch_cfg,
          reward_fns=[
              lambda prompts, completions, **_: [1.0, -1.0][: len(prompts)]
          ],
          rollout_returns_routed_experts=True,
      )
      try:
        with self.assertRaisesRegex(ValueError, "primary train boom"):
          await prog2.run_async(self.mock_engine)
        self.mock_engine.clear_all_staged_routed_experts.assert_awaited_once()
      finally:
        prog2.close()

    asyncio.run(_run())

  def test_relay_tail_flush_resets_assembler_update_counter(self):
    async def _run():
      relay = relay_coordinator.RelayCoordinator()
      asm = batch_assembly.SequencePackedBatchAssembler(
          batch_size=1,
          num_generations=2,
          mini_batch_size=2,
          max_packed_len=16,
          pad_id=0,
      )
      relay.bind_engine(
          self.mock_engine,
          assembler=asm,
          encode_mode="uint8",
          num_experts=64,
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=2, max_prompt_length=8, max_response_length=8
          ),
          max_staleness=0,
          full_batch_size=2,
          num_generations=2,
      )
      ref0 = datatypes.RoutedExpertsRef(
          worker_id="w0", instance_id="inst0", ref_id=1
      )
      ref1 = datatypes.RoutedExpertsRef(
          worker_id="w0", instance_id="inst0", ref_id=2
      )
      self.mock_engine.fetch_routed_experts.return_value = (
          rl_engine_interface.RoutedExpertsFetchResult(
              fetched={
                  ref0: np.ones((4, 2, 2), dtype=np.uint8),
                  ref1: np.ones((4, 2, 2), dtype=np.uint8),
              },
              failed_refs=frozenset(),
          )
      )
      lock = threading.Lock()

      def _item(ref: datatypes.RoutedExpertsRef) -> datatypes.RLTrainerPayload:
        return datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1.0, 1.0], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
            routed_experts_ref=ref,
        )

      # Partial group (`2 < 4` rollouts per update) holds back streaming tail.
      emitted = [
          mb
          async for mb, _, _ in relay.iter_planned_microbatches(
              assembler=asm,
              lock=lock,
              payloads=[_item(ref0), _item(ref1)],
          )
      ]
      self.assertEmpty(emitted)

      # Tail flush (`payloads=None`) drains the partial batch AND resets
      # `_rollouts_since_update` so a subsequent group starts cleanly at 0.
      flushed = [
          mb
          async for mb, _, _ in relay.iter_planned_microbatches(
              assembler=asm,
              lock=lock,
              payloads=None,
          )
      ]
      self.assertLen(flushed, 1)
      self.assertTrue(flushed[0].is_final_batch)
      await relay.flush_releases()
      self.assertFalse(asm.ingest([_item(ref0), _item(ref1)]))

    asyncio.run(_run())

  def test_iter_planned_microbatches_releases_refs_when_fetch_fails(self):
    async def _run():
      ref0 = datatypes.RoutedExpertsRef(
          worker_id="w0", instance_id="inst0", ref_id=1
      )
      ref1 = datatypes.RoutedExpertsRef(
          worker_id="w1", instance_id="inst1", ref_id=2
      )
      released: list[tuple[datatypes.RoutedExpertsRef, ...]] = []

      class _FailingFetchEngine:

        async def fetch_routed_experts(self, refs):
          del refs
          raise RuntimeError("boom during fetch")

        async def release_routed_experts(self, refs):
          released.append(tuple(refs))

      relay = relay_coordinator.RelayCoordinator()
      relay._engine = _FailingFetchEngine()  # type: ignore[assignment]
      asm = batch_assembly.PaddedBatchAssembler(
          batch_size=2,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=1,
      )
      asm.set_routed_experts_spec(
          batch_assembly.RoutedExpertsSpec(
              num_layers=1, top_k=1, encoding="int16"
          )
      )

      def _item(ref):
        return datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1.0, 1.0], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
            routed_experts_ref=ref,
        )

      with self.assertRaisesRegex(RuntimeError, "boom during fetch"):
        async for _ in relay.iter_planned_microbatches(
            assembler=asm,
            lock=threading.Lock(),
            payloads=[_item(ref0), _item(ref1)],
        ):
          pass
      await relay.flush_releases()
      self.assertEqual(released, [(ref0, ref1)])

    asyncio.run(_run())

  def test_iter_planned_microbatches_masks_and_releases_on_failed_refs(self):
    async def _run():
      ref0 = datatypes.RoutedExpertsRef(
          worker_id="w0", instance_id="inst0", ref_id=1
      )
      ref1 = datatypes.RoutedExpertsRef(
          worker_id="w1", instance_id="inst1", ref_id=2
      )
      released: list[tuple[datatypes.RoutedExpertsRef, ...]] = []

      class _PartialFailedEngine:

        async def fetch_routed_experts(self, refs):
          del refs
          return rl_engine_interface.RoutedExpertsFetchResult(
              fetched={ref0: np.ones((4, 1, 1), dtype=np.int16)},
              failed_refs=frozenset({ref1}),
          )

        async def release_routed_experts(self, refs):
          released.append(tuple(refs))

      relay = relay_coordinator.RelayCoordinator()
      relay._engine = _PartialFailedEngine()  # type: ignore[assignment]
      asm = batch_assembly.PaddedBatchAssembler(
          batch_size=2,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=1,
      )
      asm.set_routed_experts_spec(
          batch_assembly.RoutedExpertsSpec(
              num_layers=1, top_k=1, encoding="int16"
          )
      )

      def _item(ref):
        return datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1.0, 1.0], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1.0, 1.0], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
            routed_experts_ref=ref,
        )

      emitted = [
          mb
          async for mb, _, _ in relay.iter_planned_microbatches(
              assembler=asm,
              lock=threading.Lock(),
              payloads=[_item(ref0), _item(ref1)],
          )
      ]
      self.assertLen(emitted, 1)
      self.assertEqual(relay.masked_trajectories_total, 1)
      np.testing.assert_array_equal(
          emitted[0].payload.completion_mask[1], np.zeros(4, dtype=np.float32)
      )
      await relay.flush_releases()
      self.assertEqual(released, [(ref0, ref1)])

    asyncio.run(_run())

  def test_use_routed_experts_relay_false_disables_relay_for_baseline(self):
    async def _run():
      inline_routed = np.ones((4, 1, 1), dtype=np.int16)
      group = [
          datatypes.TrajectoryItem(
              prompt_id="prompt_0",
              group_index=g,
              traj={
                  "conversation_text": [
                      {"role": "user", "content": "q"},
                      {"role": "assistant", "content": f"a{g}"},
                  ],
                  "prompt_tokens": np.array([1, 2], dtype=np.int32),
                  "conversation_tokens": np.array([3, 4], dtype=np.int32),
                  "conversation_masks": np.array([1, 1], dtype=np.int32),
                  "old_logprobs": np.array([-0.2, -0.3], dtype=np.float32),
                  "trajectory_reward": 1.0 if g == 0 else -1.0,
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "policy_versions": [0],
                  "routed_experts": inline_routed,
              },
              prompt_tokens=np.array([1, 2], dtype=np.int32),
              completion_tokens=np.array([3, 4], dtype=np.int32),
              metadata={"prompt_idx": 0, "batch_idx": 0, "intra_batch_idx": 0},
          )
          for g in range(2)
      ]
      _set_mock_poll_batches(self.mock_engine, group, [])

      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=1,
          train_micro_batch_size=1,
          max_prompt_length=8,
          max_response_length=8,
      )
      program = rl_program.StandardRLProgram(
          dataset=["prompt_data_0"],
          max_steps=1,
          algo_config=algorithm_config.GRPOConfig(
              num_generations=2,
              beta=0.0,
              routed_experts_encode_mode="int16",
          ),
          batch_config=batch_cfg,
          reward_fns=[
              lambda prompts, completions, **_: [1.0, -1.0][: len(prompts)]
          ],
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
          use_routed_experts_relay=False,
      )
      self.assertIsNone(program._relay)
      self.mock_create_trainer_payloads.side_effect = (
          self._orig_create_trainer_payloads
      )
      trained_routed_flags: list[tuple[bool, bool]] = []

      async def _capture_train_step(batch, **_):
        trained_routed_flags.append(
            (batch.routed_experts is not None, batch.routed_experts_ref is None)
        )
        return "step_done"

      self.mock_engine.train_step.side_effect = _capture_train_step
      try:
        await program.run_async(self.mock_engine)
        self.mock_engine.configure_staging_liveness.assert_not_called()
        self.mock_engine.fetch_routed_experts.assert_not_awaited()
        self.mock_engine.release_routed_experts.assert_not_awaited()
        self.assertEqual(trained_routed_flags, [(True, True), (True, True)])
      finally:
        program.close()

    asyncio.run(_run())

  def test_use_routed_experts_relay_auto_falls_back_inline_when_encoding_unresolved(
      self,
  ):
    batch_cfg = batch_assembly.BatchConfig(
        mini_batch_size=1,
        train_micro_batch_size=1,
        max_prompt_length=8,
        max_response_length=8,
    )
    auto_algo = algorithm_config.GRPOConfig(
        num_generations=2,
        beta=0.0,
        routed_experts_encode_mode="auto",
        routed_experts_num_experts=None,
    )
    fallback_prog = rl_program.StandardRLProgram(
        algo_config=auto_algo,
        batch_config=batch_cfg,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        rollout_temperature=0.9,
        rollout_returns_routed_experts=True,
    )
    self.assertIsNone(fallback_prog._relay)

    auto_algo.temperature = None
    with self.assertRaisesRegex(
        ValueError, "requires a positive routed_experts_num_experts"
    ):
      rl_program.StandardRLProgram(
          algo_config=auto_algo,
          batch_config=batch_cfg,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          rollout_temperature=0.9,
          rollout_returns_routed_experts=True,
          use_routed_experts_relay=True,
      )

  def test_relay_masks_failed_refs_in_place_and_logs_counter(self):
    async def _run():
      self.algo_config.routed_experts_encode_mode = "uint8"
      self.mock_create_trainer_payloads.side_effect = (
          self._orig_create_trainer_payloads
      )
      self.mock_engine.per_token_logps = mock.AsyncMock(
          return_value=datatypes.LogprobsResponse(
              per_token_logps=np.full((1, 4), -0.2, dtype=np.float32)
          )
      )

      def _make_group(
          pid: str,
          batch_idx: int,
          ref_a: datatypes.RoutedExpertsRef,
          ref_b: datatypes.RoutedExpertsRef,
      ) -> list[datatypes.TrajectoryItem]:
        return [
            datatypes.TrajectoryItem(
                prompt_id=pid,
                group_index=g,
                traj={
                    "conversation_text": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": f"a{g}"},
                    ],
                    "prompt_tokens": np.array([1, 2], dtype=np.int32),
                    "conversation_tokens": np.array([3, 4], dtype=np.int32),
                    "conversation_masks": np.array([1, 1], dtype=np.int32),
                    "old_logprobs": np.array([-0.2, -0.3], dtype=np.float32),
                    "trajectory_reward": 2.0 if g == 0 else -2.0,
                    "status": datatypes.TrajectoryStatus.SUCCEEDED,
                    "policy_versions": [0],
                },
                prompt_tokens=np.array([1, 2], dtype=np.int32),
                completion_tokens=np.array([3, 4], dtype=np.int32),
                routed_experts_ref=ref_a if g == 0 else ref_b,
                metadata={
                    "prompt_idx": batch_idx,
                    "batch_idx": batch_idx,
                    "intra_batch_idx": 0,
                },
            )
            for g in range(2)
        ]

      arr = np.full((4, 2, 2), 5, dtype=np.uint8)
      r0_ok = datatypes.RoutedExpertsRef(
          worker_id="w0", ref_id=10, instance_id="alive"
      )
      r0_fail = datatypes.RoutedExpertsRef(
          worker_id="w1", ref_id=11, instance_id="dead"
      )
      r1_fail_a = datatypes.RoutedExpertsRef(
          worker_id="w1", ref_id=20, instance_id="dead"
      )
      r1_fail_b = datatypes.RoutedExpertsRef(
          worker_id="w1", ref_id=21, instance_id="dead"
      )

      async def _fetch_side_effect(refs):
        fetched = {r: arr for r in refs if r == r0_ok}
        failed = frozenset(r for r in refs if r != r0_ok)
        return rl_engine_interface.RoutedExpertsFetchResult(
            fetched=fetched, failed_refs=failed
        )

      self.mock_engine.fetch_routed_experts.side_effect = _fetch_side_effect
      _set_mock_poll_batches(
          self.mock_engine,
          _make_group("p0", 0, r0_ok, r0_fail),
          _make_group("p1", 1, r1_fail_a, r1_fail_b),
          [],
      )

      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=1,
          train_micro_batch_size=1,
          max_seq_tokens_per_device=0,
          max_prompt_length=4,
          max_response_length=4,
      )
      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=1,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=1,
      )
      program = self._create_program(
          dataset=["d0", "d1"],
          max_steps=2,
          batch_size=1,
          assembler=assembler,
          batch_config=batch_cfg,
          reward_fns=[
              lambda prompts, completions, **_: [2.0, -2.0][: len(prompts)]
          ],
          rollout_returns_routed_experts=True,
      )
      try:
        await program.run_async(self.mock_engine)
        self.assertEqual(program.step, 2)
        self.assertEqual(self.mock_engine.train_step.await_count, 4)
        mbs = [
            call.args[0] for call in self.mock_engine.train_step.call_args_list
        ]
        # mb0 (`r0_ok`) keeps valid mask/routing; mb1..mb3 are masked in place
        # with static `(1, 8, 2, 2)` uint8 fallback `routed_experts`!
        self.assertTrue(np.any(mbs[0].completion_mask > 0))
        self.assertEqual(mbs[0].routed_experts.shape, (1, 8, 2, 2))
        for masked_mb in mbs[1:]:
          np.testing.assert_array_equal(
              masked_mb.completion_mask, np.zeros((1, 4), dtype=np.float32)
          )
          np.testing.assert_array_equal(
              masked_mb.advantages, np.zeros((1, 4), dtype=np.float32)
          )
          np.testing.assert_array_equal(
              masked_mb.routed_experts, np.zeros((1, 8, 2, 2), dtype=np.uint8)
          )
        self.assertEqual(
            program.metrics_logger.get_metric_history(
                "ft", "relay/masked_trajectories_total", "train"
            ).tolist(),
            [1.0, 3.0],
        )
      finally:
        program.close()

    asyncio.run(_run())

  def _make_otel_log_exporter(self):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    return exporter, provider

  def _make_lineage_group(
      self,
      prompt_id: str,
      *,
      policy_version: int,
      rewards: Sequence[float],
      valid_flags: Sequence[bool] | None = None,
  ) -> list[datatypes.TrajectoryItem]:
    flags = valid_flags or (True,) * len(rewards)
    group = []
    for idx, (rew, is_valid) in enumerate(zip(rewards, flags, strict=True)):
      traj_id = datatypes.format_traj_id(prompt_id, idx)
      ctx = lineage.LineageContext(
          tracking_id=traj_id,
          parent_tracking_ids=[prompt_id],
          task_name="math",
      )
      item = distributed_rl_engine._response_to_trajectory_item(
          _create_rollout_response(
              f"req_{prompt_id}_{idx}",
              prompt_id,
              group_index=idx,
              policy_version=policy_version,
              reward=rew,
          )
      )
      group.append(
          dataclasses.replace(
              item,
              is_valid=is_valid,
              metadata={**item.metadata, "lineage": ctx},
          )
      )
    return group

  def test_otel_event_logs_lifecycle_filtered_and_step_commit(self):
    """Emits filtered, scored, dequeued, committed/invalid, and step.commit."""

    async def _run():
      exporter, provider = self._make_otel_log_exporter()
      self.algo_config = algorithm_config.GRPOConfig(
          num_generations=3,
          beta=0.0,
          drop_zero_variance_groups=True,
      )
      self.mock_create_trainer_payloads.return_value = [
          self.mock_create_trainer_payloads.return_value[0]
      ] * 3
      stale_group = self._make_lineage_group(
          "p_stale", policy_version=0, rewards=[1.0, 0.0, 0.5]
      )
      tied_group = self._make_lineage_group(
          "p_tied", policy_version=2, rewards=[1.0, 1.0, 1.0]
      )
      train_group = self._make_lineage_group(
          "p_train",
          policy_version=2,
          rewards=[1.0, 0.0, 0.0],
          valid_flags=(True, True, False),
      )
      _set_mock_poll_batches(
          self.mock_engine, stale_group + tied_group + train_group, []
      )
      program = self._create_program(
          dataset=("p_stale", "p_tied", "p_train"),
          max_steps=1,
          reward_fns=[
              lambda prompts, completions, **kwargs: list(
                  kwargs["trajectory_rewards"]
              )
          ],
          assembler=batch_assembly.SequencePackedBatchAssembler(
              batch_size=1,
              num_generations=3,
              mini_batch_size=1,
              max_packed_len=24,
          ),
          max_staleness=1,
          metrics_prefix="custom_run",
          otel_logger_provider=provider,
      )
      program.policy_version = 2
      try:
        await program.run_async(self.mock_engine)

        for it in stale_group + tied_group + train_group:
          self.assertEmpty(it.metadata["lineage"].events)

        by_name: dict[str, list[Any]] = {}
        for r in exporter.get_finished_logs():
          by_name.setdefault(r.log_record.event_name, []).append(r.log_record)

        filtered_by_reason: dict[str, list[str]] = {}
        for rec in by_name["tunix.event.orchestrator.queue.filtered"]:
          self.assertEqual(rec.attributes["tunix.policy_version"], 2)
          filtered_by_reason.setdefault(
              rec.attributes["tunix.filter_reason"], []
          ).append(rec.attributes["tunix.tracking_id"])
        self.assertCountEqual(
            filtered_by_reason[otel_events.FILTER_REASON_VERSION_WINDOW],
            [it.traj_id for it in stale_group],
        )
        self.assertCountEqual(
            filtered_by_reason[otel_events.FILTER_REASON_TIED_REWARDS],
            [it.traj_id for it in tied_group],
        )

        expected_parents = [it.traj_id for it in train_group]
        self.assertCountEqual(
            [
                r.attributes["tunix.tracking_id"]
                for r in by_name["tunix.event.orchestrator.critique.scored"]
            ],
            expected_parents,
        )
        self.assertCountEqual(
            [
                r.attributes["tunix.tracking_id"]
                for r in by_name[
                    "tunix.event.orchestrator.scored_queue.dequeued"
                ]
            ],
            expected_parents,
        )
        self.assertCountEqual(
            [
                r.attributes["tunix.tracking_id"]
                for r in by_name["tunix.event.orchestrator.step.committed"]
            ],
            [train_group[0].traj_id, train_group[1].traj_id],
        )
        self.assertEqual(
            [
                r.attributes["tunix.tracking_id"]
                for r in by_name["tunix.event.orchestrator.step.invalid"]
            ],
            [train_group[2].traj_id],
        )

        commit = by_name[otel_events.STEP_COMMIT_EVENT_NAME][0]
        self.assertEqual(commit.attributes["tunix.step"], 0)
        self.assertEqual(commit.body["microbatch_ids"], ["batch_0"])
        self.assertEqual(
            commit.body["trained_trajectory_ids"],
            [train_group[0].traj_id, train_group[1].traj_id],
        )
        self.assertEqual(
            commit.body["invalid_trajectory_ids"], [train_group[2].traj_id]
        )
        self.assertCountEqual(
            commit.body["filtered_trajectory_ids"],
            [it.traj_id for it in stale_group + tied_group],
        )
        self.assertEqual(commit.body["filtered"], 6)
        metrics = commit.body["metrics"]
        self.assertEqual(metrics["rollout/filtered_trajectories_count"], 6.0)
        self.assertTrue(
            all(not k.startswith("custom_run/") for k in metrics),
            msg=f"unstripped prefix in {sorted(metrics)}",
        )
        self.assertEqual(
            metrics["rollout/tied_rewards_dropped_groups_count"], 1.0
        )
        self.assertAlmostEqual(
            metrics["rollout/tied_rewards_dropped_mean"], 1.0
        )
        self.assertAlmostEqual(metrics["rewards/mean"], 0.5)
        self.assertAlmostEqual(metrics["rewards/unfiltered_mean"], 0.8)
      finally:
        program.close()

    asyncio.run(_run())

  def test_otel_event_logs_lineage_forwarding_and_inflight_version(self):
    """Forwards batch lineage to logprobs/trainer and logs trainer version."""

    async def _run():
      exporter, provider = self._make_otel_log_exporter()
      self.algo_config = algorithm_config.GRPOConfig(
          num_generations=2,
          beta=0.04,
          use_rollout_logps=True,
          num_iterations=2,
      )
      payload_with_old_logps = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
          old_per_token_logps=np.array([-0.5, -0.2], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_with_old_logps,
          payload_with_old_logps,
      ]
      train_group = self._make_lineage_group(
          "p_train", policy_version=2, rewards=[1.0, 0.0]
      )
      _set_mock_poll_batches(self.mock_engine, train_group, [])

      logps_calls: list[tuple[datatypes.Role, datatypes.LogprobsRequest]] = []

      async def _fake_per_token_logps(role, *, items, **kwargs):
        del kwargs
        logps_calls.append((role, items))
        return datatypes.LogprobsResponse(
            per_token_logps=np.full_like(
                items.completion_tokens, -0.5, dtype=np.float32
            ),
            model_version=2,
        )

      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_fake_per_token_logps
      )

      sync_may_commit = asyncio.Event()
      versions_at_step_end: dict[str, int] = {}

      async def _sync(*, role, source_prepared, **_):
        del role
        source_prepared.set()
        await sync_may_commit.wait()
        return 3

      self.mock_engine.sync_weights = mock.AsyncMock(side_effect=_sync)

      def _on_step_end(step: int, result: Any) -> None:
        del step, result
        versions_at_step_end["rollout"] = program.policy_version
        versions_at_step_end["trainer"] = program.trainer_policy_version
        sync_may_commit.set()

      program = self._create_program(
          dataset=("p_train",),
          max_steps=1,
          assembler=batch_assembly.SequencePackedBatchAssembler(
              batch_size=1,
              num_generations=2,
              mini_batch_size=1,
              max_packed_len=24,
          ),
          sync_weights=True,
          max_staleness=1,
          otel_logger_provider=provider,
          on_step_end=_on_step_end,
      )
      program.policy_version = 2
      try:
        await program.run_async(self.mock_engine)

        self.assertEqual(versions_at_step_end, {"rollout": 2, "trainer": 3})
        expected_parents = [it.traj_id for it in train_group]
        self.assertEqual(
            {role for role, _ in logps_calls},
            {datatypes.Role.REFERENCE, datatypes.Role.ACTOR},
        )
        for role, req in logps_calls:
          req_lineage = lineage.extract_lineage(req.metadata)
          self.assertIsNotNone(req_lineage, msg=f"missing lineage on {role}")
          assert req_lineage is not None
          self.assertEqual(req_lineage.tracking_id, "batch_0")
          self.assertEqual(req_lineage.parent_tracking_ids, expected_parents)

        train_payload = self.mock_engine.train_step.call_args.args[0]
        train_lineage = lineage.extract_lineage(train_payload.metadata)
        self.assertIsNotNone(train_lineage)
        assert train_lineage is not None
        self.assertEqual(train_lineage.tracking_id, "batch_0")
        self.assertEqual(train_lineage.parent_tracking_ids, expected_parents)

        commits = [
            r.log_record
            for r in exporter.get_finished_logs()
            if r.log_record.event_name == otel_events.STEP_COMMIT_EVENT_NAME
        ]
        self.assertLen(commits, 1)
        self.assertEqual(
            commits[0].attributes["tunix.consumed_policy_version"], 2
        )
        self.assertEqual(commits[0].attributes["tunix.policy_version"], 3)
        self.assertEqual(
            commits[0].body["metrics"]["orchestrator/policy_version"], 3.0
        )
      finally:
        sync_may_commit.set()
        program.close()

    asyncio.run(_run())

  def test_otel_event_logs_scored_queue_dropped(self):
    """Discarding a ScoredGroup emits `orchestrator.scored_queue.dropped`."""

    async def _run():
      exporter, provider = self._make_otel_log_exporter()

      program = self._create_program(otel_logger_provider=provider)
      program.policy_version = 4
      try:
        items = [
            dataclasses.replace(
                it,
                metadata={
                    **it.metadata,
                    "lineage": lineage.LineageContext(tracking_id=it.traj_id),
                },
            )
            for it in _make_trajectory_group(
                prompt_id="p_drop", num_generations=2
            )
        ]
        dummy_payload = datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1, 1], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1, 1], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
        )
        scored = rl_program.ScoredGroup(
            payloads=(dummy_payload, dummy_payload),
            items=tuple(items),
            rewards=(1.0, 0.0),
        )
        await program.scored_q.put(scored)
        await program.scored_q.clear()

        records = [r.log_record for r in exporter.get_finished_logs()]
        self.assertEqual(
            [r.event_name for r in records],
            ["tunix.event.orchestrator.scored_queue.dropped"] * 2,
        )
        self.assertEqual(
            [r.attributes["tunix.tracking_id"] for r in records],
            [it.traj_id for it in items],
        )
        self.assertEqual(
            [r.attributes["tunix.policy_version"] for r in records], [4, 4]
        )
        self.assertEqual(
            [r.attributes[otel_events.MODE_ATTRIBUTE] for r in records],
            ["train", "train"],
        )
      finally:
        program.close()

    asyncio.run(_run())

  def test_otel_event_logs_disabled_skips_lineage_forwarding_and_thread_offload(
      self,
  ):
    """When OTel event logging is disabled, lineage forwarding is skipped."""

    async def _run():
      assert otel_events.otel_logs is not None
      noop_provider = otel_events.otel_logs.NoOpLoggerProvider()
      self.algo_config = algorithm_config.GRPOConfig(
          num_generations=2,
          beta=0.04,
          use_rollout_logps=True,
          num_iterations=2,
      )
      payload_with_old_logps = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.float32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.float32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
          old_per_token_logps=np.array([-0.5, -0.2], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          payload_with_old_logps,
          payload_with_old_logps,
      ]
      group = [
          dataclasses.replace(
              it,
              metadata={
                  **it.metadata,
                  "lineage": lineage.LineageContext(tracking_id=it.traj_id),
              },
          )
          for it in _make_trajectory_group(prompt_id="p_off", num_generations=2)
      ]
      _set_mock_poll_batches(self.mock_engine, group, [])

      logps_reqs: list[datatypes.LogprobsRequest] = []

      async def _fake_per_token_logps(role, *, items, **kwargs):
        del role, kwargs
        logps_reqs.append(items)
        return datatypes.LogprobsResponse(
            per_token_logps=np.full_like(
                items.completion_tokens, -0.5, dtype=np.float32
            ),
            model_version=0,
        )

      self.mock_engine.per_token_logps = mock.AsyncMock(
          side_effect=_fake_per_token_logps
      )
      program = self._create_program(
          dataset=("p_off",),
          max_steps=1,
          otel_logger_provider=noop_provider,
      )
      orig_to_thread = asyncio.to_thread
      step_completion_offloaded = []

      async def _spy_to_thread(func, *args, **kwargs):
        if func == program._otel_event_logs.record_step_completion:
          step_completion_offloaded.append(True)
        return await orig_to_thread(func, *args, **kwargs)

      try:
        with mock.patch.object(
            asyncio, "to_thread", side_effect=_spy_to_thread
        ):
          await program.run_async(self.mock_engine)

        self.assertEmpty(step_completion_offloaded)
        self.assertLen(logps_reqs, 2)
        for req in logps_reqs:
          self.assertNotIn("lineage", req.metadata)
        train_payload = self.mock_engine.train_step.call_args.args[0]
        self.assertNotIn("lineage", train_payload.metadata)
      finally:
        program.close()

    asyncio.run(_run())

  def test_train_stage_exports_otel_step_metrics(self):
    """Exports live training step, phase times, and step duration via OTel."""

    async def _run():
      self.mock_create_trainer_payloads.side_effect = (
          self._orig_create_trainer_payloads
      )
      reader = sdk_metrics_export.InMemoryMetricReader()
      provider = sdk_metrics.MeterProvider(metric_readers=[reader])
      self.addCleanup(provider.shutdown)
      program = rl_program.StandardRLProgram(
          algo_config=algorithm_config.GRPOConfig(
              num_generations=3,
              use_rollout_logps=False,
              beta=0.0,
              reward_mode="env",
          ),
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          dataset=[],
          max_steps=2,
          reward_fns=[],
          assembler=batch_assembly.SequencePackedBatchAssembler(
              batch_size=1,
              num_generations=3,
              mini_batch_size=1,
              max_packed_len=32,
          ),
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=1,
              train_micro_batch_size=1,
              max_seq_token_per_tpu=32,
              max_response_length=1024,
          ),
          otel_meter_provider=provider,
      )
      self.addCleanup(program.close)
      program.engine = self.mock_engine

      def _rollout(prompt_id, group_index, reward, *, is_valid=True):
        return datatypes.TrajectoryItem(
            prompt_id=prompt_id,
            group_index=group_index,
            is_valid=is_valid,
            traj={
                "policy_versions": [0],
                "trajectory_reward": reward,
                "status": datatypes.TrajectoryStatus.SUCCEEDED,
                "conversation_text": [
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "answer"},
                ],
                "prompt_tokens": np.array([1, 2], dtype=np.int32),
                "conversation_tokens": np.array(
                    [3, 4, 5, 6, 7], dtype=np.int32
                ),
                "conversation_masks": np.array(
                    [1, 1, 0, 1, 0], dtype=np.float32
                ),
                "assistant_turn_lengths": [2, 2],
            },
        )

      _, pre_step_points = otel_testing.collect_metric_kinds_and_points(reader)
      self.assertEqual(
          self._read_queue_groups(reader),
          {"raw_partial": 0.0, "raw_ready": 0.0, "scored": 0.0},
      )
      self.assertEqual(
          pre_step_points[otel_registry.ORCHESTRATOR_STEP_SPEC.name],
          [({otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "train"}, 0.0)],
      )

      for item in (
          _rollout("p0", 0, 1.0),
          _rollout("p0", 1, 1.0),
          _rollout("p0", 2, 1.0, is_valid=False),
          _rollout("p1", 0, 1.0),
          _rollout("p1", 1, 0.0),
          _rollout("p1", 2, 1.0),
      ):
        await program.raw_q.put(item)
      await program.raw_q.close()
      await program.critique_stage()
      await program.train_stage()

      # Read observable metrics before `close()` detaches live callbacks.
      _, collected = otel_testing.collect_metric_kinds_and_points(reader)
      raw_metrics = otel_testing.collect_metrics(reader)
      program.close()
      _, after_close = otel_testing.collect_metric_kinds_and_points(reader)
      self.assertNotIn(otel_registry.ORCHESTRATOR_STEP_SPEC.name, after_close)

      self.assertEqual(
          collected[otel_registry.ORCHESTRATOR_STEP_SPEC.name],
          [({otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "train"}, 2.0)],
      )
      phase_names = set(
          otel_testing.points_by_attr(
              collected, otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC, "phase"
          )
      )
      self.assertContainsSubset(
          {
              "exposed_generation",
              "critique",
              "packing",
              "policy_training",
              "checkpoint",
              "weight_sync",
          },
          phase_names,
      )
      self.assertNotIn("routed_experts_fetch", phase_names)
      step_dur = raw_metrics[otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name]
      self.assertLen(step_dur, 1)
      self.assertEqual(step_dur[0][1], 2)
      self.assertNotIn("tunix.rewards.mean", collected)
      self.assertNotIn("tunix.actor.loss", collected)

    asyncio.run(_run())

  def test_time_phase_records_normal_exit_skips_exceptions_and_fails_early(
      self,
  ):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    program = self._create_program(otel_meter_provider=provider)
    self.addCleanup(program.close)
    step_times = step_telemetry.StepTimes()

    expected_phases = set(otel_registry.ORCHESTRATOR_PHASES) - {
        "critique",
        "packing",
    }

    # Every phase maps to a StepTimes field and accumulates into both sinks.
    ticks = iter(
        [float(i) for i in range(2 * len(expected_phases))] + [20.0, 22.5]
    )
    with mock.patch.object(rl_program.time, "monotonic", side_effect=ticks):
      for phase in sorted(expected_phases):
        with program._time_phase(step_times, phase):  # type: ignore[arg-type]
          pass
      # Record a second time via `_time_phase` to verify `+=` accumulation.
      with program._time_phase(step_times, "weight_sync"):
        pass
    # Also verify direct `_record_phase_time` accumulation across both sinks.
    program._record_phase_time(step_times, "policy_training", 2.5)

    expected_totals = {phase: 1.0 for phase in expected_phases}
    expected_totals["weight_sync"] = 3.5
    expected_totals["policy_training"] = 3.5
    for phase, expected in expected_totals.items():
      self.assertAlmostEqual(
          getattr(step_times, f"{phase}_time"), expected, msg=phase
      )
    _, collected = otel_testing.collect_metric_kinds_and_points(reader)
    phases = otel_testing.points_by_attr(
        collected, otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC, "phase"
    )
    self.assertEqual(set(phases), expected_phases)
    for phase, expected in expected_totals.items():
      self.assertAlmostEqual(phases[phase], expected, msg=phase)

    # Normal-exit only: an exception inside the block records neither sink.
    with mock.patch.object(
        rl_program.time, "monotonic", side_effect=[100.0, 150.0]
    ):
      with self.assertRaisesRegex(RuntimeError, "boom"):
        with program._time_phase(step_times, "checkpoint"):
          raise RuntimeError("boom")
    self.assertAlmostEqual(step_times.checkpoint_time, 1.0)
    _, after_err = otel_testing.collect_metric_kinds_and_points(reader)
    self.assertAlmostEqual(
        otel_testing.points_by_attr(
            after_err, otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC, "phase"
        )["checkpoint"],
        1.0,
    )

    # Unsupported phases (`critique` / `packing`) fail early before entering.
    body_entered = False
    for bad_phase in ("critique", "packing"):
      with self.assertRaises(KeyError):
        with program._time_phase(step_times, bad_phase):  # type: ignore[arg-type]
          body_entered = True
    self.assertFalse(body_entered)

  def _read_queue_groups(
      self, reader: sdk_metrics_export.InMemoryMetricReader
  ) -> dict[str, float]:
    _, points = otel_testing.collect_metric_kinds_and_points(reader)
    raw_pts = points[otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC.name]
    self.assertLen(raw_pts, 3)
    return otel_testing.points_by_attr(
        points, otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC, "queue"
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="trajectory_completion",
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      ),
      dict(
          testcase_name="prompt_arrival",
          group_order=rl_program.GroupOrder.PROMPT_ARRIVAL,
      ),
  )
  def test_queue_groups_otel_reports_nonzero_depths(
      self, group_order: rl_program.GroupOrder
  ):
    """Queue gauge tracks live raw_partial, raw_ready, and scored counts."""

    async def _run():
      def _create_payloads(group, rewards=None, **kwargs):
        del group, kwargs
        return [
            datatypes.RLTrainerPayload(
                prompt_ids=np.array([idx, idx], dtype=np.int32),
                prompt_mask=np.array([1, 1], dtype=np.int32),
                completion_ids=np.array([3, 4], dtype=np.int32),
                completion_mask=np.array([1, 1], dtype=np.int32),
                advantages=np.array([r, r], dtype=np.float32),
            )
            for idx, r in enumerate(rewards)
        ]

      self.mock_create_trainer_payloads.side_effect = _create_payloads
      reader = sdk_metrics_export.InMemoryMetricReader()
      provider = sdk_metrics.MeterProvider(metric_readers=[reader])
      self.addCleanup(provider.shutdown)
      self.algo_config.num_generations = 2
      self.algo_config.reward_mode = "env"
      self.algo_config.temperature = None
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=["p0", "p1"],
          batch_size=1,
          reward_fns=[],
          group_order=group_order,
          otel_meter_provider=provider,
      )
      self.addCleanup(program.close)
      program.engine = self.mock_engine

      def _raw_item(pid, batch_idx, g_idx, reward):
        return datatypes.TrajectoryItem(
            prompt_id=pid,
            group_index=g_idx,
            start_step=0,
            traj={
                **_scored_traj(reward),
                "conversation_text": [
                    {"role": "user", "content": pid},
                    {"role": "assistant", "content": "answer"},
                ],
            },
            metadata={"batch_idx": batch_idx},
        )

      self.assertEqual(
          self._read_queue_groups(reader),
          {"raw_partial": 0.0, "raw_ready": 0.0, "scored": 0.0},
      )
      await program.raw_q.put(_raw_item("p0", 0, 0, 1.0))
      self.assertEqual(
          self._read_queue_groups(reader),
          {"raw_partial": 1.0, "raw_ready": 0.0, "scored": 0.0},
      )
      await program.raw_q.put(_raw_item("p0", 0, 1, 2.0))
      await program.raw_q.put(_raw_item("p1", 1, 0, 1.0))
      self.assertEqual(
          self._read_queue_groups(reader),
          {"raw_partial": 1.0, "raw_ready": 1.0, "scored": 0.0},
      )
      await program.raw_q.put(_raw_item("p1", 1, 1, 2.0))
      self.assertEqual(
          self._read_queue_groups(reader),
          {"raw_partial": 0.0, "raw_ready": 2.0, "scored": 0.0},
      )
      await program.raw_q.close()
      await program.critique_stage()
      self.assertEqual(
          self._read_queue_groups(reader),
          {"raw_partial": 0.0, "raw_ready": 0.0, "scored": 2.0},
      )

    asyncio.run(_run())


def _traj_item(tokens, clipped=None, raw_length=None):
  """Builds a TrajectoryItem, optionally with collector annotations."""
  traj = {"conversation_tokens": np.asarray(tokens, dtype=np.int32)}
  metadata = {}
  if clipped is not None:
    metadata["clipped"] = clipped
    metadata["raw_length"] = (
        raw_length if raw_length is not None else len(tokens)
    )
  return datatypes.TrajectoryItem(
      prompt_id="p", group_index=0, traj=traj, metadata=metadata
  )


class GenerationMetricsTest(absltest.TestCase):
  """Covers `_generation_metrics`, the per-prompt-group accounting."""

  def test_uses_collector_annotations(self):
    # The collector scored these against the budget actually enforced for the
    # request, which may differ from this program's default. Whatever it
    # decided is authoritative here; nothing is recomputed.
    metrics = rl_program._generation_metrics([[
        _traj_item([1, 2, 3], clipped=True, raw_length=3),
        _traj_item([1, 2], clipped=False, raw_length=2),
    ]])

    self.assertEqual(metrics["rollout/completions/clip_ratio"], 0.5)
    self.assertEqual(metrics["rollout/completions/mean_raw_length"], 2.5)

  def test_ignores_annotations_in_traj_dict(self):
    # Enforces Zero-Redundancy contract: annotations must be read strictly
    # from item.metadata, not item.traj.
    item_with_traj_only = datatypes.TrajectoryItem(
        prompt_id="p",
        group_index=0,
        traj={
            "conversation_tokens": np.array([1, 2, 3], dtype=np.int32),
            "clipped": True,
            "raw_length": 3,
        },
        metadata={},
    )
    self.assertEmpty(rl_program._generation_metrics([[item_with_traj_only]]))

  def test_zero_length_rollout_stays_in_denominator(self):
    # A rollout that ran and produced nothing is still a rollout: the agentic
    # learner divides by the whole group, so dropping it would inflate
    # clip_ratio (1.0 here instead of 0.5).
    metrics = rl_program._generation_metrics([[
        _traj_item([1, 2, 3, 4], clipped=True, raw_length=4),
        _traj_item([], clipped=False, raw_length=0),
    ]])

    self.assertEqual(metrics["rollout/completions/clip_ratio"], 0.5)
    self.assertEqual(metrics["rollout/completions/min_raw_length"], 0.0)

  def test_unannotated_items_do_not_join_the_denominator(self):
    # Mixed groups are not expected in practice, but an unannotated rollout
    # must never be counted as "not clipped" by omission.
    metrics = rl_program._generation_metrics([[
        _traj_item([1, 2, 3, 4], clipped=True, raw_length=4),
        _traj_item([1, 2, 3, 4]),
    ]])

    self.assertEqual(metrics["rollout/completions/clip_ratio"], 1.0)
    self.assertEqual(metrics["rollout/completions/mean_raw_length"], 4.0)

  def test_half_annotated_item_is_skipped_not_raised(self):
    # A producer that wrote one key and not the other is a bug, but it must
    # not take down the training step: this is only a metric.
    half = _traj_item([1, 2, 3, 4], clipped=True, raw_length=4)
    del half.metadata["raw_length"]

    metrics = rl_program._generation_metrics(
        [[half, _traj_item([1, 2], clipped=False, raw_length=2)]]
    )

    self.assertEqual(metrics["rollout/completions/clip_ratio"], 0.0)
    self.assertEqual(metrics["rollout/completions/mean_raw_length"], 2.0)

  def test_returns_empty_without_annotations(self):
    payload_only = datatypes.TrajectoryItem(prompt_id="p", traj={})
    non_dict_traj = datatypes.TrajectoryItem(prompt_id="p", traj=object())

    self.assertEmpty(rl_program._generation_metrics([]))
    self.assertEmpty(rl_program._generation_metrics([[payload_only]]))
    self.assertEmpty(rl_program._generation_metrics([[non_dict_traj]]))
    self.assertEmpty(rl_program._generation_metrics([[_traj_item([1, 2])]]))

  def test_accepts_numpy_scalar_annotations(self):
    # The collector casts these, but the trajectory may round-trip through
    # numpy on the way here.
    metrics = rl_program._generation_metrics(
        [[_traj_item([1, 2], clipped=np.True_, raw_length=np.int64(2))]]
    )

    self.assertIsInstance(metrics["rollout/completions/clip_ratio"], float)
    self.assertEqual(metrics["rollout/completions/clip_ratio"], 1.0)
    self.assertEqual(metrics["rollout/completions/mean_raw_length"], 2.0)

  def test_each_metric_uses_its_own_reduce_op(self):
    metrics = rl_program._generation_metrics([
        [
            _traj_item([], clipped=True, raw_length=8),
            _traj_item([], clipped=False, raw_length=12),
        ],
        [
            _traj_item([], clipped=False, raw_length=10),
            _traj_item([], clipped=False, raw_length=30),
        ],
    ])

    self.assertEqual(
        metrics,
        {
            "rollout/completions/clip_ratio": 0.25,
            "rollout/completions/mean_raw_length": 15.0,
            "rollout/completions/max_raw_length": 30.0,
            "rollout/completions/min_raw_length": 8.0,
        },
    )

  def test_unequal_groups_average_per_group_not_per_rollout(self):
    # Group A: 1 of 4 clipped. Group B: 2 of 2 clipped. Averaging the group
    # ratios gives 0.625; pooling rollouts would give 0.5. The agentic learner
    # averages group ratios, so this pins that behavior.
    group_a = [
        _traj_item([], clipped=c, raw_length=10)
        for c in (True, False, False, False)
    ]
    group_b = [_traj_item([], clipped=True, raw_length=10) for _ in range(2)]

    metrics = rl_program._generation_metrics([group_a, group_b])

    self.assertEqual(metrics["rollout/completions/clip_ratio"], 0.625)


class GenerationMetricsLoggingTest(absltest.TestCase):
  """Covers how the computed metrics reach the metrics logger."""

  def _log_metrics(self, metrics):
    algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        use_rollout_logps=True,
    )
    batch_config = batch_assembly.BatchConfig(
        mini_batch_size=1,
        max_seq_tokens_per_device=16,
        max_response_length=1024,
    )
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=batch_config,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
    )
    program.metrics_logger = mock.MagicMock()
    program._collect_and_log_step_metrics(
        all_step_items=[],
        generation_metrics=metrics,
        num_rollouts=0,
        num_microbatches=0,
        padding_stats=[],
        packing_time_sec=0.0,
        step_time_sec=0.0,
        consumed_policy_version=0,
        log_step=0,
    )
    return {
        f"{call.args[0]}/{call.args[1]}": call.args[2]
        for call in program.metrics_logger.log.call_args_list
    }

  def test_logs_the_names_generation_metrics_produced(self):
    # The names are the ones `_generation_metrics` returns; this pins that
    # nothing rewrites or re-prefixes them on the way to the logger.
    computed = rl_program._generation_metrics(
        [[_traj_item([1, 2], clipped=True, raw_length=2)]]
    )

    logged = self._log_metrics(computed)

    self.assertEqual(logged["rollout/completions/clip_ratio"], 1.0)
    self.assertEqual(logged["rollout/completions/max_raw_length"], 2.0)

  def test_no_metrics_logs_no_generation_metrics(self):
    logged = self._log_metrics({})

    self.assertEmpty(
        [k for k in logged if k.startswith("rollout/completions/")]
    )


class EfficiencyMetricsLoggingTest(absltest.TestCase):
  """Covers `efficiency/padding/*` and `efficiency/packing/*` step metrics."""

  def _log_padding(self, padding_stats, packing_time_sec=0.0):
    algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        use_rollout_logps=True,
    )
    batch_config = batch_assembly.BatchConfig(
        mini_batch_size=1,
        max_seq_tokens_per_device=16,
        max_response_length=1024,
    )
    program = rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        max_steps=1,
        algo_config=algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=batch_config,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
    )
    program.metrics_logger = mock.MagicMock()
    program._collect_and_log_step_metrics(
        all_step_items=[],
        num_rollouts=0,
        num_microbatches=len(padding_stats),
        padding_stats=padding_stats,
        packing_time_sec=packing_time_sec,
        step_time_sec=0.0,
        consumed_policy_version=0,
        log_step=0,
    )
    return {
        f"{call.args[0]}/{call.args[1]}": call.args[2]
        for call in program.metrics_logger.log.call_args_list
    }

  def test_logs_step_padding_summary(self):
    stats = [
        _padding_stats(row_valid_tokens=(4, 4), row_capacity=4),
        _padding_stats(row_valid_tokens=(3, 1), row_capacity=4),
    ]

    logged = self._log_padding(stats)

    self.assertAlmostEqual(logged["efficiency/padding/ratio"], 0.25)
    self.assertAlmostEqual(
        logged["efficiency/padding/microbatch_ratio_max"], 0.5
    )
    self.assertAlmostEqual(logged["efficiency/padding/row_imbalance_max"], 1.5)
    self.assertEqual(logged["efficiency/padding/valid_tokens"], 12.0)

  def test_logs_step_packing_time(self):
    stats = [
        _padding_stats(row_valid_tokens=(4, 4), row_capacity=4),
        _padding_stats(row_valid_tokens=(3, 1), row_capacity=4),
    ]

    logged = self._log_padding(stats, packing_time_sec=0.5)

    self.assertAlmostEqual(logged["efficiency/packing/time_sec_total"], 0.5)
    self.assertAlmostEqual(logged["efficiency/packing/time_sec_mean"], 0.25)

  def test_no_padding_stats_logs_no_efficiency_metrics(self):
    logged = self._log_padding([])

    self.assertEmpty([k for k in logged if k.startswith("efficiency/")])


class StandardRLProgramTrajectoryStoreTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        use_rollout_logps=True,
    )
    self.batch_config = batch_assembly.BatchConfig(
        mini_batch_size=1,
        max_seq_tokens_per_device=16,
        max_response_length=1024,
    )
    self.assembler = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        num_generations=2,
        mini_batch_size=1,
        max_packed_len=16,
    )

  def _create_program(self, **kwargs) -> rl_program.StandardRLProgram:
    return rl_program.StandardRLProgram(
        dataset=["prompt_0"],
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
        reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
        assembler=self.assembler,
        **kwargs,
    )

  def test_no_trajectory_store_by_default(self):
    program = self._create_program()
    self.assertIsNone(program.trajectory_store)
    program.close()

  def test_holds_the_instance_it_was_given(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    program = self._create_program(trajectory_store=store)
    self.assertIs(program.trajectory_store, store)
    program.close()

  def test_close_does_not_close_an_injected_store(self):
    store = mock.MagicMock(spec=in_memory_store.InMemoryTrajectoryStore)
    program = self._create_program(trajectory_store=store)
    program.close()
    store.close.assert_not_called()

  def test_close_without_a_store_does_not_raise(self):
    program = self._create_program()
    program.close()


class StandardRLProgramAsyncDatasetTest(absltest.TestCase):
  """Tests rollout_dispatch_stage with generator datasets and checkpoint resume."""

  def setUp(self):
    super().setUp()
    self.algo_config = algorithm_config.GRPOConfig(
        num_generations=2,
        use_rollout_logps=True,
    )
    self.batch_config = batch_assembly.BatchConfig(
        mini_batch_size=2,
        train_micro_batch_size=2,
        max_seq_tokens_per_device=16,
        max_response_length=16,
    )

  def test_rollout_dispatch_stage_with_generator_and_checkpoint_resume(self):
    closed = False

    def _gen_dataset():
      nonlocal closed
      try:
        for i in range(4):
          yield f"prompt_{i}"
      finally:
        closed = True

    async def _run():
      program = rl_program.StandardRLProgram(
          dataset=_gen_dataset(),
          max_steps=2,
          batch_size=2,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
      )
      mock_engine = mock.MagicMock(
          spec=distributed_rl_engine.DistributedRLEngine
      )
      mock_engine.dispatch_rollouts = mock.AsyncMock()
      program.engine = mock_engine
      # Simulate resuming at step 1 (first 2 prompts already consumed).
      program._step = 1

      await program.rollout_dispatch_stage()

      all_dispatched = _dispatched_prompts(mock_engine)
      dispatched_ids = [item["prompt_id"] for item in all_dispatched]
      dispatched_prompts = [item["prompt"] for item in all_dispatched]
      self.assertEqual(dispatched_ids, ["prompt_2", "prompt_3"])
      self.assertEqual(dispatched_prompts, ["prompt_2", "prompt_3"])
      program.close()

    asyncio.run(_run())
    self.assertTrue(closed)


class StandardRLProgramRoutedExpertsCleanupTest(absltest.TestCase):

  def test_critique_and_train_stages_drop_unbatched_routed_experts_duplicates(
      self,
  ):
    async def _run():
      algo_config = algorithm_config.AlgorithmConfig(
          num_generations=1,
          use_rollout_logps=False,
      )
      batch_config = batch_assembly.BatchConfig(
          mini_batch_size=1,
          max_seq_tokens_per_device=8,
          max_response_length=8,
      )

      routed = np.full((4, 2, 2), 3, dtype=np.int16)
      routed_ref = weakref.ref(routed)
      topk = np.zeros((2, 4), dtype=np.int32)
      payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([10, 11], dtype=np.int32),
          prompt_mask=np.ones((2,), dtype=np.float32),
          completion_ids=np.array([20, 21], dtype=np.int32),
          completion_mask=np.ones((2,), dtype=np.float32),
          advantages=np.ones((2,), dtype=np.float32),
          routed_experts=routed,
          old_topk_token_ids=topk,
          old_topk_logps=topk.astype(np.float32),
      )
      mock_create_payloads = self.enterContext(
          mock.patch.object(
              payload_builder,
              "create_trainer_payloads",
          )
      )
      mock_create_payloads.return_value = [payload]

      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=1,
          max_prompt_length=2,
          max_response_length=2,
          pad_id=0,
          num_generations=1,
          mini_batch_size=1,
      )
      program = rl_program.StandardRLProgram(
          dataset=[],
          max_steps=1,
          algo_config=algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=assembler,
          sync_weights=True,
      )
      mock_engine = mock.MagicMock()
      trained_routed_copy: list[np.ndarray] = []
      batched_routed_refs: list[weakref.ReferenceType[np.ndarray]] = []

      async def _fake_train_step(batch, **_):
        self.assertIsNotNone(batch.routed_experts)
        batched_routed_refs.append(weakref.ref(batch.routed_experts))
        trained_routed_copy.append(np.array(batch.routed_experts, copy=True))
        return {"updated": True}

      routed_alive_during_ckpt: list[bool] = []
      batched_alive_during_ckpt: list[bool] = []
      routed_alive_during_sync: list[bool] = []
      batched_alive_during_sync: list[bool] = []

      async def _fake_save_checkpoint(**_):
        routed_alive_during_ckpt.append(routed_ref() is not None)
        batched_alive_during_ckpt.append(
            any(ref() is not None for ref in batched_routed_refs)
        )

      async def _fake_sync_weights(**_):
        routed_alive_during_sync.append(routed_ref() is not None)
        batched_alive_during_sync.append(
            any(ref() is not None for ref in batched_routed_refs)
        )
        return 1

      mock_engine.train_step = _fake_train_step
      mock_engine.get_metrics = mock.AsyncMock(return_value=None)
      mock_engine.save_checkpoint = mock.AsyncMock(
          side_effect=_fake_save_checkpoint
      )
      mock_engine.sync_weights = mock.AsyncMock(side_effect=_fake_sync_weights)
      program.engine = mock_engine
      program.trajectory_logger = mock.MagicMock()

      src_item = datatypes.TrajectoryItem(
          prompt_id="p0",
          group_index=0,
          start_step=0,
          traj={
              "policy_versions": [0],
              "trajectory_reward": 1.0,
              "routed_experts": routed,
              "old_topk_token_ids": topk,
              "old_topk_logprobs": topk,
              "conversation_text": [
                  {"role": "user", "content": "q0"},
                  {"role": "assistant", "content": "answer"},
              ],
          },
          prompt_tokens=np.array([10, 11], dtype=np.int32),
          completion_tokens=np.array([20, 21], dtype=np.int32),
          action_mask=np.array([1, 1], dtype=np.int32),
          routed_experts=routed,
          metadata={"routed_experts": routed, "question": "q0"},
      )
      await program.raw_q.put(src_item)
      del routed, topk, payload

      # Run critique_stage concurrently with raw_q kept open so its coroutine
      # frame stays suspended at `await self.raw_q.get_group()` during training.
      critique_task = asyncio.create_task(program.critique_stage())
      scored_group = await program.scored_q.get()
      mock_create_payloads.return_value = None
      mock_create_payloads.reset_mock()
      self.assertNotIn("routed_experts", src_item.traj)
      self.assertNotIn("old_topk_token_ids", src_item.traj)
      self.assertNotIn("old_topk_logprobs", src_item.traj)
      self.assertNotIn("routed_experts", src_item.metadata)

      self.assertIsNotNone(scored_group)
      assert scored_group is not None
      self.assertIsNone(getattr(scored_group.items[0], "routed_experts", None))
      self.assertNotIn("routed_experts", scored_group.items[0].metadata)
      self.assertNotIn("routed_experts", scored_group.items[0].traj)
      self.assertNotIn("old_topk_token_ids", scored_group.items[0].traj)
      self.assertNotIn("old_topk_logprobs", scored_group.items[0].traj)
      self.assertIsNotNone(scored_group.payloads[0].routed_experts)
      self.assertEqual(
          scored_group.payloads[0].old_topk_token_ids.shape, (2, 4)
      )
      self.assertIsNotNone(routed_ref())

      # Re-enqueue for train_stage consumption while critique_task remains
      # suspended on raw_q, then drop local test references so train_stage owns
      # the only remaining reference to scored_group.
      await program.scored_q.put(scored_group)
      del scored_group

      await program.train_stage()
      await program.raw_q.close()
      await critique_task

      self.assertLen(trained_routed_copy, 1)
      np.testing.assert_array_equal(
          trained_routed_copy[0][0], np.full((4, 2, 2), 3, dtype=np.int16)
      )
      # Both unbatched and assembled microbatch routed_experts must be released
      # before save_checkpoint() and sync_weights() run, even with critique_stage
      # suspended concurrently on raw_q.
      self.assertEqual(routed_alive_during_ckpt, [False])
      self.assertEqual(batched_alive_during_ckpt, [False])
      self.assertEqual(routed_alive_during_sync, [False])
      self.assertEqual(batched_alive_during_sync, [False])
      self.assertIsNone(routed_ref())
      logged_row = program.trajectory_logger.log_item_async.call_args.args[0]
      self.assertNotIn("routed_experts", logged_row["metadata"])
      self.assertNotIn("routed_experts", logged_row["trajectory"])
      self.assertNotIn("old_topk_token_ids", logged_row["trajectory"])
      self.assertNotIn("old_topk_logprobs", logged_row["trajectory"])

    asyncio.run(_run())


class StandardRLProgramPromptBatchOrderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.algo_config = algorithm_config.AlgorithmConfig(
        num_generations=1,
        use_rollout_logps=False,
        sampler_is=None,
        sampler_is_threshold=2.0,
        reward_mode="env",
    )
    self.batch_config = batch_assembly.BatchConfig(
        mini_batch_size=2,
        train_micro_batch_size=2,
        max_seq_tokens_per_device=16,
        max_response_length=16,
    )
    self.mock_create_trainer_payloads = self.enterContext(
        mock.patch.object(
            payload_builder,
            "create_trainer_payloads",
            wraps=payload_builder.create_trainer_payloads,
        )
    )
    self.mock_engine = mock.AsyncMock(
        spec=rl_program.rl_engine_interface.AbstractRLEngine
    )
    self.mock_engine.train_step.return_value = {
        "updated": True,
        "metrics": {"loss": 0.1},
    }
    self.mock_engine.get_metrics.return_value = {"loss": 0.1}
    self.mock_engine.sync_weights.return_value = None
    self.mock_engine.resume_from_checkpoint.return_value = 0
    self.mock_engine.restored_checkpoint_metadata = None

  def _make_scored_item(
      self,
      prompt_id: str,
      batch_idx: int,
      reward: float = 1.0,
      policy_version: int = 0,
      group_index: int = 0,
  ) -> rl_program.ScoredGroup:
    payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([1, 2], dtype=np.int32),
        prompt_mask=np.array([1, 1], dtype=np.int32),
        completion_ids=np.array([3, 4], dtype=np.int32),
        completion_mask=np.array([1, 1], dtype=np.int32),
        advantages=np.array([reward, reward], dtype=np.float32),
        metadata={"prompt_id": prompt_id, "batch_idx": batch_idx},
    )
    item = datatypes.TrajectoryItem(
        prompt_id=prompt_id,
        group_index=group_index,
        start_step=0,
        traj={**_scored_traj(reward), "policy_versions": [policy_version]},
        metadata={"batch_idx": batch_idx},
    )
    return rl_program.ScoredGroup(
        payloads=(payload,),
        items=(item,),
        rewards=(reward,),
        reward_log_metrics={
            "rewards/mean": (np.array([reward]), np.nanmean),
            "rewards/std": (np.array([reward]), np.nanstd),
        },
    )

  def test_defaults_to_trajectory_completion_and_prompt_arrival_builds_ordered_queue(
      self,
  ):
    default_prog = rl_program.StandardRLProgram(
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
        dataset=["p0", "p1"],
    )
    self.assertEqual(
        default_prog.group_order,
        rl_program.trajectory_queue_manager.GroupOrder.TRAJECTORY_COMPLETION,
    )
    self.assertIsInstance(
        default_prog.scored_q,
        rl_program.trajectory_queue_manager.FifoGroupQueue,
    )
    default_prog.close()

    self.algo_config.temperature = None
    ordered_prog = rl_program.StandardRLProgram(
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
        dataset=["p0", "p1"],
        batch_size=4,
        group_order="prompt_arrival",
    )
    self.assertEqual(
        ordered_prog.group_order,
        rl_program.trajectory_queue_manager.GroupOrder.PROMPT_ARRIVAL,
    )
    self.assertIsInstance(
        ordered_prog.raw_q,
        rl_program.trajectory_queue_manager.TrajectoryQueueManager,
    )
    self.assertIsInstance(
        ordered_prog.scored_q,
        rl_program.trajectory_queue_manager.BatchOrderedGroupQueue,
    )
    self.assertEqual(ordered_prog.scored_q.full_batch_size, 4)
    ordered_prog.close()

  def test_train_stage_consumes_batches_in_prompt_arrival_order(self):
    async def _run():
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=["p0", "p1", "p2", "p3"],
          batch_size=2,
          group_order=rl_program.trajectory_queue_manager.GroupOrder.PROMPT_ARRIVAL,
      )
      program.engine = self.mock_engine

      # Batch 1 arrives before batch 0.
      await program.scored_q.put(self._make_scored_item("p2", batch_idx=1))
      await program.scored_q.put(self._make_scored_item("p3", batch_idx=1))
      await program.scored_q.put(self._make_scored_item("p0", batch_idx=0))
      await program.scored_q.put(self._make_scored_item("p1", batch_idx=0))
      await program.scored_q.close()

      trained_batches: list[list[str]] = []

      async def _record_train_step(batch, **_):
        trained_batches.append(
            [m["prompt_id"] for m in batch.metadata.get("items", [])]
            if "items" in batch.metadata
            else [batch.metadata.get("traj_id", "")]
        )
        return {"loss": 0.1}

      self.mock_engine.train_step.side_effect = _record_train_step
      committed_order: list[tuple[int, float]] = []
      program.on_step_end = lambda step, _: committed_order.append(
          (step, program.last_step_result.reward_mean)
      )

      await program.train_stage()
      self.assertEqual(program.step, 2)
      self.assertEqual(program.dispatch_window.next_batch, 2)
      self.assertEqual(self.mock_engine.train_step.call_count, 2)
      program.close()

    asyncio.run(_run())

  def test_train_stage_attributes_monotonic_prep_lag_and_logs_data_wait(
      self,
  ):
    async def _run():
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          batch_config=self.batch_config,
          dataset=["p0", "p1"],
          batch_size=2,
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
      )
      program.engine = self.mock_engine
      # Two groups ready at monotonic t=12.0 and t=10.0: the micro-batch
      # waited on the later group (12.0). At dispatch time (12.25), local
      # prep_lag is 0.25s; out of 0.6s trainer idle wait, 0.25s is data_plane
      # and 0.35s is rollout.
      for prompt_id, ready_mono, critique_s in (
          ("p0", 12.0, 0.07),
          ("p1", 10.0, 0.13),
      ):
        await program.scored_q.put(
            dataclasses.replace(
                self._make_scored_item(prompt_id, batch_idx=0),
                rollout_ready_mono=ready_mono,
                critique_time_s=critique_s,
            )
        )
      await program.scored_q.close()

      async def _train_step(batch, **_):
        del batch
        return {
            "metrics": datatypes.MetricsBuffer(
                id=1, microbatch_data_waits=(0.6,)
            )
        }

      self.mock_engine.train_step.side_effect = _train_step

      with mock.patch.object(rl_program.time, "monotonic", return_value=12.25):
        await program.train_stage()

      logged = {
          name: program.metrics_logger.get_metric("perf", name, "train")
          for name in (
              "trainer_data_wait_time",
              "trainer_data_wait_data_plane",
              "trainer_data_wait_rollout",
              "critique_time",
          )
      }
      self.assertAlmostEqual(logged["trainer_data_wait_time"], 0.6)
      self.assertAlmostEqual(logged["trainer_data_wait_data_plane"], 0.25)
      self.assertAlmostEqual(logged["trainer_data_wait_rollout"], 0.35)
      self.assertAlmostEqual(logged["critique_time"], 0.20)
      program.close()

    asyncio.run(_run())

  def test_short_batch_flushes_and_commits_without_waiting_for_next_batch(self):
    async def _run():
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=["p0"],
          batch_size=2,
          max_staleness=0,
          group_order=rl_program.trajectory_queue_manager.GroupOrder.PROMPT_ARRIVAL,
      )
      program.engine = self.mock_engine
      assert isinstance(
          program.scored_q,
          rl_program.trajectory_queue_manager.BatchOrderedGroupQueue,
      )
      await program.scored_q.put(
          self._make_scored_item("p0", batch_idx=0, reward=2.5)
      )
      await program.scored_q.close()

      await program.train_stage()
      self.assertEqual(program.step, 1)
      self.assertEqual(program.dispatch_window.next_batch, 1)
      self.assertAlmostEqual(program.last_step_result.reward_mean, 2.5)
      self.assertTrue(program.dispatch_window.is_released)
      program.close()

    asyncio.run(_run())

  def test_skip_updates_next_batch_on_ordered_queue(self):
    program = rl_program.StandardRLProgram(
        algo_config=self.algo_config,
        rollout_temperature=0.9,
        rollout_returns_routed_experts=False,
        batch_config=self.batch_config,
        dataset=["p0", "p1", "p2"],
        batch_size=2,
        max_staleness=1,
        group_order=rl_program.trajectory_queue_manager.GroupOrder.PROMPT_ARRIVAL,
    )
    assert isinstance(
        program.scored_q,
        rl_program.trajectory_queue_manager.BatchOrderedGroupQueue,
    )
    self.assertEqual(program.dispatch_window.next_batch, 0)

    program.scored_q.skip(0, 2)
    self.assertEqual(program.dispatch_window.next_batch, 2)
    program.close()

  def test_prompt_arrival_dispatch_window_bounds_staleness_and_preserves_batch_order(
      self,
  ):
    async def _run():
      grpo_cfg = algorithm_config.GRPOConfig(
          num_generations=2,
          use_rollout_logps=False,
          beta=0.0,
      )
      batch_cfg = batch_assembly.BatchConfig(mini_batch_size=2)
      dataset = [{"prompt": f"p{i}", "prompt_id": f"p{i}"} for i in range(6)]
      program = rl_program.StandardRLProgram(
          algo_config=grpo_cfg,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=batch_cfg,
          dataset=dataset,
          batch_size=2,
          max_steps=3,
          max_staleness=1,
          reward_fns=[
              lambda prompts, completions, **_: [
                  2.0 if c.endswith("_1") else 1.0 for c in completions
              ]
          ],
          group_order=rl_program.trajectory_queue_manager.GroupOrder.PROMPT_ARRIVAL,
      )
      program.engine = self.mock_engine

      # Simulate out-of-order completion: batch 1 (p2, p3) finishes immediately,
      # while batch 0 (p0, p1) finishes slower, and batch 2 (p4, p5) must be
      # gated by DispatchWindow until batch 0 commits and syncs weights to v=1.
      dispatched_versions: dict[str, int] = {}
      completed_items: asyncio.Queue[datatypes.TrajectoryItem | None] = (
          asyncio.Queue()
      )
      batch0_delayed: list[datatypes.TrajectoryItem] = []

      async def _dispatch_rollouts(prompts, **kwargs):
        num_generations = kwargs["num_generations"]
        req_ids: list[str] = []
        for prompt_dict in prompts:
          pid = prompt_dict["prompt_id"]
          meta = dict(prompt_dict["metadata"])
          v = program.policy_version
          dispatched_versions[pid] = v
          items = [
              datatypes.TrajectoryItem(
                  prompt_id=pid,
                  group_index=g,
                  start_step=program.step,
                  prompt_tokens=np.array([1, 2], dtype=np.int32),
                  completion_tokens=np.array([3, 4], dtype=np.int32),
                  action_mask=np.array([1, 1], dtype=np.int32),
                  traj={
                      "policy_versions": [v],
                      "status": datatypes.TrajectoryStatus.SUCCEEDED,
                      "trajectory_reward": 0.0,
                      "prompt_tokens": [1, 2],
                      "conversation_tokens": [3, 4],
                      "conversation_masks": [1, 1],
                      "conversation_text": [
                          {"role": "user", "content": pid},
                          {"role": "assistant", "content": f"{pid}_{g}"},
                      ],
                  },
                  metadata=meta,
              )
              for g in range(num_generations)
          ]
          if meta["batch_idx"] == 0:
            batch0_delayed.extend(items)
          else:
            for it in items:
              await completed_items.put(it)
            if pid == "p3":
              for it in batch0_delayed:
                await completed_items.put(it)
              batch0_delayed.clear()
            if pid == "p5":
              await completed_items.put(None)
          req_ids.extend(f"req_{pid}_{g}" for g in range(num_generations))
        return req_ids

      async def _poll_rollouts(timeout_s=0.1):
        del timeout_s
        try:
          item = await asyncio.wait_for(completed_items.get(), timeout=0.02)
        except asyncio.TimeoutError:
          return []
        if item is None:
          return []
        return [item]

      self.mock_engine.dispatch_rollouts = mock.AsyncMock(
          side_effect=_dispatch_rollouts
      )
      self.mock_engine.poll_rollouts = mock.AsyncMock(
          side_effect=_poll_rollouts
      )
      version_counter = 0

      async def _sync_weights(**_):
        nonlocal version_counter
        version_counter += 1
        return version_counter

      self.mock_engine.sync_weights.side_effect = _sync_weights

      committed_batches: list[tuple[int, int, list[str], list[int]]] = []
      orig_commit = program.scored_q.commit

      def _spy_commit(step, groups=None):
        items: list[datatypes.TrajectoryItem] = []
        for grp in groups or ():
          items.extend(grp)
        committed_batches.append((
            step,
            step,
            [str(it.prompt_id) for it in items],
            [it.policy_versions[-1] for it in items],
        ))
        return orig_commit(step, groups=groups)

      program.scored_q.commit = _spy_commit

      await asyncio.wait_for(program.run_async(self.mock_engine), timeout=5.0)

      # Batch 0 (p0, p1) and Batch 1 (p2, p3) were dispatched under v=0;
      # Batch 2 (p4, p5) was blocked by DispatchWindow(max_staleness=1) until
      # Step 0 committed and synced weights to v=1.
      self.assertEqual(
          dispatched_versions,
          {"p0": 0, "p1": 0, "p2": 0, "p3": 0, "p4": 1, "p5": 1},
      )
      self.assertEqual(program.step, 3)
      self.assertEqual(program.raw_q.filtered_groups_count, 0)
      self.assertLen(committed_batches, 3)

      # Step 0 consumes Batch 0 (p0, p1), Step 1 consumes Batch 1 (p2, p3),
      # Step 2 consumes Batch 2 (p4, p5). Every rollout satisfies
      # 0 <= consumed_version - item.policy_version <= max_staleness (1).
      self.assertEqual(
          [prompts for _, _, prompts, _ in committed_batches],
          [
              ["p0", "p0", "p1", "p1"],
              ["p2", "p2", "p3", "p3"],
              ["p4", "p4", "p5", "p5"],
          ],
      )
      for step, consumed_v, _, item_versions in committed_batches:
        for v in item_versions:
          staleness = consumed_v - v
          self.assertBetween(
              staleness,
              0,
              program.max_staleness,
              msg=f"step={step} consumed_v={consumed_v} item_v={v}",
          )
      program.close()

    asyncio.run(_run())

  def test_resume_skips_scored_q_and_seeks_dataset_from_restored_step(self):
    async def _run():
      dataset = [f"p{i}" for i in range(6)]
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=dataset,
          batch_size=2,
          max_staleness=1,
          group_order=rl_program.trajectory_queue_manager.GroupOrder.PROMPT_ARRIVAL,
      )
      self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=2)
      self.mock_engine.restored_checkpoint_metadata = {
          "policy_version": 2,
          "committed_prompt_ids": ["prompt_0"],
      }
      program.engine = self.mock_engine

      await program._resume_from_checkpoint()
      self.assertEqual(program.step, 2)
      self.assertEqual(program.policy_version, 2)
      self.assertEqual(program.dispatch_window.next_batch, 2)
      self.assertFalse(program.dispatch_window.uses_prompt_id_resume)

      # Dispatch stage skips batches 0 and 1 (4 prompts: p0..p3) and starts at
      # batch 2 (p4, p5).
      await program.rollout_dispatch_stage()
      dispatched_coords = [
          prompt_item["metadata"]
          for prompt_item in _dispatched_prompts(self.mock_engine)
      ]
      self.assertEqual(
          [c["prompt_idx"] for c in dispatched_coords],
          [4, 5],
      )
      self.assertEqual(
          [c["batch_idx"] for c in dispatched_coords],
          [2, 2],
      )
      program.close()

    asyncio.run(_run())

  def test_off_policy_checkpoint_save_and_restore_out_of_order(self):
    """Verifies off-policy checkpoint save & restore skips committed/skipped prompts and re-dispatches in-flight prompts."""

    async def _run():
      self.algo_config.num_generations = 4

      def _create_payloads(group, rewards=None, **kwargs):
        del rewards, kwargs
        mock_payload = datatypes.RLTrainerPayload(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            prompt_mask=np.array([1, 1], dtype=np.float32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_mask=np.array([1, 1], dtype=np.float32),
            advantages=np.array([1.0, 1.0], dtype=np.float32),
        )
        return [mock_payload for _ in group]

      self.mock_create_trainer_payloads.side_effect = _create_payloads

      # --- Run 1 (max_steps=1, max_staleness=2, full_batch_size=2) ---
      # Dataset: prompt_0 .. prompt_5
      # prompt_0 and prompt_3 complete fast -> trained & committed in Step 0.
      # prompt_1 fails (< 2 valid items) -> dropped at raw_q -> in
      # skipped_prompt_ids.
      # prompt_2 is slow -> still in-flight when Step 0 finishes and saves
      # checkpoint.
      run1_poll_queue: asyncio.Queue[list[datatypes.TrajectoryItem]] = (
          asyncio.Queue()
      )
      run1_bg_tasks: list[asyncio.Task[Any]] = []
      saved_checkpoints: list[dict[str, Any]] = []

      async def _save_ckpt(**kwargs):
        saved_checkpoints.append(dict(kwargs["metadata"]))

      self.mock_engine.save_checkpoint = mock.AsyncMock(side_effect=_save_ckpt)
      self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=0)
      self.mock_engine.restored_checkpoint_metadata = None

      async def _run1_dispatch(prompts, **kwargs):
        req_ids: list[str] = []
        for p in prompts:
          pid = p["prompt_id"]
          pv = -3 if pid == "prompt_1" else kwargs.get("policy_version", 0)
          batch = [
              distributed_rl_engine._response_to_trajectory_item(
                  _create_rollout_response(
                      f"req_{pid}_{g_idx}",
                      pid,
                      group_index=g_idx,
                      policy_version=pv,
                      reward=1.0,
                  )
              )
              for g_idx in range(4)
          ]

          if pid in ("prompt_0", "prompt_1", "prompt_3"):
            await run1_poll_queue.put(batch)
          else:

            async def _delayed(b):
              await asyncio.sleep(10.0)
              await run1_poll_queue.put(b)

            run1_bg_tasks.append(asyncio.create_task(_delayed(batch)))
          req_ids.extend(f"req_{pid}_{g}" for g in range(4))
        return req_ids

      async def _run1_poll(timeout_s=0.1):
        del timeout_s
        try:
          return await asyncio.wait_for(run1_poll_queue.get(), timeout=0.02)
        except asyncio.TimeoutError:
          return []

      self.mock_engine.dispatch_rollouts = mock.AsyncMock(
          side_effect=_run1_dispatch
      )
      self.mock_engine.poll_rollouts = mock.AsyncMock(side_effect=_run1_poll)

      program1 = rl_program.StandardRLProgram(
          dataset=[f"q_{i}" for i in range(6)],
          max_steps=1,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          batch_size=2,
          max_staleness=2,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=batch_assembly.PaddedBatchAssembler(
              batch_size=4,
              max_prompt_length=4,
              max_response_length=4,
              pad_id=0,
              num_generations=4,
              mini_batch_size=2,
          ),
          sync_weights=True,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      )
      await asyncio.wait_for(program1.run_async(self.mock_engine), timeout=5.0)
      program1.close()
      for t in run1_bg_tasks:
        t.cancel()

      self.assertLen(saved_checkpoints, 1)
      ckpt_step0 = saved_checkpoints[0]
      self.assertEqual(ckpt_step0["global_step"], 1)
      self.assertEqual(ckpt_step0["policy_version"], 1)
      self.assertEqual(
          ckpt_step0["committed_prompt_ids"], ["prompt_0", "prompt_3"]
      )
      self.assertEqual(ckpt_step0["skipped_prompt_ids"], ["prompt_1"])

      # --- Run 2: Resume from ckpt_step0 with max_steps=2 ---
      run2_poll_queue: asyncio.Queue[list[datatypes.TrajectoryItem]] = (
          asyncio.Queue()
      )
      run2_bg_tasks: list[asyncio.Task[Any]] = []
      run2_dispatched: list[str] = []
      run2_consumed: list[str] = []
      run2_ckpts: list[dict[str, Any]] = []

      async def _save_ckpt_run2(**kwargs):
        run2_ckpts.append(dict(kwargs["metadata"]))

      self.mock_engine.save_checkpoint = mock.AsyncMock(
          side_effect=_save_ckpt_run2
      )
      self.mock_engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)
      self.mock_engine.restored_checkpoint_metadata = dict(ckpt_step0)

      delays_run2 = {"prompt_2": 0.04, "prompt_4": 0.01, "prompt_5": 0.08}

      async def _run2_dispatch(prompts, **kwargs):
        req_ids: list[str] = []
        for p in prompts:
          pid = p["prompt_id"]
          run2_dispatched.append(pid)
          pv = kwargs.get("policy_version", 0)
          batch = [
              distributed_rl_engine._response_to_trajectory_item(
                  _create_rollout_response(
                      f"req_{pid}_{g_idx}",
                      pid,
                      group_index=g_idx,
                      policy_version=pv,
                      reward=1.0,
                  )
              )
              for g_idx in range(4)
          ]

          async def _delayed_put(b, d):
            await asyncio.sleep(d)
            await run2_poll_queue.put(b)

          run2_bg_tasks.append(
              asyncio.create_task(
                  _delayed_put(batch, delays_run2.get(pid, 0.01))
              )
          )
          req_ids.extend(f"req_{pid}_{g}" for g in range(4))
        return req_ids

      async def _run2_poll(timeout_s=0.1):
        del timeout_s
        try:
          return await asyncio.wait_for(run2_poll_queue.get(), timeout=0.02)
        except asyncio.TimeoutError:
          return []

      self.mock_engine.dispatch_rollouts = mock.AsyncMock(
          side_effect=_run2_dispatch
      )
      self.mock_engine.poll_rollouts = mock.AsyncMock(side_effect=_run2_poll)

      self.algo_config.temperature = None
      program2 = rl_program.StandardRLProgram(
          dataset=[f"q_{i}" for i in range(6)],
          max_steps=2,
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          batch_size=2,
          max_staleness=2,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=batch_assembly.PaddedBatchAssembler(
              batch_size=4,
              max_prompt_length=4,
              max_response_length=4,
              pad_id=0,
              num_generations=4,
              mini_batch_size=2,
          ),
          sync_weights=True,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      )
      orig_commit2 = program2.scored_q.commit

      def _spy_commit2(step, groups=None):
        if groups:
          for grp in groups:
            if grp:
              run2_consumed.append(grp[0].prompt_id)
        return orig_commit2(step, groups=groups)

      program2.scored_q.commit = _spy_commit2

      await asyncio.wait_for(program2.run_async(self.mock_engine), timeout=5.0)
      program2.close()
      for t in run2_bg_tasks:
        t.cancel()

      self.assertEqual(program2.step, 2)
      self.assertEqual(run2_dispatched, ["prompt_2", "prompt_4", "prompt_5"])
      self.assertEqual(run2_consumed, ["prompt_4", "prompt_2"])
      self.assertLen(run2_ckpts, 1)
      self.assertEqual(
          run2_ckpts[0]["committed_prompt_ids"],
          ["prompt_0", "prompt_2", "prompt_3", "prompt_4"],
      )
      self.assertEqual(run2_ckpts[0]["skipped_prompt_ids"], ["prompt_1"])

    asyncio.run(_run())

  def test_polling_stage_worker_error_aborts_run_instead_of_hanging(self):
    async def _run():
      rollout_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
      actor_handle = mock.MagicMock(spec=remote_execution.ActorHandle)

      async def _dispatch_task(
          request_id=None, method_name=None, *args, **kwargs
      ):
        del method_name, args, kwargs
        return request_id or ""

      async def _failing_poll_responses(timeout_s=50.0):
        del timeout_s
        await asyncio.sleep(0.01)
        raise RuntimeError("Rollout worker RPC connection lost")

      rollout_handle.dispatch_task = mock.AsyncMock(side_effect=_dispatch_task)
      rollout_handle.poll_responses = mock.AsyncMock(
          side_effect=_failing_poll_responses
      )

      engine = _make_engine(
          rollout_workers=[rollout_handle],
          trainer_workers={datatypes.Role.ACTOR: actor_handle},
      )
      self.algo_config.num_generations = 1
      self.batch_config.mini_batch_size = 1

      program = rl_program.StandardRLProgram(
          dataset=["q_0"],
          max_steps=1,
          algo_config=self.algo_config,
          batch_config=self.batch_config,
          batch_size=1,
          max_staleness=1,
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          assembler=batch_assembly.PaddedBatchAssembler(
              batch_size=1,
              max_prompt_length=4,
              max_response_length=4,
              pad_id=0,
              num_generations=1,
              mini_batch_size=1,
          ),
          sync_weights=False,
      )
      try:
        with self.assertRaisesRegex(
            RuntimeError, "Rollout worker RPC connection lost"
        ):
          await asyncio.wait_for(program.run_async(engine), timeout=0.5)
      finally:
        program.close()
        await engine.close()

    asyncio.run(_run())

  def test_scored_group_validation(self):
    """Verifies ScoredGroup invariants."""
    dummy_payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([1, 2], dtype=np.int32),
        prompt_mask=np.array([1, 1], dtype=np.int32),
        completion_ids=np.array([3, 4], dtype=np.int32),
        completion_mask=np.array([1, 1], dtype=np.int32),
        advantages=np.array([1.0, 1.0], dtype=np.float32),
    )
    item_p0 = datatypes.TrajectoryItem(
        prompt_id="p0", group_index=0, start_step=0, traj=_scored_traj()
    )
    item_p1 = datatypes.TrajectoryItem(
        prompt_id="p1", group_index=1, start_step=0, traj=_scored_traj()
    )
    with self.assertRaisesRegex(ValueError, "equal-length"):
      rl_program.ScoredGroup(
          payloads=(dummy_payload,),
          items=(item_p0, item_p0),
          rewards=(1.0,),
      )
    with self.assertRaisesRegex(ValueError, "at least one rollout"):
      rl_program.ScoredGroup(payloads=(), items=(), rewards=())
    with self.assertRaisesRegex(ValueError, "share a single prompt_id"):
      rl_program.ScoredGroup(
          payloads=(dummy_payload, dummy_payload),
          items=(item_p0, item_p1),
          rewards=(1.0, 1.0),
      )

  def test_critique_emits_one_scored_group_per_group(self):
    """Verifies critique emission and group ordering across both GroupOrders."""

    async def _run():
      self.algo_config.num_generations = 2

      def _create_payloads(group, rewards=None, **kwargs):
        del group, kwargs
        return [
            datatypes.RLTrainerPayload(
                prompt_ids=np.array([idx, idx], dtype=np.int32),
                prompt_mask=np.array([1, 1], dtype=np.int32),
                completion_ids=np.array([3, 4], dtype=np.int32),
                completion_mask=np.array([1, 1], dtype=np.int32),
                advantages=np.array([r, r], dtype=np.float32),
            )
            for idx, r in enumerate(rewards)
        ]

      self.mock_create_trainer_payloads.side_effect = _create_payloads

      for order, expected_prompts in (
          (rl_program.GroupOrder.TRAJECTORY_COMPLETION, ["p2", "p0"]),
          (rl_program.GroupOrder.PROMPT_ARRIVAL, ["p0", "p1"]),
      ):
        self.algo_config.reward_mode = "env"
        self.algo_config.temperature = None
        program = rl_program.StandardRLProgram(
            algo_config=self.algo_config,
            rollout_temperature=0.9,
            rollout_returns_routed_experts=False,
            batch_config=self.batch_config,
            dataset=["p0", "p1", "p2"],
            batch_size=2,
            reward_fns=[],
            group_order=order,
        )
        program.engine = self.mock_engine

        def _raw_item(pid, batch_idx, g_idx, reward):
          return datatypes.TrajectoryItem(
              prompt_id=pid,
              group_index=g_idx,
              start_step=0,
              traj={
                  **_scored_traj(reward),
                  "conversation_text": [
                      {"role": "user", "content": pid},
                      {"role": "assistant", "content": "answer"},
                  ],
              },
              metadata={"batch_idx": batch_idx},
          )

        # Complete p2 (batch 1) first, then p0 and p1 (batch 0).
        await program.raw_q.put(
            _raw_item("p2", batch_idx=1, g_idx=0, reward=3.0)
        )
        await program.raw_q.put(
            _raw_item("p2", batch_idx=1, g_idx=1, reward=4.0)
        )
        await program.raw_q.put(
            _raw_item("p0", batch_idx=0, g_idx=0, reward=1.0)
        )
        await program.raw_q.put(
            _raw_item("p0", batch_idx=0, g_idx=1, reward=2.0)
        )
        await program.raw_q.put(
            _raw_item("p1", batch_idx=0, g_idx=0, reward=5.0)
        )
        await program.raw_q.put(
            _raw_item("p1", batch_idx=0, g_idx=1, reward=6.0)
        )
        await program.raw_q.close()

        await program.critique_stage()

        g1 = await asyncio.wait_for(program.scored_q.get(), timeout=1.0)
        g2 = await asyncio.wait_for(program.scored_q.get(), timeout=1.0)
        assert g1 is not None and g2 is not None
        self.assertEqual(
            [g1.items[0].prompt_id, g2.items[0].prompt_id],
            expected_prompts,
        )
        self.assertEqual([it.group_index for it in g1.items], [0, 1])
        self.assertEqual(
            [int(p.prompt_ids[0]) for p in g1.payloads],
            [0, 1],
        )
        if order == rl_program.GroupOrder.PROMPT_ARRIVAL:
          self.assertEqual(g1.rewards, (1.0, 2.0))
          self.assertEqual(g2.rewards, (5.0, 6.0))
          # Batch 0 has served full_batch_size=2 groups, so get() returns None
          # until commit advances to batch 1.
          self.assertIsNone(await program.scored_q.get())
          program.scored_q.commit(0)
          g3 = await asyncio.wait_for(program.scored_q.get(), timeout=1.0)
          assert g3 is not None
          self.assertEqual(g3.items[0].prompt_id, "p2")
          self.assertEqual(g3.rewards, (3.0, 4.0))
        program.close()

    asyncio.run(_run())

  def test_max_version_span_validation_and_edf_priority_ordering(self):
    """Verifies max_version_span validation, raw_q span filtering, and scored_q EDF priority ordering."""
    with self.assertRaisesRegex(ValueError, "max_version_span"):
      rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=["p0"],
          reward_fns=[],
          max_version_span=-1,
      )
    with self.assertRaisesRegex(
        ValueError, "max_version_span is only supported"
    ):
      self.algo_config.temperature = None
      rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=["p0"],
          reward_fns=[],
          max_version_span=2,
          group_order=rl_program.GroupOrder.PROMPT_ARRIVAL,
      )

    async def _run():
      self.algo_config.num_generations = 2
      self.algo_config.reward_mode = "env"
      dummy_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([1, 2], dtype=np.int32),
          prompt_mask=np.array([1, 1], dtype=np.int32),
          completion_ids=np.array([3, 4], dtype=np.int32),
          completion_mask=np.array([1, 1], dtype=np.int32),
          advantages=np.array([1.0, 1.0], dtype=np.float32),
      )
      self.mock_create_trainer_payloads.return_value = [
          dummy_payload,
          dummy_payload,
      ]
      self.algo_config.temperature = None
      program = rl_program.StandardRLProgram(
          algo_config=self.algo_config,
          rollout_temperature=0.9,
          rollout_returns_routed_experts=False,
          batch_config=self.batch_config,
          dataset=["p0", "p1", "p2"],
          reward_fns=[],
          max_staleness=2,
          max_version_span=1,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      )
      program.policy_version = 3
      try:
        # 1. raw_q rejects group spanning versions [1, 2, 3] (span 2 > 1).
        for g_idx in range(2):
          await program.raw_q.put(
              datatypes.TrajectoryItem(
                  prompt_id="p_wide_span",
                  group_index=g_idx,
                  start_step=0,
                  traj={
                      **_scored_traj(1.0),
                      "policy_versions": [1, 2, 3],
                  },
              )
          )
        self.assertEqual(program.raw_q.ready_groups_count, 0)
        self.assertEqual(program.raw_q.filtered_groups_count, 1)

        # 2. Build multi-version ScoredGroups via `_critique_group` (exercising
        # `_build_scored_item` -> `_scored_group_policy_version` -> metrics).
        def _multi_version_raw_item(
            prompt_id: str, group_index: int, versions: list[int]
        ) -> datatypes.TrajectoryItem:
          return datatypes.TrajectoryItem(
              prompt_id=prompt_id,
              group_index=group_index,
              start_step=0,
              traj={
                  **_scored_traj(1.0),
                  "policy_versions": list(versions),
                  "conversation_text": [
                      {"role": "user", "content": prompt_id},
                      {"role": "assistant", "content": "answer"},
                  ],
              },
              metadata={},
          )

        # Both items finished at v=3 (despite starting at v=1 and v=2) -> EDF=3.
        newer_group = program._critique_group([
            _multi_version_raw_item("p_newer", 0, [1, 3]),
            _multi_version_raw_item("p_newer", 1, [2, 3]),
        ])
        self.assertEqual(
            [it.policy_versions for it in newer_group.items], [[1, 3], [2, 3]]
        )

        # Item 0 finished at v=3 ([1, 3]), Item 1 finished at v=2 ([1, 2])
        # -> EDF priority key is min(3, 2) = 2 < 3.
        older_mixed_group = program._critique_group([
            _multi_version_raw_item("p_older", 0, [1, 3]),
            _multi_version_raw_item("p_older", 1, [1, 2]),
        ])
        self.assertEqual(
            [it.policy_versions for it in older_mixed_group.items],
            [[1, 3], [1, 2]],
        )

        # All-invalid tombstone groups sort behind valid aging groups, and
        # unversioned tombstones preserve `has_policy_version(...) == False`.
        def _tombstone_raw(pid: str, g: int) -> datatypes.TrajectoryItem:
          return datatypes.TrajectoryItem(
              prompt_id=pid,
              group_index=g,
              start_step=0,
              traj={
                  "trajectory_reward": 0.0,
                  "status": datatypes.TrajectoryStatus.FAILED,
              },
              metadata={},
              is_valid=False,
          )

        all_tombstone_group = program._critique_group([
            _tombstone_raw("p_all_failed", 0),
            _tombstone_raw("p_all_failed", 1),
        ])
        self.assertFalse(
            rl_program.trajectory_queue_manager.has_policy_version(
                all_tombstone_group.items[0]
            )
        )
        mixed_tombstone_group = program._critique_group([
            _multi_version_raw_item("p_mixed_tombstone", 0, [1, 2]),
            _tombstone_raw("p_mixed_tombstone", 1),
        ])
        self.assertFalse(
            rl_program.trajectory_queue_manager.has_policy_version(
                mixed_tombstone_group.items[1]
            )
        )
        self.assertEqual(
            rl_program._scored_group_policy_version(mixed_tombstone_group), 2
        )

        await program.scored_q.put(all_tombstone_group)
        await program.scored_q.put(newer_group)
        await program.scored_q.put(older_mixed_group)

        first = await program.scored_q.get()
        second = await program.scored_q.get()
        third = await program.scored_q.get()
        assert first is not None and second is not None and third is not None
        self.assertEqual(first.items[0].prompt_id, "p_older")
        self.assertEqual(second.items[0].prompt_id, "p_newer")
        self.assertEqual(third.items[0].prompt_id, "p_all_failed")

        # 3. Staleness metrics reflect latest sampled version (3->0, 2->1)
        # rather than initial turn version v_0=1, and log version_span_*.
        program._collect_and_log_step_metrics(
            all_step_items=first.items,
            num_rollouts=2,
            num_microbatches=1,
            padding_stats=[],
            packing_time_sec=0.0,
            step_time_sec=1.0,
            consumed_policy_version=3,
            log_step=0,
        )
        logger = program.metrics_logger
        self.assertAlmostEqual(
            logger.get_metric("rollout", "staleness_max", "train"), 1.0
        )
        self.assertAlmostEqual(
            logger.get_metric("rollout", "staleness_min", "train"), 0.0
        )
        self.assertAlmostEqual(
            logger.get_metric("rollout", "staleness_mean", "train"), 0.5
        )
        self.assertAlmostEqual(
            logger.get_metric("rollout", "version_span_max", "train"), 2.0
        )
        self.assertAlmostEqual(
            logger.get_metric("rollout", "version_span_mean", "train"), 1.5
        )
      finally:
        program.close()

    asyncio.run(_run())

  def test_rollout_dispatch_stage_coalesces_large_batch_into_64_prompt_waves(
      self,
  ):
    async def _run():
      dataset = [f"q_{i}" for i in range(150)]
      program = rl_program.StandardRLProgram(
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          dataset=dataset,
          max_steps=1,
          batch_size=150,
          algo_config=self.algo_config,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          max_staleness=0,
      )
      program.engine = self.mock_engine
      try:
        with self.assertLogs(level="INFO") as logs:
          await program.rollout_dispatch_stage()
        wave_sizes = [
            len(call.args[0])
            for call in self.mock_engine.dispatch_rollouts.call_args_list
        ]
        self.assertEqual(wave_sizes, [64, 64, 22])
        # Each prompt keeps its `[pipeline] DISPATCH` line with the fields log
        # parsers read, logged with its wave; the wave line has another prefix.
        pipeline_logs = [
            log.split("[pipeline] ", 1)[1]
            for log in logs.output
            if "[pipeline] " in log
        ]
        self.assertEqual(
            pipeline_logs[:2],
            [
                (
                    "DISPATCH prompt_id=prompt_0 prompt_idx=0 batch_idx=0"
                    " intra_batch_idx=0 policy_version=0 next_batch=0"
                ),
                (
                    "DISPATCH prompt_id=prompt_1 prompt_idx=1 batch_idx=0"
                    " intra_batch_idx=1 policy_version=0 next_batch=0"
                ),
            ],
        )
        self.assertEqual(
            [
                i
                for i, log in enumerate(pipeline_logs)
                if not log.startswith("DISPATCH prompt_id=")
            ],
            [64, 129, 152],
        )
        self.assertEqual(
            pipeline_logs[64],
            "WAVE_DISPATCH count=64 policy_version=0 next_batch=0",
        )
        dispatched_ids = [
            prompt_item["prompt_id"]
            for prompt_item in _dispatched_prompts(self.mock_engine)
        ]
        self.assertEqual(dispatched_ids, [f"prompt_{i}" for i in range(150)])
      finally:
        program.close()

    asyncio.run(_run())

  def test_rollout_dispatch_stage_flushes_immediately_on_filtered_slot_refill(
      self,
  ):
    async def _run():
      wave_q: asyncio.Queue[list[str]] = asyncio.Queue()

      async def _mock_dispatch(prompts, **kwargs):
        del kwargs
        await wave_q.put([p["prompt_id"] for p in prompts])
        return ["req"] * len(prompts)

      self.mock_engine.dispatch_rollouts.side_effect = _mock_dispatch
      program = rl_program.StandardRLProgram(
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          dataset=[f"q_{i}" for i in range(8)],
          max_steps=2,
          batch_size=4,
          algo_config=self.algo_config,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          max_staleness=0,
      )
      program.engine = self.mock_engine
      dispatch_task = asyncio.create_task(program.rollout_dispatch_stage())
      try:
        first_wave = await asyncio.wait_for(wave_q.get(), timeout=1.0)
        self.assertEqual(
            first_wave,
            ["prompt_0", "prompt_1", "prompt_2", "prompt_3"],
        )

        # Filtering 1 group frees exactly 1 slot; prompt_4 must flush
        # immediately once admitted because `can_admit` returns False again.
        program.dispatch_window.on_group_filtered([
            datatypes.TrajectoryItem(
                group_index=0,
                prompt_id="prompt_0",
                start_step=0,
                traj=_scored_traj(),
            )
        ])
        second_wave = await asyncio.wait_for(wave_q.get(), timeout=1.0)
        self.assertEqual(second_wave, ["prompt_4"])
      finally:
        dispatch_task.cancel()
        await asyncio.gather(dispatch_task, return_exceptions=True)
        program.close()

    asyncio.run(_run())

  def test_rollout_dispatch_stage_flushes_when_window_fills_between_reads(
      self,
  ):
    async def _run():
      wave_q: asyncio.Queue[list[str]] = asyncio.Queue()

      async def _mock_dispatch(prompts, **kwargs):
        del kwargs
        await wave_q.put([p["prompt_id"] for p in prompts])
        return ["req"] * len(prompts)

      self.mock_engine.dispatch_rollouts.side_effect = _mock_dispatch
      program = rl_program.StandardRLProgram(
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          dataset=[f"q_{i}" for i in range(4)],
          max_steps=1,
          batch_size=4,
          algo_config=self.algo_config,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          max_staleness=0,
      )
      program.engine = self.mock_engine

      async def _fill_window_before_third_prompt(dataset, **kwargs):
        del kwargs
        yield 0, dataset[0]
        yield 1, dataset[1]
        # An in-flight weight sync holds back one batch, which fills the window
        # while two admitted prompts are still pending.
        program._inflight_sync = mock.create_autospec(
            asyncio.Task, instance=True
        )
        self.assertFalse(program.dispatch_window.can_admit)
        yield 2, dataset[2]

      with mock.patch.object(
          rl_program.dataset_utils,
          "iter_dataset_async",
          _fill_window_before_third_prompt,
      ):
        dispatch_task = asyncio.create_task(program.rollout_dispatch_stage())
        try:
          # The third prompt parks in `admit()`; the first two are sent first.
          wave = await asyncio.wait_for(wave_q.get(), timeout=1.0)
          self.assertEqual(wave, ["prompt_0", "prompt_1"])
          self.assertFalse(dispatch_task.done())
        finally:
          dispatch_task.cancel()
          await asyncio.gather(dispatch_task, return_exceptions=True)
          program._inflight_sync = None
          program.close()

    asyncio.run(_run())

  def test_rollout_dispatch_stage_flushes_at_batch_boundaries_and_eof(self):
    async def _run():
      dispatched_waves: list[list[str]] = []

      async def _mock_dispatch(prompts, **kwargs):
        del kwargs
        dispatched_waves.append([p["prompt_id"] for p in prompts])
        return ["req"] * len(prompts)

      self.mock_engine.dispatch_rollouts.side_effect = _mock_dispatch
      program = rl_program.StandardRLProgram(
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          dataset=[f"q_{i}" for i in range(10)],
          max_steps=3,
          batch_size=4,
          algo_config=self.algo_config,
          batch_config=self.batch_config,
          reward_fns=[lambda prompts, completions, **_: [1.0] * len(prompts)],
          max_staleness=2,
      )
      program.engine = self.mock_engine
      program.dispatch_window.restore_checkpoint_metadata(
          {"committed_prompt_ids": ["prompt_3"], "skipped_prompt_ids": []}
      )
      try:
        await program.rollout_dispatch_stage()
        self.assertEqual(
            dispatched_waves,
            [
                ["prompt_0", "prompt_1", "prompt_2"],
                ["prompt_4", "prompt_5", "prompt_6", "prompt_7"],
                ["prompt_8", "prompt_9"],
            ],
        )
      finally:
        program.close()

    asyncio.run(_run())

  def test_trainer_setup_builds_expected_setup_and_dummy_payload(
      self,
  ):
    class _MinimalProgram(rl_program.RLProgram):

      def run(self, engine, **kwargs):
        del engine, kwargs

    self.assertIsNone(_MinimalProgram().trainer_setup())

    batch_cfg = batch_assembly.BatchConfig(
        mini_batch_size=1,
        pad_id=0,
        eos_id=2,
        max_prompt_length=4,
        max_response_length=4,
    )
    assembler = batch_assembly.PaddedBatchAssembler(
        batch_size=2,
        max_prompt_length=4,
        max_response_length=4,
        pad_id=0,
        num_generations=2,
        mini_batch_size=1,
    )
    algo_cfg = algorithm_config.GRPOConfig(
        num_generations=2,
        beta=0.04,
        reward_mode="env",
        use_rollout_logps=True,
        sampler_is="token",
        routed_experts_encode_mode="uint10",
    )
    program = rl_program.StandardRLProgram(
        algo_config=algo_cfg,
        rollout_temperature=1.0,
        rollout_returns_routed_experts=True,
        use_routed_experts_relay=False,
        assembler=assembler,
        batch_config=batch_cfg,
        batch_size=2,
        precompile_trainer=True,
        sync_weights=False,
    )
    try:
      setup = program.trainer_setup()
      self.assertIsInstance(setup, rl_engine_interface.TrainerSetup)
      self.assertEqual(
          setup,
          rl_engine_interface.TrainerSetup(
              algo_config=algo_cfg,
              loss_fn=None,
              pad_id=0,
              eos_id=2,
              compile_dummy=None,
          ),
      )
      dummy = setup.compile_dummy
      self.assertIsNotNone(dummy)
      assert dummy is not None
      self.assertIsNotNone(dummy.old_per_token_logps)
      self.assertIsNotNone(dummy.ref_per_token_logps)
      self.assertIsNotNone(dummy.sampler_is_weights)
      self.assertTrue(dummy.sampler_agreement_applied)
      self.assertIsNotNone(dummy.routed_experts)
      self.assertEqual(dummy.routed_experts.shape, (2, 8, 0, 0))
      self.assertEqual(dummy.routed_experts.dtype, np.int16)
      self.assertEqual(
          dummy.metadata["routed_experts_encode_fn"].keywords["mode"],
          "uint10",
      )
    finally:
      program.close()

    algo_cfg_no_precompile = algorithm_config.GRPOConfig(
        num_generations=2,
        beta=0.04,
        reward_mode="env",
        use_rollout_logps=True,
        sampler_is="token",
        routed_experts_encode_mode="uint10",
    )
    program_no_precompile = rl_program.StandardRLProgram(
        algo_config=algo_cfg_no_precompile,
        rollout_temperature=1.0,
        rollout_returns_routed_experts=True,
        use_routed_experts_relay=False,
        assembler=assembler,
        batch_config=batch_cfg,
        batch_size=2,
        precompile_trainer=False,
        loss_fn="custom_loss",
        sync_weights=False,
    )
    try:
      setup_no_precompile = program_no_precompile.trainer_setup()
      self.assertIsInstance(
          setup_no_precompile, rl_engine_interface.TrainerSetup
      )
      self.assertEqual(
          setup_no_precompile,
          rl_engine_interface.TrainerSetup(
              algo_config=algo_cfg_no_precompile,
              loss_fn="custom_loss",
              pad_id=0,
              eos_id=2,
              compile_dummy=None,
          ),
      )
      self.assertIsNone(setup_no_precompile.compile_dummy)
    finally:
      program_no_precompile.close()

  def test_score_centering_requires_fused_update_and_sets_dummy_topk(self):
    def _make_sc_program(*, mini_batch_size: int, loss_fn: str | None = None):
      batch_cfg = batch_assembly.BatchConfig(
          mini_batch_size=mini_batch_size,
          pad_id=0,
          eos_id=2,
          max_prompt_length=4,
          max_response_length=4,
      )
      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=2,
          max_prompt_length=4,
          max_response_length=4,
          pad_id=0,
          num_generations=2,
          mini_batch_size=mini_batch_size,
      )
      algo_cfg = algorithm_config.GRPOConfig(
          num_generations=2,
          beta=0.0,
          reward_mode="env",
          score_centering=True,
          score_centering_top_k=16,
      )
      return rl_program.StandardRLProgram(
          algo_config=algo_cfg,
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          assembler=assembler,
          batch_config=batch_cfg,
          batch_size=2,
          precompile_trainer=True,
          loss_fn=loss_fn,
          sync_weights=False,
      )

    for bad_kwargs in (
        {"mini_batch_size": 1, "loss_fn": None},
        {"mini_batch_size": 2, "loss_fn": "ppo"},
    ):
      with self.subTest(bad_kwargs=bad_kwargs):
        with self.assertRaisesRegex(ValueError, "one on-policy update"):
          _make_sc_program(**bad_kwargs)

    program = _make_sc_program(mini_batch_size=2, loss_fn=None)
    try:
      dummy = program.trainer_setup().compile_dummy
      self.assertIsNotNone(dummy)
      assert dummy is not None
      self.assertIsNotNone(dummy.old_topk_token_ids)
      self.assertIsNotNone(dummy.old_topk_logps)
      assert dummy.old_topk_token_ids is not None
      assert dummy.old_topk_logps is not None
      self.assertEqual(dummy.old_topk_token_ids.shape[-1], 16)
      self.assertEqual(dummy.old_topk_logps.shape[-1], 16)
    finally:
      program.close()

  def test_startup_recovery_short_circuit_priority_and_partial_poison_pill(
      self,
  ):
    async def _run():
      store = in_memory_store.InMemoryTrajectoryStore()

      def _seed(
          pid: str,
          g: int,
          *,
          status: str,
          pv: int,
          prompt_idx: int,
          env_handle: dict[str, Any] | None = None,
      ) -> None:
        meta = trajectory_types.TunixTrajectoryMetadata(
            trajectory_id=f"traj_{pid}_g{g}",
            prompt_id=pid,
            group_index=g,
            agent=trajectory_lib.Agent(name="agent", version="1.0"),
            status=status,
            total_reward=1.0,
            step_min_policy_version=pv,
            step_max_policy_version=pv,
            env_handle=env_handle,
            extra={"prompt_idx": prompt_idx, "prompt": f"solve {pid}"},
        )
        store.add_step(
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message=f"solve {pid}",
                env_tokens=np.array([10, 11], dtype=np.int32),
            ),
            meta,
        )
        store.add_step(
            trajectory_types.TunixAgentStep(
                step_id=1,
                source=trajectory_lib.Source.AGENT,
                message="act",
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
                message="obs",
                reward=1.0,
                done=(status == "SUCCEEDED"),
            ),
            meta,
        )

      # p0 (idx=0) is below resume_skip_count=1 -> must be skipped.
      _seed("p0", 0, status="SUCCEEDED", pv=1, prompt_idx=0)
      _seed("p0", 1, status="SUCCEEDED", pv=1, prompt_idx=0)
      # p1 (idx=1): both generations SUCCEEDED -> Goal 1 0-worker short-circuit.
      _seed("p1", 0, status="SUCCEEDED", pv=1, prompt_idx=1)
      _seed("p1", 1, status="SUCCEEDED", pv=1, prompt_idx=1)
      # p2 (idx=2): g0 permanently dropped, g1 RUNNING with fresh env_handle ->
      # Goal 2 priority dispatch of ONLY g1 (g0 must NOT be re-dispatched!).
      _seed(
          "p2",
          1,
          status="RUNNING",
          pv=1,
          prompt_idx=2,
          env_handle={"claim_uid": "sb_p2", "lease_expires_at": 1e18},
      )

      dispatched_requests: list[datatypes.RolloutRequest] = []
      dispatched_waves: list[str] = []
      dispatch_order: list[str] = []
      poll_q: asyncio.Queue[list[datatypes.TrajectoryItem]] = asyncio.Queue()
      saved_ckpts: list[dict[str, Any]] = []

      engine = mock.AsyncMock(spec=rl_engine_interface.AbstractRLEngine)
      engine.run_id = "default"
      engine.configure_worker = mock.MagicMock()
      engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)
      engine.restored_checkpoint_metadata = {
          "policy_version": 1,
          "resume_skip_count": 1,
          "committed_prompt_ids": [],
          "skipped_prompt_ids": [],
          "committed_traj_ids": [],
          "permanently_dropped_traj_ids": ["traj_p2_g0"],
      }

      async def _dispatch_reqs(reqs: Sequence[datatypes.RolloutRequest]):
        dispatched_requests.extend(reqs)
        dispatch_order.extend(r.traj_id for r in reqs)
        for req in reqs:
          await poll_q.put([
              datatypes.TrajectoryItem(
                  prompt_id=req.prompt_id,
                  group_index=req.group_index,
                  start_step=req.target_policy_version,
                  traj={
                      "conversation_text": [
                          {"role": "user", "content": f"solve {req.prompt_id}"},
                          {"role": "assistant", "content": "act"},
                      ],
                      "prompt_tokens": np.array([10, 11], dtype=np.int32),
                      "conversation_tokens": np.array([20, 21], dtype=np.int32),
                      "conversation_masks": np.array([1, 1], dtype=np.float32),
                      "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                      "policy_versions": [req.target_policy_version],
                      "trajectory_reward": 1.0,
                      "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  },
                  metadata={
                      **dict(req.metadata),
                      "prompt_id": req.prompt_id,
                      "group_index": req.group_index,
                  },
              )
          ])
        return [r.request_id for r in reqs]

      async def _dispatch_rollouts(prompts, **kwargs):
        del kwargs
        for p in prompts:
          pid = str(p["prompt_id"])
          dispatched_waves.append(pid)
          dispatch_order.append(pid)
        return []

      async def _poll():
        try:
          return await asyncio.wait_for(poll_q.get(), timeout=0.05)
        except asyncio.TimeoutError:
          return []

      async def _save_ckpt(**kwargs):
        saved_ckpts.append(dict(kwargs["metadata"]))

      engine.dispatch_rollout_requests = mock.AsyncMock(
          side_effect=_dispatch_reqs
      )
      engine.dispatch_rollouts = mock.AsyncMock(side_effect=_dispatch_rollouts)
      engine.poll_rollouts = mock.AsyncMock(side_effect=_poll)
      engine.train_step = mock.AsyncMock(
          return_value={"loss": 0.1, "train_step": 2}
      )
      engine.save_checkpoint = mock.AsyncMock(side_effect=_save_ckpt)

      dataset = [
          {
              "prompt": f"solve p{i}",
              "prompt_id": f"p{i}",
              "max_turns": 7 if i == 2 else None,
              "task_name": "swe" if i == 2 else "",
              "metadata": {"env_config": {"repo": "tunix"}} if i == 2 else {},
          }
          for i in range(4)
      ]
      prog = rl_program.StandardRLProgram(
          dataset=dataset,
          max_steps=2,
          algo_config=algorithm_config.GRPOConfig(
              num_generations=2,
              beta=0.0,
              reward_mode="env",
              use_rollout_logps=True,
          ),
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=2,
              pad_id=0,
              eos_id=2,
              max_prompt_length=8,
              max_response_length=8,
          ),
          batch_size=2,
          max_staleness=0,
          sync_weights=False,
          precompile_trainer=False,
          trajectory_store=store,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      )
      try:
        await asyncio.wait_for(prog.run_async(engine), timeout=10.0)
      finally:
        prog.close()

      # ONLY traj_p2_g1 was dispatched (resume=True) and fired FIRST; p0 was
      # skipped by watermark, p1 was 0-worker short-circuited, and traj_p2_g0
      # was NOT re-dispatched!
      self.assertEqual(
          [(r.traj_id, r.resume) for r in dispatched_requests],
          [("traj_p2_g1", True)],
      )
      self.assertEqual(dispatched_requests[0].max_turns, 7)
      self.assertEqual(dispatched_requests[0].metadata["task_name"], "swe")
      self.assertEqual(
          dispatched_requests[0].metadata["env_config"]["repo"], "tunix"
      )
      self.assertEqual(dispatch_order[0], "traj_p2_g1")
      for handled_pid in ("p0", "p1", "p2"):
        self.assertNotIn(handled_pid, dispatched_waves)
      self.assertLen(saved_ckpts, 1)
      # On-policy (max_staleness=0) checkpoint persisted watermark=3 and pruned
      # active-window traj_id sets to empty!
      self.assertEqual(saved_ckpts[0]["resume_skip_count"], 3)
      self.assertEqual(saved_ckpts[0]["committed_traj_ids"], [])
      self.assertEqual(saved_ckpts[0]["permanently_dropped_traj_ids"], [])

    asyncio.run(_run())

  def test_startup_recovery_phase1_flushes_deferred_siblings_when_window_full(
      self,
  ):
    async def _run():
      store = in_memory_store.InMemoryTrajectoryStore()
      # Two priority prompts (p0, p1) each with g0 COMPLETED and g1 RUNNING
      # (fresh env_handle), while window capacity is only 1 (batch_size=1,
      # max_staleness=0). Without flushing Phase 2 before p1's admit(), p0
      # can never complete and admit(p1) deadlocks forever.
      for idx, pid in enumerate(("p0", "p1")):
        meta_done = trajectory_types.TunixTrajectoryMetadata(
            trajectory_id=f"traj_{pid}_g0",
            prompt_id=pid,
            group_index=0,
            agent=trajectory_lib.Agent(name="a", version="1"),
            status="SUCCEEDED",
            total_reward=1.0,
            step_min_policy_version=1,
            step_max_policy_version=1,
            extra={"prompt_idx": idx},
        )
        store.add_step(
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message=f"solve {pid}",
                env_tokens=np.array([10, 11], dtype=np.int32),
            ),
            meta_done,
        )
        store.add_step(
            trajectory_types.TunixAgentStep(
                step_id=1,
                source=trajectory_lib.Source.AGENT,
                message="act",
                assistant_tokens=np.array([20, 21], dtype=np.int32),
                assistant_masks=np.array([1, 1], dtype=np.int32),
                logprobs=np.array([-0.1, -0.2], dtype=np.float32),
                policy_version=1,
            ),
            meta_done,
        )
        store.add_step(
            trajectory_types.TunixEnvStep(
                step_id=2,
                source=trajectory_lib.Source.SYSTEM,
                message="done",
                reward=1.0,
                done=True,
            ),
            meta_done,
        )
        meta_run = trajectory_types.TunixTrajectoryMetadata(
            trajectory_id=f"traj_{pid}_g1",
            prompt_id=pid,
            group_index=1,
            agent=trajectory_lib.Agent(name="a", version="1"),
            status="RUNNING",
            step_min_policy_version=1,
            step_max_policy_version=1,
            env_handle={"claim_uid": f"sb_{pid}", "lease_expires_at": 1e18},
            extra={"prompt_idx": idx},
        )
        store.add_step(
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message=f"solve {pid}",
                env_tokens=np.array([10, 11], dtype=np.int32),
            ),
            meta_run,
        )

      poll_q: asyncio.Queue[list[datatypes.TrajectoryItem]] = asyncio.Queue()
      engine = mock.AsyncMock(spec=rl_engine_interface.AbstractRLEngine)
      engine.run_id = "default"
      engine.configure_worker = mock.MagicMock()
      engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)
      engine.restored_checkpoint_metadata = {
          "policy_version": 1,
          "resume_skip_count": 0,
          "committed_prompt_ids": [],
          "skipped_prompt_ids": [],
          "committed_traj_ids": [],
          "permanently_dropped_traj_ids": [],
      }

      async def _dispatch_reqs(reqs: Sequence[datatypes.RolloutRequest]):
        for req in reqs:
          await poll_q.put([
              datatypes.TrajectoryItem(
                  prompt_id=req.prompt_id,
                  group_index=req.group_index,
                  start_step=req.target_policy_version,
                  traj={
                      "conversation_text": [
                          {"role": "user", "content": f"solve {req.prompt_id}"},
                          {"role": "assistant", "content": "act"},
                      ],
                      "prompt_tokens": np.array([10, 11], dtype=np.int32),
                      "conversation_tokens": np.array([20, 21], dtype=np.int32),
                      "conversation_masks": np.array([1, 1], dtype=np.float32),
                      "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                      "policy_versions": [req.target_policy_version],
                      "trajectory_reward": 1.0,
                      "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  },
                  metadata={
                      **dict(req.metadata),
                      "prompt_id": req.prompt_id,
                      "group_index": req.group_index,
                  },
              )
          ])
        return [r.request_id for r in reqs]

      async def _poll():
        try:
          return await asyncio.wait_for(poll_q.get(), timeout=0.05)
        except asyncio.TimeoutError:
          return []

      engine.dispatch_rollout_requests = mock.AsyncMock(
          side_effect=_dispatch_reqs
      )
      engine.dispatch_rollouts = mock.AsyncMock(return_value=[])
      engine.poll_rollouts = mock.AsyncMock(side_effect=_poll)
      engine.train_step = mock.AsyncMock(
          return_value={"loss": 0.1, "train_step": 2}
      )
      engine.save_checkpoint = mock.AsyncMock(return_value=None)

      prog = rl_program.StandardRLProgram(
          dataset=[
              {"prompt": "solve p0", "prompt_id": "p0"},
              {"prompt": "solve p1", "prompt_id": "p1"},
          ],
          max_steps=3,
          algo_config=algorithm_config.GRPOConfig(
              num_generations=2,
              beta=0.0,
              reward_mode="env",
              use_rollout_logps=True,
          ),
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=1,
              pad_id=0,
              eos_id=2,
              max_prompt_length=8,
              max_response_length=8,
          ),
          batch_size=1,
          max_staleness=0,
          sync_weights=False,
          precompile_trainer=False,
          trajectory_store=store,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      )
      try:
        await asyncio.wait_for(prog.run_async(engine), timeout=10.0)
      finally:
        prog.close()
      self.assertEqual(prog._step, 3)
      self.assertGreaterEqual(engine.train_step.await_count, 2)

    asyncio.run(_run())

  def test_startup_recovery_records_timeout_tombstone_and_runs_prompt_arrival(
      self,
  ):
    async def _run():
      store = in_memory_store.InMemoryTrajectoryStore()
      # Step 0 (Batch 0: p0, p1) already drained (resume_skip_count=2).
      # Batch 1: p2 (idx=2, batch_idx=1) has g0 SUCCEEDED and g1 TIMEOUT
      # (recorded as permanently dropped tombstone with status=TIMEOUT, zero
      # dispatch); p3 (idx=3, batch_idx=1) is unwritten (buffered) and must
      # dispatch in Batch 1 order so PROMPT_ARRIVAL commits step 1 -> step 2.
      meta_ok = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p2_g0",
          prompt_id="p2",
          group_index=0,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="SUCCEEDED",
          total_reward=1.0,
          step_min_policy_version=1,
          step_max_policy_version=1,
          extra={"prompt_idx": 2},
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p2",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixAgentStep(
              step_id=1,
              source=trajectory_lib.Source.AGENT,
              message="act",
              assistant_tokens=np.array([20, 21], dtype=np.int32),
              assistant_masks=np.array([1, 1], dtype=np.int32),
              logprobs=np.array([-0.1, -0.2], dtype=np.float32),
              policy_version=1,
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=2,
              source=trajectory_lib.Source.SYSTEM,
              message="done",
              reward=1.0,
              done=True,
          ),
          meta_ok,
      )
      meta_to = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p2_g1",
          prompt_id="p2",
          group_index=1,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="TIMEOUT",
          step_min_policy_version=1,
          step_max_policy_version=1,
          extra={"prompt_idx": 2},
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p2",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_to,
      )

      observed_dropped_during_run: set[str] = set()
      poll_q: asyncio.Queue[list[datatypes.TrajectoryItem]] = asyncio.Queue()
      engine = mock.AsyncMock(spec=rl_engine_interface.AbstractRLEngine)
      engine.run_id = "default"
      engine.configure_worker = mock.MagicMock()
      engine.resume_from_checkpoint = mock.AsyncMock(return_value=1)
      engine.restored_checkpoint_metadata = {
          "policy_version": 1,
          "resume_skip_count": 2,
          "committed_prompt_ids": [],
          "skipped_prompt_ids": [],
          "committed_traj_ids": [],
          "permanently_dropped_traj_ids": [],
      }

      async def _dispatch_rollouts(prompts, **kwargs):
        pv = kwargs["policy_version"]
        observed_dropped_during_run.update(
            prog.dispatch_window.permanently_dropped_traj_ids
        )
        for p in prompts:
          pid = str(p["prompt_id"])
          await poll_q.put([
              datatypes.TrajectoryItem(
                  prompt_id=pid,
                  group_index=g,
                  start_step=pv,
                  traj={
                      "conversation_text": [
                          {"role": "user", "content": f"solve {pid}"},
                          {"role": "assistant", "content": "act"},
                      ],
                      "prompt_tokens": np.array([10, 11], dtype=np.int32),
                      "conversation_tokens": np.array([20, 21], dtype=np.int32),
                      "conversation_masks": np.array([1, 1], dtype=np.float32),
                      "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                      "policy_versions": [pv],
                      "trajectory_reward": 1.0,
                      "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  },
                  metadata={
                      **dict(p["metadata"]),
                      "prompt_id": pid,
                      "group_index": g,
                  },
              )
              for g in range(2)
          ])
        return []

      async def _poll():
        try:
          return await asyncio.wait_for(poll_q.get(), timeout=0.05)
        except asyncio.TimeoutError:
          return []

      engine.dispatch_rollout_requests = mock.AsyncMock(return_value=[])
      engine.dispatch_rollouts = mock.AsyncMock(side_effect=_dispatch_rollouts)
      engine.poll_rollouts = mock.AsyncMock(side_effect=_poll)
      engine.train_step = mock.AsyncMock(
          return_value={"loss": 0.1, "train_step": 2}
      )
      engine.save_checkpoint = mock.AsyncMock(return_value=None)

      prog = rl_program.StandardRLProgram(
          dataset=[
              {"prompt": f"solve p{i}", "prompt_id": f"p{i}"} for i in range(4)
          ],
          max_steps=2,
          algo_config=algorithm_config.GRPOConfig(
              num_generations=2,
              beta=0.0,
              reward_mode="env",
              use_rollout_logps=True,
          ),
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=2,
              pad_id=0,
              eos_id=2,
              max_prompt_length=8,
              max_response_length=8,
          ),
          batch_size=2,
          max_staleness=0,
          sync_weights=False,
          precompile_trainer=False,
          trajectory_store=store,
          group_order=rl_program.GroupOrder.PROMPT_ARRIVAL,
      )
      try:
        await asyncio.wait_for(prog.run_async(engine), timeout=10.0)
      finally:
        prog.close()

      # p2's TIMEOUT tombstone was recorded in permanently_dropped_traj_ids
      # before step commit, p2 required 0 RolloutWorker dispatches, and p3
      # completed Batch 1 in PROMPT_ARRIVAL order.
      self.assertIn("traj_p2_g1", observed_dropped_during_run)
      engine.dispatch_rollout_requests.assert_not_awaited()
      self.assertEqual(prog._step, 2)

    asyncio.run(_run())

  def test_startup_recovery_late_unindexed_prompt_arrival_recovers_in_main_loop(
      self,
  ):
    async def _run():
      store = in_memory_store.InMemoryTrajectoryStore()
      # p5 has NO prompt_idx in store metadata and sits past max_scan (4),
      # with g0 SUCCEEDED and g1 RUNNING. Under PROMPT_ARRIVAL it must not fall
      # through to _dispatch_wave (fresh resume=False); instead the main loop
      # must rehydrate g0 and dispatch only g1 via dispatch_rollout_requests
      # with resume=True and batch_idx=2 coordinates.
      meta_ok = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p5_g0",
          prompt_id="p5",
          group_index=0,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="SUCCEEDED",
          total_reward=1.0,
          step_min_policy_version=0,
          step_max_policy_version=0,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p5",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixAgentStep(
              step_id=1,
              source=trajectory_lib.Source.AGENT,
              message="act",
              assistant_tokens=np.array([20, 21], dtype=np.int32),
              assistant_masks=np.array([1, 1], dtype=np.int32),
              logprobs=np.array([-0.1, -0.2], dtype=np.float32),
              policy_version=0,
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=2,
              source=trajectory_lib.Source.SYSTEM,
              message="done",
              reward=1.0,
              done=True,
          ),
          meta_ok,
      )
      meta_inc = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p5_g1",
          prompt_id="p5",
          group_index=1,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="RUNNING",
          step_min_policy_version=0,
          step_max_policy_version=0,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p5",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_inc,
      )

      poll_q: asyncio.Queue[list[datatypes.TrajectoryItem]] = asyncio.Queue()
      wave_pids: list[str] = []
      recovered_reqs: list[datatypes.RolloutRequest] = []
      engine = mock.AsyncMock(spec=rl_engine_interface.AbstractRLEngine)
      engine.run_id = "default"
      engine.configure_worker = mock.MagicMock()
      engine.resume_from_checkpoint = mock.AsyncMock(return_value=0)
      engine.restored_checkpoint_metadata = None

      def _make_item(pid: str, g: int, meta: dict[str, object]):
        return datatypes.TrajectoryItem(
            prompt_id=pid,
            group_index=g,
            start_step=0,
            traj={
                "conversation_text": [
                    {"role": "user", "content": f"solve {pid}"},
                    {"role": "assistant", "content": "act"},
                ],
                "prompt_tokens": np.array([10, 11], dtype=np.int32),
                "conversation_tokens": np.array([20, 21], dtype=np.int32),
                "conversation_masks": np.array([1, 1], dtype=np.float32),
                "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                "policy_versions": [0],
                "trajectory_reward": 1.0,
                "status": datatypes.TrajectoryStatus.SUCCEEDED,
            },
            metadata={**meta, "prompt_id": pid, "group_index": g},
        )

      async def _dispatch_rollouts(prompts, **kwargs):
        del kwargs
        for p in prompts:
          pid = str(p["prompt_id"])
          wave_pids.append(pid)
          await poll_q.put(
              [_make_item(pid, g, dict(p["metadata"])) for g in range(2)]
          )
        return []

      async def _dispatch_reqs(reqs):
        recovered_reqs.extend(reqs)
        await poll_q.put([
            _make_item(r.prompt_id, r.group_index, dict(r.metadata or {}))
            for r in reqs
        ])
        return [r.request_id for r in reqs]

      async def _poll():
        try:
          return await asyncio.wait_for(poll_q.get(), timeout=0.05)
        except asyncio.TimeoutError:
          return []

      engine.dispatch_rollout_requests = mock.AsyncMock(
          side_effect=_dispatch_reqs
      )
      engine.dispatch_rollouts = mock.AsyncMock(side_effect=_dispatch_rollouts)
      engine.poll_rollouts = mock.AsyncMock(side_effect=_poll)
      engine.train_step = mock.AsyncMock(return_value={"loss": 0.1})
      engine.save_checkpoint = mock.AsyncMock(return_value=None)

      prog = rl_program.StandardRLProgram(
          dataset=[
              {"prompt": f"solve p{i}", "prompt_id": f"p{i}"} for i in range(6)
          ],
          max_steps=3,
          algo_config=algorithm_config.GRPOConfig(
              num_generations=2,
              beta=0.0,
              reward_mode="env",
              use_rollout_logps=True,
          ),
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=2,
              pad_id=0,
              eos_id=2,
              max_prompt_length=8,
              max_response_length=8,
          ),
          batch_size=2,
          max_staleness=0,
          sync_weights=False,
          precompile_trainer=False,
          trajectory_store=store,
          group_order=rl_program.GroupOrder.PROMPT_ARRIVAL,
      )
      try:
        await asyncio.wait_for(prog.run_async(engine), timeout=10.0)
      finally:
        prog.close()

      self.assertNotIn("p5", wave_pids)
      self.assertLen(recovered_reqs, 1)
      self.assertEqual(recovered_reqs[0].prompt_id, "p5")
      self.assertEqual(recovered_reqs[0].group_index, 1)
      self.assertTrue(recovered_reqs[0].resume)
      self.assertEqual((recovered_reqs[0].metadata or {}).get("batch_idx"), 2)
      self.assertEqual(prog._step, 3)

    asyncio.run(_run())

  def test_startup_recovery_unindexed_prompt_with_on_prompt_finished_defers(
      self,
  ):
    async def _run():
      store = in_memory_store.InMemoryTrajectoryStore()
      # Under TRAJECTORY_COMPLETION with on_prompt_finished configured, an
      # unindexed recovered prompt (p5, outside max_scan=4) must defer to the
      # main loop so it receives int prompt_idx=5 instead of crashing
      # _notify_group_prompt_finished with ValueError.
      meta_ok = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p5_g0",
          prompt_id="p5",
          group_index=0,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="SUCCEEDED",
          total_reward=1.0,
          step_min_policy_version=0,
          step_max_policy_version=0,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p5",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixAgentStep(
              step_id=1,
              source=trajectory_lib.Source.AGENT,
              message="act",
              assistant_tokens=np.array([20, 21], dtype=np.int32),
              assistant_masks=np.array([1, 1], dtype=np.int32),
              logprobs=np.array([-0.1, -0.2], dtype=np.float32),
              policy_version=0,
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=2,
              source=trajectory_lib.Source.SYSTEM,
              message="done",
              reward=1.0,
              done=True,
          ),
          meta_ok,
      )
      meta_inc = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p5_g1",
          prompt_id="p5",
          group_index=1,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="RUNNING",
          step_min_policy_version=0,
          step_max_policy_version=0,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p5",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_inc,
      )

      poll_q: asyncio.Queue[list[datatypes.TrajectoryItem]] = asyncio.Queue()
      wave_pids: list[str] = []
      recovered_reqs: list[datatypes.RolloutRequest] = []
      finished_indices: list[int] = []
      engine = mock.AsyncMock(spec=rl_engine_interface.AbstractRLEngine)
      engine.run_id = "default"
      engine.configure_worker = mock.MagicMock()
      engine.resume_from_checkpoint = mock.AsyncMock(return_value=0)
      engine.restored_checkpoint_metadata = None

      def _make_item(pid: str, g: int, meta: dict[str, object]):
        return datatypes.TrajectoryItem(
            prompt_id=pid,
            group_index=g,
            start_step=0,
            traj={
                "conversation_text": [
                    {"role": "user", "content": f"solve {pid}"},
                    {"role": "assistant", "content": "act"},
                ],
                "prompt_tokens": np.array([10, 11], dtype=np.int32),
                "conversation_tokens": np.array([20, 21], dtype=np.int32),
                "conversation_masks": np.array([1, 1], dtype=np.float32),
                "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                "policy_versions": [0],
                "trajectory_reward": 1.0,
                "status": datatypes.TrajectoryStatus.SUCCEEDED,
            },
            metadata={**meta, "prompt_id": pid, "group_index": g},
        )

      async def _dispatch_rollouts(prompts, **kwargs):
        del kwargs
        for p in prompts:
          pid = str(p["prompt_id"])
          wave_pids.append(pid)
          await poll_q.put(
              [_make_item(pid, g, dict(p["metadata"])) for g in range(2)]
          )
        return []

      async def _dispatch_reqs(reqs):
        recovered_reqs.extend(reqs)
        await poll_q.put([
            _make_item(r.prompt_id, r.group_index, dict(r.metadata or {}))
            for r in reqs
        ])
        return [r.request_id for r in reqs]

      async def _poll():
        try:
          return await asyncio.wait_for(poll_q.get(), timeout=0.05)
        except asyncio.TimeoutError:
          return []

      engine.dispatch_rollout_requests = mock.AsyncMock(
          side_effect=_dispatch_reqs
      )
      engine.dispatch_rollouts = mock.AsyncMock(side_effect=_dispatch_rollouts)
      engine.poll_rollouts = mock.AsyncMock(side_effect=_poll)
      engine.train_step = mock.AsyncMock(return_value={"loss": 0.1})
      engine.save_checkpoint = mock.AsyncMock(return_value=None)

      prog = rl_program.StandardRLProgram(
          dataset=[
              {"prompt": f"solve p{i}", "prompt_id": f"p{i}"} for i in range(6)
          ],
          max_steps=3,
          algo_config=algorithm_config.GRPOConfig(
              num_generations=2,
              beta=0.0,
              reward_mode="env",
              use_rollout_logps=True,
          ),
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=2,
              pad_id=0,
              eos_id=2,
              max_prompt_length=8,
              max_response_length=8,
          ),
          batch_size=2,
          max_staleness=0,
          sync_weights=False,
          precompile_trainer=False,
          trajectory_store=store,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
          on_prompt_finished=finished_indices.append,
      )
      try:
        await asyncio.wait_for(prog.run_async(engine), timeout=10.0)
      finally:
        prog.close()

      self.assertNotIn("p5", wave_pids)
      self.assertLen(recovered_reqs, 1)
      self.assertEqual(recovered_reqs[0].prompt_id, "p5")
      self.assertEqual(recovered_reqs[0].group_index, 1)
      self.assertTrue(recovered_reqs[0].resume)
      self.assertEqual((recovered_reqs[0].metadata or {}).get("prompt_idx"), 5)
      self.assertEqual(sorted(finished_indices), [0, 1, 2, 3, 4, 5])
      self.assertEqual(prog._step, 3)

    asyncio.run(_run())

  def test_startup_recovery_late_prompt_rerolls_stale_sibling_after_weight_sync(
      self,
  ):
    async def _run():
      store = in_memory_store.InMemoryTrajectoryStore()
      # p5 (unindexed, outside max_scan=4) has g0 SUCCEEDED at pv=0 and g1
      # RUNNING at pv=0. With sync_weights=True and max_staleness=0, by the
      # time Batch 2 (p4, p5) is reached trainer_policy_version has advanced to
      # 2, so stale g0 must be re-dispatched instead of rehydrated at pv=0.
      meta_ok = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p5_g0",
          prompt_id="p5",
          group_index=0,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="SUCCEEDED",
          total_reward=1.0,
          step_min_policy_version=0,
          step_max_policy_version=0,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p5",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixAgentStep(
              step_id=1,
              source=trajectory_lib.Source.AGENT,
              message="act",
              assistant_tokens=np.array([20, 21], dtype=np.int32),
              assistant_masks=np.array([1, 1], dtype=np.int32),
              logprobs=np.array([-0.1, -0.2], dtype=np.float32),
              policy_version=0,
          ),
          meta_ok,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=2,
              source=trajectory_lib.Source.SYSTEM,
              message="done",
              reward=1.0,
              done=True,
          ),
          meta_ok,
      )
      meta_inc = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id="traj_p5_g1",
          prompt_id="p5",
          group_index=1,
          agent=trajectory_lib.Agent(name="a", version="1"),
          status="RUNNING",
          step_min_policy_version=0,
          step_max_policy_version=0,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="solve p5",
              env_tokens=np.array([10, 11], dtype=np.int32),
          ),
          meta_inc,
      )

      poll_q: asyncio.Queue[list[datatypes.TrajectoryItem]] = asyncio.Queue()
      recovered_reqs: list[datatypes.RolloutRequest] = []
      engine = mock.AsyncMock(spec=rl_engine_interface.AbstractRLEngine)
      engine.run_id = "default"
      engine.configure_worker = mock.MagicMock()
      engine.resume_from_checkpoint = mock.AsyncMock(return_value=0)
      engine.restored_checkpoint_metadata = None
      engine.sync_weights = mock.AsyncMock(return_value=None)
      engine.prepare_rollout_policy = mock.AsyncMock(return_value=None)

      def _make_item(pid: str, g: int, pv: int, meta: dict[str, object]):
        return datatypes.TrajectoryItem(
            prompt_id=pid,
            group_index=g,
            start_step=pv,
            traj={
                "conversation_text": [
                    {"role": "user", "content": f"solve {pid}"},
                    {"role": "assistant", "content": "act"},
                ],
                "prompt_tokens": np.array([10, 11], dtype=np.int32),
                "conversation_tokens": np.array([20, 21], dtype=np.int32),
                "conversation_masks": np.array([1, 1], dtype=np.float32),
                "old_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
                "policy_versions": [pv],
                "trajectory_reward": 1.0,
                "status": datatypes.TrajectoryStatus.SUCCEEDED,
            },
            metadata={**meta, "prompt_id": pid, "group_index": g},
        )

      async def _dispatch_rollouts(prompts, **kwargs):
        pv = kwargs["policy_version"]
        for p in prompts:
          pid = str(p["prompt_id"])
          await poll_q.put(
              [_make_item(pid, g, pv, dict(p["metadata"])) for g in range(2)]
          )
        return []

      async def _dispatch_reqs(reqs):
        recovered_reqs.extend(reqs)
        await poll_q.put([
            _make_item(
                r.prompt_id,
                r.group_index,
                r.target_policy_version,
                dict(r.metadata or {}),
            )
            for r in reqs
        ])
        return [r.request_id for r in reqs]

      async def _poll():
        try:
          return await asyncio.wait_for(poll_q.get(), timeout=0.05)
        except asyncio.TimeoutError:
          return []

      engine.dispatch_rollout_requests = mock.AsyncMock(
          side_effect=_dispatch_reqs
      )
      engine.dispatch_rollouts = mock.AsyncMock(side_effect=_dispatch_rollouts)
      engine.poll_rollouts = mock.AsyncMock(side_effect=_poll)
      engine.train_step = mock.AsyncMock(return_value={"loss": 0.1})
      engine.save_checkpoint = mock.AsyncMock(return_value=None)

      prog = rl_program.StandardRLProgram(
          dataset=[
              {"prompt": f"solve p{i}", "prompt_id": f"p{i}"} for i in range(6)
          ],
          max_steps=3,
          algo_config=algorithm_config.GRPOConfig(
              num_generations=2,
              beta=0.0,
              reward_mode="env",
              use_rollout_logps=True,
          ),
          rollout_temperature=1.0,
          rollout_returns_routed_experts=False,
          batch_config=batch_assembly.BatchConfig(
              mini_batch_size=2,
              pad_id=0,
              eos_id=2,
              max_prompt_length=8,
              max_response_length=8,
          ),
          batch_size=2,
          max_staleness=0,
          sync_weights=True,
          precompile_trainer=False,
          trajectory_store=store,
          group_order=rl_program.GroupOrder.PROMPT_ARRIVAL,
      )
      try:
        await asyncio.wait_for(prog.run_async(engine), timeout=10.0)
      finally:
        prog.close()

      # Both g0 (stale pv=0) and g1 were dispatched at live policy version 2.
      self.assertEqual(sorted(r.group_index for r in recovered_reqs), [0, 1])
      self.assertTrue(all(r.target_policy_version == 2 for r in recovered_reqs))
      self.assertEqual(prog._step, 3)

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
