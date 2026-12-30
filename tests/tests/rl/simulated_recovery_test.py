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

"""Deterministic <30s CPU-simulated FaultGate + Parity recovery test suite."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent import futures
import dataclasses
import random
import threading
import time
from typing import Any
from unittest import mock

from absl.testing import absltest
import numpy as np
from tunix.rl.agentic.environments import base_environment
from tunix.rl.common import datatypes
from tunix.rl.common import dispatch_window
from tunix.rl.infra.orchestrator import distributed_rl_engine
from tunix.rl.infra.worker import remote_execution
from tunix.rl.rollout import attempt_recovery
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import trajectory_collect_engine
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fake_sandbox_runtime
from tunix.tests.rl import fault_injection
from tunix.tests.rl import simulated_recovery_cluster as sim_cluster
from tunix.tests.rl import test_utils
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


def _make_tunix_meta(
    traj_id: str,
    attempt: int = 1,
    status: str = "RUNNING",
    extra: dict[str, Any] | None = None,
    total_reward: float | None = None,
    final_reward: float | None = None,
    env_handle: dict[str, Any] | None = None,
    prompt_id: str | None = None,
    group_index: int = 0,
) -> trajectory_types.TunixTrajectoryMetadata:
  return trajectory_types.TunixTrajectoryMetadata(
      trajectory_id=traj_id,
      attempt=attempt,
      prompt_id=prompt_id,
      group_index=group_index,
      agent=trajectory_lib.Agent(name="sim_agent", version="1.0"),
      status=status,
      total_reward=total_reward,
      final_reward=final_reward,
      env_handle=env_handle,
      extra=extra,
  )


def _make_step(
    step_id: int,
    msg: str,
    *,
    policy_version: int = 1,
    reward: float = 1.0,
    done: bool = False,
    include_arrays: bool = True,
    extra: dict[str, Any] | None = None,
) -> trajectory_lib.Step:
  if step_id == 0:
    return trajectory_types.TunixEnvStep(
        step_id=0,
        source=trajectory_lib.Source.USER,
        message=msg,
        env_tokens=np.array([10, 11], dtype=np.int32)
        if include_arrays
        else None,
        extra=extra,
    )
  if step_id % 2 == 1:
    return trajectory_types.TunixAgentStep(
        step_id=step_id,
        source=trajectory_lib.Source.AGENT,
        message=msg,
        assistant_tokens=(
            np.array([20, 21], dtype=np.int32) if include_arrays else None
        ),
        assistant_masks=(
            np.array([1, 1], dtype=np.int32) if include_arrays else None
        ),
        logprobs=(
            np.array([-0.1, -0.2], dtype=np.float32) if include_arrays else None
        ),
        policy_version=policy_version,
        extra=extra,
    )
  return trajectory_types.TunixEnvStep(
      step_id=step_id,
      source=trajectory_lib.Source.SYSTEM,
      message=msg,
      reward=reward,
      done=done,
      env_tokens=(
          None
          if done or not include_arrays
          else np.array([30, 31], dtype=np.int32)
      ),
      env_masks=(
          None
          if done or not include_arrays
          else np.array([0, 0], dtype=np.int32)
      ),
      extra=extra,
  )


def _seed_steps(
    store: sim_cluster.TrackingTrajectoryStore,
    traj_id: str,
    attempt: int,
    count: int,
    *,
    prefix: str = "a1",
    status: str = "RUNNING",
    policy_version: int = 2,
    extra: dict[str, Any] | None = None,
    prompt_id: str | None = None,
    group_index: int = 0,
) -> None:
  meta = _make_tunix_meta(
      traj_id,
      attempt=attempt,
      status=status,
      extra=extra,
      prompt_id=prompt_id,
      group_index=group_index,
  )
  for sid in range(count):
    store.add_step(
        _make_step(
            sid,
            f"{prefix}_s{sid}",
            policy_version=policy_version,
            done=(status == "SUCCEEDED" and sid == count - 1),
        ),
        meta,
    )


class SimulatedRecoveryFaultGateTest(absltest.TestCase):
  """11 deterministic FaultGate race cases + chaos endurance + E2E + Gates 1-4."""

  def test_case01_unflushed_retry_hard_crash_and_concurrent_fresh_boots(self):
    # (a) Concurrent fresh boots on empty store get disjoint orch_epochs (0, 1).
    empty_store = sim_cluster.TrackingTrajectoryStore()
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
      epochs = sorted(
          pool.map(
              lambda _: empty_store.allocate_orch_epoch("run_empty"), range(2)
          )
      )
    self.assertEqual(epochs, [0, 1])

    # (b) Legacy store (existing attempt=1, no epoch) allocates 1 then 2.
    legacy_store = sim_cluster.TrackingTrajectoryStore()
    _seed_steps(legacy_store, "traj_p0_g0", attempt=1, count=3, prefix="leg")
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
      leg_epochs = sorted(
          pool.map(
              lambda _: legacy_store.allocate_orch_epoch("run_leg"), range(2)
          )
      )
    self.assertEqual(leg_epochs, [1, 2])

    # (c) Hold zombie attempt=2 on FaultGate, hard-restart orchestrator on real
    # gRPC cluster -> new orchestrator runs 1_000_001; release zombie attempt=2.
    store = sim_cluster.TrackingTrajectoryStore()
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        trajectory_store=store,
        run_id="run_c1",
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=2, poll_retry_budget_s=1.0
        ),
    ) as harness:
      # Initial orchestrator boots at epoch 0.
      orch0 = harness.orchestrator
      orch0.bring_up_workers()
      eng0 = orch0.engine
      assert eng0 is not None
      self.assertEqual(eng0.orch_epoch, 0)

      traj_id = "traj_prompt_0_g0"
      _seed_steps(store, traj_id, attempt=1, count=3, prefix="a1")

      # Hold zombie attempt=2 in background thread on step_gate.
      zombie_gate = fault_injection.FaultGate()
      store.step_gates[(traj_id, 2)] = zombie_gate

      def _zombie_write():
        meta2 = _make_tunix_meta(traj_id, attempt=2, status="SUCCEEDED")
        store.add_step(_make_step(0, "z2_s0"), meta2)
        store.add_step(_make_step(1, "z2_s1"), meta2)
        store.add_step(_make_step(2, "z2_s2", done=True), meta2)
        store.update_metadata(meta2)

      with futures.ThreadPoolExecutor(max_workers=1) as pool:
        zombie_fut = pool.submit(_zombie_write)
        try:
          self.assertTrue(zombie_gate.entered.wait(timeout=10.0))

          # Hard-kill orch0 (no worker teardown) & reboot orch1 -> epoch 1.
          orch1 = harness.spawn_orchestrator()
          orch1.bring_up_workers()
          eng1 = orch1.engine
          assert eng1 is not None
          self.assertEqual(eng1.orch_epoch, 1)

          async def _dispatch_and_poll():
            await eng1.dispatch_rollouts(
                [{"prompt": "hi", "prompt_id": "prompt_0"}],
                num_generations=1,
                policy_version=1,
            )
            items = await eng1.poll_rollouts(timeout_s=10.0)
            await eng1.close()
            await eng0.close()
            return items

          items = asyncio.run(_dispatch_and_poll())
          self.assertLen(items, 1)
          self.assertTrue(items[0].is_valid)
        finally:
          # Always release zombie attempt=2 so teardown never stalls.
          zombie_gate.release()
        zombie_fut.result(timeout=10.0)

      self.assertEqual(store.get_attempt_ids(traj_id), [1, 2, 1_000_001])
      latest = store.get_trajectories([traj_id])[traj_id]
      self.assertEqual(latest.attempt, 1_000_001)
      sim_cluster.assert_recovery_invariants(
          store=store, expected_traj_ids=[traj_id], engine=eng1
      )

  def test_case02_same_worker_resend_silent_restart_and_stage3a_collision(self):
    # (a) Post-stream re-send hits TTL completed-request_id cache (runs once).
    exec_count = 0

    class _CounterWorker:
      instance_id = "inst-counter"

      def work(self, x: int) -> int:
        nonlocal exec_count
        exec_count += 1
        return x * 2

    server = remote_execution.GrpcRemoteExecutionServer(
        _CounterWorker(), completed_request_ttl_s=60.0
    )

    async def _check_ttl_cache():
      req_same = remote_execution.ExecutionRequest(
          request_id="req_dup", method_name="work", kwargs={"x": 7}
      )
      await server.dispatch_task(req_same)
      resp = await server.poll_response(timeout_s=5.0)
      assert resp is not None
      self.assertEqual(resp.result, 14)
      # Late same-payload retry after delivery -> idempotent no-op!
      await server.dispatch_task(
          remote_execution.ExecutionRequest(
              request_id="req_dup", method_name="work", kwargs={"x": 7}
          )
      )
      self.assertEqual(exec_count, 1)
      # Reusing same request_id with a different payload raises ValueError.
      with self.assertRaises(ValueError):
        await server.dispatch_task(
            remote_execution.ExecutionRequest(
                request_id="req_dup", method_name="work", kwargs={"x": 99}
            )
        )
      # Wrong expected_instance_id is rejected BEFORE create_task runs work().
      with self.assertRaises(remote_execution.InstanceMismatchError):
        await server.dispatch_task(
            remote_execution.ExecutionRequest(
                request_id="req_wrong_inst",
                method_name="work",
                kwargs={"x": 3},
            ),
            expected_instance_id="inst-stale",
        )
      # Yield once so any mistakenly scheduled task would execute before assert.
      await asyncio.sleep(0)
      self.assertEqual(exec_count, 1)

    asyncio.run(_check_ttl_cache())

    # (b) Silent same-port restart without re-registering new instance_id ->
    # rollout_0 is evicted and affected trajectory retries to attempt+1 on
    # survivor rollout_1.
    store = sim_cluster.TrackingTrajectoryStore()
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        trajectory_store=store,
        run_id="run_c2",
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=3, poll_retry_budget_s=0.5
        ),
    ) as harness:
      gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_0", "generate", fault_injection.Block(gate), times=1
      )
      program = harness.build_program(
          num_prompts=1,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          sync_weights=False,
      )
      fut = harness.start_program(program)
      try:
        self.assertTrue(gate.entered.wait(timeout=15.0))
        # Silent same-port restart without re-registering new instance_id.
        harness.restart_worker(
            "rollout_0", same_port=True, override=True, re_register=False
        )
      finally:
        gate.release()
      fut.result(timeout=20.0)
      all_attempts = {
          tid: store.get_attempt_ids(tid)
          for tid in ("traj_prompt_0_g0", "traj_prompt_0_g1")
      }
      self.assertTrue(
          any(2 in atts for atts in all_attempts.values()),
          f"Expected at least one retry to attempt 2, got {all_attempts}",
      )
      self.assertNotIn(
          "rollout_0",
          [
              w.worker_id
              for w in harness.orchestrator.registry.infos(
                  role=datatypes.Role.ROLLOUT
              )
          ],
      )
      sim_cluster.assert_recovery_invariants(
          store=store,
          expected_traj_ids=["traj_prompt_0_g0", "traj_prompt_0_g1"],
          engine=harness.orchestrator.engine,
      )

    # (c) Stage 3a ATTEMPT_COLLISION bumps rollout_attempt and finishes group.
    col_store = sim_cluster.TrackingTrajectoryStore()
    # Allocate epoch 0, then pre-seed 1_000_001 so epoch 1 collides in Stage 3a.
    self.assertEqual(col_store.allocate_orch_epoch("run_col"), 0)
    _seed_steps(
        col_store,
        "traj_prompt_0_g0",
        attempt=1_000_001,
        count=3,
        prompt_id="prompt_0",
        group_index=0,
        extra={"prompt_idx": 0},
    )
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        trajectory_store=col_store,
        run_id="run_col",
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=3, poll_retry_budget_s=1.0
        ),
    ) as col_harness:
      program = col_harness.build_program(
          num_prompts=1,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          sync_weights=False,
      )
      col_harness.orchestrator.run(program)
      self.assertIn(1_000_002, col_store.get_attempt_ids("traj_prompt_0_g0"))
      sim_cluster.assert_recovery_invariants(
          store=col_store,
          expected_traj_ids=["traj_prompt_0_g0", "traj_prompt_0_g1"],
          engine=col_harness.orchestrator.engine,
      )

  def test_case03_same_process_two_attempt_write_isolation_across_abandon(self):
    store = sim_cluster.TrackingTrajectoryStore()
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        max_concurrency=2,
        min_turns=1,
        trajectory_store=store,
        run_id="run_c3",
        env_config={"max_steps": 2},
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=2, poll_retry_budget_s=1.0
        ),
    ) as harness:
      harness.orchestrator.bring_up_workers()
      engine = harness.orchestrator.engine
      assert engine is not None

      # Hold attempt=1 mid-episode on Turn 1 (AFTER attempt=1 persisted Turn 0
      # steps 0..2) with shield=True so attempt=1 stays live inside rollout_0
      # while attempt=2 runs concurrently on the SAME worker process.
      gate = fault_injection.FaultGate()
      sampler = harness.samplers["rollout_0"]
      orig_sample = sampler.sample
      state_lock = threading.Lock()
      turn0_routes: set[str] = set()
      attempt1_rkey: dict[str, str | None] = {"key": None}

      async def _gated_sample(sampling_requests, *args, **kwargs):
        reqs = (
            [sampling_requests]
            if not isinstance(sampling_requests, (list, tuple))
            else list(sampling_requests)
        )
        should_block = False
        for req in reqs:
          rkey = str(req.route_key or req.request_id)
          with state_lock:
            if rkey in turn0_routes and attempt1_rkey["key"] is None:
              attempt1_rkey["key"] = rkey
              should_block = True
            elif rkey not in turn0_routes and attempt1_rkey["key"] is None:
              turn0_routes.add(rkey)
        if should_block:
          await gate.wait_async(shield=True)
        return await orig_sample(sampling_requests, *args, **kwargs)

      sampler.sample = _gated_sample  # type: ignore[method-assign]

      async def _run():
        try:
          await engine.dispatch_rollouts(
              [{"prompt": "p0", "prompt_id": "p0"}],
              num_generations=1,
              policy_version=0,
          )
          self.assertTrue(await asyncio.to_thread(gate.entered.wait, 10.0))
          # Turn 0 steps of attempt=1 are already persisted in the store.
          self.assertEqual(store.get_attempt_ids("traj_p0_g0"), [1])
          # Abandon from orchestrator side WITHOUT awaiting worker cancel so
          # attempt=1 and attempt=2 truly overlap on rollout_0.
          await engine._rollout_session.abandon_in_flight()
          engine._dispatched_requests.clear()
          await engine.dispatch_rollouts(
              [{"prompt": "p0", "prompt_id": "p0"}],
              num_generations=1,
              policy_version=1,
          )
          items2 = await engine.poll_rollouts(timeout_s=10.0)
          self.assertLen(items2, 1)
          # Release zombie attempt=1 AFTER attempt=2 completed and wait until
          # attempt=1 persists its terminal SUCCEEDED metadata and worker tasks
          # fully drain.
          gate.release()
          worker0 = harness.rollout_workers["rollout_0"]
          deadline = time.monotonic() + 10.0
          while time.monotonic() < deadline:
            a1 = store.get_trajectories(
                ["traj_p0_g0"], attempt=1, ignore_missing=True, strict=False
            ).get("traj_p0_g0")
            try:
              worker_idle = not worker0.manager.active_tasks
            except RuntimeError:
              # RolloutManager._active_tasks is mutated on rollout_0's event
              # loop; retry on the next tick if a pop races with tuple().
              worker_idle = False
            if a1 is not None and a1.status == "SUCCEEDED" and worker_idle:
              break
            await asyncio.sleep(0.02)
          else:
            self.fail(
                "Timed out waiting for zombie attempt=1 terminal persistence."
            )
        finally:
          gate.release()
        await engine.close()

      asyncio.run(_run())
      self.assertEqual(store.get_attempt_ids("traj_p0_g0"), [1, 2])
      att1 = store.get_trajectories(["traj_p0_g0"], attempt=1)["traj_p0_g0"]
      att2 = store.get_trajectories(["traj_p0_g0"], attempt=2)["traj_p0_g0"]
      assert isinstance(att1, trajectory_types.TunixTrajectory)
      assert isinstance(att2, trajectory_types.TunixTrajectory)
      self.assertEqual(att1.status, "SUCCEEDED")
      self.assertEqual(att2.status, "SUCCEEDED")
      self.assertLen(att1.steps, 5)
      self.assertLen(att2.steps, 5)
      # Attempt 1 ran at pv=0 while attempt 2 ran at pv=1 -> strict isolation.
      self.assertEqual(att1.step_max_policy_version, 0)
      self.assertEqual(att2.step_min_policy_version, 1)
      self.assertEqual(att2.step_max_policy_version, 1)
      sim_cluster.assert_recovery_invariants(
          store=store, expected_traj_ids=["traj_p0_g0"], engine=engine
      )

  def test_case04_toctou_parent_hijack_and_mtime_inversion(self):
    store = sim_cluster.TrackingTrajectoryStore()
    traj_id = "traj_toctou"
    _seed_steps(store, traj_id, attempt=1, count=5, prefix="a1")

    # Attempt 2 writes clean-reset 7 steps BEFORE attempt 3 commits Stage 3b.
    meta2 = _make_tunix_meta(traj_id, attempt=2, status="RUNNING")
    store.resume_attempt(meta2, parent_attempt=None, keep_steps=0)
    for sid in range(7):
      store.add_step(_make_step(sid, f"a2_s{sid}"), meta2)

    # Attempt 3 commits explicit parent_attempt=1, keep_steps=5 and finishes.
    meta3 = _make_tunix_meta(traj_id, attempt=3, status="RUNNING")
    store.resume_attempt(meta3, parent_attempt=1, keep_steps=5)
    store.add_step(_make_step(5, "a3_s5"), meta3)
    store.add_step(_make_step(6, "a3_s6", done=True), meta3)
    store.update_metadata(
        _make_tunix_meta(traj_id, attempt=3, status="SUCCEEDED")
    )

    # Zombie attempt 2 completes later (mtime inversion).
    store.update_metadata(
        _make_tunix_meta(traj_id, attempt=2, status="SUCCEEDED")
    )

    self.assertEqual(store.get_attempt_caps(traj_id, 3), [(1, 5)])
    latest = store.get_trajectories([traj_id])[traj_id]
    latest_meta = store.get_trajectories_metadata([traj_id])[traj_id]
    self.assertEqual(latest.attempt, 3)
    self.assertEqual(latest_meta.attempt, 3)
    self.assertEqual(
        [s.message for s in latest.steps[:5]],
        ["a1_s0", "a1_s1", "a1_s2", "a1_s3", "a1_s4"],
    )
    self.assertEqual([s.message for s in latest.steps[5:]], ["a3_s5", "a3_s6"])
    sim_cluster.assert_recovery_invariants(
        store=store, expected_traj_ids=[traj_id]
    )

  def test_case05_dual_orchestrator_guards_and_poison_pill_tombstone(self):
    store = sim_cluster.TrackingTrajectoryStore()
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        trajectory_store=store,
        run_id="run_c5",
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=1, poll_retry_budget_s=0.5
        ),
    ) as harness:
      harness.orchestrator.bring_up_workers()
      eng_a = harness.orchestrator.engine
      assert eng_a is not None
      self.assertEqual(eng_a.orch_epoch, 0)

      # Transient epoch read failure recovers within bounded retries.
      store.transient_epoch_read_failures = 1
      asyncio.run(eng_a._verify_orch_epoch("transient_ok"))

      # Persistent epoch read failure aborts fail-closed.
      store.transient_epoch_read_failures = 10
      with self.assertRaises(distributed_rl_engine.StaleOrchestratorError):
        asyncio.run(eng_a._verify_orch_epoch("persistent_err"))
      store.transient_epoch_read_failures = 0

      # Launch duplicate orchestrator B (epoch 1); A aborts before train_step
      # and save_checkpoint.
      orch_b = harness.spawn_orchestrator()
      orch_b.bring_up_workers()
      eng_b = orch_b.engine
      assert eng_b is not None
      self.assertEqual(eng_b.orch_epoch, 1)

      dummy_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.zeros((1, 1), dtype=np.int32),
          prompt_mask=np.ones((1, 1), dtype=np.int32),
          completion_ids=np.zeros((1, 1), dtype=np.int32),
          completion_mask=np.ones((1, 1), dtype=np.int32),
          advantages=np.zeros((1, 1), dtype=np.float32),
      )
      with self.assertRaises(distributed_rl_engine.StaleOrchestratorError):
        asyncio.run(eng_a.train_step(dummy_payload))
      with self.assertRaises(distributed_rl_engine.StaleOrchestratorError):
        asyncio.run(eng_a.save_checkpoint())

      # Transport retry exhaustion preserves HEAD behavior (re-raises), while
      # explicit RolloutStatus.ERROR emits an is_valid=False tombstone.
      async def _check_poison_pill():
        req = datatypes.RolloutRequest(
            request_id="req_poison_g0",
            prompt="p",
            prompt_id="poison",
            group_index=0,
            orch_epoch=1,
            rollout_attempt=0,
        )
        eng_b._dispatched_requests[req.request_id] = req
        eng_b._rollout_session._fail_task_to_queue(
            req.request_id, RuntimeError("transport retry exhausted")
        )
        with self.assertRaisesRegex(RuntimeError, "transport retry exhausted"):
          await eng_b.poll_rollouts(timeout_s=1.0)

        req_err = datatypes.RolloutRequest(
            request_id="req_err_g0",
            prompt="p",
            prompt_id="poison_err",
            group_index=0,
            orch_epoch=1,
            rollout_attempt=0,
        )
        eng_b._dispatched_requests[req_err.request_id] = req_err
        eng_b._rollout_session._response_queue.put_nowait((
            req_err.request_id,
            datatypes.RolloutResponse(
                request_id=req_err.request_id,
                status=datatypes.RolloutStatus.ERROR,
                error=datatypes.ErrorInfo(
                    error_type="RuntimeError", message="episode failed"
                ),
                metadata={"prompt_id": "poison_err", "group_index": 0},
            ),
            None,
        ))
        items = await eng_b.poll_rollouts(timeout_s=1.0)
        self.assertLen(items, 1)
        self.assertFalse(items[0].is_valid)
        self.assertEqual(items[0].prompt_id, "poison_err")

        # Unexpected SUPERSEDED while epoch=1 is still current fails loud.
        eng_b._dispatched_requests["req_sup"] = req
        eng_b._rollout_session._response_queue.put_nowait((
            "req_sup",
            datatypes.RolloutResponse(
                request_id="req_sup",
                status=datatypes.RolloutStatus.SUPERSEDED,
            ),
            None,
        ))
        with self.assertRaises(distributed_rl_engine.StaleOrchestratorError):
          await eng_b.poll_rollouts(timeout_s=1.0)
        await eng_a.close()
        await eng_b.close()

      asyncio.run(_check_poison_pill())

  def test_case06_multihop_caps_zero_step_collapse_and_clean_reset(self):
    store = sim_cluster.TrackingTrajectoryStore()
    traj_id = "traj_chain"
    _seed_steps(store, traj_id, attempt=1, count=5, prefix="a1")

    store.resume_attempt(
        _make_tunix_meta(traj_id, attempt=2), parent_attempt=1, keep_steps=5
    )
    meta3 = _make_tunix_meta(traj_id, attempt=3)
    store.resume_attempt(meta3, parent_attempt=2, keep_steps=5)
    for sid in range(5, 10):  # 4 kept steps + stray 10th step (step_id=9)
      store.add_step(_make_step(sid, f"a3_s{sid}"), meta3)

    meta4 = _make_tunix_meta(traj_id, attempt=1_000_001, status="RUNNING")
    store.resume_attempt(meta4, parent_attempt=3, keep_steps=9)
    for sid in range(9, 12):
      store.add_step(_make_step(sid, f"a4_s{sid}", done=(sid == 11)), meta4)
    store.update_metadata(
        _make_tunix_meta(traj_id, attempt=1_000_001, status="SUCCEEDED")
    )

    self.assertEqual(
        store.get_attempt_caps(traj_id, 1_000_001), [(1, 5), (3, 9)]
    )
    stitched = store.get_trajectories([traj_id])[traj_id]
    self.assertEqual(
        [s.message for s in stitched.steps],
        [
            "a1_s0",
            "a1_s1",
            "a1_s2",
            "a1_s3",
            "a1_s4",
            "a3_s5",
            "a3_s6",
            "a3_s7",
            "a3_s8",
            "a4_s9",
            "a4_s10",
            "a4_s11",
        ],
    )

    # Clean-reset non-resurrection.
    clean_id = "traj_clean"
    _seed_steps(store, clean_id, attempt=1, count=5, prefix="c1")
    store.resume_attempt(
        _make_tunix_meta(clean_id, attempt=2), parent_attempt=None, keep_steps=0
    )
    self.assertEqual(store.get_attempt_caps(clean_id, 2), [])
    self.assertEmpty(
        store.get_trajectories([clean_id], strict=False)[clean_id].steps
    )
    sim_cluster.assert_recovery_invariants(
        store=store, expected_traj_ids=[traj_id, clean_id]
    )

  def test_case07_corrupt_tail_unpaired_agent_k1_corrupt_meta_and_missing_arrays(
      self,
  ):
    store = sim_cluster.TrackingTrajectoryStore()
    traj_id = "traj_p7_g0"
    _seed_steps(
        store, traj_id, attempt=1, count=5, prefix="a1", policy_version=3
    )
    # Apply unpaired_agent BEFORE tail_step so steps={0..4, 5:AGENT, 7:SYSTEM};
    # strict=False stops at gap 6 returning 6 steps ending on AGENT(5), which
    # trim_to_env_step then trims back to 5!
    store.corrupt_store_artifact(traj_id, 1, kind="unpaired_agent")
    store.corrupt_store_artifact(traj_id, 1, kind="tail_step")
    # Pre-trim guard: strict=False must return 6 contiguous steps ending on
    # unpaired TunixAgentStep(step_id=5) so trim_to_env_step genuinely runs.
    pre_trim = store.get_trajectories([traj_id], strict=False)[traj_id]
    self.assertLen(pre_trim.steps, 6)
    self.assertIsInstance(pre_trim.steps[-1], trajectory_types.TunixAgentStep)
    # Corrupt attempt 5 metadata -> reader falls back to attempt 1.
    store.corrupt_store_artifact(traj_id, 5, kind="metadata_json")

    req = datatypes.RolloutRequest(
        request_id="req_p7_a6",
        prompt="p7",
        prompt_id="p7",
        group_index=0,
        rollout_attempt=5,
        resume=True,
    )
    dec = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=2,
    )
    self.assertIsNone(dec.fenced)
    self.assertEqual(dec.parent_attempt, 1)
    self.assertLen(dec.prefix_steps, 5)  # trimmed gap + unpaired agent!

    # Missing arrays clean-resets.
    store.corrupt_store_artifact(traj_id, 1, kind="missing_arrays")
    dec_miss = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=2,
    )
    self.assertIsNone(dec_miss.parent_attempt)
    self.assertEmpty(dec_miss.prefix_steps)

    # Prompt-only k=1 clean-resets.
    k1_id = "traj_pk1_g0"
    _seed_steps(store, k1_id, attempt=1, count=1, prefix="k1")
    req_k1 = datatypes.RolloutRequest(
        request_id="req_pk1_a2",
        prompt="pk1",
        prompt_id="pk1",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    dec_k1 = attempt_recovery.evaluate_resume_preflight(
        store,
        req_k1,
        overlong_filter=False,
        require_logprobs=False,
        require_routed_experts=False,
    )
    self.assertIsNone(dec_k1.parent_attempt)

  def test_case08_completed_rehydration_final_reward_and_max_steps(self):
    store = sim_cluster.TrackingTrajectoryStore()
    traj_id = "traj_p8_g0"
    meta1 = _make_tunix_meta(
        traj_id,
        attempt=1,
        status="SUCCEEDED",
        total_reward=2.75,
        final_reward=0.75,
    )
    store.add_step(_make_step(0, "Solve"), meta1)
    store.add_step(_make_step(1, "a0", policy_version=4), meta1)
    store.add_step(_make_step(2, "o0", reward=1.0), meta1)
    store.add_step(_make_step(3, "a1", policy_version=5), meta1)
    store.add_step(_make_step(4, "o1", reward=1.0, done=True), meta1)

    # Fresh COMPLETED -> exact final_reward restored.
    req_fresh = datatypes.RolloutRequest(
        request_id="req_p8_a2",
        prompt="Solve",
        prompt_id="p8",
        group_index=0,
        rollout_attempt=1,
        resume=True,
    )
    dec = attempt_recovery.evaluate_resume_preflight(
        store,
        req_fresh,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=4,
    )
    self.assertIsNotNone(dec.rehydrated_token_dict)
    assert dec.rehydrated_token_dict is not None
    self.assertEqual(dec.rehydrated_token_dict["trajectory_reward"], 2.75)

    # Stale COMPLETED (oldest pv=4 < min_policy_version=5) -> clean reset.
    req_stale = datatypes.RolloutRequest(
        request_id="req_p8_a3",
        prompt="Solve",
        prompt_id="p8",
        group_index=0,
        rollout_attempt=2,
        resume=True,
    )
    dec_stale = attempt_recovery.evaluate_resume_preflight(
        store,
        req_stale,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=5,
    )
    self.assertIsNone(dec_stale.rehydrated_token_dict)
    self.assertIsNone(dec_stale.parent_attempt)

    # Verify resumed max_steps budgeting + final_reward + 0 step upserts on
    # live TrajectoryCollectEngine resuming attempt 2 from attempt 1's prefix.
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    live_id = "traj_p8_live"
    _seed_steps(
        store, live_id, attempt=1, count=3, prefix="p8", policy_version=4
    )
    stored1 = store.get_trajectories([live_id], strict=False)[live_id]
    resume_tunix = converter_lib.to_tunix_trajectory(stored1)
    live_meta2 = _make_tunix_meta(live_id, attempt=2, status="RUNNING")
    store.resume_attempt(live_meta2, parent_attempt=1, keep_steps=3)

    sb1 = runtime.create_sandbox(run_id="default", traj_id=live_id, attempt=1)
    env = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime,
        traj_id=live_id,
        own_attempt=2,
        max_steps=2,
        final_reward_fn=lambda: 0.75,
    )
    rec_res = env.recover(
        env_handle=sb1.to_handle(), steps_prefix=stored1.steps, own_attempt=2
    )
    self.assertEqual(
        rec_res.outcome, base_environment.RecoveryOutcome.RECOVERED
    )
    self.assertEqual(
        runtime.last_recover_rung_by_traj.get(live_id), "live_takeover"
    )
    self.assertEqual(runtime.active_sandbox_count(), 1)

    def _mc(chat_in, env_arg, max_generation_steps=None, **kwargs):
      del chat_in, env_arg, max_generation_steps
      p_ids = kwargs.get("prompt_token_ids")
      if p_ids is None:
        p_ids = np.array([10, 11, 20, 21, 30, 31], dtype=np.int32)
      return base_rollout.RolloutOutput(
          text=["write:f1"],
          logits=None,
          tokens=[np.array([20, 21], dtype=np.int32)],
          left_padded_prompt_tokens=np.asarray(p_ids, dtype=np.int32).reshape(
              1, -1
          ),
          prompt_lengths=np.array([len(p_ids)], dtype=np.int32),
          logprobs=[np.array([-0.1, -0.2], dtype=np.float32)],
      )

    engine = trajectory_collect_engine.TrajectoryCollectEngine(
        agent=test_utils.MockAgent(),
        env=env,
        model_call=_mc,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        trajectory_store=store,
        metadata=live_meta2,
        policy_version=5,
        resume_trajectory=resume_tunix,
    )
    live_res = asyncio.run(engine.collect(mode="Token"))
    self.assertEqual(live_res["trajectory_reward"], 2.75)
    self.assertEqual(live_res["assistant_turn_lengths"], [2, 2])
    self.assertEqual(live_res["policy_versions"], [4, 5])
    stitched = store.get_trajectories([live_id])[live_id]
    self.assertEqual(stitched.attempt, 2)
    self.assertLen(stitched.steps, 5)
    sim_cluster.assert_recovery_invariants(
        store=store,
        sandbox_runtime=runtime,
        expected_traj_ids=[live_id],
    )

  def test_case09_two_sided_durable_sandbox_sweep_lease_race_and_self_exclusion(
      self,
  ):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    traj_id = "traj_c9"
    _seed_steps(store, traj_id, attempt=1, count=3, prefix="a1")

    # (a) Attempt 3 acquires sandbox Y before attempt 4 commits Stage 3b sweep.
    sb_y = runtime.create_sandbox(run_id="default", traj_id=traj_id, attempt=3)
    env4 = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id, own_attempt=4
    )
    sb_x = env4._acquire_fresh(4)
    meta4 = _make_tunix_meta(traj_id, attempt=4)
    status4 = attempt_recovery.commit_stage3b_and_sweep(
        store,
        env4,
        meta4,
        own_attempt=4,
        parent_attempt=1,
        keep_steps=3,
        env_handle=sb_x.to_handle(),
    )
    self.assertIsNone(status4)
    # Sweep deleted older sandbox Y while self-excluding own pod_X.
    self.assertFalse(sb_y.alive)
    self.assertTrue(sb_x.alive)

    # (b) Late-acquiring attempt 3 catches max_attempt=4 > 3 on post-acquire
    # re-check and destroys its own sandbox without writing attempt 3 metadata.
    env3_late = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id, own_attempt=3
    )
    sb_y2 = env3_late._acquire_fresh(3)
    status3 = attempt_recovery.commit_stage3b_and_sweep(
        store,
        env3_late,
        _make_tunix_meta(traj_id, attempt=3),
        own_attempt=3,
        parent_attempt=1,
        keep_steps=3,
        env_handle=sb_y2.to_handle(),
    )
    self.assertEqual(status3, datatypes.RolloutStatus.SUPERSEDED)
    self.assertFalse(sb_y2.alive)
    self.assertNotIn(3, store.get_attempt_ids(traj_id))

    # (c) Out-of-order lease race: slow attempt 3 hits pod_X (lease=4) ->
    # returns SUPERSEDED without touching pod_X, and stale lease delete rejects!
    env3_lease = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id, own_attempt=3
    )
    res_lease = env3_lease.recover(
        env_handle=sb_x.to_handle(),
        steps_prefix=[
            _make_step(0, "p"),
            _make_step(1, "a"),
            _make_step(2, "o"),
        ],
        own_attempt=3,
    )
    self.assertEqual(
        res_lease.outcome, base_environment.RecoveryOutcome.SUPERSEDED
    )
    self.assertFalse(runtime.delete_sandbox(sb_x.claim_uid, lease_attempt=3))
    self.assertEqual(runtime.lease_fenced_rejections, 1)
    self.assertTrue(sb_x.alive)
    env4.close()
    sim_cluster.assert_recovery_invariants(
        store=store,
        sandbox_runtime=runtime,
        expected_traj_ids=[traj_id],
    )

  def test_case10_all_rung_state_hash_tmux_busy_dead_pod_and_taint(self):
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    traj_id = "traj_c10"
    history = ["write:a"]
    good_hash = fake_sandbox_runtime.compute_state_hash(history)
    snap_uri = runtime.upload_snapshot(
        traj_id=traj_id, attempt=1, at_step=2, history=history
    )
    assert snap_uri is not None
    prefix = [
        _make_step(0, "p"),
        _make_step(1, "a0", extra={"raw_action": "write:a"}),
        _make_step(
            2,
            "o0",
            extra={"state_hash": good_hash, "snapshot_ref": snap_uri},
        ),
    ]

    # Rung 1: Stateless (0 sandboxes).
    env_stateless = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id, stateless=True
    )
    r_stateless = env_stateless.recover(
        env_handle=None, steps_prefix=prefix, own_attempt=2
    )
    self.assertEqual(r_stateless.rung, "stateless")
    self.assertEqual(runtime.active_sandbox_count(), 0)

    # Rung 2: Live Takeover on healthy untainted pod with matching hash.
    sb_ok = runtime.create_sandbox(run_id="default", traj_id=traj_id, attempt=1)
    sb_ok.history = list(history)
    sb_ok.fs_state_hash = good_hash
    env_live = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id
    )
    r_live = env_live.recover(
        env_handle=sb_ok.to_handle(), steps_prefix=prefix, own_attempt=2
    )
    self.assertEqual(r_live.rung, "live_takeover")
    env_live.close()

    # Busy 0-wait tmux pane -> lease-deletes pod & falls back to Snapshot.
    sb_tmux = runtime.create_sandbox(
        run_id="default", traj_id=traj_id, attempt=1
    )
    sb_tmux.active_tmux_jobs = 1
    env_tmux = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id, persistent_tmux=True
    )
    r_tmux = env_tmux.recover(
        env_handle=sb_tmux.to_handle(), steps_prefix=prefix, own_attempt=3
    )
    self.assertFalse(sb_tmux.alive)
    self.assertEqual(r_tmux.rung, "snapshot_restore")
    env_tmux.close()

    # Mid-grading grading_tainted pod -> lease-deleted & falls back to Snapshot.
    sb_taint = runtime.create_sandbox(
        run_id="default", traj_id=traj_id, attempt=1
    )
    sb_taint.grading_tainted = True
    env_taint = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id
    )
    r_taint = env_taint.recover(
        env_handle=sb_taint.to_handle(), steps_prefix=prefix, own_attempt=4
    )
    self.assertFalse(sb_taint.alive)
    self.assertEqual(r_taint.rung, "snapshot_restore")
    env_taint.close()

    # Corrupt snapshot hash -> falls back to Rung 4 Full Action Replay.
    runtime.snapshots[snap_uri].corrupt_hash = True
    env_replay = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id
    )
    r_replay = env_replay.recover(
        env_handle=None, steps_prefix=prefix, own_attempt=5
    )
    self.assertEqual(r_replay.rung, "action_replay")
    env_replay.close()

    # Non-deterministic replay mismatch -> falls back to Rung 5 Clean Reset.
    runtime.non_deterministic_replay = True
    env_clean = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id
    )
    r_clean = env_clean.recover(
        env_handle=None, steps_prefix=prefix, own_attempt=6
    )
    self.assertEqual(
        r_clean.outcome, base_environment.RecoveryOutcome.CLEAN_RESET
    )
    self.assertEqual(r_clean.keep_steps, 0)
    self.assertEqual(r_clean.rung, "clean_reset")
    env_clean.close()

    self.assertEqual(runtime.active_sandbox_count(), 0)
    self.assertEqual(runtime.lease_bypass_deletions, 0)

  def test_case11_zombie_snapshot_gc_unfinished_upload_and_not_found_fallback(
      self,
  ):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    traj_id = "traj_c11"
    _seed_steps(store, traj_id, attempt=1, count=3, prefix="a1")
    _seed_steps(store, traj_id, attempt=2, count=3, prefix="a2")
    _seed_steps(store, traj_id, attempt=3, count=3, prefix="a3")

    # Unfinished snapshot upload (manifest_committed=False) is never published.
    unpublished = runtime.upload_snapshot(
        traj_id=traj_id,
        attempt=2,
        at_step=2,
        history=["write:x"],
        commit_manifest=False,
    )
    self.assertIsNone(unpublished)

    # Durable snapshots for attempts 1, 2, 3.
    uri1 = runtime.upload_snapshot(
        traj_id=traj_id, attempt=1, at_step=2, history=["write:a"]
    )
    uri2 = runtime.upload_snapshot(
        traj_id=traj_id, attempt=2, at_step=4, history=["write:a", "write:b"]
    )
    assert uri1 is not None and uri2 is not None

    # Zombie attempt=2 tries snapshot GC while active attempt is 3 -> 0 deleted!
    self.assertEqual(
        runtime.gc_own_snapshots(
            trajectory_store=store, traj_id=traj_id, own_attempt=2
        ),
        0,
    )
    self.assertIn(uri1, runtime.snapshots)
    self.assertIn(uri2, runtime.snapshots)

    # 503 on latest snapshot falls back to earlier durable snapshot + replay.
    runtime.snapshots[uri2].fail_503 = True
    target_hash = fake_sandbox_runtime.compute_state_hash(
        ["write:a", "write:b"]
    )
    prefix = [
        _make_step(0, "p"),
        _make_step(1, "a0", extra={"raw_action": "write:a"}),
        _make_step(2, "o0", extra={"snapshot_ref": uri1}),
        _make_step(3, "a1", extra={"raw_action": "write:b"}),
        _make_step(
            4, "o1", extra={"state_hash": target_hash, "snapshot_ref": uri2}
        ),
    ]
    env = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
        runtime=runtime, traj_id=traj_id
    )
    res = env.recover(env_handle=None, steps_prefix=prefix, own_attempt=4)
    self.assertEqual(res.rung, "snapshot_restore")
    env.close()

    # Attempt 3 GC touches ONLY attempt_3/ prefix (leaving attempt 1 intact).
    uri3 = runtime.upload_snapshot(
        traj_id=traj_id, attempt=3, at_step=2, history=["write:a"]
    )
    assert uri3 is not None
    self.assertEqual(
        runtime.gc_own_snapshots(
            trajectory_store=store, traj_id=traj_id, own_attempt=3
        ),
        1,
    )
    self.assertNotIn(uri3, runtime.snapshots)
    self.assertIn(uri1, runtime.snapshots)
    sim_cluster.assert_recovery_invariants(
        store=store, sandbox_runtime=runtime, expected_traj_ids=[traj_id]
    )

  def test_case13_fixed_seed_chaos_endurance_seed42(self):
    rng = random.Random(42)
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=4,
        weight_sync_mode="none",
        trajectory_store=store,
        run_id="run_chaos_42",
        env_name=fake_sandbox_runtime.SIMULATED_SANDBOXED_ENV_NAME,
        env_config={
            "runtime": runtime,
            "run_id": "run_chaos_42",
            "max_steps": 2,
        },
        min_turns=1,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=4, poll_retry_budget_s=0.3
        ),
    ) as harness:
      harness.orchestrator.bring_up_workers()
      engine = harness.orchestrator.engine
      assert engine is not None
      all_traj_ids: list[str] = []

      # Arm a Turn-1 mid-flight gate across worker samplers so faults fire while
      # at least one sandboxed rollout has persisted Turn 0 (steps 0..2 +
      # env_handle + snapshot_ref) and is actively blocked mid-flight in Turn 1.
      gate_lock = threading.Lock()
      gate_state: dict[str, Any] = {
          "gate": None,
          "target_prefix": None,
          "blocked_wid": None,
          "blocked_traj_id": None,
          "turn0_routes": set(),
      }

      def _wrap_sampler(wid: str) -> None:
        sampler = harness.samplers[wid]
        orig_sample = sampler.sample

        async def _gated_sample(sampling_requests, *args, **kwargs):
          reqs = (
              [sampling_requests]
              if not isinstance(sampling_requests, (list, tuple))
              else list(sampling_requests)
          )
          gate_to_wait: fault_injection.FaultGate | None = None
          with gate_lock:
            active_gate = gate_state["gate"]
            prefix = gate_state["target_prefix"]
            for req in reqs:
              rkey = str(req.route_key or req.request_id)
              traj_part = rkey.split("#", 1)[0]
              if (
                  active_gate is not None
                  and prefix is not None
                  and traj_part.startswith(prefix)
              ):
                if rkey in gate_state["turn0_routes"]:
                  if gate_state["blocked_wid"] is None:
                    gate_state["blocked_wid"] = wid
                    gate_state["blocked_traj_id"] = traj_part
                    gate_state["gate"] = None
                    gate_to_wait = active_gate
                    break
                else:
                  gate_state["turn0_routes"].add(rkey)
          if gate_to_wait is not None:
            await gate_to_wait.wait_async()
          return await orig_sample(sampling_requests, *args, **kwargs)

        sampler.sample = _gated_sample  # type: ignore[method-assign]

      for wid in list(harness.samplers):
        _wrap_sampler(wid)

      async def _poll_all(
          cur_eng: distributed_rl_engine.DistributedRLEngine,
          expected: int,
          deadline_s: float = 30.0,
      ) -> list[datatypes.TrajectoryItem]:
        out: list[datatypes.TrajectoryItem] = []
        deadline = time.monotonic() + deadline_s
        while len(out) < expected:
          remaining = deadline - time.monotonic()
          if remaining <= 0:
            self.fail(
                f"_poll_all timed out waiting for {expected} items; got"
                f" {[it.prompt_id for it in out]}"
            )
          out.extend(await cur_eng.poll_rollouts(timeout_s=min(remaining, 5.0)))
        return out

      async def _run_chaos():
        cur_engine = engine
        all_kinds = [
            "restart_worker",
            "abandon",
            "orch_reboot",
            "sandbox_crash",
        ]
        fault_schedule = list(all_kinds) + [
            rng.choice(all_kinds),
            rng.choice(all_kinds),
        ]
        rng.shuffle(fault_schedule)
        for step_idx, fault_kind in enumerate(fault_schedule):
          prompts = [
              {
                  "prompt": f"chaos_{step_idx}_{i}",
                  "prompt_id": f"c_{step_idx}_{i}",
              }
              for i in range(4)
          ]
          step_gate = fault_injection.FaultGate()
          with gate_lock:
            gate_state["gate"] = step_gate
            gate_state["target_prefix"] = f"traj_c_{step_idx}_"
            gate_state["blocked_wid"] = None
            gate_state["blocked_traj_id"] = None

          await cur_engine.dispatch_rollouts(
              prompts, num_generations=1, policy_version=step_idx
          )
          poll_task = asyncio.create_task(_poll_all(cur_engine, len(prompts)))
          try:
            self.assertTrue(
                await asyncio.to_thread(step_gate.entered.wait, 15.0)
            )
            with gate_lock:
              blocked_wid = gate_state["blocked_wid"]
              blocked_traj_id = gate_state["blocked_traj_id"]
            assert blocked_wid is not None and blocked_traj_id is not None

            if fault_kind == "restart_worker":
              _ = rng.randrange(4)
              await asyncio.to_thread(
                  harness.restart_worker,
                  blocked_wid,
                  same_port=True,
                  override=True,
                  re_register=True,
              )
              _wrap_sampler(blocked_wid)
              step_gate.release()
              received = await poll_task
            elif fault_kind == "sandbox_crash":
              live_sbs = runtime.list_sandboxes(
                  run_id="run_chaos_42", traj_id=blocked_traj_id
              )
              self.assertNotEmpty(live_sbs)
              live_sbs[0].status = "crashed"
              await asyncio.to_thread(
                  harness.restart_worker,
                  blocked_wid,
                  same_port=True,
                  override=True,
                  re_register=True,
              )
              _wrap_sampler(blocked_wid)
              step_gate.release()
              received = await poll_task
            elif fault_kind == "abandon":
              await cur_engine.clear_all_staged_routed_experts()
              poll_task.cancel()
              await asyncio.gather(poll_task, return_exceptions=True)
              step_gate.release()
              retry_reqs = [
                  datatypes.RolloutRequest(
                      request_id=f"req_{p['prompt_id']}_g0_r{step_idx}",
                      prompt=p["prompt"],
                      prompt_id=p["prompt_id"],
                      group_index=0,
                      target_policy_version=step_idx,
                      resume=True,
                  )
                  for p in prompts
              ]
              await cur_engine.dispatch_rollout_requests(retry_reqs)
              received = await _poll_all(cur_engine, len(prompts))
            else:
              # orch_reboot mid-flight while sandboxes are active.
              live_sbs = runtime.list_sandboxes(
                  run_id="run_chaos_42", traj_id=blocked_traj_id
              )
              if live_sbs:
                live_sbs[0].grading_tainted = True
              poll_task.cancel()
              await asyncio.gather(poll_task, return_exceptions=True)
              await cur_engine.close()
              new_orch = harness.spawn_orchestrator(replace=True)
              await asyncio.to_thread(new_orch.bring_up_workers)
              assert new_orch.engine is not None
              cur_engine = new_orch.engine
              step_gate.release()
              # Cancel and drain pre-reboot tasks on surviving workers before
              # dispatching the new epoch.
              await cur_engine.clear_all_staged_routed_experts(
                  reset_liveness_config=False
              )
              await cur_engine.dispatch_rollouts(
                  prompts, num_generations=1, policy_version=step_idx
              )
              received = await _poll_all(cur_engine, len(prompts))
          finally:
            step_gate.release()
            if not poll_task.done():
              poll_task.cancel()
              await asyncio.gather(poll_task, return_exceptions=True)

          self.assertLen(received, 4)
          self.assertTrue(all(item.is_valid for item in received))
          for p in prompts:
            all_traj_ids.append(f"traj_{p['prompt_id']}_g0")

        await cur_engine.close()
        return cur_engine

      final_engine = asyncio.run(_run_chaos())
      # Verify SimulatedSandboxedTaskEnv ran E2E on RolloutWorkers.
      self.assertGreaterEqual(len(runtime.sandboxes), len(all_traj_ids))
      self.assertNotEmpty(runtime.snapshots)
      # Assert Gates 1-4 pass with zero leaks/overwrites.
      sim_cluster.assert_recovery_invariants(
          store=store,
          sandbox_runtime=runtime,
          expected_traj_ids=all_traj_ids,
          engine=final_engine,
      )

  def test_case14_sandboxed_rollout_worker_e2e_recover_sweep_and_superseded(
      self,
  ):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        weight_sync_mode="none",
        trajectory_store=store,
        run_id="run_sb_e2e",
        env_name=fake_sandbox_runtime.SIMULATED_SANDBOXED_ENV_NAME,
        env_config={
            "runtime": runtime,
            "run_id": "run_sb_e2e",
            "max_steps": 2,
        },
        min_turns=1,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=2, poll_retry_budget_s=0.3
        ),
    ) as harness:
      harness.orchestrator.bring_up_workers()
      engine = harness.orchestrator.engine
      assert engine is not None

      midflight_gate = fault_injection.FaultGate()
      turn0_routes: set[str] = set()
      blocked_info: dict[str, str | None] = {"wid": None}

      for wid, sampler in harness.samplers.items():
        orig_sample = sampler.sample

        async def _gated(
            sampling_requests, *args, _w=wid, _orig=orig_sample, **kwargs
        ):
          reqs = (
              [sampling_requests]
              if not isinstance(sampling_requests, (list, tuple))
              else list(sampling_requests)
          )
          for req in reqs:
            rkey = str(req.route_key or req.request_id)
            if rkey.startswith("traj_sb_e2e_g0#"):
              if rkey in turn0_routes and blocked_info["wid"] is None:
                blocked_info["wid"] = _w
                await midflight_gate.wait_async()
              else:
                turn0_routes.add(rkey)
          return await _orig(sampling_requests, *args, **kwargs)

        sampler.sample = _gated

      async def _run_e2e():
        # (a) Mid-flight worker crash with dead sandbox + orphaned attempt=1
        # sandbox -> survivor recovers via snapshot_restore & sweeps orphan.
        await engine.dispatch_rollouts(
            [{"prompt": "solve sb", "prompt_id": "sb_e2e"}],
            num_generations=1,
            policy_version=0,
        )
        poll_task = asyncio.create_task(engine.poll_rollouts(timeout_s=15.0))
        self.assertTrue(
            await asyncio.to_thread(midflight_gate.entered.wait, 15.0)
        )
        blocked_wid = blocked_info["wid"]
        assert blocked_wid is not None

        # Mark active sandbox crashed and plant an orphaned attempt=1 sandbox to
        # verify commit_stage3b_and_sweep deletes stale sandboxes on recovery.
        for sb in runtime.list_sandboxes(
            run_id="run_sb_e2e", traj_id="traj_sb_e2e_g0"
        ):
          sb.status = "crashed"
        sb_orphan = runtime.create_sandbox(
            run_id="run_sb_e2e", traj_id="traj_sb_e2e_g0", attempt=1
        )
        harness.stop_worker_server(blocked_wid, grace=0.0)
        midflight_gate.release()
        items = await poll_task
        self.assertLen(items, 1)
        self.assertTrue(items[0].is_valid)
        self.assertFalse(sb_orphan.alive)
        self.assertEqual(
            runtime.last_recover_rung_by_traj.get("traj_sb_e2e_g0"),
            "snapshot_restore",
        )

        # (b) SUPERSEDED E2E via RolloutWorker -> _prepare_resume_state
        # -> SimulatedSandboxedTaskEnv.recover() -> commit_stage3b_and_sweep():
        # Seed attempt=1 (3 steps), then race attempt=3 in on_after_acquire
        # while attempt=2 runs on the surviving RolloutWorker.
        sup_id = "traj_sb_sup_g0"
        _seed_steps(store, sup_id, attempt=1, count=3, prefix="s1")

        def _race_attempt_3(tid: str, att: int, sb: Any) -> None:
          del sb
          if tid == sup_id and att == 2:
            _seed_steps(store, sup_id, attempt=3, count=3, prefix="s3")

        runtime.on_after_acquire = _race_attempt_3
        try:
          survivor_wid = (
              "rollout_1" if blocked_wid == "rollout_0" else "rollout_0"
          )
          resp = await harness.rollout_workers[survivor_wid].generate(
              datatypes.RolloutRequest(
                  request_id="req_sup_a2",
                  prompt="sup",
                  prompt_id="sb_sup",
                  group_index=0,
                  rollout_attempt=1,
                  resume=True,
              )
          )
          self.assertIsInstance(resp, datatypes.RolloutResponse)
          assert isinstance(resp, datatypes.RolloutResponse)
          self.assertEqual(resp.status, datatypes.RolloutStatus.SUPERSEDED)
          self.assertNotIn(2, store.get_attempt_ids(sup_id))
        finally:
          runtime.on_after_acquire = None

        await engine.close()

      asyncio.run(_run_e2e())
      self.assertEqual(store.get_attempt_ids("traj_sb_e2e_g0"), [1, 2])
      self.assertEqual(store.get_attempt_caps("traj_sb_e2e_g0", 2), [(1, 3)])
      stitched = store.get_trajectories(["traj_sb_e2e_g0"])["traj_sb_e2e_g0"]
      self.assertEqual(stitched.attempt, 2)
      self.assertLen(stitched.steps, 5)
      sim_cluster.assert_recovery_invariants(
          store=store,
          sandbox_runtime=runtime,
          expected_traj_ids=["traj_sb_e2e_g0", "traj_sb_sup_g0"],
          engine=engine,
      )

  def test_parity01_checkpoint_restart_completed_incomplete_and_rollback(self):
    """E2E parity: COMPLETED rehydration + INCOMPLETE resume + rollback truncation."""
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_parity_rb"

    def _run_clean_baseline() -> dict[str, Any]:
      base_store = sim_cluster.TrackingTrajectoryStore()
      base_runtime = fake_sandbox_runtime.FakeSandboxRuntime()
      with fake_cluster.FakeClusterHarness(
          num_rollout_workers=1,
          weight_sync_mode="none",
          trajectory_store=base_store,
          run_id="run_parity_base",
          env_name=fake_sandbox_runtime.SIMULATED_SANDBOXED_ENV_NAME,
          env_config={
              "runtime": base_runtime,
              "run_id": "run_parity_base",
              "max_steps": 3,
          },
          min_turns=2,
      ) as h_base:
        h_base.orchestrator.bring_up_workers()
        eng = h_base.orchestrator.engine
        assert eng is not None

        async def _go():
          await eng.dispatch_rollouts(
              [{"prompt": "solve parity", "prompt_id": "p_base"}],
              num_generations=1,
              policy_version=2,
          )
          items = await eng.poll_rollouts(timeout_s=15.0)
          await eng.close()
          return items[0]

        item = asyncio.run(_go())
        stored = base_store.get_trajectories(["traj_p_base_g0"])[
            "traj_p_base_g0"
        ]
        return {
            "prompt_tokens": item.traj["prompt_tokens"],
            "conversation_tokens": item.traj["conversation_tokens"],
            "conversation_masks": item.traj["conversation_masks"],
            "reward": item.traj["trajectory_reward"],
            "steps": stored.steps,
        }

    baseline = _run_clean_baseline()

    # Seed 3 trajectories before simulated crash + rollback to cur_pv=3,
    # min_pv=2:
    # 1. p_done: COMPLETED at pv=2 -> 0-sandbox rehydration.
    # 2. p_incomp: RUNNING with 1 completed turn (3 steps) + live sandbox ->
    #    Rung A live takeover.
    # 3. p_rb: COMPLETED with mixed [pv=2, pv=3, pv=4] + alive sandbox whose
    #    filesystem already mutated on turn pv=4 -> per-turn truncation drops
    #    turn pv=4, blocks Rung A (prev_env_handle=None), recovers via Rung B
    #    snapshot_restore, and finishes turn 2 at pv=3!
    act0 = str(baseline["steps"][1].extra["raw_action"])
    act1 = str(baseline["steps"][3].extra["raw_action"])
    act2 = str(baseline["steps"][5].extra["raw_action"])
    sb_incomp = runtime.create_sandbox(
        run_id=run_id, traj_id="traj_p_incomp_g0", attempt=1
    )
    sb_incomp.history = [act0]
    sb_incomp.fs_state_hash = fake_sandbox_runtime.compute_state_hash(
        sb_incomp.history
    )
    snap_incomp = runtime.upload_snapshot(
        traj_id="traj_p_incomp_g0",
        attempt=1,
        at_step=2,
        history=sb_incomp.history,
    )

    sb_rb = runtime.create_sandbox(
        run_id=run_id, traj_id="traj_p_rb_g0", attempt=1
    )
    # Live pod already mutated through turn 2 (pv=4)!
    sb_rb.history = [act0, act1, act2]
    sb_rb.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb_rb.history)
    snap_rb_t1 = runtime.upload_snapshot(
        traj_id="traj_p_rb_g0",
        attempt=1,
        at_step=4,
        history=[act0, act1],
    )
    hash_rb_t1 = fake_sandbox_runtime.compute_state_hash([act0, act1])

    meta_done = _make_tunix_meta(
        "traj_p_done_g0",
        attempt=1,
        status="SUCCEEDED",
        total_reward=baseline["reward"],
    )
    for step in baseline["steps"]:
      store.add_step(step, meta_done)

    meta_incomp = _make_tunix_meta(
        "traj_p_incomp_g0",
        attempt=1,
        status="RUNNING",
        env_handle=sb_incomp.to_handle(),
    )
    for sid in range(3):
      st = baseline["steps"][sid]
      if sid == 2:
        st = st.model_copy(
            update={
                "extra": {
                    "state_hash": sb_incomp.fs_state_hash,
                    "snapshot_ref": snap_incomp,
                }
            }
        )
      store.add_step(st, meta_incomp)

    meta_rb = _make_tunix_meta(
        "traj_p_rb_g0",
        attempt=1,
        status="SUCCEEDED",
        total_reward=baseline["reward"],
        env_handle=sb_rb.to_handle(),
    )
    for sid, step in enumerate(baseline["steps"]):
      if sid == 1:
        st = step.model_copy(update={"policy_version": 2})
      elif sid == 3:
        st = step.model_copy(update={"policy_version": 3})
      elif sid == 4:
        st = step.model_copy(
            update={
                "extra": {
                    "state_hash": hash_rb_t1,
                    "snapshot_ref": snap_rb_t1,
                }
            }
        )
      elif sid == 5:
        st = step.model_copy(update={"policy_version": 4})
      else:
        st = step
      store.add_step(st, meta_rb)

    # Verify preflight hard-blocks Rung A on truncated p_rb before dispatch.
    rb_preflight = attempt_recovery.evaluate_resume_preflight(
        store,
        datatypes.RolloutRequest(
            request_id="req_check_rb",
            prompt="solve parity",
            prompt_id="p_rb",
            group_index=0,
            orch_epoch=1,
            rollout_attempt=0,
            resume=True,
        ),
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=2,
        max_policy_version=3,
    )
    self.assertIsNone(rb_preflight.fenced)
    self.assertIsNone(rb_preflight.rehydrated_token_dict)
    self.assertIsNone(rb_preflight.prev_env_handle)
    self.assertLen(rb_preflight.prefix_steps, 5)

    # Boot restarted cluster (allocates orch_epoch=1 because store has legacy
    # attempt=1 trajectories) and roll back worker policy to pv=3, min_pv=2.
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        weight_sync_mode="none",
        trajectory_store=store,
        run_id=run_id,
        env_name=fake_sandbox_runtime.SIMULATED_SANDBOXED_ENV_NAME,
        env_config={
            "runtime": runtime,
            "run_id": run_id,
            "max_steps": 3,
        },
        min_turns=2,
    ) as harness:
      harness.orchestrator.bring_up_workers()
      engine = harness.orchestrator.engine
      assert engine is not None
      self.assertEqual(engine.orch_epoch, 1)

      async def _run_restarted():
        # Update worker staleness bounds to rollback state [min=2, cur=3].
        await harness.rollout_workers["rollout_0"].post_weight_sync(
            datatypes.WeightSyncRequest(policy_version=3, min_policy_version=2)
        )
        sampler = harness.samplers["rollout_0"]
        calls_before_done = sampler.sample_calls
        await engine.dispatch_rollout_requests([
            datatypes.RolloutRequest(
                request_id="req_p_done_r1",
                prompt="solve parity",
                prompt_id="p_done",
                group_index=0,
                target_policy_version=3,
                resume=True,
            )
        ])
        done_items = await engine.poll_rollouts(timeout_s=15.0)
        self.assertEqual(sampler.sample_calls, calls_before_done)

        await engine.dispatch_rollout_requests([
            datatypes.RolloutRequest(
                request_id="req_p_incomp_r1",
                prompt="solve parity",
                prompt_id="p_incomp",
                group_index=0,
                target_policy_version=3,
                resume=True,
            ),
            datatypes.RolloutRequest(
                request_id="req_p_rb_r1",
                prompt="solve parity",
                prompt_id="p_rb",
                group_index=0,
                target_policy_version=3,
                resume=True,
            ),
        ])
        resumed_items: list[datatypes.TrajectoryItem] = []
        deadline = time.monotonic() + 30.0
        while len(resumed_items) < 2:
          remaining = deadline - time.monotonic()
          if remaining <= 0:
            self.fail(
                "Timed out waiting for 2 resumed items; got"
                f" {[it.prompt_id for it in resumed_items]}"
            )
          resumed_items.extend(
              await engine.poll_rollouts(timeout_s=min(remaining, 5.0))
          )
        await engine.close()
        return done_items[0], {it.prompt_id: it for it in resumed_items}

      done_item, resumed_by_pid = asyncio.run(_run_restarted())

    # Exact token + reward parity across all 3 paths vs clean no-fault baseline!
    for pid, item in (
        ("p_done", done_item),
        ("p_incomp", resumed_by_pid["p_incomp"]),
        ("p_rb", resumed_by_pid["p_rb"]),
    ):
      with self.subTest(prompt_id=pid):
        self.assertTrue(item.is_valid)
        self.assertEqual(item.traj["trajectory_reward"], baseline["reward"])
        np.testing.assert_array_equal(
            item.traj["prompt_tokens"], baseline["prompt_tokens"]
        )
        np.testing.assert_array_equal(
            item.traj["conversation_tokens"], baseline["conversation_tokens"]
        )
        np.testing.assert_array_equal(
            item.traj["conversation_masks"], baseline["conversation_masks"]
        )

    # Verify p_incomp took Rung A live takeover and inherited 3 prefix steps.
    self.assertEqual(sb_incomp.lease_attempt, 1_000_001)
    self.assertEqual(
        runtime.last_recover_rung_by_traj.get("traj_p_incomp_g0"),
        "live_takeover",
    )
    self.assertEqual(
        store.get_attempt_caps("traj_p_incomp_g0", 1_000_001), [(1, 3)]
    )

    # Rollback trajectory p_rb replaced future pv=4 turn with pv=3 via Rung B
    # snapshot_restore and did NOT reuse sb_rb (lease_attempt stayed 1).
    self.assertEqual(resumed_by_pid["p_rb"].traj["policy_versions"], [2, 3, 3])
    self.assertEqual(
        runtime.last_recover_rung_by_traj.get("traj_p_rb_g0"),
        "snapshot_restore",
    )
    self.assertEqual(
        store.get_attempt_caps("traj_p_rb_g0", 1_000_001), [(1, 5)]
    )
    self.assertEqual(sb_rb.lease_attempt, 1)
    self.assertFalse(sb_rb.alive)
    self.assertEqual(runtime.active_sandbox_count(), 0)
    self.assertEmpty(store.step_overwrites)

  def test_parity02_rung_a_b_c_and_clean_baseline_equivalence(self):
    """Same trajectory across Rung A, B, C, and baseline yields identical state."""

    def _run_mode(
        mode: str, baseline_steps: Sequence[Any] | None = None
    ) -> dict[str, Any]:
      store = sim_cluster.TrackingTrajectoryStore()
      runtime = fake_sandbox_runtime.FakeSandboxRuntime()
      run_id = f"run_equiv_{mode}"
      with fake_cluster.FakeClusterHarness(
          num_rollout_workers=1,
          weight_sync_mode="none",
          trajectory_store=store,
          run_id=run_id,
          env_name=fake_sandbox_runtime.SIMULATED_SANDBOXED_ENV_NAME,
          env_config={
              "runtime": runtime,
              "run_id": run_id,
              "max_steps": 3,
          },
          min_turns=2,
      ) as harness:
        harness.orchestrator.bring_up_workers()
        engine = harness.orchestrator.engine
        assert engine is not None

        if mode != "baseline":
          assert baseline_steps is not None
          # Seed exact 1-turn prefix matching baseline turn 0 on attempt=1,
          # then inject the fault corresponding to Rung A / B / C.
          traj_id = "traj_p_eq_g0"
          act0 = str(baseline_steps[1].extra["raw_action"])
          env1 = fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
              runtime=runtime,
              run_id=run_id,
              traj_id=traj_id,
              own_attempt=1,
              max_steps=3,
          )
          env1.reset()
          _, _, _, info0 = env1.step(act0)
          sb1 = runtime.list_sandboxes(run_id=run_id, traj_id=traj_id)[0]
          meta1 = _make_tunix_meta(
              traj_id,
              attempt=1,
              status="RUNNING",
              env_handle=sb1.to_handle(),
          )
          for sid in range(3):
            st = baseline_steps[sid]
            if sid == 2:
              st = st.model_copy(update={"extra": dict(info0)})
            store.add_step(st, meta1)
          if mode == "rung_b":
            sb1.status = "deleted"
          elif mode == "rung_c":
            sb1.status = "deleted"
            for snap in runtime.snapshots.values():
              snap.fail_503 = True

        captured_rungs: list[str] = []
        captured_hashes: list[str] = []
        orig_close = fake_sandbox_runtime.SimulatedSandboxedTaskEnv.close
        sampler = harness.samplers["rollout_0"]
        orig_sample_single = sampler._sample_single
        next_turn = [0 if mode == "baseline" else 1]

        def _det_sample_single(req):
          resp = orig_sample_single(req)
          t = next_turn[0]
          next_turn[0] += 1
          return dataclasses.replace(resp, text=f"write:turn_{t}")

        sampler._sample_single = _det_sample_single

        def _capture_close(env_self):
          if env_self.last_recover_rung is not None:
            captured_rungs.append(env_self.last_recover_rung)
          if env_self._sandbox is not None:
            captured_hashes.append(env_self._sandbox.fs_state_hash)
          orig_close(env_self)

        async def _go():
          req = datatypes.RolloutRequest(
              request_id=f"req_eq_{mode}",
              prompt="solve eq",
              prompt_id="p_eq",
              group_index=0,
              orch_epoch=0,
              rollout_attempt=0 if mode == "baseline" else 1,
              resume=(mode != "baseline"),
          )
          with mock.patch.object(
              fake_sandbox_runtime.SimulatedSandboxedTaskEnv,
              "close",
              _capture_close,
          ):
            await engine.dispatch_rollout_requests([req])
            items = await engine.poll_rollouts(timeout_s=15.0)
          await engine.close()
          return items[0]

        item = asyncio.run(_go())
        self.assertEqual(runtime.active_sandbox_count(), 0)
        stored = store.get_trajectories(["traj_p_eq_g0"])["traj_p_eq_g0"]
        return {
            "item": item,
            "rungs": captured_rungs,
            "final_hash": captured_hashes[-1],
            "steps": stored.steps,
        }

    res_base = _run_mode("baseline")
    res_a = _run_mode("rung_a", res_base["steps"])
    res_b = _run_mode("rung_b", res_base["steps"])
    res_c = _run_mode("rung_c", res_base["steps"])
    self.assertEqual(res_a["rungs"], ["live_takeover"])
    self.assertEqual(res_b["rungs"], ["snapshot_restore"])
    self.assertEqual(res_c["rungs"], ["action_replay"])

    # Rung A, B, C, and clean baseline all produce bit-identical fs_state_hash,
    # token stream, and reward!
    for other_name, other in (
        ("rung_a", res_a),
        ("rung_b", res_b),
        ("rung_c", res_c),
    ):
      with self.subTest(rung=other_name):
        self.assertEqual(other["final_hash"], res_base["final_hash"])
        self.assertEqual(
            other["item"].traj["trajectory_reward"],
            res_base["item"].traj["trajectory_reward"],
        )
        np.testing.assert_array_equal(
            other["item"].traj["prompt_tokens"],
            res_base["item"].traj["prompt_tokens"],
        )
        np.testing.assert_array_equal(
            other["item"].traj["conversation_tokens"],
            res_base["item"].traj["conversation_tokens"],
        )
        np.testing.assert_array_equal(
            other["item"].traj["conversation_masks"],
            res_base["item"].traj["conversation_masks"],
        )

  def test_parity03_non_trajectory_store_checkpoint_and_dispatch_window(self):
    """trajectory_store=None clean run vs crash+restart + worker failure parity."""
    dataset = [
        {"prompt": f"prompt_{i}", "prompt_id": f"pid_{i}"} for i in range(4)
    ]

    def _run_all(*, crash_after_step: int | None) -> dict[str, Any]:
      step = 0
      policy_version = 0
      saved_ckpt_meta: dict[str, Any] | None = None
      trained_pids: list[str] = []

      async def _run_segment(
          *,
          start_step: int,
          ckpt_meta: dict[str, Any] | None,
          stop_at_step: int | None,
          fail_worker_on_step: int | None,
      ) -> tuple[int, int, dict[str, Any] | None]:
        nonlocal step, policy_version
        step = start_step
        policy_version = start_step
        dw = dispatch_window.DispatchWindow(
            max_staleness=1,
            next_batch_fn=lambda: step,
            full_batch_size=1,
            out_of_order_resume=True,
        )
        if ckpt_meta is not None:
          self.assertTrue(dw.restore_checkpoint_metadata(ckpt_meta))

        with fake_cluster.FakeClusterHarness(
            num_rollout_workers=2,
            weight_sync_mode="none",
            trajectory_store=None,
            fault_tolerance_config=datatypes.FaultToleranceConfig(
                enabled=True, max_task_retries=2, poll_retry_budget_s=0.3
            ),
        ) as harness:
          harness.orchestrator.bring_up_workers()
          engine = harness.orchestrator.engine
          assert engine is not None
          last_ckpt: dict[str, Any] | None = ckpt_meta

          for item in dataset[dw.dataset_skip_count :]:
            if not await dw.admit(item["prompt_id"]):
              continue
            if fail_worker_on_step == step:
              harness.stop_worker_server("rollout_0", grace=0.0)
            await engine.dispatch_rollouts(
                [item], num_generations=1, policy_version=policy_version
            )
            completed = await engine.poll_rollouts(timeout_s=15.0)
            self.assertLen(completed, 1)
            self.assertTrue(completed[0].is_valid)
            trained_pids.append(str(completed[0].prompt_id))
            last_ckpt = {
                "step": step + 1,
                "policy_version": policy_version + 1,
                **dw.checkpoint_metadata([completed]),
            }
            dw.record_committed_groups([completed])
            step += 1
            policy_version += 1
            dw.release()
            if stop_at_step is not None and step >= stop_at_step:
              break

          await engine.close()
          return step, policy_version, last_ckpt

      if crash_after_step is None:
        final_step, final_pv, final_ckpt = asyncio.run(
            _run_segment(
                start_step=0,
                ckpt_meta=None,
                stop_at_step=None,
                fail_worker_on_step=None,
            )
        )
      else:
        s1, _, saved_ckpt_meta = asyncio.run(
            _run_segment(
                start_step=0,
                ckpt_meta=None,
                stop_at_step=crash_after_step,
                fail_worker_on_step=None,
            )
        )
        assert saved_ckpt_meta is not None
        final_step, final_pv, final_ckpt = asyncio.run(
            _run_segment(
                start_step=s1,
                ckpt_meta=saved_ckpt_meta,
                stop_at_step=None,
                fail_worker_on_step=crash_after_step,
            )
        )
      assert final_ckpt is not None
      return {
          "step": final_step,
          "policy_version": final_pv,
          "trained_pids": trained_pids,
          "committed_prompt_ids": final_ckpt["committed_prompt_ids"],
      }

    clean = _run_all(crash_after_step=None)
    restarted = _run_all(crash_after_step=2)
    self.assertEqual(restarted["step"], clean["step"])
    self.assertEqual(restarted["policy_version"], clean["policy_version"])
    self.assertEqual(
        restarted["committed_prompt_ids"], clean["committed_prompt_ids"]
    )
    self.assertEqual(restarted["trained_pids"], clean["trained_pids"])
    self.assertLen(set(restarted["trained_pids"]), len(dataset))

  def test_parity04_standard_rl_program_full_closed_loop_recovery(self):
    """Full StandardRLProgram E2E: watermark, Goal 1/2, rollback & partial drop."""
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_parity04_closed_loop"
    prompts = [
        {"prompt": f"solve closed loop {i}", "prompt_id": f"p{i}"}
        for i in range(6)
    ]
    saved_ckpts: list[dict[str, Any]] = []

    def _attach_ckpt_store(
        trainer: Any, *, restored_ckpt: dict[str, Any] | None
    ) -> None:
      def _save(metadata=None, *, step=None, force=False):
        del step, force
        if isinstance(metadata, dict):
          saved_ckpts.append(dict(metadata))

      def _restore(*, step=None):
        del step
        return dict(restored_ckpt) if restored_ckpt is not None else {}

      trainer.save_checkpoint = _save
      trainer.restore_checkpoint = _restore

    # --- Segment 1: Run Step 0 cleanly (p0, p1) with real StandardRLProgram ---
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        weight_sync_mode="mock",
        trajectory_store=store,
        run_id=run_id,
        env_name=fake_sandbox_runtime.SIMULATED_SANDBOXED_ENV_NAME,
        env_config={
            "runtime": runtime,
            "run_id": run_id,
            "max_steps": 3,
        },
        min_turns=2,
    ) as h1:
      _attach_ckpt_store(h1.fake_trainer, restored_ckpt=None)
      prog1 = h1.build_program(
          prompts=prompts[:2],
          max_steps=1,
          num_generations=2,
          mini_batch_size=2,
          batch_size=2,
          max_staleness=0,
          sync_weights=True,
      )
      try:
        h1.orchestrator.run(prog1, bring_up=True)
      finally:
        prog1.close()

    self.assertLen(saved_ckpts, 1)
    ckpt_step0 = dict(saved_ckpts[0])
    # Even at max_staleness=0 (on-policy), watermark=2 and active traj_ids are
    # persisted and pruned to empty!
    self.assertEqual(ckpt_step0["global_step"], 1)
    self.assertEqual(ckpt_step0["policy_version"], 1)
    self.assertEqual(ckpt_step0["resume_skip_count"], 2)
    self.assertEqual(ckpt_step0["committed_prompt_ids"], [])
    self.assertEqual(ckpt_step0["committed_traj_ids"], [])

    # Grab real stored steps from traj_p0_g0 to seed pre-crash active state
    # above watermark=2 (p2, p3, p4).
    p0_stored = store.get_trajectories(["traj_p0_g0"])["traj_p0_g0"]
    act0 = str(p0_stored.steps[1].extra["raw_action"])
    act1 = str(p0_stored.steps[3].extra["raw_action"])
    act2 = str(p0_stored.steps[5].extra["raw_action"])

    def _with_pv(st: Any, pv: int) -> Any:
      new_extra = dict(st.extra) if st.extra else None
      if new_extra is not None and "policy_version" in new_extra:
        new_extra["policy_version"] = pv
      if st.source == trajectory_lib.Source.AGENT:
        return trajectory_types.TunixAgentStep.from_atif_step(st).model_copy(
            update={"policy_version": pv, "extra": new_extra}
        )
      return st.model_copy(update={"extra": new_extra})

    # 1. p2 (idx=2): Both g0, g1 SUCCEEDED at pv=1 -> Goal 1 0-worker
    #    Orchestrator short-circuit!
    for g in (0, 1):
      meta_p2 = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id=f"traj_p2_g{g}",
          attempt=1,
          prompt_id="p2",
          group_index=g,
          agent=trajectory_lib.Agent(name="sim_agent", version="1.0"),
          status="SUCCEEDED",
          total_reward=3.0,
          extra={"prompt_idx": 2, "prompt": "solve closed loop 2"},
      )
      for st in p0_stored.steps:
        if st.step_id > 0:
          st = _with_pv(st, 1)
        store.add_step(st, meta_p2)

    # 2. p3 (idx=3): g0 permanently dropped (partial-group poison-pill!),
    #    g1 RUNNING (1 turn) with fresh live sandbox sb_p3 -> Goal 2 priority
    #    dispatch of ONLY g1 claiming Rung A BEFORE p4 and p5!
    ckpt_step0["permanently_dropped_traj_ids"] = ["traj_p3_g0"]
    sb_p3 = runtime.create_sandbox(
        run_id=run_id, traj_id="traj_p3_g1", attempt=1
    )
    sb_p3.history = [act0]
    sb_p3.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb_p3.history)
    snap_p3 = runtime.upload_snapshot(
        traj_id="traj_p3_g1", attempt=1, at_step=2, history=sb_p3.history
    )
    p3_handle = {**sb_p3.to_handle(), "lease_expires_at": 1e18}
    meta_p3_g1 = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_p3_g1",
        attempt=1,
        prompt_id="p3",
        group_index=1,
        agent=trajectory_lib.Agent(name="sim_agent", version="1.0"),
        status="RUNNING",
        env_handle=p3_handle,
        extra={"prompt_idx": 3, "prompt": "solve closed loop 3"},
    )
    for sid in range(3):
      st = p0_stored.steps[sid]
      if st.source == trajectory_lib.Source.AGENT:
        st = _with_pv(st, 1)
      elif sid == 2:
        st = st.model_copy(
            update={
                "extra": {
                    "state_hash": sb_p3.fs_state_hash,
                    "snapshot_ref": snap_p3,
                }
            }
        )
      store.add_step(st, meta_p3_g1)

    # 3. p4 (idx=4): Both g0, g1 SUCCEEDED with future post-rollback turn pv=2
    #    + alive sandbox sb_p4 -> rollback to cur_pv=1 blocks Rung A, recovers
    #    via Rung B snapshot_restore, and replaces turn 2 with pv=1!
    sb_p4_by_g: dict[int, fake_sandbox_runtime.SandboxRecord] = {}
    for g in (0, 1):
      tid = f"traj_p4_g{g}"
      sb = runtime.create_sandbox(run_id=run_id, traj_id=tid, attempt=1)
      sb.history = [act0, act1, act2]
      sb.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb.history)
      sb_p4_by_g[g] = sb
      snap_t1 = runtime.upload_snapshot(
          traj_id=tid, attempt=1, at_step=4, history=[act0, act1]
      )
      hash_t1 = fake_sandbox_runtime.compute_state_hash([act0, act1])
      meta_p4 = trajectory_types.TunixTrajectoryMetadata(
          trajectory_id=tid,
          attempt=1,
          prompt_id="p4",
          group_index=g,
          agent=trajectory_lib.Agent(name="sim_agent", version="1.0"),
          status="SUCCEEDED",
          total_reward=3.0,
          env_handle={**sb.to_handle(), "lease_expires_at": 1e18},
          extra={"prompt_idx": 4, "prompt": "solve closed loop 4"},
      )
      for sid, st in enumerate(p0_stored.steps):
        if sid in (1, 2, 3):
          st = _with_pv(st, 1)
        elif sid == 4:
          st = st.model_copy(
              update={"extra": {"state_hash": hash_t1, "snapshot_ref": snap_t1}}
          )
        elif sid in (5, 6):
          st = _with_pv(st, 2)
        store.add_step(st, meta_p4)

    # --- Segment 2: Restart cluster & run StandardRLProgram steps 1..2 ---
    dispatched_tids_order: list[str] = []
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        weight_sync_mode="mock",
        trajectory_store=store,
        run_id=run_id,
        env_name=fake_sandbox_runtime.SIMULATED_SANDBOXED_ENV_NAME,
        env_config={
            "runtime": runtime,
            "run_id": run_id,
            "max_steps": 3,
        },
        min_turns=2,
    ) as h2:
      _attach_ckpt_store(h2.fake_trainer, restored_ckpt=ckpt_step0)
      h2.orchestrator.bring_up_workers()
      eng2 = h2.orchestrator.engine
      assert eng2 is not None
      self.assertEqual(eng2.orch_epoch, 1)

      orig_dispatch = eng2.dispatch_rollout_requests
      dispatched_pv_by_tid: dict[str, int] = {}
      orig_resume_attempt = store.resume_attempt
      p4_resumed_tids: set[str] = set()
      p4_resumed_lock = threading.Lock()
      p4_resumed = threading.Event()
      step1_p4_gate_acquired = {"ok": False}

      async def _track_dispatch(reqs):
        for r in reqs:
          dispatched_tids_order.append(r.traj_id)
          dispatched_pv_by_tid[r.traj_id] = int(r.target_policy_version)
        return await orig_dispatch(reqs)

      def _track_resume_attempt(
          metadata: trajectory_types.TunixTrajectoryMetadata,
          *,
          parent_attempt: int | None = None,
          keep_steps: int = 0,
      ) -> None:
        orig_resume_attempt(
            metadata, parent_attempt=parent_attempt, keep_steps=keep_steps
        )
        tid = str(metadata.trajectory_id)
        if tid in ("traj_p4_g0", "traj_p4_g1") and int(metadata.attempt) > 1:
          with p4_resumed_lock:
            p4_resumed_tids.add(tid)
            if len(p4_resumed_tids) == 2:
              p4_resumed.set()

      # Hold Step 1's trainer fwd_bwd until both p4 trajectories have passed
      # rollout_0 admission and committed resume_attempt at pv=1 so Step 1's
      # weight sync to pv=2 cannot race ahead of p4's preflight/truncation.
      orig_fwd_bwd = h2.fake_trainer.fwd_bwd
      step1_gate_seen = {"done": False}

      def _gated_fwd_bwd(batch):
        if not step1_gate_seen["done"]:
          step1_gate_seen["done"] = True
          step1_p4_gate_acquired["ok"] = p4_resumed.wait(timeout=10.0)
        return orig_fwd_bwd(batch)

      h2.fake_trainer.fwd_bwd = _gated_fwd_bwd  # type: ignore[method-assign]
      eng2.dispatch_rollout_requests = _track_dispatch  # type: ignore[method-assign]
      # max_staleness=1 admits batch 2 (p4, p5) alongside batch 1 at pv=1 so p4
      # recovers with cur_pv=1 and triggers rollback truncation of its pv=2
      # turn.
      prog2 = h2.build_program(
          prompts=prompts,
          max_steps=3,
          num_generations=2,
          mini_batch_size=2,
          batch_size=2,
          max_staleness=1,
          sync_weights=True,
      )
      try:
        store.resume_attempt = _track_resume_attempt  # type: ignore[method-assign]
        h2.orchestrator.run(prog2, bring_up=False)
      finally:
        p4_resumed.set()
        store.resume_attempt = orig_resume_attempt  # type: ignore[method-assign]
        prog2.close()

    self.assertTrue(step1_p4_gate_acquired["ok"])

    self.assertEqual(dispatched_pv_by_tid.get("traj_p4_g0"), 1)
    self.assertEqual(dispatched_pv_by_tid.get("traj_p4_g1"), 1)

    # Verify Goal 1 0-worker short-circuit (p2) + partial-group poison-pill
    # exclusion (traj_p3_g0) + watermark exclusion (p0, p1):
    for never_dispatched in (
        "traj_p0_g0",
        "traj_p0_g1",
        "traj_p1_g0",
        "traj_p1_g1",
        "traj_p2_g0",
        "traj_p2_g1",
        "traj_p3_g0",
    ):
      self.assertNotIn(never_dispatched, dispatched_tids_order)

    # Verify Goal 2 priority: traj_p3_g1 dispatched FIRST and claimed Rung A
    # live takeover (lease_attempt bumped to orch_epoch=1 -> 1_000_001)!
    self.assertEqual(dispatched_tids_order[0], "traj_p3_g1")
    self.assertEqual(sb_p3.lease_attempt, 1_000_001)
    self.assertEqual(
        runtime.last_recover_rung_by_traj.get("traj_p3_g1"), "live_takeover"
    )
    self.assertEqual(store.get_attempt_caps("traj_p3_g1", 1_000_001), [(1, 3)])

    # Verify rollback truncation on p4 hard-blocked Rung A (sb_p4 lease stayed
    # 1 and was swept dead), recovered via Rung B snapshot_restore with 5 kept
    # prefix steps, and replaced future pv=2 turn with pv=1!
    for g in (0, 1):
      tid = f"traj_p4_g{g}"
      self.assertEqual(sb_p4_by_g[g].lease_attempt, 1)
      self.assertFalse(sb_p4_by_g[g].alive)
      self.assertEqual(
          runtime.last_recover_rung_by_traj.get(tid), "snapshot_restore"
      )
      self.assertEqual(store.get_attempt_caps(tid, 1_000_001), [(1, 5)])
      stored_p4 = store.get_trajectories([tid])[tid]
      agent_pvs = [
          trajectory_types.TunixAgentStep.from_atif_step(s).policy_version
          for s in stored_p4.steps
          if s.source == trajectory_lib.Source.AGENT
      ]
      self.assertEqual(agent_pvs, [1, 1, 1])

    # Verify final checkpoint watermark advanced to 6 with empty active sets,
    # zero leaked sandboxes, and zero step overwrites!
    final_ckpt = saved_ckpts[-1]
    self.assertEqual(final_ckpt["global_step"], 3)
    self.assertEqual(final_ckpt["resume_skip_count"], 6)
    self.assertEqual(final_ckpt["committed_traj_ids"], [])
    self.assertEqual(final_ckpt["permanently_dropped_traj_ids"], [])
    self.assertEqual(runtime.active_sandbox_count(), 0)
    self.assertEmpty(store.step_overwrites)


if __name__ == "__main__":
  absltest.main()
