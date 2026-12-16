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

"""Tier 1 deterministic FaultGate recovery race, scheduling, and PV tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from concurrent import futures
import math
import threading
from typing import Any

from absl.testing import absltest
import numpy as np
from tunix.rl.agentic.environments import base_environment
from tunix.rl.common import datatypes
from tunix.rl.common import dispatch_window
from tunix.rl.infra.orchestrator import startup_recovery
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import episode_runner as episode_runner_lib
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.rollout import sampler as sampler_lib
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fake_sandbox_runtime
from tunix.tests.rl import fault_injection
from tunix.tests.rl import simulated_recovery_cluster as sim_cluster
from tunix.tests.rl import test_utils
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


def _make_tunix_meta(
    traj_id: str,
    *,
    attempt: int = 1,
    status: str = "RUNNING",
    prompt_id: str | None = None,
    group_index: int = 0,
    env_handle: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    total_reward: float | None = None,
) -> trajectory_types.TunixTrajectoryMetadata:
  return trajectory_types.TunixTrajectoryMetadata(
      trajectory_id=traj_id,
      attempt=attempt,
      prompt_id=prompt_id,
      group_index=group_index,
      agent=trajectory_lib.Agent(name="sim_agent", version="1.0"),
      status=status,
      env_handle=env_handle,
      extra=extra,
      total_reward=total_reward,
  )


def _seed_turn_steps(
    store: sim_cluster.TrackingTrajectoryStore,
    traj_id: str,
    *,
    attempt: int = 1,
    policy_versions: Sequence[int] = (0,),
    status: str = "RUNNING",
    prompt_id: str | None = None,
    group_index: int = 0,
    env_handle: dict[str, Any] | None = None,
    state_hash: str | None = None,
    extra: dict[str, Any] | None = None,
    include_arrays: bool = True,
) -> trajectory_types.TunixTrajectoryMetadata:
  """Seeds a valid Tunix trajectory prefix or completed episode into `store`."""
  meta = _make_tunix_meta(
      traj_id,
      attempt=attempt,
      status=status,
      prompt_id=prompt_id,
      group_index=group_index,
      env_handle=env_handle,
      extra=extra,
      total_reward=(
          float(len(policy_versions)) if status == "SUCCEEDED" else None
      ),
  )
  store.add_step(
      trajectory_types.TunixEnvStep(
          step_id=0,
          source=trajectory_lib.Source.USER,
          message="Solve task",
          env_tokens=(
              np.array([10, 11], dtype=np.int32) if include_arrays else None
          ),
      ),
      meta,
  )
  for idx, pv in enumerate(policy_versions):
    is_last = idx == len(policy_versions) - 1
    is_done = is_last and status == "SUCCEEDED"
    store.add_step(
        trajectory_types.TunixAgentStep(
            step_id=2 * idx + 1,
            source=trajectory_lib.Source.AGENT,
            message=f"write:t{idx}",
            assistant_tokens=(
                np.array([20 + idx, 21 + idx], dtype=np.int32)
                if include_arrays
                else None
            ),
            assistant_masks=(
                np.array([1, 1], dtype=np.int32) if include_arrays else None
            ),
            logprobs=(
                np.array([-0.1, -0.2], dtype=np.float32)
                if include_arrays
                else None
            ),
            policy_version=pv,
            extra={"raw_action": f"write:t{idx}"},
        ),
        meta,
    )
    env_extra: dict[str, Any] = {}
    if is_last and state_hash is not None:
      env_extra["state_hash"] = state_hash
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=2 * idx + 2,
            source=trajectory_lib.Source.SYSTEM,
            message=f"obs_{idx}",
            reward=1.0,
            done=is_done,
            env_tokens=(
                None
                if is_done or not include_arrays
                else np.array([30 + idx, 31 + idx], dtype=np.int32)
            ),
            env_masks=(
                None
                if is_done or not include_arrays
                else np.array([0, 0], dtype=np.int32)
            ),
            extra=env_extra or None,
        ),
        meta,
    )
  return meta


def _make_manager(
    *,
    store: sim_cluster.TrackingTrajectoryStore,
    env_factory: Callable[..., base_environment.BaseTaskEnv],
    partial_rollout: bool = True,
    drain_timeout_s: float = 0.05,
    episode_timeout: float = 600.0,
) -> tuple[manager_lib.RolloutManager, test_utils.MockBaseSamplerImpl]:
  """Builds a real `RolloutManager` backed by `MockBaseSamplerImpl`."""
  active_sampler = test_utils.MockBaseSamplerImpl(
      sampler_name="latency_test_sampler", default_delay=0.0
  )
  cfg = base_rollout.RolloutConfig(
      max_tokens_to_generate=16,
      return_logprobs=True,
      partial_rollout=partial_rollout,
      episode_timeout=episode_timeout,
  )
  mgr = manager_lib.RolloutManager(
      sampler=active_sampler,
      tokenizer=test_utils.MockTokenizer(),
      chat_parser=test_utils.MockChatParser(),
      env_factory=env_factory,
      agent_factory=test_utils.MockAgent,
      config=cfg,
      drain_timeout_s=drain_timeout_s,
      trajectory_store=store,
  )
  return mgr, active_sampler


class _GatedSandboxedEnv(fake_sandbox_runtime.SimulatedSandboxedTaskEnv):
  """`SimulatedSandboxedTaskEnv` that pauses at an optional `FaultGate`."""

  def __init__(
      self,
      *,
      recover_gate: fault_injection.FaultGate | None = None,
      acquire_before_gate: bool = False,
      closed_event: threading.Event | None = None,
      **kwargs: Any,
  ) -> None:
    super().__init__(**kwargs)
    self._recover_gate = recover_gate
    self._acquire_before_gate = acquire_before_gate
    self._closed_event = closed_event

  def recover(
      self,
      *,
      env_handle: dict[str, Any] | None,
      steps_prefix: Sequence[trajectory_lib.Step],
      own_attempt: int,
  ) -> base_environment.RecoverResult:
    if self._acquire_before_gate and self._sandbox is None:
      self._acquire_fresh(own_attempt)
    if self._recover_gate is not None:
      self._recover_gate.wait_sync(timeout=15.0)
    if self._acquire_before_gate:
      self._record_rung("clean_reset")
      return base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
          keep_steps=0,
          env_handle=self.env_handle,
          rung="clean_reset",
      )
    return super().recover(
        env_handle=env_handle,
        steps_prefix=steps_prefix,
        own_attempt=own_attempt,
    )

  def close(self) -> None:
    super().close()
    if self._closed_event is not None:
      self._closed_event.set()


class SimulatedRecoveryLatencyTest(absltest.TestCase):
  """Tier 1 deterministic latency, scheduling, and policy-version tests."""

  def test_ec1a_slow_env_recover_stale_floor_bump_during_weight_sync(self):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_ec1a"
    traj_id = "traj_p_ec1a_g0"

    sb1 = runtime.create_sandbox(run_id=run_id, traj_id=traj_id, attempt=1)
    sb1.history = ["write:t0"]
    sb1.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb1.history)
    _seed_turn_steps(
        store,
        traj_id,
        attempt=1,
        policy_versions=(0,),
        status="RUNNING",
        prompt_id="p_ec1a",
        env_handle={**sb1.to_handle(), "lease_expires_at": 1e18},
        state_hash=sb1.fs_state_hash,
    )

    recover_gate = fault_injection.FaultGate()
    gate_used = [False]

    def _env_factory(traj_id: str = traj_id, own_attempt: int = 1, **kw: Any):
      del kw
      gate = recover_gate if not gate_used[0] else None
      gate_used[0] = True
      return _GatedSandboxedEnv(
          runtime=runtime,
          run_id=run_id,
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=2,
          recover_gate=gate,
      )

    mgr, _ = _make_manager(
        store=store, env_factory=_env_factory, partial_rollout=True
    )

    async def _run() -> datatypes.TrajectoryItem:
      sync0 = sampler_lib.WeightSyncRequest(
          policy_version=1, min_policy_version=0
      )
      await mgr.pre_weight_sync(sync0)
      await mgr.weight_sync(sync0)
      await mgr.post_weight_sync(sync0)

      req = datatypes.RolloutRequest(
          request_id="req_ec1a_a2",
          prompt="Solve task",
          prompt_id="p_ec1a",
          group_index=0,
          orch_epoch=0,
          rollout_attempt=1,
          resume=True,
          target_policy_version=1,
      )
      gen_task = asyncio.create_task(mgr.generate(req))
      try:
        self.assertTrue(
            await asyncio.to_thread(recover_gate.entered.wait, 10.0)
        )
        # Advance weight sync while env.recover() is blocked, making pv=0 stale.
        sync_bump = sampler_lib.WeightSyncRequest(
            policy_version=3, min_policy_version=2
        )
        await mgr.pre_weight_sync(sync_bump)
        await mgr.weight_sync(sync_bump)
        await mgr.post_weight_sync(sync_bump)
      finally:
        recover_gate.release()
      res = await gen_task
      assert isinstance(res, datatypes.TrajectoryItem)
      return res

    item = asyncio.run(_run())
    self.assertTrue(item.is_valid)
    pvs = item.traj["policy_versions"]
    self.assertNotEmpty(pvs)
    self.assertTrue(all(pv >= 2 for pv in pvs), f"stale prefix leaked: {pvs}")
    self.assertEqual(pvs, [3, 3])
    # env.recover() succeeded via Rung A before post-recover freshness check
    # discarded the stale prefix and fell back to a clean reset.
    self.assertEqual(
        runtime.last_recover_rung_by_traj.get(traj_id), "live_takeover"
    )
    # Attempt 2 fell back to clean reset (no inherited ancestor caps).
    self.assertEmpty(store.get_attempt_caps(traj_id, 2))
    self.assertFalse(sb1.alive)
    sim_cluster.assert_recovery_invariants(
        store=store, sandbox_runtime=runtime, expected_traj_ids=[traj_id]
    )

  def test_ec1b_completed_rehydration_stale_floor_bump_during_store_read(self):
    read_gate = fault_injection.FaultGate()
    gate_armed = [True]

    class _GatedReadStore(sim_cluster.TrackingTrajectoryStore):

      def get_trajectories(
          self,
          trajectory_ids: Sequence[str],
          *,
          ignore_missing: bool = False,
          strict: bool = True,
          attempt: int | None = None,
      ):
        if gate_armed[0] and "traj_p_ec1b_g0" in trajectory_ids:
          gate_armed[0] = False
          read_gate.wait_sync(timeout=15.0)
        return super().get_trajectories(
            trajectory_ids,
            ignore_missing=ignore_missing,
            strict=strict,
            attempt=attempt,
        )

    store = _GatedReadStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_ec1b"
    traj_id = "traj_p_ec1b_g0"
    _seed_turn_steps(
        store,
        traj_id,
        attempt=1,
        policy_versions=(0,),
        status="SUCCEEDED",
        prompt_id="p_ec1b",
    )

    def _env_factory(traj_id: str = traj_id, own_attempt: int = 1, **kw: Any):
      del kw
      return fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
          runtime=runtime,
          run_id=run_id,
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=1,
      )

    mgr, sampler = _make_manager(
        store=store, env_factory=_env_factory, partial_rollout=True
    )

    async def _run() -> datatypes.TrajectoryItem:
      sync0 = sampler_lib.WeightSyncRequest(
          policy_version=1, min_policy_version=0
      )
      await mgr.pre_weight_sync(sync0)
      await mgr.weight_sync(sync0)
      await mgr.post_weight_sync(sync0)

      req = datatypes.RolloutRequest(
          request_id="req_ec1b_a2",
          prompt="Solve task",
          prompt_id="p_ec1b",
          group_index=0,
          orch_epoch=0,
          rollout_attempt=1,
          resume=True,
          target_policy_version=1,
      )
      gen_task = asyncio.create_task(mgr.generate(req))
      try:
        self.assertTrue(await asyncio.to_thread(read_gate.entered.wait, 10.0))
        # Bump min_policy_version=2 while Stage 1 get_trajectories is blocked.
        sync_bump = sampler_lib.WeightSyncRequest(
            policy_version=3, min_policy_version=2
        )
        await mgr.pre_weight_sync(sync_bump)
        await mgr.weight_sync(sync_bump)
        await mgr.post_weight_sync(sync_bump)
      finally:
        read_gate.release()
      res = await gen_task
      assert isinstance(res, datatypes.TrajectoryItem)
      return res

    item = asyncio.run(_run())
    self.assertTrue(item.is_valid)
    # Stale completed trajectory was NOT short-circuited: sampler ran at pv=3.
    self.assertGreater(sampler.sample_calls, 0)
    self.assertEqual(item.traj["policy_versions"], [3])
    self.assertEqual(store.get_attempt_ids(traj_id), [1, 2])
    sim_cluster.assert_recovery_invariants(
        store=store, sandbox_runtime=runtime, expected_traj_ids=[traj_id]
    )

  def test_ec1c_non_monotonic_prefix_fallback_and_live_multiturn_resume(self):
    # (a) Non-monotonic stored prefix [pv=3, pv=2] falls back to clean reset.
    store_a = sim_cluster.TrackingTrajectoryStore()
    runtime_a = fake_sandbox_runtime.FakeSandboxRuntime()
    traj_a = "traj_p_nonmono_g0"
    _seed_turn_steps(
        store_a,
        traj_a,
        attempt=1,
        policy_versions=(3, 2),
        status="RUNNING",
        prompt_id="p_nonmono",
    )

    def _env_factory_a(traj_id: str = traj_a, own_attempt: int = 1, **kw: Any):
      del kw
      return fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
          runtime=runtime_a,
          run_id="run_ec1c_a",
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=2,
      )

    mgr_a, _ = _make_manager(store=store_a, env_factory=_env_factory_a)

    async def _run_a() -> datatypes.TrajectoryItem:
      sync = sampler_lib.WeightSyncRequest(
          policy_version=4, min_policy_version=1
      )
      await mgr_a.pre_weight_sync(sync)
      await mgr_a.weight_sync(sync)
      await mgr_a.post_weight_sync(sync)
      req = datatypes.RolloutRequest(
          request_id="req_nonmono_a2",
          prompt="Solve task",
          prompt_id="p_nonmono",
          group_index=0,
          orch_epoch=0,
          rollout_attempt=1,
          resume=True,
          target_policy_version=4,
      )
      res = await mgr_a.generate(req)
      assert isinstance(res, datatypes.TrajectoryItem)
      return res

    item_a = asyncio.run(_run_a())
    self.assertEqual(item_a.traj["policy_versions"], [4, 4])
    self.assertEmpty(store_a.get_attempt_caps(traj_a, 2))
    sim_cluster.assert_recovery_invariants(
        store=store_a, sandbox_runtime=runtime_a, expected_traj_ids=[traj_a]
    )

    # (b) Multi-turn resume across live post_weight_sync: Turn 0 @ v1 ->
    # crash -> WeightSync v2 (min_pv=1) -> Turn 1 @ v2 -> [1, 2].
    store_b = sim_cluster.TrackingTrajectoryStore()
    runtime_b = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id_b = "run_ec1c_b"
    traj_b = "traj_p_mono_g0"
    sb_b = runtime_b.create_sandbox(run_id=run_id_b, traj_id=traj_b, attempt=1)
    sb_b.history = ["write:t0"]
    sb_b.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb_b.history)
    _seed_turn_steps(
        store_b,
        traj_b,
        attempt=1,
        policy_versions=(1,),
        status="RUNNING",
        prompt_id="p_mono",
        env_handle={**sb_b.to_handle(), "lease_expires_at": 1e18},
        state_hash=sb_b.fs_state_hash,
    )

    def _env_factory_b(traj_id: str = traj_b, own_attempt: int = 1, **kw: Any):
      del kw
      return fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
          runtime=runtime_b,
          run_id=run_id_b,
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=2,
      )

    mgr_b, _ = _make_manager(store=store_b, env_factory=_env_factory_b)

    async def _run_b() -> datatypes.TrajectoryItem:
      sync2 = sampler_lib.WeightSyncRequest(
          policy_version=2, min_policy_version=1
      )
      await mgr_b.pre_weight_sync(sync2)
      await mgr_b.weight_sync(sync2)
      await mgr_b.post_weight_sync(sync2)
      req = datatypes.RolloutRequest(
          request_id="req_mono_a2",
          prompt="Solve task",
          prompt_id="p_mono",
          group_index=0,
          orch_epoch=0,
          rollout_attempt=1,
          resume=True,
          target_policy_version=2,
      )
      res = await mgr_b.generate(req)
      assert isinstance(res, datatypes.TrajectoryItem)
      return res

    item_b = asyncio.run(_run_b())
    self.assertEqual(item_b.traj["policy_versions"], [1, 2])
    self.assertEqual(store_b.get_attempt_caps(traj_b, 2), [(1, 3)])
    self.assertEqual(
        runtime_b.last_recover_rung_by_traj.get(traj_b), "live_takeover"
    )
    sim_cluster.assert_recovery_invariants(
        store=store_b, sandbox_runtime=runtime_b, expected_traj_ids=[traj_b]
    )

  def test_ec1d_dynamic_window_shift_during_multistep_startup_recovery(self):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_ec1d"
    # Seed 4 prompts @ pv=1: p0 SUCCEEDED, p1 RUNNING (Goal 2), p2 SUCCEEDED
    # (for orchestrator-side window-shift re-dispatch), p3 TIMEOUT.
    _seed_turn_steps(
        store,
        "traj_p0_g0",
        attempt=1,
        policy_versions=(1,),
        status="SUCCEEDED",
        prompt_id="p0",
        extra={"prompt_idx": 0, "prompt": "Solve p0"},
    )
    _seed_turn_steps(
        store,
        "traj_p2_g0",
        attempt=1,
        policy_versions=(1,),
        status="SUCCEEDED",
        prompt_id="p2",
        extra={"prompt_idx": 2, "prompt": "Solve p2"},
    )
    _seed_turn_steps(
        store,
        "traj_p3_g0",
        attempt=1,
        policy_versions=(1,),
        status="TIMEOUT",
        prompt_id="p3",
        extra={"prompt_idx": 3, "prompt": "Solve p3"},
    )
    sb_p1 = runtime.create_sandbox(
        run_id=run_id, traj_id="traj_p1_g0", attempt=1
    )
    sb_p1.history = ["write:t0"]
    sb_p1.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb_p1.history)
    _seed_turn_steps(
        store,
        "traj_p1_g0",
        attempt=1,
        policy_versions=(1,),
        status="RUNNING",
        prompt_id="p1",
        env_handle={**sb_p1.to_handle(), "lease_expires_at": 1e18},
        state_hash=sb_p1.fs_state_hash,
        extra={"prompt_idx": 1, "prompt": "Solve p1"},
    )

    # Plan recovery at cur_pv=1, min_pv=1.
    plan = startup_recovery.plan_startup_recovery(
        store,
        cur_policy_version=1,
        min_policy_version=1,
        num_generations=1,
        resume_skip_count=0,
    )
    self.assertEqual(set(plan.completed_prompt_ids), {"p0", "p2"})
    self.assertEqual(plan.priority_prompt_ids, ("p1",))
    self.assertEqual(plan.timeout_traj_ids, ("traj_p3_g0",))

    # Goal 1 rehydrates p0/p2 at pv=1 and commits Step 1 -> policy_version and
    # min_policy_version shift to 2 BEFORE p2/p3 partition and p1 executes!
    rehydrated, demoted = startup_recovery.rehydrate_completed_items(
        store, plan.complete_traj_ids, require_logprobs=True
    )
    self.assertEmpty(demoted)
    self.assertIn("traj_p0_g0", rehydrated)
    self.assertIn("traj_p2_g0", rehydrated)

    # Orchestrator-side freshness filter under shifted window [2, 2]: stale
    # rehydrated p2 and stale TIMEOUT p3 MUST be re-dispatched, not enqueued!
    enq_p2, _, reqs_p2 = startup_recovery.partition_prompt_generations(
        prompt_id="p2",
        num_generations=1,
        policy_version=2,
        plan=plan,
        base_meta={"prompt_idx": 2},
        tagged_dataset_item=None,
        prompt_idx=2,
        prompt_text="Solve p2",
        rehydrated=rehydrated,
        dropped_tids=(),
        deferred_set=(),
        default_max_response_length=None,
        stage_routed_experts=False,
        min_policy_version=2,
        max_policy_version=2,
    )
    self.assertEmpty(enq_p2)
    self.assertLen(reqs_p2, 1)

    enq_p3, _, reqs_p3 = startup_recovery.partition_prompt_generations(
        prompt_id="p3",
        num_generations=1,
        policy_version=2,
        plan=plan,
        base_meta={"prompt_idx": 3},
        tagged_dataset_item=None,
        prompt_idx=3,
        prompt_text="Solve p3",
        rehydrated=rehydrated,
        dropped_tids=(),
        deferred_set=(),
        default_max_response_length=None,
        stage_routed_experts=False,
        min_policy_version=2,
        max_policy_version=2,
    )
    self.assertEmpty(enq_p3)
    self.assertLen(reqs_p3, 1)

    _, _, reqs = startup_recovery.partition_prompt_generations(
        prompt_id="p1",
        num_generations=1,
        policy_version=2,
        plan=plan,
        base_meta={"prompt_idx": 1},
        tagged_dataset_item=None,
        prompt_idx=1,
        prompt_text="Solve p1",
        rehydrated=rehydrated,
        dropped_tids=(),
        deferred_set=(),
        default_max_response_length=None,
        stage_routed_experts=False,
        min_policy_version=2,
        max_policy_version=2,
    )
    self.assertLen(reqs, 1)
    p1_req = reqs[0]
    p1_req.rollout_attempt = 1  # Next attempt (packed=2).

    def _env_factory(
        traj_id: str = "traj_p1_g0", own_attempt: int = 1, **kw: Any
    ):
      del kw
      return fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
          runtime=runtime,
          run_id=run_id,
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=2,
      )

    mgr, _ = _make_manager(store=store, env_factory=_env_factory)

    async def _run_shifted() -> datatypes.TrajectoryItem:
      # Dynamic window shift: worker now at pv=2, min_pv=2.
      sync2 = sampler_lib.WeightSyncRequest(
          policy_version=2, min_policy_version=2
      )
      await mgr.pre_weight_sync(sync2)
      await mgr.weight_sync(sync2)
      await mgr.post_weight_sync(sync2)
      res = await mgr.generate(p1_req)
      assert isinstance(res, datatypes.TrajectoryItem)
      return res

    item = asyncio.run(_run_shifted())
    self.assertTrue(item.is_valid)
    # p1's pv=1 prefix is now < min_pv=2 -> clean reset at pv=2!
    self.assertEqual(item.traj["policy_versions"], [2, 2])
    self.assertEmpty(store.get_attempt_caps("traj_p1_g0", 2))
    sim_cluster.assert_recovery_invariants(
        store=store,
        sandbox_runtime=runtime,
        expected_traj_ids=["traj_p0_g0", "traj_p1_g0"],
    )

  def test_ec2_concurrent_slow_env_recover_does_not_block_event_loop(self):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_ec2"
    num_resumed = 12
    num_fresh = 8
    gates: dict[str, fault_injection.FaultGate] = {}

    for i in range(num_resumed):
      pid = f"p_res_{i}"
      tid = f"traj_{pid}_g0"
      sb = runtime.create_sandbox(run_id=run_id, traj_id=tid, attempt=1)
      sb.history = ["write:t0"]
      sb.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb.history)
      _seed_turn_steps(
          store,
          tid,
          attempt=1,
          policy_versions=(1,),
          status="RUNNING",
          prompt_id=pid,
          env_handle={**sb.to_handle(), "lease_expires_at": 1e18},
          state_hash=sb.fs_state_hash,
      )
      gates[tid] = fault_injection.FaultGate()

    def _env_factory(traj_id: str = "traj_0", own_attempt: int = 1, **kw: Any):
      del kw
      return _GatedSandboxedEnv(
          runtime=runtime,
          run_id=run_id,
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=2,
          recover_gate=gates.get(traj_id),
      )

    mgr, _ = _make_manager(store=store, env_factory=_env_factory)

    async def _run() -> list[datatypes.TrajectoryItem]:
      resumed_reqs = [
          datatypes.RolloutRequest(
              request_id=f"req_res_{i}",
              prompt=f"Solve res {i}",
              prompt_id=f"p_res_{i}",
              group_index=0,
              orch_epoch=0,
              rollout_attempt=1,
              resume=True,
              target_policy_version=1,
          )
          for i in range(num_resumed)
      ]
      fresh_reqs = [
          datatypes.RolloutRequest(
              request_id=f"req_fresh_{j}",
              prompt=f"Solve fresh {j}",
              prompt_id=f"p_fresh_{j}",
              group_index=0,
              orch_epoch=0,
              rollout_attempt=0,
              resume=False,
              target_policy_version=1,
          )
          for j in range(num_fresh)
      ]
      # Size the loop executor explicitly to isolate RolloutManager's asyncio
      # scheduling from default-executor thread count on low-vCPU CI hosts.
      loop = asyncio.get_running_loop()
      pool = futures.ThreadPoolExecutor(
          max_workers=num_resumed + num_fresh + 4
      )
      loop.set_default_executor(pool)
      resumed_tasks = [
          asyncio.create_task(mgr.generate(r)) for r in resumed_reqs
      ]
      fresh_results: list[Any] = []
      resumed_results: list[Any] = []
      try:
        try:
          # Poll gate flags directly on the loop until all 12 tasks have
          # entered env.recover() on executor threads.
          for _ in range(1000):
            if all(g.entered.is_set() for g in gates.values()):
              break
            await asyncio.sleep(0.01)
          self.assertTrue(all(g.entered.is_set() for g in gates.values()))
          # Fresh prompts complete without waiting on blocked env.recover().
          fresh_results = list(
              await asyncio.wait_for(
                  asyncio.gather(*(mgr.generate(r) for r in fresh_reqs)),
                  timeout=10.0,
              )
          )
          self.assertLen(fresh_results, num_fresh)
          self.assertTrue(all(not t.done() for t in resumed_tasks))
        finally:
          for g in gates.values():
            g.release()
        resumed_results = list(
            await asyncio.wait_for(
                asyncio.gather(*resumed_tasks), timeout=15.0
            )
        )
      except BaseException:
        for t in resumed_tasks:
          if not t.done():
            t.cancel()
        await asyncio.gather(*resumed_tasks, return_exceptions=True)
        raise
      finally:
        pool.shutdown(wait=True)
      all_res = fresh_results + resumed_results
      return [r for r in all_res if isinstance(r, datatypes.TrajectoryItem)]

    items = asyncio.run(_run())
    self.assertLen(items, num_resumed + num_fresh)
    self.assertLen({it.prompt_id for it in items}, num_resumed + num_fresh)
    self.assertTrue(all(it.is_valid for it in items))
    for i in range(num_resumed):
      tid = f"traj_p_res_{i}_g0"
      self.assertEqual(
          runtime.last_recover_rung_by_traj.get(tid), "live_takeover"
      )
      self.assertEqual(store.get_attempt_caps(tid, 2), [(1, 3)])
    sim_cluster.assert_recovery_invariants(
        store=store,
        sandbox_runtime=runtime,
        expected_traj_ids=[f"traj_p_res_{i}_g0" for i in range(num_resumed)]
        + [f"traj_p_fresh_{j}_g0" for j in range(num_fresh)],
    )

  def test_ec3_env_recover_timeout_fallback_and_deferred_close_cleanup(self):
    # (a) Hung env.recover() times out -> falls back to clean reset and closes
    #     the abandoned sandbox once unblocked.
    store_a = sim_cluster.TrackingTrajectoryStore()
    runtime_a = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id_a = "run_ec3_a"
    traj_a = "traj_p_ec3a_g0"
    _seed_turn_steps(
        store_a, traj_a, attempt=1, policy_versions=(1,), status="RUNNING"
    )
    hung_gate_a = fault_injection.FaultGate()
    closed_a = threading.Event()
    hung_env_a = _GatedSandboxedEnv(
        runtime=runtime_a,
        run_id=run_id_a,
        traj_id=traj_a,
        own_attempt=2,
        max_steps=1,
        recover_gate=hung_gate_a,
        acquire_before_gate=True,
        closed_event=closed_a,
    )
    req_a = datatypes.RolloutRequest(
        request_id="req_ec3a_a2",
        prompt="Solve",
        prompt_id="p_ec3a",
        group_index=0,
        orch_epoch=0,
        rollout_attempt=1,
        resume=True,
        target_policy_version=1,
    )
    runner_a = episode_runner_lib.EpisodeRunner(
        traj_id=traj_a,
        request=req_a,
        sampler=test_utils.MockBaseSamplerImpl(
            sampler_name="ec3_sampler", default_delay=0.0
        ),
        env_client=hung_env_a,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(return_logprobs=True),
        trajectory_store=store_a,
        recover_timeout_s=1.0,
        env_reset_factory=lambda: fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
            runtime=runtime_a,
            run_id=run_id_a,
            traj_id=traj_a,
            own_attempt=2,
            max_steps=1,
        ),
    )

    async def _run_a() -> datatypes.TrajectoryItem:
      # Pre-warm the default executor so thread startup cannot race timeout.
      await asyncio.to_thread(lambda: None)
      try:
        res = await runner_a.run_episode()
        assert isinstance(res, datatypes.TrajectoryItem)
        # Hung env is NOT closed yet while recover() is still blocked.
        self.assertTrue(hung_gate_a.entered.is_set())
        self.assertFalse(closed_a.is_set())
        self.assertEqual(runtime_a.active_sandbox_count(), 1)
        return res
      finally:
        hung_gate_a.release()

    item_a = asyncio.run(_run_a())
    self.assertTrue(item_a.is_valid)
    self.assertTrue(closed_a.wait(timeout=5.0))
    sim_cluster.assert_recovery_invariants(
        store=store_a, sandbox_runtime=runtime_a, expected_traj_ids=[traj_a]
    )

    # (b) Worker shutdown / event-loop close before hung env.recover() unblocks
    #     still closes the abandoned sandbox with 0 leaked handles.
    store_b = sim_cluster.TrackingTrajectoryStore()
    runtime_b = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id_b = "run_ec3_b"
    traj_b = "traj_p_ec3b_g0"
    _seed_turn_steps(
        store_b, traj_b, attempt=1, policy_versions=(1,), status="RUNNING"
    )
    hung_gate_b = fault_injection.FaultGate()
    closed_b = threading.Event()
    hung_env_b = _GatedSandboxedEnv(
        runtime=runtime_b,
        run_id=run_id_b,
        traj_id=traj_b,
        own_attempt=2,
        max_steps=1,
        recover_gate=hung_gate_b,
        acquire_before_gate=True,
        closed_event=closed_b,
    )
    req_b = datatypes.RolloutRequest(
        request_id="req_ec3b_a2",
        prompt="Solve",
        prompt_id="p_ec3b",
        group_index=0,
        orch_epoch=0,
        rollout_attempt=1,
        resume=True,
        target_policy_version=1,
    )
    runner_b = episode_runner_lib.EpisodeRunner(
        traj_id=traj_b,
        request=req_b,
        sampler=test_utils.MockBaseSamplerImpl(
            sampler_name="ec3b_sampler", default_delay=0.0
        ),
        env_client=hung_env_b,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(return_logprobs=True),
        trajectory_store=store_b,
        recover_timeout_s=1.0,
        env_reset_factory=lambda: fake_sandbox_runtime.SimulatedSandboxedTaskEnv(
            runtime=runtime_b,
            run_id=run_id_b,
            traj_id=traj_b,
            own_attempt=2,
            max_steps=1,
        ),
    )
    loop = asyncio.new_event_loop()
    pool_b = futures.ThreadPoolExecutor(max_workers=2)
    loop.set_default_executor(pool_b)
    try:
      try:
        loop.run_until_complete(asyncio.to_thread(lambda: None))
        res_b = loop.run_until_complete(runner_b.run_episode())
        self.assertIsInstance(res_b, datatypes.TrajectoryItem)
      finally:
        loop.close()
      self.assertTrue(hung_gate_b.entered.is_set())
      self.assertFalse(closed_b.is_set())
      self.assertEqual(runtime_b.active_sandbox_count(), 1)
    finally:
      hung_gate_b.release()
      pool_b.shutdown(wait=True)
    self.assertTrue(closed_b.wait(timeout=5.0))
    sim_cluster.assert_recovery_invariants(
        store=store_b, sandbox_runtime=runtime_b, expected_traj_ids=[traj_b]
    )

  def test_ec4_drain_and_pause_during_inflight_env_recover(self):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_ec4"
    traj_id = "traj_p_ec4_g0"
    sb1 = runtime.create_sandbox(run_id=run_id, traj_id=traj_id, attempt=1)
    sb1.history = ["write:t0"]
    sb1.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb1.history)
    _seed_turn_steps(
        store,
        traj_id,
        attempt=1,
        policy_versions=(1,),
        status="RUNNING",
        prompt_id="p_ec4",
        env_handle={**sb1.to_handle(), "lease_expires_at": 1e18},
        state_hash=sb1.fs_state_hash,
    )
    recover_gate = fault_injection.FaultGate()

    def _env_factory(traj_id: str = traj_id, own_attempt: int = 1, **kw: Any):
      del kw
      return _GatedSandboxedEnv(
          runtime=runtime,
          run_id=run_id,
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=2,
          recover_gate=recover_gate,
      )

    # Generous episode_timeout=5.0s avoids tight post-resume wall-clock budgets
    # under loaded CI while _remaining_time() verifies the paused clock stays
    # frozen deterministically.
    mgr, sampler = _make_manager(
        store=store,
        env_factory=_env_factory,
        partial_rollout=False,
        drain_timeout_s=0.05,
        episode_timeout=5.0,
    )

    async def _run() -> datatypes.TrajectoryItem:
      req = datatypes.RolloutRequest(
          request_id="req_ec4_a2",
          prompt="Solve",
          prompt_id="p_ec4",
          group_index=0,
          orch_epoch=0,
          rollout_attempt=1,
          resume=True,
          target_policy_version=1,
      )
      gen_task = asyncio.create_task(mgr.generate(req))
      try:
        self.assertTrue(
            await asyncio.to_thread(recover_gate.entered.wait, 10.0)
        )
        # Collector is registered, blocked inside _prepare_resume_state() with
        # _inner_engine still None.
        collector = mgr._active_collectors[traj_id]  # pylint: disable=protected-access
        self.assertIsNone(collector._inner_engine)  # pylint: disable=protected-access

        # pre_weight_sync drains up to 0.05s without hanging and pauses runner.
        sync = sampler_lib.WeightSyncRequest(
            policy_version=2, min_policy_version=1
        )
        await asyncio.wait_for(mgr.pre_weight_sync(sync), timeout=5.0)
        self.assertTrue(collector.is_paused)

        # Release env.recover() while paused: inner engine must receive pause
        # handoff (_paused_since set, _remaining_time() stays frozen while
        # paused) and sampler must NOT be invoked until post_weight_sync!
        recover_gate.release()
        for _ in range(500):
          if collector._inner_engine is not None:  # pylint: disable=protected-access
            break
          await asyncio.sleep(0.01)
        inner = collector._inner_engine  # pylint: disable=protected-access
        self.assertIsNotNone(inner)
        assert inner is not None
        self.assertIsNotNone(inner._paused_since)  # pylint: disable=protected-access
        r1 = inner._remaining_time()  # pylint: disable=protected-access
        await asyncio.sleep(0.05)
        self.assertAlmostEqual(
            inner._remaining_time(), r1, places=3  # pylint: disable=protected-access
        )
        self.assertEqual(sampler.sample_calls, 0)

        await mgr.weight_sync(sync)
        await mgr.post_weight_sync(sync)
        res = await asyncio.wait_for(gen_task, timeout=10.0)
        assert isinstance(res, datatypes.TrajectoryItem)
        return res
      finally:
        recover_gate.release()

    item = asyncio.run(_run())
    self.assertTrue(item.is_valid)
    self.assertEqual(item.traj["status"], "SUCCEEDED")
    self.assertEqual(item.traj["policy_versions"], [1, 2])
    sim_cluster.assert_recovery_invariants(
        store=store, sandbox_runtime=runtime, expected_traj_ids=[traj_id]
    )

  def test_ec5_large_startup_recovery_scan_preserves_watermark_and_idempotency(
      self,
  ):
    store = sim_cluster.TrackingTrajectoryStore()
    num_generations = 2
    # Seed 120 prompts (240 trajectories):
    # - 0..19: below watermark (must be excluded)
    # - 20..49: committed/dropped in active window (must be excluded)
    # - 50..89: fresh SUCCEEDED (40 Goal 1 prompts)
    # - 90..109: partial RUNNING with fresh env_handle (20 Goal 2 priority)
    # - 110..114: fresh TIMEOUT (5 tombstone prompts)
    # - 115..119: corrupt missing arrays (5 demoted to worker dispatch)
    committed_pids: set[str] = set()
    dropped_tids: set[str] = set()
    for p_idx in range(120):
      pid = f"p_{p_idx}"
      for g in range(num_generations):
        tid = datatypes.format_traj_id(pid, g)
        if p_idx < 20:
          _seed_turn_steps(
              store,
              tid,
              policy_versions=(2,),
              status="SUCCEEDED",
              prompt_id=pid,
              group_index=g,
              extra={"prompt_idx": p_idx, "prompt": f"Solve {pid}"},
          )
        elif p_idx < 40:
          committed_pids.add(pid)
          _seed_turn_steps(
              store,
              tid,
              policy_versions=(2,),
              status="SUCCEEDED",
              prompt_id=pid,
              group_index=g,
              extra={"prompt_idx": p_idx, "prompt": f"Solve {pid}"},
          )
        elif p_idx < 50:
          dropped_tids.add(tid)
          _seed_turn_steps(
              store,
              tid,
              policy_versions=(2,),
              status="FAILED",
              prompt_id=pid,
              group_index=g,
              extra={"prompt_idx": p_idx, "prompt": f"Solve {pid}"},
          )
        elif p_idx < 90:
          _seed_turn_steps(
              store,
              tid,
              policy_versions=(2,),
              status="SUCCEEDED",
              prompt_id=pid,
              group_index=g,
              extra={"prompt_idx": p_idx, "prompt": f"Solve {pid}"},
          )
        elif p_idx < 110:
          _seed_turn_steps(
              store,
              tid,
              policy_versions=(2,),
              status="RUNNING",
              prompt_id=pid,
              group_index=g,
              env_handle={
                  "claim_uid": f"sb_{tid}",
                  "lease_expires_at": 1e18,
              },
              extra={"prompt_idx": p_idx, "prompt": f"Solve {pid}"},
          )
        elif p_idx < 115:
          _seed_turn_steps(
              store,
              tid,
              policy_versions=(2,),
              status="TIMEOUT",
              prompt_id=pid,
              group_index=g,
              extra={"prompt_idx": p_idx, "prompt": f"Solve {pid}"},
          )
        else:
          _seed_turn_steps(
              store,
              tid,
              policy_versions=(2,),
              status="SUCCEEDED",
              prompt_id=pid,
              group_index=g,
              include_arrays=False,
              extra={"prompt_idx": p_idx, "prompt": f"Solve {pid}"},
          )

    # Restore DispatchWindow watermark + committed/dropped sets and wire its
    # restored state directly into plan_startup_recovery.
    dw = dispatch_window.DispatchWindow(
        max_staleness=2,
        next_batch_fn=lambda: 0,
        full_batch_size=8,
        persist_checkpoint_state=True,
    )
    dw.restore_checkpoint_metadata({
        "resume_skip_count": 20,
        "committed_prompt_ids": list(committed_pids),
        "permanently_dropped_traj_ids": list(dropped_tids),
    })
    self.assertEqual(dw.resume_skip_count, 20)
    self.assertEqual(dw.committed_prompt_ids, committed_pids)
    self.assertEqual(dw.permanently_dropped_traj_ids, dropped_tids)

    async def _run_scan() -> tuple[
        startup_recovery.StartupRecoveryPlan,
        list[str],
        list[datatypes.TrajectoryItem],
        list[datatypes.RolloutRequest],
        dict[str, datatypes.TrajectoryItem],
    ]:
      plan = startup_recovery.plan_startup_recovery(
          store,
          cur_policy_version=2,
          min_policy_version=1,
          num_generations=num_generations,
          resume_skip_count=dw.resume_skip_count,
          committed_prompt_ids=dw.committed_prompt_ids,
          permanently_dropped_traj_ids=dw.permanently_dropped_traj_ids,
      )
      events: list[str] = []
      enqueued_items: list[datatypes.TrajectoryItem] = []
      dispatched_reqs: list[datatypes.RolloutRequest] = []
      rehydrated_out: dict[str, datatypes.TrajectoryItem] = {}

      async def _flush(deferred, prompt_texts):
        del prompt_texts
        events.append("flush")
        deferred.clear()
        loaded = await startup_recovery.rehydrate_completed_items_async(
            store, plan.complete_traj_ids, require_logprobs=True
        )
        rehydrated_out.update(loaded)
        return loaded

      # Include p_0..p_19 in dataset_by_pid so watermark assertions can fail
      # if plan_startup_recovery forgets to filter below resume_skip_count.
      dataset_by_pid = {
          f"p_{i}": (i, {"prompt": f"Solve p_{i}", "prompt_id": f"p_{i}"})
          for i in range(0, 120)
      }

      async def _dispatch_prompt(pid, plan_arg, **kwargs):
        events.append(pid)
        rep = plan_arg.prompt_meta[pid]
        p_idx, ds_item = dataset_by_pid[pid]
        to_enq, to_defer, reqs = startup_recovery.partition_prompt_generations(
            prompt_id=pid,
            num_generations=num_generations,
            policy_version=2,
            plan=plan_arg,
            base_meta=dict(rep.extra or {}),
            tagged_dataset_item=ds_item,
            prompt_idx=p_idx,
            prompt_text=kwargs["prompt_texts"].get(pid),
            rehydrated=kwargs["rehydrated"],
            dropped_tids=dw.permanently_dropped_traj_ids,
            deferred_set=kwargs.get("defer_complete") or (),
            default_max_response_length=None,
            stage_routed_experts=False,
            min_policy_version=1,
            max_policy_version=2,
        )
        self.assertEmpty(to_defer)
        enqueued_items.extend(to_enq)
        dispatched_reqs.extend(reqs)
        return True

      handled, _ = await startup_recovery.run_startup_recovery_phases(
          plan=plan,
          prompt_arrival=False,
          full_batch_size=8,
          dataset_by_pid=dataset_by_pid,
          can_admit_fn=lambda: True,
          flush_deferred_fn=_flush,
          dispatch_prompt_fn=_dispatch_prompt,
      )
      self.assertLen(handled, 70)
      # Idempotency check: after all 70 recovered prompts commit/drop, a second
      # recovery scan must yield zero work (0 re-dispatches).
      plan_second = startup_recovery.plan_startup_recovery(
          store,
          cur_policy_version=2,
          min_policy_version=1,
          num_generations=num_generations,
          resume_skip_count=dw.resume_skip_count,
          committed_prompt_ids=dw.committed_prompt_ids | handled,
          permanently_dropped_traj_ids=dw.permanently_dropped_traj_ids,
      )
      self.assertFalse(plan_second.has_work)
      return plan, events, enqueued_items, dispatched_reqs, rehydrated_out

    plan, events, enqueued, reqs, rehydrated = asyncio.run(_run_scan())
    # Exact counts: 0 below watermark, 0 committed/dropped, 20 priority,
    # 40 completed + 5 corrupt + 5 timeout = 70 active prompts, 0 duplicates.
    self.assertLen(plan.priority_prompt_ids, 20)
    self.assertLen(plan.timeout_traj_ids, 10)
    # 40 valid SUCCEEDED prompts * 2 gens = 80 rehydrated; 5 corrupt demoted.
    self.assertLen(rehydrated, 80)
    for p_idx in range(115, 120):
      for g in range(num_generations):
        self.assertNotIn(datatypes.format_traj_id(f"p_{p_idx}", g), rehydrated)
    # Priority Goal 2 prompts run strictly BEFORE Goal 1 flush marker!
    self.assertEqual(events[:20], list(plan.priority_prompt_ids))
    self.assertEqual(events[20], "flush")
    order = [e for e in events if e != "flush"]
    self.assertLen(order, 70)
    self.assertLen(set(order), 70)
    for p_idx in range(50):
      self.assertNotIn(f"p_{p_idx}", order)
    # Partition counts: 80 valid rehydrated + 10 TIMEOUT tombstones enqueued;
    # 20 priority * 2 + 5 corrupt * 2 = 50 worker dispatches.
    valid_enq = [it for it in enqueued if it.is_valid]
    tombstone_enq = [it for it in enqueued if not it.is_valid]
    self.assertLen(valid_enq, 80)
    self.assertLen(tombstone_enq, 10)
    self.assertLen(reqs, 50)

  def test_ec6_slow_env_recover_vs_orchestrator_retry_superseded(self):
    store = sim_cluster.TrackingTrajectoryStore()
    runtime = fake_sandbox_runtime.FakeSandboxRuntime()
    run_id = "run_ec6"
    traj_id = "traj_p_ec6_g0"

    sb1 = runtime.create_sandbox(run_id=run_id, traj_id=traj_id, attempt=1)
    sb1.history = ["write:t0"]
    sb1.fs_state_hash = fake_sandbox_runtime.compute_state_hash(sb1.history)
    _seed_turn_steps(
        store,
        traj_id,
        attempt=1,
        policy_versions=(1,),
        status="RUNNING",
        prompt_id="p_ec6",
        env_handle={**sb1.to_handle(), "lease_expires_at": 1e18},
        state_hash=sb1.fs_state_hash,
    )

    worker_a_gate = fault_injection.FaultGate()
    gate_lock = threading.Lock()
    gated_once = [False]

    def _env_factory(traj_id: str = traj_id, own_attempt: int = 1, **kw: Any):
      del kw
      use_gate = None
      with gate_lock:
        if own_attempt == 2 and not gated_once[0]:
          gated_once[0] = True
          use_gate = worker_a_gate
      return _GatedSandboxedEnv(
          runtime=runtime,
          run_id=run_id,
          traj_id=traj_id,
          own_attempt=own_attempt,
          max_steps=2,
          recover_gate=use_gate,
      )

    mgr_a, _ = _make_manager(store=store, env_factory=_env_factory)
    mgr_b, _ = _make_manager(store=store, env_factory=_env_factory)

    async def _run() -> tuple[Any, Any]:
      req_a = datatypes.RolloutRequest(
          request_id="req_ec6_a2",
          prompt="Solve",
          prompt_id="p_ec6",
          group_index=0,
          orch_epoch=0,
          rollout_attempt=1,  # packed attempt=2
          resume=True,
          target_policy_version=1,
      )
      req_b = datatypes.RolloutRequest(
          request_id="req_ec6_a3",
          prompt="Solve",
          prompt_id="p_ec6",
          group_index=0,
          orch_epoch=0,
          rollout_attempt=2,  # packed attempt=3 (Orchestrator retry!)
          resume=True,
          target_policy_version=1,
      )
      task_a = asyncio.create_task(mgr_a.generate(req_a))
      try:
        self.assertTrue(
            await asyncio.to_thread(worker_a_gate.entered.wait, 10.0)
        )
        # Worker B runs attempt+1 (attempt=3) to completion while Worker A is
        # still blocked in slow env.recover().
        res_b = await asyncio.wait_for(mgr_b.generate(req_b), timeout=10.0)
      finally:
        worker_a_gate.release()
      res_a = await asyncio.wait_for(task_a, timeout=10.0)
      return res_a, res_b

    res_a, res_b = asyncio.run(_run())
    self.assertIsInstance(res_b, datatypes.TrajectoryItem)
    assert isinstance(res_b, datatypes.TrajectoryItem)
    self.assertTrue(res_b.is_valid)
    # Worker A returns SUPERSEDED cleanly without clobbering Worker B's attempt.
    self.assertIsInstance(res_a, datatypes.RolloutResponse)
    assert isinstance(res_a, datatypes.RolloutResponse)
    self.assertIs(res_a.status, datatypes.RolloutStatus.SUPERSEDED)
    latest = store.get_trajectories([traj_id])[traj_id]
    self.assertEqual(latest.attempt, 3)
    self.assertEqual(latest.status, "SUCCEEDED")
    sim_cluster.assert_recovery_invariants(
        store=store, sandbox_runtime=runtime, expected_traj_ids=[traj_id]
    )

  def test_ec9_all_tombstone_group_completes_without_nan_or_div_by_zero(self):
    store = sim_cluster.TrackingTrajectoryStore()
    run_id = "run_ec9"
    # Seed 2 prompts (G=2): p0 has BOTH generations TIMED OUT (all-tombstone
    # group), p1 has BOTH generations SUCCEEDED (healthy sibling group).
    for g in (0, 1):
      _seed_turn_steps(
          store,
          f"traj_p0_g{g}",
          attempt=1,
          policy_versions=(1,),
          status="TIMEOUT",
          prompt_id="p0",
          group_index=g,
          extra={"prompt_idx": 0, "prompt": "Solve poison p0"},
      )
      _seed_turn_steps(
          store,
          f"traj_p1_g{g}",
          attempt=1,
          policy_versions=(1,),
          status="SUCCEEDED",
          prompt_id="p1",
          group_index=g,
          extra={"prompt_idx": 1, "prompt": "Solve healthy p1"},
      )

    dataset = [
        {"prompt": "Solve poison p0", "prompt_id": "p0"},
        {"prompt": "Solve healthy p1", "prompt_id": "p1"},
    ]
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        weight_sync_mode="none",
        trajectory_store=store,
        run_id=run_id,
    ) as harness:
      harness.orchestrator.bring_up_workers()
      engine = harness.orchestrator.engine
      assert engine is not None
      # Restore trainer checkpoint at policy_version=1 with resume_skip_count=0
      # so startup recovery keeps p0 (TIMEOUT tombstones) and p1 (Goal 1
      # SUCCEEDED) in-window with zero rollout worker re-dispatches.
      def _restore_ckpt(*, step: int | None = None) -> dict[str, Any]:
        del step
        return {
            "global_step": 1,
            "policy_version": 1,
            "resume_skip_count": 0,
            "committed_prompt_ids": [],
        }

      harness.fake_trainer.restore_checkpoint = _restore_ckpt
      seen_payloads: list[tuple[np.ndarray, np.ndarray]] = []
      orig_fwd_bwd = harness.fake_trainer.fwd_bwd

      def _capture_fwd_bwd(payload: datatypes.TrainerPayload):
        if isinstance(payload, datatypes.RLTrainerPayload):
          adv = np.asarray(payload.advantages, dtype=float)
          mask = np.asarray(payload.completion_mask, dtype=float)
          seen_payloads.append((adv, mask))
        return orig_fwd_bwd(payload)

      harness.fake_trainer.fwd_bwd = _capture_fwd_bwd
      prog = harness.build_program(
          prompts=dataset,
          num_generations=2,
          mini_batch_size=2,
          batch_size=2,
          max_steps=2,
          max_staleness=1,
          sync_weights=False,
      )
      try:
        # Run step 2: p0 is 100% tombstones, p1 is 100% valid -> zero NaN/div0.
        harness.start_program(prog, bring_up=False).result(timeout=30.0)
      finally:
        prog.close()
      # Both groups (p0 all-tombstone + p1 valid) reached training (2 calls =
      # 4 rollouts across batch_size=2, num_generations=2, mini_batch_size=2).
      self.assertEqual(harness.fake_trainer.fwd_bwd_calls, 2)
      self.assertLen(seen_payloads, 2)
      # Confirm zero worker re-rollouts: p0 was genuinely tombstoned and p1 was
      # Goal 1 short-circuit rehydrated from attempt 1.
      for g in (0, 1):
        self.assertEqual(store.get_attempt_ids(f"traj_p0_g{g}"), [1])
        self.assertEqual(store.get_attempt_ids(f"traj_p1_g{g}"), [1])
      zero_mask_groups = 0
      nonzero_adv_groups = 0
      for adv, mask in seen_payloads:
        for val in adv.reshape(-1):
          self.assertFalse(math.isnan(float(val)))
          self.assertFalse(math.isinf(float(val)))
        if np.all(adv == 0.0) and np.all(mask == 0.0):
          zero_mask_groups += 1
        elif np.any(adv != 0.0) and np.any(mask != 0.0):
          nonzero_adv_groups += 1
      # Exactly one group (p0) is all-zero masked tombstones, and one (p1) has
      # finite non-zero advantages and completion mask!
      self.assertEqual(zero_mask_groups, 1)
      self.assertEqual(nonzero_adv_groups, 1)
      sim_cluster.assert_recovery_invariants(store=store, engine=engine)


if __name__ == "__main__":
  absltest.main()
