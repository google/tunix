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

"""Unit tests for Orchestrator startup recovery scan and filtering."""

import asyncio
from absl.testing import absltest
import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import startup_recovery
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


def _meta(
    prompt_id: str,
    group_index: int = 0,
    *,
    status: str = "SUCCEEDED",
    step_min_pv: int | None = 2,
    step_max_pv: int | None = 2,
    env_handle: dict[str, object] | None = None,
    prompt_idx: int | None = None,
    total_reward: float | None = 1.0,
) -> trajectory_types.TunixTrajectoryMetadata:
  extra: dict[str, object] = {}
  if prompt_idx is not None:
    extra["prompt_idx"] = prompt_idx
  return trajectory_types.TunixTrajectoryMetadata(
      trajectory_id=f"traj_{prompt_id}_g{group_index}",
      prompt_id=prompt_id,
      group_index=group_index,
      agent=trajectory_lib.Agent(name="agent", version="1.0"),
      status=status,
      total_reward=total_reward,
      step_min_policy_version=step_min_pv,
      step_max_policy_version=step_max_pv,
      env_handle=env_handle,
      extra=extra or None,
  )


def _seed_complete(
    store: in_memory_store.InMemoryTrajectoryStore[
        trajectory_types.TunixTrajectoryMetadata
    ],
    prompt_id: str,
    group_index: int = 0,
    *,
    policy_version: int = 2,
    prompt_idx: int = 0,
    with_logprobs: bool = True,
) -> None:
  meta = _meta(
      prompt_id,
      group_index,
      status="SUCCEEDED",
      step_min_pv=policy_version,
      step_max_pv=policy_version,
      prompt_idx=prompt_idx,
  )
  store.add_step(
      trajectory_types.TunixEnvStep(
          step_id=0,
          source=trajectory_lib.Source.USER,
          message=f"prompt text for {prompt_id}",
          env_tokens=np.array([10, 11], dtype=np.int32),
      ),
      meta,
  )
  store.add_step(
      trajectory_types.TunixAgentStep(
          step_id=1,
          source=trajectory_lib.Source.AGENT,
          message="action",
          assistant_tokens=np.array([20, 21], dtype=np.int32),
          assistant_masks=np.array([1, 1], dtype=np.int32),
          logprobs=(
              np.array([-0.1, -0.2], dtype=np.float32)
              if with_logprobs
              else None
          ),
          policy_version=policy_version,
      ),
      meta,
  )
  store.add_step(
      trajectory_types.TunixEnvStep(
          step_id=2,
          source=trajectory_lib.Source.SYSTEM,
          message="done",
          reward=1.0,
          done=True,
      ),
      meta,
  )


class StartupRecoveryTest(absltest.TestCase):

  def test_filter_traj_ids_partitions_static_window_and_rollback(self):
    active = {
        "traj_ok_g0": _meta(
            "ok", status="SUCCEEDED", step_min_pv=2, step_max_pv=3
        ),
        "traj_running_g0": _meta(
            "running", status="RUNNING", step_min_pv=2, step_max_pv=3
        ),
        "traj_stale_g0": _meta(
            "stale", status="SUCCEEDED", step_min_pv=1, step_max_pv=3
        ),
        "traj_rollback_g0": _meta(
            "rollback", status="SUCCEEDED", step_min_pv=2, step_max_pv=4
        ),
        "traj_no_pv_g0": _meta(
            "no_pv", status="SUCCEEDED", step_min_pv=None, step_max_pv=None
        ),
    }
    complete, incomplete = startup_recovery.filter_traj_ids(
        active, cur_policy_version=3, min_policy_version=2
    )
    self.assertEqual(complete, ["traj_ok_g0"])
    self.assertEqual(
        incomplete,
        [
            "traj_running_g0",
            "traj_stale_g0",
            "traj_rollback_g0",
            "traj_no_pv_g0",
        ],
    )

  def test_has_fresh_env_handle_respects_expiry(self):
    self.assertFalse(startup_recovery.has_fresh_env_handle(_meta("p0")))
    self.assertTrue(
        startup_recovery.has_fresh_env_handle(
            _meta(
                "p1", env_handle={"claim_uid": "sb1", "lease_expires_at": 200.0}
            ),
            now_s=150.0,
        )
    )
    self.assertFalse(
        startup_recovery.has_fresh_env_handle(
            _meta(
                "p2", env_handle={"claim_uid": "sb2", "lease_expires_at": 100.0}
            ),
            now_s=150.0,
        )
    )

  def test_plan_startup_recovery_watermark_priority_short_circuit_and_partial_drop(
      self,
  ):
    store = in_memory_store.InMemoryTrajectoryStore()
    # p0 (prompt_idx=0) is below resume_skip_count=1 -> excluded!
    _seed_complete(store, "p0", 0, policy_version=3, prompt_idx=0)
    _seed_complete(store, "p0", 1, policy_version=3, prompt_idx=0)

    # p1 (prompt_idx=1): both generations completed & in-window -> Goal 1.
    _seed_complete(store, "p1", 0, policy_version=3, prompt_idx=1)
    _seed_complete(store, "p1", 1, policy_version=3, prompt_idx=1)

    # p2 (prompt_idx=2): g0 permanently dropped, g1 RUNNING with fresh handle
    # -> Goal 2 priority prompt, with g0 excluded from active_meta.
    meta_p2_g1 = _meta(
        "p2",
        1,
        status="RUNNING",
        step_min_pv=3,
        step_max_pv=3,
        env_handle={"claim_uid": "sb_p2", "lease_expires_at": 500.0},
        prompt_idx=2,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="solve p2",
            env_tokens=np.array([1, 2], dtype=np.int32),
        ),
        meta_p2_g1,
    )

    # p3 (prompt_idx=3): rollback-future pv=4 with alive handle -> NOT priority
    # (Rung A blocked), lands in other_incomplete_prompt_ids.
    meta_p3_g0 = _meta(
        "p3",
        0,
        status="SUCCEEDED",
        step_min_pv=2,
        step_max_pv=4,
        env_handle={"claim_uid": "sb_p3", "lease_expires_at": 500.0},
        prompt_idx=3,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="solve p3",
            env_tokens=np.array([1, 2], dtype=np.int32),
        ),
        meta_p3_g0,
    )

    # p4 (prompt_idx=4): missing logprobs -> demoted to incomplete.
    _seed_complete(
        store, "p4", 0, policy_version=3, prompt_idx=4, with_logprobs=False
    )

    plan = startup_recovery.plan_startup_recovery(
        store,
        cur_policy_version=3,
        min_policy_version=2,
        num_generations=2,
        resume_skip_count=1,
        permanently_dropped_traj_ids={"traj_p2_g0"},
        now_s=100.0,
    )
    self.assertNotIn("traj_p0_g0", plan.active_meta)
    self.assertNotIn("traj_p2_g0", plan.active_meta)
    self.assertEqual(
        plan.complete_traj_ids, ("traj_p1_g0", "traj_p1_g1", "traj_p4_g0")
    )
    self.assertEqual(plan.priority_prompt_ids, ("p2",))
    self.assertEqual(plan.completed_prompt_ids, ("p1",))
    self.assertEqual(plan.other_incomplete_prompt_ids, ("p3", "p4"))
    resolved = startup_recovery.resolve_prompt_texts(
        store, {"p2": plan.prompt_meta["p2"], "p3": plan.prompt_meta["p3"]}
    )
    self.assertEqual(resolved["p2"], "solve p2")
    self.assertEqual(resolved["p3"], "solve p3")

    rehydrated, demoted = startup_recovery.rehydrate_completed_items(
        store,
        plan.complete_traj_ids,
        require_logprobs=True,
    )
    self.assertEqual(demoted, ["traj_p4_g0"])
    self.assertTrue(rehydrated["traj_p1_g0"].is_valid)
    self.assertEqual(rehydrated["traj_p1_g0"].traj["trajectory_reward"], 1.0)

  def test_rehydrate_completed_items_handles_moe_topk_corrupt_and_missing_pv(
      self,
  ):
    store = in_memory_store.InMemoryTrajectoryStore()
    # 1. Valid MoE trajectory whose terminal step needs routing padding.
    moe_meta = _meta("moe", 0, status="SUCCEEDED", step_min_pv=3, step_max_pv=3)
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="solve moe",
            env_tokens=np.array([10, 11], dtype=np.int32),
        ),
        moe_meta,
    )
    store.add_step(
        trajectory_types.TunixAgentStep(
            step_id=1,
            source=trajectory_lib.Source.AGENT,
            message="act",
            assistant_tokens=np.array([20, 21, 90], dtype=np.int32),
            assistant_masks=np.array([1, 1, 0], dtype=np.int32),
            logprobs=np.array([-0.1, -0.2, 0.0], dtype=np.float32),
            # 2 prompt rows + 1 routed assistant token (2 trailing unrouted).
            prefill_routed_experts=np.full((3, 1, 2), 4, dtype=np.int16),
            prefill_start=0,
            prefill_num_context=2,
            policy_version=3,
        ),
        moe_meta,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="done",
            reward=1.0,
            done=True,
        ),
        moe_meta,
    )

    # 2. Missing agent_step.policy_version -> demoted cleanly (no queue crash).
    no_pv_meta = _meta(
        "nopv", 0, status="SUCCEEDED", step_min_pv=3, step_max_pv=3
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="solve nopv",
            env_tokens=np.array([10, 11], dtype=np.int32),
        ),
        no_pv_meta,
    )
    store.add_step(
        trajectory_types.TunixAgentStep(
            step_id=1,
            source=trajectory_lib.Source.AGENT,
            message="act",
            assistant_tokens=np.array([20, 21], dtype=np.int32),
            assistant_masks=np.array([1, 1], dtype=np.int32),
            logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            prefill_routed_experts=np.full((3, 1, 2), 4, dtype=np.int16),
            prefill_start=0,
            prefill_num_context=2,
            policy_version=None,
        ),
        no_pv_meta,
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="done",
            reward=1.0,
            done=True,
        ),
        no_pv_meta,
    )

    rehydrated, demoted = startup_recovery.rehydrate_completed_items(
        store,
        ["traj_moe_g0", "traj_nopv_g0"],
        require_logprobs=True,
        require_routed_experts=True,
    )
    self.assertIn("traj_moe_g0", rehydrated)
    self.assertEqual(
        rehydrated["traj_moe_g0"].traj["routed_experts"].shape, (5, 1, 2)
    )
    self.assertEqual(demoted, ["traj_nopv_g0"])

    # 3. require_topk=True short-circuits before any store read.
    orig_get = store.get_trajectories
    calls = 0

    def _counting_get(*args, **kwargs):
      nonlocal calls
      calls += 1
      return orig_get(*args, **kwargs)

    store.get_trajectories = _counting_get  # type: ignore[method-assign]
    re_topk, dem_topk = startup_recovery.rehydrate_completed_items(
        store, ["traj_moe_g0"], require_topk=True
    )
    self.assertEmpty(re_topk)
    self.assertEqual(dem_topk, ["traj_moe_g0"])
    self.assertEqual(calls, 0)

  def test_terminal_statuses_exclude_invalid_and_empty_handles_rejected(self):
    for bad_status in ("COMPLETED", "TIMEOUT", "ENV_TIMEOUT", "FAILED"):
      self.assertNotIn(bad_status, startup_recovery.TERMINAL_COMPLETED_STATUSES)
    self.assertFalse(
        startup_recovery.has_fresh_env_handle(_meta("empty", env_handle={}))
    )
    self.assertFalse(
        startup_recovery.has_fresh_env_handle(
            _meta(
                "fallback_exp",
                env_handle={"lease_expires_at": None, "expires_at": 10.0},
            ),
            now_s=20.0,
        )
    )

  def test_non_mapping_dataset_item_and_timeout_tombstone_and_malformed_step0(
      self,
  ):
    class _ObjItem:
      prompt_id = "p_obj"
      prompt = "hello obj"
      max_turns = 4
      max_response_length = 256
      task_name = "swe_obj"
      metadata = {"env_config": {"repo": "tunix"}}

    req = startup_recovery.build_recovery_request(
        prompt_id="p_obj",
        group_index=1,
        num_generations=2,
        policy_version=3,
        prompt_text=None,
        base_meta={},
        tagged_dataset_item=_ObjItem(),
        default_max_response_length=128,
        stage_routed_experts=False,
        resume=True,
    )
    self.assertEqual(req.prompt, "hello obj")
    self.assertEqual(req.max_turns, 4)
    self.assertEqual(req.max_response_length, 256)
    self.assertEqual(req.metadata["task_name"], "swe_obj")
    self.assertEqual(req.metadata["env_config"]["repo"], "tunix")

    # Fresh TIMEOUT routes to timeout_traj_ids -> tombstone (not re-rolled).
    store = in_memory_store.InMemoryTrajectoryStore()
    store.allocate_orch_epoch("run_to")
    to_meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_to_g0",
        attempt=1,
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="TIMEOUT",
        prompt_id="to",
        group_index=0,
        step_min_policy_version=2,
        step_max_policy_version=2,
    )
    store.update_metadata(to_meta)
    plan = startup_recovery.plan_startup_recovery(
        store,
        run_id="run_to",
        cur_policy_version=2,
        min_policy_version=1,
        num_generations=1,
        resume_skip_count=0,
        committed_prompt_ids=(),
        skipped_prompt_ids=(),
        committed_traj_ids=(),
        permanently_dropped_traj_ids=(),
    )
    self.assertEqual(plan.timeout_traj_ids, ("traj_to_g0",))
    to_enq, _, to_disp = startup_recovery.partition_prompt_generations(
        prompt_id="to",
        num_generations=1,
        policy_version=2,
        plan=plan,
        base_meta={},
        tagged_dataset_item=None,
        prompt_idx=0,
        prompt_text="p",
        rehydrated={},
        dropped_tids=(),
        deferred_set=(),
        default_max_response_length=None,
        stage_routed_experts=False,
    )
    self.assertEmpty(to_disp)
    self.assertLen(to_enq, 1)
    self.assertFalse(to_enq[0].is_valid)
    self.assertEqual(
        to_enq[0].traj["status"], datatypes.TrajectoryStatus.TIMEOUT
    )

    # Malformed step 0 (source=AGENT) demotes only that ID without crashing.
    bad_meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_bad0_g0",
        attempt=1,
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="SUCCEEDED",
        prompt_id="bad0",
        group_index=0,
    )
    store.update_metadata(bad_meta)
    store.add_step(
        trajectory_lib.Step(
            step_id=0, source=trajectory_lib.Source.AGENT, message="wrong"
        ),
        bad_meta,
    )
    rehydrated, demoted = startup_recovery.rehydrate_completed_items(
        store, ["traj_bad0_g0"]
    )
    self.assertEmpty(rehydrated)
    self.assertEqual(demoted, ["traj_bad0_g0"])

  def test_prompt_arrival_recovery_merges_batches_and_runs_priority_first(self):
    events: list[str] = []
    plan = startup_recovery.StartupRecoveryPlan(
        prompt_meta={
            "p0": _meta("p0", prompt_idx=0),
            "p2": _meta("p2", prompt_idx=2),
            "p3": _meta("p3", prompt_idx=3),
            "p_unindexed": _meta("p_unindexed", prompt_idx=None),
            "p_past_cap": _meta("p_past_cap", prompt_idx=50),
        },
        complete_traj_ids=("traj_p0_g1", "traj_p2_g0"),
        priority_prompt_ids=("p0", "p3"),
        completed_prompt_ids=("p2",),
        other_incomplete_prompt_ids=("p_unindexed", "p_past_cap"),
    )

    async def _flush(deferred, prompt_texts):
      del prompt_texts
      events.append(f"flush:{len(deferred)}")
      deferred.clear()
      return {}

    async def _disp_prompt(pid, plan_arg, **kwargs):
      del plan_arg
      if kwargs.get("deferred_siblings") is not None and pid in ("p0", "p2"):
        kwargs["deferred_siblings"].append((pid, 1, f"traj_{pid}_g1", {}, 0))
      events.append(f"rec:{pid}")
      return True

    async def _disp_buf(p_idx, p_id, item):
      del p_idx, item
      events.append(f"buf:{p_id}")

    async def _run(prompt_arrival: bool):
      return await startup_recovery.run_startup_recovery_phases(
          plan=plan,
          prompt_arrival=prompt_arrival,
          full_batch_size=2,
          dataset_by_pid={
              "p0": (0, {"prompt": "0"}),
              "p2": (2, {"prompt": "2"}),
              "p3": (3, {"prompt": "3"}),
          },
          can_admit_fn=lambda: True,
          flush_deferred_fn=_flush,
          dispatch_prompt_fn=_disp_prompt,
          buffered_items=[(1, "p1_buf", {"prompt": "1"})],
          dispatch_buffered_fn=_disp_buf,
      )

    handled, consumed = asyncio.run(_run(prompt_arrival=True))
    # Both unindexed and past-cap prompts outside dataset_by_pid defer to the
    # main loop in PROMPT_ARRIVAL and TRAJECTORY_COMPLETION modes.
    self.assertEqual(handled, {"p0", "p2", "p3"})
    self.assertEqual(consumed, {0})
    # Cross-batch Goal 2 priority: batch 0 p0 -> p1_buf -> batch 1 priority p3
    # -> batch 1 completed p2, all before the Goal 1 flush.
    self.assertEqual(
        events, ["rec:p0", "buf:p1_buf", "rec:p3", "rec:p2", "flush:2"]
    )
    events.clear()
    handled_tc, consumed_tc = asyncio.run(_run(prompt_arrival=False))
    self.assertEqual(handled_tc, {"p0", "p2", "p3"})
    self.assertEmpty(consumed_tc)

  def test_second_restart_timeout_preserves_status_and_prefetch_caps_scan(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    meta_to = _meta("to", 0, status="TIMEOUT", step_min_pv=1, step_max_pv=1)
    store.update_metadata(meta_to)
    # Second restart: traj_to_g0 is already in permanently_dropped_traj_ids
    # (and even stale vs min_policy_version=2), yet still emits TIMEOUT status.
    plan = startup_recovery.plan_startup_recovery(
        store,
        cur_policy_version=3,
        min_policy_version=2,
        num_generations=1,
        permanently_dropped_traj_ids={"traj_to_g0"},
    )
    self.assertNotIn("traj_to_g0", plan.active_meta)
    self.assertEqual(plan.timeout_traj_ids, ("traj_to_g0",))
    self.assertIn("to", plan.prompt_meta)
    to_enq, _, to_disp = startup_recovery.partition_prompt_generations(
        prompt_id="to",
        num_generations=1,
        policy_version=3,
        plan=plan,
        base_meta={},
        tagged_dataset_item=None,
        prompt_idx=0,
        prompt_text="p",
        rehydrated={},
        dropped_tids={"traj_to_g0"},
        deferred_set=(),
        default_max_response_length=None,
        stage_routed_experts=False,
    )
    self.assertEmpty(to_disp)
    self.assertLen(to_enq, 1)
    self.assertEqual(
        to_enq[0].traj["status"], datatypes.TrajectoryStatus.TIMEOUT
    )

    # Prefetch extends past max_scan when max_rec_idx fits within 2 * max_scan,
    # and caps at 2 * max_scan when a huge/stale prompt_idx is present.
    async def _make_iter(start_idx: int, count: int):
      for i in range(start_idx, start_idx + count):
        yield i, {"prompt_id": f"p{i}"}

    async def _run_prefetch(rec_idx: int, max_scan: int, skip_count: int):
      p = startup_recovery.StartupRecoveryPlan(
          prompt_meta={f"p{rec_idx}": _meta(f"p{rec_idx}", prompt_idx=rec_idx)},
          other_incomplete_prompt_ids=(f"p{rec_idx}",),
      )

      def _norm(idx: int, raw: object) -> tuple[str, dict[str, str]]:
        del idx
        assert isinstance(raw, dict)
        return raw["prompt_id"], raw

      return await startup_recovery.prefetch_recovery_dataset_items(
          p,
          _make_iter(skip_count, 20),
          normalize_fn=_norm,
          max_scan=max_scan,
          skip_count=skip_count,
      )

    found, buf = asyncio.run(_run_prefetch(rec_idx=5, max_scan=2, skip_count=2))
    self.assertIn("p5", found)
    self.assertEqual(found["p5"][0], 5)
    self.assertLen(buf, 3)

    found_capped, buf_capped = asyncio.run(
        _run_prefetch(rec_idx=100, max_scan=2, skip_count=2)
    )
    self.assertEmpty(found_capped)
    self.assertLen(buf_capped, 4)


if __name__ == "__main__":
  absltest.main()
