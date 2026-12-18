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

"""CPU tests for missing elasticity and KEDA OTel metrics.

Covers cluster, fleet, queue, and environment latency metrics end-to-end on CPU
(while `tunix.worker.vllm.preemptions.total` is verified via
`VllmPrometheusStatsReader` and `RolloutWorkerOtelMetrics` in
`worker/otel_metrics_test.py`):
  1. `tunix.cluster.allocated_chips` across scale-out, promotion, hard-kill,
     and graceful scale-in.
  2. `tunix.ft.fleet.active_ratio` across hard-kill, rejoin, and scale-in.
  3. `tunix.ft.fleet.degraded_sec` growth below `min_active_rollout_workers`
     and reset to `0.0` on recovery.
  4. `tunix.orchestrator.queue.groups` across `raw_partial`, `raw_ready`,
     `scored`, and post-completion drained state.
  5. `tunix.worker.env_time_sec` under cold-sandbox `env.reset()` delay vs.
     sampler latency.
"""

from __future__ import annotations

import time
from typing import Any

from absl.testing import absltest
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.tests.rl import fault_injection
from tunix.tests.rl import otel_testing
from tunix.tests.rl import simulated_elastic_cluster as sim_lib


def _chips(pts: sim_lib.MetricPoints, *, role: str, status: str) -> float:
  return otel_testing.single_value(
      pts,
      otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name,
      role=role,
      status=status,
  )


def _fleet(pts: sim_lib.MetricPoints, status: str) -> float:
  return otel_testing.single_value(
      pts, otel_registry.FT_FLEET_WORKERS_SPEC.name, status=status
  )


def _active_ratio(pts: sim_lib.MetricPoints) -> float:
  return otel_testing.single_value(
      pts, otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name
  )


def _degraded_sec(pts: sim_lib.MetricPoints, reason: str) -> float:
  return otel_testing.single_value(
      pts, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC.name, reason=reason
  )


def _queue_groups(pts: sim_lib.MetricPoints, queue: str) -> float:
  return otel_testing.single_value(
      pts,
      otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC.name,
      queue=queue,
      mode="train",
  )


def _inflight(pts: sim_lib.MetricPoints, worker_id: str, phase: str) -> float:
  return otel_testing.single_value(
      pts,
      otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name,
      worker_id=worker_id,
      phase=phase,
  )


class SimulatedElasticityKedaMetricsTest(absltest.TestCase):

  def test_cluster_allocated_chips_tracks_scale_out_promotion_and_scale_in(
      self,
  ):
    gate_r0 = fault_injection.FaultGate()
    gate_r1 = fault_injection.FaultGate()
    gate_r2 = fault_injection.FaultGate()
    for gate in (gate_r0, gate_r1, gate_r2):
      self.addCleanup(gate.release)

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        allocated_chips_by_role={"trainer": 8, "rollout": 4},
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=1,
            min_active_rollout_grace_s=5.0,
            max_task_retries=2,
            poll_retry_budget_s=0.2,
        ),
    ) as sim:
      sim.samplers["rollout_0"].sample_gate = gate_r0

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          sim.samplers["rollout_1"].sample_gate = gate_r1
          sim.samplers["rollout_2"].sample_gate = gate_r2

      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          num_generations=2,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)

      self.assertTrue(gate_r0.entered.wait(timeout=10.0))
      snap_init = sim.wait_until_metric(
          lambda s: _chips(s, role="rollout", status="active") == 8.0
      )
      self.assertEqual(_chips(snap_init, role="trainer", status="active"), 8.0)
      self.assertEqual(_chips(snap_init, role="all", status="active"), 16.0)
      self.assertEqual(
          _chips(snap_init, role="rollout", status="pending_weight_sync"), 0.0
      )

      # Scale out rollout_2 while Step 0 is paused -> pending_weight_sync=4.
      sim.scale_out("rollout_2")
      snap_pending = sim.wait_until_metric(
          lambda s: _chips(s, role="rollout", status="pending_weight_sync")
          == 4.0
      )
      self.assertEqual(
          _chips(snap_pending, role="all", status="pending_weight_sync"), 4.0
      )
      self.assertEqual(
          _chips(snap_pending, role="rollout", status="active"), 8.0
      )

      # Release Step 0 -> rollout_2 promotes to active (12 rollout, 20 all).
      sim.samplers["rollout_0"].sample_gate = None
      gate_r0.release()
      self.assertTrue(gate_r1.entered.wait(timeout=10.0))
      self.assertTrue(gate_r2.entered.wait(timeout=10.0))
      snap_promoted = sim.wait_until_metric(
          lambda s: _chips(s, role="rollout", status="active") == 12.0
      )
      self.assertEqual(
          _chips(snap_promoted, role="rollout", status="pending_weight_sync"),
          0.0,
      )
      self.assertEqual(_chips(snap_promoted, role="all", status="active"), 20.0)

      # Hard-kill rollout_2 -> evicted -> rollout drops 12 -> 8, all 20 -> 16.
      sim.scale_in("rollout_2", mode="hard_kill")
      gate_r2.release()
      snap_after_kill = sim.wait_until_metric(
          lambda s: _chips(s, role="rollout", status="active") == 8.0
      )
      self.assertEqual(
          _chips(snap_after_kill, role="all", status="active"), 16.0
      )

      # Graceful SIGTERM scale-in on rollout_1 -> rollout drops 8 -> 4.
      sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      gate_r1.release()
      fut.result(timeout=20.0)

      snap_final = sim.read_metrics()
      self.assertEqual(_chips(snap_final, role="rollout", status="active"), 4.0)
      self.assertEqual(_chips(snap_final, role="trainer", status="active"), 8.0)
      self.assertEqual(_chips(snap_final, role="all", status="active"), 12.0)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_ft_active_ratio_drops_on_hard_kill_and_scale_in_and_recovers_on_rejoin(
      self,
  ):
    gate_r1_s0 = fault_injection.FaultGate()
    gate_r1_s1 = fault_injection.FaultGate()
    update_gate = fault_injection.FaultGate()
    for gate in (gate_r1_s0, gate_r1_s1, update_gate):
      self.addCleanup(gate.release)

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        allocated_chips_by_role={"trainer": 8, "rollout": 4},
    ) as sim:
      sim.samplers["rollout_1"].sample_gate = gate_r1_s0
      sim.injector.on(
          worker_id="trainer_0",
          method_name="update",
          action=fault_injection.Block(update_gate),
          nth=1,
      )

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          sim.samplers["rollout_1"].sample_gate = gate_r1_s1

      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          num_generations=2,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)

      self.assertTrue(gate_r1_s0.entered.wait(timeout=10.0))
      self.assertEqual(_active_ratio(sim.read_metrics()), 1.0)

      # Hard-kill rollout_1 -> active drops 2 -> 1 -> active_ratio == 0.5.
      sim.scale_in("rollout_1", mode="hard_kill")
      gate_r1_s0.release()
      self.assertTrue(update_gate.entered.wait(timeout=10.0))
      snap_degraded = sim.wait_until_metric(lambda s: _active_ratio(s) == 0.5)
      self.assertEqual(_active_ratio(snap_degraded), 0.5)

      # Regrow rollout_1 before Step 0 weight sync -> recovers active_ratio=1.0
      # and exercises the `override=True` chip-metadata forwarding path.
      sim.scale_out("rollout_1", override=True)
      snap_rejoin = sim.wait_until_metric(
          lambda s: _fleet(s, "pending_weight_sync") == 1.0
      )
      self.assertEqual(
          _chips(snap_rejoin, role="rollout", status="pending_weight_sync"),
          4.0,
      )
      update_gate.release()
      self.assertTrue(gate_r1_s1.entered.wait(timeout=10.0))
      snap_recovered = sim.read_metrics()
      self.assertEqual(_active_ratio(snap_recovered), 1.0)
      self.assertEqual(
          _chips(snap_recovered, role="rollout", status="active"), 8.0
      )

      # Graceful SIGTERM scale-in on Step 1 -> active_ratio returns to 0.5.
      sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      gate_r1_s1.release()
      fut.result(timeout=20.0)
      self.assertEqual(_active_ratio(sim.read_metrics()), 0.5)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_ft_degraded_sec_grows_below_min_workers_and_resets_to_zero_on_recovery(
      self,
  ):
    gate_r1 = fault_injection.FaultGate()
    update_gate = fault_injection.FaultGate()
    self.addCleanup(gate_r1.release)
    self.addCleanup(update_gate.release)

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=10.0,
            max_task_retries=1,
            poll_retry_budget_s=0.2,
        ),
    ) as sim:
      sim.samplers["rollout_1"].sample_gate = gate_r1
      sim.injector.on(
          worker_id="trainer_0",
          method_name="update",
          action=fault_injection.Block(update_gate),
          nth=1,
      )
      program = sim.build_program(
          num_prompts=2, max_steps=1, mini_batch_size=2, num_generations=2
      )
      fut = sim.start_program(program)

      self.assertTrue(gate_r1.entered.wait(timeout=10.0))
      snap_healthy = sim.read_metrics()
      self.assertEqual(_degraded_sec(snap_healthy, "min_workers"), 0.0)
      self.assertEqual(_degraded_sec(snap_healthy, "staging_slots"), 0.0)

      # Hard-kill rollout_1 -> active=1 < min_active_rollout_workers=2 starts
      # the degraded_sec("min_workers") timer immediately upon eviction.
      sim.scale_in("rollout_1", mode="hard_kill")
      gate_r1.release()
      self.assertTrue(update_gate.entered.wait(timeout=10.0))

      snap_d1 = sim.wait_until_metric(
          lambda s: _fleet(s, "active") == 1.0
          and _degraded_sec(s, "min_workers") >= 0.05
      )
      d1 = _degraded_sec(snap_d1, "min_workers")
      snap_d2 = sim.wait_until_metric(
          lambda s: _degraded_sec(s, "min_workers") > d1 + 0.02
      )
      self.assertGreater(_degraded_sec(snap_d2, "min_workers"), d1)
      self.assertEqual(_degraded_sec(snap_d2, "staging_slots"), 0.0)

      # Rejoin rollout_1 and promote at Step 0 weight sync -> resets to 0.0.
      sim.scale_out("rollout_1", override=True)
      sim.wait_until_metric(lambda s: _fleet(s, "pending_weight_sync") == 1.0)
      update_gate.release()
      fut.result(timeout=20.0)

      snap_recovered = sim.read_metrics()
      self.assertEqual(_fleet(snap_recovered, "active"), 2.0)
      self.assertEqual(_degraded_sec(snap_recovered, "min_workers"), 0.0)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_orchestrator_queue_groups_tracks_partial_scored_and_drained_groups(
      self,
  ):
    partial_gate = fault_injection.FaultGate()
    reward_gate = fault_injection.FaultGate()
    fwd_gate = fault_injection.FaultGate()
    for gate in (partial_gate, reward_gate, fwd_gate):
      self.addCleanup(gate.release)

    gated_first_reward = [True]

    def _gated_reward(prompts, completions, group_index, **kwargs):
      del prompts, completions, kwargs
      if gated_first_reward[0]:
        gated_first_reward[0] = False
        reward_gate.wait_sync(timeout=10.0)
      return [1.0 if g % 2 == 0 else -1.0 for g in group_index]

    target_g1_id = datatypes.format_traj_id("prompt_0", 1)
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        max_concurrency=8,
        trainer_fwd_bwd_gate=fwd_gate,
    ) as sim:
      sim_lib.gate_sampler_by_prompt(
          sim.samplers["rollout_0"],
          tag_gates=((target_g1_id, partial_gate),),
      )
      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          num_generations=2,
          max_staleness=1,
          reward_fns=[_gated_reward],
      )
      fut = sim.start_program(program)

      # With prompt_0:g1 held and prompt_0:g0 finished, raw_partial >= 1.
      self.assertTrue(partial_gate.entered.wait(timeout=10.0))
      self.assertTrue(reward_gate.entered.wait(timeout=10.0))
      snap_partial = sim.wait_until_metric(
          lambda s: _queue_groups(s, "raw_partial") >= 1.0
      )
      self.assertGreaterEqual(_queue_groups(snap_partial, "raw_partial"), 1.0)

      # Release prompt_0:g1 while the first critique call is held -> subsequent
      # completed groups wait inside `raw_q` (`raw_ready >= 1`).
      partial_gate.release()
      snap_ready = sim.wait_until_metric(
          lambda s: _queue_groups(s, "raw_ready") >= 1.0
      )
      self.assertGreaterEqual(_queue_groups(snap_ready, "raw_ready"), 1.0)

      # Release scoring; Step 0 enters fwd_gate while Step 1's 2 groups
      # complete scoring and buffer inside `scored_q`.
      reward_gate.release()
      self.assertTrue(fwd_gate.entered.wait(timeout=10.0))
      snap_scored = sim.wait_until_metric(
          lambda s: _queue_groups(s, "scored") == 2.0
      )
      self.assertEqual(_queue_groups(snap_scored, "scored"), 2.0)

      sim.fake_trainer.fwd_bwd_gate = None
      fwd_gate.release()
      fut.result(timeout=20.0)

      snap_drained = sim.read_metrics()
      for queue_name in ("raw_partial", "raw_ready", "scored"):
        self.assertEqual(_queue_groups(snap_drained, queue_name), 0.0)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_env_time_sec_captures_cold_sandbox_reset_latency_distinct_from_sampler(
      self,
  ):
    reset_gate = fault_injection.FaultGate()
    self.addCleanup(reset_gate.release)
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        max_concurrency=4,
        env_reset_gate=reset_gate,
    ) as sim:
      program = sim.build_program(
          num_prompts=2, max_steps=1, mini_batch_size=2, num_generations=2
      )
      fut = sim.start_program(program)

      self.assertTrue(reset_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: _inflight(s, "rollout_0", phase="env") == 4.0
      )
      time.sleep(0.15)
      reset_gate.release()
      fut.result(timeout=20.0)

      snap = sim.read_metrics()
      reset_sum = otel_testing.single_value(
          snap,
          otel_registry.ROLLOUT_ENV_TIME_SPEC.name,
          worker_id="rollout_0",
          op="reset",
      )
      reset_count = otel_testing.histogram_count(
          snap,
          otel_registry.ROLLOUT_ENV_TIME_SPEC.name,
          worker_id="rollout_0",
          op="reset",
      )
      step_count = otel_testing.histogram_count(
          snap,
          otel_registry.ROLLOUT_ENV_TIME_SPEC.name,
          worker_id="rollout_0",
          op="step",
      )
      sampler_sum = otel_testing.single_value(
          snap,
          otel_registry.ROLLOUT_SAMPLER_TIME_SPEC.name,
          worker_id="rollout_0",
      )

      self.assertEqual(reset_count, 4)
      self.assertGreaterEqual(reset_sum, 0.14)
      self.assertGreaterEqual(step_count, 4)
      self.assertGreater(reset_sum, sampler_sum)
    sim.wait_for_threads_clean(timeout=5.0)


if __name__ == "__main__":
  absltest.main()
