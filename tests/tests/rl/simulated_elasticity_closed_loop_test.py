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

"""Phase 3a closed-loop CPU elasticity policy benchmark tests.

Wires `SimulatedAutoscaler` (`MinimalKedaPolicy` vs. `GuardedKedaPolicy`) onto
the live `SimulatedElasticCluster` harness (real gRPC, real per-instance
OpenTelemetry readers, real `VllmPrometheusStatsReader`) to verify all eleven
Phase 3a closed-loop autoscaling scenarios:
  1. Step-0 cold-start scale-out and scale-in lock.
  2. Slow cold-boot duplicate-boot guard.
  3. Prometheus stale-series immunity and absent-metric hold.
  4. Zero-load sync valley (`partial_rollout=False`) and long-context KV
     headroom (`N - 1`).
  5. Workload drift and sequential 1-replica-at-a-time scale-in.
  6. Cold sandbox environment stall and weight-sync pause vetoes.
  7. Floor Guard (`delta_T < G_min`) latch, serial latency floor, and 50%
     demand-surge reset.
  8. Hung sampler evict-not-scale-out replacement veto.
  9. Off-policy stale-drop (`max_staleness=2`) scale-out trigger and shrink
     veto.
  10. Live cap edits, operator pause/resume, and Kueue preemption/recovery.
  11. Seeded chaos endurance over 8 steps.
"""

from __future__ import annotations

from collections.abc import Callable
import random
import threading
from typing import Any

from absl.testing import absltest
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fault_injection
from tunix.tests.rl import simulated_autoscaler as auto_lib
from tunix.tests.rl import simulated_elastic_cluster as sim_lib


class _StepStepper:
  """Manages per-step `env_controller.reset_gate` barriers across a run."""

  def __init__(
      self,
      sim: sim_lib.SimulatedElasticCluster,
      num_steps: int,
      add_cleanup: Callable[..., Any],
      *,
      on_step_end: Callable[[int, Any], None] | None = None,
  ) -> None:
    self._sim = sim
    self._num_steps = num_steps
    self._extra_on_step_end = on_step_end
    self.gates = [fault_injection.FaultGate() for _ in range(num_steps)]
    for gate in self.gates:
      add_cleanup(gate.release)

  def on_step_end(self, step: int, metrics: Any) -> None:
    """Arms the next step's reset gate when `step` commits."""
    if self._extra_on_step_end is not None:
      self._extra_on_step_end(step, metrics)
    if step + 1 < self._num_steps:
      self._sim.env_controller.reset_gate = self.gates[step + 1]

  def wait_step(
      self,
      step: int,
      *,
      active_workers: int | None = None,
      check_step: bool = True,
      timeout: float = 10.0,
  ) -> None:
    """Waits for `step`'s reset barrier and expected trainer/active metrics."""
    if not self.gates[step].entered.wait(timeout=timeout):
      raise AssertionError(f"Timed out waiting for step {step} reset gate.")
    if not check_step and active_workers is None:
      return
    self._sim.wait_until_metric(
        lambda s: (
            not check_step or s.training_step(mode="train") == float(step)
        )
        and (
            active_workers is None
            or s.fleet_workers("active") == float(active_workers)
        )
    )

  def release_step(self, step: int) -> None:
    """Clears `reset_gate` and releases the barrier for `step`."""
    self._sim.env_controller.reset_gate = None
    self.gates[step].release()

  def release_all(self) -> None:
    for gate in self.gates:
      gate.release()


def _advance_idle_clock(
    sim: sim_lib.SimulatedElasticCluster,
    clock: list[float],
    *,
    delta_s: float,
    phase: str,
    require_v0_release: bool = True,
) -> None:
  """Waits until `DeviceIdleTracker` is armed, then advances `clock`."""
  snap = sim.wait_until_metric(
      lambda s: (not require_v0_release or sim.fake_trainer.release_calls >= 1)
      and s.trainer_idle_current(phase=phase) >= 0.0
  )
  baseline = snap.trainer_idle_current(phase=phase)
  clock[0] += delta_s
  sim.wait_until_metric(
      lambda s: s.trainer_idle_current(phase=phase) >= baseline + delta_s - 1e-6
  )


_SCENARIO9_UNGATED_PROMPTS = frozenset(
    f"prompt_{i}_" for i in (0, 1, 2, 3, 4, 6)
)


class SimulatedElasticityClosedLoopTest(absltest.TestCase):

  # Scenario 1: Step-0 cold-start scale-out on live warmup idle and scale-in
  # lock until Step 0 commits.
  def test_step0_cold_start_scale_out_and_scale_in_lock(self):
    clock = [100.0]
    gate_s0 = fault_injection.FaultGate()
    self.addCleanup(gate_s0.release)
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_in_stabilization_ticks=1,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      sim.samplers["rollout_0"].sample_gate = gate_s0
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.3, decode_tokens=10
      )
      program = sim.build_program(num_prompts=4, max_steps=2, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(gate_s0.entered.wait(timeout=10.0))
      # Wait until all four Step-0 trajectories (mini_batch_size=2 x
      # num_generations=2) have exited env.reset() into sample_gate before
      # advancing clock by +5.0 s (so cold-sandbox veto does not fire).
      sim.wait_until_metric(
          lambda s: s.inflight("rollout_0", phase="env") == 0.0
          and s.inflight("rollout_0", phase="sampling") >= 4.0
      )
      _advance_idle_clock(sim, clock, delta_s=5.0, phase="warmup")
      act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
      auto = auto_lib.SimulatedAutoscaler(
          policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
      )
      dec = auto.step(now_s=clock[0])
      self.assertEqual(dec.action, "scale_out")
      self.assertEqual(dec.reason, "warmup_idle_scale_out")
      self.assertEqual(dec.target_replicas, 2)

      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      gate_s0.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

    # Second cluster starting at 2 workers on Step 0 with 0 idle and 0 sampling:
    # Guarded locks scale-in until Step 0 commits; Minimal shrinks immediately.
    clock_lock = [200.0]
    env_gate = fault_injection.FaultGate()
    self.addCleanup(env_gate.release)
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        env_reset_gate=env_gate,
        trainer_idle_clock=lambda: clock_lock[0],
    ) as sim:
      for wid in ("rollout_0", "rollout_1"):
        sim.set_vllm_prometheus_stats(
            wid, running=0, waiting=0, kv_usage=0.1, decode_tokens=0
        )
      program = sim.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(env_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: s.trainer_idle_current(phase="warmup") >= 0.0
      )
      act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
      obs = act.read_observation(tick=0, now_s=clock_lock[0])
      self.assertEqual(obs.training_step, 0)

      g_dec = auto_lib.GuardedKedaPolicy(cfg).evaluate(obs, cfg.bounds)
      m_dec = auto_lib.MinimalKedaPolicy(cfg).evaluate(obs, cfg.bounds)
      self.assertEqual(g_dec.action, "hold")
      self.assertEqual(g_dec.veto, "step0_scale_in_lock")
      self.assertEqual(m_dec.action, "scale_in")

      env_gate.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=2,
          expected_policy_version=1,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 2: Slow cold-boot duplicate-boot guard holds desired replicas at 2
  # across 3 poll ticks while rollout_1 is blocked in `initialize`.
  def test_slow_cold_boot_duplicate_boot_guard(self):
    clock = [100.0]
    sample_gate = fault_injection.FaultGate()
    boot_gate = fault_injection.FaultGate()
    self.addCleanup(sample_gate.release)
    self.addCleanup(boot_gate.release)
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_out_cooldown_ticks=0,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      sim.samplers["rollout_0"].sample_gate = sample_gate
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=2, waiting=1, kv_usage=0.8, decode_tokens=50
      )
      sim.injector.on(
          worker_id="rollout_1",
          method_name="initialize",
          action=fault_injection.Block(boot_gate),
      )
      program = sim.build_program(num_prompts=4, max_steps=2, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(sample_gate.entered.wait(timeout=10.0))
      _advance_idle_clock(sim, clock, delta_s=5.0, phase="warmup")
      act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
      auto = auto_lib.SimulatedAutoscaler(
          policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
      )

      # Tick 0 scales 1 -> 2, booting rollout_1 which blocks in `initialize`.
      d0 = auto.step(now_s=clock[0])
      self.assertEqual(d0.action, "scale_out")
      self.assertTrue(boot_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(lambda s: s.fleet_workers("registered") == 1.0)

      # Across 3 subsequent poll ticks with advancing decode_tokens, Guarded
      # holds desired replicas at 2 while Minimal would duplicate-boot.
      minimal_policy = auto_lib.MinimalKedaPolicy(cfg)
      for i in range(1, 4):
        clock[0] += 2.0
        sim.set_vllm_prometheus_stats("rollout_0", decode_tokens=50 + i * 40)
        obs_peek = act.peek_observation(tick=i, now_s=clock[0])
        self.assertEqual(
            minimal_policy.evaluate(obs_peek, cfg.bounds).action, "scale_out"
        )
        dec = auto.step(now_s=clock[0])
        self.assertEqual(dec.action, "hold")
        self.assertEqual(dec.veto, "joining_in_progress")
        self.assertEqual(dec.target_replicas, 2)

      sc = auto.scorecard()
      self.assertEqual(sc.scale_out_count, 1)
      self.assertEqual(sc.wasted_boots, 0)
      self.assertEqual(sc.veto_counts["joining_in_progress"], 3)

      # Release boot_gate so rollout_1 reaches pending_weight_sync before step 0
      # finishes and promotes to active on step 0's weight sync.
      boot_gate.release()
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      sample_gate.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 3: Prometheus stale-series immunity (300 s frozen reader) and
  # absent-metric hold.
  def test_prometheus_stale_series_and_absent_metric_hold(self):
    stale_clock = [100.0]
    gate_r2 = fault_injection.FaultGate()
    self.addCleanup(gate_r2.release)
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=3, max_replicas=4),
        scale_out_cooldown_ticks=0,
    )

    # Absent-metric hold before cluster emits core gauges.
    absent_obs, _, _ = auto_lib.extract_observation_from_snapshot(
        sim_lib.ElasticMetricSnapshot({}),
        tick=0,
        now_s=0.0,
        active_worker_ids=(),
    )
    absent_dec = auto_lib.GuardedKedaPolicy(cfg).evaluate(
        absent_obs, cfg.bounds
    )
    self.assertEqual(absent_dec.action, "hold")
    self.assertEqual(absent_dec.veto, "absent_metrics")

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=3,
        clock_fn=lambda: stale_clock[0],
        trainer_idle_clock=lambda: 100.0,
    ) as sim:
      sim.samplers["rollout_2"].sample_gate = gate_r2
      for wid in ("rollout_0", "rollout_1", "rollout_2"):
        sim.set_vllm_prometheus_stats(
            wid, running=1, waiting=0, kv_usage=0.3, decode_tokens=50
        )

      stepper = _StepStepper(sim, num_steps=2, add_cleanup=self.addCleanup)
      program = sim.build_program(
          num_prompts=6,
          max_steps=2,
          mini_batch_size=3,
          on_step_end=stepper.on_step_end,
      )
      fut = sim.start_program(program)

      self.assertTrue(gate_r2.entered.wait(timeout=10.0))
      # Kill busy rollout_2 with a 300 s frozen Prometheus stale-series window.
      sim.scale_in("rollout_2", mode="sigterm", grace=0.2, stale_ttl_s=300.0)
      gate_r2.release()
      stepper.wait_step(1, active_workers=2)

      # At t + 10 s (still inside 300 s stale window): Prometheus still reports
      # 3 worker series and trainer_idle_clock is frozen (idle=0s), so Minimal
      # holds directly on live `obs_stale` and misses replacement, while Guarded
      # trusts orchestrator active==2 < min_replicas=3 and scales out rollout_3.
      stale_clock[0] = 110.0
      act = auto_lib.SimulatedElasticClusterActuator(
          sim, program=program, include_stale=True
      )
      obs_stale = act.peek_observation(tick=0, now_s=stale_clock[0])
      self.assertEqual(obs_stale.active_workers, 2)
      self.assertEqual(obs_stale.observed_worker_count, 3)
      self.assertEqual(obs_stale.trainer_idle_s, 0.0)
      self.assertEqual(
          auto_lib.MinimalKedaPolicy(cfg)
          .evaluate(obs_stale, cfg.bounds)
          .action,
          "hold",
      )

      auto = auto_lib.SimulatedAutoscaler(
          policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
      )
      dec = auto.step(now_s=stale_clock[0])
      self.assertEqual(dec.action, "scale_out")
      self.assertEqual(dec.reason, "below_min_replicas")
      self.assertEqual(auto.scorecard().wasted_boots, 0)

      # Wait for rollout_3 to reach pending_weight_sync before releasing Step 1
      # so promotion on Step 1's weight sync is deterministic.
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(1)

      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=3,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 4: `partial_rollout=False` zero-load sync valleys are ignored by
  # sliding-window inflight, and long-context `N - 1` KV headroom (> 70%)
  # vetoes unsafe shrink.
  def test_zero_load_valley_and_long_context_kv_headroom(self):
    clock = [100.0]
    transfer_gate = fault_injection.FaultGate()
    step1_sample_gate = fault_injection.FaultGate()
    step2_sample_gate = fault_injection.FaultGate()
    self.addCleanup(transfer_gate.release)
    self.addCleanup(step1_sample_gate.release)
    self.addCleanup(step2_sample_gate.release)
    handler = fake_cluster.RecordingFaultHandler()
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_in_stabilization_ticks=1,
        valley_window_ticks=3,
        scale_in_kv_headroom_threshold=0.70,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        partial_rollout=False,
        drain_timeout_s=0.3,
        weight_sync_handler=handler,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      for wid in ("rollout_0", "rollout_1"):
        sim.set_vllm_prometheus_stats(
            wid, running=2, waiting=0, kv_usage=0.3, decode_tokens=50
        )

      def _on_step_begin(step: int) -> None:
        if step == 1:
          handler.transfer_gate = transfer_gate

      def _on_step_end(step: int, metrics: object) -> None:
        del metrics
        if step == 0:
          sim.samplers["rollout_0"].sample_gate = step1_sample_gate
          sim.samplers["rollout_1"].sample_gate = step1_sample_gate
        elif step == 1:
          sim_lib.pin_first_sample(sim.samplers["rollout_0"], step2_sample_gate)

      program = sim.build_program(
          num_prompts=6,
          max_steps=3,
          mini_batch_size=2,
          on_step_begin=_on_step_begin,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)
      try:
        # Step 1 active sampling tick primes the sliding window with both
        # workers actively sampling (`total_sampling >= 2.0 > 2 * 0.5`).
        self.assertTrue(step1_sample_gate.entered.wait(timeout=10.0))
        sim.wait_until_metric(
            lambda s: s.training_step(mode="train") == 1.0
            and s.inflight("rollout_0", phase="sampling") >= 1.0
            and s.inflight("rollout_1", phase="sampling") >= 1.0
        )
        act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
        g_policy = auto_lib.GuardedKedaPolicy(cfg)
        auto = auto_lib.SimulatedAutoscaler(
            policy=g_policy, actuator=act, config=cfg
        )
        d0 = auto.step(now_s=101.0)
        self.assertEqual(d0.action, "hold")
        self.assertEqual(d0.reason, "steady_healthy")

        # Release Step 1 sampling so Step 1 enters `partial_rollout=False` sync
        # valley (all inflight drained to 0 at `transfer_gate`).
        sim.samplers["rollout_0"].sample_gate = None
        sim.samplers["rollout_1"].sample_gate = None
        step1_sample_gate.release()
        self.assertTrue(transfer_gate.entered.wait(timeout=10.0))
        sim.wait_until_metric(
            lambda s: s.inflight("rollout_0", phase="sampling") == 0.0
            and s.inflight("rollout_1", phase="sampling") == 0.0
        )

        # Minimal shrinks inside the sync valley; Guarded holds via valley
        # window.
        obs_valley = act.peek_observation(tick=1, now_s=102.0)
        self.assertEqual(
            auto_lib.MinimalKedaPolicy(cfg)
            .evaluate(obs_valley, cfg.bounds)
            .action,
            "scale_in",
        )
        d_valley = auto.step(now_s=102.0)
        self.assertEqual(d_valley.action, "hold")
        self.assertEqual(d_valley.veto, "sync_valley_window")

        # Release transfer_gate; on Step 2 hold 1 low-slot long-context episode
        # (sampling=1 across 2 workers) with KV=0.45 each (projected N-1=0.90):
        # Guarded vetoes shrink via KV headroom.
        handler.transfer_gate = None
        transfer_gate.release()
        self.assertTrue(step2_sample_gate.entered.wait(timeout=10.0))
        sim.wait_until_metric(
            lambda s: s.training_step(mode="train") == 2.0
            and s.inflight("rollout_0", phase="sampling") >= 1.0
        )
        sim.set_vllm_prometheus_stats(
            "rollout_0", running=1, waiting=0, kv_usage=0.45, decode_tokens=100
        )
        sim.set_vllm_prometheus_stats(
            "rollout_1", running=0, waiting=0, kv_usage=0.45, decode_tokens=100
        )
        # Wait until rollout_0 holds strictly 1 pinned long-context episode and
        # rollout_1 has drained (`total_sampling == 1.0 <= 2 * 0.5`).
        sim.wait_until_metric(
            lambda s: s.inflight("rollout_0", phase="sampling") == 1.0
            and s.inflight("rollout_1", phase="sampling") == 0.0
        )
        # Advance decode_tokens on rollout_0 so hung detector sees progress.
        sim.set_vllm_prometheus_stats("rollout_0", decode_tokens=120)
        d_kv = auto.step(now_s=103.0)
        self.assertEqual(d_kv.action, "hold")
        self.assertEqual(d_kv.veto, "kv_headroom_n_minus_1")
        self.assertEqual(auto.scorecard().scale_in_count, 0)

        step2_sample_gate.release()
        fut.result(timeout=20.0)
        sim.assert_global_invariants(
            program=program,
            expected_steps=3,
            expected_active=2,
            expected_policy_version=3,
        )
      finally:
        step1_sample_gate.release()
        transfer_gate.release()
        step2_sample_gate.release()
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 5: Workload drift (heavy phase 1 -> 2 -> 3, then sustained light
  # phase shrinking sequentially 3 -> 2 -> 1 with zero thrash over 6 steps).
  def test_workload_drift_and_sequential_scale_in(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_out_cooldown_ticks=0,
        scale_in_stabilization_ticks=2,
        scale_in_cooldown_ticks=1,
        valley_window_ticks=1,
        floor_guard_min_gain_ratio=0.0,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        trainer_idle_clock=lambda: 100.0,
    ) as sim:
      # Give Step 0 a 0.6 s baseline duration so scaling 1 -> 2 shows real
      # step-time reduction and keeps Floor Guard unlatched during heavy drift.
      sim.fake_trainer.fwd_bwd_sleep_s = 0.6
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.8, decode_tokens=50
      )

      def _clear_step0_sleep(step: int, metrics: object) -> None:
        del metrics
        if step == 0:
          sim.fake_trainer.fwd_bwd_sleep_s = 0.0

      stepper = _StepStepper(
          sim,
          num_steps=6,
          add_cleanup=self.addCleanup,
          on_step_end=_clear_step0_sleep,
      )
      program = sim.build_program(
          num_prompts=12,
          max_steps=6,
          mini_batch_size=2,
          on_step_end=stepper.on_step_end,
      )
      fut = sim.start_program(program)
      act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
      auto = auto_lib.SimulatedAutoscaler(
          policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
      )

      # Step 1 boundary (after Step 0 committed): heavy (KV=0.8) -> 1 -> 2.
      stepper.wait_step(1)
      d0 = auto.step(now_s=101.0)
      self.assertEqual(d0.action, "scale_out")
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(1)

      # Step 2 boundary: rollout_1 promoted (active=2); still heavy -> 2 -> 3.
      stepper.wait_step(2, active_workers=2)
      sim.set_vllm_prometheus_stats(
          "rollout_1", running=1, waiting=0, kv_usage=0.8, decode_tokens=50
      )
      d1 = auto.step(now_s=102.0)
      self.assertEqual(d1.action, "scale_out")
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(2)

      # Step 3 boundary: rollout_2 promoted (active=3); holds steady at
      # moderate load (KV=0.5 -> projected N-1 KV = 0.75 > 0.70), then drifts
      # light (KV=0.1, idle=0.0, sampling=0.0) and shrinks 3 -> 2 (zero thrash).
      stepper.wait_step(3, active_workers=3)
      for wid in ("rollout_0", "rollout_1", "rollout_2"):
        sim.set_vllm_prometheus_stats(
            wid, running=1, waiting=0, kv_usage=0.5, decode_tokens=100
        )
      self.assertEqual(auto.step(now_s=102.5).action, "hold")

      for wid in ("rollout_0", "rollout_1", "rollout_2"):
        sim.set_vllm_prometheus_stats(
            wid, running=0, waiting=0, kv_usage=0.1, decode_tokens=120
        )
      self.assertEqual(auto.step(now_s=103.0).reason, "scale_in_stabilizing")
      d_s1 = auto.step(now_s=104.0)
      self.assertEqual(d_s1.action, "scale_in")
      self.assertEqual(d_s1.target_replicas, 2)
      stepper.release_step(3)

      # Step 4 boundary: rollout_2 evicted -> active=2; sequential 2 -> 1.
      stepper.wait_step(4, active_workers=2)
      self.assertEqual(auto.step(now_s=105.0).reason, "scale_in_stabilizing")
      d_s2 = auto.step(now_s=106.0)
      self.assertEqual(d_s2.action, "scale_in")
      self.assertEqual(d_s2.target_replicas, 1)
      stepper.release_step(4)

      # Step 5 boundary: active=1 (min_replicas) -> holds at_min_replicas.
      stepper.wait_step(5, active_workers=1)
      self.assertEqual(auto.step(now_s=107.0).reason, "at_min_replicas")
      stepper.release_step(5)

      fut.result(timeout=20.0)
      sc = auto.scorecard()
      self.assertEqual(sc.scale_out_count, 2)
      self.assertEqual(sc.scale_in_count, 2)
      self.assertEqual(sc.wasted_boots, 0)
      self.assertEqual(sc.thrash_count, 0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=6,
          expected_active=1,
          expected_policy_version=6,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 6: Cold sandbox (`phase="env"`, low KV, 0 waiting) and weight-sync
  # pause (`phase="paused"`, `sampling == 0`) vetoes vs. Minimal wasted boots.
  def test_cold_sandbox_and_weight_sync_pause_vetoes(self):
    clock = [100.0]
    env_gate = fault_injection.FaultGate()
    turn0_gate = fault_injection.FaultGate()
    trainer_gate = fault_injection.FaultGate()
    transfer_gate = fault_injection.FaultGate()
    for gate in (env_gate, turn0_gate, trainer_gate, transfer_gate):
      self.addCleanup(gate.release)
    handler = fake_cluster.RecordingFaultHandler()
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_out_cooldown_ticks=0,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        partial_rollout=True,
        max_concurrency=8,
        env_reset_gate=env_gate,
        env_reset_gate_limit=3,
        trainer_fwd_bwd_gate=trainer_gate,
        weight_sync_handler=handler,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.05, decode_tokens=50
      )
      sim_lib.pin_first_sample(sim.samplers["rollout_0"], turn0_gate)

      def _on_step_begin(step: int) -> None:
        if step == 0:
          handler.transfer_gate = transfer_gate

      program = sim.build_program(
          num_prompts=6,
          max_steps=2,
          mini_batch_size=2,
          max_staleness=1,
          on_step_begin=_on_step_begin,
      )
      fut = sim.start_program(program)
      try:
        # Phase A: Cold sandbox stall (3 in env, <= 1 sampling, low KV, 0 wait).
        sim.wait_until_metric(
            lambda s: s.inflight("rollout_0", phase="env") == 3.0
        )
        _advance_idle_clock(sim, clock, delta_s=5.0, phase="warmup")
        act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
        auto = auto_lib.SimulatedAutoscaler(
            policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
        )
        obs_env = act.peek_observation(tick=0, now_s=clock[0])
        self.assertEqual(
            auto_lib.MinimalKedaPolicy(cfg)
            .evaluate(obs_env, cfg.bounds)
            .action,
            "scale_out",
        )
        d_env = auto.step(now_s=clock[0])
        self.assertEqual(d_env.action, "hold")
        self.assertEqual(d_env.veto, "cold_sandbox_stall")

        # Release env_gate so Step 0 finishes rollouts and enters weight sync
        # with `turn0_gate` pinned mid-sampling -> reclassified to `paused`.
        env_gate.release()
        self.assertTrue(turn0_gate.entered.wait(timeout=10.0))
        self.assertTrue(trainer_gate.entered.wait(timeout=10.0))
        sim.fake_trainer.fwd_bwd_gate = None
        trainer_gate.release()
        self.assertTrue(transfer_gate.entered.wait(timeout=10.0))
        sim.wait_until_metric(
            lambda s: s.inflight("rollout_0", phase="paused") >= 1.0
            and s.inflight("rollout_0", phase="sampling") == 0.0
        )
        _advance_idle_clock(
            sim, clock, delta_s=7.0, phase="steady", require_v0_release=False
        )
        obs_pause = act.peek_observation(tick=1, now_s=clock[0])
        self.assertEqual(
            auto_lib.MinimalKedaPolicy(cfg)
            .evaluate(obs_pause, cfg.bounds)
            .action,
            "scale_out",
        )
        d_pause = auto.step(now_s=clock[0])
        self.assertEqual(d_pause.action, "hold")
        self.assertEqual(d_pause.veto, "weight_sync_pause")

        sc = auto.scorecard()
        self.assertEqual(sc.scale_out_count, 0)
        self.assertEqual(sc.wasted_boots, 0)
        self.assertEqual(sc.veto_counts["cold_sandbox_stall"], 1)
        self.assertEqual(sc.veto_counts["weight_sync_pause"], 1)

        handler.transfer_gate = None
        transfer_gate.release()
        turn0_gate.release()
        fut.result(timeout=20.0)
        sim.assert_global_invariants(
            program=program,
            expected_steps=2,
            expected_active=1,
            expected_policy_version=2,
        )
      finally:
        env_gate.release()
        trainer_gate.release()
        transfer_gate.release()
        turn0_gate.release()
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 7: Floor Guard latches when `N -> N+1` hits a single-trajectory
  # serial floor (`delta_T / T_prev < G_min`), vetoing `N+1 -> N+2`, and resets
  # on a >= 50% demand surge.
  def test_floor_guard_latch_and_serial_latency_floor(self):
    # Warm up Step 0 first, then measure warm Step 1 (`T_before`) vs. warm
    # Step 2 (`T_after`) under a constant 0.25 s per-step serial floor so
    # `gain ~ 0% << 50%` deterministically without Step-0 cold-start jitter.
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_out_cooldown_ticks=0,
        floor_guard_min_gain_ratio=0.50,
        floor_guard_surge_ratio=0.50,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        trainer_idle_clock=lambda: 100.0,
    ) as sim:
      sim.fake_trainer.fwd_bwd_sleep_s = 0.25
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.2, decode_tokens=50
      )

      stepper = _StepStepper(sim, num_steps=4, add_cleanup=self.addCleanup)
      program = sim.build_program(
          num_prompts=8,
          max_steps=4,
          mini_batch_size=2,
          on_step_end=stepper.on_step_end,
      )
      fut = sim.start_program(program)
      act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
      g_policy = auto_lib.GuardedKedaPolicy(cfg)
      auto = auto_lib.SimulatedAutoscaler(
          policy=g_policy, actuator=act, config=cfg
      )

      # Step 1 boundary: consume cold-start Step 0 duration on a baseline hold
      # tick so Step 1's warm duration is isolated as `T_before`.
      stepper.wait_step(1)
      self.assertEqual(auto.step(now_s=100.5).action, "hold")
      stepper.release_step(1)

      # Step 2 boundary (warm Step 1 committed at N=1, ~0.25s floor) -> scale
      # 1 -> 2, recording warm Step 1 as `T_before`.
      stepper.wait_step(2)
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=1, kv_usage=0.8, decode_tokens=80
      )
      d0 = auto.step(now_s=101.0)
      self.assertEqual(d0.action, "scale_out")
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(2)

      # Step 3 boundary (warm Step 2 committed and rollout_1 promoted to
      # active=2, still ~0.25s floor) -> gain ~ 0% < 50% latches Floor Guard
      # and vetoes 2 -> 3 (Minimal wastes a boot).
      stepper.wait_step(3, active_workers=2)
      sim.set_vllm_prometheus_stats(
          "rollout_1", running=1, waiting=0, kv_usage=0.8, decode_tokens=50
      )
      obs_latched = act.peek_observation(tick=2, now_s=102.0)
      self.assertEqual(
          auto_lib.MinimalKedaPolicy(cfg)
          .evaluate(obs_latched, cfg.bounds)
          .action,
          "scale_out",
      )
      d1 = auto.step(now_s=102.0)
      self.assertEqual(d1.action, "hold")
      self.assertEqual(d1.veto, "floor_guard_latched")
      self.assertTrue(g_policy.floor_guard_latched)
      self.assertEqual(auto.scorecard().wasted_boots, 0)

      # Demand surges >= 50% (waiting 1 -> 4) -> latch resets, allows 2 -> 3.
      sim.set_vllm_prometheus_stats("rollout_0", waiting=4)
      d2 = auto.step(now_s=103.0)
      self.assertEqual(d2.action, "scale_out")
      self.assertFalse(g_policy.floor_guard_latched)
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(3)

      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=4,
          expected_active=3,
          expected_policy_version=4,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 8: Hung sampler (`sampling >= 1`, `0 tok/s`) triggers replacement
  # veto instead of scaling out TPU replicas.
  def test_hung_sampler_evict_not_scale_out_veto(self):
    clock = [100.0]
    hang_gate = fault_injection.FaultGate()
    self.addCleanup(hang_gate.release)
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        hung_decode_stall_ticks=2,
        scale_out_cooldown_ticks=0,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      sim.samplers["rollout_1"].sample_gate = hang_gate
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.2, decode_tokens=50
      )
      sim.set_vllm_prometheus_stats(
          "rollout_1", running=1, waiting=0, kv_usage=0.2, decode_tokens=0
      )

      stepper = _StepStepper(sim, num_steps=2, add_cleanup=self.addCleanup)
      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          on_step_end=stepper.on_step_end,
      )
      fut = sim.start_program(program)

      self.assertTrue(hang_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: s.inflight("rollout_1", phase="sampling") >= 1.0
      )
      act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
      auto = auto_lib.SimulatedAutoscaler(
          policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
      )

      # Tick 0: first observation of rollout_1 at decode_tokens=0 (streak=1).
      _advance_idle_clock(sim, clock, delta_s=1.0, phase="warmup")
      self.assertEqual(auto.step(now_s=clock[0]).action, "hold")

      # Tick 1: trainer idle climbs to 6s while rollout_1 decode_tokens stays 0.
      # Minimal scales out (wasted boot); Guarded replaces hung rollout_1.
      _advance_idle_clock(
          sim, clock, delta_s=5.0, phase="warmup", require_v0_release=False
      )
      sim.set_vllm_prometheus_stats("rollout_0", decode_tokens=100)
      obs_hung = act.peek_observation(tick=1, now_s=clock[0])
      self.assertEqual(
          auto_lib.MinimalKedaPolicy(cfg).evaluate(obs_hung, cfg.bounds).action,
          "scale_out",
      )
      d1 = auto.step(now_s=clock[0])
      self.assertEqual(d1.action, "replace")
      self.assertEqual(d1.veto, "hung_sampler_replace")
      self.assertEqual(d1.victim_worker_id, "rollout_1")
      self.assertEqual(auto.scorecard().wasted_boots, 0)
      self.assertEqual(auto.scorecard().replace_count, 1)

      hang_gate.release()
      # Wait at Step 1 boundary until the replacement rollout_1 is either
      # already promoted (`active == 2.0`) or queued for Step 1's weight sync
      # (`pending_weight_sync == 1.0`) so promotion is deterministic.
      stepper.wait_step(1, check_step=False)
      sim.wait_until_metric(
          lambda s: s.fleet_workers("active") == 2.0
          or s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(1)

      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 9: Off-policy stale-drop (`max_staleness=2`) triggers scale-out
  # and vetoes scale-in even while buffered work masks trainer `steady` idle.
  def test_off_policy_stale_drop_trigger_and_shrink_veto(self):
    clock = [300.0]
    stale_prompt_gate = fault_injection.FaultGate()
    rollout_gate = fault_injection.FaultGate()
    self.addCleanup(stale_prompt_gate.release)
    self.addCleanup(rollout_gate.release)
    step2_done = threading.Event()
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=2),
        scale_out_cooldown_ticks=0,
        scale_in_stabilization_ticks=2,
        valley_window_ticks=1,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        max_concurrency=16,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=0, waiting=0, kv_usage=0.1, decode_tokens=50
      )
      sim_lib.gate_sampler_by_prompt(
          sim.samplers["rollout_0"],
          tag_gates=(("prompt_5_", stale_prompt_gate),),
          ungated_tags=_SCENARIO9_UNGATED_PROMPTS,
          default_gate=rollout_gate,
      )

      def _on_step_end(step: int, metrics: object) -> None:
        del metrics
        if step == 2:
          step2_done.set()

      program = sim.build_program(
          num_prompts=16,
          max_steps=4,
          mini_batch_size=2,
          max_staleness=2,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)
      try:
        self.assertTrue(stale_prompt_gate.entered.wait(timeout=10.0))
        self.assertTrue(step2_done.wait(timeout=10.0))
        self.assertTrue(rollout_gate.entered.wait(timeout=10.0))
        sim.wait_until_metric(lambda s: s.training_step(mode="train") == 3.0)

        act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
        auto = auto_lib.SimulatedAutoscaler(
            policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
        )
        # Tick 0 baseline before stale drop (`skipped_prompt_count == 0`).
        self.assertEqual(auto.step(now_s=clock[0]).action, "hold")

        # Release v0 prompt_5 at policy_version=3 -> recorded in skipped set
        # while clock is frozen (steady idle == 0.0).
        stale_prompt_gate.release()
        assert program.dispatch_window is not None
        dw = program.dispatch_window
        sim.wait_until_metric(lambda _: "prompt_5" in dw.skipped_prompt_ids)

        # Minimal misses masked stale drop; Guarded scales 1 -> 2 on stale drop.
        obs_drop = act.peek_observation(tick=1, now_s=clock[0])
        self.assertEqual(obs_drop.skipped_prompt_count, 1)
        self.assertEqual(
            auto_lib.MinimalKedaPolicy(cfg)
            .evaluate(obs_drop, cfg.bounds)
            .action,
            "hold",
        )
        d_scale = auto.step(now_s=clock[0])
        self.assertEqual(d_scale.action, "scale_out")
        self.assertEqual(d_scale.reason, "stale_drop_scale_out")
        self.assertEqual(auto.scorecard().wasted_boots, 0)

        sim.wait_until_metric(
            lambda s: s.fleet_workers("pending_weight_sync") == 1.0
        )
        rollout_gate.release()
        fut.result(timeout=20.0)

        # Step 3 promoted rollout_1 (active=2); subsequent low-load tick is
        # still vetoed by `stale_drop_shrink_veto`.
        sim.set_vllm_prometheus_stats(
            "rollout_1", running=0, waiting=0, kv_usage=0.1, decode_tokens=50
        )
        d_veto = auto.step(now_s=clock[0])
        self.assertEqual(d_veto.action, "hold")
        self.assertEqual(d_veto.veto, "stale_drop_shrink_veto")
        sim.assert_global_invariants(
            program=program,
            expected_steps=4,
            expected_active=2,
            expected_policy_version=4,
        )
      finally:
        stale_prompt_gate.release()
        rollout_gate.release()
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 10: Live cap edits (raise/lower), operator pause/resume, and Kueue
  # preemption with quota restoration.
  def test_live_cap_edits_pause_resume_and_kueue_preemption(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_out_cooldown_ticks=0,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        trainer_idle_clock=lambda: 100.0,
    ) as sim:
      for wid in ("rollout_0", "rollout_1"):
        sim.set_vllm_prometheus_stats(
            wid, running=1, waiting=0, kv_usage=0.8, decode_tokens=50
        )

      stepper = _StepStepper(sim, num_steps=5, add_cleanup=self.addCleanup)
      program = sim.build_program(
          num_prompts=10,
          max_steps=5,
          mini_batch_size=2,
          on_step_end=stepper.on_step_end,
      )
      fut = sim.start_program(program)
      act = auto_lib.SimulatedElasticClusterActuator(sim, program=program)
      auto = auto_lib.SimulatedAutoscaler(
          policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
      )

      # Step 1 boundary: pause autoscaler -> holds despite high KV; then
      # resume with live cap lowered to max_replicas=1 -> scales in 2 -> 1.
      stepper.wait_step(1)
      auto.pause()
      self.assertEqual(auto.step(now_s=101.0).veto, "paused_by_operator")
      auto.resume()
      auto.set_bounds(max_replicas=1)
      d_cap = auto.step(now_s=102.0)
      self.assertEqual(d_cap.action, "scale_in")
      self.assertEqual(d_cap.reason, "above_max_replicas")
      stepper.release_step(1)

      # Step 2 boundary: rollout_1 evicted -> active=1; raise max_replicas=3
      # -> scales out 1 -> 2.
      stepper.wait_step(2, active_workers=1)
      auto.set_bounds(max_replicas=3)
      d_grow = auto.step(now_s=103.0)
      self.assertEqual(d_grow.action, "scale_out")
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(2)

      # Step 3 boundary: rollout_2 promoted (active=2); Kueue preempts
      # rollout_2 with cap=1 -> holds at 1 despite operator max_replicas=3.
      stepper.wait_step(3, active_workers=2)
      victim = auto.kueue_preempt(cap_replicas=1)
      self.assertEqual(victim, "rollout_2")
      stepper.release_step(3)

      # Step 4 boundary: active=1 under Kueue cap=1 -> holds; restore quota
      # -> regrows 1 -> 2.
      stepper.wait_step(4, active_workers=1)
      self.assertEqual(auto.step(now_s=104.0).reason, "at_max_replicas")
      auto.kueue_restore_quota()
      self.assertEqual(auto.step(now_s=105.0).action, "scale_out")
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      stepper.release_step(4)

      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=5,
          expected_active=2,
          expected_policy_version=5,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 11: Seeded chaos endurance over 8 steps combining slow cold-boots,
  # busy-worker hard kills (with 300 s stale Prometheus series), Kueue
  # preemptions, and heavy/light workload drift.
  def test_seeded_chaos_endurance(self):
    rng = random.Random(20261210)
    clock = [100.0]
    num_steps = 8
    slow_boot_gate = fault_injection.FaultGate()
    busy_kill_gate = fault_injection.FaultGate()
    for gate in (slow_boot_gate, busy_kill_gate):
      self.addCleanup(gate.release)

    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_out_cooldown_ticks=1,
        scale_in_stabilization_ticks=2,
        scale_in_cooldown_ticks=1,
        valley_window_ticks=1,
        floor_guard_min_gain_ratio=0.0,
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        clock_fn=lambda: clock[0],
        trainer_idle_clock=lambda: 100.0,
    ) as sim:
      stepper = _StepStepper(
          sim, num_steps=num_steps, add_cleanup=self.addCleanup
      )
      # mini_batch_size=3 ensures all 3 active workers receive work on Step 2
      # so the seeded busy-worker hard kill hits an actively sampling worker.
      program = sim.build_program(
          num_prompts=num_steps * 3,
          max_steps=num_steps,
          mini_batch_size=3,
          on_step_end=stepper.on_step_end,
      )
      fut = sim.start_program(program)
      act = auto_lib.SimulatedElasticClusterActuator(
          sim, program=program, include_stale=True
      )
      auto = auto_lib.SimulatedAutoscaler(
          policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
      )
      try:
        for step in range(1, num_steps):
          stepper.wait_step(step, timeout=15.0)
          active_ids = act.active_rollout_worker_ids()
          heavy = step in (1, 4, 5)
          for wid in active_ids:
            sim.set_vllm_prometheus_stats(
                wid,
                running=2 if heavy else 0,
                waiting=1 if heavy else 0,
                kv_usage=0.8 if heavy else 0.1,
                decode_tokens=100 + step * 50,
            )

          if step == 1:
            # Chaos 1: slow cold-boot on rollout_2 + duplicate-boot veto check.
            sim.injector.on(
                worker_id="rollout_2",
                method_name="initialize",
                action=fault_injection.Block(slow_boot_gate),
            )
            d_grow = auto.step(now_s=110.0)
            self.assertEqual(d_grow.action, "scale_out")
            self.assertTrue(slow_boot_gate.entered.wait(timeout=10.0))
            sim.wait_until_metric(
                lambda s: s.fleet_workers("registered") == 1.0
            )
            d_veto = auto.step(now_s=112.0)
            self.assertEqual(d_veto.action, "hold")
            self.assertEqual(d_veto.veto, "joining_in_progress")
            slow_boot_gate.release()
            sim.wait_until_metric(
                lambda s: s.fleet_workers("pending_weight_sync") == 1.0
            )
            stepper.release_step(step)
          elif step == 2:
            # Chaos 2: hard-kill a seeded actively sampling worker mid-step
            # with a 300 s frozen Prometheus stale-series window.
            self.assertLen(active_ids, 3)
            victim = rng.choice(active_ids[1:])
            sim.samplers[victim].sample_gate = busy_kill_gate
            stepper.release_step(step)
            self.assertTrue(busy_kill_gate.entered.wait(timeout=10.0))
            sim.scale_in(victim, mode="hard_kill", stale_ttl_s=300.0)
            busy_kill_gate.release()
            sim.wait_until_metric(lambda s: s.fleet_workers("active") == 2.0)
          elif step == 3:
            # Chaos 3: Kueue preemption under cap=1.
            victim = rng.choice(active_ids[1:])
            auto.kueue_preempt(victim, cap_replicas=1)
            sim.wait_until_metric(lambda s: s.fleet_workers("active") == 1.0)
            stepper.release_step(step)
          elif step == 4:
            # Restore Kueue quota under heavy load -> deterministic scale-out.
            auto.kueue_restore_quota()
            d_regrow = auto.step(now_s=140.0)
            self.assertEqual(d_regrow.action, "scale_out")
            sim.wait_until_metric(
                lambda s: s.fleet_workers("pending_weight_sync") == 1.0
            )
            stepper.release_step(step)
          else:
            # Steps 5-7: heavy cooldown hold, then light drift scale-in 2 -> 1
            # despite the Step-2 stale Prometheus series, then min-replica hold.
            auto.step(now_s=100.0 + step * 10.0)
            if not heavy and len(active_ids) > 1:
              d_shrink = auto.step(now_s=100.0 + step * 10.0 + 1.0)
              self.assertEqual(d_shrink.action, "scale_in")
              sim.wait_until_metric(
                  lambda s, want=float(d_shrink.target_replicas): (
                      s.fleet_workers("active") == want
                  )
              )
            stepper.release_step(step)

        fut.result(timeout=30.0)
        sc = auto.scorecard()
        self.assertGreaterEqual(sc.ticks, 6)
        self.assertGreaterEqual(sc.scale_out_count, 2)
        self.assertGreaterEqual(sc.scale_in_count, 1)
        self.assertGreaterEqual(sc.veto_counts.get("joining_in_progress", 0), 1)
        self.assertEqual(sc.wasted_boots, 0)
        self.assertLessEqual(sc.thrash_count, 2)
        final_active = len(act.active_rollout_worker_ids())
        self.assertEqual(final_active, 1)
        sim.assert_global_invariants(
            program=program,
            expected_steps=num_steps,
            expected_active=final_active,
            expected_policy_version=num_steps,
            check_graceful_env_cleanup=True,
        )
      finally:
        slow_boot_gate.release()
        busy_kill_gate.release()
        stepper.release_all()
    sim.wait_for_threads_clean(timeout=5.0)


if __name__ == "__main__":
  absltest.main()
