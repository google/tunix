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

"""Phase 2a open-loop CPU tests: OTel metric semantics, stalls, and parity.

Covers Scenarios #9 through #15 of the Tunix CPU Simulated Failure and
Elasticity Test Harness:
  9. Step-0 warmup to Step-1 steady trainer idle phase transition.
  10. Weight-sync pause metric split (partial_rollout=True vs. False drain).
  11. Cold sandbox environment stall (`phase="env"`, low KV, trainer idle).
  12. Off-policy buffer masking (`max_staleness=2`) with `fwd_bwd_gate` and
      virtual `idle_clock`.
  13. Zero-token hung sampler on first turn (turn 0) cut by `episode_timeout`.
  14. Live real `VllmPrometheusStatsReader` restart monotonicity & invalid KV.
  15. Step progress and orchestrator phase-time counter parity.
"""

from __future__ import annotations

import threading
from typing import Any

from absl.testing import absltest
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fault_injection
from tunix.tests.rl import otel_testing
from tunix.tests.rl import simulated_elastic_cluster as sim_lib


def _trainer_idle(
    pts: sim_lib.MetricPoints, spec_name: str, phase: str
) -> float:
  return otel_testing.single_value(
      pts, spec_name, worker_id="trainer_0", phase=phase
  )


def _inflight(pts: sim_lib.MetricPoints, worker_id: str, phase: str) -> float:
  return otel_testing.single_value(
      pts,
      otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name,
      worker_id=worker_id,
      phase=phase,
  )


def _decode_tokens(pts: sim_lib.MetricPoints, worker_id: str) -> float:
  return otel_testing.single_value(
      pts,
      otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
      worker_id=worker_id,
  )


def _training_step(pts: sim_lib.MetricPoints) -> float:
  return otel_testing.single_value(
      pts, otel_registry.ORCHESTRATOR_STEP_SPEC.name, mode="train"
  )


_SCENARIO12_UNGATED_PROMPTS = frozenset(
    f"prompt_{i}_" for i in (0, 1, 2, 3, 4, 6)
)


class SimulatedElasticityMetricsTest(absltest.TestCase):

  # Scenario 9: Step-0 warmup idle transitions to Step-1 steady idle after the
  # first optimizer update; inactive phase is strictly absent (not 0).
  def test_trainer_idle_transitions_from_step0_warmup_to_step1_steady(self):
    clock = [100.0]
    gate_s0 = fault_injection.FaultGate()
    gate_s1 = fault_injection.FaultGate()
    self.addCleanup(gate_s0.release)
    self.addCleanup(gate_s1.release)
    step0_done = threading.Event()

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      sim.samplers["rollout_0"].sample_gate = gate_s0

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          sim.samplers["rollout_0"].sample_gate = gate_s1
          step0_done.set()

      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)

      # Step 0 pre-update: warmup climbs with virtual clock; steady is absent.
      self.assertTrue(gate_s0.entered.wait(timeout=10.0))
      clock[0] = 105.0
      snap_s0 = sim.read_metrics()
      self.assertAlmostEqual(
          _trainer_idle(
              snap_s0, otel_registry.TRAINER_IDLE_CURRENT_SPEC.name, "warmup"
          ),
          5.0,
          places=3,
      )
      self.assertAlmostEqual(
          _trainer_idle(
              snap_s0, otel_registry.TRAINER_IDLE_TOTAL_SPEC.name, "warmup"
          ),
          5.0,
          places=3,
      )
      otel_testing.assert_absent(
          snap_s0, otel_registry.TRAINER_IDLE_CURRENT_SPEC.name, phase="steady"
      )
      otel_testing.assert_absent(
          snap_s0, otel_registry.TRAINER_IDLE_TOTAL_SPEC.name, phase="steady"
      )

      # Release step 0; after first update, warmup disappears and steady starts
      # at 0.0 and climbs by the exact virtual clock delta on step 1.
      gate_s0.release()
      self.assertTrue(step0_done.wait(timeout=10.0))
      self.assertTrue(gate_s1.entered.wait(timeout=10.0))

      snap_s1_start = sim.read_metrics()
      otel_testing.assert_absent(
          snap_s1_start,
          otel_registry.TRAINER_IDLE_CURRENT_SPEC.name,
          phase="warmup",
      )
      otel_testing.assert_absent(
          snap_s1_start,
          otel_registry.TRAINER_IDLE_TOTAL_SPEC.name,
          phase="warmup",
      )
      steady_before = _trainer_idle(
          snap_s1_start, otel_registry.TRAINER_IDLE_CURRENT_SPEC.name, "steady"
      )
      self.assertAlmostEqual(steady_before, 0.0, places=3)

      clock[0] = 112.0
      snap_s1_wait = sim.read_metrics()
      self.assertAlmostEqual(
          _trainer_idle(
              snap_s1_wait,
              otel_registry.TRAINER_IDLE_CURRENT_SPEC.name,
              "steady",
          ),
          7.0,
          places=3,
      )
      self.assertAlmostEqual(
          _trainer_idle(
              snap_s1_wait, otel_registry.TRAINER_IDLE_TOTAL_SPEC.name, "steady"
          ),
          7.0,
          places=3,
      )
      otel_testing.assert_absent(
          snap_s1_wait,
          otel_registry.TRAINER_IDLE_CURRENT_SPEC.name,
          phase="warmup",
      )

      gate_s1.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=1,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  def _run_weight_sync_pause_scenario(
      self,
      *,
      partial_rollout: bool,
      running: int,
      waiting: int,
      kv_usage: float,
  ) -> None:
    expect_env_parked = not partial_rollout
    transfer_gate = fault_injection.FaultGate()
    sample_gate = fault_injection.FaultGate()
    trainer_gate = fault_injection.FaultGate()
    env_gate = fault_injection.FaultGate() if expect_env_parked else None
    for gate in (transfer_gate, sample_gate, trainer_gate):
      self.addCleanup(gate.release)
    if env_gate is not None:
      self.addCleanup(env_gate.release)
    handler = fake_cluster.RecordingFaultHandler()

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        partial_rollout=partial_rollout,
        drain_timeout_s=0.3,
        max_concurrency=8,
        env_reset_gate=env_gate,
        env_reset_gate_limit=1 if env_gate is not None else None,
        trainer_fwd_bwd_gate=trainer_gate,
        weight_sync_handler=handler,
    ) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=running, waiting=waiting, kv_usage=kv_usage
      )
      sim_lib.pin_first_sample(sim.samplers["rollout_0"], sample_gate)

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

      if env_gate is not None:
        self.assertTrue(env_gate.entered.wait(timeout=10.0))
      self.assertTrue(sample_gate.entered.wait(timeout=10.0))
      self.assertTrue(trainer_gate.entered.wait(timeout=10.0))
      snap_pre = sim.wait_until_metric(
          lambda s: (
              _inflight(s, "rollout_0", "sampling") >= 1.0
              and (
                  not expect_env_parked
                  or _inflight(s, "rollout_0", "env") >= 1.0
              )
          )
      )
      self.assertEqual(_inflight(snap_pre, "rollout_0", "paused"), 0.0)
      if expect_env_parked:
        self.assertGreaterEqual(_inflight(snap_pre, "rollout_0", "env"), 1.0)
      sim.fake_trainer.fwd_bwd_gate = None
      trainer_gate.release()

      self.assertTrue(transfer_gate.entered.wait(timeout=10.0))
      if env_gate is not None:
        env_gate.release()

      def _sync_ready(s: sim_lib.MetricPoints) -> bool:
        sampling_ok = (
            _inflight(s, "rollout_0", "sampling") == 0.0
            if partial_rollout
            else _inflight(s, "rollout_0", "sampling") >= 1.0
        )
        env_ok = (
            not expect_env_parked or _inflight(s, "rollout_0", "env") == 0.0
        )
        return (
            _inflight(s, "rollout_0", "paused") >= 1.0
            and sampling_ok
            and env_ok
        )

      snap_sync = sim.wait_until_metric(_sync_ready)
      self.assertGreaterEqual(_inflight(snap_sync, "rollout_0", "paused"), 1.0)
      if partial_rollout:
        self.assertEqual(_inflight(snap_sync, "rollout_0", "sampling"), 0.0)
      else:
        self.assertGreaterEqual(
            _inflight(snap_sync, "rollout_0", "sampling"), 1.0
        )
      if expect_env_parked:
        self.assertEqual(_inflight(snap_sync, "rollout_0", "env"), 0.0)
      # vLLM observables stay attached during weight sync.
      self.assertEqual(
          otel_testing.single_value(
              snap_sync,
              otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC.name,
              worker_id="rollout_0",
              state="running",
          ),
          float(running),
      )
      self.assertEqual(
          otel_testing.single_value(
              snap_sync,
              otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC.name,
              worker_id="rollout_0",
              state="waiting",
          ),
          float(waiting),
      )
      self.assertAlmostEqual(
          otel_testing.single_value(
              snap_sync,
              otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
              worker_id="rollout_0",
          ),
          kv_usage,
      )

      handler.transfer_gate = None
      transfer_gate.release()
      sample_gate.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=1,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 10 (Branch A): Under partial_rollout=True, mid-sampling collectors
  # are reclassified from `sampling` to `paused` during WorkerState.SYNCING
  # while vLLM observables remain attached.
  def test_weight_sync_pause_split_partial_rollout_flips_inflight_to_paused(
      self,
  ):
    self._run_weight_sync_pause_scenario(
        partial_rollout=True,
        running=2,
        waiting=1,
        kv_usage=0.4,
    )

  # Scenario 10 (Branch B): Under partial_rollout=False (drain_timeout_s=0.3),
  # a straggler pinned mid-sampling stays in `sampling` through drain expiry
  # and transfer (false-load signal), while collectors paused at turn
  # boundaries flip to `paused`.
  def test_weight_sync_pause_split_non_partial_straggler_stays_sampling(self):
    self._run_weight_sync_pause_scenario(
        partial_rollout=False,
        running=1,
        waiting=0,
        kv_usage=0.25,
    )

  # Scenario 11: Cold sandbox environment stall pins 3 of 4 trajectories in
  # env.reset with low KV and 0 waiting requests while trainer warmup idle
  # climbs.
  def test_cold_sandbox_environment_stall_reports_env_phase_and_low_kv(self):
    clock = [200.0]
    env_gate = fault_injection.FaultGate()
    self.addCleanup(env_gate.release)
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        env_reset_gate=env_gate,
        env_reset_gate_limit=3,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.05
      )
      program = sim.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)

      sim.wait_until_metric(
          lambda s: (
              otel_testing.sum_values(
                  s,
                  otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name,
                  worker_id="rollout_0",
              )
              == 1.0
              and _inflight(s, "rollout_0", "env") == 3.0
          )
      )
      clock[0] = 204.0
      snap = sim.read_metrics()
      self.assertEqual(_inflight(snap, "rollout_0", "env"), 3.0)
      self.assertEqual(_inflight(snap, "rollout_0", "sampling"), 0.0)
      self.assertAlmostEqual(
          otel_testing.single_value(
              snap,
              otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
              worker_id="rollout_0",
          ),
          0.05,
      )
      self.assertEqual(
          otel_testing.single_value(
              snap,
              otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC.name,
              worker_id="rollout_0",
              state="waiting",
          ),
          0.0,
      )
      self.assertGreaterEqual(
          _trainer_idle(
              snap, otel_registry.TRAINER_IDLE_CURRENT_SPEC.name, "warmup"
          ),
          4.0,
      )
      otel_testing.assert_absent(
          snap, otel_registry.TRAINER_IDLE_CURRENT_SPEC.name, phase="steady"
      )
      self.assertEqual(
          otel_testing.single_value(
              snap, otel_registry.FT_EVENTS_SPEC.name, event="session_eviction"
          ),
          0.0,
      )

      env_gate.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=1,
          expected_policy_version=1,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 12: Off-policy buffer masking (`max_staleness=2`) keeps trainer
  # steady idle delta at 0 while buffered work runs inside `fwd_bwd_gate`, then
  # climbs by the exact virtual clock delta once the buffer empties and stale
  # rollouts drop via `dispatch_window.skipped_prompt_ids`.
  def test_off_policy_buffer_masks_steady_idle_until_stale_drops_occur(self):
    clock = [300.0]
    step0_fwd_gate = fault_injection.FaultGate()
    fwd_gate = fault_injection.FaultGate()
    stale_prompt_gate = fault_injection.FaultGate()
    rollout_gate = fault_injection.FaultGate()
    self.addCleanup(step0_fwd_gate.release)
    self.addCleanup(fwd_gate.release)
    self.addCleanup(stale_prompt_gate.release)
    self.addCleanup(rollout_gate.release)
    step2_done = threading.Event()

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        max_concurrency=16,
        trainer_fwd_bwd_gate=step0_fwd_gate,
        trainer_idle_clock=lambda: clock[0],
    ) as sim:
      # From startup, pin `prompt_5` on `stale_prompt_gate` and pin every
      # prompt beyond the exact 6 needed for Steps 0-2 (`prompt_0..4`,
      # `prompt_6`) on `rollout_gate`. Steps 0-2 consume those 6 ungated
      # prompts, deterministically emptying `scored_q` before Step 3 so Step 3
      # genuinely starves on `rollout_gate` and `prompt_5` (v0) drops once
      # policy_version reaches 3 (`3 - 0 = 3 > max_staleness=2`).
      sim_lib.gate_sampler_by_prompt(
          sim.samplers["rollout_0"],
          tag_gates=(("prompt_5_", stale_prompt_gate),),
          ungated_tags=_SCENARIO12_UNGATED_PROMPTS,
          default_gate=rollout_gate,
      )

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          # Step 0's update flipped idle phase from warmup -> steady; pin step
          # 1 inside `fwd_bwd` to prove buffered work masks steady idle.
          sim.fake_trainer.fwd_bwd_gate = fwd_gate
        elif step == 2:
          step2_done.set()

      program = sim.build_program(
          num_prompts=16,
          max_steps=4,
          mini_batch_size=2,
          max_staleness=2,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)

      # Hold step 0 until `prompt_5` has entered `sample_turn()` so it is
      # deterministically stamped v0 before step 0 commits v1.
      self.assertTrue(stale_prompt_gate.entered.wait(timeout=10.0))
      self.assertTrue(step0_fwd_gate.entered.wait(timeout=10.0))
      sim.fake_trainer.fwd_bwd_gate = None
      step0_fwd_gate.release()

      # Wait until trainer is inside step 1's fwd_bwd (steady phase active,
      # busy_scope holds `_sync_busy > 0`) while prompt_5 is still gated.
      self.assertTrue(fwd_gate.entered.wait(timeout=10.0))
      snap_busy_0 = sim.read_metrics()
      steady_busy_before = _trainer_idle(
          snap_busy_0, otel_registry.TRAINER_IDLE_TOTAL_SPEC.name, "steady"
      )

      # Advance virtual clock by +6.0 s while trainer is busy on buffered work:
      # steady idle delta must remain strictly 0.0 (buffer masks starvation).
      clock[0] = 306.0
      snap_busy_1 = sim.read_metrics()
      self.assertAlmostEqual(
          _trainer_idle(
              snap_busy_1, otel_registry.TRAINER_IDLE_TOTAL_SPEC.name, "steady"
          )
          - steady_busy_before,
          0.0,
          places=3,
      )

      # Release fwd_bwd_gate so trainer completes Steps 1 and 2 (reaching
      # policy_version=3), leaving `scored_q` empty and `prompt_7+` parked on
      # `rollout_gate`.
      sim.fake_trainer.fwd_bwd_gate = None
      fwd_gate.release()
      self.assertTrue(step2_done.wait(timeout=10.0))
      self.assertTrue(rollout_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(lambda s: _training_step(s) == 3.0)

      # Release v0 prompt_5 now that trainer is at policy_version=3 and wait
      # until `3 - 0 = 3 > max_staleness=2` records it in `skipped_prompt_ids`
      # while Step 3 remains starved.
      stale_prompt_gate.release()
      assert program.dispatch_window is not None
      dispatch_window = program.dispatch_window
      sim.wait_until_metric(
          lambda _: "prompt_5" in dispatch_window.skipped_prompt_ids
      )
      self.assertEqual(_training_step(sim.read_metrics()), 3.0)

      # With `scored_q` empty and trainer waiting on Step 3 rollouts, advancing
      # `clock[0]` by +6.0 s must advance steady idle by the exact +6.0 s delta.
      steady_wait_before = _trainer_idle(
          sim.read_metrics(),
          otel_registry.TRAINER_IDLE_TOTAL_SPEC.name,
          "steady",
      )
      clock[0] += 6.0
      snap_wait_after = sim.read_metrics()
      self.assertAlmostEqual(
          _trainer_idle(
              snap_wait_after,
              otel_registry.TRAINER_IDLE_TOTAL_SPEC.name,
              "steady",
          )
          - steady_wait_before,
          6.0,
          places=3,
      )
      self.assertEqual(_training_step(snap_wait_after), 3.0)

      # Release rollout_gate so fresh rollouts complete Step 3.
      rollout_gate.release()
      fut.result(timeout=20.0)

      self.assertIn("prompt_5", dispatch_window.skipped_prompt_ids)
      sim.assert_global_invariants(
          program=program,
          expected_steps=4,
          expected_active=1,
          expected_policy_version=4,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 13: Zero-token hung sampler on turn 0 is cut by `episode_timeout`
  # and converted into TrajectoryError completions without evicting the worker.
  def test_zero_token_hung_sampler_turn0_cut_by_episode_timeout(self):
    hang_gate = fault_injection.FaultGate()
    self.addCleanup(hang_gate.release)
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      hung_traj_id = datatypes.format_traj_id("prompt_0", 0)
      sim.rollout_workers["rollout_0"].config.episode_timeout = 0.1
      sim_lib.gate_sampler_by_prompt(
          sim.samplers["rollout_0"], tag_gates=((hung_traj_id, hang_gate),)
      )
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.2, decode_tokens=0
      )
      program = sim.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)

      # Turn-0 timeout cancels the hung trajectory without releasing
      # hang_gate, finishing the step while recording status="error".
      fut.result(timeout=10.0)
      snap = sim.read_metrics()
      self.assertEqual(
          otel_testing.single_value(
              snap,
              otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name,
              worker_id="rollout_0",
              status="ERROR",
              has_error="true",
          ),
          1.0,
      )
      self.assertEqual(
          otel_testing.sum_values(
              snap,
              otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name,
              worker_id="rollout_0",
              has_error="false",
          ),
          3.0,
      )
      self.assertEqual(_inflight(snap, "rollout_0", "sampling"), 0.0)
      self.assertEqual(_decode_tokens(snap, "rollout_0"), 0.0)
      self.assertEqual(
          otel_testing.single_value(
              snap, otel_registry.FT_EVENTS_SPEC.name, event="session_eviction"
          ),
          0.0,
      )
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=1,
          expected_policy_version=1,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 14: Live multi-step real VllmPrometheusStatsReader restart keeps
  # decode_tokens.total monotonic and filters out-of-range / NaN KV to absent.
  def test_live_vllm_reader_restart_monotonicity_and_invalid_kv_filtering(self):
    step0_done = threading.Event()
    resume_step1 = threading.Event()
    self.addCleanup(resume_step1.set)

    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=0, kv_usage=0.35, decode_tokens=50
      )

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          step0_done.set()
          resume_step1.wait(timeout=10.0)

      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)
      try:
        self.assertTrue(step0_done.wait(timeout=10.0))
        sim.set_vllm_prometheus_stats("rollout_0", decode_tokens=120)
        self.assertEqual(_decode_tokens(sim.read_metrics(), "rollout_0"), 120.0)

        # Simulate vLLM engine restart resetting raw counter from 120 -> 15.
        sim.reset_vllm_decode_tokens("rollout_0", initial_value=15)
        self.assertEqual(_decode_tokens(sim.read_metrics(), "rollout_0"), 135.0)

        # Invalid KV (< 0.0, > 1.0, and NaN) becomes absent; valid KV restores.
        for bad_kv in (-0.1, 1.5, float("nan")):
          sim.set_vllm_prometheus_stats("rollout_0", kv_usage=bad_kv)
          otel_testing.assert_absent(
              sim.read_metrics(),
              otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
              worker_id="rollout_0",
          )
        sim.set_vllm_prometheus_stats("rollout_0", kv_usage=0.42)
        self.assertAlmostEqual(
            otel_testing.single_value(
                sim.read_metrics(),
                otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
                worker_id="rollout_0",
            ),
            0.42,
        )
      finally:
        resume_step1.set()

      fut.result(timeout=20.0)
      # Post-restart monotonic continuation across Step 1 (15 -> 20 => 140.0).
      sim.set_vllm_prometheus_stats("rollout_0", decode_tokens=20)
      self.assertEqual(_decode_tokens(sim.read_metrics(), "rollout_0"), 140.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=1,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 15: Step progress and orchestrator phase-time counter parity.
  def test_step_progress_and_orchestrator_phase_time_parity(self):
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=2) as sim:
      program = sim.build_program(num_prompts=4, max_steps=2, mini_batch_size=2)
      sim.start_program(program).result(timeout=20.0)

      snap = sim.read_metrics()
      self.assertEqual(_training_step(snap), 2.0)
      self.assertEqual(
          otel_testing.histogram_count(
              snap,
              otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name,
              mode="train",
          ),
          2,
      )
      self.assertGreater(
          otel_testing.single_value(
              snap,
              otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name,
              mode="train",
          ),
          0.0,
      )
      phase_vals: dict[str, float] = {}
      for phase in (
          "exposed_generation",
          "critique",
          "packing",
          "policy_training",
          "weight_sync",
      ):
        val = otel_testing.single_value(
            snap,
            otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC.name,
            phase=phase,
            mode="train",
        )
        self.assertGreaterEqual(val, 0.0)
        phase_vals[phase] = val
      self.assertGreater(sum(phase_vals.values()), 0.0)
      self.assertGreater(phase_vals["weight_sync"], 0.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)


if __name__ == "__main__":
  absltest.main()
