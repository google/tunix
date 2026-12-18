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

"""Phase 2a open-loop CPU tests: fleet elasticity and fault-tolerance corners.

Covers Scenarios #1 through #8 of the Tunix CPU Simulated Failure and
Elasticity Test Harness:
  1. Step-bound scale-out three-state transition and bring-up failure.
  2. Scale-out racing an active weight-sync round.
  3. Idle step-boundary scale-in (Branches A, B [pins known gap], and C).
  4. Same-ordinal shrink and regrow (2 -> 1 -> 2) counter reset parity.
  5. Concurrent graceful scale-in, hard-kill crash, and retried sandbox lease
     isolation.
  6. Evicted-but-alive zombie worker metric inflation [pins known gap].
  7. Mid-round weight-sync destination scale-in [pins known gap].
  8. Back-to-back retry exhaustion (N=3, max_task_retries=1) expected abort.
"""

from __future__ import annotations

import threading
from typing import Any

from absl.testing import absltest
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.infra.worker import task_session
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fault_injection
from tunix.tests.rl import simulated_elastic_cluster as sim_lib


class SimulatedElasticityFleetTest(absltest.TestCase):

  # Scenario 1 (Branch A): Step-bound scale-out three-state OTel progression.
  def test_step_bound_scale_out_tracks_three_fleet_states_and_promotes(self):
    sample_gate = fault_injection.FaultGate()
    init_gate = fault_injection.FaultGate()
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      sim.samplers["rollout_0"].sample_gate = sample_gate
      sim.injector.on(
          worker_id="rollout_1",
          method_name="initialize",
          action=fault_injection.Block(init_gate),
          times=1,
      )
      program = sim.build_program(num_prompts=4, max_steps=2, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(sample_gate.entered.wait(timeout=10.0))
      sim.scale_out("rollout_1")
      self.assertTrue(init_gate.entered.wait(timeout=10.0))

      # While initialize is gated: registered=1, pending_weight_sync=0, active=1
      snap_reg = sim.wait_until_metric(
          lambda s: s.fleet_workers("registered") == 1.0
      )
      self.assertEqual(snap_reg.fleet_workers("pending_weight_sync"), 0.0)
      self.assertEqual(snap_reg.fleet_workers("active"), 1.0)

      # Release initialize: worker compiles and parks in pending_weight_sync.
      init_gate.release()
      snap_pending = sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )
      self.assertEqual(snap_pending.fleet_workers("registered"), 0.0)
      self.assertEqual(snap_pending.fleet_workers("active"), 1.0)

      # Release step 0; step-boundary weight sync promotes rollout_1 to active.
      sample_gate.release()
      fut.result(timeout=20.0)

      snap_done = sim.read_metrics()
      self.assertEqual(snap_done.fleet_workers("registered"), 0.0)
      self.assertEqual(snap_done.fleet_workers("pending_weight_sync"), 0.0)
      self.assertEqual(snap_done.fleet_workers("active"), 2.0)
      self.assertEqual(snap_done.ft_event("rejoin_promoted"), 1.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 1 (Branch B): Bring-up compile failure increments bring_up_failure.
  def test_scale_out_compile_failure_clears_registered_and_counts_event(self):
    sample_gate = fault_injection.FaultGate()
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      sim.samplers["rollout_0"].sample_gate = sample_gate
      sim.injector.on(
          worker_id="rollout_1",
          method_name="compile",
          action=fault_injection.Raise(RuntimeError("xla compile failed")),
          times=None,
      )
      program = sim.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(sample_gate.entered.wait(timeout=10.0))
      sim.scale_out("rollout_1")
      snap_fail = sim.wait_until_metric(
          lambda s: s.ft_event("bring_up_failure") == 1.0
          and s.fleet_workers("registered") == 0.0
      )
      self.assertEqual(snap_fail.ft_event("bring_up_failure"), 1.0)
      self.assertEqual(snap_fail.fleet_workers("pending_weight_sync"), 0.0)
      self.assertEqual(snap_fail.fleet_workers("active"), 1.0)

      sample_gate.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=1,
          expected_policy_version=1,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 2: Scale-out finishing compile mid-weight-sync waits for next step.
  def test_scale_out_racing_active_weight_sync_promotes_once_on_next_step(self):
    transfer_gate = fault_injection.FaultGate()
    compile_gate = fault_injection.FaultGate()
    step0_done = threading.Event()
    resume_step1 = threading.Event()
    self.addCleanup(resume_step1.set)
    handler = fake_cluster.RecordingFaultHandler()

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        weight_sync_handler=handler,
    ) as sim:
      sim.injector.on(
          worker_id="rollout_1",
          method_name="compile",
          action=fault_injection.Block(compile_gate),
          times=1,
      )

      def _on_step_begin(step: int) -> None:
        # Arm transfer_gate after the initial v0 prepare_rollout_policy sync so
        # we pin step 0's v1 weight-sync round specifically.
        if step == 0:
          handler.transfer_gate = transfer_gate

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          step0_done.set()
          resume_step1.wait(timeout=10.0)

      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          on_step_begin=_on_step_begin,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)

      # Hold step 0 inside weight-sync transfer, after destinations snapshot.
      self.assertTrue(transfer_gate.entered.wait(timeout=10.0))
      sim.scale_out("rollout_1")
      self.assertTrue(compile_gate.entered.wait(timeout=10.0))

      # Release compile while step 0 transfer is still held.
      compile_gate.release()
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )

      # Release step 0 transfer; step 0 finishes without promoting rollout_1.
      handler.transfer_gate = None
      transfer_gate.release()
      self.assertTrue(step0_done.wait(timeout=10.0))

      snap_after_s0 = sim.read_metrics()
      self.assertEqual(snap_after_s0.fleet_workers("pending_weight_sync"), 1.0)
      self.assertEqual(snap_after_s0.fleet_workers("active"), 1.0)
      self.assertEqual(snap_after_s0.ft_event("rejoin_promoted"), 0.0)

      # Let step 1 run; rollout_1 promotes exactly once at step 1 weight sync.
      resume_step1.set()
      fut.result(timeout=20.0)

      snap_final = sim.read_metrics()
      self.assertEqual(snap_final.fleet_workers("pending_weight_sync"), 0.0)
      self.assertEqual(snap_final.fleet_workers("active"), 2.0)
      self.assertEqual(snap_final.ft_event("rejoin_promoted"), 1.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 3 (Branch A): Pre-sync idle removal WITH replacement completes.
  def test_idle_step_boundary_scale_in_with_replacement_completes(self):
    update_gate = fault_injection.FaultGate()
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=2) as sim:
      sim.injector.on(
          worker_id="trainer_0",
          method_name="update",
          action=fault_injection.Block(update_gate),
          times=1,
      )
      program = sim.build_program(num_prompts=4, max_steps=2, mini_batch_size=2)
      fut = sim.start_program(program)

      # Trainer update runs after step-0 rollouts delivered, before weight sync.
      self.assertTrue(update_gate.entered.wait(timeout=10.0))
      sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      sim.scale_out("rollout_1", override=True)
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )

      update_gate.release()
      fut.result(timeout=20.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 3 (Branch B): Pre-sync idle removal WITHOUT replacement pins HEAD
  # gap (phantom active gauge until weight sync fails and aborts the run).
  def test_idle_step_boundary_scale_in_without_replacement_pins_head_gap(self):
    update_gate = fault_injection.FaultGate()
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=2) as sim:
      sim.injector.on(
          worker_id="trainer_0",
          method_name="update",
          action=fault_injection.Block(update_gate),
          times=1,
      )
      program = sim.build_program(num_prompts=4, max_steps=2, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(update_gate.entered.wait(timeout=10.0))
      sim.scale_in("rollout_1", mode="sigterm", grace=0.2)

      # Pins known HEAD gap: TaskSession only detects failures on workers with
      # in-flight tasks, so idle scale-in leaves fleet active gauge at 2
      # ("phantom active") until weight sync hits the dead worker and aborts.
      snap_phantom = sim.read_metrics()
      self.assertEqual(snap_phantom.fleet_workers("active"), 2.0)
      self.assertEqual(snap_phantom.ft_event("session_eviction"), 0.0)

      update_gate.release()
      with self.assertRaises(weight_sync_coordinator.WeightSyncError):
        fut.result(timeout=20.0)
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 3 (Branch C): Post-on_step_end idle scale-in recovers cleanly on
  # next step's dispatch.
  def test_post_step_end_idle_scale_in_evicts_on_next_dispatch_and_completes(
      self,
  ):
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=2) as sim:

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          # After step-0 weight sync already committed, remove idle rollout_1.
          sim.scale_in("rollout_1", mode="sigterm", grace=0.2)

      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          on_step_end=_on_step_end,
      )
      sim.start_program(program).result(timeout=20.0)

      snap = sim.read_metrics()
      self.assertEqual(snap.fleet_workers("active"), 1.0)
      self.assertEqual(snap.ft_event("session_eviction"), 1.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=1,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 4: Same-ordinal shrink and regrow (2 -> 1 -> 2) resets counters.
  def test_same_ordinal_shrink_and_regrow_resets_counters_without_double_count(
      self,
  ):
    step1_gate = fault_injection.FaultGate()
    step1_update_gate = fault_injection.FaultGate()
    step0_done = threading.Event()
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=2) as sim:
      # Hold step 1's trainer update (2nd call) so regrown rollout_1 finishes
      # bring-up into pending_weight_sync deterministically before step 1's
      # final weight sync runs.
      sim.injector.on(
          worker_id="trainer_0",
          method_name="update",
          action=fault_injection.Block(step1_update_gate),
          nth=2,
      )

      def _on_step_end(step: int, metrics: Any) -> None:
        del metrics
        if step == 0:
          sim.samplers["rollout_1"].sample_gate = step1_gate
          step0_done.set()

      program = sim.build_program(
          num_prompts=4,
          max_steps=2,
          mini_batch_size=2,
          on_step_end=_on_step_end,
      )
      fut = sim.start_program(program)

      self.assertTrue(step0_done.wait(timeout=10.0))
      # Confirm rollout_1 completed >= 1 trajectory during step 0 and attach
      # real vLLM stats before shrinking on step 1.
      sim.set_vllm_prometheus_stats(
          "rollout_1", running=1, waiting=0, kv_usage=0.3, decode_tokens=40
      )
      before_shrink = sim.read_worker_metrics("rollout_1")
      completed_before = before_shrink.trajectories_completed("rollout_1")
      self.assertGreaterEqual(completed_before, 1.0)

      # Pin rollout_1 mid-flight on step 1 and gracefully scale it in.
      self.assertTrue(step1_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: s.inflight("rollout_1", phase="sampling") >= 1.0
      )
      res = sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      step1_gate.release()

      # On stopped rollout_1's own reader: observables vanish, sync counter
      # stays frozen at `completed_before`.
      self.assertIsNotNone(res.post_stop_snapshot)
      assert res.post_stop_snapshot is not None
      res.post_stop_snapshot.assert_absent(
          otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name
      )
      res.post_stop_snapshot.assert_absent(
          otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC.name
      )
      res.post_stop_snapshot.assert_absent(
          otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name
      )
      self.assertEqual(
          res.post_stop_snapshot.trajectories_completed("rollout_1"),
          completed_before,
      )

      # Wait for eviction of old rollout_1, then regrow same ordinal and wait
      # until it reaches pending_weight_sync before releasing step 1 update.
      sim.wait_until_metric(
          lambda s: s.fleet_workers("active") == 1.0
          and s.ft_event("session_eviction") == 1.0
      )
      sim.scale_out("rollout_1", override=True)
      fresh = sim.read_worker_metrics("rollout_1")
      fresh.assert_absent(otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name)
      sim.wait_until_metric(
          lambda s: s.fleet_workers("pending_weight_sync") == 1.0
      )

      step1_update_gate.release()
      fut.result(timeout=20.0)
      self.assertEqual(sim.read_metrics().ft_event("rejoin_promoted"), 1.0)
      sim.assert_global_invariants(
          program=program,
          expected_steps=2,
          expected_active=2,
          expected_policy_version=2,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 5: Concurrent graceful scale-in (close gated), hard-kill crash,
  # and retried sandbox lease isolation on survivor rollout_0.
  def test_concurrent_scale_in_and_hard_kill_preserves_retried_sandbox_leases(
      self,
  ):
    close_gate = fault_injection.FaultGate()
    gate_r1 = fault_injection.FaultGate()
    gate_r2 = fault_injection.FaultGate()
    retry_gate_r0 = fault_injection.FaultGate()
    # Every traj_id hashes even (% 2 == 0) so DefaultRouter guarantees every
    # orphaned retry from rollout_1 or rollout_2 lands on rollout_0 (index 0).
    prompts = sim_lib.build_routed_prompts(
        count=3, num_generations=2, num_workers=2, target_index=0, prefix="p0"
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=3,
        env_close_gate=close_gate,
        env_close_gate_workers={"rollout_2"},
    ) as sim:
      sim.samplers["rollout_1"].sample_gate = gate_r1
      sim.samplers["rollout_2"].sample_gate = gate_r2
      program = sim.build_program(
          prompts=prompts,
          max_steps=1,
          num_generations=2,
          mini_batch_size=3,
      )
      fut = sim.start_program(program)

      # Wait for rollout_0 to complete its initial 2 trajectories and for both
      # rollout_1 and rollout_2 to pin all 2 of their assigned trajectories.
      self.assertTrue(gate_r1.entered.wait(timeout=10.0))
      self.assertTrue(gate_r2.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: s.trajectories_completed("rollout_0") == 2.0
          and s.inflight("rollout_1", phase="sampling") == 2.0
          and s.inflight("rollout_2", phase="sampling") == 2.0
      )

      # Arm retry_gate_r0 on rollout_0 so retried episodes from rollout_2 stay
      # actively leased on rollout_0 while rollout_2's delayed close() runs.
      sim.samplers["rollout_0"].sample_gate = retry_gate_r0

      r2_instance = sim.rollout_workers["rollout_2"].instance_id
      r2_open_before = sim.sandbox_ledger.open_leases_for(
          "rollout_2", r2_instance
      )
      self.assertLen(r2_open_before, 2)
      r2_keys = {lease.sandbox_key for lease in r2_open_before}

      # Start graceful SIGTERM on rollout_2 in a thread (its env.close() blocks
      # on close_gate), and concurrently hard_kill rollout_1.
      r2_result_box: list[sim_lib.ScaleInResult] = []
      r2_err_box: list[BaseException] = []

      def _scale_in_r2() -> None:
        try:
          r2_result_box.append(
              sim.scale_in("rollout_2", mode="sigterm", grace=0.2)
          )
        except BaseException as exc:  # pylint: disable=broad-exception-caught
          r2_err_box.append(exc)

      r2_thread = threading.Thread(target=_scale_in_r2, daemon=True)
      r2_thread.start()
      self.assertTrue(close_gate.entered.wait(timeout=10.0))

      sim.scale_in("rollout_1", mode="hard_kill")
      gate_r1.release()
      gate_r2.release()

      # Wait until rollout_0 holds active retry leases for every rollout_2 key
      # while pinned behind retry_gate_r0.
      def _r0_holds_all_r2_retries(snap: sim_lib.ElasticMetricSnapshot) -> bool:
        del snap
        for key in r2_keys:
          lease = sim.sandbox_ledger.active_lease(key)
          if lease is None or lease.worker_id != "rollout_0":
            return False
        return True

      sim.wait_until_metric(_r0_holds_all_r2_retries)
      r0_retry_tokens: dict[str, int] = {}
      for key in r2_keys:
        lease = sim.sandbox_ledger.active_lease(key)
        self.assertIsNotNone(lease)
        assert lease is not None
        r0_retry_tokens[key] = lease.token

      # Release close_gate *while* rollout_0 holds the retry leases, proving
      # rollout_2's delayed env.close() cleans only its own tokens without
      # revoking rollout_0's active retry leases.
      close_gate.release()
      r2_thread.join(timeout=10.0)
      self.assertEmpty(r2_err_box)
      self.assertLen(r2_result_box, 1)

      for key, expected_token in r0_retry_tokens.items():
        current = sim.sandbox_ledger.active_lease(key)
        self.assertIsNotNone(current)
        assert current is not None
        self.assertEqual(current.worker_id, "rollout_0")
        self.assertEqual(current.token, expected_token)

      # Now release rollout_0's retries and verify step completion + invariants.
      retry_gate_r0.release()
      fut.result(timeout=20.0)

      self.assertEqual(sim.read_metrics().fleet_workers("active"), 1.0)
      self.assertGreaterEqual(
          sim.read_worker_metrics("rollout_0").trajectories_completed(
              "rollout_0"
          ),
          6.0,
      )
      self.assertEmpty(
          sim.sandbox_ledger.open_leases_for("rollout_2", r2_instance)
      )
      self.assertGreaterEqual(
          sim.sandbox_ledger.closed_count_for("rollout_2", r2_instance),
          len(r2_keys),
      )
      self.assertEqual(
          {lease.worker_id for lease in sim.sandbox_ledger.leaked_leases()},
          {"rollout_1"},
      )
      assert r2_result_box[0].post_stop_snapshot is not None
      r2_result_box[0].post_stop_snapshot.assert_absent(
          otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name
      )
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=1,
          expected_policy_version=1,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 6: Evicted-but-alive zombie worker keeps exporting positive load
  # metrics after poll partition eviction [pins known gap].
  def test_evicted_but_alive_zombie_worker_keeps_exporting_inflight_pins_gap(
      self,
  ):
    zombie_gate = fault_injection.FaultGate()
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        poll_retry_budget_s=0.5,
    ) as sim:
      sim.samplers["rollout_1"].sample_gate = zombie_gate
      sim.set_vllm_prometheus_stats(
          "rollout_1", running=2, waiting=1, kv_usage=0.5, decode_tokens=20
      )
      # Install the poll_responses partition before start_program so
      # TaskSession hits UNAVAILABLE on its first poll RPC (rather than
      # blocking for the 30s long-poll timeout on an already-open stream)
      # while rollout_1 holds active episodes behind zombie_gate.
      sim.injector.on(
          worker_id="rollout_1",
          method_name="poll_responses",
          action=fault_injection.Raise(ConnectionError("poll partition")),
          times=None,
      )
      program = sim.build_program(num_prompts=4, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(zombie_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: s.fleet_workers("active") == 1.0
          and s.ft_event("session_eviction") == 1.0
      )
      fut.result(timeout=20.0)

      # Pins known HEAD gap: orchestrator evicted rollout_1, but the live
      # worker process was never stopped and keeps exporting positive inflight
      # and vLLM load on both per-worker and merged cluster reads.
      zombie_snap = sim.read_worker_metrics("rollout_1")
      self.assertGreaterEqual(
          zombie_snap.inflight("rollout_1", phase="sampling"), 1.0
      )
      self.assertEqual(
          zombie_snap.vllm_requests("rollout_1", state="running"), 2.0
      )
      cluster_snap = sim.read_metrics()
      self.assertGreaterEqual(
          cluster_snap.inflight("rollout_1", phase="sampling"), 1.0
      )

      zombie_gate.release()
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=1,
          expected_policy_version=1,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 7: Mid-round weight-sync destination scale-in poisons coordinator
  # [pins known gap].
  def test_mid_round_weight_sync_destination_scale_in_poisons_coordinator(self):
    transfer_gate = fault_injection.FaultGate()
    handler = fake_cluster.RecordingFaultHandler()

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        weight_sync_handler=handler,
    ) as sim:

      def _on_step_begin(step: int) -> None:
        # Arm transfer_gate after the initial v0 prepare_rollout_policy sync so
        # step 0 rollouts actually execute and drain to zero before sync.
        if step == 0:
          handler.transfer_gate = transfer_gate

      program = sim.build_program(
          num_prompts=4,
          max_steps=1,
          mini_batch_size=2,
          on_step_begin=_on_step_begin,
      )
      fut = sim.start_program(program)

      self.assertTrue(transfer_gate.entered.wait(timeout=10.0))
      # Confirm step 0 trajectories completed and inflight drained to zero on
      # both workers during step 0 weight sync.
      snap_sync = sim.read_metrics()
      for wid in ("rollout_0", "rollout_1"):
        self.assertGreaterEqual(snap_sync.trajectories_completed(wid), 1.0)
        for phase in ("sampling", "env", "paused"):
          self.assertEqual(snap_sync.inflight(wid, phase=phase), 0.0)

      # Scale in destination rollout_1 mid-transfer and release transfer_gate.
      sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      transfer_gate.release()

      with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
        fut.result(timeout=20.0)

      # Pins known HEAD gap: mid-round destination loss poisons coordinator.
      self.assertEqual(
          ctx.exception.result.state,
          weight_sync_coordinator.RoundState.FAILED_NEEDS_RESTART,
      )
      assert sim.orchestrator.engine is not None
      coord = sim.orchestrator.engine._weight_sync_coordinator  # pylint: disable=protected-access
      self.assertIsNotNone(coord)
      assert coord is not None
      self.assertIsNotNone(coord.poisoned)
    sim.wait_for_threads_clean(timeout=5.0)

  # Scenario 8: Back-to-back retry exhaustion (N=3, max_task_retries=1) aborts
  # cleanly with task_unrecovered == 1 read before shutdown.
  def test_back_to_back_retry_exhaustion_aborts_with_task_unrecovered_one(self):
    gate_r1 = fault_injection.FaultGate()
    gate_r2 = fault_injection.FaultGate()
    # GRPO requires num_generations >= 2. Construct 3 prompts (2 trajectories
    # each = 6 total, 1 prompt = 2 trajectories per worker) where g0 hashes odd
    # (% 2 == 1 -> retries to rollout_2, index 1 in ["rollout_0", "rollout_2"])
    # and g1 hashes even (% 2 == 0 -> retries onto rollout_0 and succeeds). That
    # way killing rollout_1 then rollout_2 leaves strictly 1 unrecovered task.
    mixed_prompts = sim_lib.build_routed_prompts(
        count=3,
        num_generations=2,
        prefix="pmix",
        predicate=lambda pid: (
            task_session.stable_route_hash(datatypes.format_traj_id(pid, 0)) % 2
            == 1
            and task_session.stable_route_hash(datatypes.format_traj_id(pid, 1))
            % 2
            == 0
        ),
    )

    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=3,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=1,
            min_active_rollout_grace_s=0.5,
            max_task_retries=1,
            poll_retry_budget_s=0.2,
        ),
    ) as sim:
      sim.samplers["rollout_1"].sample_gate = gate_r1
      sim.samplers["rollout_2"].sample_gate = gate_r2
      program = sim.build_program(
          prompts=mixed_prompts,
          max_steps=1,
          num_generations=2,
          mini_batch_size=3,
      )
      fut = sim.start_program(program)

      # Let rollout_2 finish its initial 2 tasks and confirm both rollout_1
      # tasks are pinned at sample_gate before hard-killing rollout_1.
      self.assertTrue(gate_r1.entered.wait(timeout=10.0))
      self.assertTrue(gate_r2.entered.wait(timeout=10.0))
      gate_r2.release()
      sim.wait_until_metric(
          lambda s: s.trajectories_completed("rollout_2") >= 2.0
          and s.inflight("rollout_2", phase="sampling") == 0.0
          and s.inflight("rollout_1", phase="sampling") == 2.0
      )

      # Re-arm sample_gate on rollout_2 to catch rollout_1's odd-hashed retry.
      retry_gate_r2 = fault_injection.FaultGate()
      sim.samplers["rollout_2"].sample_gate = retry_gate_r2

      # Hard-kill rollout_1; its even-hashed task retries to rollout_0 and
      # succeeds, while its sole odd-hashed task retries onto rollout_2.
      sim.scale_in("rollout_1", mode="hard_kill")
      gate_r1.release()
      self.assertTrue(retry_gate_r2.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: s.inflight("rollout_2", phase="sampling") == 1.0
      )

      # Gracefully scale in rollout_2 before retry completes -> exhausts
      # max_task_retries=1 even though rollout_0 stays active (>= floor 1).
      sim.scale_in("rollout_2", mode="sigterm", grace=0.2)
      retry_gate_r2.release()

      with self.assertRaises(task_session.WorkerUnreachableError):
        fut.result(timeout=20.0)

      snap = sim.read_metrics()
      self.assertEqual(sim.fake_trainer.step_count, 0)
      self.assertEqual(snap.fleet_workers("active"), 1.0)
      self.assertEqual(snap.ft_event("session_eviction"), 2.0)
      self.assertGreaterEqual(snap.ft_event("task_retry"), 2.0)
      self.assertEqual(snap.ft_event("task_unrecovered"), 1.0)
    sim.wait_for_threads_clean(timeout=5.0)


if __name__ == "__main__":
  absltest.main()
