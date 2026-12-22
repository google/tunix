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

"""End-to-end distributed fault tolerance test suite for Tunix Orchestrator.

Validates the 3 major distributed fault domains on a single-machine real-gRPC
cluster harness without GPU/TPU hardware:
  1. Discovery, Lifecycle & Worker Restarts.
  2. Rollout Data Plane, Long-Poll Retries & Group Conservation.
  3. WeightSync Cross-Layer Wire Coordination & Poisoning.
Also pins 3 known production edge-case defects via @unittest.expectedFailure.
"""

import asyncio
from collections.abc import Callable
import concurrent.futures
import time
from typing import Any
import unittest

from absl.testing import absltest
from tunix.rl import rl_program
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import fault_tolerance_manager
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import task_session
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fault_injection


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout_s: float = 10.0,
    desc: str = "condition",
) -> None:
  deadline = time.monotonic() + timeout_s
  while not predicate():
    if time.monotonic() >= deadline:
      raise AssertionError(f"Timed out after {timeout_s}s waiting for {desc}.")
    time.sleep(0.02)


def _first_rollout_request(
    req: remote_execution.ExecutionRequest,
) -> datatypes.RolloutRequest:
  return req.kwargs["requests"][0]


def _extract_prompt_id(req: remote_execution.ExecutionRequest) -> str:
  return str(_first_rollout_request(req).prompt_id)


def _extract_group_index(req: remote_execution.ExecutionRequest) -> int:
  return int(_first_rollout_request(req).group_index)


class OrchestratorFaultToleranceTest(absltest.TestCase):

  # =========================================================================
  # Domain 1: Discovery, Lifecycle & Restart
  # =========================================================================

  def test_worker_restart_with_override_replaces_grpc_handle(self) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      new_port = harness.restart_worker(
          "rollout_1", same_port=False, override=True, re_register=True
      )
      self.assertEqual(
          harness.orchestrator.registry.handle("rollout_1").target_address,
          f"grpc://localhost:{new_port}",
      )
      harness.orchestrator.bring_up_workers()
      for worker in harness.rollout_workers.values():
        self.assertEqual(worker.state, datatypes.WorkerState.READY)

      program = harness.build_program(
          num_prompts=2,
          max_steps=1,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=True,
      )
      future = harness.start_program(program, bring_up=False)
      future.result(timeout=60.0)

      self.assertEqual(harness.fake_trainer.step_count, 1)
      for sampler in harness.samplers.values():
        self.assertEqual(sampler.policy_version, 1)

  def test_elastic_min_rollout_startup_promotes_late_initial_replica(
      self,
  ) -> None:
    # Starts training once `M=1` rollout replica is up
    # (`startup_min_rollout_replicas=1` out of `N=2`) with
    # `min_active_rollout_workers=1` (matching the startup quorum, so no false
    # capacity abort fires before replica 2 joins) and zero grace; `peak_active`
    # ratchets from 1 to 2 once replica 2 finishes background bring-up and
    # receives step 1's weight sync.
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=1,
            min_active_rollout_grace_s=0.0,
        ),
    ) as harness:
      step0_observations: list[tuple[float, float]] = []

      def _on_step_begin(step: int) -> None:
        if step == 0:
          metrics = harness.orchestrator.fault_tolerance_manager.metrics()
          step0_observations.append((
              metrics["ft/fleet/rollout_active"],
              metrics["ft/fleet/rollout_active_ratio"],
          ))
          harness._create_and_register_rollout_worker(  # pylint: disable=protected-access
              "rollout_1", override=False
          )
          _wait_until(
              lambda: (
                  harness.orchestrator.registry.status("rollout_1")
                  == worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC
              ),
              desc="rollout_1 background bring-up to PENDING_WEIGHT_SYNC",
          )

      program = harness.build_program(
          num_prompts=4,
          max_steps=2,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=True,
          on_step_begin=_on_step_begin,
      )
      future = harness.start_program(program, bring_up=True)
      future.result(timeout=60.0)

      self.assertEqual(step0_observations, [(1.0, 1.0)])
      self.assertEqual(harness.fake_trainer.step_count, 2)
      self.assertEqual(
          harness.orchestrator.registry.status("rollout_1"),
          worker_registry.AdmissionStatus.ACTIVE,
      )
      for wid in ("rollout_0", "rollout_1"):
        self.assertEqual(harness.samplers[wid].policy_version, 2)
        self.assertGreater(harness.samplers[wid].sample_calls, 0)
      final_metrics = harness.orchestrator.fault_tolerance_manager.metrics()
      self.assertEqual(final_metrics["ft/fleet/rollout_active"], 2.0)
      self.assertEqual(final_metrics["ft/fleet/rollout_active_ratio"], 1.0)
      self.assertEqual(final_metrics["ft/rejoin/promoted_total"], 1.0)

  def test_same_port_rollout_rejoin_isolates_subchannel_and_recovers(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        weight_sync_mode="none",
    ) as harness:
      harness.orchestrator.bring_up_workers()
      old_handle = harness.orchestrator.registry.handle("rollout_1")
      old_port = harness.servers["rollout_1"].bound_port

      # Force an RPC failure on old_handle against the stopped port so its gRPC
      # subchannel enters TRANSIENT_FAILURE reconnect backoff before rejoin.
      harness.stop_worker_server("rollout_1", grace=0.0)
      with self.assertRaises(Exception):
        old_handle.submit("heartbeat")

      restarted_port = harness.restart_worker(
          "rollout_1", same_port=True, override=False, re_register=True
      )
      self.assertEqual(restarted_port, old_port)

      deadline = time.monotonic() + 10.0
      while (
          harness.orchestrator.registry.status("rollout_1")
          != worker_registry.AdmissionStatus.ACTIVE
      ):
        if time.monotonic() >= deadline:
          self.fail("Timed out waiting for rejoined rollout_1 to become ACTIVE")
        time.sleep(0.02)

      self.assertIsNot(
          harness.orchestrator.registry.handle("rollout_1"), old_handle
      )
      self.assertEqual(
          harness.rollout_workers["rollout_1"].state,
          datatypes.WorkerState.READY,
      )

      program = harness.build_program(
          num_prompts=2,
          max_steps=1,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=False,
      )
      future = harness.start_program(program, bring_up=False)
      future.result(timeout=60.0)
      self.assertEqual(harness.fake_trainer.step_count, 1)

  def test_same_port_rollout_restart_with_rejoin_fails_over_in_flight_task(
      self,
  ) -> None:
    # Re-registering at the same address replaces and closes the old handle,
    # failing its in-flight task over to the survivor. The retry budget far
    # exceeds the result timeout, so the step cannot finish by exhausting it.
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            max_task_retries=1,
            poll_retry_budget_s=60.0,
        ),
    ) as harness:
      gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "generate",
          fault_injection.Block(gate),
          times=1,
      )
      program = harness.build_program(
          num_prompts=4,
          max_steps=1,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=False,
      )
      future = harness.start_program(program)
      self.assertTrue(gate.entered.wait(timeout=30.0))
      old_handle = harness.orchestrator.registry.handle("rollout_1")
      harness.restart_worker(
          "rollout_1", same_port=True, override=False, re_register=True
      )
      gate.release()

      future.result(timeout=30.0)
      self.assertEqual(harness.fake_trainer.step_count, 1)
      self.assertIsNot(
          harness.orchestrator.registry.handle("rollout_1"), old_handle
      )

  def test_rollout_rejoin_failure_mid_bring_up_unregisters_and_recovers_on_retry(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      harness.orchestrator.bring_up_workers()
      registry = harness.orchestrator.registry

      # 1. Crash mid-rejoin during `compile`: worker stays isolated in
      #    REGISTERED while bringing up and is cleanly unregistered on failure.
      compile_gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "compile",
          fault_injection.Block(compile_gate),
          times=1,
      )
      harness.restart_worker(
          "rollout_1", same_port=False, override=False, re_register=True
      )
      self.assertTrue(compile_gate.entered.wait(timeout=10.0))
      self.assertEqual(
          registry.status("rollout_1"),
          worker_registry.AdmissionStatus.REGISTERED,
      )
      self.assertEqual(
          [
              info.worker_id
              for info, _ in registry.targets(
                  datatypes.Role.ROLLOUT,
                  statuses=(worker_registry.AdmissionStatus.ACTIVE,),
              )
          ],
          ["rollout_0"],
      )

      harness.stop_worker_server("rollout_1", grace=0.0)
      compile_gate.release()
      _wait_until(
          lambda: "rollout_1" not in registry,
          desc="crashed mid-compile rejoin to unregister",
      )
      self.assertEqual(
          [info.worker_id for info in registry.infos(datatypes.Role.ROLLOUT)],
          ["rollout_0"],
      )

      # 2. Verification rejection mid-rejoin (`_verify_rollout_workers`):
      #    mismatched drain_timeout_s aborts bring-up before compile/start and
      #    unregisters the worker without leaking into PENDING_WEIGHT_SYNC.
      bad_init_rule = harness.injector.on(
          "rollout_1",
          "initialize",
          fault_injection.Return(
              {"partial_rollout": False, "drain_timeout_s": 99999.0}
          ),
          times=1,
      )
      harness.restart_worker(
          "rollout_1", same_port=False, override=False, re_register=True
      )
      _wait_until(
          lambda: bad_init_rule.fired_count == 1
          and "rollout_1" not in registry,
          desc="rejected mid-verification rejoin to unregister",
      )
      self.assertNotEqual(
          harness.rollout_workers["rollout_1"].state,
          datatypes.WorkerState.READY,
      )
      harness.stop_worker_server("rollout_1", grace=0.0)

      # 3. Step 0 runs and syncs weights cleanly on surviving rollout_0 alone;
      #    then a clean retry rejoin stages in PENDING_WEIGHT_SYNC before step 1
      #    and promotes to ACTIVE on step 1's weight sync.
      def _on_step_end(step: int, unused_res: Any) -> None:
        if step == 0:
          self.assertEqual(harness.samplers["rollout_0"].policy_version, 1)
          harness.restart_worker(
              "rollout_1", same_port=False, override=False, re_register=True
          )
          _wait_until(
              lambda: (
                  registry.status("rollout_1")
                  == worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC
              ),
              desc="retried rollout_1 rejoin to enter PENDING_WEIGHT_SYNC",
          )
          self.assertEqual(
              [
                  info.worker_id
                  for info, _ in registry.targets(
                      datatypes.Role.ROLLOUT,
                      statuses=(worker_registry.AdmissionStatus.ACTIVE,),
                  )
              ],
              ["rollout_0"],
          )
          self.assertEqual(harness.samplers["rollout_1"].policy_version, 0)

      program = harness.build_program(
          num_prompts=4,
          max_steps=2,
          num_generations=2,
          mini_batch_size=2,
          batch_size=2,
          sync_weights=True,
          on_step_end=_on_step_end,
      )
      future = harness.start_program(program, bring_up=False)
      future.result(timeout=60.0)

      self.assertEqual(harness.fake_trainer.step_count, 2)
      self.assertEqual(
          registry.status("rollout_1"),
          worker_registry.AdmissionStatus.ACTIVE,
      )
      self.assertEqual(
          [
              info.worker_id
              for info, _ in registry.targets(
                  datatypes.Role.ROLLOUT,
                  statuses=(worker_registry.AdmissionStatus.ACTIVE,),
              )
          ],
          ["rollout_0", "rollout_1"],
      )
      self.assertEqual(harness.samplers["rollout_0"].policy_version, 2)
      self.assertEqual(harness.samplers["rollout_1"].policy_version, 2)

  def test_overlapping_rollout_rejoin_displaces_stuck_bring_up_without_evicting_replacement(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      harness.orchestrator.bring_up_workers()
      registry = harness.orchestrator.registry

      compile_gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "compile",
          fault_injection.Block(compile_gate),
          times=1,
      )
      wedged_heartbeat = harness.injector.on(
          "rollout_1",
          "heartbeat",
          fault_injection.Raise(RuntimeError("wedged mid-compile")),
          times=1,
      )
      harness.restart_worker(
          "rollout_1", same_port=False, override=False, re_register=True
      )
      self.assertTrue(compile_gate.entered.wait(timeout=10.0))
      stuck_handle = registry.handle("rollout_1")
      wedged_server = harness.servers["rollout_1"]
      self.assertEqual(
          registry.status("rollout_1"),
          worker_registry.AdmissionStatus.REGISTERED,
      )

      try:
        # While the first bring-up thread is still wedged in `compile`, a fresh
        # replacement instance registers under the same worker_id. The liveness
        # probe against the wedged instance fails, displacing and closing
        # `stuck_handle` without letting the first thread's `unregister_handle`
        # evict the replacement.
        harness._create_and_register_rollout_worker(  # pylint: disable=protected-access
            "rollout_1", port=0, override=False, re_register=True
        )
        self.assertEqual(wedged_heartbeat.fired_count, 1)
        replacement_handle = registry.handle("rollout_1")
        self.assertIsNot(replacement_handle, stuck_handle)

        _wait_until(
            lambda: (
                registry.status("rollout_1")
                == worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC
            ),
            desc="replacement rollout_1 to reach PENDING_WEIGHT_SYNC",
        )
      finally:
        compile_gate.release()
        wedged_server.stop(grace=0.0)

      program = harness.build_program(
          num_prompts=2,
          max_steps=1,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=True,
      )
      future = harness.start_program(program, bring_up=False)
      future.result(timeout=60.0)

      self.assertEqual(harness.fake_trainer.step_count, 1)
      self.assertIs(registry.handle("rollout_1"), replacement_handle)
      self.assertEqual(
          registry.status("rollout_1"),
          worker_registry.AdmissionStatus.ACTIVE,
      )
      self.assertEqual(harness.samplers["rollout_0"].policy_version, 1)
      self.assertEqual(harness.samplers["rollout_1"].policy_version, 1)

  def test_duplicate_worker_registration_without_override_rejected_fail_fast(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      rollout_0_port = harness.servers["rollout_0"].bound_port
      trainer_0_port = harness.servers["trainer_0"].bound_port
      with self.assertRaisesRegex(ValueError, "duplicate worker_id"):
        harness.register_worker_from_discovery(
            "rollout_0",
            "collision-inst-r",
            "rollout",
            port=harness.servers["rollout_1"].bound_port,
            override=False,
        )
      with self.assertRaisesRegex(ValueError, "duplicate worker_id"):
        harness.register_worker_from_discovery(
            "trainer_0",
            "collision-inst-t",
            "trainer",
            port=harness.servers["rollout_1"].bound_port,
            override=False,
        )
      # Pre-bring_up (AdmissionStatus.REGISTERED): stopping and restarting the
      # trainer on the same port (or a lost-reply discovery retry) replaces the
      # prior handle cleanly and completes bring_up_workers().
      restarted_port = harness.restart_worker(
          "trainer_0",
          same_port=True,
          override=False,
          re_register=True,
      )
      self.assertEqual(restarted_port, trainer_0_port)
      self.assertEqual(
          harness.orchestrator.registry.handle("rollout_0").target_address,
          f"grpc://localhost:{rollout_0_port}",
      )
      hb = harness.orchestrator.registry.handle("rollout_0").submit("heartbeat")
      self.assertEqual(hb.state, datatypes.WorkerState.PENDING)

      harness.orchestrator.bring_up_workers()
      with self.assertRaisesRegex(ValueError, "duplicate worker_id"):
        harness.register_worker_from_discovery(
            "trainer_0",
            "collision-inst-t2",
            "trainer",
            port=trainer_0_port,
            override=False,
        )

  def test_bring_up_single_worker_compile_failure_aborts_startup(self) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2, compile_error_workers={"trainer_0"}
    ) as harness:
      with self.assertRaises(RuntimeError):
        harness.orchestrator.bring_up_workers()
      self.assertEqual(
          harness.trainer_worker.state, datatypes.WorkerState.ERROR
      )
      self.assertIsNone(harness.orchestrator.engine)

  def test_health_monitor_detects_error_and_unreachable_worker(self) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      harness.orchestrator.bring_up_workers()
      reports = harness.orchestrator.health_monitor.poll()
      self.assertEqual(
          {wid: r.state for wid, r in reports.items()},
          {
              "trainer_0": datatypes.WorkerState.READY,
              "rollout_0": datatypes.WorkerState.READY,
              "rollout_1": datatypes.WorkerState.READY,
          },
      )

      harness.injector.on(
          "rollout_0",
          "heartbeat",
          fault_injection.Return(
              datatypes.HealthReport(
                  state=datatypes.WorkerState.ERROR,
                  last_error="simulated OOM",
              )
          ),
          times=1,
      )
      reports = harness.orchestrator.health_monitor.poll()
      self.assertEqual(reports["rollout_0"].state, datatypes.WorkerState.ERROR)
      self.assertEqual(reports["rollout_0"].last_error, "simulated OOM")

      harness.stop_worker_server("rollout_1", grace=0.0)
      with self.assertRaises(Exception):
        harness.orchestrator.health_monitor.poll()

  # =========================================================================
  # Domain 2: Rollout Data Plane, Long-Poll Retries & Conservation
  # =========================================================================

  def test_rollout_trajectory_error_envelope_preserves_conservation(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      for sampler in harness.samplers.values():
        sampler.fail_request_ids.add("traj_prompt_0_g0")

      program = harness.build_program(
          num_prompts=2,
          max_steps=1,
          num_generations=4,
          mini_batch_size=2,
          batch_size=2,
          sync_weights=True,
      )
      future = harness.start_program(program)
      future.result(timeout=60.0)

      self.assertIsNotNone(program.last_step_result)
      self.assertEqual(program.last_step_result.num_rollouts, 8)
      self.assertEqual(program._in_flight_rollouts, 0)
      frac = program.metrics_logger.get_metric(
          "rollout", "invalid_trajectory_frac", "train"
      )
      self.assertAlmostEqual(frac, 1.0 / 8.0)

  def test_rollout_worker_disconnect_exhausts_retry_budget_and_aborts_program(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=False,
            poll_retry_budget_s=0.25,
        ),
    ) as harness:
      gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "generate",
          fault_injection.Block(gate),
          times=1,
      )
      # Dispatch a single prompt (G=2 across 2 workers -> 1 stripe on rollout_0
      # and 1 stripe on rollout_1) so no second prompt races a fresh
      # dispatch_task RPC against stop_worker_server("rollout_1") before the
      # active poller exhausts poll_retry_budget_s.
      program = harness.build_program(
          num_prompts=1,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          sync_weights=False,
      )
      future = harness.start_program(program)
      self.assertTrue(gate.entered.wait(timeout=30.0))
      harness.stop_worker_server("rollout_1", grace=0.0)
      gate.release()

      with self.assertRaises(
          (task_session.WorkerUnreachableError, RuntimeError)
      ):
        future.result(timeout=30.0)
      self.assertTrue(future.done())

  def test_rollout_worker_disconnect_with_ft_enabled_evicts_and_retries_on_survivor(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            max_task_retries=1,
            poll_retry_budget_s=0.25,
        ),
    ) as harness:
      gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "generate",
          fault_injection.Block(gate),
          times=1,
      )
      program = harness.build_program(
          num_prompts=4,
          max_steps=1,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=False,
      )
      future = harness.start_program(program)
      self.assertTrue(gate.entered.wait(timeout=30.0))
      harness.stop_worker_server("rollout_1", grace=0.0)
      gate.release()

      future.result(timeout=30.0)
      self.assertEqual(harness.fake_trainer.step_count, 1)
      self.assertEqual(
          [
              info.worker_id
              for info in harness.orchestrator.registry.infos(
                  datatypes.Role.ROLLOUT
              )
          ],
          ["rollout_0"],
      )

  def test_rollout_capacity_floor_aborts_program_after_sustained_eviction(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            max_task_retries=1,
            poll_retry_budget_s=0.05,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=0.2,
        ),
    ) as harness:
      evict_gate = fault_injection.FaultGate()
      hold_gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "generate",
          fault_injection.Block(evict_gate),
          times=1,
      )
      harness.injector.on(
          "rollout_0",
          "generate",
          fault_injection.Block(hold_gate),
          times=None,
      )
      program = harness.build_program(
          num_prompts=1,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          batch_size=1,
          sync_weights=True,
      )
      future = harness.start_program(program)
      self.assertTrue(evict_gate.entered.wait(timeout=30.0))
      self.assertTrue(hold_gate.entered.wait(timeout=30.0))
      harness.stop_worker_server("rollout_1", grace=0.0)
      evict_gate.release()

      # Wait until TaskSession evicts rollout_1 (arming the capacity grace
      # timer inside on_worker_unreachable while rollout_0 still holds both
      # trajectories before any poll_rollouts() return).
      engine = harness.orchestrator.engine
      assert engine is not None
      _wait_until(
          lambda: (
              engine.fault_tolerance_metrics()[
                  "ft/evictions_total/task_session"
              ]
              == 1.0
          ),
          desc="rollout_1 eviction via TaskSession",
      )
      time.sleep(0.25)
      hold_gate.release()

      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"1 < 2 active",
      ):
        future.result(timeout=30.0)
      self.assertTrue(future.done())
      self.assertEqual(harness.fake_trainer.step_count, 0)

  def test_rollout_capacity_floor_recovers_when_worker_rejoins_within_grace(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            max_task_retries=1,
            poll_retry_budget_s=0.05,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=15.0,
        ),
    ) as harness:
      evict_gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "generate",
          fault_injection.Block(evict_gate),
          times=1,
      )
      registry = harness.orchestrator.registry
      step0_ratio_seen: list[float] = []

      def _on_step_end(step: int, unused_res: Any) -> None:
        if step == 0:
          engine = harness.orchestrator.engine
          assert engine is not None
          step0_ratio_seen.append(
              engine.fault_tolerance_metrics()[
                  "ft/fleet/rollout_active_ratio"
              ]
          )
          harness.restart_worker(
              "rollout_1", same_port=False, override=False, re_register=True
          )
          _wait_until(
              lambda: (
                  registry.status("rollout_1")
                  == worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC
              ),
              desc="rejoined rollout_1 to enter PENDING_WEIGHT_SYNC",
          )

      program = harness.build_program(
          num_prompts=4,
          max_steps=2,
          num_generations=2,
          mini_batch_size=2,
          batch_size=2,
          sync_weights=True,
          on_step_end=_on_step_end,
      )
      future = harness.start_program(program)
      self.assertTrue(evict_gate.entered.wait(timeout=30.0))
      harness.stop_worker_server("rollout_1", grace=0.0)
      evict_gate.release()

      future.result(timeout=60.0)
      self.assertEqual(harness.fake_trainer.step_count, 2)
      self.assertEqual(step0_ratio_seen, [0.5])
      engine = harness.orchestrator.engine
      assert engine is not None
      metrics = engine.fault_tolerance_metrics()
      self.assertEqual(metrics["ft/fleet/rollout_active"], 2.0)
      self.assertEqual(metrics["ft/fleet/rollout_active_ratio"], 1.0)
      self.assertEqual(metrics["ft/rejoin/promoted_total"], 1.0)

  def test_in_flight_straggler_across_weight_sync_filtered_by_staleness(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2, partial_rollout=True
    ) as harness:
      straggler_gate = fault_injection.FaultGate()
      harness.injector.on(
          fault_injection.ANY,
          "generate",
          fault_injection.Block(straggler_gate),
          where=lambda req: (
              _extract_prompt_id(req) == "prompt_0"
              and _extract_group_index(req) == 0
          ),
          times=1,
      )

      def _on_step_end(step: int, unused_res: Any) -> None:
        if step == 1:
          straggler_gate.release()

      program = harness.build_program(
          num_prompts=5,
          max_steps=3,
          num_generations=2,
          mini_batch_size=1,
          batch_size=1,
          max_staleness=1,
          sync_weights=True,
          group_order=rl_program.GroupOrder.TRAJECTORY_COMPLETION,
          on_step_end=_on_step_end,
      )
      future = harness.start_program(program)
      self.assertTrue(straggler_gate.entered.wait(timeout=30.0))
      future.result(timeout=60.0)

      self.assertEqual(harness.fake_trainer.step_count, 3)
      self.assertIn("prompt_0", program.dispatch_window.skipped_prompt_ids)
      self.assertNotIn("prompt_0", program.dispatch_window.committed_prompt_ids)

  def test_bulk_transport_large_payload_rollout_roundtrip(self) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1, enable_bulk_transport=True
    ) as harness:
      prompts = harness.build_prompts(num_prompts=1)
      prompts[0]["metadata"] = {"large_blob": b"x" * (600 * 1024)}
      program = harness.build_program(
          prompts=prompts,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          sync_weights=False,
      )
      future = harness.start_program(program)
      future.result(timeout=60.0)
      self.assertEqual(harness.fake_trainer.step_count, 1)

  # =========================================================================
  # Domain 3: WeightSync Cross-Layer & Wire
  # =========================================================================

  def test_pre_weight_sync_failure_aborts_all_destinations_and_stops_program(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      harness.injector.on(
          "rollout_1",
          "pre_weight_sync",
          fault_injection.Raise(RuntimeError("pre_weight_sync boom")),
          times=1,
      )
      program = harness.build_program(
          num_prompts=2, max_steps=1, sync_weights=True
      )
      future = harness.start_program(program)
      with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
        future.result(timeout=30.0)
      self.assertEqual(
          ctx.exception.result.state, weight_sync_coordinator.RoundState.ABORTED
      )

      for worker in harness.rollout_workers.values():
        self.assertEqual(worker.state, datatypes.WorkerState.READY)
        self.assertEqual(
            asyncio.run(worker.get_weight_sync_status())["phase"], "aborted"
        )
      for sampler in harness.samplers.values():
        self.assertEqual(sampler.policy_version, 0)
      self.assertEqual(
          harness.fake_trainer.prepare_calls, harness.fake_trainer.release_calls
      )
      self.assertTrue(future.done())

  def test_post_weight_sync_unreachable_poisons_coordinator_as_needs_restart(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      harness.injector.on(
          "rollout_1",
          "post_weight_sync",
          fault_injection.Raise(RuntimeError("post_sync crash")),
          times=1,
      )
      harness.injector.on(
          "rollout_1",
          "get_weight_sync_status",
          fault_injection.Raise(RuntimeError("status unreachable")),
          times=2,
      )
      program = harness.build_program(
          num_prompts=2, max_steps=1, sync_weights=True
      )
      future = harness.start_program(program)
      with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
        future.result(timeout=30.0)
      self.assertEqual(
          ctx.exception.result.state,
          weight_sync_coordinator.RoundState.FAILED_NEEDS_RESTART,
      )

      with self.assertRaisesRegex(RuntimeError, "poisoned"):
        asyncio.run(program.engine.sync_weights())

  def test_post_weight_sync_partial_commit_poisons_coordinator(self) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      harness.injector.on(
          "rollout_1",
          "post_weight_sync",
          fault_injection.Raise(
              RuntimeError("post_sync rejected before commit")
          ),
          times=2,
      )
      program = harness.build_program(
          num_prompts=2, max_steps=1, sync_weights=True
      )
      future = harness.start_program(program)
      with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
        future.result(timeout=30.0)
      self.assertEqual(
          ctx.exception.result.state,
          weight_sync_coordinator.RoundState.PARTIALLY_COMMITTED,
      )

      with self.assertRaisesRegex(RuntimeError, "poisoned"):
        asyncio.run(program.engine.sync_weights())

  def test_post_weight_sync_lost_reply_reconciles_via_status_over_grpc(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(num_rollout_workers=2) as harness:
      harness.injector.on(
          "rollout_1",
          "post_weight_sync",
          fault_injection.LoseReply(
              RuntimeError("simulated gRPC stream reset after commit")
          ),
          times=1,
      )
      program = harness.build_program(
          num_prompts=2,
          max_steps=1,
          sync_weights=True,
          precompile_trainer=False,
      )
      future = harness.start_program(program)
      future.result(timeout=60.0)

      self.assertEqual(harness.fake_trainer.step_count, 1)
      for sampler in harness.samplers.values():
        self.assertEqual(sampler.policy_version, 1)
      for worker in harness.rollout_workers.values():
        self.assertEqual(worker.state, datatypes.WorkerState.READY)

  def test_pre_weight_sync_crash_evicts_dead_worker_and_continues_training(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=1,
        ),
    ) as harness:
      gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_1",
          "pre_weight_sync",
          fault_injection.Block(gate),
          times=1,
      )
      program = harness.build_program(
          num_prompts=2, max_steps=1, sync_weights=True
      )
      future = harness.start_program(program)
      self.assertTrue(gate.entered.wait(timeout=15.0))
      harness.stop_worker_server("rollout_1", grace=0.0)
      gate.release()
      future.result(timeout=60.0)

      self.assertEqual(harness.fake_trainer.step_count, 1)
      self.assertNotIn("rollout_1", harness.orchestrator.registry.worker_ids())
      self.assertIn("rollout_0", harness.orchestrator.registry.worker_ids())
      self.assertEqual(harness.samplers["rollout_0"].policy_version, 1)
      # 1 initial sync (with in-place pre-transfer eviction of rollout_1) +
      # 1 post-step sync == 2 prepare/release pairs (not 3).
      self.assertEqual(harness.fake_trainer.prepare_calls, 2)
      self.assertEqual(harness.fake_trainer.release_calls, 2)

  def test_idle_dead_worker_between_steps_evicted_on_next_weight_sync(
      self,
  ) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=1,
        ),
    ) as harness:
      program = harness.build_program(
          num_prompts=2, max_steps=1, sync_weights=True
      )
      future = harness.start_program(program)
      future.result(timeout=60.0)
      self.assertEqual(harness.samplers["rollout_0"].policy_version, 1)
      self.assertEqual(harness.samplers["rollout_1"].policy_version, 1)

      # Stop rollout_1's gRPC server while idle between steps; next weight sync
      # hits _ControlPlaneCache status probe, evicts rollout_1 in-place, and
      # commits on rollout_0.
      harness.stop_worker_server("rollout_1", grace=0.0)
      asyncio.run(program.engine.sync_weights())

      self.assertNotIn("rollout_1", harness.orchestrator.registry.worker_ids())
      self.assertEqual(harness.samplers["rollout_0"].policy_version, 2)

  def _make_drain_harness(self, weight_sync_handler=None):
    return fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        weight_sync_handler=weight_sync_handler,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, max_task_retries=1, min_active_rollout_workers=1
        ),
    )

  def _start_drain_program(self, harness, on_step_begin=None):
    return harness.start_program(
        harness.build_program(
            num_prompts=4,
            max_steps=2,
            num_generations=2,
            mini_batch_size=2,
            batch_size=2,
            sync_weights=True,
            on_step_begin=on_step_begin,
        )
    )

  def _drain_r1_and_verify_cluster(
      self,
      harness: fake_cluster.FakeClusterHarness,
      *,
      gate: fault_injection.FaultGate,
      wait_cond: Callable[[], bool],
      wait_desc: str,
      expected_state_before_release: datatypes.WorkerState,
      expected_r1_policy_version: int,
      program_future: concurrent.futures.Future[Any],
      mark_before_drain: bool = False,
  ) -> None:
    r1_worker = harness.rollout_workers["rollout_1"]
    r1_sampler = harness.samplers["rollout_1"]
    r1_handle = harness.orchestrator.registry.handle("rollout_1")
    if mark_before_drain:
      self.assertTrue(
          harness.orchestrator.mark_worker_draining(
              "rollout_1", r1_worker.instance_id
          )
      )
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      drain_fut = pool.submit(r1_handle.submit, "drain", timeout_s=10.0)
      _wait_until(wait_cond, desc=wait_desc)
      self.assertEqual(r1_worker.state, expected_state_before_release)
      self.assertFalse(drain_fut.done())
      gate.release()
      drain_resp = drain_fut.result(timeout=15.0)
    self.assertTrue(drain_resp.metadata["drained"])
    self.assertEqual(drain_resp.metadata["remaining"], 0)
    self.assertEqual(r1_worker.state, datatypes.WorkerState.DRAINING)
    self.assertEqual(r1_sampler.policy_version, expected_r1_policy_version)
    r1_samples_after_drain = r1_sampler.sample_calls
    if expected_r1_policy_version == 0:
      self.assertGreaterEqual(r1_samples_after_drain, 1)

    program_future.result(timeout=60.0)
    self.assertEqual(harness.fake_trainer.step_count, 2)
    self.assertEqual(r1_sampler.sample_calls, r1_samples_after_drain)
    self.assertGreater(harness.samplers["rollout_0"].sample_calls, 0)
    self.assertEqual(harness.samplers["rollout_0"].policy_version, 2)
    self.assertEqual(r1_sampler.policy_version, expected_r1_policy_version)
    self.assertEqual(
        harness.orchestrator.registry.status("rollout_1"),
        worker_registry.AdmissionStatus.DRAINING,
    )
    engine = harness.orchestrator.engine
    assert engine is not None
    coordinator = engine._weight_sync_coordinator  # pylint: disable=protected-access
    assert coordinator is not None
    self.assertIsNone(coordinator.poisoned)
    metrics = engine.fault_tolerance_metrics()
    self.assertEqual(metrics["ft/evictions_total/task_session"], 0.0)
    self.assertEqual(
        harness.orchestrator.fault_tolerance_manager.weight_sync_evictions_total,
        0,
    )
    self.assertEqual(metrics["ft/fleet/rollout_active"], 1.0)
    self.assertEqual(metrics["ft/fleet/rollout_draining"], 1.0)
    # Exited DRAINING worker must not fail orchestrator.shutdown().
    harness.stop_worker_server("rollout_1", grace=0.0)
    harness.orchestrator.shutdown()

  def test_graceful_drain_mid_rollout_finishes_inflight_and_skips_next_sync(
      self,
  ) -> None:
    with self._make_drain_harness() as harness:
      inflight_gate = fault_injection.FaultGate()
      r1_sampler = harness.samplers["rollout_1"]
      orig_sample = r1_sampler.sample
      blocked_once = False

      async def _gated_sample(sampling_requests):
        nonlocal blocked_once
        if not blocked_once:
          blocked_once = True
          await inflight_gate.wait_async()
        return await orig_sample(sampling_requests)

      r1_sampler.sample = _gated_sample
      future = self._start_drain_program(harness)
      try:
        self.assertTrue(inflight_gate.entered.wait(timeout=30.0))
        r1_worker = harness.rollout_workers["rollout_1"]
        self._drain_r1_and_verify_cluster(
            harness,
            gate=inflight_gate,
            wait_cond=lambda: r1_worker.state == datatypes.WorkerState.DRAINING,
            wait_desc="rollout_1 entering DRAINING",
            expected_state_before_release=datatypes.WorkerState.DRAINING,
            expected_r1_policy_version=0,
            program_future=future,
        )
      finally:
        inflight_gate.release()

  def test_graceful_drain_mid_weight_sync_finishes_round_and_continues_on_survivor(
      self,
  ) -> None:
    handler = fake_cluster.RecordingFaultHandler()
    transfer_gate = fault_injection.FaultGate()
    with self._make_drain_harness(weight_sync_handler=handler) as harness:
      future = self._start_drain_program(
          harness,
          on_step_begin=lambda s: setattr(
              handler, "transfer_gate", transfer_gate if s == 0 else None
          ),
      )
      try:
        self.assertTrue(transfer_gate.entered.wait(timeout=30.0))
        r1_worker = harness.rollout_workers["rollout_1"]
        self.assertEqual(r1_worker.state, datatypes.WorkerState.SYNCING)
        self._drain_r1_and_verify_cluster(
            harness,
            gate=transfer_gate,
            wait_cond=lambda: r1_worker._traffic.is_drain_requested,  # pylint: disable=protected-access
            wait_desc="rollout_1 latching drain during SYNCING",
            expected_state_before_release=datatypes.WorkerState.SYNCING,
            expected_r1_policy_version=1,
            program_future=future,
        )
      finally:
        transfer_gate.release()

  def test_pre_weight_sync_retry_after_drain_latch_commits_without_stranding(
      self,
  ) -> None:
    with self._make_drain_harness() as harness:
      harness.orchestrator.bring_up_workers()
      engine = harness.orchestrator._create_engine()  # pylint: disable=protected-access
      r1_worker = harness.rollout_workers["rollout_1"]
      r1_handle = harness.orchestrator.registry.handle("rollout_1")
      orig_mgr_pre = r1_worker.manager.pre_weight_sync
      orig_asubmit = r1_handle.asubmit
      entered_pre = fault_injection.FaultGate()
      pre_attempts = 0
      drain_holder: list[concurrent.futures.Future[Any]] = []

      async def _drop_first_mgr_pre(*args: Any, **kwargs: Any) -> Any:
        nonlocal pre_attempts
        pre_attempts += 1
        if pre_attempts == 1:
          await entered_pre.wait_async()
          raise RuntimeError("attempt 1 interrupted before prepared")
        return await orig_mgr_pre(*args, **kwargs)

      r1_worker.manager.pre_weight_sync = _drop_first_mgr_pre

      with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        first_rpc_dropped = False

        async def _drop_first_pre_rpc(
            method_name: str, *args: Any, **kwargs: Any
        ) -> Any:
          nonlocal first_rpc_dropped
          if method_name == "pre_weight_sync" and not first_rpc_dropped:
            first_rpc_dropped = True
            rpc_task = asyncio.create_task(
                orig_asubmit(method_name, *args, **kwargs)
            )
            await asyncio.to_thread(entered_pre.entered.wait, 10.0)
            # Worker is SYNCING with phase="idle"; latch drain before retry.
            drain_holder.append(
                pool.submit(r1_handle.submit, "drain", timeout_s=10.0)
            )
            await asyncio.to_thread(
                _wait_until,
                lambda: r1_worker._traffic.is_drain_requested,  # pylint: disable=protected-access
                desc="rollout_1 latching drain before pre retry",
            )
            entered_pre.release()
            try:
              await rpc_task
            except Exception:  # pylint: disable=broad-exception-caught
              pass
            raise ConnectionError("transient pre_weight_sync reply drop")
          return await orig_asubmit(method_name, *args, **kwargs)

        r1_handle.asubmit = _drop_first_pre_rpc
        try:
          version = asyncio.run(engine.sync_weights(policy_version=1))
          drain_resp = drain_holder[0].result(timeout=10.0)
        finally:
          entered_pre.release()
          asyncio.run(engine.close())

      self.assertEqual(version, 1)
      self.assertEqual(pre_attempts, 2)
      self.assertTrue(drain_resp.metadata["drained"])
      self.assertEqual(r1_worker.state, datatypes.WorkerState.DRAINING)
      self.assertEqual(harness.samplers["rollout_1"].policy_version, 1)
      self.assertEqual(
          harness.orchestrator.fault_tolerance_manager.weight_sync_evictions_total,
          0,
      )

  # =========================================================================
  # Bug-Pinning Tests (@unittest.expectedFailure)
  # =========================================================================

  @unittest.expectedFailure
  def test_bug_pin_missing_prompt_id_in_error_response_starves_group(
      self,
  ) -> None:
    """Pins distributed_rl_engine.py:56: missing prompt_id in error metadata falls back to ''."""
    with fake_cluster.FakeClusterHarness(num_rollout_workers=1) as harness:
      harness.injector.on(
          fault_injection.ANY,
          "generate",
          fault_injection.Return(
              datatypes.RolloutResponse(
                  request_id="req_prompt_0_g0_v0",
                  status="ERROR",
                  payload=None,
                  error=datatypes.ErrorInfo(
                      error_type="RuntimeError",
                      message="missing metadata",
                      retryable=False,
                  ),
                  metadata={},
              )
          ),
          where=lambda req: (
              _extract_prompt_id(req) == "prompt_0"
              and _extract_group_index(req) == 0
          ),
          times=1,
      )
      program = harness.build_program(
          num_prompts=1,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          sync_weights=False,
      )
      future = harness.start_program(program)
      future.result(timeout=30.0)
      self.assertEqual(harness.fake_trainer.step_count, 1)

  @unittest.expectedFailure
  def test_bug_pin_critique_stage_exception_swallowed_fails_to_propagate(
      self,
  ) -> None:
    """Pins rl_program.py:672: critique_stage swallows exceptions and breaks."""
    with fake_cluster.FakeClusterHarness(num_rollout_workers=1) as harness:
      gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_0",
          "generate",
          fault_injection.Block(gate),
          times=None,
      )
      program = harness.build_program(
          num_prompts=1,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          sync_weights=False,
      )
      asyncio.run(
          program.raw_q.put_exception(RuntimeError("raw_q get_group error"))
      )
      future = harness.start_program(program)
      with self.assertRaisesRegex(RuntimeError, "raw_q get_group error"):
        future.result(timeout=1.5)

  # TODO: b/577214994 - Detect in-place worker restarts and lift expectedFailure.
  @unittest.expectedFailure
  def test_bug_pin_same_port_worker_restart_loses_in_flight_task(self) -> None:
    """Pins task_session.py:486: in-place same-port restart loses in-flight task id."""
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        poll_retry_budget_s=2.0,
    ) as harness:
      gate = fault_injection.FaultGate()
      harness.injector.on(
          "rollout_0",
          "generate",
          fault_injection.Block(gate),
          times=1,
      )
      program = harness.build_program(
          num_prompts=1,
          max_steps=1,
          num_generations=2,
          mini_batch_size=1,
          sync_weights=False,
      )
      future = harness.start_program(program)
      self.assertTrue(gate.entered.wait(timeout=30.0))
      harness.restart_worker("rollout_0", same_port=True, re_register=False)
      gate.release()
      with self.assertRaises(task_session.WorkerUnreachableError):
        future.result(timeout=2.0)


if __name__ == "__main__":
  absltest.main()
