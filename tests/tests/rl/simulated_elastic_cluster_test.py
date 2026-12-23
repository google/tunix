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

"""Core unit tests for SimulatedElasticCluster harness primitives."""

import asyncio
import concurrent.futures
from unittest import mock

from absl.testing import absltest
from tunix.rl.common import otel_registry
from tunix.rl.rollout import sampler as sampler_lib
from tunix.tests.rl import fault_injection
from tunix.tests.rl import otel_testing
from tunix.tests.rl import simulated_elastic_cluster as sim_lib
from tunix.tests.rl import test_utils


class SimulatedElasticClusterTest(absltest.TestCase):

  def test_smoke_run_invariants_and_clean_thread_exit(self):
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=2) as sim:
      program = sim.build_program(num_prompts=4, max_steps=1, mini_batch_size=2)
      sim.start_program(program).result(timeout=20.0)

      pts = sim.read_metrics()
      self.assertEqual(
          otel_testing.single_value(
              pts, otel_registry.FT_FLEET_WORKERS_SPEC.name, status="active"
          ),
          2.0,
      )
      self.assertEqual(
          otel_testing.single_value(
              pts, otel_registry.ORCHESTRATOR_STEP_SPEC.name, mode="train"
          ),
          1.0,
      )
      self.assertEqual(
          otel_testing.histogram_count(
              pts,
              otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name,
              mode="train",
          ),
          1,
      )
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=2,
          expected_policy_version=1,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  def test_per_instance_meter_provider_resets_counters_on_same_ordinal_regrow(
      self,
  ):
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=2) as sim:
      program = sim.build_program(num_prompts=4, max_steps=1, mini_batch_size=2)
      sim.start_program(program).result(timeout=20.0)

      sim.set_vllm_prometheus_stats(
          "rollout_1", running=1, waiting=0, kv_usage=0.25, decode_tokens=50
      )
      before = sim.read_worker_metrics("rollout_1")
      self.assertEqual(
          otel_testing.single_value(
              before,
              otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
              worker_id="rollout_1",
          ),
          50.0,
      )
      completed_before = otel_testing.sum_values(
          before,
          otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name,
          worker_id="rollout_1",
      )
      self.assertGreaterEqual(completed_before, 1.0)

      res = sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      self.assertIsNotNone(res.post_stop_snapshot)
      assert res.post_stop_snapshot is not None
      otel_testing.assert_absent(
          res.post_stop_snapshot,
          otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name,
      )
      otel_testing.assert_absent(
          res.post_stop_snapshot,
          otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
      )
      self.assertEqual(
          otel_testing.sum_values(
              res.post_stop_snapshot,
              otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name,
              worker_id="rollout_1",
          ),
          completed_before,
      )

      sim.scale_out("rollout_1", override=True)
      fresh = sim.read_worker_metrics("rollout_1")
      otel_testing.assert_absent(
          fresh, otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name
      )
      self.assertEqual(
          otel_testing.single_value(
              fresh,
              otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name,
              worker_id="rollout_1",
              phase="sampling",
          ),
          0.0,
      )
    sim.wait_for_threads_clean(timeout=5.0)

  def test_hard_kill_tombstones_sandboxes_and_drops_worker_metrics(self):
    reset_gate = fault_injection.FaultGate()
    close_gate = fault_injection.FaultGate()
    self.addCleanup(reset_gate.release)
    self.addCleanup(close_gate.release)
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=1,
        env_reset_gate=reset_gate,
        env_close_gate=close_gate,
        env_close_gate_workers={"rollout_1"},
    ) as sim:
      sim.scale_out("rollout_1")
      sim.set_vllm_prometheus_stats(
          "rollout_1", running=2, waiting=1, kv_usage=0.6, decode_tokens=80
      )
      program = sim.build_program(num_prompts=4, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)

      r1_id = sim.rollout_workers["rollout_1"].instance_id
      self.assertTrue(reset_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda p: (
              otel_testing.single_value(
                  p,
                  otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name,
                  worker_id="rollout_1",
                  phase="env",
              )
              >= 1.0
              and bool(sim.sandbox_ledger.open_leases_for("rollout_1", r1_id))
          )
      )
      open_leases = sim.sandbox_ledger.open_leases_for("rollout_1", r1_id)
      self.assertNotEmpty(open_leases)
      open_keys = [lease.sandbox_key for lease in open_leases]
      self.assertLen(set(open_keys), len(open_keys))
      for lease in open_leases:
        self.assertRegex(lease.sandbox_key, r"^prompt_\d+:g\d+$")
        self.assertEqual(
            sim.sandbox_ledger.active_lease(lease.sandbox_key), lease
        )
      res = sim.scale_in("rollout_1", mode="hard_kill")
      reset_gate.release()
      fut.result(timeout=20.0)
      # Hard-killed instances are tombstoned and never enter env.close().
      self.assertFalse(close_gate.entered.is_set())

      leaked = sim.sandbox_ledger.leaked_leases()
      self.assertNotEmpty(leaked)
      leaked_keys = [lease.sandbox_key for lease in leaked]
      self.assertLen(set(leaked_keys), len(leaked_keys))
      self.assertTrue(
          all(
              l.worker_id == "rollout_1" and l.instance_id == res.instance_id
              for l in leaked
          )
      )
      for lease in leaked:
        self.assertRegex(lease.sandbox_key, r"^prompt_\d+:g\d+$")

      otel_testing.assert_absent(
          sim.read_metrics(),
          otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
          worker_id="rollout_1",
      )
    sim.wait_for_threads_clean(timeout=5.0)

  def test_vllm_stats_restart_monotonicity_and_invalid_kv_absence(self):
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=2, kv_usage=0.5, decode_tokens=100
      )
      pts1 = sim.read_worker_metrics("rollout_0")
      self.assertEqual(
          otel_testing.single_value(
              pts1,
              otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
              worker_id="rollout_0",
          ),
          100.0,
      )
      self.assertAlmostEqual(
          otel_testing.single_value(
              pts1,
              otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
              worker_id="rollout_0",
          ),
          0.5,
      )

      sim.reset_vllm_decode_tokens("rollout_0", initial_value=15)
      pts2 = sim.read_worker_metrics("rollout_0")
      self.assertEqual(
          otel_testing.single_value(
              pts2,
              otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
              worker_id="rollout_0",
          ),
          115.0,
      )

      for bad_val in (float("nan"), float("inf"), -1.0):
        with self.assertRaisesRegex(ValueError, "finite and >= 0"):
          sim.set_vllm_prometheus_stats(
              "rollout_0", running=99.0, decode_tokens=bad_val
          )
        with self.assertRaisesRegex(ValueError, "finite and >= 0"):
          sim.reset_vllm_decode_tokens("rollout_0", initial_value=bad_val)
      self.assertEqual(
          otel_testing.single_value(
              sim.read_worker_metrics("rollout_0"),
              otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC.name,
              worker_id="rollout_0",
              state="running",
          ),
          1.0,
      )

      for bad_kv in (1.25, float("nan")):
        sim.set_vllm_prometheus_stats("rollout_0", kv_usage=bad_kv)
        otel_testing.assert_absent(
            sim.read_worker_metrics("rollout_0"),
            otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
            worker_id="rollout_0",
        )
    sim.wait_for_threads_clean(timeout=5.0)

  def test_scale_out_guards_restart_and_close_releases_gates(self):
    sample_gate = fault_injection.FaultGate()
    fwd_gate = fault_injection.FaultGate()
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      with self.assertRaisesRegex(ValueError, "trainer_0"):
        sim.scale_out("trainer_0")
      with self.assertRaisesRegex(ValueError, "already active"):
        sim.scale_out("rollout_0")
      self.assertEqual(sim.scale_out(), "rollout_1")

      sim.restart_worker("rollout_0", override=True)
      sim.restart_worker("trainer_0", override=True)
      self.assertEqual(
          otel_testing.single_value(
              sim.read_metrics(),
              otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name,
              worker_id="rollout_0",
              phase="sampling",
          ),
          0.0,
      )

      sim_lib.pin_first_sample(sim.samplers["rollout_0"], sample_gate)
      sim.fake_trainer.fwd_bwd_gate = fwd_gate
      fut = sim.start_program(
          sim.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
      )
      self.assertTrue(sample_gate.entered.wait(timeout=10.0))
      sample_gate.release()
      self.assertTrue(fwd_gate.entered.wait(timeout=10.0))
    fwd_gate.wait_sync(timeout=0.0)
    concurrent.futures.wait([fut], timeout=10.0)
    self.assertTrue(fut.done())
    sim.wait_for_threads_clean(timeout=5.0)

  def test_reset_gate_limit_sigterm_cleanup_leak_and_registration_rollback(
      self,
  ):
    reset_gate = fault_injection.FaultGate()
    self.addCleanup(reset_gate.release)
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        env_reset_gate=reset_gate,
        env_reset_gate_limit=1,
    ) as sim:
      fut = sim.start_program(
          sim.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
      )
      self.assertTrue(reset_gate.entered.wait(timeout=10.0))
      # Even while 1 episode holds reset_gate, the other episodes complete.
      sim.wait_until_metric(
          lambda p: (
              otel_testing.sum_values(
                  p, otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name
              )
              == 3.0
          )
      )
      reset_gate.release()
      fut.result(timeout=20.0)

      res = sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      self.assertIsNotNone(res.post_stop_snapshot)
      sim.scale_out("rollout_1", override=True)
      otel_testing.assert_absent(
          sim.read_metrics(),
          otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name,
          worker_id="rollout_1",
      )

      # Pin an unclosed sandbox under a gracefully stopped worker to exercise
      # check_graceful_env_cleanup's failure branch.
      sim.sandbox_ledger.acquire(
          worker_id="rollout_1", instance_id=res.instance_id, sandbox_key="leak"
      )
      with self.assertRaisesRegex(AssertionError, "unclosed sandboxes"):
        sim.assert_global_invariants(check_graceful_env_cleanup=True)

      # Failed registration cleans up active slot and newly started server
      # for both brand-new scale_out and existing-key restart_worker.
      with mock.patch.object(
          sim,
          "register_worker_from_discovery",
          autospec=True,
          side_effect=RuntimeError("disc boom"),
      ):
        with self.assertRaisesRegex(RuntimeError, "disc boom"):
          sim.scale_out("rollout_2")
      self.assertNotIn("rollout_2", sim.servers)
      self.assertEqual(sim.scale_out("rollout_2"), "rollout_2")

      with mock.patch.object(
          sim,
          "register_worker_from_discovery",
          autospec=True,
          side_effect=RuntimeError("restart boom"),
      ):
        with self.assertRaisesRegex(RuntimeError, "restart boom"):
          sim.restart_worker("rollout_2", override=True)
      self.assertNotIn("rollout_2", sim.servers)
      self.assertNotIn("rollout_2", sim.rollout_workers)
      self.assertNotIn("rollout_2", sim.samplers)
      self.assertEqual(sim.scale_out("rollout_2", override=True), "rollout_2")
      sim.restart_worker("rollout_2", override=True)
      self.assertIn("rollout_2", sim.servers)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_sampler_gate_helpers_boundary_matching(self):
    async def _run():
      def _req(rid: str) -> sampler_lib.SamplingRequest:
        return sampler_lib.SamplingRequest(request_id=rid, prompt="hi")

      s1 = test_utils.MockBaseSamplerImpl(default_delay=0.0)
      g1 = fault_injection.FaultGate()
      sim_lib.pin_first_sample(s1, g1)
      t1 = asyncio.create_task(s1.sample(_req("a")))
      t2 = asyncio.create_task(s1.sample(_req("b")))
      self.assertTrue(await asyncio.to_thread(g1.entered.wait, 5.0))
      res2 = await t2
      assert isinstance(res2, sampler_lib.SamplingResponse)
      self.assertEqual(res2.request_id, "b")
      self.assertEqual(s1.sample_calls, 1)
      g1.release()
      res1 = await t1
      assert isinstance(res1, sampler_lib.SamplingResponse)
      self.assertEqual(res1.request_id, "a")

      s2 = test_utils.MockBaseSamplerImpl(default_delay=0.0)
      p1_gate = fault_injection.FaultGate()
      def_gate = fault_injection.FaultGate()
      sim_lib.gate_sampler_by_prompt(
          s2,
          tag_gates=[("", p1_gate), ("prompt_5", p1_gate)],
          ungated_tags={"fast", "prompt_0_"},
          default_gate=def_gate,
      )
      for rid in ("fast_1", "traj_prompt_0_g0:t0"):
        await s2.sample([_req(rid)])
      self.assertFalse(p1_gate.entered.is_set())
      self.assertFalse(def_gate.entered.is_set())

      t_p1 = asyncio.create_task(s2.sample([_req("traj_prompt_5_g0:t0")]))
      # Non-boundary neighbors ("prompt_50_0", "faster_1", "1fast_1") miss
      # tag_gates/ungated_tags and fall through to default_gate.
      t_def = asyncio.gather(
          s2.sample([_req("prompt_50_0")]),
          s2.sample([_req("faster_1")]),
          s2.sample([_req("1fast_1")]),
      )
      self.assertTrue(await asyncio.to_thread(p1_gate.entered.wait, 5.0))
      self.assertTrue(await asyncio.to_thread(def_gate.entered.wait, 5.0))
      self.assertEqual(s2.sample_calls, 2)
      p1_gate.release()
      def_gate.release()
      await t_p1
      await t_def
      self.assertEqual(s2.sample_calls, 6)

    asyncio.run(_run())

  def test_sandbox_ledger_release_gates_and_prompt_id_validation(self):
    ledger = sim_lib.ExternalSandboxLedger()
    t1 = ledger.acquire(
        worker_id="rollout_0", instance_id="i0", sandbox_key="prompt_0:g0"
    )
    t2 = ledger.acquire(
        worker_id="rollout_1", instance_id="i1", sandbox_key="prompt_1:g0"
    )
    self.assertIsNotNone(ledger.active_lease("prompt_0:g0"))
    self.assertTrue(ledger.release(t1))
    self.assertTrue(ledger.release(t1))
    self.assertIsNone(ledger.active_lease("prompt_0:g0"))
    self.assertEqual(ledger.closed_count_for("rollout_0", "i0"), 1)
    ledger.tombstone_instance("rollout_1", "i1")
    self.assertFalse(ledger.release(t2))
    self.assertLen(ledger.leaked_leases(), 1)
    self.assertEqual(ledger.closed_count_for("rollout_1", "i1"), 0)

    reset_gate = fault_injection.FaultGate()
    close_gate = fault_injection.FaultGate()
    ctrl = sim_lib.ControlledEnvController(
        reset_gate=reset_gate,
        close_gate=close_gate,
        close_gate_workers={"rollout_1"},
        ledger=ledger,
    )
    self.assertIs(ctrl.get_close_gate("rollout_1"), close_gate)
    self.assertIsNone(ctrl.get_close_gate("rollout_0"))
    self.assertIsNone(sim_lib.ControlledEnvController().get_close_gate("r0"))
    with self.assertRaises(TimeoutError):
      reset_gate.wait_sync(timeout=0.0)
    ctrl.release_all_gates()
    reset_gate.wait_sync(timeout=0.0)
    close_gate.wait_sync(timeout=0.0)

    with self.assertRaises(TypeError):
      sim_lib.ControlledMockEnvironment(  # pyrefly: ignore[missing-argument]
          controller=ctrl, worker_id="rollout_0", instance_id_fn=lambda: "i0"
      )
    with self.assertRaisesRegex(ValueError, "prompt_id"):
      sim_lib.ControlledMockEnvironment(
          controller=ctrl,
          worker_id="rollout_0",
          instance_id_fn=lambda: "i0",
          prompt_id="",
      )


if __name__ == "__main__":
  absltest.main()
