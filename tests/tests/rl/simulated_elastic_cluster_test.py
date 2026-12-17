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

"""Unit tests for SimulatedElasticCluster harness primitives."""

from absl.testing import absltest
from tunix.rl.common import otel_registry
from tunix.tests.rl import fault_injection
from tunix.tests.rl import simulated_elastic_cluster as sim_lib


class SimulatedElasticClusterTest(absltest.TestCase):

  def test_smoke_run_invariants_and_clean_thread_exit(self):
    sim = sim_lib.SimulatedElasticCluster(num_rollout_workers=2)
    try:
      program = sim.build_program(num_prompts=4, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)
      fut.result(timeout=20.0)

      snap = sim.read_metrics()
      self.assertEqual(snap.fleet_workers("active"), 2.0)
      self.assertEqual(snap.training_step(), 1.0)
      self.assertEqual(snap.step_duration_count(), 1)
      sim.assert_global_invariants(
          program=program,
          expected_steps=1,
          expected_active=2,
          expected_policy_version=1,
      )
    finally:
      sim.close()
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
      self.assertEqual(before.decode_tokens("rollout_1"), 50.0)
      completed_before = before.trajectories_completed("rollout_1")
      self.assertGreaterEqual(completed_before, 1.0)

      res = sim.scale_in("rollout_1", mode="sigterm", grace=0.2)
      self.assertIsNotNone(res.post_stop_snapshot)
      assert res.post_stop_snapshot is not None
      # Post-stop on the stopped worker's own reader: observables vanish while
      # synchronous `trajectories.completed` stays frozen at its final count.
      res.post_stop_snapshot.assert_absent(
          otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name
      )
      res.post_stop_snapshot.assert_absent(
          otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name
      )
      self.assertEqual(
          res.post_stop_snapshot.trajectories_completed("rollout_1"),
          completed_before,
      )

      # Regrow the same ordinal with a fresh `(worker_id, instance_id)` reader.
      sim.scale_out("rollout_1", override=True)
      fresh = sim.read_worker_metrics("rollout_1")
      fresh.assert_absent(otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name)
      self.assertEqual(fresh.inflight("rollout_1", phase="sampling"), 0.0)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_hard_kill_tombstones_sandboxes_and_freezes_stale_series_ttl(self):
    now = [100.0]
    reset_gate = fault_injection.FaultGate()
    with sim_lib.SimulatedElasticCluster(
        num_rollout_workers=2,
        env_reset_gate=reset_gate,
        env_reset_gate_workers={"rollout_1"},
        clock_fn=lambda: now[0],
    ) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_1", running=2, waiting=1, kv_usage=0.6, decode_tokens=80
      )
      program = sim.build_program(num_prompts=4, max_steps=1, mini_batch_size=2)
      fut = sim.start_program(program)

      self.assertTrue(reset_gate.entered.wait(timeout=10.0))
      sim.wait_until_metric(
          lambda s: s.inflight("rollout_1", phase="env") >= 1.0
      )
      res = sim.scale_in("rollout_1", mode="hard_kill", stale_ttl_s=300.0)
      # Release gate so any in-process teardown unblocks and hits tombstone.
      reset_gate.release()
      fut.result(timeout=20.0)

      self.assertNotEmpty(sim.sandbox_ledger.leaked_leases())
      self.assertTrue(
          all(
              lease.worker_id == "rollout_1"
              and lease.instance_id == res.instance_id
              for lease in sim.sandbox_ledger.leaked_leases()
          )
      )

      # Stale series stay visible inside the 300 s window and disappear after,
      # and explicit `now_s` reads do not destructively prune future checks.
      expired_snap = sim.read_metrics(now_s=401.0, include_stale=True)
      expired_snap.assert_absent(
          otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
          worker_id="rollout_1",
      )
      stale_snap = sim.read_metrics(now_s=200.0, include_stale=True)
      self.assertEqual(stale_snap.decode_tokens("rollout_1"), 80.0)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_tombstoned_ledger_rejects_acquire_and_closed_env_rejects_reset(self):
    ledger = sim_lib.ExternalSandboxLedger()
    live_tok = ledger.acquire(
        worker_id="rollout_0", instance_id="inst-0", sandbox_key="p0:g0"
    )
    ledger.tombstone_instance("rollout_1", "inst-1")
    with self.assertRaisesRegex(RuntimeError, "Tombstoned worker instance"):
      ledger.acquire(
          worker_id="rollout_1", instance_id="inst-1", sandbox_key="p0:g0"
      )
    active = ledger.active_lease("p0:g0")
    self.assertIsNotNone(active)
    assert active is not None
    self.assertEqual(active.token, live_tok)

    controller = sim_lib.ControlledEnvController(ledger=ledger)
    env = sim_lib.ControlledMockEnvironment(
        controller=controller,
        worker_id="rollout_0",
        instance_id_fn=lambda: "inst-0",
        prompt_id="p1",
        group_index=0,
    )
    env.close()
    with self.assertRaisesRegex(RuntimeError, "already closed"):
      env.reset()
    self.assertIsNone(ledger.active_lease("p1:g0"))

  def test_scale_out_guards_duplicates_skips_used_ordinals_and_restart_detaches(
      self,
  ):
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      with self.assertRaisesRegex(ValueError, "already active"):
        sim.scale_out("rollout_0")

      explicit_id = sim.scale_out("rollout_1")
      self.assertEqual(explicit_id, "rollout_1")
      auto_id = sim.scale_out()
      self.assertEqual(auto_id, "rollout_2")

      # Restarting an active worker detaches its prior telemetry slot so
      # `read_metrics()` never sees duplicate series for the same worker_id.
      sim.restart_worker("rollout_0", override=True)
      snap = sim.read_metrics()
      self.assertEqual(snap.inflight("rollout_0", phase="sampling"), 0.0)
    sim.wait_for_threads_clean(timeout=5.0)

  def test_vllm_controller_restart_monotonicity_and_invalid_kv_absence(self):
    with sim_lib.SimulatedElasticCluster(num_rollout_workers=1) as sim:
      sim.set_vllm_prometheus_stats(
          "rollout_0", running=1, waiting=2, kv_usage=0.5, decode_tokens=100
      )
      snap1 = sim.read_worker_metrics("rollout_0")
      self.assertEqual(snap1.decode_tokens("rollout_0"), 100.0)
      self.assertAlmostEqual(snap1.kv_cache_usage_ratio("rollout_0"), 0.5)

      # Simulate vLLM engine restart resetting raw counter from 100 -> 15.
      sim.reset_vllm_decode_tokens("rollout_0", initial_value=15)
      snap2 = sim.read_worker_metrics("rollout_0")
      self.assertEqual(snap2.decode_tokens("rollout_0"), 115.0)

      # Non-finite or negative decode_tokens / initial_value fail early.
      for bad_val in (float("nan"), float("inf"), -1.0):
        with self.assertRaisesRegex(ValueError, "finite and >= 0"):
          sim.set_vllm_prometheus_stats("rollout_0", decode_tokens=bad_val)
        with self.assertRaisesRegex(ValueError, "finite and >= 0"):
          sim.reset_vllm_decode_tokens("rollout_0", initial_value=bad_val)

      # Out-of-range and NaN KV samples must make the OTel KV series absent.
      for bad_kv in (1.25, float("nan")):
        sim.set_vllm_prometheus_stats("rollout_0", kv_usage=bad_kv)
        bad_snap = sim.read_worker_metrics("rollout_0")
        bad_snap.assert_absent(
            otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
            worker_id="rollout_0",
        )
        with self.assertRaises(KeyError):
          bad_snap.kv_cache_usage_ratio("rollout_0")
    sim.wait_for_threads_clean(timeout=5.0)

  def test_close_releases_entered_sample_and_fwd_bwd_gates(self):
    sample_gate = fault_injection.FaultGate()
    sim_sample = sim_lib.SimulatedElasticCluster(num_rollout_workers=1)
    sim_sample.samplers["rollout_0"].sample_gate = sample_gate
    sim_sample.start_program(
        sim_sample.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
    )
    self.assertTrue(sample_gate.entered.wait(timeout=10.0))
    sim_sample.close()
    sim_sample.wait_for_threads_clean(timeout=5.0)

    fwd_gate = fault_injection.FaultGate()
    sim_fwd = sim_lib.SimulatedElasticCluster(num_rollout_workers=1)
    # Assign directly on `fake_trainer` to verify `close()` releases post-init
    # gate assignments as well as constructor-injected ones.
    sim_fwd.fake_trainer.fwd_bwd_gate = fwd_gate
    sim_fwd.start_program(
        sim_fwd.build_program(num_prompts=2, max_steps=1, mini_batch_size=2)
    )
    self.assertTrue(fwd_gate.entered.wait(timeout=10.0))
    sim_fwd.close()
    sim_fwd.wait_for_threads_clean(timeout=5.0)


if __name__ == "__main__":
  absltest.main()
