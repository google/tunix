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

"""Smoke tests for FakeClusterHarness and RecordingFaultHandler."""

import threading
from absl.testing import absltest
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl.common import otel_registry
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import otel_testing


class FakeClusterTest(absltest.TestCase):

  def test_fake_cluster_e2e_two_steps(self) -> None:
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
    ) as harness:
      program = harness.build_program(
          num_prompts=4,
          max_steps=2,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=True,
      )
      future = harness.start_program(program)
      future.result(timeout=20.0)

      self.assertEqual(harness.fake_trainer.step_count, 2)
      self.assertEqual(harness.fake_trainer.policy_version, 2)
      for wid, sampler in harness.samplers.items():
        self.assertEqual(
            sampler.policy_version,
            2,
            msg=f"{wid} policy_version mismatch",
        )

    # After harness.close(), verify that all RunningWorkerServer threads have terminated
    remaining_worker_threads = [
        t
        for t in threading.enumerate()
        if "worker-server" in t.name and t.is_alive()
    ]
    self.assertEmpty(
        remaining_worker_threads,
        msg=f"Leaked worker threads: {remaining_worker_threads}",
    )

  def test_fake_cluster_with_recording_fault_handler(self) -> None:
    handler = fake_cluster.RecordingFaultHandler()
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=2,
        weight_sync_handler=handler,
    ) as harness:
      program = harness.build_program(
          num_prompts=2,
          max_steps=1,
          num_generations=2,
          mini_batch_size=2,
          sync_weights=True,
      )
      future = harness.start_program(program)
      future.result(timeout=20.0)

      self.assertEqual(harness.fake_trainer.step_count, 1)
      self.assertNotEmpty(handler.transfers)
      self.assertNotEmpty(handler.registered_work_units)

  def test_allocated_chips_and_otel_meter_provider_forwarding(self) -> None:
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    with fake_cluster.FakeClusterHarness(
        num_rollout_workers=1,
        otel_meter_provider=provider,
        allocated_chips_by_role={"trainer": 8, "rollout": 4},
    ) as harness:
      # Also exercise override=True registration path before bring-up.
      harness.restart_worker("rollout_0", override=True)
      program = harness.build_program(
          num_prompts=2, max_steps=1, num_generations=2, mini_batch_size=2
      )
      harness.start_program(program).result(timeout=20.0)
      snap = otel_testing.collect_metrics(reader)
      self.assertEqual(
          otel_testing.single_value(
              snap,
              otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name,
              role="trainer",
              status="active",
          ),
          8.0,
      )
      self.assertEqual(
          otel_testing.single_value(
              snap,
              otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name,
              role="rollout",
              status="active",
          ),
          4.0,
      )
      self.assertEqual(
          otel_testing.single_value(
              snap,
              otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name,
              role="all",
              status="active",
          ),
          12.0,
      )
      self.assertEqual(
          otel_testing.histogram_count(
              snap,
              otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name,
              mode="train",
          ),
          1,
      )

  def test_invalid_allocated_chips_by_role_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, "actor"):
      fake_cluster.FakeClusterHarness(allocated_chips_by_role={"actor": 8})
    with self.assertRaises(ValueError):
      fake_cluster.FakeClusterHarness(allocated_chips_by_role={"rollout": -1})
    with self.assertRaises(TypeError):
      fake_cluster.FakeClusterHarness(allocated_chips_by_role={"trainer": True})


if __name__ == "__main__":
  absltest.main()
