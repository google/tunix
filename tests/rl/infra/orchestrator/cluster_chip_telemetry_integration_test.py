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

"""End-to-end real-gRPC integration tests for live cluster chip telemetry."""

from unittest import mock

from absl.testing import absltest
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_export
from tunix.rl.common import datatypes
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry
from tunix.rl.infra.orchestrator import worker_registry
from tunix.tests.rl import fake_cluster


def _collect_allocated_chips(
    reader: sdk_export.InMemoryMetricReader,
) -> dict[tuple[str, str], float]:
  """Reads `tunix.cluster.allocated_chips` data points as `(role, status) -> val`."""
  data = reader.get_metrics_data()
  points: dict[tuple[str, str], float] = {}
  if data is None:
    return points
  for rm in data.resource_metrics:
    for sm in rm.scope_metrics:
      for metric in sm.metrics:
        if metric.name != otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name:
          continue
        for pt in metric.data.data_points:
          points[(str(pt.attributes["role"]), str(pt.attributes["status"]))] = (
              float(pt.value)
          )
  return points


class ClusterChipTelemetryIntegrationTest(absltest.TestCase):

  def test_fake_cluster_non_zero_tpu_step_scalars_gauge_rejoin_displace_evict(
      self,
  ):
    worker_chips = {
        "trainer_0": 8,
        "rollout_0": 4,
        "rollout_1": 4,
        "rollout_2": 4,
    }
    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)

    # Patch the global provider before ClusterOrchestrator attaches its own
    # ClusterOtelMetrics observer so this test exercises the real wiring.
    with (
        mock.patch.object(
            otel_metrics.otel_api,
            "get_meter_provider",
            return_value=provider,
        ),
        fake_cluster.FakeClusterHarness(
            num_rollout_workers=2,
            allocated_chips=worker_chips,
        ) as harness,
    ):
      program = harness.build_program(
          num_prompts=2, max_steps=1, num_generations=2, mini_batch_size=2
      )
      self.addCleanup(program.close)
      harness.orchestrator.run(program, bring_up=True)

      # 1. Orchestrator's OTel gauge reflects 8 trainer + 8 rollout = 16 active.
      gauge = _collect_allocated_chips(reader)
      self.assertEqual(gauge[("trainer", "active")], 8.0)
      self.assertEqual(gauge[("rollout", "active")], 8.0)
      self.assertEqual(gauge[("all", "active")], 16.0)
      self.assertEqual(gauge[("rollout", "pending_weight_sync")], 0.0)

      # 2. MetricsLogger recorded step-end active and step-avg chip scalars.
      logger = program.metrics_logger
      self.assertEqual(
          logger.get_metric("cluster", "chips/active_total", "train"), 16.0
      )
      self.assertAlmostEqual(
          logger.get_metric("cluster", "chips/step_avg_total", "train"),
          16.0,
          places=3,
      )
      self.assertEqual(
          logger.get_metric("cluster", "chips/active/trainer", "train"), 8.0
      )
      self.assertEqual(
          logger.get_metric("cluster", "chips/active/rollout", "train"), 8.0
      )
      self.assertAlmostEqual(
          logger.get_metric("cluster", "chips/step_avg/rollout", "train"),
          8.0,
          places=3,
      )
      step_chip_hours_total = logger.get_metric(
          "cluster", "chips/step_chip_hours_total", "train"
      )
      step_chip_hours_trainer = logger.get_metric(
          "cluster", "chips/step_chip_hours/trainer", "train"
      )
      step_chip_hours_rollout = logger.get_metric(
          "cluster", "chips/step_chip_hours/rollout", "train"
      )
      self.assertGreater(step_chip_hours_total, 0.0)
      self.assertGreater(step_chip_hours_trainer, 0.0)
      self.assertGreater(step_chip_hours_rollout, 0.0)
      self.assertAlmostEqual(
          step_chip_hours_trainer + step_chip_hours_rollout,
          step_chip_hours_total,
          places=9,
      )
      self.assertEqual(
          logger.get_metric(
              "cluster", "chips/pending_weight_sync/rollout", "train"
          ),
          0.0,
      )

      # Track live-churn chip metrics across real-gRPC join, promote, restart,
      # and eviction so this test exercises the registry change-listener path.
      assert harness.orchestrator.engine is not None
      finish_churn = harness.orchestrator.engine.begin_step_metrics()

      # 3. Late rollout worker joins -> PENDING_WEIGHT_SYNC (+4 pending chips).
      harness.add_rollout_worker("rollout_2")
      harness.orchestrator.registry.wait_for_workers(
          {datatypes.Role.ROLLOUT: 1},
          statuses=(worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,),
          timeout=10.0,
      )
      gauge_pending = _collect_allocated_chips(reader)
      self.assertEqual(gauge_pending[("rollout", "active")], 8.0)
      self.assertEqual(gauge_pending[("rollout", "pending_weight_sync")], 4.0)
      self.assertEqual(gauge_pending[("all", "active")], 16.0)
      self.assertEqual(gauge_pending[("all", "pending_weight_sync")], 4.0)

      # 4. Promote late worker to ACTIVE -> 12 active rollout, 20 active total.
      h_r2 = harness.orchestrator.registry.handle("rollout_2")
      self.assertTrue(
          harness.orchestrator.registry.set_status(
              "rollout_2",
              worker_registry.AdmissionStatus.ACTIVE,
              expected_handle=h_r2,
              expected_status=(
                  worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC
              ),
          )
      )
      self.assertEqual(
          _collect_allocated_chips(reader)[("all", "active")], 20.0
      )

      # 5. Crash-restart displacement of rollout_1 drops active total by 4.
      harness.restart_worker("rollout_1", override=True, re_register=True)
      harness.orchestrator.registry.wait_for_workers(
          {datatypes.Role.ROLLOUT: 1},
          statuses=(worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,),
          timeout=10.0,
      )
      gauge_displaced = _collect_allocated_chips(reader)
      self.assertEqual(gauge_displaced[("rollout", "active")], 8.0)
      self.assertEqual(gauge_displaced[("rollout", "pending_weight_sync")], 4.0)

      # 6. FaultToleranceManager eviction of rollout_0 drops active total by 4.
      h_r0 = harness.orchestrator.registry.handle("rollout_0")
      with self.assertLogs(level="WARNING") as warn_logs:
        harness.orchestrator.fault_tolerance_manager.on_worker_unreachable(
            h_r0, ConnectionError("simulated worker loss")
        )
      self.assertTrue(
          any(
              "Evicted failed worker 'rollout_0'" in line
              for line in warn_logs.output
          ),
          warn_logs.output,
      )
      gauge_evicted = _collect_allocated_chips(reader)
      self.assertEqual(gauge_evicted[("rollout", "active")], 4.0)
      self.assertEqual(gauge_evicted[("all", "active")], 12.0)

      churn_metrics = finish_churn()
      self.assertEqual(churn_metrics["cluster/chips/active_total"], 12.0)
      self.assertEqual(churn_metrics["cluster/chips/active/trainer"], 8.0)
      self.assertEqual(churn_metrics["cluster/chips/active/rollout"], 4.0)
      self.assertEqual(
          churn_metrics["cluster/chips/pending_weight_sync/rollout"], 4.0
      )
      self.assertGreater(
          churn_metrics["cluster/chips/step_chip_hours/rollout"], 0.0
      )
      self.assertGreater(
          churn_metrics["cluster/chips/step_chip_hours_total"], 0.0
      )

    # Exiting the harness shuts down ClusterOrchestrator and detaches the gauge.
    self.assertEmpty(_collect_allocated_chips(reader))


if __name__ == "__main__":
  absltest.main()
