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

"""Unit tests for ClusterOtelMetrics and cluster OTel registry parity."""

from unittest import mock

from absl.testing import absltest
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_export
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import otel_registry
from tunix.dist_rl.orchestrator import orchestrator
from tunix.dist_rl.orchestrator import otel_cluster_metrics
from tunix.dist_rl.orchestrator import worker_registry
from tunix.dist_rl.testing import worker_registry_testing
from tunix.dist_rl.worker import remote_execution


def _collect_points(
    reader: sdk_export.InMemoryMetricReader,
) -> dict[str, dict[tuple[tuple[str, str], ...], float]]:
  """Collects exported gauge points keyed by metric name and sorted attrs."""
  data = reader.get_metrics_data()
  result: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
  if data is None:
    return result
  for rm in data.resource_metrics:
    for sm in rm.scope_metrics:
      for metric in sm.metrics:
        points: dict[tuple[tuple[str, str], ...], float] = {}
        for pt in metric.data.data_points:
          attrs = tuple(sorted((k, str(v)) for k, v in pt.attributes.items()))
          points[attrs] = float(pt.value)
        result[metric.name] = points
  return result


class ClusterOtelMetricsTest(absltest.TestCase):

  def _tpu_info(
      self, num_chips: int, pool_id: str, family: str = "v6e"
  ) -> datatypes.AcceleratorInfo:
    return datatypes.AcceleratorInfo(
        accelerator_kind="tpu",
        family=family,
        num_chips=num_chips,
        num_devices=num_chips,
        devices_per_chip=1,
        pool_id=pool_id,
    )

  def test_emitted_cluster_metrics_have_one_to_one_registry_parity(self):
    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    registry = worker_registry.WorkerRegistry()
    observer = otel_cluster_metrics.ClusterOtelMetrics(
        registry, meter_provider=provider
    )
    self.addCleanup(observer.close)

    handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("trainer-0", [datatypes.Role.ACTOR], handle)
    registry.set_accelerator_info(
        "trainer-0",
        self._tpu_info(8, "worker:trainer-0"),
        expected_handle=handle,
    )
    worker_registry_testing.set_status(
        registry, "trainer-0", worker_registry.AdmissionStatus.ACTIVE
    )

    exported = _collect_points(reader)
    expected_names = {
        spec.name for spec in otel_registry.specs_by_role()["cluster"]
    }
    self.assertEqual(set(exported), expected_names)

  def test_exports_roles_statuses_pool_dedup_and_detaches_on_close(self):
    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    registry = worker_registry.WorkerRegistry()
    observer = otel_cluster_metrics.ClusterOtelMetrics(
        registry, meter_provider=provider
    )
    self.addCleanup(observer.close)

    # Fused trainer+reference (8 chips) + 2 disaggregated rollouts (4 chips
    # each, one active and one pending_weight_sync).
    h_tr = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_r0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_r1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle(
        "fused-0", [datatypes.Role.ACTOR, datatypes.Role.REFERENCE], h_tr
    )
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h_r0)
    registry.register_handle("rollout-1", [datatypes.Role.ROLLOUT], h_r1)
    registry.set_accelerator_info(
        "fused-0", self._tpu_info(8, "worker:fused-0"), expected_handle=h_tr
    )
    registry.set_accelerator_info(
        "rollout-0", self._tpu_info(4, "worker:rollout-0"), expected_handle=h_r0
    )
    registry.set_accelerator_info(
        "rollout-1", self._tpu_info(4, "worker:rollout-1"), expected_handle=h_r1
    )
    worker_registry_testing.set_status(
        registry, "fused-0", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry,
        "rollout-1",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )

    points = _collect_points(reader)[
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name
    ]
    self.assertEqual(points[(("role", "trainer"), ("status", "active"))], 8.0)
    self.assertEqual(points[(("role", "reference"), ("status", "active"))], 8.0)
    self.assertEqual(points[(("role", "rollout"), ("status", "active"))], 4.0)
    self.assertEqual(
        points[(("role", "rollout"), ("status", "pending_weight_sync"))], 4.0
    )
    # Deduplicated cluster total counts fused-0 once (8 + 4 = 12 active).
    self.assertEqual(points[(("role", "all"), ("status", "active"))], 12.0)
    self.assertEqual(
        points[(("role", "all"), ("status", "pending_weight_sync"))], 4.0
    )

    # After close(), observer no longer emits points on the shared provider.
    observer.close()
    exported_after_close = _collect_points(reader)
    self.assertNotIn(
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name, exported_after_close
    )

  def test_shared_provider_replaces_closed_observer_with_next_cluster(self):
    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)

    registry_a = worker_registry.WorkerRegistry()
    observer_a = otel_cluster_metrics.ClusterOtelMetrics(
        registry_a, meter_provider=provider
    )
    observer_a.close()

    registry_b = worker_registry.WorkerRegistry()
    observer_b = otel_cluster_metrics.ClusterOtelMetrics(
        registry_b, meter_provider=provider
    )
    self.addCleanup(observer_b.close)
    handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry_b.register_handle("trainer-b", [datatypes.Role.ACTOR], handle)
    registry_b.set_accelerator_info(
        "trainer-b",
        self._tpu_info(8, "worker:trainer-b"),
        expected_handle=handle,
    )
    worker_registry_testing.set_status(
        registry_b, "trainer-b", worker_registry.AdmissionStatus.ACTIVE
    )

    points = _collect_points(reader)[
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name
    ]
    self.assertEqual(points[(("role", "all"), ("status", "active"))], 8.0)

  def test_orchestrator_attaches_cluster_gauge_and_detaches_on_shutdown(self):
    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)

    with mock.patch.object(
        otel_cluster_metrics.otel_api,
        "get_meter_provider",
        return_value=provider,
    ):
      orch = orchestrator.ClusterOrchestrator()
    self.addCleanup(orch.shutdown)

    handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    handle.submit.return_value = datatypes.Response()
    orch.registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], handle)
    orch.registry.set_accelerator_info(
        "rollout-0",
        self._tpu_info(4, "worker:rollout-0"),
        expected_handle=handle,
    )
    worker_registry_testing.set_status(
        orch.registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )

    points = _collect_points(reader)[
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name
    ]
    self.assertEqual(points[(("role", "rollout"), ("status", "active"))], 4.0)
    self.assertEqual(points[(("role", "all"), ("status", "active"))], 4.0)

    orch.shutdown()
    self.assertNotIn(
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name, _collect_points(reader)
    )


if __name__ == "__main__":
  absltest.main()
