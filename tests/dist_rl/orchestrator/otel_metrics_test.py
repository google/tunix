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

from __future__ import annotations

import asyncio
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from opentelemetry import metrics as otel_api
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_export
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import otel_registry
from tunix.dist_rl.orchestrator import distributed_rl_engine
from tunix.dist_rl.orchestrator import fault_tolerance_manager
from tunix.dist_rl.orchestrator import orchestrator
from tunix.dist_rl.orchestrator import otel_metrics
from tunix.dist_rl.orchestrator import rl_program
from tunix.dist_rl.orchestrator import worker_registry
from tunix.dist_rl.testing import worker_registry_testing
from tunix.dist_rl.worker import remote_execution
from tunix.dist_rl.worker import task_session


def _full_snapshot(**overrides: float) -> dict[str, float]:
  """Returns a complete 13-key fault-tolerance snapshot with optional edits."""
  keys = (
      [key for _, key in otel_metrics.FT_FLEET_KEYS]
      + [otel_metrics.FT_ACTIVE_RATIO_KEY]
      + [key for _, key in otel_metrics.FT_DEGRADED_KEYS]
      + [key for _, key in otel_metrics.FT_EVENT_KEYS]
  )
  snap = {key: 0.0 for key in keys}
  snap.update(overrides)
  return snap


def _register_rollout(
    registry: worker_registry.WorkerRegistry,
    worker_id: str,
    status: worker_registry.AdmissionStatus | None = None,
) -> None:
  registry.register_handle(
      worker_id,
      [datatypes.Role.ROLLOUT],
      mock.MagicMock(spec=remote_execution.ActorHandle),
  )
  if status is not None:
    worker_registry_testing.set_status(registry, worker_id, status)


def _collect(
    reader: sdk_export.InMemoryMetricReader,
) -> tuple[
    dict[str, str],
    dict[str, list[tuple[dict[str, object], float]]],
]:
  """Returns `(kinds_by_name, points_by_name)` from `reader`."""
  data = reader.get_metrics_data()
  kinds: dict[str, str] = {}
  points: dict[str, list[tuple[dict[str, object], float]]] = {}
  if data is None:
    return kinds, points
  for rm in data.resource_metrics:
    for sm in rm.scope_metrics:
      for metric in sm.metrics:
        if isinstance(metric.data, sdk_export.Sum):
          kinds[metric.name] = "counter"
        elif isinstance(metric.data, sdk_export.Gauge):
          kinds[metric.name] = "gauge"
        else:
          kinds[metric.name] = "histogram"
        points[metric.name] = [
            (dict(dp.attributes or {}), float(dp.value))
            for dp in metric.data.data_points
        ]
  return kinds, points


def _by_attr(
    points: dict[str, list[tuple[dict[str, object], float]]],
    spec: otel_registry.InstrumentSpec,
    attr: str,
) -> dict[object, float]:
  return {a[attr]: v for a, v in points[spec.name]}


class OtelFtMetricsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_emitter_matches_registry_and_engine_keys_one_to_one(self):
    registry = worker_registry.WorkerRegistry()
    engine = distributed_rl_engine.DistributedRLEngine(registry=registry)
    self.addCleanup(lambda: asyncio.run(engine.close()))
    emitter = otel_metrics.FaultToleranceOtelMetrics(
        engine.fault_tolerance_metrics, meter_provider=self.provider
    )
    self.addCleanup(emitter.close)

    kinds, _ = _collect(self.reader)
    expected_specs = {
        spec.name: spec.kind
        for spec in otel_registry.specs_by_role()["fault_tolerance"]
    }
    self.assertEqual(kinds, expected_specs)

    mapped_keys = (
        {key for _, key in otel_metrics.FT_FLEET_KEYS}
        | {otel_metrics.FT_ACTIVE_RATIO_KEY}
        | {key for _, key in otel_metrics.FT_DEGRADED_KEYS}
        | {key for _, key in otel_metrics.FT_EVENT_KEYS}
    )
    self.assertEqual(set(engine.fault_tolerance_metrics()), mapped_keys)
    self.assertEqual(
        {label for label, _ in otel_metrics.FT_FLEET_KEYS},
        {status.value for status in worker_registry.AdmissionStatus},
    )

  def test_emits_live_fleet_degraded_and_event_metrics_until_closed(self):
    registry = worker_registry.WorkerRegistry()
    _register_rollout(
        registry, "active-0", worker_registry.AdmissionStatus.ACTIVE
    )
    _register_rollout(
        registry, "active-1", worker_registry.AdmissionStatus.ACTIVE
    )
    _register_rollout(
        registry,
        "pending-0",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    _register_rollout(registry, "reg-0")

    now = [100.0]
    mock_session = mock.MagicMock(
        spec=task_session.TaskSession,
        task_retries_total=3,
        task_unrecovered_total=1,
        stale_responses_total=4,
    )
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=0.75,
            min_active_rollout_grace_s=60.0,
        ),
    )
    ftm.set_staging_slot_floor(lambda targets: len(targets) * 10, 20)
    emitter = otel_metrics.FaultToleranceOtelMetrics(
        lambda: {
            **ftm.metrics(rollout_session=mock_session),
            "ft/rollout/evicted_release_skips_total": 2.0,
        },
        meter_provider=self.provider,
    )
    self.addCleanup(emitter.close)

    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()
      _, points = _collect(self.reader)
      self.assertEqual(
          _by_attr(points, otel_registry.FT_FLEET_WORKERS_SPEC, "status"),
          {"registered": 1.0, "pending_weight_sync": 1.0, "active": 2.0},
      )
      self.assertEqual(
          points[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 1.0)]
      )
      self.assertEqual(
          _by_attr(points, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"),
          {"active_ratio": 0.0, "staging_slots": 0.0},
      )
      events = _by_attr(points, otel_registry.FT_EVENTS_SPEC, "event")
      self.assertEqual(events["task_retry"], 3.0)
      self.assertEqual(events["task_unrecovered"], 1.0)
      self.assertEqual(events["stale_response"], 4.0)
      self.assertEqual(events["evicted_release_skip"], 2.0)

      # Dropping active-1 breaches both ratio (0.5 < 0.75) and slots (10 < 20).
      registry.unregister("active-1")
      ftm.check_rollout_capacity()
      now[0] = 117.5
      _, degraded = _collect(self.reader)
      self.assertEqual(
          degraded[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 0.5)]
      )
      self.assertEqual(
          _by_attr(
              degraded, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
          ),
          {"active_ratio": 17.5, "staging_slots": 17.5},
      )

      # Promoting pending-0 restores capacity and resets both degraded timers.
      worker_registry_testing.set_status(
          registry, "pending-0", worker_registry.AdmissionStatus.ACTIVE
      )
      ftm.check_rollout_capacity()
      _, recovered = _collect(self.reader)
      self.assertEqual(
          _by_attr(
              recovered, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
          ),
          {"active_ratio": 0.0, "staging_slots": 0.0},
      )

    emitter.close()
    emitter.close()  # Idempotent.
    self.assertEmpty(_collect(self.reader)[1])

  def test_second_instance_on_same_provider_emits_after_first_closes(self):
    first = otel_metrics.FaultToleranceOtelMetrics(
        lambda: _full_snapshot(**{"ft/fleet/rollout_active_ratio": 0.5}),
        meter_provider=self.provider,
    )
    first.close()

    second = otel_metrics.FaultToleranceOtelMetrics(
        lambda: _full_snapshot(**{"ft/fleet/rollout_active_ratio": 0.75}),
        meter_provider=self.provider,
    )
    self.addCleanup(second.close)

    _, points = _collect(self.reader)
    self.assertEqual(
        points[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 0.75)]
    )

  @parameterized.named_parameters(
      dict(testcase_name="shutdown_stops_workers", stop_workers=True),
      dict(testcase_name="local_teardown_only", stop_workers=False),
  )
  def test_cluster_orchestrator_emits_pre_and_post_engine_and_detaches(
      self, stop_workers: bool
  ):
    registry = worker_registry.WorkerRegistry()
    _register_rollout(registry, "r0")

    with mock.patch.object(
        otel_api, "get_meter_provider", return_value=self.provider
    ):
      cluster = orchestrator.ClusterOrchestrator(registry=registry)
      self.addCleanup(cluster.shutdown)

    _, pre_points = _collect(self.reader)
    self.assertEqual(
        _by_attr(pre_points, otel_registry.FT_FLEET_WORKERS_SPEC, "status"),
        {"registered": 1.0, "pending_weight_sync": 0.0, "active": 0.0},
    )
    self.assertEqual(
        pre_points[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 1.0)]
    )
    self.assertEqual(
        _by_attr(
            pre_points, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
        ),
        {"active_ratio": 0.0, "staging_slots": 0.0},
    )
    self.assertEqual(
        _by_attr(pre_points, otel_registry.FT_EVENTS_SPEC, "event"),
        {label: 0.0 for label, _ in otel_metrics.FT_EVENT_KEYS},
    )

    observed_during_run: dict[object, float] = {}

    def _run_program(engine, **kwargs):
      del kwargs
      self.assertIs(cluster.engine, engine)
      with mock.patch.object(
          engine,
          "fault_tolerance_metrics",
          return_value=_full_snapshot(
              **{"ft/rollout/evicted_release_skips_total": 5.0}
          ),
      ):
        _, post_points = _collect(self.reader)
        observed_during_run.update(
            _by_attr(post_points, otel_registry.FT_EVENTS_SPEC, "event")
        )

    program = mock.MagicMock(spec=rl_program.RLProgram)
    program.trainer_setup.return_value = None
    program.run.side_effect = _run_program
    cluster.run(program, bring_up=False)
    self.assertIsNotNone(cluster.engine)
    engine = cluster.engine
    self.addCleanup(lambda: asyncio.run(engine.close()))
    self.assertEqual(observed_during_run["evicted_release_skip"], 5.0)

    orchestrator._teardown_cluster(  # pylint: disable=protected-access
        cluster, stop_workers=stop_workers, abort=False
    )
    self.assertEmpty(_collect(self.reader)[1])

  def test_cluster_orchestrator_init_failure_does_not_register_emitter(self):
    registry = worker_registry.WorkerRegistry()
    with (
        mock.patch.object(
            otel_api, "get_meter_provider", return_value=self.provider
        ),
        mock.patch.object(
            orchestrator.trajectory_store_lib.TunixTrajectoryStore,
            "from_config",
            side_effect=RuntimeError("bad trajectory store config"),
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, "bad trajectory store config"):
        orchestrator.ClusterOrchestrator(registry=registry)

    self.assertEmpty(_collect(self.reader)[1])

  def test_noop_when_opentelemetry_is_unavailable(self):
    metrics_fn = mock.MagicMock(return_value=_full_snapshot())
    with mock.patch.object(otel_metrics, "otel_api", None):
      emitter = otel_metrics.FaultToleranceOtelMetrics(metrics_fn)
      emitter.close()
    metrics_fn.assert_not_called()


if __name__ == "__main__":
  absltest.main()
