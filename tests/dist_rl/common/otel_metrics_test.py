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

import gc
from unittest import mock
import weakref

from absl.testing import absltest
from opentelemetry import metrics as otel_api
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_export
from tunix.dist_rl.common import otel_metrics
from tunix.dist_rl.common import otel_registry
from tunix.dist_rl.testing import otel_testing


class _DummyEmitter:
  """Weak-referenceable dummy instance for registry tests."""

  def __init__(self, name: str, gauge_val: float, counter_val: float = 0.0):
    self.name = name
    self.gauge_val = gauge_val
    self.counter_val = counter_val

  def emit_gauge(
      self, observation_cls: type[otel_api.Observation]
  ) -> list[otel_api.Observation]:
    return [observation_cls(self.gauge_val, attributes={"emitter": self.name})]

  def emit_counter(
      self, observation_cls: type[otel_api.Observation]
  ) -> list[otel_api.Observation]:
    return [
        observation_cls(self.counter_val, attributes={"emitter": self.name})
    ]


_GAUGE_SPEC = otel_registry.InstrumentSpec(
    name="tunix.test.gauge",
    kind="gauge",
    role="fault_tolerance",
    unit="ms",
    description="Observable gauge latency.",
)
_COUNTER_SPEC = otel_registry.InstrumentSpec(
    name="tunix.test.counter",
    kind="counter",
    role="fault_tolerance",
    unit="By",
    description="Observable counter bytes.",
)
_HIST_SPEC = otel_registry.InstrumentSpec(
    name="tunix.test.hist",
    kind="histogram",
    role="fault_tolerance",
    unit="s",
    description="Test histogram.",
)


class ProviderObservableRegistryTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader_a = sdk_export.InMemoryMetricReader()
    self.provider_a = sdk_metrics.MeterProvider(metric_readers=[self.reader_a])
    self.reader_b = sdk_export.InMemoryMetricReader()
    self.provider_b = sdk_metrics.MeterProvider(metric_readers=[self.reader_b])
    self.addCleanup(self.provider_a.shutdown)
    self.addCleanup(self.provider_b.shutdown)

  def test_register_specs_deduplicates_forwards_metadata_and_discards(self):
    registry: otel_metrics.ProviderObservableRegistry[_DummyEmitter] = (
        otel_metrics.ProviderObservableRegistry()
    )
    inst_1 = _DummyEmitter("e1", gauge_val=3.5, counter_val=7.0)
    inst_2 = _DummyEmitter("e2", gauge_val=4.5, counter_val=9.0)
    inst_b = _DummyEmitter("eb", gauge_val=1.5, counter_val=2.0)
    unregistered_provider = sdk_metrics.MeterProvider()
    self.addCleanup(unregistered_provider.shutdown)

    specs = (
        (_GAUGE_SPEC, _DummyEmitter.emit_gauge),
        (_COUNTER_SPEC, _DummyEmitter.emit_counter),
    )
    meter_a = self.provider_a.get_meter("test.scope")
    meter_b = self.provider_b.get_meter("test.scope")
    registry.register_specs(self.provider_a, meter_a, inst_1, specs)
    registry.register_specs(self.provider_a, meter_a, inst_2, specs)
    registry.register_specs(self.provider_b, meter_b, inst_b, specs)

    kinds_a, points_a = otel_testing.collect_metric_kinds_and_points(
        self.reader_a
    )
    self.assertEqual(
        kinds_a,
        {"tunix.test.gauge": "gauge", "tunix.test.counter": "counter"},
    )
    self.assertEqual(
        otel_testing.points_by_attr(points_a, _GAUGE_SPEC, "emitter"),
        {"e1": 3.5, "e2": 4.5},
    )
    self.assertEqual(
        otel_testing.points_by_attr(points_a, _COUNTER_SPEC, "emitter"),
        {"e1": 7.0, "e2": 9.0},
    )
    metadata = {
        metric.name: (metric.unit, metric.description)
        for metric in otel_testing.iter_metrics(self.reader_a)
    }
    self.assertEqual(
        metadata,
        {
            "tunix.test.gauge": ("ms", "Observable gauge latency."),
            "tunix.test.counter": ("By", "Observable counter bytes."),
        },
    )

    _, points_b = otel_testing.collect_metric_kinds_and_points(self.reader_b)
    self.assertEqual(
        otel_testing.points_by_attr(points_b, _GAUGE_SPEC, "emitter"),
        {"eb": 1.5},
    )

    registry.discard(self.provider_a, inst_1)
    registry.discard(self.provider_a, inst_1)  # Idempotent.
    registry.discard(unregistered_provider, inst_2)
    registry.discard(None, inst_2)
    _, points_after_discard = otel_testing.collect_metric_kinds_and_points(
        self.reader_a
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            points_after_discard, _GAUGE_SPEC, "emitter"
        ),
        {"e2": 4.5},
    )

  def test_register_specs_rejects_histogram_and_ignores_missing_inputs(self):
    registry: otel_metrics.ProviderObservableRegistry[_DummyEmitter] = (
        otel_metrics.ProviderObservableRegistry()
    )
    inst = _DummyEmitter("e1", gauge_val=1.0)
    meter = self.provider_a.get_meter("test.scope")

    registry.register_specs(
        None, meter, inst, ((_GAUGE_SPEC, _DummyEmitter.emit_gauge),)
    )
    registry.register_specs(
        self.provider_a, None, inst, ((_GAUGE_SPEC, _DummyEmitter.emit_gauge),)
    )
    self.assertEmpty(
        otel_testing.collect_metric_kinds_and_points(self.reader_a)[1]
    )

    with self.assertRaisesRegex(ValueError, "gauge or counter"):
      registry.register_specs(
          self.provider_a,
          meter,
          inst,
          ((_HIST_SPEC, _DummyEmitter.emit_gauge),),
      )

  def test_garbage_collected_instances_drop_from_weakset(self):
    registry: otel_metrics.ProviderObservableRegistry[_DummyEmitter] = (
        otel_metrics.ProviderObservableRegistry()
    )
    inst = _DummyEmitter("ephemeral", gauge_val=2.0)
    registry.register_specs(
        self.provider_a,
        self.provider_a.get_meter("test.scope"),
        inst,
        ((_GAUGE_SPEC, _DummyEmitter.emit_gauge),),
    )
    _, points = otel_testing.collect_metric_kinds_and_points(self.reader_a)
    self.assertEqual(
        otel_testing.points_by_attr(points, _GAUGE_SPEC, "emitter"),
        {"ephemeral": 2.0},
    )
    del inst
    gc.collect()
    self.assertEmpty(
        otel_testing.collect_metric_kinds_and_points(self.reader_a)[1]
    )

  def test_garbage_collected_provider_is_not_pinned(self):
    registry: otel_metrics.ProviderObservableRegistry[_DummyEmitter] = (
        otel_metrics.ProviderObservableRegistry()
    )
    provider = sdk_metrics.MeterProvider()
    provider_ref = weakref.ref(provider)
    inst = _DummyEmitter("live", gauge_val=1.0)
    registry.register_specs(
        provider,
        provider.get_meter("test.scope"),
        inst,
        ((_GAUGE_SPEC, _DummyEmitter.emit_gauge),),
    )
    provider.shutdown()
    del provider
    gc.collect()
    self.assertIsNone(provider_ref())


class FaultToleranceOtelMetricsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_emitter_matches_registry_specs_one_to_one(self):
    emitter = otel_metrics.FaultToleranceOtelMetrics(
        otel_testing.full_ft_snapshot, meter_provider=self.provider
    )
    self.addCleanup(emitter.close)

    kinds, _ = otel_testing.collect_metric_kinds_and_points(self.reader)
    expected_specs = {
        spec.name: spec.kind
        for spec in otel_registry.specs_by_role()["fault_tolerance"]
    }
    self.assertEqual(kinds, expected_specs)

  def test_emits_all_series_and_stops_after_idempotent_close(self):
    snapshot = otel_testing.full_ft_snapshot(**{
        "ft/fleet/rollout_registered": 1.0,
        "ft/fleet/rollout_pending_weight_sync": 2.0,
        "ft/fleet/rollout_active": 3.0,
        "ft/fleet/rollout_active_ratio": 0.75,
        "ft/fleet/degraded_sec/active_ratio": 12.5,
        "ft/fleet/degraded_sec/staging_slots": 4.0,
        "ft/rollout/task_retries_total": 5.0,
        "ft/rollout/stale_responses_total": 6.0,
        "ft/evictions_total/weight_sync": 7.0,
        "ft/weight_sync/retries_total": 8.0,
        "ft/weight_sync/pending_excluded_total": 9.0,
    })
    emitter = otel_metrics.FaultToleranceOtelMetrics(
        lambda: snapshot, meter_provider=self.provider
    )
    self.addCleanup(emitter.close)

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        otel_testing.points_by_attr(
            points, otel_registry.FT_FLEET_WORKERS_SPEC, "status"
        ),
        {"registered": 1.0, "pending_weight_sync": 2.0, "active": 3.0},
    )
    self.assertEqual(
        points[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 0.75)]
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            points, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
        ),
        {"active_ratio": 12.5, "staging_slots": 4.0},
    )
    events = otel_testing.points_by_attr(
        points, otel_registry.FT_EVENTS_SPEC, "event"
    )
    self.assertEqual(events["task_retry"], 5.0)
    self.assertEqual(events["stale_response"], 6.0)
    self.assertEqual(events["weight_sync_eviction"], 7.0)
    self.assertEqual(events["weight_sync_retry"], 8.0)
    self.assertEqual(events["weight_sync_pending_excluded"], 9.0)

    emitter.close()
    emitter.close()  # Idempotent.
    self.assertEmpty(
        otel_testing.collect_metric_kinds_and_points(self.reader)[1]
    )

  def test_second_instance_on_same_provider_emits_after_first_closes(self):
    first = otel_metrics.FaultToleranceOtelMetrics(
        lambda: otel_testing.full_ft_snapshot(
            **{"ft/fleet/rollout_active_ratio": 0.5}
        ),
        meter_provider=self.provider,
    )
    first.close()

    second = otel_metrics.FaultToleranceOtelMetrics(
        lambda: otel_testing.full_ft_snapshot(
            **{"ft/fleet/rollout_active_ratio": 0.75}
        ),
        meter_provider=self.provider,
    )
    self.addCleanup(second.close)

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        points[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 0.75)]
    )

  def test_noop_when_opentelemetry_is_unavailable(self):
    metrics_fn = mock.MagicMock(return_value=otel_testing.full_ft_snapshot())
    with mock.patch.object(otel_metrics, "otel_api", None):
      emitter = otel_metrics.FaultToleranceOtelMetrics(metrics_fn)
      emitter.close()
    metrics_fn.assert_not_called()


class WeightSyncOtelMetricsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_emitter_matches_otel_registry_for_weight_sync_role(self):
    created: dict[str, str] = {}

    class _RecordingMeter:

      def create_counter(self, name, **_kwargs):
        created[name] = "counter"
        return mock.MagicMock()

      def create_histogram(self, name, **_kwargs):
        created[name] = "histogram"
        return mock.MagicMock()

    class _RecordingProvider(otel_api.MeterProvider):

      def get_meter(self, name, version=None, schema_url=None, attributes=None):
        del name, version, schema_url, attributes
        return _RecordingMeter()

    otel_metrics.WeightSyncOtelMetrics(
        mode="raiden",
        auto_h2d=True,
        meter_provider=_RecordingProvider(),
    )
    by_role = otel_registry.specs_by_role()
    self.assertEqual(
        created,
        {spec.name: spec.kind for spec in by_role["weight_sync"]},
    )

  def test_track_phase_and_record_bytes_use_clock_and_bounded_labels(self):
    ticks = iter([10.0, 10.25, 20.0, 22.5])
    emitter = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden",
        auto_h2d=False,
        meter_provider=self.provider,
        clock=lambda: next(ticks),
    )

    with emitter.track_phase("source_prepare"):
      pass
    with emitter.track_phase("transfer"):
      pass
    emitter.record_bytes(0)
    self.assertNotIn(
        otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name,
        otel_testing.collect_metrics(self.reader),
    )
    emitter.record_bytes(4096)

    collected = otel_testing.collect_metrics(self.reader)
    self.assertCountEqual(
        collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name],
        [
            (
                0.25,
                1,
                {
                    "mode": "raiden",
                    "auto_h2d": "false",
                    "phase": "source_prepare",
                },
            ),
            (
                2.5,
                1,
                {"mode": "raiden", "auto_h2d": "false", "phase": "transfer"},
            ),
        ],
    )
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [(4096, None, {"mode": "raiden", "auto_h2d": "false"})],
    )

  def test_track_phase_records_duration_when_body_raises(self):
    ticks = iter([5.0, 6.75])
    emitter = otel_metrics.WeightSyncOtelMetrics(
        mode="fs",
        auto_h2d=True,
        meter_provider=self.provider,
        clock=lambda: next(ticks),
    )

    with self.assertRaisesRegex(RuntimeError, "boom"):
      with emitter.track_phase("pre"):
        raise RuntimeError("boom")

    collected = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name],
        [(1.75, 1, {"mode": "fs", "auto_h2d": "true", "phase": "pre"})],
    )

  def test_falls_back_to_global_provider_when_none_is_injected(self):
    with mock.patch.object(
        otel_api,
        "get_meter_provider",
        autospec=True,
        return_value=self.provider,
    ):
      emitter = otel_metrics.WeightSyncOtelMetrics(mode="basic", auto_h2d=False)
    emitter.record_bytes(128)

    collected = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [(128, None, {"mode": "basic", "auto_h2d": "false"})],
    )

  def test_records_nothing_when_opentelemetry_is_not_installed(self):
    with mock.patch.object(otel_metrics, "otel_api", None):
      emitter = otel_metrics.WeightSyncOtelMetrics(
          mode="raiden", auto_h2d=True, meter_provider=self.provider
      )
    with self.assertNoLogs(level="WARNING"):
      with emitter.track_phase("total"):
        pass
      emitter.record_bytes(1024)
    self.assertEmpty(otel_testing.collect_metrics(self.reader))

  def test_rejects_invalid_constructor_and_recording_arguments(self):
    for bad_mode in ("  ", " raiden ", "dynamic_handler_1", "custom", 123):
      with self.subTest(bad_mode=bad_mode):
        with self.assertRaisesRegex(ValueError, "Invalid weight sync mode"):
          otel_metrics.WeightSyncOtelMetrics(
              mode=bad_mode,  # pyrefly: ignore[bad-argument-type]
              auto_h2d=True,
              meter_provider=self.provider,
          )
    with self.assertRaisesRegex(TypeError, "auto_h2d must be a bool"):
      otel_metrics.WeightSyncOtelMetrics(
          mode="raiden",
          auto_h2d=1,  # pyrefly: ignore[bad-argument-type]
          meter_provider=self.provider,
      )

    emitter = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden", auto_h2d=True, meter_provider=self.provider
    )
    with self.assertRaisesRegex(ValueError, "Invalid weight sync phase"):
      with emitter.track_phase("bogus"):  # pyrefly: ignore[bad-argument-type]
        pass
    with self.assertRaisesRegex(TypeError, "non-negative int"):
      emitter.record_bytes(True)
    with self.assertRaisesRegex(ValueError, "non-negative"):
      emitter.record_bytes(-1)

  def test_track_phase_isolates_clock_and_record_failures(self):
    def _broken_clock():
      raise RuntimeError("clock broken")

    emitter = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden",
        auto_h2d=True,
        meter_provider=self.provider,
        clock=_broken_clock,
    )
    ran = False
    with self.assertLogs(level="WARNING") as logs:
      with emitter.track_phase("pre"):
        ran = True
    self.assertTrue(ran)
    self.assertTrue(any("Failed to read clock" in m for m in logs.output))

    normal_emitter = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden",
        auto_h2d=True,
        meter_provider=self.provider,
    )
    with mock.patch.object(
        normal_emitter._phase_sec,  # pylint: disable=protected-access
        "record",
        autospec=True,
        side_effect=RuntimeError("exporter crashed"),
    ):
      with self.assertLogs(level="WARNING") as ok_logs:
        with normal_emitter.track_phase("post"):
          pass
      self.assertTrue(
          any(
              "Failed to record weight-sync OTel phase" in m
              for m in ok_logs.output
          )
      )

      # Recording failure in finally must never mask TimeoutError from body.
      with self.assertLogs(level="WARNING") as err_logs:
        with self.assertRaisesRegex(TimeoutError, "transfer timed out"):
          with normal_emitter.track_phase("transfer"):
            raise TimeoutError("transfer timed out")
      self.assertTrue(
          any(
              "Failed to record weight-sync OTel phase" in m
              for m in err_logs.output
          )
      )

    with mock.patch.object(
        normal_emitter._bytes_total,  # pylint: disable=protected-access
        "add",
        autospec=True,
        side_effect=RuntimeError("bytes exporter crashed"),
    ):
      with self.assertLogs(level="WARNING") as bytes_logs:
        normal_emitter.record_bytes(256)
      self.assertTrue(
          any(
              "Failed to record weight-sync OTel bytes" in m
              for m in bytes_logs.output
          )
      )
    normal_emitter.record_bytes(512)
    collected = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [(512, None, {"mode": "raiden", "auto_h2d": "true"})],
    )


if __name__ == "__main__":
  absltest.main()
