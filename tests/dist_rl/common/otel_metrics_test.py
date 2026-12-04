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


class ProviderObservableRegistryTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.provider_a = sdk_metrics.MeterProvider()
    self.provider_b = sdk_metrics.MeterProvider()
    self.addCleanup(self.provider_a.shutdown)
    self.addCleanup(self.provider_b.shutdown)

  def test_register_returns_weakset_only_once_per_provider(self):
    registry: otel_metrics.ProviderObservableRegistry[_DummyEmitter] = (
        otel_metrics.ProviderObservableRegistry()
    )
    inst_1 = _DummyEmitter()
    inst_2 = _DummyEmitter()
    inst_b = _DummyEmitter()
    unregistered_provider = sdk_metrics.MeterProvider()
    self.addCleanup(unregistered_provider.shutdown)

    set_a = registry.register(self.provider_a, inst_1)
    self.assertIsNotNone(set_a)
    assert set_a is not None
    self.assertIsNone(registry.register(self.provider_a, inst_2))
    self.assertCountEqual(registry.snapshot(set_a), [inst_1, inst_2])

    set_b = registry.register(self.provider_b, inst_b)
    self.assertIsNotNone(set_b)
    assert set_b is not None
    self.assertEqual(registry.snapshot(set_b), [inst_b])

    registry.discard(self.provider_a, inst_1)
    registry.discard(self.provider_a, inst_1)  # Idempotent.
    registry.discard(unregistered_provider, inst_2)
    registry.discard(None, inst_2)
    self.assertEqual(registry.snapshot(set_a), [inst_2])

  def test_garbage_collected_instances_drop_from_weakset(self):
    registry: otel_metrics.ProviderObservableRegistry[_DummyEmitter] = (
        otel_metrics.ProviderObservableRegistry()
    )
    inst = _DummyEmitter()
    live_set = registry.register(self.provider_a, inst)
    assert live_set is not None
    self.assertEqual(registry.snapshot(live_set), [inst])
    del inst
    gc.collect()
    self.assertEmpty(registry.snapshot(live_set))

  def test_garbage_collected_provider_is_not_pinned(self):
    registry: otel_metrics.ProviderObservableRegistry[_DummyEmitter] = (
        otel_metrics.ProviderObservableRegistry()
    )
    provider = sdk_metrics.MeterProvider()
    provider_ref = weakref.ref(provider)
    inst = _DummyEmitter()
    live_set = registry.register(provider, inst)
    self.assertIsNotNone(live_set)
    del live_set
    provider.shutdown()
    del provider
    gc.collect()
    self.assertIsNone(provider_ref())


class CreateObservableTest(absltest.TestCase):

  def test_creates_gauge_and_counter_and_rejects_histogram(self):
    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    meter = provider.get_meter("test.scope")

    gauge_spec = otel_registry.InstrumentSpec(
        name="tunix.test.gauge",
        kind="gauge",
        role="fault_tolerance",
        unit="ms",
        description="Observable gauge latency.",
    )
    counter_spec = otel_registry.InstrumentSpec(
        name="tunix.test.counter",
        kind="counter",
        role="fault_tolerance",
        unit="By",
        description="Observable counter bytes.",
    )
    hist_spec = otel_registry.InstrumentSpec(
        name="tunix.test.hist",
        kind="histogram",
        role="fault_tolerance",
        unit="s",
        description="Test histogram.",
    )

    otel_metrics.create_observable(
        meter,
        gauge_spec,
        lambda _opts: [otel_api.Observation(3.5)],
    )
    otel_metrics.create_observable(
        meter,
        counter_spec,
        lambda _opts: [otel_api.Observation(7.0)],
    )
    with self.assertRaisesRegex(ValueError, "gauge or counter"):
      otel_metrics.create_observable(meter, hist_spec, lambda _opts: [])

    kinds, points = otel_testing.collect_metric_kinds_and_points(reader)
    self.assertEqual(
        kinds,
        {"tunix.test.gauge": "gauge", "tunix.test.counter": "counter"},
    )
    self.assertEqual(points["tunix.test.gauge"], [({}, 3.5)])
    self.assertEqual(points["tunix.test.counter"], [({}, 7.0)])

    metadata = {
        metric.name: (metric.unit, metric.description)
        for metric in otel_testing.iter_metrics(reader)
    }
    self.assertEqual(
        metadata,
        {
            "tunix.test.gauge": ("ms", "Observable gauge latency."),
            "tunix.test.counter": ("By", "Observable counter bytes."),
        },
    )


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
    for bad_mode in ("  ", " raiden ", "dynamic_handler_1", 123):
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
    with self.assertRaisesRegex(ValueError, "num_bytes must be in"):
      emitter.record_bytes(-1)
    with self.assertRaisesRegex(ValueError, "num_bytes must be in"):
      emitter.record_bytes(otel_metrics.MAX_OTEL_INT64 + 1)

    emitter.record_bytes(otel_metrics.MAX_OTEL_INT64)
    collected = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [(
            otel_metrics.MAX_OTEL_INT64,
            None,
            {"mode": "raiden", "auto_h2d": "true"},
        )],
    )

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
        normal_emitter.record_bytes(otel_metrics.MAX_OTEL_INT64)
      self.assertTrue(
          any(
              "Failed to record weight-sync OTel bytes" in m
              for m in bytes_logs.output
          )
      )
    # A failed add() must not consume the cumulative int64 budget.
    normal_emitter.record_bytes(512)
    collected = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [(512, None, {"mode": "raiden", "auto_h2d": "true"})],
    )

  def test_record_bytes_skips_cumulative_int64_overflow(self):
    first = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden", auto_h2d=True, meter_provider=self.provider
    )
    second_same_series = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden", auto_h2d=True, meter_provider=self.provider
    )
    other_series = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden", auto_h2d=False, meter_provider=self.provider
    )

    half = 1 << 62
    first.record_bytes(half)
    with self.assertLogs(level="WARNING") as same_inst_logs:
      first.record_bytes(half)
    self.assertTrue(
        any(
            "Skipping weight-sync OTel bytes" in m
            for m in same_inst_logs.output
        )
    )

    with self.assertLogs(level="WARNING") as shared_provider_logs:
      second_same_series.record_bytes(half)
    self.assertTrue(
        any(
            "Skipping weight-sync OTel bytes" in m
            for m in shared_provider_logs.output
        )
    )

    # Exact MAX_OTEL_INT64 boundary succeeds, then +1 skips.
    first.record_bytes(otel_metrics.MAX_OTEL_INT64 - half)
    with self.assertLogs(level="WARNING") as boundary_logs:
      first.record_bytes(1)
    self.assertTrue(
        any(
            "Skipping weight-sync OTel bytes" in m for m in boundary_logs.output
        )
    )

    # Distinct series on the same provider keep independent int64 budgets.
    other_series.record_bytes(1024)

    collected = otel_testing.collect_metrics(self.reader)
    self.assertCountEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [
            (
                otel_metrics.MAX_OTEL_INT64,
                None,
                {"mode": "raiden", "auto_h2d": "true"},
            ),
            (1024, None, {"mode": "raiden", "auto_h2d": "false"}),
        ],
    )


if __name__ == "__main__":
  absltest.main()
