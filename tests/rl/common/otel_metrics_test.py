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
from typing import Any, cast
from unittest import mock
import weakref

from absl.testing import absltest
from opentelemetry import metrics as otel_api
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_export
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry
from tunix.tests.rl import otel_testing
from tunix.trajectory import telemetry as trajectory_telemetry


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
        "ft/fleet/degraded_sec/min_workers": 7.5,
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
        {"active_ratio": 12.5, "min_workers": 7.5, "staging_slots": 4.0},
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
      emitter.record_breakdown(round_mode="full", subphases_sec={"d2h": 0.25})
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
    with self.assertRaisesRegex(ValueError, "Invalid weight sync round_mode"):
      emitter.record_breakdown(
          round_mode="bogus",  # pyrefly: ignore[bad-argument-type]
          subphases_sec={"d2h": 0.1},
      )
    with self.assertRaisesRegex(
        ValueError, "Invalid weight sync breakdown subphase"
    ):
      emitter.record_breakdown(
          round_mode="full",
          subphases_sec={"bogus": 0.1},  # pyrefly: ignore[bad-assignment]
      )
    with self.assertRaisesRegex(TypeError, "non-negative finite"):
      emitter.record_breakdown(
          round_mode="delta",
          subphases_sec={"d2h": True},  # pyrefly: ignore[bad-argument-type]
      )
    for bad_dur in (-0.1, float("nan"), float("inf"), 10**400):
      with self.assertRaisesRegex(ValueError, "non-negative finite"):
        emitter.record_breakdown(
            round_mode="delta", subphases_sec={"d2h": bad_dur}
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

  def test_record_breakdown_labels_empty_and_exporter_isolation(self):
    emitter = otel_metrics.WeightSyncOtelMetrics(
        mode="raiden",
        auto_h2d=False,
        meter_provider=self.provider,
    )
    emitter.record_breakdown(round_mode="full", subphases_sec={})
    self.assertNotIn(
        otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC.name,
        otel_testing.collect_metrics(self.reader),
    )

    emitter.record_breakdown(
        round_mode="delta",
        subphases_sec={"d2h": 0.25, "delta_apply": 0.05, "h2d_tail": -0.0},
    )
    collected = otel_testing.collect_metrics(self.reader)
    self.assertCountEqual(
        collected[otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC.name],
        [
            (
                0.25,
                1,
                {
                    "mode": "raiden",
                    "auto_h2d": "false",
                    "round_mode": "delta",
                    "subphase": "d2h",
                },
            ),
            (
                0.05,
                1,
                {
                    "mode": "raiden",
                    "auto_h2d": "false",
                    "round_mode": "delta",
                    "subphase": "delta_apply",
                },
            ),
            (
                0.0,
                1,
                {
                    "mode": "raiden",
                    "auto_h2d": "false",
                    "round_mode": "delta",
                    "subphase": "h2d_tail",
                },
            ),
        ],
    )

    with mock.patch.object(
        emitter._breakdown_sec,  # pylint: disable=protected-access
        "record",
        autospec=True,
        side_effect=RuntimeError("breakdown exporter crashed"),
    ):
      with self.assertLogs(level="WARNING") as logs:
        emitter.record_breakdown(round_mode="full", subphases_sec={"d2h": 0.5})
      self.assertTrue(
          any(
              "Failed to record weight-sync OTel breakdown" in m
              for m in logs.output
          )
      )


def _queue_depths(
    *, raw_partial: int = 0, raw_ready: int = 0, scored: int = 0
) -> dict[otel_registry.OrchestratorQueue, int]:
  return {
      "raw_partial": raw_partial,
      "raw_ready": raw_ready,
      "scored": scored,
  }


class OrchestratorOtelMetricsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_emitter_matches_registry_specs_one_to_one(self):
    emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        queue_depths_fn=lambda: _queue_depths(scored=1),
        step_fn=lambda: 1,
        meter_provider=self.provider,
    )
    self.addCleanup(emitter.close)
    self.assertEqual(otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE, "mode")
    self.assertTrue(emitter.enabled)
    emitter.record_phase_time("packing", 0.1)
    emitter.record_step_duration(12.5)

    orchestrator_specs = otel_registry.specs_by_role()["orchestrator"]
    kinds, _ = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        kinds, {spec.name: spec.kind for spec in orchestrator_specs}
    )
    metadata = {
        metric.name: (metric.unit, metric.description)
        for metric in otel_testing.iter_metrics(self.reader)
    }
    self.assertEqual(
        metadata,
        {
            spec.name: (spec.unit, spec.description)
            for spec in orchestrator_specs
        },
    )

  def test_observable_instruments_report_live_state_until_closed(self):
    step_box = [0]
    emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        queue_depths_fn=lambda: {
            "raw_partial": 1,
            "raw_ready": 2,
            "scored": 3,
        },
        step_fn=lambda: step_box[0],
        meter_provider=self.provider,
    )
    self.addCleanup(emitter.close)

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        otel_testing.points_by_attr(
            points, otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC, "queue"
        ),
        {
            "raw_partial": 1.0,
            "raw_ready": 2.0,
            "scored": 3.0,
        },
    )
    self.assertEqual(
        points[otel_registry.ORCHESTRATOR_STEP_SPEC.name],
        [({otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "train"}, 0.0)],
    )

    step_box[0] = 3
    _, updated = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        updated[otel_registry.ORCHESTRATOR_STEP_SPEC.name],
        [({otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "train"}, 3.0)],
    )

    emitter.close()
    emitter.close()  # Idempotent.
    _, after_close = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertNotIn(
        otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC.name, after_close
    )
    self.assertNotIn(otel_registry.ORCHESTRATOR_STEP_SPEC.name, after_close)

  def test_second_instance_on_same_provider_emits_after_first_closes(self):
    first = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        queue_depths_fn=lambda: _queue_depths(scored=1),
        step_fn=lambda: 1,
        meter_provider=self.provider,
    )
    first.close()

    second = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        queue_depths_fn=lambda: _queue_depths(scored=7),
        step_fn=lambda: 4,
        meter_provider=self.provider,
    )
    self.addCleanup(second.close)

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        otel_testing.points_by_attr(
            points, otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC, "queue"
        ),
        {"raw_partial": 0.0, "raw_ready": 0.0, "scored": 7.0},
    )
    self.assertEqual(
        points[otel_registry.ORCHESTRATOR_STEP_SPEC.name],
        [({otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "train"}, 4.0)],
    )

  def test_concurrent_open_instances_emit_per_mode_observables(self):
    train_emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        queue_depths_fn=lambda: _queue_depths(scored=2),
        step_fn=lambda: 2,
        meter_provider=self.provider,
    )
    self.addCleanup(train_emitter.close)
    eval_emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="eval",
        queue_depths_fn=lambda: _queue_depths(scored=5),
        step_fn=lambda: 5,
        meter_provider=self.provider,
    )
    self.addCleanup(eval_emitter.close)

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    queues = {
        (a[otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE], a["queue"]): v
        for a, v in points[otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC.name]
    }
    self.assertEqual(
        queues,
        {
            ("train", "raw_partial"): 0.0,
            ("train", "raw_ready"): 0.0,
            ("train", "scored"): 2.0,
            ("eval", "raw_partial"): 0.0,
            ("eval", "raw_ready"): 0.0,
            ("eval", "scored"): 5.0,
        },
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            points,
            otel_registry.ORCHESTRATOR_STEP_SPEC,
            otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE,
        ),
        {"train": 2.0, "eval": 5.0},
    )

  def test_streaming_phase_times_and_step_duration(self):
    emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        step_fn=lambda: 0,
        queue_depths_fn=_queue_depths,
        meter_provider=self.provider,
    )
    self.addCleanup(emitter.close)

    emitter.record_phase_time("packing", 0.05)
    emitter.record_phase_time("packing", 0.15)
    emitter.record_phase_time("critique", 0.4)
    emitter.record_phase_time("policy_training", 1.2)
    emitter.record_phase_time("packing", 0.0)  # Ignored.
    emitter.record_phase_time("packing", float("inf"))  # Ignored.
    # Unrecorded phase verifies zero/non-finite inputs emit no phantom series.
    emitter.record_phase_time("checkpoint", 0.0)
    emitter.record_phase_time("checkpoint", -0.5)
    emitter.record_phase_time("checkpoint", float("inf"))
    emitter.record_phase_time("checkpoint", float("nan"))
    emitter.record_step_duration(18.25)
    emitter.record_step_duration(float("nan"))  # Ignored.

    hists = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        hists[otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name],
        [(18.25, 1, {otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "train"})],
    )
    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    phase_times = otel_testing.points_by_attr(
        points, otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC, "phase"
    )
    self.assertAlmostEqual(phase_times["packing"], 0.2)
    self.assertAlmostEqual(phase_times["critique"], 0.4)
    self.assertAlmostEqual(phase_times["policy_training"], 1.2)
    self.assertNotIn("checkpoint", phase_times)

  def test_enabled_tracks_noop_proxy_and_sdk_meter_providers(self):
    noop_emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        step_fn=lambda: 0,
        queue_depths_fn=_queue_depths,
        meter_provider=otel_api.NoOpMeterProvider(),
    )
    self.addCleanup(noop_emitter.close)
    self.assertFalse(noop_emitter.enabled)

    proxy_provider = otel_api._internal._ProxyMeterProvider()  # pylint: disable=protected-access
    proxy_emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        step_fn=lambda: 0,
        queue_depths_fn=_queue_depths,
        meter_provider=proxy_provider,
    )
    self.addCleanup(proxy_emitter.close)
    self.assertFalse(proxy_emitter.enabled)
    proxy_provider.on_set_meter_provider(self.provider)
    self.assertTrue(proxy_emitter.enabled)

    noop_proxy_provider = otel_api._internal._ProxyMeterProvider()  # pylint: disable=protected-access
    noop_proxy_emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        step_fn=lambda: 0,
        queue_depths_fn=_queue_depths,
        meter_provider=noop_proxy_provider,
    )
    self.addCleanup(noop_proxy_emitter.close)
    noop_proxy_provider.on_set_meter_provider(otel_api.NoOpMeterProvider())
    self.assertFalse(noop_proxy_emitter.enabled)

    sdk_emitter = otel_metrics.OrchestratorOtelMetrics(
        mode="train",
        step_fn=lambda: 0,
        queue_depths_fn=_queue_depths,
        meter_provider=self.provider,
    )
    self.addCleanup(sdk_emitter.close)
    self.assertTrue(sdk_emitter.enabled)

  def test_noop_when_opentelemetry_unavailable_and_boundary_validation(self):
    for bad_mode in ("  ", " train ", "test", 123):
      with self.subTest(bad_mode=bad_mode):
        with self.assertRaisesRegex(ValueError, "Invalid orchestrator mode"):
          otel_metrics.OrchestratorOtelMetrics(
              mode=cast(Any, bad_mode),
              step_fn=lambda: 0,
              queue_depths_fn=_queue_depths,
              meter_provider=self.provider,
          )
    for bad_depths in (
        {"scored": 1},
        {"raw_partial": 0, "raw_ready": 0, "scored": 0, "bogus": 1},
    ):
      with self.subTest(bad_depths=bad_depths):
        bad_emitter = otel_metrics.OrchestratorOtelMetrics(
            mode="train",
            step_fn=lambda: 0,
            queue_depths_fn=lambda d=bad_depths: cast(Any, d),
            meter_provider=self.provider,
        )
        self.addCleanup(bad_emitter.close)
        with self.assertRaisesRegex(
            ValueError, "Expected orchestrator queue keys"
        ):
          list(bad_emitter._emit_queue_groups(otel_api.Observation))
        _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
        self.assertNotIn(
            otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC.name, points
        )
        bad_emitter.close()
    with mock.patch.object(otel_metrics, "otel_api", None):
      noop = otel_metrics.OrchestratorOtelMetrics(
          mode="train", step_fn=lambda: 0, queue_depths_fn=_queue_depths
      )
      self.assertFalse(noop.enabled)
      noop.record_phase_time("packing", 0.1)
      noop.record_step_duration(1.0)
      noop.close()
      with self.assertRaisesRegex(ValueError, "Unknown orchestrator phase"):
        noop.record_phase_time(cast(Any, "bogus_phase"), 0.1)


class TrajectoryStoreOtelMetricsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_emitter_matches_registry_specs_one_to_one(self):
    emitter = otel_metrics.TrajectoryStoreOtelMetrics(
        "file", lambda: 3, meter_provider=self.provider
    )
    self.addCleanup(emitter.close)
    with emitter.track_caller_stall("enqueue"):
      pass
    with emitter.track_write():
      pass
    emitter.record_tasks_written(2)
    emitter.record_bytes_written("step", 512)

    kinds, _ = otel_testing.collect_metric_kinds_and_points(self.reader)
    collected = otel_testing.collect_metrics(self.reader)
    traj_specs = otel_registry.specs_by_role()["traj_store"]
    expected_specs = {spec.name: spec.kind for spec in traj_specs}
    self.assertEqual(kinds, expected_specs)
    # `tunix_role` is promoted from process Resource attributes by the OTel
    # collector (`otel-collector.yaml`), not stamped per-point in-process.
    collector_promoted = frozenset({"tunix_role"})
    for spec in traj_specs:
      self.assertNotEmpty(collected[spec.name])
      for _, _, attrs in collected[spec.name]:
        self.assertEqual(
            set(attrs.keys()), set(spec.group_by) - collector_promoted
        )

  def test_aggregates_queue_depth_per_backend_and_records_all_counters(self):
    file_a = otel_metrics.TrajectoryStoreOtelMetrics(
        "file", lambda: 4, meter_provider=self.provider
    )
    file_b = otel_metrics.TrajectoryStoreOtelMetrics(
        "file", lambda: 6, meter_provider=self.provider
    )
    sql_a = otel_metrics.TrajectoryStoreOtelMetrics(
        "sql", lambda: 2, meter_provider=self.provider
    )
    self.addCleanup(file_a.close)
    self.addCleanup(file_b.close)
    self.addCleanup(sql_a.close)

    with file_a.track_caller_stall("read"):
      pass
    with file_a.track_write():
      pass
    file_a.record_lost_tasks("queue_full", 2)
    file_a.record_lost_tasks("write_error", 0)  # Zero increment is a no-op.
    file_a.record_tasks_written(5)
    file_a.record_bytes_written("step", 1024)
    file_a.record_bytes_written("metadata", 128)
    sql_a.record_bytes_written("metrics", 64)

    collected = otel_testing.collect_metrics(self.reader)
    queue_by_backend = {
        attrs["backend"]: val
        for val, _, attrs in collected[
            otel_registry.TRAJ_STORE_QUEUE_DEPTH_SPEC.name
        ]
    }
    self.assertEqual(queue_by_backend, {"file": 10, "sql": 2})

    lost_by_key = {
        (attrs["backend"], attrs["reason"]): val
        for val, _, attrs in collected[
            otel_registry.TRAJ_STORE_LOST_TASKS_TOTAL_SPEC.name
        ]
    }
    self.assertEqual(lost_by_key[("file", "queue_full")], 2)
    self.assertEqual(lost_by_key[("file", "write_error")], 0)
    self.assertEqual(lost_by_key[("file", "close_timeout")], 0)
    self.assertEqual(lost_by_key[("sql", "queue_full")], 0)

    written_by_backend = {
        attrs["backend"]: val
        for val, _, attrs in collected[
            otel_registry.TRAJ_STORE_TASKS_WRITTEN_TOTAL_SPEC.name
        ]
    }
    self.assertEqual(written_by_backend, {"file": 5, "sql": 0})

    bytes_by_key = {
        (attrs["backend"], attrs["record_type"]): val
        for val, _, attrs in collected[
            otel_registry.TRAJ_STORE_BYTES_WRITTEN_TOTAL_SPEC.name
        ]
    }
    self.assertEqual(
        bytes_by_key,
        {
            ("file", "step"): 1024,
            ("file", "metadata"): 128,
            ("sql", "metrics"): 64,
        },
    )

    caller_counts = {
        (attrs["backend"], attrs["op"]): count
        for _, count, attrs in collected[
            otel_registry.TRAJ_STORE_CALLER_STALL_SEC_SPEC.name
        ]
    }
    self.assertEqual(caller_counts, {("file", "read"): 1})

    file_a.close()
    collected_after_close = otel_testing.collect_metrics(self.reader)
    queue_after_close = {
        attrs["backend"]: val
        for val, _, attrs in collected_after_close[
            otel_registry.TRAJ_STORE_QUEUE_DEPTH_SPEC.name
        ]
    }
    self.assertEqual(queue_after_close, {"file": 6, "sql": 2})

  def test_noop_when_opentelemetry_is_unavailable(self):
    depth_fn = mock.MagicMock(return_value=5)
    with mock.patch.object(otel_metrics, "otel_api", None):
      emitter = otel_metrics.TrajectoryStoreOtelMetrics("file", depth_fn)
      with emitter.track_caller_stall("enqueue"):
        pass
      with emitter.track_write():
        pass
      emitter.record_lost_tasks("queue_full")
      emitter.record_bytes_written("step", 10)
      emitter.close()
    depth_fn.assert_not_called()

  def test_noop_for_default_proxy_and_noop_meter_providers(self):
    depth_fn = mock.MagicMock(return_value=5)
    self.assertEqual(
        type(otel_api.get_meter_provider()).__name__, "_ProxyMeterProvider"
    )
    for meter_provider in (None, otel_api.NoOpMeterProvider()):
      emitter = otel_metrics.TrajectoryStoreOtelMetrics(
          "sql", depth_fn, meter_provider=meter_provider
      )
      with emitter.track_caller_stall("enqueue"):
        pass
      with emitter.track_write():
        pass
      emitter.close()
    depth_fn.assert_not_called()

  def test_register_trajectory_store_telemetry_wires_factory(self):
    self.addCleanup(trajectory_telemetry.set_telemetry_factory, None)
    otel_metrics.register_trajectory_store_telemetry(
        meter_provider=self.provider
    )
    emitter = trajectory_telemetry.create_telemetry("file", lambda: 7)
    self.addCleanup(emitter.close)
    with emitter.track_caller_stall("enqueue"):
      pass
    self.assertIs(
        trajectory_telemetry.create_telemetry("unknown", lambda: 1),
        trajectory_telemetry.NOOP_TELEMETRY,
    )
    collected = otel_testing.collect_metrics(self.reader)
    queue_by_backend = {
        attrs["backend"]: val
        for val, _, attrs in collected[
            otel_registry.TRAJ_STORE_QUEUE_DEPTH_SPEC.name
        ]
    }
    self.assertEqual(queue_by_backend, {"file": 7})

  def test_rejects_unknown_or_none_backend(self):
    for bad_backend in (None, "unknown", ""):
      with self.subTest(bad_backend=bad_backend):
        with self.assertRaisesRegex(ValueError, "Unknown traj_store backend"):
          otel_metrics.TrajectoryStoreOtelMetrics(
              cast(Any, bad_backend), lambda: 0, meter_provider=self.provider
          )


def _by_role_status(
    points: dict[str, list[tuple[dict[str, object], float]]],
) -> dict[tuple[object, object], float]:
  return {
      (a["role"], a["status"]): v
      for a, v in points[otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name]
  }


class ClusterOtelMetricsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_cluster_spec_and_section_title_contract(self):
    spec = otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC
    self.assertEqual(spec.name, "tunix.cluster.allocated_chips")
    self.assertEqual(spec.kind, "gauge")
    self.assertEqual(spec.role, "cluster")
    self.assertEqual(spec.unit, "{chip}")
    self.assertEqual(spec.y_label, "chips")
    self.assertEqual(spec.group_by, ("role", "status"))
    self.assertEqual(spec.plot_type, "LINE")
    self.assertEqual(
        spec.effective_aggregations, (("ALIGN_MEAN", "REDUCE_MEAN"),)
    )
    self.assertEqual(otel_registry.ROLE_TITLES["cluster"], "Cluster Capacity")

  def test_emitted_cluster_metrics_have_one_to_one_registry_parity(self):
    observer = otel_metrics.ClusterOtelMetrics(
        lambda: [(("actor",), "active", 8)],
        meter_provider=self.provider,
    )
    self.addCleanup(observer.close)

    kinds, _ = otel_testing.collect_metric_kinds_and_points(self.reader)
    expected_specs = {
        spec.name: spec.kind
        for spec in otel_registry.specs_by_role()["cluster"]
    }
    self.assertEqual(kinds, expected_specs)

  def test_aggregates_roles_deduplicates_fused_workers_and_zeros_on_evict(self):
    workers: list[otel_metrics.WorkerChipReading] = [
        (("actor", "inference", "weight_sync"), "active", 8),
        (("weight_sync",), "active", 4),
        (("rollout",), "active", 4),
        (("rollout",), "pending_weight_sync", 4),
        (("rollout",), "registered", 4),
        (("rollout",), "active", None),
    ]
    observer = otel_metrics.ClusterOtelMetrics(
        lambda: list(workers), meter_provider=self.provider
    )
    self.addCleanup(observer.close)

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        _by_role_status(points),
        {
            ("trainer", "active"): 8.0,
            ("trainer", "pending_weight_sync"): 0.0,
            ("reference", "active"): 8.0,
            ("reference", "pending_weight_sync"): 0.0,
            ("rollout", "active"): 4.0,
            ("rollout", "pending_weight_sync"): 4.0,
            ("all", "active"): 12.0,
            ("all", "pending_weight_sync"): 4.0,
        },
    )

    # Evict every tracked rollout worker so zero-retention for observed roles
    # is exercised when no rollout workers remain in any tracked status.
    workers = [(("actor", "inference", "weight_sync"), "active", 8)]
    _, points_after_evict = otel_testing.collect_metric_kinds_and_points(
        self.reader
    )
    self.assertEqual(
        _by_role_status(points_after_evict),
        {
            ("trainer", "active"): 8.0,
            ("trainer", "pending_weight_sync"): 0.0,
            ("reference", "active"): 8.0,
            ("reference", "pending_weight_sync"): 0.0,
            ("rollout", "active"): 0.0,
            ("rollout", "pending_weight_sync"): 0.0,
            ("all", "active"): 8.0,
            ("all", "pending_weight_sync"): 0.0,
        },
    )

    observer.close()
    observer.close()  # Idempotent.
    self.assertNotIn(
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name,
        otel_testing.collect_metric_kinds_and_points(self.reader)[1],
    )

  def test_shared_provider_replaces_closed_observer_with_next_cluster(self):
    observer_a = otel_metrics.ClusterOtelMetrics(
        lambda: [(("rollout",), "active", 4)], meter_provider=self.provider
    )
    observer_a.close()

    observer_b = otel_metrics.ClusterOtelMetrics(
        lambda: [(("rollout",), "active", 8)], meter_provider=self.provider
    )
    self.addCleanup(observer_b.close)

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(_by_role_status(points)[("all", "active")], 8.0)

  def test_cluster_noop_when_opentelemetry_is_unavailable(self):
    worker_chips_fn = mock.MagicMock(return_value=[(("rollout",), "active", 8)])
    with mock.patch.object(otel_metrics, "otel_api", None):
      emitter = otel_metrics.ClusterOtelMetrics(worker_chips_fn)
      emitter.close()
    worker_chips_fn.assert_not_called()


class ClusterChipTrackerTest(absltest.TestCase):

  def test_integrates_mid_step_surge_and_computes_step_metrics(self):
    now = [100.0]
    workers: list[otel_metrics.WorkerChipReading] = [
        (("actor",), "active", 8),
        (("rollout",), "active", 16),
        (("rollout",), "pending_weight_sync", 48),
    ]
    tracker = otel_metrics.ClusterChipTracker(
        lambda: list(workers), clock=lambda: now[0]
    )

    start_snap = tracker.snapshot()
    # 90s at 16 active rollout chips, then promote +48 -> 64 for 10s.
    now[0] = 190.0
    workers = [
        (("actor",), "active", 8),
        (("rollout",), "active", 16),
        (("rollout",), "active", 48),
    ]
    tracker.on_change()
    now[0] = 200.0
    metrics = tracker.step_metrics(start_snapshot=start_snap)

    self.assertEqual(metrics["cluster/chips/active_total"], 72.0)
    self.assertEqual(metrics["cluster/chips/active/trainer"], 8.0)
    self.assertEqual(metrics["cluster/chips/active/rollout"], 64.0)
    self.assertEqual(metrics["cluster/chips/pending_weight_sync/rollout"], 0.0)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg/trainer"], 8.0)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg/rollout"], 20.8)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg_total"], 28.8)
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours/trainer"], 800.0 / 3600.0
    )
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours/rollout"], 2080.0 / 3600.0
    )
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours_total"], 2880.0 / 3600.0
    )

  def test_deduplicates_fused_multi_role_and_retains_zeros_on_eviction(self):
    now = [10.0]
    workers: list[otel_metrics.WorkerChipReading] = [
        (("actor", "inference", "weight_sync"), "active", 4),
        (("weight_sync",), "active", 8),
        (("rollout",), "registered", 4),
        (("rollout",), "active", None),
    ]
    tracker = otel_metrics.ClusterChipTracker(
        lambda: list(workers), clock=lambda: now[0]
    )

    start_snap = tracker.snapshot()
    now[0] = 20.0
    workers = []
    tracker.on_change()
    now[0] = 30.0
    end_snap = tracker.snapshot()

    self.assertAlmostEqual(
        end_snap.chip_seconds["trainer"] - start_snap.chip_seconds["trainer"],
        40.0,
    )
    self.assertAlmostEqual(
        end_snap.chip_seconds["reference"]
        - start_snap.chip_seconds["reference"],
        40.0,
    )
    self.assertAlmostEqual(
        end_snap.chip_seconds["all"] - start_snap.chip_seconds["all"],
        40.0,
    )
    self.assertEqual(end_snap.counts[("trainer", "active")], 0)
    self.assertEqual(end_snap.counts[("reference", "active")], 0)
    self.assertEqual(end_snap.counts[("all", "active")], 0)

    metrics = tracker.step_metrics(start_snapshot=start_snap)
    self.assertEqual(metrics["cluster/chips/active/trainer"], 0.0)
    self.assertEqual(metrics["cluster/chips/active/reference"], 0.0)
    self.assertEqual(metrics["cluster/chips/active_total"], 0.0)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg/trainer"], 2.0)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg/reference"], 2.0)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg_total"], 2.0)
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours/trainer"], 40.0 / 3600.0
    )
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours/reference"], 40.0 / 3600.0
    )
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours_total"], 40.0 / 3600.0
    )

  def test_empty_cluster_and_non_positive_dt_and_no_otel_dependency(self):
    now = [50.0]
    with mock.patch.object(otel_metrics, "otel_api", None):
      tracker = otel_metrics.ClusterChipTracker(
          lambda: [], clock=lambda: now[0]
      )
      start_snap = tracker.snapshot()
      with self.assertRaisesRegex(ValueError, "end_snapshot.timestamp_s >"):
        tracker.step_metrics(start_snapshot=start_snap)
      future_snap = otel_metrics.ChipTelemetrySnapshot(
          counts=start_snap.counts,
          chip_seconds=start_snap.chip_seconds,
          timestamp_s=start_snap.timestamp_s + 5.0,
      )
      with self.assertRaisesRegex(ValueError, "end_snapshot.timestamp_s >"):
        tracker.step_metrics(start_snapshot=future_snap)

      now[0] = 60.0
      metrics = tracker.step_metrics(start_snapshot=start_snap)
      self.assertEqual(
          metrics,
          {
              "cluster/chips/active_total": 0.0,
              "cluster/chips/pending_weight_sync/rollout": 0.0,
              "cluster/chips/step_avg_total": 0.0,
              "cluster/chips/step_chip_hours_total": 0.0,
          },
      )

  def test_counts_match_cluster_otel_metrics_ssot(self):
    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    workers: list[otel_metrics.WorkerChipReading] = [
        (("actor", "inference", "weight_sync"), "active", 8),
        (("rollout",), "active", 4),
        (("rollout",), "pending_weight_sync", 4),
    ]
    gauge = otel_metrics.ClusterOtelMetrics(
        lambda: list(workers), meter_provider=provider
    )
    self.addCleanup(gauge.close)
    tracker = otel_metrics.ClusterChipTracker(
        lambda: list(workers), clock=lambda: 1.0
    )

    _, points = otel_testing.collect_metric_kinds_and_points(reader)
    otel_counts = {k: int(v) for k, v in _by_role_status(points).items()}
    self.assertEqual(dict(tracker.snapshot().counts), otel_counts)

  def test_role_first_observed_mid_step_integrates_from_activation(self):
    now = [0.0]
    workers: list[otel_metrics.WorkerChipReading] = []
    tracker = otel_metrics.ClusterChipTracker(
        lambda: list(workers), clock=lambda: now[0]
    )
    start_snap = tracker.snapshot()

    now[0] = 5.0
    workers = [(("actor",), "active", 8)]
    tracker.on_change()
    now[0] = 10.0
    metrics = tracker.step_metrics(start_snapshot=start_snap)

    self.assertEqual(metrics["cluster/chips/active/trainer"], 8.0)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg/trainer"], 4.0)
    self.assertAlmostEqual(metrics["cluster/chips/step_avg_total"], 4.0)
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours/trainer"], 40.0 / 3600.0
    )
    self.assertAlmostEqual(
        metrics["cluster/chips/step_chip_hours_total"], 40.0 / 3600.0
    )

  def test_backward_clock_jump_clamps_without_subtracting_chip_seconds(self):
    now = [10.0]
    workers: list[otel_metrics.WorkerChipReading] = [
        (("actor",), "active", 8),
    ]
    tracker = otel_metrics.ClusterChipTracker(
        lambda: list(workers), clock=lambda: now[0]
    )
    now[0] = 20.0
    snap_20 = tracker.snapshot()
    self.assertAlmostEqual(snap_20.chip_seconds["trainer"], 80.0)
    self.assertEqual(snap_20.timestamp_s, 20.0)

    # A backward clock step must not subtract chip-seconds or rewind timestamp.
    now[0] = 15.0
    tracker.on_change()
    snap_back = tracker.snapshot()
    self.assertAlmostEqual(snap_back.chip_seconds["trainer"], 80.0)
    self.assertEqual(snap_back.timestamp_s, 20.0)

    now[0] = 30.0
    snap_30 = tracker.snapshot()
    self.assertAlmostEqual(snap_30.chip_seconds["trainer"], 160.0)
    self.assertEqual(snap_30.timestamp_s, 30.0)


if __name__ == "__main__":
  absltest.main()
