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


if __name__ == "__main__":
  absltest.main()
