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


if __name__ == "__main__":
  absltest.main()
