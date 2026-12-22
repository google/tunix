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

"""Unit tests for OTel metric query helpers in `otel_testing`."""

from __future__ import annotations

from absl.testing import absltest
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.tests.rl import otel_testing


class OtelTestingTest(absltest.TestCase):

  def test_point_query_helpers_and_missing_vs_none_attributes(self) -> None:
    points = {
        "m.gauge": [
            (2.0, None, {"role": "rollout", "status": "active"}),
            (3.0, None, {"role": "rollout", "status": "idle"}),
            (5.0, None, {"role": "trainer", "nullable": None}),
        ],
        "m.hist": [
            (1.5, 4, {"op": "reset"}),
            (2.5, 6, {"op": "step"}),
        ],
    }

    self.assertEqual(
        otel_testing.single_value(
            points, "m.gauge", role="rollout", status="active"
        ),
        2.0,
    )
    self.assertEqual(
        otel_testing.single_value(points, "m.gauge", nullable=None),
        5.0,
    )
    with self.assertRaises(KeyError):
      otel_testing.single_value(points, "m.missing")
    with self.assertRaises(KeyError):
      otel_testing.single_value(
          points, "m.gauge", role="rollout", nullable=None
      )
    with self.assertRaises(AssertionError):
      otel_testing.single_value(points, "m.gauge", role="rollout")

    self.assertEqual(
        otel_testing.sum_values(points, "m.gauge", role="rollout"),
        5.0,
    )
    with self.assertRaises(KeyError):
      otel_testing.sum_values(points, "m.missing")

    self.assertEqual(
        otel_testing.histogram_count(points, "m.hist", op="reset"),
        4,
    )
    with self.assertRaises(KeyError):
      otel_testing.histogram_count(points, "m.hist", op="absent")
    with self.assertRaises(AssertionError):
      otel_testing.histogram_count(points, "m.hist")
    with self.assertRaisesRegex(TypeError, "not a histogram"):
      otel_testing.histogram_count(points, "m.gauge", role="trainer")

    otel_testing.assert_absent(points, "m.missing")
    otel_testing.assert_absent(
        points, "m.gauge", role="rollout", nullable=None
    )
    with self.assertRaises(AssertionError):
      otel_testing.assert_absent(points, "m.gauge", nullable=None)

  def test_collect_metrics_reads_counters_and_histograms(self) -> None:
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    meter = provider.get_meter("otel_testing_test")
    counter = meter.create_counter("test.counter")
    hist = meter.create_histogram("test.hist")

    counter.add(3, {"worker_id": "w0"})
    hist.record(0.25, {"op": "reset"})
    hist.record(0.75, {"op": "reset"})

    snap = otel_testing.collect_metrics(reader)
    self.assertEqual(
        otel_testing.single_value(snap, "test.counter", worker_id="w0"), 3.0
    )
    self.assertEqual(
        otel_testing.histogram_count(snap, "test.hist", op="reset"), 2
    )
    self.assertAlmostEqual(
        otel_testing.single_value(snap, "test.hist", op="reset"), 1.0
    )

  def test_fake_prometheus_stubs_snapshot_and_defaults(self) -> None:
    fam = otel_testing.FakePrometheusFamily(
        "vllm:num_requests_running",
        (otel_testing.FakePrometheusSample("vllm:num_requests_running", 2.0),),
    )
    self.assertEqual(fam.samples[0].labels, {})
    backing = [fam]
    collector = otel_testing.FakePrometheusCollector(backing)
    backing.clear()
    self.assertEqual(collector.collect(), (fam,))


if __name__ == "__main__":
  absltest.main()
