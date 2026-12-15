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

import io
import json
import pathlib
import subprocess
from unittest import mock
import urllib.error
import urllib.parse

from absl.testing import absltest
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as metrics_exp
from opentelemetry.sdk.resources import Resource
from tunix.deployment import export_otel_metrics as exp_mod
from tunix.rl.common import otel_jsonl_exporter
from tunix.rl.common import otel_registry


def _dist_point(
    end_time: str,
    count: int,
    mean: float,
    bounds: list[float],
    counts: list[int],
) -> dict[str, object]:
  return {
      "interval": {"endTime": end_time},
      "value": {
          "distributionValue": {
              "count": str(count),
              "mean": mean,
              "bucketOptions": {"explicitBuckets": {"bounds": bounds}},
              "bucketCounts": [str(c) for c in counts],
          }
      },
  }


class ExportOtelMetricsTest(absltest.TestCase):

  def _test_specs(self) -> tuple[otel_registry.InstrumentSpec, ...]:
    return (
        otel_registry.ORCHESTRATOR_STEP_SPEC,
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC,
        otel_registry.ROLLOUT_EXECUTION_SEC_SPEC,
        otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC,
        otel_registry.TRAINER_TOKENS_PROCESSED_SPEC,
        otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC,
        otel_registry.TRAJ_STORE_QUEUE_DEPTH_SPEC,
    )

  def test_cloud_monitoring_exports_all_kinds_params_pagination_and_overflow(
      self,
  ):
    pages: dict[str, list[dict[str, object]]] = {
        "tunix.training.step": [{
            "timeSeries": [{
                "metric": {"labels": {}},
                "points": [
                    {
                        "interval": {"endTime": "2026-12-01T00:02:00Z"},
                        "value": {"int64Value": "12345"},
                    },
                    {
                        "interval": {"endTime": "2026-12-01T00:01:00Z"},
                        "value": {"int64Value": "12341"},
                    },
                ],
            }]
        }],
        "tunix.cluster.allocated_chips": [{
            "timeSeries": [{
                "metric": {"labels": {"role": "all", "status": "active"}},
                "points": [
                    {
                        "interval": {"endTime": "2026-12-01T00:01:00Z"},
                        "value": {"doubleValue": 16.0},
                    },
                    {
                        "interval": {"endTime": "2026-12-01T00:02:00Z"},
                        "value": {"doubleValue": 32.0},
                    },
                ],
            }]
        }],
        "tunix.worker.execution_sec": [
            {
                "nextPageToken": "p2",
                "timeSeries": [{
                    "metric": {"labels": {"status": "ok"}},
                    "points": [
                        _dist_point(
                            "2026-12-01T00:01:00Z",
                            2,
                            1.5,
                            [1.0, 2.0],
                            [0, 2, 0],
                        )
                    ],
                }],
            },
            {
                "timeSeries": [{
                    "metric": {"labels": {"status": "error"}},
                    "points": [
                        _dist_point(
                            "2026-12-01T00:01:00Z",
                            2,
                            15.0,
                            [1.0, 10.0],
                            [0, 1, 1],
                        )
                    ],
                }],
            },
        ],
        "tunix.worker.requests_inflight": [{"timeSeries": []}],
        "tunix.trainer.tokens.processed": [{
            "timeSeries": [{
                "metric": {"labels": {"token_type": "valid"}},
                "points": [{
                    "interval": {"endTime": "2026-12-01T00:01:00Z"},
                    "value": {"doubleValue": 1250.5},
                }],
            }]
        }],
        "tunix.worker.kv_cache_usage_ratio": [{"timeSeries": []}],
        "tunix.traj_store.queue_depth": [{"timeSeries": []}],
    }
    params_by_metric: dict[str, dict[str, list[str]]] = {}

    def fake_fetch(url: str) -> dict[str, object]:
      qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
      flt = qs["filter"][0]
      for name, plist in pages.items():
        if name in flt:
          params_by_metric.setdefault(name, qs)
          return plist[1 if qs.get("pageToken") == ["p2"] else 0]
      raise AssertionError(f"Unexpected filter: {flt}")

    report = exp_mod.export_from_cloud_monitoring(
        run_id="run_42",
        project="proj-x",
        start="2026-12-01T00:00:00Z",
        end="2026-12-01T01:00:00Z",
        specs=self._test_specs(),
        fetch_json=fake_fetch,
    )
    # Exact query parameter assertions (kills groupByFields/aligner mutants).
    hist_q = params_by_metric["tunix.worker.execution_sec"]
    self.assertEqual(hist_q["aggregation.perSeriesAligner"], ["ALIGN_DELTA"])
    self.assertEqual(hist_q["aggregation.crossSeriesReducer"], ["REDUCE_SUM"])
    self.assertEqual(hist_q["aggregation.alignmentPeriod"], ["60s"])
    self.assertEqual(
        hist_q["aggregation.groupByFields"], ["metric.label.status"]
    )
    self.assertEqual(hist_q["interval.startTime"], ["2026-12-01T00:00:00Z"])
    self.assertEqual(hist_q["interval.endTime"], ["2026-12-01T01:00:00Z"])
    self.assertIn('metric.label.tunix_run_id="run_42"', hist_q["filter"][0])

    gauge_q = params_by_metric["tunix.worker.requests_inflight"]
    self.assertEqual(gauge_q["aggregation.perSeriesAligner"], ["ALIGN_MEAN"])
    self.assertEqual(gauge_q["aggregation.crossSeriesReducer"], ["REDUCE_SUM"])
    self.assertEqual(
        gauge_q["aggregation.groupByFields"], ["metric.label.phase"]
    )

    secs = {s["section"]: s["metrics"] for s in report["sections"]}
    self.assertEqual(
        list(secs),
        ["duty_cycle", "goodput", "compute_efficiency", "traj_store"],
    )
    duty = {m["name"]: m["series"] for m in secs["duty_cycle"]}
    self.assertEqual(
        duty["tunix.training.step"][0],
        {
            "group": {},
            "count": 2,
            "latest": 12345.0,
            "mean": 12343.0,
            "max": 12345.0,
        },
    )
    self.assertEqual(
        duty["tunix.cluster.allocated_chips"][0]["chip_hours"], 0.8
    )
    exec_s = duty["tunix.worker.execution_sec"]
    self.assertEqual([s["group"]["status"] for s in exec_s], ["error", "ok"])
    self.assertEqual(exec_s[0]["p99"], 10.0)
    self.assertTrue(exec_s[0]["p99_lower_bound"])
    self.assertAlmostEqual(exec_s[1]["p50"], 1.5)
    self.assertAlmostEqual(exec_s[1]["p99"], 1.99)
    self.assertEqual(secs["goodput"][0]["series"][0]["latest"], 1250.5)
    self.assertEqual(secs["compute_efficiency"][0]["series"], [])
    self.assertEqual(secs["traj_store"][0]["series"], [])

    md = exp_mod.format_markdown(report)
    self.assertIn("## Factor 1: Chip Duty Cycle (Wait, Pipeline & Cluster)", md)
    self.assertIn("## Trajectory Store", md)
    self.assertIn("latest=12345", md)
    self.assertIn("chip_hours=0.8", md)
    self.assertIn("p99>=10", md)
    self.assertIn("`tunix.worker.kv_cache_usage_ratio` | - | ratio | N/A", md)

  def test_cm_fetcher_404_error_and_pagination_overflow(self):
    fetcher = exp_mod._cm_fetcher("proj-x", "tok")  # pylint: disable=protected-access
    err_404 = urllib.error.HTTPError(
        "https://x", 404, "NF", {}, io.BytesIO(b"")
    )
    with mock.patch.object(
        exp_mod.urllib.request, "urlopen", side_effect=err_404
    ):
      self.assertEqual(fetcher("https://x"), {"timeSeries": []})

    err_403 = urllib.error.HTTPError(
        "https://x", 403, "F", {}, io.BytesIO(b"no")
    )
    with mock.patch.object(
        exp_mod.urllib.request, "urlopen", side_effect=err_403
    ):
      with self.assertRaisesRegex(RuntimeError, "HTTP 403.*no"):
        fetcher("https://x")

    with self.assertRaisesRegex(RuntimeError, "exceeded"):
      exp_mod.export_from_cloud_monitoring(
          run_id="r",
          project="p",
          specs=(otel_registry.ORCHESTRATOR_STEP_SPEC,),
          fetch_json=lambda _: {"nextPageToken": "loop", "timeSeries": []},
      )

  def test_cloud_monitoring_skips_hidden_specs_with_no_charts(self):
    hidden_spec = otel_registry.InstrumentSpec(
        name="tunix.trainer.peak_tflops_sec",
        kind="counter",
        role="trainer",
        unit="TFLOP",
        description="Synthetic hidden denominator-only spec.",
    )
    visible_spec = otel_registry.ORCHESTRATOR_STEP_SPEC
    queried_filters: list[str] = []

    def fake_fetch(url: str) -> dict[str, object]:
      qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
      flt = qs["filter"][0]
      queried_filters.append(flt)
      self.assertIn(visible_spec.name, flt)
      return {
          "timeSeries": [{
              "metric": {"labels": {}},
              "points": [{
                  "interval": {"endTime": "2026-12-01T00:01:00Z"},
                  "value": {"int64Value": "7"},
              }],
          }]
      }

    orig_charts_from_spec = exp_mod.otel_dashboard.charts_from_spec
    with mock.patch.object(
        exp_mod.otel_dashboard,
        "charts_from_spec",
        side_effect=lambda s: (
            () if s.name == hidden_spec.name else orig_charts_from_spec(s)
        ),
    ):
      report = exp_mod.export_from_cloud_monitoring(
          run_id="run_42",
          project="proj-x",
          start="2026-12-01T00:00:00Z",
          end="2026-12-01T01:00:00Z",
          specs=(visible_spec, hidden_spec),
          fetch_json=fake_fetch,
      )

    self.assertLen(queried_filters, 1)
    duty_metrics = {
        m["name"]: m["series"] for m in report["sections"][0]["metrics"]
    }
    self.assertEqual(duty_metrics[visible_spec.name][0]["latest"], 7.0)
    self.assertEqual(duty_metrics[hidden_spec.name], [])

  def test_jsonl_e2e_parity_with_real_exporter_and_run_id_filter(self):
    out_dir = self.create_tempdir().full_path
    # Production preferred_temporality: synchronous _Gauge uses DELTA.
    # pylint: disable=protected-access
    pref = {sdk_metrics._Gauge: metrics_exp.AggregationTemporality.DELTA}
    # pylint: enable=protected-access
    for wid, run_id, inflight, exec_s, task, tok in (
        ("r0", "run_a", 10, 1.2, "math", 100),
        ("r1", "run_a", 15, 3.8, "code", 200),
        ("r2", "run_b", 99, 9.9, "math", 999),
    ):
      exporter = otel_jsonl_exporter.ChunkedJsonlMetricExporter(
          out_dir, role="rollout", worker_id=wid, preferred_temporality=pref
      )
      reader = metrics_exp.PeriodicExportingMetricReader(exporter, 600_000)
      mp = sdk_metrics.MeterProvider(
          resource=Resource.create({
              "tunix.run_id": run_id,
              "tunix.role": "rollout",
              "tunix.worker_id": wid,
          }),
          metric_readers=[reader],
      )
      self.addCleanup(mp.shutdown)
      meter = mp.get_meter("tunix.test")
      meter.create_gauge("tunix.worker.requests_inflight").set(
          inflight, {"phase": "sampling"}
      )
      meter.create_histogram("tunix.worker.execution_sec").record(
          exec_s, {"status": "ok", "task_name": task}
      )
      meter.create_counter("tunix.trainer.tokens.processed").add(
          tok, {"token_type": "valid"}
      )
      self.assertTrue(mp.force_flush())
      self.assertTrue(mp.force_flush())  # Must not double-count histogram.

    # Without --run_id, multiple runs in one directory must fail fast.
    with self.assertRaisesRegex(ValueError, "Multiple tunix.run_id"):
      exp_mod.export_from_jsonl(jsonl_dir=out_dir, specs=self._test_specs())

    report = exp_mod.export_from_jsonl(
        jsonl_dir=out_dir, run_id="run_a", specs=self._test_specs()
    )
    secs = {s["section"]: s["metrics"] for s in report["sections"]}
    duty = {m["name"]: m["series"] for m in secs["duty_cycle"]}
    # Histogram count=2 (deduped across 2 flushes, keeping wider task_name).
    hist_s = duty["tunix.worker.execution_sec"][0]
    self.assertEqual(hist_s["count"], 2)
    self.assertAlmostEqual(hist_s["mean"], 2.5, places=3)
    self.assertAlmostEqual(hist_s["max"], 3.8, places=3)
    # Bucket-independent counter conservation: mean * buckets * 60s == 300.
    tok_s = secs["goodput"][0]["series"][0]
    self.assertAlmostEqual(
        tok_s["mean"] * tok_s["count"] * 60.0, 300.0, places=2
    )
    # DELTA gauge with null start_time parses cleanly (ignoring run_b).
    inflight_s = duty["tunix.worker.requests_inflight"][0]
    self.assertLessEqual(inflight_s["max"], 25.0)

  def test_jsonl_counter_restart_reduce_sum_overflow_and_delta_reject(self):
    out_dir = pathlib.Path(self.create_tempdir().full_path)
    sec = 1_000_000_000
    # Deterministic timestamps: (1) restarted counter t0 with 1ms first interval
    # (must yield 6000/60=100, never a 1ms rate spike), (2) two rollout workers
    # in the same 60s bucket for REDUCE_SUM gauge (10 + 15 = 25), (3) histogram
    # overflow (>10) + mismatched bounds.
    doc = {
        "resource_metrics": [
            {
                "resource": {
                    "attributes": {
                        "tunix.run_id": "r1",
                        "tunix.role": "trainer",
                        "tunix.worker_id": "t0",
                    }
                },
                "scope_metrics": [{
                    "metrics": [
                        {
                            "name": "tunix.trainer.tokens.processed",
                            "data": {
                                "aggregation_temporality": 2,
                                "data_points": [
                                    {
                                        "attributes": {"token_type": "valid"},
                                        "start_time_unix_nano": (
                                            60 * sec - 1_000_000
                                        ),
                                        "time_unix_nano": 60 * sec,
                                        "value": 6000,
                                    },
                                    {
                                        "attributes": {"token_type": "valid"},
                                        "start_time_unix_nano": (
                                            120 * sec - 1_000_000
                                        ),
                                        "time_unix_nano": 120 * sec,
                                        "value": 6000,
                                    },
                                ],
                            },
                        },
                        {
                            "name": "tunix.worker.execution_sec",
                            "data": {
                                "aggregation_temporality": 2,
                                "data_points": [
                                    {
                                        "attributes": {"status": "ok"},
                                        "start_time_unix_nano": 0,
                                        "time_unix_nano": 60 * sec,
                                        "count": 2,
                                        "sum": 25.0,
                                        "explicit_bounds": [1.0, 10.0],
                                        "bucket_counts": [0, 1, 1],
                                        "max": 20.0,
                                    },
                                    {
                                        "attributes": {"status": "mismatch"},
                                        "start_time_unix_nano": 0,
                                        "time_unix_nano": 60 * sec,
                                        "count": 1,
                                        "sum": 5.0,
                                        "explicit_bounds": [1.0, 10.0],
                                        "bucket_counts": [0, 1, 0],
                                        "max": 5.0,
                                    },
                                    {
                                        "attributes": {"status": "mismatch"},
                                        "start_time_unix_nano": 120 * sec,
                                        "time_unix_nano": 180 * sec,
                                        "count": 1,
                                        "sum": 7.0,
                                        "explicit_bounds": [2.0, 20.0],
                                        "bucket_counts": [0, 1, 0],
                                        "max": 7.0,
                                    },
                                ],
                            },
                        },
                    ]
                }],
            },
            {
                "resource": {
                    "attributes": {
                        "tunix.run_id": "r1",
                        "tunix.role": "rollout",
                        "tunix.worker_id": "r0",
                    }
                },
                "scope_metrics": [{
                    "metrics": [{
                        "name": "tunix.worker.requests_inflight",
                        "data": {
                            "data_points": [{
                                "attributes": {"phase": "sampling"},
                                "start_time_unix_nano": None,
                                "time_unix_nano": 60 * sec,
                                "value": 10,
                            }]
                        },
                    }]
                }],
            },
            {
                "resource": {
                    "attributes": {
                        "tunix.run_id": "r1",
                        "tunix.role": "rollout",
                        "tunix.worker_id": "r1",
                    }
                },
                "scope_metrics": [{
                    "metrics": [{
                        "name": "tunix.worker.requests_inflight",
                        "data": {
                            "data_points": [{
                                "attributes": {"phase": "sampling"},
                                "start_time_unix_nano": None,
                                "time_unix_nano": 60 * sec + 5 * sec,
                                "value": 15,
                            }]
                        },
                    }]
                }],
            },
        ]
    }
    (out_dir / "metrics_trainer_t0_000000.jsonl").write_text(json.dumps(doc))
    report = exp_mod.export_from_jsonl(
        jsonl_dir=out_dir, run_id="r1", specs=self._test_specs()
    )
    secs = {s["section"]: s["metrics"] for s in report["sections"]}
    duty = {m["name"]: m["series"] for m in secs["duty_cycle"]}
    tok_s = secs["goodput"][0]["series"][0]
    self.assertEqual(tok_s["count"], 2)
    self.assertAlmostEqual(tok_s["mean"], 100.0)
    self.assertAlmostEqual(tok_s["max"], 100.0)
    # Deterministic cross-worker REDUCE_SUM gauge in one bucket: 10 + 15 = 25.
    inflight_s = duty["tunix.worker.requests_inflight"][0]
    self.assertEqual(inflight_s["latest"], 25.0)
    self.assertEqual(inflight_s["mean"], 25.0)
    # Overflow bucket interpolates against observed max=20.0 (not lower bound).
    by_status = {
        s["group"]["status"]: s for s in duty["tunix.worker.execution_sec"]
    }
    self.assertAlmostEqual(by_status["ok"]["p99"], 19.8)
    self.assertNotIn("p99_lower_bound", by_status["ok"])
    # Bounds mismatch drops percentiles but preserves count/mean/max.
    self.assertEqual(by_status["mismatch"]["count"], 2)
    self.assertAlmostEqual(by_status["mismatch"]["mean"], 6.0)
    self.assertNotIn("p50", by_status["mismatch"])

    # Non-cumulative temporality fails fast.
    bad = pathlib.Path(self.create_tempdir().full_path)
    doc["resource_metrics"][0]["scope_metrics"][0]["metrics"][0]["data"][
        "aggregation_temporality"
    ] = 1
    (bad / "metrics_bad_000000.jsonl").write_text(json.dumps(doc))
    with self.assertRaisesRegex(ValueError, "expected cumulative"):
      exp_mod.export_from_jsonl(jsonl_dir=bad, run_id="r1")

  def test_validation_errors_and_cli_flags(self):
    with self.assertRaisesRegex(ValueError, "run_id"):
      exp_mod.export_from_cloud_monitoring(run_id=" ", project="p")
    with self.assertRaisesRegex(ValueError, "hours"):
      exp_mod.export_from_cloud_monitoring(run_id="r", project="p", hours=0)
    with self.assertRaisesRegex(ValueError, "must precede"):
      exp_mod.export_from_cloud_monitoring(
          run_id="r",
          project="p",
          start="2026-12-01T02:00:00Z",
          end="2026-12-01T01:00:00Z",
      )
    with self.assertRaisesRegex(ValueError, "does not exist"):
      exp_mod.export_from_jsonl(jsonl_dir="/nonexistent/tunix/otel/dir")

    def unset_proj(cmd, **_kwargs):
      return subprocess.CompletedProcess(cmd, 0, stdout="(unset)\n", stderr="")

    with mock.patch.dict(exp_mod.os.environ, {"GOOGLE_CLOUD_PROJECT": ""}):
      with self.assertRaisesRegex(RuntimeError, "No GCP project"):
        exp_mod.export_from_cloud_monitoring(run_id="r", run_cmd=unset_proj)

    empty_dir = self.create_tempdir().full_path
    with self.assertRaises(SystemExit):
      exp_mod.main(["--jsonl_dir", empty_dir, "--hours", "1"])
    with self.assertRaises(SystemExit):
      exp_mod.main([])

    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(exp_mod.sys, "stdout", out),
        mock.patch.object(exp_mod.sys, "stderr", err),
    ):
      exp_mod.main(["--jsonl_dir", empty_dir, "--format", "json"])
    self.assertIn("no OTel metric series matched", err.getvalue())
    parsed = json.loads(out.getvalue())
    self.assertEqual(parsed["source"]["mode"], "jsonl")
    self.assertLen(parsed["sections"], len(otel_registry.specs_by_section()))


if __name__ == "__main__":
  absltest.main()
