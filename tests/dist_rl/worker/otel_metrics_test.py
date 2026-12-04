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

"""Unit tests for worker OpenTelemetry scaffolding and role helpers."""

import dataclasses
import os
import sys
import threading
from unittest import mock

from absl.testing import absltest
from opentelemetry import metrics as otel_api
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import otel_registry
from tunix.dist_rl.testing import otel_testing
from tunix.dist_rl.worker import otel_metrics


class WorkerMeterTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_metrics_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_instruments_stamp_worker_id_and_keep_caller_attributes(self):
    meter = otel_metrics.WorkerMeter("tunix.test", "worker_7", self.provider)
    histogram = meter.histogram(
        "tunix.test.duration", unit="s", description="d"
    )
    counter = meter.counter("tunix.test.items", unit="{item}", description="c")

    histogram.record(0.25, phase="a")
    histogram.record(0.5, phase="a")
    counter.add(3, kind="x")
    counter.add(4)

    self.assertTrue(meter.enabled)
    self.assertIs(meter.provider, self.provider)
    metrics = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        metrics["tunix.test.duration"],
        [(0.75, 2, {"worker_id": "worker_7", "phase": "a"})],
    )
    self.assertCountEqual(
        metrics["tunix.test.items"],
        [
            (3, None, {"worker_id": "worker_7", "kind": "x"}),
            (4, None, {"worker_id": "worker_7"}),
        ],
    )

  def test_two_workers_on_one_provider_stay_separate_series(self):
    first = otel_metrics.WorkerMeter("tunix.test", "worker_a", self.provider)
    second = otel_metrics.WorkerMeter("tunix.test", "worker_b", self.provider)
    first.counter("tunix.test.items", unit="{item}", description="c").add(1)
    second.counter("tunix.test.items", unit="{item}", description="c").add(5)

    metrics = otel_testing.collect_metrics(self.reader)
    self.assertCountEqual(
        metrics["tunix.test.items"],
        [
            (1, None, {"worker_id": "worker_a"}),
            (5, None, {"worker_id": "worker_b"}),
        ],
    )

  def test_falls_back_to_global_provider_when_none_is_injected(self):
    with mock.patch.object(
        otel_api, "get_meter_provider", return_value=self.provider
    ):
      meter = otel_metrics.WorkerMeter("tunix.test", "worker_g")
    meter.counter("tunix.test.items", unit="{item}", description="c").add(2)

    self.assertIs(meter.provider, self.provider)
    metrics = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        metrics["tunix.test.items"], [(2, None, {"worker_id": "worker_g"})]
    )

  def test_records_nothing_when_opentelemetry_is_not_installed(self):
    with mock.patch.object(otel_metrics, "otel_api", None):
      meter = otel_metrics.WorkerMeter("tunix.test", "worker_0", self.provider)
      histogram = meter.histogram(
          "tunix.test.duration", unit="s", description="d"
      )
      counter = meter.counter(
          "tunix.test.items", unit="{item}", description="c"
      )
    histogram.record(1.0, phase="a")
    counter.add(1)

    self.assertFalse(meter.enabled)
    self.assertIsNone(meter.provider)
    self.assertIsNone(meter.meter)
    self.assertEmpty(otel_testing.collect_metrics(self.reader))


class RolloutWorkerOtelMetricsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_metrics_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_weight_sync_phase_durations_follow_perf_counter_seam(self):
    rec = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id="rollout_3",
        inflight_phase_counts_fn=lambda: {
            "sampling": 2,
            "env": 1,
            "paused": 0,
        },
        meter_provider=self.provider,
    )
    self.addCleanup(rec.unregister_inflight)

    # Pin exact monotonic timestamps:
    # - Round 1: pre [10.0 -> 10.15] (0.15s), duplicate pre [10.2 -> 10.25]
    #   (0.05s, keeps pause anchor at 10.0), h2d [10.3 -> 10.7] (0.40s),
    #   post [10.8 -> 10.9] (0.10s) => total_paused = 10.9 - 10.0 = 0.90s.
    # - Unopened abort at 11.0 => records nothing.
    # - Round 2: pre starts at 12.0, abort at 12.35 => aborted_paused = 0.35s.
    ticks = [
        10.0,
        10.15,
        10.2,
        10.25,
        10.3,
        10.7,
        10.8,
        10.9,
        11.0,
        12.0,
        12.35,
    ]
    with mock.patch.object(otel_metrics, "perf_counter_s", side_effect=ticks):
      t_pre = rec.record_pre_weight_sync_start()
      rec.record_weight_sync_phase("pre", t_pre)
      t_dup_pre = rec.record_pre_weight_sync_start()
      rec.record_weight_sync_phase("pre", t_dup_pre)
      t_h2d = otel_metrics.perf_counter_s()
      rec.record_weight_sync_phase("h2d", t_h2d)
      t_post = otel_metrics.perf_counter_s()
      rec.record_post_weight_sync(t_post)
      rec.record_abort_weight_sync()
      rec.record_pre_weight_sync_start()
      rec.record_abort_weight_sync()

    metrics = otel_testing.collect_metrics(self.reader)
    by_phase = {
        attrs["phase"]: (val, cnt, attrs)
        for val, cnt, attrs in metrics["tunix.worker.weight_sync.duration"]
    }
    self.assertCountEqual(
        by_phase.keys(),
        ["pre", "h2d", "post", "total_paused", "aborted_paused"],
    )
    self.assertAlmostEqual(by_phase["pre"][0], 0.20)
    self.assertEqual(by_phase["pre"][1], 2)
    self.assertAlmostEqual(by_phase["h2d"][0], 0.40)
    self.assertAlmostEqual(by_phase["post"][0], 0.10)
    self.assertAlmostEqual(by_phase["total_paused"][0], 0.90)
    self.assertAlmostEqual(by_phase["aborted_paused"][0], 0.35)
    for _, _, attrs in by_phase.values():
      self.assertEqual(attrs["worker_id"], "rollout_3")
    self.assertCountEqual(
        metrics["tunix.worker.requests_inflight"],
        [
            (2, None, {"worker_id": "rollout_3", "phase": "sampling"}),
            (1, None, {"worker_id": "rollout_3", "phase": "env"}),
            (0, None, {"worker_id": "rollout_3", "phase": "paused"}),
        ],
    )

  def test_validate_trajectory_dict_contracts(self):
    traj, status = otel_metrics.validate_trajectory_dict(
        {"status": "SUCCEEDED", "env_time": {}, "reward_time": {}}
    )
    self.assertEqual(status, "SUCCEEDED")
    self.assertEqual(traj["status"], "SUCCEEDED")
    with self.assertRaises(KeyError):
      otel_metrics.validate_trajectory_dict({"status": "NOT_A_STATUS"})
    with self.assertRaises(TypeError):
      otel_metrics.validate_trajectory_dict(
          datatypes.TrajectoryItem(prompt_id="p", group_index=0, traj={}).traj
          | {"status": 123}
      )

  def test_worker_emitters_match_otel_registry_for_their_role(self):
    def _created_instruments(build_fn):
      created: dict[str, str] = {}

      class _RecordingMeter:

        def create_counter(self, name, **_kwargs):
          created[name] = "counter"
          return mock.MagicMock()

        def create_histogram(self, name, **_kwargs):
          created[name] = "histogram"
          return mock.MagicMock()

        def create_observable_gauge(self, name, **_kwargs):
          created[name] = "gauge"
          return mock.MagicMock()

        def create_observable_counter(self, name, **_kwargs):
          created[name] = "counter"
          return mock.MagicMock()

      class _RecordingProvider:

        def get_meter(self, scope):
          del scope
          return _RecordingMeter()

      build_fn(_RecordingProvider())
      return created

    by_role = otel_registry.specs_by_role()
    trainer_created = _created_instruments(
        lambda mp: otel_metrics.TrainerWorkerOtelMetrics(
            worker_id="trainer_0", meter_provider=mp
        )
    )
    self.assertEqual(
        trainer_created,
        {spec.name: spec.kind for spec in by_role["trainer"]},
    )

    def _build_rollout(mp):
      rec = otel_metrics.RolloutWorkerOtelMetrics(
          worker_id="rollout_0",
          inflight_phase_counts_fn=lambda: {
              "sampling": 0,
              "env": 0,
              "paused": 0,
          },
          meter_provider=mp,
      )
      self.addCleanup(rec.unregister_inflight)

    rollout_created = _created_instruments(_build_rollout)
    self.assertEqual(
        rollout_created,
        {spec.name: spec.kind for spec in by_role["rollout"]},
    )

  def test_rollout_vllm_metrics_emit_snapshot_absent_and_unregister(self):
    snap_w0: list[otel_metrics.VllmStatsSnapshot | None] = [
        otel_metrics.VllmStatsSnapshot(
            requests_running=5,
            requests_waiting=3,
            kv_cache_usage_ratio=0.75,
            decode_tokens_total=420,
            preemptions_total=2,
        )
    ]
    w0 = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id="rollout_0",
        inflight_phase_counts_fn=lambda: {"sampling": 1, "env": 0, "paused": 0},
        meter_provider=self.provider,
        vllm_stats_snapshot_fn=lambda: snap_w0[0],
    )
    w1 = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id="rollout_vanilla",
        inflight_phase_counts_fn=lambda: {"sampling": 0, "env": 1, "paused": 0},
        meter_provider=self.provider,
        vllm_stats_snapshot_fn=lambda: None,
    )
    self.addCleanup(w0.unregister_inflight)
    self.addCleanup(w1.unregister_inflight)

    metrics = otel_testing.collect_metrics(self.reader)
    self.assertCountEqual(
        metrics["tunix.worker.vllm.requests"],
        [
            (5, None, {"worker_id": "rollout_0", "state": "running"}),
            (3, None, {"worker_id": "rollout_0", "state": "waiting"}),
        ],
    )
    self.assertEqual(
        metrics["tunix.worker.kv_cache_usage_ratio"],
        [(0.75, None, {"worker_id": "rollout_0"})],
    )
    self.assertEqual(
        metrics["tunix.worker.decode_tokens.total"],
        [(420, None, {"worker_id": "rollout_0"})],
    )
    self.assertEqual(
        metrics["tunix.worker.vllm.preemptions.total"],
        [(2, None, {"worker_id": "rollout_0"})],
    )

    # Returning None makes vLLM metrics Absent while keeping requests_inflight.
    snap_w0[0] = None
    metrics_absent = otel_testing.collect_metrics(self.reader)
    self.assertNotIn("tunix.worker.vllm.requests", metrics_absent)
    self.assertNotIn("tunix.worker.kv_cache_usage_ratio", metrics_absent)
    self.assertNotIn("tunix.worker.decode_tokens.total", metrics_absent)
    self.assertNotIn("tunix.worker.vllm.preemptions.total", metrics_absent)
    self.assertIn("tunix.worker.requests_inflight", metrics_absent)

    # Unregistering detaches all observable instruments for that worker.
    snap_w0[0] = otel_metrics.VllmStatsSnapshot(
        requests_running=1,
        requests_waiting=0,
        kv_cache_usage_ratio=0.1,
        decode_tokens_total=500,
        preemptions_total=3,
    )
    w0.unregister_inflight()
    metrics_after_stop = otel_testing.collect_metrics(self.reader)
    self.assertNotIn("tunix.worker.vllm.requests", metrics_after_stop)
    worker_ids = {
        attrs["worker_id"]
        for _, _, attrs in metrics_after_stop["tunix.worker.requests_inflight"]
    }
    self.assertEqual(worker_ids, {"rollout_vanilla"})

  def test_vllm_prometheus_reader_aggregates_dp_and_preserves_monotonic_restart(
      self,
  ):
    @dataclasses.dataclass(frozen=True)
    class _Sample:
      name: str
      value: float

    @dataclasses.dataclass(frozen=True)
    class _Family:
      name: str
      samples: tuple[_Sample, ...]

    families: list[_Family] = []
    reader = otel_metrics.VllmPrometheusStatsReader(collect_fn=lambda: families)

    # Empty or partial registry stays Absent.
    self.assertIsNone(reader())
    families[:] = [
        _Family(
            "vllm:num_requests_running",
            (_Sample("vllm:num_requests_running", 2.0),),
        )
    ]
    self.assertIsNone(reader())

    # Multi-DP aggregation: sum running/waiting/tokens, max kv_cache_usage,
    # and ignore `vllm:generation_tokens_created` Unix timestamps.
    families[:] = [
        _Family(
            "vllm:num_requests_running",
            (
                _Sample("vllm:num_requests_running", 5.0),
                _Sample("vllm:num_requests_running", 3.0),
            ),
        ),
        _Family(
            "vllm:num_requests_waiting",
            (
                _Sample("vllm:num_requests_waiting", 4.0),
                _Sample("vllm:num_requests_waiting", 3.0),
            ),
        ),
        _Family(
            "vllm:kv_cache_usage_perc",
            (
                _Sample("vllm:kv_cache_usage_perc", 0.84),
                _Sample("vllm:kv_cache_usage_perc", 0.61),
            ),
        ),
        _Family(
            "vllm:generation_tokens",
            (
                _Sample("vllm:generation_tokens_total", 1100.0),
                _Sample("vllm:generation_tokens_created", 1764790000.0),
                _Sample("vllm:generation_tokens_total", 650.0),
                _Sample("vllm:generation_tokens_created", 1764790001.0),
            ),
        ),
        _Family(
            "vllm:num_preemptions",
            (
                _Sample("vllm:num_preemptions_total", 2.0),
                _Sample("vllm:num_preemptions_created", 1764790000.0),
                _Sample("vllm:num_preemptions_total", 1.0),
                _Sample("vllm:num_preemptions_created", 1764790001.0),
            ),
        ),
    ]
    self.assertEqual(
        reader(),
        otel_metrics.VllmStatsSnapshot(
            requests_running=8,
            requests_waiting=7,
            kv_cache_usage_ratio=0.84,
            decode_tokens_total=1750,
            preemptions_total=3,
        ),
    )

    # Engine restart #1 resets Prometheus counters to 0 -> totals stay
    # monotonic, and exact kv_cache_usage_perc == 1.0 boundary is preserved.
    families[:] = [
        _Family(
            "vllm:num_requests_running",
            (_Sample("vllm:num_requests_running", 0.0),),
        ),
        _Family(
            "vllm:num_requests_waiting",
            (_Sample("vllm:num_requests_waiting", 0.0),),
        ),
        _Family(
            "vllm:kv_cache_usage_perc",
            (_Sample("vllm:kv_cache_usage_perc", 1.0),),
        ),
        _Family(
            "vllm:generation_tokens",
            (_Sample("vllm:generation_tokens_total", 40.0),),
        ),
        _Family(
            "vllm:num_preemptions",
            (_Sample("vllm:num_preemptions_total", 2.0),),
        ),
    ]
    self.assertEqual(
        reader(),
        otel_metrics.VllmStatsSnapshot(
            requests_running=0,
            requests_waiting=0,
            kv_cache_usage_ratio=1.0,
            decode_tokens_total=1790,
            preemptions_total=5,
        ),
    )

    # Engine restart #2 accumulates onto the prior offsets (not overwriting).
    families[:] = [
        _Family(
            "vllm:num_requests_running",
            (_Sample("vllm:num_requests_running", 1.0),),
        ),
        _Family(
            "vllm:num_requests_waiting",
            (_Sample("vllm:num_requests_waiting", 0.0),),
        ),
        _Family(
            "vllm:kv_cache_usage_perc",
            (_Sample("vllm:kv_cache_usage_perc", 0.25),),
        ),
        _Family(
            "vllm:generation_tokens",
            (_Sample("vllm:generation_tokens_total", 15.0),),
        ),
        _Family(
            "vllm:num_preemptions",
            (_Sample("vllm:num_preemptions_total", 1.0),),
        ),
    ]
    self.assertEqual(
        reader(),
        otel_metrics.VllmStatsSnapshot(
            requests_running=1,
            requests_waiting=0,
            kv_cache_usage_ratio=0.25,
            decode_tokens_total=1805,
            preemptions_total=6,
        ),
    )

  def test_vllm_prometheus_reader_drops_invalid_samples_without_fabricating_zero(
      self,
  ):
    @dataclasses.dataclass(frozen=True)
    class _Sample:
      name: str
      value: float

    @dataclasses.dataclass(frozen=True)
    class _Family:
      name: str
      samples: tuple[_Sample, ...]

    def _make_families(
        *,
        running: float = 1.0,
        waiting: float = 0.0,
        kv: float = 0.5,
        tokens: float = 10.0,
        preemptions: float = 0.0,
    ):
      return [
          _Family(
              "vllm:num_requests_running",
              (_Sample("vllm:num_requests_running", running),),
          ),
          _Family(
              "vllm:num_requests_waiting",
              (_Sample("vllm:num_requests_waiting", waiting),),
          ),
          _Family(
              "vllm:kv_cache_usage_perc",
              (_Sample("vllm:kv_cache_usage_perc", kv),),
          ),
          _Family(
              "vllm:generation_tokens",
              (_Sample("vllm:generation_tokens_total", tokens),),
          ),
          _Family(
              "vllm:num_preemptions",
              (_Sample("vllm:num_preemptions_total", preemptions),),
          ),
      ]

    for label, kwargs in (
        ("nan_kv", {"kv": float("nan")}),
        ("inf_kv", {"kv": float("inf")}),
        ("gt_one_kv", {"kv": 1.25}),
        ("neg_kv", {"kv": -0.1}),
        ("neg_running", {"running": -1.0}),
        ("neg_waiting", {"waiting": -1.0}),
        ("neg_tokens", {"tokens": -5.0}),
        ("neg_preemptions", {"preemptions": -1.0}),
    ):
      with self.subTest(case=label):
        reader = otel_metrics.VllmPrometheusStatsReader(
            collect_fn=lambda kw=kwargs: _make_families(**kw)
        )
        self.assertIsNone(reader())

    # Families present with zero matching samples (empty or *_created only)
    # must return None rather than fabricating 0 or failing max([]).
    for label, bad_families in (
        (
            "empty_kv_samples",
            [
                *_make_families()[:2],
                _Family("vllm:kv_cache_usage_perc", ()),
                *_make_families()[3:],
            ],
        ),
        (
            "only_created_token_sample",
            [
                *_make_families()[:3],
                _Family(
                    "vllm:generation_tokens",
                    (_Sample("vllm:generation_tokens_created", 1764790000.0),),
                ),
                _make_families()[4],
            ],
        ),
        (
            "only_created_preemption_sample",
            [
                *_make_families()[:4],
                _Family(
                    "vllm:num_preemptions",
                    (_Sample("vllm:num_preemptions_created", 1764790000.0),),
                ),
            ],
        ),
    ):
      with self.subTest(case=label):
        reader = otel_metrics.VllmPrometheusStatsReader(
            collect_fn=lambda fams=bad_families: fams
        )
        self.assertIsNone(reader())

  def test_default_prometheus_collect_returns_none_when_package_missing(self):
    reader = otel_metrics.VllmPrometheusStatsReader()
    with mock.patch.dict(sys.modules, {"prometheus_client": None}):
      self.assertIsNone(reader())

  def test_default_prometheus_collect_returns_none_when_multiproc_dir_missing(
      self,
  ):
    missing_dir = "/nonexistent/prom/dir"
    self.addCleanup(
        otel_metrics._WARNED_MISSING_MULTIPROC_DIRS.discard, missing_dir
    )
    otel_metrics._WARNED_MISSING_MULTIPROC_DIRS.discard(missing_dir)
    fake_prom = mock.MagicMock()
    fake_prom.multiprocess.MultiProcessCollector.side_effect = ValueError(
        f"missing {missing_dir}"
    )
    reader = otel_metrics.VllmPrometheusStatsReader()
    with (
        mock.patch.dict(
            sys.modules,
            {
                "prometheus_client": fake_prom,
                "prometheus_client.multiprocess": fake_prom.multiprocess,
            },
        ),
        mock.patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": missing_dir}),
    ):
      with self.assertLogs(otel_metrics.__name__, level="WARNING") as logs:
        self.assertIsNone(reader())
        self.assertIsNone(reader())
    self.assertLen(logs.output, 1)
    self.assertIn(missing_dir, logs.output[0])
    fake_prom.CollectorRegistry.assert_not_called()
    fake_prom.multiprocess.MultiProcessCollector.assert_not_called()

  def test_default_prometheus_collect_reads_multiprocess_dir(self):
    try:
      from prometheus_client import values as prom_values  # pylint: disable=g-import-not-at-top
    except ImportError:
      self.skipTest("prometheus_client not installed")
    multiproc_dir = self.create_tempdir().full_path
    with mock.patch.dict(
        os.environ, {"PROMETHEUS_MULTIPROC_DIR": multiproc_dir}
    ):
      value_cls = prom_values.MultiProcessValue(process_identifier=lambda: 101)
      self.addCleanup(value_cls.close_all_files)
      for engine, running, waiting, kv, tokens, preemptions in (
          ("0", 5.0, 4.0, 0.62, 1100.0, 2.0),
          ("1", 3.0, 2.0, 0.84, 650.0, 1.0),
      ):
        value_cls(
            "gauge",
            "vllm:num_requests_running",
            "vllm:num_requests_running",
            ("engine",),
            (engine,),
            "running",
            multiprocess_mode="mostrecent",
        ).set(running, timestamp=1.0)
        value_cls(
            "gauge",
            "vllm:num_requests_waiting",
            "vllm:num_requests_waiting",
            ("engine",),
            (engine,),
            "waiting",
            multiprocess_mode="mostrecent",
        ).set(waiting, timestamp=1.0)
        value_cls(
            "gauge",
            "vllm:kv_cache_usage_perc",
            "vllm:kv_cache_usage_perc",
            ("engine",),
            (engine,),
            "kv",
            multiprocess_mode="mostrecent",
        ).set(kv, timestamp=1.0)
        value_cls(
            "counter",
            "vllm:generation_tokens",
            "vllm:generation_tokens_total",
            ("engine",),
            (engine,),
            "tokens",
        ).inc(tokens)
        value_cls(
            "counter",
            "vllm:num_preemptions",
            "vllm:num_preemptions_total",
            ("engine",),
            (engine,),
            "preemptions",
        ).inc(preemptions)
      # Exercise RolloutWorkerOtelMetrics default `vllm_stats_snapshot_fn=None`
      # wiring (the production path used by RolloutWorker), reusing
      # `self.provider`/`self.reader` from `setUp()`.
      metrics = otel_metrics.RolloutWorkerOtelMetrics(
          worker_id="rollout-mp",
          inflight_phase_counts_fn=lambda: {
              "sampling": 1,
              "env": 0,
              "paused": 0,
          },
          meter_provider=self.provider,
      )
      self.addCleanup(metrics.unregister_inflight)
      collected = otel_testing.collect_metrics(self.reader)
      self.assertEqual(
          {
              attrs["state"]: val
              for val, _, attrs in collected["tunix.worker.vllm.requests"]
          },
          {"running": 8, "waiting": 6},
      )
      self.assertEqual(
          collected["tunix.worker.kv_cache_usage_ratio"],
          [(0.84, None, {"worker_id": "rollout-mp"})],
      )
      self.assertEqual(
          collected["tunix.worker.decode_tokens.total"],
          [(1750, None, {"worker_id": "rollout-mp"})],
      )
      self.assertEqual(
          collected["tunix.worker.vllm.preemptions.total"],
          [(3, None, {"worker_id": "rollout-mp"})],
      )

  def test_vllm_prometheus_reader_serializes_concurrent_collect_and_offset(
      self,
  ):
    @dataclasses.dataclass(frozen=True)
    class _Sample:
      name: str
      value: float

    @dataclasses.dataclass(frozen=True)
    class _Family:
      name: str
      samples: tuple[_Sample, ...]

    in_collect = threading.Event()
    release_first = threading.Event()
    overlap_detected = False
    active_calls = 0
    call_idx = 0

    def _collect():
      nonlocal active_calls, call_idx, overlap_detected
      active_calls += 1
      if active_calls > 1:
        overlap_detected = True
      idx = call_idx
      call_idx += 1
      if idx == 0:
        in_collect.set()
        release_first.wait(timeout=5.0)
      tokens = 100.0 if idx == 0 else 200.0
      active_calls -= 1
      return [
          _Family(
              "vllm:num_requests_running",
              (_Sample("vllm:num_requests_running", 1.0),),
          ),
          _Family(
              "vllm:num_requests_waiting",
              (_Sample("vllm:num_requests_waiting", 0.0),),
          ),
          _Family(
              "vllm:kv_cache_usage_perc",
              (_Sample("vllm:kv_cache_usage_perc", 0.5),),
          ),
          _Family(
              "vllm:generation_tokens",
              (_Sample("vllm:generation_tokens_total", tokens),),
          ),
          _Family(
              "vllm:num_preemptions",
              (
                  _Sample(
                      "vllm:num_preemptions_total", 1.0 if idx == 0 else 2.0
                  ),
              ),
          ),
      ]

    reader = otel_metrics.VllmPrometheusStatsReader(collect_fn=_collect)
    results: list[otel_metrics.VllmStatsSnapshot | None] = [None, None]

    def _run(slot: int) -> None:
      results[slot] = reader()

    t0 = threading.Thread(target=_run, args=(0,))
    t1 = threading.Thread(target=_run, args=(1,))
    t0.start()
    try:
      self.assertTrue(in_collect.wait(timeout=5.0))
      t1.start()
      # Give t1 a chance to contend on the lock before releasing t0.
      t1.join(timeout=0.05)
      self.assertTrue(t1.is_alive())
    finally:
      release_first.set()
      t0.join(timeout=5.0)
      if t1.is_alive() or t1.ident is not None:
        t1.join(timeout=5.0)

    self.assertFalse(overlap_detected)
    self.assertIsNotNone(results[0])
    self.assertIsNotNone(results[1])
    assert results[0] is not None and results[1] is not None
    self.assertEqual(results[0].decode_tokens_total, 100)
    self.assertEqual(results[1].decode_tokens_total, 200)
    self.assertEqual(results[0].preemptions_total, 1)
    self.assertEqual(results[1].preemptions_total, 2)


if __name__ == "__main__":
  absltest.main()
