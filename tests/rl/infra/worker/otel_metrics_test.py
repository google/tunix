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

from collections.abc import Iterable, Sequence
import sys
import threading
from unittest import mock

from absl.testing import absltest
from opentelemetry import metrics as otel_api
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.infra.worker import otel_metrics
from tunix.tests.rl import otel_testing


class _FakeRegistry:
  """Minimal `CollectorRegistry` stand-in recording `restricted_registry` calls."""

  def __init__(
      self, families: Sequence[otel_testing.FakePrometheusFamily] = ()
  ):
    self.families: list[otel_testing.FakePrometheusFamily] = list(families)
    self.requested_name_sets: list[frozenset[str]] = []

  def restricted_registry(
      self, names: Iterable[str]
  ) -> otel_testing.FakePrometheusCollector:
    wanted = frozenset(names)
    self.requested_name_sets.append(wanted)
    matched: list[otel_testing.FakePrometheusFamily] = []
    for fam in self.families:
      if any(s.name in wanted for s in fam.samples) or any(
          n == fam.name or n.startswith(f"{fam.name}_") for n in wanted
      ):
        matched.append(fam)
    return otel_testing.FakePrometheusCollector(matched)


def _vllm_families(
    *,
    running: Sequence[float] = (1.0,),
    waiting: Sequence[float] = (0.0,),
    kv: Sequence[float] = (0.5,),
    tokens: Sequence[float] = (10.0,),
    preemptions: Sequence[float] = (0.0,),
    include_created: bool = False,
) -> list[otel_testing.FakePrometheusFamily]:
  token_samples = tuple(
      otel_testing.FakePrometheusSample("vllm:generation_tokens_total", v)
      for v in tokens
  )
  preempt_samples = tuple(
      otel_testing.FakePrometheusSample("vllm:num_preemptions_total", v)
      for v in preemptions
  )
  if include_created:
    token_samples += (
        otel_testing.FakePrometheusSample(
            "vllm:generation_tokens_created", 1764790000.0
        ),
    )
    preempt_samples += (
        otel_testing.FakePrometheusSample(
            "vllm:num_preemptions_created", 1764790000.0
        ),
    )
  return [
      otel_testing.FakePrometheusFamily(
          "vllm:num_requests_running",
          tuple(
              otel_testing.FakePrometheusSample("vllm:num_requests_running", v)
              for v in running
          ),
      ),
      otel_testing.FakePrometheusFamily(
          "vllm:num_requests_waiting",
          tuple(
              otel_testing.FakePrometheusSample("vllm:num_requests_waiting", v)
              for v in waiting
          ),
      ),
      otel_testing.FakePrometheusFamily(
          "vllm:kv_cache_usage_perc",
          tuple(
              otel_testing.FakePrometheusSample("vllm:kv_cache_usage_perc", v)
              for v in kv
          ),
      ),
      otel_testing.FakePrometheusFamily(
          "vllm:generation_tokens", token_samples
      ),
      otel_testing.FakePrometheusFamily(
          "vllm:num_preemptions", preempt_samples
      ),
  ]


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

    def _build_trainer(mp):
      rec = otel_metrics.TrainerWorkerOtelMetrics(
          worker_id="trainer_0", meter_provider=mp
      )
      self.addCleanup(rec.close, wait=True)

    trainer_created = _created_instruments(_build_trainer)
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

  def test_rollout_vllm_metrics_emit_independent_absent_and_unregister(self):
    registry_w0 = _FakeRegistry([
        *_vllm_families(
            running=(5.0,),
            waiting=(3.0,),
            kv=(0.75,),
            tokens=(420.0,),
            preemptions=(0.0,),
        ),
        otel_testing.FakePrometheusFamily(
            "vllm:prompt_tokens_by_source",
            (
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_by_source_total",
                    900.0,
                    {"source": "local_compute"},
                ),
            ),
        ),
        otel_testing.FakePrometheusFamily(
            "vllm:prompt_tokens_cached",
            (
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_cached_total", 300.0
                ),
            ),
        ),
    ])
    w0 = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id="rollout_0",
        inflight_phase_counts_fn=lambda: {"sampling": 1, "env": 0, "paused": 0},
        meter_provider=self.provider,
        vllm_stats_reader=otel_metrics.VllmPrometheusStatsReader(
            registry=registry_w0
        ),
    )
    w1 = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id="rollout_vanilla",
        inflight_phase_counts_fn=lambda: {"sampling": 0, "env": 1, "paused": 0},
        meter_provider=self.provider,
        vllm_stats_reader=otel_metrics.VllmPrometheusStatsReader(
            registry=_FakeRegistry()
        ),
    )
    self.addCleanup(w0.unregister_inflight)
    self.addCleanup(w1.unregister_inflight)

    with self.assertNoLogs("opentelemetry", level="WARNING"):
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
    self.assertCountEqual(
        metrics["tunix.worker.prefill_tokens.total"],
        [
            (900, None, {"worker_id": "rollout_0", "source": "computed"}),
            (300, None, {"worker_id": "rollout_0", "source": "cached"}),
        ],
    )
    self.assertEqual(
        metrics["tunix.worker.vllm.preemptions.total"],
        [(0, None, {"worker_id": "rollout_0"})],
    )
    for name in (
        "tunix.worker.vllm.ttft.sum_sec",
        "tunix.worker.vllm.ttft.count",
        "tunix.worker.vllm.itl.sum_sec",
        "tunix.worker.vllm.itl.count",
    ):
      self.assertNotIn(name, metrics)

    # Unavailable vLLM metrics stay Absent independently while others stay live.
    registry_w0.families[:] = [
        f
        for f in registry_w0.families
        if f.name not in {"vllm:num_preemptions", "vllm:prompt_tokens_cached"}
    ]
    with self.assertNoLogs("opentelemetry", level="WARNING"):
      metrics_partial = otel_testing.collect_metrics(self.reader)
    self.assertNotIn("tunix.worker.prefill_tokens.total", metrics_partial)
    self.assertNotIn("tunix.worker.vllm.preemptions.total", metrics_partial)
    self.assertIn("tunix.worker.vllm.requests", metrics_partial)
    self.assertIn("tunix.worker.kv_cache_usage_ratio", metrics_partial)
    self.assertIn("tunix.worker.decode_tokens.total", metrics_partial)

    # Empty registry makes all vLLM metrics Absent while keeping
    # requests_inflight.
    registry_w0.families[:] = []
    with self.assertNoLogs("opentelemetry", level="WARNING"):
      metrics_absent = otel_testing.collect_metrics(self.reader)
    self.assertNotIn("tunix.worker.vllm.requests", metrics_absent)
    self.assertNotIn("tunix.worker.kv_cache_usage_ratio", metrics_absent)
    self.assertNotIn("tunix.worker.decode_tokens.total", metrics_absent)
    self.assertNotIn("tunix.worker.prefill_tokens.total", metrics_absent)
    self.assertNotIn("tunix.worker.vllm.preemptions.total", metrics_absent)
    self.assertIn("tunix.worker.requests_inflight", metrics_absent)

    # Unregistering detaches all observable instruments for that worker.
    registry_w0.families[:] = _vllm_families(
        running=(1.0,),
        waiting=(0.0,),
        kv=(0.1,),
        tokens=(500.0,),
        preemptions=(3.0,),
    )
    w0.unregister_inflight()
    metrics_after_stop = otel_testing.collect_metrics(self.reader)
    self.assertNotIn("tunix.worker.vllm.requests", metrics_after_stop)
    worker_ids = {
        attrs["worker_id"]
        for _, _, attrs in metrics_after_stop["tunix.worker.requests_inflight"]
    }
    self.assertEqual(worker_ids, {"rollout_vanilla"})

  def test_vllm_prometheus_reader_aggregates_dp_uses_restricted_registry_and_restart(
      self,
  ):
    registry = _FakeRegistry()
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)

    self.assertIsNone(reader.read_requests())
    self.assertIsNone(reader.read_kv_cache_usage_ratio())
    self.assertIsNone(reader.read_decode_tokens_total())
    self.assertIsNone(reader.read_preemptions_total())
    self.assertEqual(
        registry.requested_name_sets,
        [
            frozenset(
                {"vllm:num_requests_running", "vllm:num_requests_waiting"}
            ),
            frozenset({"vllm:kv_cache_usage_perc"}),
            frozenset({"vllm:generation_tokens_total"}),
            frozenset({"vllm:num_preemptions_total"}),
        ],
    )

    registry.families[:] = _vllm_families(
        running=(5.0, 3.0),
        waiting=(4.0, 3.0),
        kv=(0.84, 0.61),
        tokens=(1100.0, 650.0),
        preemptions=(2.0, 1.0),
        include_created=True,
    )
    self.assertEqual(reader.read_requests(), {"running": 8, "waiting": 7})
    self.assertEqual(reader.read_kv_cache_usage_ratio(), 0.84)
    self.assertEqual(reader.read_decode_tokens_total(), 1750)
    self.assertEqual(reader.read_preemptions_total(), 3)

    # Restart #1 and #2 keep monotonic counter offsets and preserve kv == 1.0.
    registry.families[:] = _vllm_families(
        running=(0.0,),
        waiting=(0.0,),
        kv=(1.0,),
        tokens=(40.0,),
        preemptions=(2.0,),
    )
    self.assertEqual(reader.read_requests(), {"running": 0, "waiting": 0})
    self.assertEqual(reader.read_kv_cache_usage_ratio(), 1.0)
    self.assertEqual(reader.read_decode_tokens_total(), 1790)
    self.assertEqual(reader.read_preemptions_total(), 5)

    registry.families[:] = _vllm_families(
        running=(1.0,),
        waiting=(0.0,),
        kv=(0.25,),
        tokens=(15.0,),
        preemptions=(1.0,),
    )
    self.assertEqual(reader.read_requests(), {"running": 1, "waiting": 0})
    self.assertEqual(reader.read_kv_cache_usage_ratio(), 0.25)
    self.assertEqual(reader.read_decode_tokens_total(), 1805)
    self.assertEqual(reader.read_preemptions_total(), 6)

  def test_vllm_prometheus_reader_degrades_only_invalid_instrument(self):
    registry = _FakeRegistry(
        _vllm_families(
            running=(4.0,),
            waiting=(2.0,),
            kv=(0.5,),
            tokens=(100.0,),
            preemptions=(5.0,),
        )
    )
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    self.assertEqual(reader.read_decode_tokens_total(), 100)
    self.assertEqual(reader.read_preemptions_total(), 5)

    for case, overrides in (
        ("nan_kv", {"kv": (float("nan"),)}),
        ("inf_kv", {"kv": (float("inf"),)}),
        ("gt_one_kv", {"kv": (1.25,)}),
        ("neg_kv", {"kv": (-0.1,)}),
        ("empty_kv", {"kv": ()}),
    ):
      with self.subTest(case=case):
        registry.families[:] = _vllm_families(
            running=(4.0,),
            waiting=(2.0,),
            tokens=(100.0,),
            preemptions=(5.0,),
            **overrides,
        )
        self.assertIsNone(reader.read_kv_cache_usage_ratio())
        self.assertEqual(reader.read_requests(), {"running": 4, "waiting": 2})
        self.assertEqual(reader.read_decode_tokens_total(), 100)
        self.assertEqual(reader.read_preemptions_total(), 5)

    for case, overrides in (
        ("neg_running", {"running": (-1.0,)}),
        ("neg_waiting", {"waiting": (-1.0,)}),
        ("empty_waiting", {"waiting": ()}),
    ):
      with self.subTest(case=case):
        registry.families[:] = _vllm_families(
            kv=(0.5,), tokens=(100.0,), preemptions=(5.0,), **overrides
        )
        self.assertIsNone(reader.read_requests())
        self.assertEqual(reader.read_kv_cache_usage_ratio(), 0.5)

    for case, bad_families in (
        ("neg_tokens", _vllm_families(tokens=(-5.0,), preemptions=(5.0,))),
        (
            "only_created_tokens",
            [
                *_vllm_families(tokens=(), preemptions=(5.0,))[:-2],
                otel_testing.FakePrometheusFamily(
                    "vllm:generation_tokens",
                    (
                        otel_testing.FakePrometheusSample(
                            "vllm:generation_tokens_created", 1764790000.0
                        ),
                    ),
                ),
                otel_testing.FakePrometheusFamily(
                    "vllm:num_preemptions",
                    (
                        otel_testing.FakePrometheusSample(
                            "vllm:num_preemptions_total", 5.0
                        ),
                    ),
                ),
            ],
        ),
    ):
      with self.subTest(case=case):
        registry.families[:] = bad_families
        self.assertIsNone(reader.read_decode_tokens_total())
        self.assertEqual(reader.read_preemptions_total(), 5)

    registry.families[:] = _vllm_families(tokens=(110.0,), preemptions=(-1.0,))
    self.assertIsNone(reader.read_preemptions_total())
    self.assertEqual(reader.read_decode_tokens_total(), 110)

    # Offsets remained intact after invalid counter scrapes.
    registry.families[:] = _vllm_families(tokens=(120.0,), preemptions=(7.0,))
    self.assertEqual(reader.read_decode_tokens_total(), 120)
    self.assertEqual(reader.read_preemptions_total(), 7)

  def test_vllm_prometheus_reader_reads_real_collector_registry(self):
    try:
      import prometheus_client  # pylint: disable=g-import-not-at-top
    except ImportError:
      self.skipTest("prometheus_client not installed")
    registry = prometheus_client.CollectorRegistry()
    running = prometheus_client.Gauge(
        "vllm:num_requests_running", "Running", ["engine"], registry=registry
    )
    waiting = prometheus_client.Gauge(
        "vllm:num_requests_waiting", "Waiting", ["engine"], registry=registry
    )
    kv_usage = prometheus_client.Gauge(
        "vllm:kv_cache_usage_perc", "KV", ["engine"], registry=registry
    )
    gen_tokens = prometheus_client.Counter(
        "vllm:generation_tokens", "Decode", ["engine"], registry=registry
    )
    preemptions = prometheus_client.Counter(
        "vllm:num_preemptions", "Preemptions", ["engine"], registry=registry
    )
    prompt_by_source = prometheus_client.Counter(
        "vllm:prompt_tokens_by_source",
        "Prompt by source",
        ["engine", "source"],
        registry=registry,
    )
    prompt_cached = prometheus_client.Counter(
        "vllm:prompt_tokens_cached",
        "Cached prompt",
        ["engine"],
        registry=registry,
    )
    ttft = prometheus_client.Histogram(
        "vllm:time_to_first_token_seconds",
        "TTFT",
        ["engine"],
        registry=registry,
    )
    itl = prometheus_client.Histogram(
        "vllm:inter_token_latency_seconds",
        "ITL",
        ["engine"],
        registry=registry,
    )
    prometheus_client.Histogram(
        "vllm:e2e_request_latency_seconds", "Unrelated", registry=registry
    ).observe(0.2)

    running.labels(engine="0").set(5)
    running.labels(engine="1").set(3)
    waiting.labels(engine="0").set(4)
    waiting.labels(engine="1").set(2)
    kv_usage.labels(engine="0").set(0.62)
    kv_usage.labels(engine="1").set(0.84)
    gen_tokens.labels(engine="0").inc(1100)
    gen_tokens.labels(engine="1").inc(650)
    preemptions.labels(engine="0").inc(2)
    preemptions.labels(engine="1").inc(1)
    prompt_by_source.labels(engine="0", source="local_compute").inc(900)
    prompt_by_source.labels(engine="1", source="local_compute").inc(400)
    prompt_by_source.labels(engine="0", source="local_cache_hit").inc(350)
    prompt_cached.labels(engine="0").inc(350)
    prompt_cached.labels(engine="1").inc(100)
    ttft.labels(engine="0").observe(0.15)
    ttft.labels(engine="0").observe(0.25)
    ttft.labels(engine="1").observe(0.4)
    itl.labels(engine="0").observe(0.02)
    itl.labels(engine="1").observe(0.03)
    itl.labels(engine="1").observe(0.05)

    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    self.assertEqual(reader.read_requests(), {"running": 8, "waiting": 6})
    self.assertEqual(reader.read_kv_cache_usage_ratio(), 0.84)
    self.assertEqual(reader.read_decode_tokens_total(), 1750)
    self.assertEqual(
        reader.read_prefill_tokens(), {"computed": 1300, "cached": 450}
    )
    self.assertEqual(reader.read_preemptions_total(), 3)
    ttft_totals = reader.read_ttft_totals()
    itl_totals = reader.read_itl_totals()
    self.assertIsNotNone(ttft_totals)
    self.assertIsNotNone(itl_totals)
    self.assertAlmostEqual(ttft_totals[0], 0.8)
    self.assertEqual(ttft_totals[1], 3)
    self.assertAlmostEqual(itl_totals[0], 0.1)
    self.assertEqual(itl_totals[1], 3)

  def test_default_prometheus_registry_returns_none_when_package_missing(self):
    reader = otel_metrics.VllmPrometheusStatsReader()
    with mock.patch.dict(sys.modules, {"prometheus_client": None}):
      self.assertIsNone(reader.read_requests())
      self.assertIsNone(reader.read_kv_cache_usage_ratio())
      self.assertIsNone(reader.read_decode_tokens_total())
      self.assertIsNone(reader.read_prefill_tokens())
      self.assertIsNone(reader.read_preemptions_total())
      self.assertIsNone(reader.read_ttft_totals())
      self.assertIsNone(reader.read_itl_totals())

  def test_vllm_prefill_tokens_dp_aggregation_restricted_scrape_and_restart(
      self,
  ):
    registry = _FakeRegistry([
        *_vllm_families(),
        otel_testing.FakePrometheusFamily(
            "vllm:prompt_tokens_by_source",
            (
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_by_source_total",
                    900.0,
                    {"engine": "0", "source": "local_compute"},
                ),
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_by_source_total",
                    400.0,
                    {"engine": "1", "source": "local_compute"},
                ),
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_by_source_total",
                    350.0,
                    {"engine": "0", "source": "local_cache_hit"},
                ),
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_by_source_created",
                    1764790000.0,
                    {"engine": "0", "source": "local_compute"},
                ),
            ),
        ),
        otel_testing.FakePrometheusFamily(
            "vllm:prompt_tokens_cached",
            (
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_cached_total", 350.0
                ),
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_cached_total", 100.0
                ),
                otel_testing.FakePrometheusSample(
                    "vllm:prompt_tokens_cached_created", 1764790000.0
                ),
            ),
        ),
    ])
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    self.assertEqual(
        reader.read_prefill_tokens(), {"computed": 1300, "cached": 450}
    )
    self.assertEqual(
        registry.requested_name_sets,
        [
            frozenset({
                "vllm:prompt_tokens_by_source_total",
                "vllm:prompt_tokens_cached_total",
            })
        ],
    )

    for raw_comp, raw_cached, expected in (
        (200.0, 80.0, {"computed": 1500, "cached": 530}),
        (50.0, 20.0, {"computed": 1550, "cached": 550}),
    ):
      registry.families[:] = [
          otel_testing.FakePrometheusFamily(
              "vllm:prompt_tokens_by_source",
              (
                  otel_testing.FakePrometheusSample(
                      "vllm:prompt_tokens_by_source_total",
                      raw_comp,
                      {"source": "local_compute"},
                  ),
              ),
          ),
          otel_testing.FakePrometheusFamily(
              "vllm:prompt_tokens_cached",
              (
                  otel_testing.FakePrometheusSample(
                      "vllm:prompt_tokens_cached_total", raw_cached
                  ),
              ),
          ),
      ]
      self.assertEqual(reader.read_prefill_tokens(), expected)

  def test_vllm_prefill_tokens_optional_degradation_preserves_offsets(self):
    def _prefill_families(
        computed: float | None,
        cached: float | None,
        *,
        source_label: str = "local_compute",
    ) -> list[otel_testing.FakePrometheusFamily]:
      fams: list[otel_testing.FakePrometheusFamily] = []
      if computed is not None:
        fams.append(
            otel_testing.FakePrometheusFamily(
                "vllm:prompt_tokens_by_source",
                (
                    otel_testing.FakePrometheusSample(
                        "vllm:prompt_tokens_by_source_total",
                        computed,
                        {"source": source_label},
                    ),
                ),
            )
        )
      if cached is not None:
        fams.append(
            otel_testing.FakePrometheusFamily(
                "vllm:prompt_tokens_cached",
                (
                    otel_testing.FakePrometheusSample(
                        "vllm:prompt_tokens_cached_total", cached
                    ),
                ),
            )
        )
      return fams

    registry = _FakeRegistry([
        *_vllm_families(running=(2.0,)),
        *_prefill_families(50.0, 20.0),
    ])
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    self.assertEqual(
        reader.read_prefill_tokens(), {"computed": 50, "cached": 20}
    )

    for case, extra in (
        ("missing_both", []),
        ("missing_by_source_family", _prefill_families(None, 10.0)),
        ("missing_cached_family", _prefill_families(10.0, None)),
        (
            "missing_local_compute_label",
            _prefill_families(10.0, 10.0, source_label="local_cache_hit"),
        ),
        ("negative_cached", _prefill_families(10.0, -1.0)),
        ("nan_computed", _prefill_families(float("nan"), 5.0)),
    ):
      with self.subTest(case=case):
        registry.families[:] = [*_vllm_families(running=(2.0,)), *extra]
        self.assertIsNone(reader.read_prefill_tokens())
        self.assertEqual(reader.read_requests(), {"running": 2, "waiting": 0})

    # Partial/invalid scrapes above (including raw values below the last valid
    # scrape: 10.0 < 50.0 and 5.0 < 20.0) must not mutate either offset.
    registry.families[:] = [
        *_vllm_families(running=(2.0,)),
        *_prefill_families(60.0, 25.0),
    ]
    self.assertEqual(
        reader.read_prefill_tokens(), {"computed": 60, "cached": 25}
    )

  def test_vllm_prometheus_reader_serializes_concurrent_counter_reads(self):
    in_collect = threading.Event()
    release_first = threading.Event()
    overlap_detected = False
    active_calls = 0
    call_idx = 0

    class _BlockingRegistry:

      def restricted_registry(self, names: Iterable[str]):
        del names
        return self

      def collect(self):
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
            otel_testing.FakePrometheusFamily(
                "vllm:generation_tokens",
                (
                    otel_testing.FakePrometheusSample(
                        "vllm:generation_tokens_total", tokens
                    ),
                ),
            )
        ]

    reader = otel_metrics.VllmPrometheusStatsReader(
        registry=_BlockingRegistry()
    )
    results: list[int | None] = [None, None]

    def _run(slot: int) -> None:
      results[slot] = reader.read_decode_tokens_total()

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
    self.assertEqual(results, [100, 200])

  @staticmethod
  def _perf_families(
      flops: tuple[float, ...] | None = None,
      read_bytes: tuple[float, ...] | None = None,
      write_bytes: tuple[float, ...] | None = None,
  ) -> list[otel_testing.FakePrometheusFamily]:
    fams: list[otel_testing.FakePrometheusFamily] = []
    for base, values in (
        ("vllm:estimated_flops_per_gpu", flops),
        ("vllm:estimated_read_bytes_per_gpu", read_bytes),
        ("vllm:estimated_write_bytes_per_gpu", write_bytes),
    ):
      if values is not None:
        fams.append(
            otel_testing.FakePrometheusFamily(
                base,
                tuple(
                    otel_testing.FakePrometheusSample(
                        f"{base}_total", val, {"engine": str(i)}
                    )
                    for i, val in enumerate(values)
                ),
            )
        )
    return fams

  def test_vllm_prometheus_reader_perf_metrics_absent_gate_and_single_rank(
      self,
  ):
    registry = _FakeRegistry([])
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    self.assertIsNone(reader.read_flops_per_chip_total())
    self.assertIsNone(reader.read_memory_bytes_per_chip())

    # Initial zero counters (enable_mfu_metrics=False) stay Absent.
    registry.families[:] = self._perf_families(
        flops=(0.0,), read_bytes=(0.0,), write_bytes=(0.0,)
    )
    self.assertIsNone(reader.read_flops_per_chip_total())
    self.assertIsNone(reader.read_memory_bytes_per_chip())

    # Independent gates and single-rank (K=1) mean: non-zero read with zero
    # write activates both memory directions while flops stays Absent.
    registry.families[:] = self._perf_families(
        flops=(0.0,), read_bytes=(5.0,), write_bytes=(0.0,)
    )
    self.assertIsNone(reader.read_flops_per_chip_total())
    self.assertEqual(
        reader.read_memory_bytes_per_chip(), {"read": 5.0, "write": 0.0}
    )
    # Re-check flops after memory activates to verify independent gates.
    self.assertIsNone(reader.read_flops_per_chip_total())

    registry.families[:] = self._perf_families(
        flops=(3.0,), read_bytes=(5.0,), write_bytes=(1.0,)
    )
    self.assertEqual(reader.read_flops_per_chip_total(), 3.0)
    self.assertEqual(
        reader.read_memory_bytes_per_chip(), {"read": 5.0, "write": 1.0}
    )

    # Write-only activation (read=0.0, write>0) also opens the memory gate
    # while keeping flops Absent.
    write_only_registry = _FakeRegistry(
        self._perf_families(flops=(0.0,), read_bytes=(0.0,), write_bytes=(0.0,))
    )
    write_only_reader = otel_metrics.VllmPrometheusStatsReader(
        registry=write_only_registry
    )
    self.assertIsNone(write_only_reader.read_memory_bytes_per_chip())
    write_only_registry.families[:] = self._perf_families(
        flops=(0.0,), read_bytes=(0.0,), write_bytes=(2.0,)
    )
    self.assertIsNone(write_only_reader.read_flops_per_chip_total())
    self.assertEqual(
        write_only_reader.read_memory_bytes_per_chip(),
        {"read": 0.0, "write": 2.0},
    )
    self.assertIsNone(write_only_reader.read_flops_per_chip_total())

  def test_vllm_prometheus_reader_perf_metrics_dp_mean_and_float_above_int64(
      self,
  ):
    huge = 1.0e20
    registry = _FakeRegistry(
        self._perf_families(
            flops=(huge, huge * 3.0),
            read_bytes=(1.0e12, 3.0e12),
            write_bytes=(2.0e10, 6.0e10),
        )
    )
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    flops = reader.read_flops_per_chip_total()
    self.assertIsInstance(flops, float)
    self.assertEqual(flops, 2.0e20)
    mem = reader.read_memory_bytes_per_chip()
    self.assertIsInstance(mem, dict)
    self.assertIsInstance(mem["read"], float)
    self.assertIsInstance(mem["write"], float)
    self.assertEqual(mem, {"read": 2.0e12, "write": 4.0e10})

  def test_vllm_prometheus_reader_perf_metrics_restart_and_invalid_scrapes(
      self,
  ):
    registry = _FakeRegistry(
        self._perf_families(
            flops=(1.0e20, 3.0e20),
            read_bytes=(1.0e12, 3.0e12),
            write_bytes=(2.0e10, 6.0e10),
        )
    )
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    self.assertEqual(reader.read_flops_per_chip_total(), 2.0e20)
    self.assertEqual(
        reader.read_memory_bytes_per_chip(),
        {"read": 2.0e12, "write": 4.0e10},
    )

    # Partial/invalid scrapes degrade to Absent without mutating offsets.
    for case, fams, read_fn in (
        (
            "nan_flops",
            self._perf_families(
                flops=(float("nan"),), read_bytes=(1.0,), write_bytes=(1.0,)
            ),
            reader.read_flops_per_chip_total,
        ),
        (
            "neg_read",
            self._perf_families(
                flops=(1.0,), read_bytes=(-1.0,), write_bytes=(1.0,)
            ),
            reader.read_memory_bytes_per_chip,
        ),
        (
            "missing_write",
            self._perf_families(
                flops=(1.0,), read_bytes=(1.0,), write_bytes=None
            ),
            reader.read_memory_bytes_per_chip,
        ),
    ):
      with self.subTest(case=case):
        registry.families[:] = fams
        self.assertIsNone(read_fn())

    # Engine restart resets counters to 0.0, then increments again: reader stays
    # active (not Absent) and preserves monotonicity.
    registry.families[:] = self._perf_families(
        flops=(0.0, 0.0), read_bytes=(0.0, 0.0), write_bytes=(0.0, 0.0)
    )
    self.assertEqual(reader.read_flops_per_chip_total(), 2.0e20)
    self.assertEqual(
        reader.read_memory_bytes_per_chip(),
        {"read": 2.0e12, "write": 4.0e10},
    )

    registry.families[:] = self._perf_families(
        flops=(5.0e19, 5.0e19),
        read_bytes=(5.0e11, 5.0e11),
        write_bytes=(1.0e10, 1.0e10),
    )
    self.assertEqual(reader.read_flops_per_chip_total(), 2.5e20)
    self.assertEqual(
        reader.read_memory_bytes_per_chip(),
        {"read": 2.5e12, "write": 5.0e10},
    )

  def test_vllm_prometheus_reader_latency_counters_dp_sum_absent_and_restart(
      self,
  ):
    def _latency_families(
        *,
        ttft_sum: Sequence[float] | None = None,
        ttft_count: Sequence[float] | None = None,
        itl_sum: Sequence[float] | None = None,
        itl_count: Sequence[float] | None = None,
    ) -> list[otel_testing.FakePrometheusFamily]:
      fams: list[otel_testing.FakePrometheusFamily] = []
      ttft_samples = tuple(
          otel_testing.FakePrometheusSample(
              "vllm:time_to_first_token_seconds_sum", v
          )
          for v in ttft_sum or ()
      ) + tuple(
          otel_testing.FakePrometheusSample(
              "vllm:time_to_first_token_seconds_count", v
          )
          for v in ttft_count or ()
      )
      if ttft_samples:
        fams.append(
            otel_testing.FakePrometheusFamily(
                "vllm:time_to_first_token_seconds", ttft_samples
            )
        )
      itl_samples = tuple(
          otel_testing.FakePrometheusSample(
              "vllm:inter_token_latency_seconds_sum", v
          )
          for v in itl_sum or ()
      ) + tuple(
          otel_testing.FakePrometheusSample(
              "vllm:inter_token_latency_seconds_count", v
          )
          for v in itl_count or ()
      )
      if itl_samples:
        fams.append(
            otel_testing.FakePrometheusFamily(
                "vllm:inter_token_latency_seconds", itl_samples
            )
        )
      return fams

    registry = _FakeRegistry([])
    reader = otel_metrics.VllmPrometheusStatsReader(registry=registry)
    self.assertIsNone(reader.read_ttft_totals())
    self.assertIsNone(reader.read_itl_totals())

    # Initial zero histogram samples emit (0.0, 0) (always-on when log_stats is
    # enabled, matching decode/preemption counters).
    registry.families[:] = _latency_families(
        ttft_sum=(0.0,), ttft_count=(0.0,), itl_sum=(0.0,), itl_count=(0.0,)
    )
    ttft_zero = reader.read_ttft_totals()
    itl_zero = reader.read_itl_totals()
    self.assertEqual(ttft_zero, (0.0, 0))
    self.assertIsInstance(ttft_zero[0], float)
    self.assertIsInstance(ttft_zero[1], int)
    self.assertEqual(itl_zero, (0.0, 0))

    # DP sum across engines and paired restricted_registry scoping.
    registry.requested_name_sets.clear()
    registry.families[:] = _latency_families(
        ttft_sum=(0.5, 0.25),
        ttft_count=(2.0, 1.0),
        itl_sum=(0.12, 0.08),
        itl_count=(6.0, 4.0),
    )
    ttft_dp = reader.read_ttft_totals()
    itl_dp = reader.read_itl_totals()
    self.assertAlmostEqual(ttft_dp[0], 0.75)
    self.assertEqual(ttft_dp[1], 3)
    self.assertAlmostEqual(itl_dp[0], 0.20)
    self.assertEqual(itl_dp[1], 10)
    self.assertEqual(
        registry.requested_name_sets,
        [
            frozenset({
                "vllm:time_to_first_token_seconds_sum",
                "vllm:time_to_first_token_seconds_count",
            }),
            frozenset({
                "vllm:inter_token_latency_seconds_sum",
                "vllm:inter_token_latency_seconds_count",
            }),
        ],
    )

    # Invalid / missing sample degrades the whole pair to None without mutating
    # offsets (perturbed partner values detect premature writes), while the
    # other histogram stays live.
    for case, fams, expect_ttft_none, expect_itl_none in (
        (
            "nan_ttft_sum",
            _latency_families(
                ttft_sum=(float("nan"),),
                ttft_count=(1.0,),
                itl_sum=(0.20,),
                itl_count=(10.0,),
            ),
            True,
            False,
        ),
        (
            "neg_ttft_sum",
            _latency_families(
                ttft_sum=(-0.01,),
                ttft_count=(1.0,),
                itl_sum=(0.20,),
                itl_count=(10.0,),
            ),
            True,
            False,
        ),
        (
            "missing_itl_count",
            _latency_families(
                ttft_sum=(0.75,),
                ttft_count=(3.0,),
                itl_sum=(9.99,),
                itl_count=None,
            ),
            False,
            True,
        ),
    ):
      with self.subTest(case=case):
        registry.families[:] = fams
        self.assertEqual(reader.read_ttft_totals() is None, expect_ttft_none)
        self.assertEqual(reader.read_itl_totals() is None, expect_itl_none)

    # Backward wall-clock NTP step lowers raw_sum while raw_count grows: hold
    # sum flat at its high-water mark (no spurious restart jump), then recover
    # once raw_sum rises past it.
    registry.families[:] = _latency_families(
        ttft_sum=(0.55,), ttft_count=(4.0,)
    )
    ttft_ntp = reader.read_ttft_totals()
    self.assertAlmostEqual(ttft_ntp[0], 0.75)
    self.assertEqual(ttft_ntp[1], 4)

    registry.families[:] = _latency_families(
        ttft_sum=(0.90,), ttft_count=(5.0,)
    )
    ttft_recovered = reader.read_ttft_totals()
    self.assertAlmostEqual(ttft_recovered[0], 0.90)
    self.assertEqual(ttft_recovered[1], 5)

    # Restart while raw_sum is depressed banks the high-water mark (0.90), not
    # the depressed raw_sum (0.60), preserving monotonicity.
    registry.families[:] = _latency_families(
        ttft_sum=(0.60,), ttft_count=(6.0,)
    )
    self.assertAlmostEqual(reader.read_ttft_totals()[0], 0.90)
    registry.families[:] = _latency_families(
        ttft_sum=(0.15,), ttft_count=(1.0,)
    )
    ttft_post = reader.read_ttft_totals()
    self.assertAlmostEqual(ttft_post[0], 1.05)
    self.assertEqual(ttft_post[1], 7)

    # Unscraped tail observed on the first callback right before a restart is
    # banked for both sum and count, so the second callback after restart stays
    # consistent without an offset tear.
    registry.families[:] = _latency_families(itl_sum=(1.50,), itl_count=(50.0,))
    itl_before = reader.read_itl_totals()
    self.assertAlmostEqual(itl_before[0], 1.50)
    self.assertEqual(itl_before[1], 50)
    registry.families[:] = _latency_families(itl_sum=(0.05,), itl_count=(2.0,))
    itl_after = reader.read_itl_totals()
    self.assertAlmostEqual(itl_after[0], 1.55)
    self.assertEqual(itl_after[1], 52)
    # A second restart verifies offsets accumulate (`+=`) rather than overwrite.
    registry.families[:] = _latency_families(itl_sum=(0.02,), itl_count=(1.0,))
    itl_after_second = reader.read_itl_totals()
    self.assertAlmostEqual(itl_after_second[0], 1.57)
    self.assertEqual(itl_after_second[1], 53)


class TrainerWorkerOtelMetricsDeviceDurationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_metrics_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_async_fwd_bwd_records_device_duration_chains_hooks_and_skips_errors(
      self,
  ):
    now = [10.0]
    rec = otel_metrics.TrainerWorkerOtelMetrics(
        worker_id="trainer_dev_0",
        meter_provider=self.provider,
        idle_clock=lambda: now[0],
    )
    self.addCleanup(rec.close, wait=True)
    rec.reset_idle()

    mb0_gate = threading.Event()
    mb1_gate = threading.Event()
    observed_starts: list[float] = []
    observed_windows: list[float] = []

    def _wait_mb0() -> None:
      mb0_gate.wait(timeout=5.0)
      now[0] = 10.7

    def _wait_mb1() -> None:
      mb1_gate.wait(timeout=5.0)
      now[0] = 11.2

    def _wait_mb2_no_callback() -> None:
      now[0] = 11.4

    with self.assertNoLogs(
        otel_metrics.device_idle_tracker.__name__, level="WARNING"
    ):
      now[0] = 10.2
      with rec.track_rpc(phase="fwd_bwd") as set_wait:
        set_wait(
            _wait_mb0,
            on_start=observed_starts.append,
            on_done=lambda w: observed_windows.append(w.duration_s),
        )

      now[0] = 10.205
      with rec.track_rpc(phase="fwd_bwd") as set_wait:
        set_wait(
            _wait_mb1,
            on_start=observed_starts.append,
            on_done=lambda w: observed_windows.append(w.duration_s),
        )

      # Succeeding async microbatch with `on_done=None` must not log a callback
      # failure on the observer thread.
      now[0] = 10.21
      with rec.track_rpc(phase="fwd_bwd") as set_wait:
        set_wait(_wait_mb2_no_callback)

      # Sync fallback (`set_wait` not called) must not record `fwd_bwd_device`.
      with rec.track_rpc(phase="fwd_bwd"):
        pass

      mb0_gate.set()
      mb1_gate.set()
      rec.complete_step_and_flush_waits()

      # Failed and short-circuited async tokens must not record `fwd_bwd_device`
      # and must not raise inside `_chained_on_done` when `on_done` is None.
      now[0] = 12.0

      def _failing_wait() -> None:
        now[0] = 12.3
        raise RuntimeError("device fault")

      with rec.track_rpc(phase="fwd_bwd") as set_wait:
        set_wait(_failing_wait)
      with rec.track_rpc(phase="fwd_bwd") as set_wait:
        set_wait(lambda: None)
      with self.assertRaisesRegex(RuntimeError, "device fault"):
        rec.complete_step_and_flush_waits()

    metrics = otel_testing.collect_metrics(self.reader)
    by_phase = {
        attrs["phase"]: (val, cnt, attrs)
        for val, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertEqual(by_phase["fwd_bwd"][1], 6)
    self.assertEqual(by_phase["fwd_bwd_device"][1], 3)
    self.assertAlmostEqual(by_phase["fwd_bwd_device"][0], 1.2, places=5)
    self.assertEqual(
        by_phase["fwd_bwd_device"][2],
        {"worker_id": "trainer_dev_0", "phase": "fwd_bwd_device"},
    )
    self.assertEqual([round(s, 3) for s in observed_starts], [10.2, 10.7])
    self.assertEqual([round(d, 3) for d in observed_windows], [0.5, 0.5])

  def test_track_rpc_skips_wrapping_for_sync_phases(self):
    rec = otel_metrics.TrainerWorkerOtelMetrics(
        worker_id="trainer_sync_phase",
        meter_provider=self.provider,
    )
    self.addCleanup(rec.close, wait=True)
    with mock.patch.object(
        rec, "_wrap_device_wait_setter", wraps=rec._wrap_device_wait_setter
    ) as wrap_spy:
      with rec.track_rpc(phase="optimizer_step"):
        pass
    wrap_spy.assert_not_called()

  def test_metric_record_error_still_invokes_downstream_on_done(self):
    rec = otel_metrics.TrainerWorkerOtelMetrics(
        worker_id="trainer_err_hook",
        meter_provider=self.provider,
    )
    self.addCleanup(rec.close, wait=True)
    rec.reset_idle()

    orig_record = rec._step_duration.record  # pylint: disable=protected-access

    def _fail_device_record(value: float, **attrs: str) -> None:
      if attrs.get("phase") == "fwd_bwd_device":
        raise RuntimeError("metric backend boom")
      orig_record(value, **attrs)

    observed: list[otel_metrics.device_idle_tracker.DeviceWindow] = []
    with (
        mock.patch.object(
            rec._step_duration,  # pylint: disable=protected-access
            "record",
            side_effect=_fail_device_record,
        ),
        self.assertLogs(
            otel_metrics.device_idle_tracker.__name__, level="WARNING"
        ),
    ):
      with rec.track_rpc(phase="fwd_bwd") as set_wait:
        set_wait(lambda: None, on_done=observed.append)
      rec.complete_step_and_flush_waits()

    self.assertLen(observed, 1)
    self.assertTrue(observed[0].ok)
    self.assertTrue(observed[0].device_tracked)

  def test_post_close_rejected_handoff_skips_device_metric_and_runs_on_done(
      self,
  ):
    rec = otel_metrics.TrainerWorkerOtelMetrics(
        worker_id="trainer_post_close",
        meter_provider=self.provider,
    )
    rec.reset_idle()
    rec.close(wait=True)

    observed: list[otel_metrics.device_idle_tracker.DeviceWindow] = []
    with self.assertNoLogs(
        otel_metrics.device_idle_tracker.__name__, level="WARNING"
    ):
      with rec.track_rpc(phase="fwd_bwd") as set_wait:
        set_wait(lambda: None, on_done=observed.append)

    self.assertLen(observed, 1)
    self.assertTrue(observed[0].ok)
    self.assertFalse(observed[0].device_tracked)
    metrics = otel_testing.collect_metrics(self.reader)
    by_phase = {
        attrs["phase"]: cnt
        for _, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertEqual(by_phase, {"fwd_bwd": 1})


if __name__ == "__main__":
  absltest.main()
