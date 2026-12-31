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

"""Integration tests for vLLM V1 StatLoggerManager -> RolloutWorker OTel."""

import types

from absl.testing import absltest
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl.infra.worker import otel_metrics
from tunix.tests.rl import otel_testing
from tunix.tests.rl import vllm_testing

vllm_testing.prepare_vllm_import()

from vllm.v1.metrics import loggers as vllm_loggers  # pylint: disable=g-import-not-at-top
from vllm.v1.metrics import perf as vllm_perf  # pylint: disable=g-import-not-at-top
from vllm.v1.metrics import prometheus as vllm_prometheus  # pylint: disable=g-import-not-at-top
from vllm.v1.metrics import stats as vllm_stats  # pylint: disable=g-import-not-at-top


class VllmOtelIntegrationTest(absltest.TestCase):

  def test_prometheus_reader_and_rollout_otel_integrate_with_stat_logger(self):
    self.addCleanup(vllm_prometheus.unregister_vllm_metrics)
    vllm_prometheus.unregister_vllm_metrics()

    vllm_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            served_model_name="test-model",
            max_model_len=2048,
            is_diffusion=False,
        ),
        observability_config=types.SimpleNamespace(
            show_hidden_metrics=False,
            kv_cache_metrics=False,
            custom_histogram_buckets=None,
            # PrometheusStatLogger.record() records any
            # SchedulerStats.perf_stats; only the Scheduler gates on this flag.
            enable_mfu_metrics=False,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        cache_config=types.SimpleNamespace(
            metrics_info=lambda: {"block_size": "16"}
        ),
        watermark_config=None,
        lora_config=None,
        parallel_config=types.SimpleNamespace(
            data_parallel_size=2,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
        ),
    )

    reader = otel_metrics.VllmPrometheusStatsReader()
    # Before vLLM creates StatLoggerManager, Prometheus metrics are Absent.
    self.assertIsNone(reader.read_requests())
    self.assertIsNone(reader.read_kv_cache_usage_ratio())
    self.assertIsNone(reader.read_decode_tokens_total())
    self.assertIsNone(reader.read_prefill_tokens())
    self.assertIsNone(reader.read_preemptions_total())
    self.assertIsNone(reader.read_flops_per_chip_total())
    self.assertIsNone(reader.read_memory_bytes_per_chip())
    self.assertIsNone(reader.read_ttft_totals())
    self.assertIsNone(reader.read_itl_totals())

    manager = vllm_loggers.StatLoggerManager(
        vllm_config=vllm_cfg,  # type: ignore[arg-type]
        engine_idxs=[0, 1],
        enable_default_loggers=False,
    )
    manager.log_engine_initialized()
    self.assertEqual(reader.read_requests(), {"running": 0, "waiting": 0})
    self.assertEqual(reader.read_kv_cache_usage_ratio(), 0.0)
    self.assertEqual(reader.read_decode_tokens_total(), 0)
    self.assertEqual(reader.read_prefill_tokens(), {"computed": 0, "cached": 0})
    self.assertEqual(reader.read_preemptions_total(), 0)
    # PerfMetricsProm initializes to 0.0 even when enable_mfu_metrics=False;
    # stay Absent until non-zero perf_stats arrive.
    self.assertIsNone(reader.read_flops_per_chip_total())
    self.assertIsNone(reader.read_memory_bytes_per_chip())
    self.assertEqual(reader.read_ttft_totals(), (0.0, 0))
    self.assertEqual(reader.read_itl_totals(), (0.0, 0))

    iter0 = vllm_stats.IterationStats()
    iter0.num_generation_tokens = 1100
    iter0.num_preempted_reqs = 2
    iter0.prompt_token_stats.computed = 900
    iter0.prompt_token_stats.local_cache_hit = 300
    iter0.prompt_token_stats.external_kv_transfer = 50
    iter0.prompt_token_stats.cached_tokens = 350
    iter0.prompt_token_stats.total = 1250
    iter0.time_to_first_tokens_iter = [0.2, 0.3]
    iter0.inter_token_latencies_iter = [0.02, 0.03]
    manager.record(
        scheduler_stats=vllm_stats.SchedulerStats(
            num_running_reqs=5,
            num_waiting_reqs=3,
            num_skipped_waiting_reqs=1,
            kv_cache_usage=0.84,
            perf_stats=vllm_perf.PerfStats(
                num_flops_per_gpu=600_000_000_000,
                num_read_bytes_per_gpu=80_000_000_000,
                num_write_bytes_per_gpu=400_000_000,
            ),
        ),
        iteration_stats=iter0,
        engine_idx=0,
    )
    iter1 = vllm_stats.IterationStats()
    iter1.num_generation_tokens = 650
    iter1.num_preempted_reqs = 1
    iter1.prompt_token_stats.computed = 400
    iter1.prompt_token_stats.local_cache_hit = 100
    iter1.prompt_token_stats.cached_tokens = 100
    iter1.prompt_token_stats.total = 500
    iter1.time_to_first_tokens_iter = [0.5]
    iter1.inter_token_latencies_iter = [0.05, 0.06]
    manager.record(
        scheduler_stats=vllm_stats.SchedulerStats(
            num_running_reqs=3,
            num_waiting_reqs=3,
            num_skipped_waiting_reqs=0,
            kv_cache_usage=0.61,
            perf_stats=vllm_perf.PerfStats(
                num_flops_per_gpu=400_000_000_000,
                num_read_bytes_per_gpu=40_000_000_000,
                num_write_bytes_per_gpu=200_000_000,
            ),
        ),
        iteration_stats=iter1,
        engine_idx=1,
    )
    self.assertEqual(reader.read_requests(), {"running": 8, "waiting": 7})
    self.assertEqual(reader.read_kv_cache_usage_ratio(), 0.84)
    self.assertEqual(reader.read_decode_tokens_total(), 1750)
    self.assertEqual(
        reader.read_prefill_tokens(), {"computed": 1300, "cached": 450}
    )
    self.assertEqual(reader.read_preemptions_total(), 3)
    self.assertEqual(reader.read_flops_per_chip_total(), 500_000_000_000.0)
    self.assertEqual(
        reader.read_memory_bytes_per_chip(),
        {"read": 60_000_000_000.0, "write": 300_000_000.0},
    )
    ttft_totals = reader.read_ttft_totals()
    itl_totals = reader.read_itl_totals()
    self.assertAlmostEqual(ttft_totals[0], 1.0)
    self.assertEqual(ttft_totals[1], 3)
    self.assertAlmostEqual(itl_totals[0], 0.16)
    self.assertEqual(itl_totals[1], 4)

    # Verify default `RolloutWorkerOtelMetrics` wiring (without passing
    # `vllm_stats_reader`) emits all eleven vLLM OTel instruments end-to-end
    # from the live Prometheus registry populated by `StatLoggerManager`.
    otel_reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[otel_reader])
    self.addCleanup(provider.shutdown)
    worker_otel = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id="rollout-vllm",
        inflight_phase_counts_fn=lambda: {
            "sampling": 8,
            "env": 0,
            "paused": 0,
        },
        meter_provider=provider,
    )
    self.addCleanup(worker_otel.unregister_inflight)
    collected = otel_testing.collect_metrics(otel_reader)
    self.assertEqual(
        {
            attrs["state"]: val
            for val, _, attrs in collected["tunix.worker.vllm.requests"]
        },
        {"running": 8, "waiting": 7},
    )
    self.assertEqual(
        collected["tunix.worker.kv_cache_usage_ratio"],
        [(0.84, None, {"worker_id": "rollout-vllm"})],
    )
    self.assertEqual(
        collected["tunix.worker.decode_tokens.total"],
        [(1750, None, {"worker_id": "rollout-vllm"})],
    )
    self.assertEqual(
        {
            attrs["source"]: val
            for val, _, attrs in collected["tunix.worker.prefill_tokens.total"]
        },
        {"computed": 1300, "cached": 450},
    )
    self.assertEqual(
        collected["tunix.worker.vllm.preemptions.total"],
        [(3, None, {"worker_id": "rollout-vllm"})],
    )
    self.assertEqual(
        collected["tunix.worker.vllm.flops_per_chip.total"],
        [(500_000_000_000.0, None, {"worker_id": "rollout-vllm"})],
    )
    self.assertEqual(
        {
            attrs["direction"]: val
            for val, _, attrs in collected[
                "tunix.worker.vllm.memory_bytes_per_chip.total"
            ]
        },
        {"read": 60_000_000_000.0, "write": 300_000_000.0},
    )
    self.assertLen(collected["tunix.worker.vllm.ttft.sum_sec"], 1)
    self.assertAlmostEqual(
        collected["tunix.worker.vllm.ttft.sum_sec"][0][0], 1.0
    )
    self.assertEqual(
        collected["tunix.worker.vllm.ttft.sum_sec"][0][2],
        {"worker_id": "rollout-vllm"},
    )
    self.assertEqual(
        collected["tunix.worker.vllm.ttft.count"],
        [(3, None, {"worker_id": "rollout-vllm"})],
    )
    self.assertLen(collected["tunix.worker.vllm.itl.sum_sec"], 1)
    self.assertAlmostEqual(
        collected["tunix.worker.vllm.itl.sum_sec"][0][0], 0.16
    )
    self.assertEqual(
        collected["tunix.worker.vllm.itl.sum_sec"][0][2],
        {"worker_id": "rollout-vllm"},
    )
    self.assertEqual(
        collected["tunix.worker.vllm.itl.count"],
        [(4, None, {"worker_id": "rollout-vllm"})],
    )

    # Restarting StatLoggerManager unregisters and resets Prometheus counters to
    # 0, while VllmPrometheusStatsReader keeps all counters monotonic.
    restarted = vllm_loggers.StatLoggerManager(
        vllm_config=vllm_cfg,  # type: ignore[arg-type]
        engine_idxs=[0, 1],
        enable_default_loggers=False,
    )
    restarted.log_engine_initialized()
    iter_post = vllm_stats.IterationStats()
    iter_post.num_generation_tokens = 40
    iter_post.num_preempted_reqs = 1
    iter_post.prompt_token_stats.computed = 250
    iter_post.prompt_token_stats.local_cache_hit = 120
    iter_post.prompt_token_stats.cached_tokens = 120
    iter_post.prompt_token_stats.total = 370
    iter_post.time_to_first_tokens_iter = [0.25]
    iter_post.inter_token_latencies_iter = [0.03, 0.04]
    restarted.record(
        scheduler_stats=vllm_stats.SchedulerStats(
            num_running_reqs=1,
            num_waiting_reqs=0,
            num_skipped_waiting_reqs=0,
            kv_cache_usage=0.12,
            perf_stats=vllm_perf.PerfStats(
                num_flops_per_gpu=200_000_000_000,
                num_read_bytes_per_gpu=20_000_000_000,
                num_write_bytes_per_gpu=100_000_000,
            ),
        ),
        iteration_stats=iter_post,
        engine_idx=0,
    )
    self.assertEqual(reader.read_requests(), {"running": 1, "waiting": 0})
    self.assertEqual(reader.read_kv_cache_usage_ratio(), 0.12)
    self.assertEqual(reader.read_decode_tokens_total(), 1790)
    self.assertEqual(
        reader.read_prefill_tokens(), {"computed": 1550, "cached": 570}
    )
    self.assertEqual(reader.read_preemptions_total(), 4)
    # Engine 0 recorded 200e9 FLOPs, engine 1 is 0 -> mean is 100e9, added to
    # pre-restart 500e9 offset.
    self.assertEqual(reader.read_flops_per_chip_total(), 600_000_000_000.0)
    self.assertEqual(
        reader.read_memory_bytes_per_chip(),
        {"read": 70_000_000_000.0, "write": 350_000_000.0},
    )
    ttft_post = reader.read_ttft_totals()
    itl_post = reader.read_itl_totals()
    self.assertAlmostEqual(ttft_post[0], 1.25)
    self.assertEqual(ttft_post[1], 4)
    self.assertAlmostEqual(itl_post[0], 0.23)
    self.assertEqual(itl_post[1], 6)


if __name__ == "__main__":
  absltest.main()
