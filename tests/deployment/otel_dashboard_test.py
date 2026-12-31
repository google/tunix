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

import ast
import inspect
import itertools
import json
import os
import subprocess
from unittest import mock

from absl.testing import absltest
from tunix.deployment import otel_dashboard
from tunix.rl.common import otel_registry


def _xy_widgets(dashboard: dict[str, object]) -> list[dict[str, object]]:
  tiles = dashboard["mosaicLayout"]["tiles"]
  return [tile["widget"] for tile in tiles if "xyChart" in tile["widget"]]


def _queries(widget: dict[str, object]) -> list[dict[str, object]]:
  return [
      ds["timeSeriesQuery"]["timeSeriesFilter"]
      for ds in widget["xyChart"]["dataSets"]
      if "timeSeriesFilter" in ds["timeSeriesQuery"]
  ]


_EXPECTED_PROMQL_RESOURCES: tuple[str, ...] = (
    "gce_instance",
    "k8s_cluster",
    "k8s_pod",
    "k8s_container",
    "generic_node",
    "generic_task",
)


def _promql_queries(widget: dict[str, object]) -> list[str]:
  return [
      ds["timeSeriesQuery"]["prometheusQuery"]
      for ds in widget["xyChart"]["dataSets"]
      if "prometheusQuery" in ds["timeSeriesQuery"]
  ]


class OtelDashboardTest(absltest.TestCase):

  def test_auto_discovers_all_registered_metrics_by_role(self):
    sections = dict(otel_dashboard.charts_by_role())
    by_role = otel_registry.specs_by_role()
    self.assertEqual(
        set(sections),
        {otel_registry.role_title(role) for role in by_role},
    )
    for role, specs in by_role.items():
      charts = sections[otel_registry.role_title(role)]
      self.assertEqual(
          {chart.metric for chart in charts},
          {spec.name for spec in specs},
      )
      for chart in charts:
        if (
            isinstance(chart, otel_dashboard.Chart)
            and chart.kind == "histogram"
        ):
          self.assertEqual(chart.plot_type, "LINE", msg=chart.title)

  def _assert_promql_ratio_run_and_interval_bindings(
      self,
      ds: dict[str, object],
      *,
      run_id: str | None,
      split_sep: str,
  ):
    self.assertEqual(ds["minAlignmentPeriod"], otel_dashboard.ALIGNMENT_PERIOD)
    promql = ds["timeSeriesQuery"]["prometheusQuery"]
    num_resources = len(_EXPECTED_PROMQL_RESOURCES)
    num_part, denom_part = promql.split(split_sep, 1)
    self.assertEqual(num_part.count("[${__interval}])"), num_resources, promql)
    self.assertEqual(
        denom_part.count("[${__interval}])"), num_resources, promql
    )
    self.assertEqual(
        num_part.count("[${__interval}]) or "), num_resources - 1, promql
    )
    self.assertEqual(
        denom_part.count("[${__interval}]) or "), num_resources - 1, promql
    )
    if run_id:
      matcher = f'tunix_run_id="{run_id}"'
      self.assertEqual(num_part.count(matcher), num_resources, promql)
      self.assertEqual(denom_part.count(matcher), num_resources, promql)
      self.assertNotIn("${tunix_run_id}", promql)
    else:
      self.assertEqual(num_part.count("${tunix_run_id}"), num_resources, promql)
      self.assertEqual(
          denom_part.count("${tunix_run_id}"), num_resources, promql
      )
      self.assertNotIn('tunix_run_id="', promql)
    return num_part, denom_part

  def test_per_chip_prefill_ratio_chart(self):
    for run_id, num_prefix, join_clause, denom_prefix in (
        (
            None,
            "sum by (tunix_run_id, source) (",
            ") / on (tunix_run_id) group_left() (",
            "avg by (tunix_run_id) (",
        ),
        (
            "run_chip",
            "sum by (source) (",
            ") / on () group_left() (",
            "avg (",
        ),
    ):
      dashboard = otel_dashboard.render_dashboard(
          display_name="d", run_id=run_id
      )
      by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
      widget = by_title["tunix.worker.prefill_tokens.total (tok/s/chip)"]
      self.assertEqual(widget["xyChart"]["yAxis"]["label"], "tokens/s/chip")
      ds = widget["xyChart"]["dataSets"][0]
      self.assertEqual(ds["plotType"], "STACKED_AREA")
      promql = ds["timeSeriesQuery"]["prometheusQuery"]
      self.assertTrue(promql.startswith(num_prefix), msg=promql)
      self.assertIn(join_clause + denom_prefix, promql)
      self.assertTrue(promql.endswith(") > 0)"), msg=promql)
      num_part, denom_part = (
          self._assert_promql_ratio_run_and_interval_bindings(
              ds, run_id=run_id, split_sep=join_clause
          )
      )
      for res in _EXPECTED_PROMQL_RESOURCES:
        self.assertIn(
            f'rate(workload_googleapis_com:tunix_worker_prefill_tokens_total{{monitored_resource="{res}"',
            num_part,
        )
        self.assertIn(
            f'avg_over_time(workload_googleapis_com:tunix_cluster_allocated_chips{{monitored_resource="{res}",'
            ' role="rollout", status="active"',
            denom_part,
        )

  def test_per_chip_decode_ratio_chart(self):
    for run_id, num_prefix, denom_prefix in (
        (None, "sum by (tunix_run_id) (", ") / (avg by (tunix_run_id) ("),
        ("run_chip", "sum (", ") / (avg ("),
    ):
      dashboard = otel_dashboard.render_dashboard(
          display_name="d", run_id=run_id
      )
      by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
      widget = by_title["tunix.worker.decode_tokens.total (tok/s/chip)"]
      self.assertEqual(widget["xyChart"]["yAxis"]["label"], "tokens/s/chip")
      ds = widget["xyChart"]["dataSets"][0]
      self.assertEqual(ds["plotType"], "LINE")
      promql = ds["timeSeriesQuery"]["prometheusQuery"]
      self.assertTrue(promql.startswith(num_prefix), msg=promql)
      self.assertIn(denom_prefix, promql)
      self.assertTrue(promql.endswith(") > 0)"), msg=promql)
      num_part, denom_part = (
          self._assert_promql_ratio_run_and_interval_bindings(
              ds, run_id=run_id, split_sep=") / ("
          )
      )
      self.assertIn(
          'rate(workload_googleapis_com:tunix_worker_decode_tokens_total{monitored_resource="gce_instance"',
          num_part,
      )
      self.assertIn(
          'avg_over_time(workload_googleapis_com:tunix_cluster_allocated_chips{monitored_resource="k8s_cluster",'
          ' role="rollout", status="active"',
          denom_part,
      )

  def test_per_chip_trainer_valid_tokens_ratio_chart(self):
    for run_id, num_prefix, denom_prefix in (
        (None, "sum by (tunix_run_id) (", ") / (avg by (tunix_run_id) ("),
        ("run_chip", "sum (", ") / (avg ("),
    ):
      dashboard = otel_dashboard.render_dashboard(
          display_name="d", run_id=run_id
      )
      by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
      widget = by_title["tunix.trainer.tokens.processed (valid tok/s/chip)"]
      self.assertEqual(widget["xyChart"]["yAxis"]["label"], "tokens/s/chip")
      ds = widget["xyChart"]["dataSets"][0]
      self.assertEqual(ds["plotType"], "LINE")
      promql = ds["timeSeriesQuery"]["prometheusQuery"]
      self.assertTrue(promql.startswith(num_prefix), msg=promql)
      self.assertIn(denom_prefix, promql)
      self.assertTrue(promql.endswith(") > 0)"), msg=promql)
      num_part, denom_part = (
          self._assert_promql_ratio_run_and_interval_bindings(
              ds, run_id=run_id, split_sep=") / ("
          )
      )
      self.assertIn(
          'rate(workload_googleapis_com:tunix_trainer_tokens_processed{monitored_resource="gce_instance",'
          ' token_type="valid"',
          num_part,
      )
      self.assertIn(
          'avg_over_time(workload_googleapis_com:tunix_cluster_allocated_chips{monitored_resource="k8s_cluster",'
          ' role="trainer", status="active"',
          denom_part,
      )

  def test_vllm_latency_mean_ratio_charts(self):
    for title, num_metric, denom_metric in (
        (
            "tunix.worker.vllm.ttft (mean)",
            "tunix_worker_vllm_ttft_sum_sec",
            "tunix_worker_vllm_ttft_count",
        ),
        (
            "tunix.worker.vllm.itl (mean)",
            "tunix_worker_vllm_itl_sum_sec",
            "tunix_worker_vllm_itl_count",
        ),
    ):
      for run_id, num_prefix, denom_prefix in (
          (None, "sum by (tunix_run_id) (", ") / (sum by (tunix_run_id) ("),
          ("run_lat", "sum (", ") / (sum ("),
      ):
        with self.subTest(title=title, run_id=run_id):
          dashboard = otel_dashboard.render_dashboard(
              display_name="d", run_id=run_id
          )
          by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
          widget = by_title[title]
          self.assertEqual(widget["xyChart"]["yAxis"]["label"], "seconds")
          ds = widget["xyChart"]["dataSets"][0]
          self.assertEqual(ds["plotType"], "LINE")
          promql = ds["timeSeriesQuery"]["prometheusQuery"]
          self.assertTrue(promql.startswith(num_prefix), msg=promql)
          self.assertIn(denom_prefix, promql)
          self.assertTrue(promql.endswith(") > 0)"), msg=promql)
          num_part, denom_part = (
              self._assert_promql_ratio_run_and_interval_bindings(
                  ds, run_id=run_id, split_sep=") / ("
              )
          )
          self.assertIn(
              f"rate(workload_googleapis_com:{num_metric}"
              '{monitored_resource="gce_instance"',
              num_part,
          )
          self.assertIn(
              f"rate(workload_googleapis_com:{denom_metric}"
              '{monitored_resource="gce_instance"',
              denom_part,
          )

  def test_trainer_padding_ratio_chart(self):
    for run_id, num_prefix, denom_prefix in (
        (None, "sum by (tunix_run_id) (", ") / (sum by (tunix_run_id) ("),
        ("run_chip", "sum (", ") / (sum ("),
    ):
      dashboard = otel_dashboard.render_dashboard(
          display_name="d", run_id=run_id
      )
      by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
      widget = by_title["tunix.trainer.tokens.processed (padding ratio)"]
      self.assertEqual(widget["xyChart"]["yAxis"]["label"], "ratio")
      ds = widget["xyChart"]["dataSets"][0]
      self.assertEqual(ds["plotType"], "LINE")
      promql = ds["timeSeriesQuery"]["prometheusQuery"]
      self.assertTrue(promql.startswith(num_prefix), msg=promql)
      self.assertIn(denom_prefix, promql)
      self.assertTrue(promql.endswith(") > 0)"), msg=promql)
      num_part, denom_part = (
          self._assert_promql_ratio_run_and_interval_bindings(
              ds, run_id=run_id, split_sep=") / ("
          )
      )
      self.assertIn(
          'rate(workload_googleapis_com:tunix_trainer_tokens_processed{monitored_resource="gce_instance",'
          ' token_type="padded"',
          num_part,
      )
      self.assertIn(
          'rate(workload_googleapis_com:tunix_trainer_tokens_processed{monitored_resource="gce_instance"',
          denom_part,
      )
      self.assertNotIn('token_type="', denom_part)

  def test_ratio_chart_honors_non_counter_numerator_fn_and_agg(self):
    gauge_ratio = otel_dashboard.RatioChart(
        title="custom gauge ratio",
        metric="tunix.custom.active",
        denominator_metric="tunix.custom.total",
        y_label="ratio",
        numerator_fn="avg_over_time",
        numerator_agg="avg",
        denominator_fn="avg_over_time",
        denominator_agg="avg",
    )
    widget = otel_dashboard.xy_chart_widget(gauge_ratio, run_id="run_g")
    ds = widget["xyChart"]["dataSets"][0]
    promql = ds["timeSeriesQuery"]["prometheusQuery"]
    self.assertTrue(promql.startswith("avg (avg_over_time("), msg=promql)
    self.assertNotIn("rate(", promql)
    self.assertNotIn("sum", promql)
    self._assert_promql_ratio_run_and_interval_bindings(
        ds, run_id="run_g", split_sep=") / ("
    )

  def test_per_chip_ratio_charts_require_both_numerator_and_denominator_specs(
      self,
  ):
    only_decode = otel_dashboard.render_dashboard(
        specs=(otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC,)
    )
    self.assertEqual(
        [w["title"] for w in _xy_widgets(only_decode)],
        ["tunix.worker.decode_tokens.total"],
    )

    decode_and_chips = otel_dashboard.render_dashboard(
        specs=(
            otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC,
            otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC,
        )
    )
    self.assertEqual(
        [w["title"] for w in _xy_widgets(decode_and_chips)],
        [
            "tunix.cluster.allocated_chips",
            "tunix.worker.decode_tokens.total",
            "tunix.worker.decode_tokens.total (tok/s/chip)",
        ],
    )

  def test_rollout_requests_inflight_chart_stacks_by_phase(self):
    for run_id, expected_group_by in (
        (None, [otel_dashboard.RUN_ID_LABEL, "metric.label.phase"]),
        ("run_7", ["metric.label.phase"]),
    ):
      dashboard = otel_dashboard.render_dashboard(
          display_name="d", run_id=run_id
      )
      inflight_widget = next(
          w
          for w in _xy_widgets(dashboard)
          if w["title"] == "tunix.worker.requests_inflight"
      )
      dataset = inflight_widget["xyChart"]["dataSets"][0]
      self.assertEqual(dataset["plotType"], "STACKED_AREA")
      agg = dataset["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
      self.assertEqual(agg["perSeriesAligner"], "ALIGN_MEAN")
      self.assertEqual(agg["crossSeriesReducer"], "REDUCE_SUM")
      self.assertEqual(agg["groupByFields"], expected_group_by)

  def test_rollout_vllm_charts_render_expected_aggregations(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", run_id="run_9"
    )
    by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
    for title, plot_type, aligner, reducer, group_by in (
        (
            "tunix.worker.vllm.requests",
            "STACKED_AREA",
            "ALIGN_MEAN",
            "REDUCE_SUM",
            ["metric.label.state"],
        ),
        (
            "tunix.worker.kv_cache_usage_ratio",
            "LINE",
            "ALIGN_MAX",
            "REDUCE_MAX",
            None,
        ),
        (
            "tunix.worker.decode_tokens.total",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_SUM",
            None,
        ),
        (
            "tunix.worker.prefill_tokens.total",
            "STACKED_AREA",
            "ALIGN_RATE",
            "REDUCE_SUM",
            ["metric.label.source"],
        ),
        (
            "tunix.worker.vllm.preemptions.total",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_SUM",
            None,
        ),
        (
            "tunix.worker.vllm.flops_per_chip.total",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_MEAN",
            None,
        ),
        (
            "tunix.worker.vllm.memory_bytes_per_chip.total",
            "STACKED_AREA",
            "ALIGN_RATE",
            "REDUCE_MEAN",
            ["metric.label.direction"],
        ),
        (
            "tunix.worker.vllm.ttft.sum_sec",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_SUM",
            None,
        ),
        (
            "tunix.worker.vllm.ttft.count",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_SUM",
            None,
        ),
        (
            "tunix.worker.vllm.itl.sum_sec",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_SUM",
            None,
        ),
        (
            "tunix.worker.vllm.itl.count",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_SUM",
            None,
        ),
    ):
      with self.subTest(title=title):
        widget = by_title[title]
        self.assertEqual(
            widget["xyChart"]["dataSets"][0]["plotType"], plot_type
        )
        agg = _queries(widget)[0]["aggregation"]
        self.assertEqual(agg["perSeriesAligner"], aligner)
        self.assertEqual(agg["crossSeriesReducer"], reducer)
        if group_by is not None:
          self.assertEqual(agg["groupByFields"], group_by)

  def test_fault_tolerance_charts_render_expected_aggregations(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", run_id="run_ft"
    )
    by_title = {w["title"]: w for w in _xy_widgets(dashboard)}

    workers_ds = by_title["tunix.ft.fleet.workers"]["xyChart"]["dataSets"][0]
    self.assertEqual(workers_ds["plotType"], "STACKED_AREA")
    workers_agg = workers_ds["timeSeriesQuery"]["timeSeriesFilter"][
        "aggregation"
    ]
    self.assertEqual(workers_agg["perSeriesAligner"], "ALIGN_MEAN")
    self.assertEqual(workers_agg["crossSeriesReducer"], "REDUCE_MEAN")
    self.assertEqual(workers_agg["groupByFields"], ["metric.label.status"])

    ratio_ds = by_title["tunix.ft.fleet.active_ratio"]["xyChart"]["dataSets"][0]
    self.assertEqual(ratio_ds["plotType"], "LINE")
    ratio_agg = ratio_ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
    self.assertEqual(ratio_agg["perSeriesAligner"], "ALIGN_MEAN")
    self.assertEqual(ratio_agg["crossSeriesReducer"], "REDUCE_MEAN")

    degraded_ds = by_title["tunix.ft.fleet.degraded_sec"]["xyChart"][
        "dataSets"
    ][0]
    self.assertEqual(degraded_ds["plotType"], "LINE")
    degraded_agg = degraded_ds["timeSeriesQuery"]["timeSeriesFilter"][
        "aggregation"
    ]
    self.assertEqual(degraded_agg["perSeriesAligner"], "ALIGN_MAX")
    self.assertEqual(degraded_agg["crossSeriesReducer"], "REDUCE_MAX")
    self.assertEqual(degraded_agg["groupByFields"], ["metric.label.reason"])

    events_ds = by_title["tunix.ft.events.total"]["xyChart"]["dataSets"][0]
    self.assertEqual(events_ds["plotType"], "STACKED_BAR")
    events_agg = events_ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
    self.assertEqual(events_agg["perSeriesAligner"], "ALIGN_RATE")
    self.assertEqual(events_agg["crossSeriesReducer"], "REDUCE_SUM")
    self.assertEqual(events_agg["groupByFields"], ["metric.label.event"])

  def test_traj_store_charts_render_expected_aggregations(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", run_id="run_ts"
    )
    by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
    for title, plot_type, aligner, reducer, group_by in (
        (
            "tunix.traj_store.caller_stall_sec (p50)",
            "LINE",
            "ALIGN_DELTA",
            "REDUCE_PERCENTILE_50",
            [
                "metric.label.tunix_role",
                "metric.label.backend",
                "metric.label.op",
            ],
        ),
        (
            "tunix.traj_store.caller_stall_sec (p99)",
            "LINE",
            "ALIGN_DELTA",
            "REDUCE_PERCENTILE_99",
            [
                "metric.label.tunix_role",
                "metric.label.backend",
                "metric.label.op",
            ],
        ),
        (
            "tunix.traj_store.write_sec (p50)",
            "LINE",
            "ALIGN_DELTA",
            "REDUCE_PERCENTILE_50",
            ["metric.label.backend"],
        ),
        (
            "tunix.traj_store.write_sec (p99)",
            "LINE",
            "ALIGN_DELTA",
            "REDUCE_PERCENTILE_99",
            ["metric.label.backend"],
        ),
        (
            "tunix.traj_store.queue_depth",
            "LINE",
            "ALIGN_MAX",
            "REDUCE_MAX",
            ["metric.label.backend"],
        ),
        (
            "tunix.traj_store.lost_tasks_total",
            "STACKED_BAR",
            "ALIGN_RATE",
            "REDUCE_SUM",
            ["metric.label.backend", "metric.label.reason"],
        ),
        (
            "tunix.traj_store.tasks_written_total",
            "LINE",
            "ALIGN_RATE",
            "REDUCE_SUM",
            ["metric.label.backend"],
        ),
        (
            "tunix.traj_store.bytes_written_total",
            "STACKED_AREA",
            "ALIGN_RATE",
            "REDUCE_SUM",
            ["metric.label.backend", "metric.label.record_type"],
        ),
    ):
      with self.subTest(title=title):
        widget = by_title[title]
        self.assertEqual(
            widget["xyChart"]["dataSets"][0]["plotType"], plot_type
        )
        agg = _queries(widget)[0]["aggregation"]
        self.assertEqual(agg["perSeriesAligner"], aligner)
        self.assertEqual(agg["crossSeriesReducer"], reducer)
        self.assertEqual(agg["groupByFields"], group_by)

  def test_trainer_idle_charts_replace_starvation_histogram(self):
    for run_id, expected_group_by in (
        (None, [otel_dashboard.RUN_ID_LABEL, "metric.label.phase"]),
        ("run_7", ["metric.label.phase"]),
    ):
      dashboard = otel_dashboard.render_dashboard(
          display_name="d", run_id=run_id
      )
      by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
      self.assertNotIn("tunix.trainer.starvation.duration (p50)", by_title)

      cur_widget = by_title["tunix.trainer.idle_current_sec"]
      cur_ds = cur_widget["xyChart"]["dataSets"][0]
      cur_agg = cur_ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
      self.assertEqual(cur_ds["plotType"], "LINE")
      self.assertEqual(cur_agg["perSeriesAligner"], "ALIGN_MAX")
      self.assertEqual(cur_agg["crossSeriesReducer"], "REDUCE_MAX")
      self.assertEqual(cur_agg["groupByFields"], expected_group_by)
      self.assertEqual(cur_widget["xyChart"]["yAxis"]["label"], "s")

      tot_widget = by_title["tunix.trainer.idle_total_sec"]
      tot_ds = tot_widget["xyChart"]["dataSets"][0]
      tot_agg = tot_ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
      self.assertEqual(tot_ds["plotType"], "LINE")
      self.assertEqual(tot_agg["perSeriesAligner"], "ALIGN_RATE")
      self.assertEqual(tot_agg["crossSeriesReducer"], "REDUCE_SUM")
      self.assertEqual(tot_agg["groupByFields"], expected_group_by)
      self.assertEqual(tot_widget["xyChart"]["yAxis"]["label"], "s/s")

  def test_weight_sync_charts_render_expected_aggregations(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", run_id="run_11"
    )
    by_title = {w["title"]: w for w in _xy_widgets(dashboard)}

    phase_ds = by_title["tunix.perf.weight_sync.phase_sec (p50)"]["xyChart"][
        "dataSets"
    ][0]
    self.assertEqual(phase_ds["plotType"], "LINE")
    phase_agg = phase_ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
    self.assertEqual(phase_agg["perSeriesAligner"], "ALIGN_DELTA")
    self.assertEqual(phase_agg["crossSeriesReducer"], "REDUCE_PERCENTILE_50")
    self.assertEqual(
        phase_agg["groupByFields"],
        ["metric.label.mode", "metric.label.auto_h2d", "metric.label.phase"],
    )

    bytes_ds = by_title["tunix.perf.weight_sync.bytes_total"]["xyChart"][
        "dataSets"
    ][0]
    self.assertEqual(bytes_ds["plotType"], "LINE")
    bytes_agg = bytes_ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
    self.assertEqual(bytes_agg["perSeriesAligner"], "ALIGN_RATE")
    self.assertEqual(bytes_agg["crossSeriesReducer"], "REDUCE_SUM")
    self.assertEqual(
        bytes_agg["groupByFields"],
        ["metric.label.mode", "metric.label.auto_h2d"],
    )

    breakdown_ds = by_title["tunix.perf.weight_sync.breakdown_sec (p50)"][
        "xyChart"
    ]["dataSets"][0]
    self.assertEqual(breakdown_ds["plotType"], "LINE")
    breakdown_agg = breakdown_ds["timeSeriesQuery"]["timeSeriesFilter"][
        "aggregation"
    ]
    self.assertEqual(breakdown_agg["perSeriesAligner"], "ALIGN_DELTA")
    self.assertEqual(
        breakdown_agg["crossSeriesReducer"], "REDUCE_PERCENTILE_50"
    )
    self.assertEqual(
        breakdown_agg["groupByFields"],
        [
            "metric.label.mode",
            "metric.label.auto_h2d",
            "metric.label.round_mode",
            "metric.label.subphase",
        ],
    )

  def test_orchestrator_charts_render_expected_aggregations(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", run_id="run_1"
    )
    by_title = {w["title"]: w for w in _xy_widgets(dashboard)}

    phase_agg = _queries(by_title["tunix.orchestrator.phase.time_sec"])[0][
        "aggregation"
    ]
    self.assertEqual(phase_agg["perSeriesAligner"], "ALIGN_RATE")
    self.assertEqual(phase_agg["crossSeriesReducer"], "REDUCE_SUM")
    self.assertEqual(phase_agg["groupByFields"], ["metric.label.phase"])

    self.assertIn("tunix.orchestrator.step.duration (p50)", by_title)
    self.assertIn("tunix.orchestrator.step.duration (p99)", by_title)
    queue_ds = by_title["tunix.orchestrator.queue.groups"]["xyChart"][
        "dataSets"
    ][0]
    queue_agg = queue_ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
    self.assertEqual(queue_ds["plotType"], "STACKED_AREA")
    self.assertEqual(queue_agg["perSeriesAligner"], "ALIGN_MEAN")
    self.assertEqual(queue_agg["crossSeriesReducer"], "REDUCE_MEAN")
    self.assertEqual(queue_agg["groupByFields"], ["metric.label.queue"])
    step_agg = _queries(by_title["tunix.training.step"])[0]["aggregation"]
    self.assertEqual(step_agg["perSeriesAligner"], "ALIGN_MAX")
    self.assertEqual(step_agg["crossSeriesReducer"], "REDUCE_MAX")

  def test_otel_dashboard_has_no_direct_worker_or_jax_imports(self):
    # Hermetic AST check so OSS multi-file pytest suites (which already have
    # `jax` / `worker` loaded in `sys.modules`) still verify `otel_dashboard`
    # itself imports neither worker/orchestrator packages nor JAX.
    tree = ast.parse(inspect.getsource(otel_dashboard))
    imported: list[str] = []
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        imported.extend(alias.name for alias in node.names)
      elif isinstance(node, ast.ImportFrom) and node.module:
        imported.append(node.module)
    for mod in imported:
      self.assertFalse(mod.startswith("tunix.rl.infra.worker"), msg=mod)
      self.assertFalse(mod.startswith("tunix.rl.infra.orchestrator"), msg=mod)
      self.assertFalse(mod.startswith("jax"), msg=mod)

  def test_new_spec_automatically_appears_under_its_role_section(self):
    custom_spec = otel_registry.InstrumentSpec(
        name="tunix.worker.custom_latency_sec",
        kind="histogram",
        role="rollout",
        unit="s",
        description="Custom rollout latency.",
        group_by=("backend",),
    )
    dashboard = otel_dashboard.render_dashboard(specs=(custom_spec,))
    tiles = dashboard["mosaicLayout"]["tiles"]
    headers = [
        tile["widget"]["text"]["content"]
        for tile in tiles
        if "text" in tile["widget"]
    ]
    self.assertIn(f"### {otel_registry.role_title('rollout')}", headers)
    self.assertIn("### Event Logs", headers)
    widgets = _xy_widgets(dashboard)
    self.assertLen(widgets, 1)
    self.assertEqual(
        widgets[0]["title"], "tunix.worker.custom_latency_sec (p50)"
    )
    query = _queries(widgets[0])[0]
    self.assertIn(
        'metric.type="workload.googleapis.com/tunix.worker.custom_latency_sec"',
        query["filter"],
    )
    self.assertEqual(
        query["aggregation"]["groupByFields"],
        [otel_dashboard.RUN_ID_LABEL, "metric.label.backend"],
    )
    log_titles = [
        tile["widget"]["title"]
        for tile in tiles
        if "logsPanel" in tile["widget"]
    ]
    self.assertEqual(
        log_titles,
        [
            'tunix-rl-events (all runs; filter labels."tunix.run_id"'
            " in Logs Explorer)"
        ],
    )

  def test_mosaic_layout_has_no_overlapping_tiles_and_tracks_spec_revision(
      self,
  ):
    dashboard = otel_dashboard.render_dashboard(display_name="d")
    extra_spec = otel_registry.InstrumentSpec(
        name="tunix.worker.extra_counter",
        kind="counter",
        role="rollout",
        unit="1",
        description="Extra counter.",
    )
    all_specs = tuple(
        itertools.chain.from_iterable(otel_registry.specs_by_role().values())
    )
    extended = otel_dashboard.render_dashboard(
        display_name="d", specs=(*all_specs, extra_spec)
    )
    self.assertNotEqual(
        dashboard["labels"][otel_dashboard.DASHBOARD_REV_LABEL],
        extended["labels"][otel_dashboard.DASHBOARD_REV_LABEL],
    )
    occupied: set[tuple[int, int]] = set()
    for tile in dashboard["mosaicLayout"]["tiles"]:
      x0, y0 = tile["xPos"], tile["yPos"]
      w, h = tile["width"], tile["height"]
      self.assertGreaterEqual(y0, 0)
      self.assertLessEqual(x0 + w, 12)
      for x in range(x0, x0 + w):
        for y in range(y0, y0 + h):
          self.assertNotIn((x, y), occupied)
          occupied.add((x, y))
    occupied_rows = {y for _, y in occupied}
    self.assertEqual(occupied_rows, set(range(max(occupied_rows) + 1)))

  def test_run_id_filters_every_chart_and_logs_panel(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", run_id="Run.42"
    )
    self.assertEqual(dashboard["labels"]["tunix_run_id"], "run_42")
    self.assertEqual(dashboard["dashboardFilters"], [])
    expected_branches = 2 * len(_EXPECTED_PROMQL_RESOURCES)
    for widget in _xy_widgets(dashboard):
      for query in _queries(widget):
        self.assertIn(
            f'{otel_dashboard.RUN_ID_LABEL}="Run.42"', query["filter"]
        )
        self.assertNotIn("${tunix_run_id}", query["filter"])
        self.assertNotIn(
            otel_dashboard.RUN_ID_LABEL,
            query["aggregation"].get("groupByFields", []),
        )
      for promql in _promql_queries(widget):
        self.assertEqual(
            promql.count('tunix_run_id="Run.42"'), expected_branches, promql
        )
        self.assertEqual(
            promql.count("[${__interval}]) or "),
            2 * (len(_EXPECTED_PROMQL_RESOURCES) - 1),
            promql,
        )
        self.assertNotIn("${tunix_run_id}", promql)
        self.assertNotIn("by (tunix_run_id", promql)
    panels = [
        tile["widget"]["logsPanel"]
        for tile in dashboard["mosaicLayout"]["tiles"]
        if "logsPanel" in tile["widget"]
    ]
    self.assertEqual(
        panels,
        [{
            "filter": (
                'log_id("tunix-rl-events") AND labels."tunix.run_id"="Run.42"'
            )
        }],
    )

  def test_shared_dashboard_binds_run_id_template_variable_on_every_chart(self):
    dashboard = otel_dashboard.render_dashboard(display_name="d", run_id=None)
    self.assertEqual(
        dashboard["dashboardFilters"],
        [{
            "filterType": "METRIC_LABEL",
            "labelKey": "tunix_run_id",
            "templateVariable": "tunix_run_id",
        }],
    )
    expected_branches = 2 * len(_EXPECTED_PROMQL_RESOURCES)
    for widget in _xy_widgets(dashboard):
      for query in _queries(widget):
        self.assertTrue(
            query["filter"].endswith(" AND ${tunix_run_id}"),
            msg=query["filter"],
        )
      for promql in _promql_queries(widget):
        self.assertEqual(
            promql.count("${tunix_run_id}"), expected_branches, promql
        )
        self.assertEqual(
            promql.count("[${__interval}])"), expected_branches, promql
        )
        self.assertEqual(
            promql.count("[${__interval}]) or "),
            2 * (len(_EXPECTED_PROMQL_RESOURCES) - 1),
            promql,
        )

  def test_ensure_dashboard_reuses_up_to_date_template(self):
    expected_rev = otel_dashboard.render_dashboard()["labels"][
        otel_dashboard.DASHBOARD_REV_LABEL
    ]
    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
      calls.append(list(cmd))
      return subprocess.CompletedProcess(
          cmd,
          0,
          stdout=json.dumps([
              {
                  "name": "projects/1/dashboards/unrelated-id",
                  "displayName": "Other dashboard",
                  "labels": {"tunix": "rl"},
              },
              {
                  "name": "projects/1/dashboards/manual-same-name",
                  "displayName": otel_dashboard.DEFAULT_DISPLAY_NAME,
                  "labels": {},
              },
              {
                  "name": "projects/1/dashboards/shared-id",
                  "displayName": otel_dashboard.DEFAULT_DISPLAY_NAME,
                  "labels": {
                      "tunix": "rl",
                      otel_dashboard.DASHBOARD_REV_LABEL: expected_rev,
                  },
              },
          ]),
          stderr="",
      )

    dash_id, project, action = otel_dashboard.ensure_dashboard(
        project="proj-a", run_cmd=fake_run
    )
    self.assertEqual(
        (dash_id, project, action), ("shared-id", "proj-a", "reused")
    )
    self.assertLen(calls, 1)
    self.assertIn("--quiet", calls[0])

  def test_ensure_dashboard_updates_in_place_when_revision_changes(self):
    captured_update: dict[str, object] = {}

    def fake_run(cmd, **_kwargs):
      if cmd[1:4] == ["monitoring", "dashboards", "list"]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps([
                {
                    "name": "projects/1/dashboards/manual-same-name",
                    "displayName": otel_dashboard.DEFAULT_DISPLAY_NAME,
                },
                {
                    "name": "projects/1/dashboards/per-run-static",
                    "displayName": otel_dashboard.DEFAULT_DISPLAY_NAME,
                    "labels": {
                        "tunix": "rl",
                        "tunix_run_id": "run_old",
                        otel_dashboard.DASHBOARD_REV_LABEL: "111111111111",
                    },
                },
                {
                    "name": "projects/1/dashboards/shared-id",
                    "displayName": otel_dashboard.DEFAULT_DISPLAY_NAME,
                    "etag": "etag-v1",
                    "labels": {
                        "tunix": "rl",
                        otel_dashboard.DASHBOARD_REV_LABEL: "000000000000",
                    },
                },
            ]),
            stderr="",
        )
      if cmd[1:5] == [
          "monitoring",
          "dashboards",
          "update",
          "projects/1/dashboards/shared-id",
      ]:
        cfg_arg = next(a for a in cmd if a.startswith("--config-from-file="))
        with open(cfg_arg.split("=", 1)[1]) as f:
          captured_update.update(json.load(f))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"name": "projects/1/dashboards/shared-id"}),
            stderr="",
        )
      raise AssertionError(f"Unexpected command: {cmd}")

    dash_id, project, action = otel_dashboard.ensure_dashboard(
        project="proj-a", run_cmd=fake_run
    )
    self.assertEqual(
        (dash_id, project, action), ("shared-id", "proj-a", "updated")
    )
    self.assertEqual(captured_update["etag"], "etag-v1")

  def test_ensure_dashboard_creates_shared_template_when_missing(self):
    captured_payload: dict[str, object] = {}

    def fake_run(cmd, **_kwargs):
      if cmd[1:4] == ["config", "get-value", "project"]:
        return subprocess.CompletedProcess(
            cmd, 0, stdout="proj-cfg\n", stderr=""
        )
      if cmd[1:4] == ["monitoring", "dashboards", "list"]:
        return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
      if cmd[1:4] == ["monitoring", "dashboards", "create"]:
        cfg_arg = next(a for a in cmd if a.startswith("--config-from-file="))
        with open(cfg_arg.split("=", 1)[1]) as f:
          captured_payload.update(json.load(f))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"name": "projects/1/dashboards/new-id"}),
            stderr="",
        )
      raise AssertionError(f"Unexpected command: {cmd}")

    with mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": ""}, clear=False):
      dash_id, project, action = otel_dashboard.ensure_dashboard(
          run_cmd=fake_run
      )
    self.assertEqual(
        (dash_id, project, action), ("new-id", "proj-cfg", "created")
    )
    self.assertEqual(
        captured_payload["dashboardFilters"],
        [{
            "filterType": "METRIC_LABEL",
            "labelKey": "tunix_run_id",
            "templateVariable": "tunix_run_id",
        }],
    )

  def test_ensure_dashboard_fails_clearly_when_project_or_gcloud_missing(self):
    def unset_project(cmd, **_kwargs):
      return subprocess.CompletedProcess(cmd, 0, stdout="(unset)\n", stderr="")

    with mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": ""}, clear=False):
      with self.assertRaisesRegex(RuntimeError, "No GCP project configured"):
        otel_dashboard.ensure_dashboard(run_cmd=unset_project)

    def missing_gcloud(cmd, **_kwargs):
      del cmd
      raise FileNotFoundError("gcloud not found")

    with self.assertRaisesRegex(RuntimeError, "failed to invoke gcloud"):
      otel_dashboard.ensure_dashboard(project="proj-a", run_cmd=missing_gcloud)

    def timed_out_gcloud(cmd, **_kwargs):
      raise subprocess.TimeoutExpired(cmd, 30.0)

    with self.assertRaisesRegex(RuntimeError, "failed to invoke gcloud"):
      otel_dashboard.ensure_dashboard(
          project="proj-a", run_cmd=timed_out_gcloud
      )

    def stdout_only_error(cmd, **_kwargs):
      return subprocess.CompletedProcess(
          cmd, 1, stdout="quota exceeded\n", stderr=""
      )

    with self.assertRaisesRegex(RuntimeError, "quota exceeded"):
      otel_dashboard.ensure_dashboard(
          project="proj-a", run_cmd=stdout_only_error
      )

  def test_default_dashboard_renders_environment_section_above_event_logs(self):
    dashboard = otel_dashboard.render_dashboard()
    headers = [
        tile["widget"]["text"]["content"]
        for tile in dashboard["mosaicLayout"]["tiles"]
        if "text" in tile["widget"]
    ]
    self.assertEqual(headers[-2:], ["### Environment", "### Event Logs"])
    titles = [w["title"] for w in _xy_widgets(dashboard)]
    for spec in otel_registry.specs_by_role()["env"]:
      self.assertTrue(
          any(t.startswith(spec.name) for t in titles), msg=spec.name
      )


if __name__ == "__main__":
  absltest.main()
