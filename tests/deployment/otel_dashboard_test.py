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
from absl.testing import parameterized
from tunix.deployment import otel_dashboard
from tunix.rl.common import otel_registry


_ENV_SPEC = otel_registry.InstrumentSpec(
    name="ext.env.acquire_sec",
    kind="histogram",
    role="env",
    unit="s",
    description="External env acquire latency.",
)


def _xy_widgets(dashboard: dict[str, object]) -> list[dict[str, object]]:
  tiles = dashboard["mosaicLayout"]["tiles"]
  return [tile["widget"] for tile in tiles if "xyChart" in tile["widget"]]


def _section_headers(dashboard: dict[str, object]) -> list[str]:
  return [
      tile["widget"]["text"]["content"]
      for tile in dashboard["mosaicLayout"]["tiles"]
      if "text" in tile["widget"]
  ]


def _queries(widget: dict[str, object]) -> list[dict[str, object]]:
  return [
      ds["timeSeriesQuery"]["timeSeriesFilter"]
      for ds in widget["xyChart"]["dataSets"]
  ]


class OtelDashboardTest(parameterized.TestCase):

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
        if chart.kind == "histogram":
          self.assertEqual(chart.plot_type, "LINE", msg=chart.title)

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
    for title, group_by in (
        (
            "tunix.traj_store.caller_stall_sec (p50, p99)",
            [
                "metric.label.tunix_role",
                "metric.label.backend",
                "metric.label.op",
            ],
        ),
        (
            "tunix.traj_store.write_sec (p50, p99)",
            ["metric.label.backend"],
        ),
    ):
      with self.subTest(title=title):
        datasets = by_title[title]["xyChart"]["dataSets"]
        self.assertEqual([ds["plotType"] for ds in datasets], ["LINE", "LINE"])
        aggs = [q["aggregation"] for q in _queries(by_title[title])]
        self.assertEqual(
            [(a["perSeriesAligner"], a["crossSeriesReducer"]) for a in aggs],
            [
                ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
                ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
            ],
        )
        self.assertEqual([a["groupByFields"] for a in aggs], [group_by] * 2)

    for title, plot_type, aligner, reducer, group_by in (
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

    self.assertIn("tunix.orchestrator.step.duration (p50, p99)", by_title)
    self.assertLen(
        by_title["tunix.orchestrator.step.duration (p50, p99)"]["xyChart"][
            "dataSets"
        ],
        2,
    )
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
    for widget in _xy_widgets(dashboard):
      for query in _queries(widget):
        self.assertIn(
            f'{otel_dashboard.RUN_ID_LABEL}="Run.42"', query["filter"]
        )
        self.assertNotIn(
            otel_dashboard.RUN_ID_LABEL,
            query["aggregation"].get("groupByFields", []),
        )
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
        [{"filterType": "METRIC_LABEL", "labelKey": "tunix_run_id"}],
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

  def test_default_dashboard_omits_env_section_and_matches_registered_specs(
      self,
  ):
    default_dash = otel_dashboard.render_dashboard()
    explicit_dash = otel_dashboard.render_dashboard(
        specs=otel_registry.registered_specs()
    )
    self.assertEqual(default_dash, explicit_dash)
    self.assertNotIn("### Environment", _section_headers(default_dash))

  def test_external_env_specs_place_environment_section_before_event_logs(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="Custom Tunix + Env",
        specs=(*otel_registry.registered_specs(), _ENV_SPEC),
    )
    self.assertEqual(
        _section_headers(dashboard)[-2:], ["### Environment", "### Event Logs"]
    )

  @parameterized.named_parameters(
      ("empty_specs", ()),
      ("non_empty_specs", (_ENV_SPEC,)),
  )
  def test_ensure_dashboard_rejects_custom_specs_with_default_display_name(
      self, custom_specs
  ):
    called = False

    def fail_if_called(cmd, **_kwargs):
      nonlocal called
      called = True
      raise AssertionError(f"Should not invoke gcloud: {cmd}")

    with self.assertRaisesRegex(ValueError, "distinct `display_name`"):
      otel_dashboard.ensure_dashboard(
          project="proj-a",
          specs=custom_specs,
          run_cmd=fail_if_called,
      )
    self.assertFalse(called)

  def test_ensure_dashboard_allows_custom_specs_with_distinct_display_name(
      self,
  ):
    captured_payload: dict[str, object] = {}

    def fake_run(cmd, **_kwargs):
      if cmd[1:4] == ["monitoring", "dashboards", "list"]:
        return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
      if cmd[1:4] == ["monitoring", "dashboards", "create"]:
        cfg_arg = next(a for a in cmd if a.startswith("--config-from-file="))
        with open(cfg_arg.split("=", 1)[1]) as f:
          captured_payload.update(json.load(f))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"name": "projects/1/dashboards/env-id"}),
            stderr="",
        )
      raise AssertionError(f"Unexpected command: {cmd}")

    dash_id, project, action = otel_dashboard.ensure_dashboard(
        display_name="Tunix RL + custom env",
        project="proj-a",
        specs=(*otel_registry.registered_specs(), _ENV_SPEC),
        run_cmd=fake_run,
    )
    self.assertEqual(
        (dash_id, project, action), ("env-id", "proj-a", "created")
    )
    self.assertEqual(
        captured_payload["displayName"], "Tunix RL + custom env"
    )
    self.assertEqual(
        _section_headers(captured_payload)[-2:],
        ["### Environment", "### Event Logs"],
    )

  def test_multi_aggregation_overlays_datasets_with_legend_template(self):
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", run_id="run_11"
    )
    by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
    self.assertNotIn("tunix.worker.execution_sec (p50)", by_title)
    self.assertNotIn("tunix.worker.execution_sec (p99)", by_title)
    exec_datasets = by_title["tunix.worker.execution_sec (p50, p99)"][
        "xyChart"
    ]["dataSets"]
    self.assertLen(exec_datasets, 2)
    self.assertEqual(
        [
            ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"][
                "crossSeriesReducer"
            ]
            for ds in exec_datasets
        ],
        ["REDUCE_PERCENTILE_50", "REDUCE_PERCENTILE_99"],
    )
    self.assertEqual(
        [ds["legendTemplate"] for ds in exec_datasets],
        ["p50 (${metric.labels.status})", "p99 (${metric.labels.status})"],
    )
    # Single-aggregation charts omit legendTemplate.
    self.assertNotIn(
        "legendTemplate",
        by_title["tunix.perf.weight_sync.bytes_total"]["xyChart"]["dataSets"][
            0
        ],
    )

  def test_overlaid_percentiles_legend_includes_run_id_when_unfiltered(self):
    dashboard = otel_dashboard.render_dashboard(display_name="d")
    by_title = {w["title"]: w for w in _xy_widgets(dashboard)}
    exec_datasets = by_title["tunix.worker.execution_sec (p50, p99)"][
        "xyChart"
    ]["dataSets"]
    self.assertEqual(
        [ds["legendTemplate"] for ds in exec_datasets],
        [
            "p50 (${metric.labels.tunix_run_id}, ${metric.labels.status})",
            "p99 (${metric.labels.tunix_run_id}, ${metric.labels.status})",
        ],
    )

  def test_overlaid_percentiles_without_group_by_uses_bare_suffix_and_one_tile(
      self,
  ):
    spec = otel_registry.InstrumentSpec(
        name="tunix.worker.custom_sec",
        kind="histogram",
        role="rollout",
        unit="s",
        description="Custom ungrouped latency.",
        aggregations=(
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", specs=(spec,), run_id="r"
    )
    widgets = _xy_widgets(dashboard)
    self.assertLen(widgets, 1)
    self.assertEqual(widgets[0]["title"], "tunix.worker.custom_sec (p50, p99)")
    datasets = widgets[0]["xyChart"]["dataSets"]
    self.assertLen(datasets, 2)
    self.assertEqual(
        [ds["legendTemplate"] for ds in datasets], ["p50", "p99"]
    )
    for ds in datasets:
      agg = ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"]
      self.assertNotIn("groupByFields", agg)

  def test_multi_aggregation_routes_distinct_aligners_per_dataset(self):
    spec = otel_registry.InstrumentSpec(
        name="tunix.worker.queue_depth",
        kind="gauge",
        role="rollout",
        unit="{request}",
        description="Gauge with distinct per-dataset aligners.",
        aggregations=(
            ("ALIGN_MEAN", "REDUCE_MEAN"),
            ("ALIGN_MAX", "REDUCE_MAX"),
        ),
    )
    dashboard = otel_dashboard.render_dashboard(
        display_name="d", specs=(spec,), run_id="r"
    )
    widgets = _xy_widgets(dashboard)
    self.assertLen(widgets, 1)
    self.assertEqual(
        widgets[0]["title"], "tunix.worker.queue_depth (mean, max)"
    )
    datasets = widgets[0]["xyChart"]["dataSets"]
    self.assertEqual(
        [
            (
                ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"][
                    "perSeriesAligner"
                ],
                ds["timeSeriesQuery"]["timeSeriesFilter"]["aggregation"][
                    "crossSeriesReducer"
                ],
            )
            for ds in datasets
        ],
        [("ALIGN_MEAN", "REDUCE_MEAN"), ("ALIGN_MAX", "REDUCE_MAX")],
    )
    self.assertEqual(
        [ds["legendTemplate"] for ds in datasets], ["mean", "max"]
    )


if __name__ == "__main__":
  absltest.main()
