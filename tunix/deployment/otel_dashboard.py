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

r"""Renders a Cloud Monitoring dashboard from registered RL OTel metrics.

All streaming instruments are declared once in `common/otel_registry.py`
(`deps = []`, pure Python stdlib so OSS and Blaze launchers never import JAX
or compiled worker extensions). This module reads that registry, groups charts
automatically by `role`, and appends a Cloud Logging `logsPanel` for
`tunix.lineage.*`, `tunix.event.*`, and `tunix.step.commit` event logs. Adding
a new spec to `otel_registry.py` automatically adds it to the dashboard and
updates `labels["tunix_dashboard_rev"]`, so `--ensure` refreshes the shared
project dashboard in place without editing this file.

Usage:

  # Automatically create or update the shared project template dashboard:
  python -m tunix.deployment.otel_dashboard \
      --ensure --run_id=run_20260101_000000

  # Or render static JSON to a file:
  python -m tunix.deployment.otel_dashboard \
      --run_id=run_20260101_000000 --output=/tmp/dashboard.json
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Literal, cast

from tunix.rl.common import otel_registry

DEFAULT_DISPLAY_NAME = "Tunix RL: streaming OTel metrics"
METRIC_PREFIX = "workload.googleapis.com"
ALIGNMENT_PERIOD = "60s"
RUN_ID_TEMPLATE_VAR = "tunix_run_id"
RUN_ID_LABEL = f"metric.label.{RUN_ID_TEMPLATE_VAR}"
DASHBOARD_REV_LABEL = "tunix_dashboard_rev"
EVENT_LOG_NAME = "tunix-rl-events"
EVENT_LOG_RUN_ID_LABEL = "tunix.run_id"

Kind = otel_registry.Kind
Aligner = otel_registry.Aligner
Reducer = otel_registry.Reducer
PlotType = otel_registry.PlotType
dashboard_url = otel_registry.dashboard_url

_REDUCER_SUFFIX: Mapping[Reducer, str] = {
    "REDUCE_PERCENTILE_50": "p50",
    "REDUCE_PERCENTILE_90": "p90",
    "REDUCE_PERCENTILE_99": "p99",
    "REDUCE_SUM": "sum",
    "REDUCE_MEAN": "mean",
    "REDUCE_MAX": "max",
}

_LABEL_VALUE_INVALID_CHARS = re.compile(r"[^a-z0-9_-]")
_LABEL_VALUE_MAX_LEN = 63

_COLUMNS = 12
_TILE_WIDTH = 6
_TILE_HEIGHT = 4
_LOGS_PANEL_HEIGHT = 6

JsonObject = dict[str, object]
EnsureAction = Literal["created", "reused", "updated"]


_PROMQL_MONITORED_RESOURCES: tuple[str, ...] = (
    "gce_instance",
    "k8s_cluster",
    "k8s_pod",
    "k8s_container",
    "generic_node",
    "generic_task",
)


PromqlFn = Literal["rate", "avg_over_time"]
PromqlAgg = Literal["sum", "avg"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class Chart:
  """One aggregated Cloud Monitoring `timeSeriesFilter` chart."""

  title: str
  kind: Kind
  metric: str
  aligner: Aligner
  reducer: Reducer
  group_by: tuple[str, ...] = ()
  y_label: str
  plot_type: PlotType = "LINE"


@dataclasses.dataclass(frozen=True, kw_only=True)
class RatioChart:
  """One derived Cloud Monitoring PromQL ratio chart."""

  title: str
  metric: str
  denominator_metric: str
  y_label: str
  plot_type: PlotType = "LINE"
  group_by: tuple[str, ...] = ()
  numerator_fn: PromqlFn = "rate"
  numerator_agg: PromqlAgg = "sum"
  numerator_matchers: tuple[tuple[str, str], ...] = ()
  denominator_fn: PromqlFn = "avg_over_time"
  denominator_agg: PromqlAgg = "avg"
  denominator_matchers: tuple[tuple[str, str], ...] = ()


DashboardChart = Chart | RatioChart


def _metric_label(field: str) -> str:
  return field if field.startswith("metric.label.") else f"metric.label.{field}"


def _quote(value: str) -> str:
  return json.dumps(value)


def _per_chip_chart(
    spec: otel_registry.InstrumentSpec,
    *,
    title_suffix: str = "tok/s/chip",
    matchers: tuple[tuple[str, str], ...] = (),
    keep_group_by: bool = False,
) -> RatioChart:
  """Derives a per-active-chip throughput PromQL ratio chart from a counter."""
  return RatioChart(
      title=f"{spec.name} ({title_suffix})",
      metric=spec.name,
      denominator_metric=otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name,
      group_by=spec.group_by if keep_group_by else (),
      y_label="tokens/s/chip",
      plot_type=spec.plot_type if keep_group_by else "LINE",
      numerator_matchers=matchers,
      denominator_matchers=(("role", spec.role), ("status", "active")),
  )


# Derived ratio charts use PromQL `or`-unions across monitored resources
# instead of `timeSeriesFilterRatio`, because `timeSeriesFilterRatio` fails at
# query time whenever numerator and denominator have been ingested on different
# sets of monitored resource types in the project (for example `gce_instance` +
# `k8s_cluster` vs `k8s_cluster` only). `avg_over_time` + `avg by` averages
# identical Orchestrator chip totals across any mid-bucket restart,
# `status="active"` excludes unpromoted `pending_weight_sync` workers, and
# `> 0` drops 0-denominator points cleanly. Because Cloud Monitoring's frontend
# PromQL filter parser does not recognize binary `or`, shared (`run_id=None`)
# dashboards bind `tunix_run_id` as a template variable (`${tunix_run_id}`) in
# both PromQL selectors and `timeSeriesFilter` clauses; `[${__interval}]` with
# `minAlignmentPeriod` scales range windows with the chart step on wide views.
_DERIVED_RATIO_CHARTS_BY_ROLE: Mapping[
    otel_registry.Role, tuple[RatioChart, ...]
] = {
    "rollout": (
        _per_chip_chart(
            otel_registry.ROLLOUT_PREFILL_TOKENS_TOTAL_SPEC,
            keep_group_by=True,
        ),
        _per_chip_chart(otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC),
    ),
    "trainer": (
        _per_chip_chart(
            otel_registry.TRAINER_TOKENS_PROCESSED_SPEC,
            title_suffix="valid tok/s/chip",
            matchers=(("token_type", "valid"),),
        ),
        RatioChart(
            title=(
                f"{otel_registry.TRAINER_TOKENS_PROCESSED_SPEC.name}"
                " (padding ratio)"
            ),
            metric=otel_registry.TRAINER_TOKENS_PROCESSED_SPEC.name,
            denominator_metric=otel_registry.TRAINER_TOKENS_PROCESSED_SPEC.name,
            y_label="ratio",
            numerator_matchers=(("token_type", "padded"),),
            denominator_fn="rate",
            denominator_agg="sum",
        ),
        RatioChart(
            title="tunix.trainer.mfu (wall)",
            metric=otel_registry.TRAINER_FLOPS_TOTAL_SPEC.name,
            denominator_metric=otel_registry.TRAINER_PEAK_TFLOPS_SEC_SPEC.name,
            y_label="MFU (ratio)",
            denominator_fn="rate",
            denominator_agg="sum",
            denominator_matchers=(("scope", "wall"),),
        ),
        RatioChart(
            title="tunix.trainer.mfu (active)",
            metric=otel_registry.TRAINER_FLOPS_TOTAL_SPEC.name,
            denominator_metric=otel_registry.TRAINER_PEAK_TFLOPS_SEC_SPEC.name,
            y_label="MFU (ratio)",
            denominator_fn="rate",
            denominator_agg="sum",
            denominator_matchers=(("scope", "active"),),
        ),
    ),
}


def charts_from_spec(spec: otel_registry.InstrumentSpec) -> tuple[Chart, ...]:
  """Builds one or more `Chart` definitions automatically from `spec`."""
  if not spec.show_on_dashboard:
    return ()
  aggs = spec.effective_aggregations
  group_by = tuple(_metric_label(field) for field in spec.group_by)
  charts: list[Chart] = []
  for aligner, reducer in aggs:
    title = spec.name
    if spec.kind == "histogram" or len(aggs) > 1:
      title = f"{title} ({_REDUCER_SUFFIX[reducer]})"
    charts.append(
        Chart(
            title=title,
            kind=spec.kind,
            metric=spec.name,
            aligner=aligner,
            reducer=reducer,
            group_by=group_by,
            y_label=spec.effective_y_label,
            plot_type=spec.plot_type,
        )
    )
  return tuple(charts)


def charts_by_role(
    specs: Sequence[otel_registry.InstrumentSpec] | None = None,
) -> tuple[tuple[str, tuple[DashboardChart, ...]], ...]:
  """Builds `(section_title, charts)` sections automatically by role."""
  by_role = otel_registry.specs_by_role(specs)
  present_metrics: set[str] = set()
  for role_specs in by_role.values():
    present_metrics.update(spec.name for spec in role_specs)
  sections: list[tuple[str, tuple[DashboardChart, ...]]] = []
  for role, role_specs in by_role.items():
    role_charts: list[DashboardChart] = []
    for spec in role_specs:
      role_charts.extend(charts_from_spec(spec))
    for derived in _DERIVED_RATIO_CHARTS_BY_ROLE.get(role, ()):
      if (
          derived.metric in present_metrics
          and derived.denominator_metric in present_metrics
      ):
        role_charts.append(derived)
    if role_charts:
      sections.append((otel_registry.role_title(role), tuple(role_charts)))
  return tuple(sections)


def label_value(raw: str) -> str:
  """Sanitizes a string into a Cloud Monitoring dashboard label value."""
  cleaned = _LABEL_VALUE_INVALID_CHARS.sub("_", raw.lower())
  return cleaned[:_LABEL_VALUE_MAX_LEN] or "unknown"


def _promql_union(
    metric: str,
    *,
    fn: PromqlFn,
    matchers: Sequence[tuple[str, str]],
    run_id: str | None,
) -> str:
  """Builds a PromQL `or`-union across Tunix monitored resource types."""
  prom_name = (
      f"{METRIC_PREFIX.replace('.', '_')}:"
      f"{metric.replace('.', '_').replace('/', '_')}"
  )
  extra = [f"{k}={_quote(v)}" for k, v in matchers]
  if run_id:
    extra.append(f"{RUN_ID_TEMPLATE_VAR}={_quote(run_id)}")
  else:
    extra.append(f"${{{RUN_ID_TEMPLATE_VAR}}}")
  branches: list[str] = []
  for resource in _PROMQL_MONITORED_RESOURCES:
    labels = ", ".join((f"monitored_resource={_quote(resource)}", *extra))
    branches.append(f"{fn}({prom_name}{{{labels}}}[${{__interval}}])")
  return " or ".join(branches)


def _promql_ratio(chart: RatioChart, *, run_id: str | None) -> str:
  """Builds a resource-agnostic PromQL ratio query for a derived ratio chart."""
  run_by = () if run_id else (RUN_ID_TEMPLATE_VAR,)
  num_by = (*run_by, *chart.group_by)
  num_clause = f" by ({', '.join(num_by)})" if num_by else ""
  denom_clause = f" by ({', '.join(run_by)})" if run_by else ""
  numerator = (
      f"{chart.numerator_agg}{num_clause} ("
      f"{_promql_union(chart.metric, fn=chart.numerator_fn, matchers=chart.numerator_matchers, run_id=run_id)}"
      ")"
  )
  denominator = (
      f"{chart.denominator_agg}{denom_clause} ("
      f"{_promql_union(chart.denominator_metric, fn=chart.denominator_fn, matchers=chart.denominator_matchers, run_id=run_id)}"
      ") > 0"
  )
  join = (
      f" / on ({', '.join(run_by)}) group_left() " if chart.group_by else " / "
  )
  return f"{numerator}{join}({denominator})"


def _dataset(chart: DashboardChart, *, run_id: str | None) -> JsonObject:
  """Builds the `xyChart.dataSets` entry for `chart`."""
  if isinstance(chart, RatioChart):
    return {
        "plotType": chart.plot_type,
        "minAlignmentPeriod": ALIGNMENT_PERIOD,
        "timeSeriesQuery": {
            "prometheusQuery": _promql_ratio(chart, run_id=run_id),
        },
    }
  metric_type = f"{METRIC_PREFIX}/{chart.metric}"
  clauses = [f"metric.type={_quote(metric_type)}"]
  if run_id:
    clauses.append(f"{RUN_ID_LABEL}={_quote(run_id)}")
  else:
    clauses.append(f"${{{RUN_ID_TEMPLATE_VAR}}}")
  group_by = list(chart.group_by)
  if not run_id and RUN_ID_LABEL not in group_by:
    group_by = [RUN_ID_LABEL, *group_by]
  aggregation: JsonObject = {
      "alignmentPeriod": ALIGNMENT_PERIOD,
      "perSeriesAligner": chart.aligner,
      "crossSeriesReducer": chart.reducer,
  }
  if group_by:
    aggregation["groupByFields"] = group_by
  return {
      "plotType": chart.plot_type,
      "timeSeriesQuery": {
          "timeSeriesFilter": {
              "filter": " AND ".join(clauses),
              "aggregation": aggregation,
          }
      },
  }


def xy_chart_widget(chart: DashboardChart, *, run_id: str | None) -> JsonObject:
  """Renders `chart` as a Cloud Monitoring `Widget` dict."""
  return {
      "title": chart.title,
      "xyChart": {
          "dataSets": [_dataset(chart, run_id=run_id)],
          "yAxis": {"label": chart.y_label, "scale": "LINEAR"},
      },
  }


def section_header(title: str) -> JsonObject:
  """Renders a full-width section banner widget."""
  return {
      "text": {
          "content": f"### {title}",
          "format": "MARKDOWN",
      }
  }


def logs_panel_widget(*, run_id: str | None) -> JsonObject:
  """Renders a Cloud Logging `logsPanel` widget for structured OTel event logs.

  When `run_id` is None (the shared `--ensure` template), Cloud Monitoring's
  `METRIC_LABEL` dashboard filter applies only to metric charts, so the panel
  shows all runs in the project (filter by `labels."tunix.run_id"` in Logs
  Explorer to isolate one run).

  Args:
    run_id: Optional `tunix_run_id` to filter logs by; None for shared template.

  Returns:
    A Cloud Monitoring `logsPanel` widget dictionary.
  """
  clauses = [f"log_id({_quote(EVENT_LOG_NAME)})"]
  panel_title = EVENT_LOG_NAME
  if run_id:
    clauses.append(f"labels.{_quote(EVENT_LOG_RUN_ID_LABEL)}={_quote(run_id)}")
  else:
    panel_title = (
        f'{EVENT_LOG_NAME} (all runs; filter labels."{EVENT_LOG_RUN_ID_LABEL}"'
        " in Logs Explorer)"
    )
  return {
      "title": panel_title,
      "logsPanel": {
          "filter": " AND ".join(clauses),
      },
  }


def _append_section_tiles(
    tiles: list[JsonObject],
    *,
    y: int,
    title: str,
    charts: Sequence[DashboardChart],
    run_id: str | None,
) -> int:
  """Appends a section header and two-column chart tiles, returning next `y`."""
  tiles.append({
      "xPos": 0,
      "yPos": y,
      "width": _COLUMNS,
      "height": 1,
      "widget": section_header(title),
  })
  charts_y = y + 1
  num_rows = (len(charts) + 1) // 2
  for idx, chart in enumerate(charts):
    row, col = divmod(idx, 2)
    tiles.append({
        "xPos": col * _TILE_WIDTH,
        "yPos": charts_y + row * _TILE_HEIGHT,
        "width": _TILE_WIDTH,
        "height": _TILE_HEIGHT,
        "widget": xy_chart_widget(chart, run_id=run_id),
    })
  return charts_y + num_rows * _TILE_HEIGHT


def _dashboard_revision(
    *,
    dashboard_filters: Sequence[JsonObject],
    mosaic_layout: JsonObject,
) -> str:
  """Returns a 12-char content hash of the rendered dashboard structure."""
  payload = json.dumps(
      {"dashboardFilters": dashboard_filters, "mosaicLayout": mosaic_layout},
      sort_keys=True,
      separators=(",", ":"),
  )
  return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def render_dashboard(
    *,
    display_name: str = DEFAULT_DISPLAY_NAME,
    run_id: str | None = None,
    specs: Sequence[otel_registry.InstrumentSpec] | None = None,
) -> JsonObject:
  """Renders the dashboard as a Cloud Monitoring `Dashboard` JSON object."""
  tiles: list[JsonObject] = []
  y = 0
  for section_title, charts in charts_by_role(specs):
    y = _append_section_tiles(
        tiles,
        y=y,
        title=section_title,
        charts=charts,
        run_id=run_id,
    )
  tiles.append({
      "xPos": 0,
      "yPos": y,
      "width": _COLUMNS,
      "height": 1,
      "widget": section_header("Event Logs"),
  })
  tiles.append({
      "xPos": 0,
      "yPos": y + 1,
      "width": _COLUMNS,
      "height": _LOGS_PANEL_HEIGHT,
      "widget": logs_panel_widget(run_id=run_id),
  })
  dashboard_filters: list[JsonObject] = []
  if not run_id:
    dashboard_filters.append({
        "filterType": "METRIC_LABEL",
        "labelKey": RUN_ID_TEMPLATE_VAR,
        "templateVariable": RUN_ID_TEMPLATE_VAR,
    })
  mosaic_layout: JsonObject = {"columns": _COLUMNS, "tiles": tiles}
  labels = {
      "tunix": "rl",
      DASHBOARD_REV_LABEL: _dashboard_revision(
          dashboard_filters=dashboard_filters,
          mosaic_layout=mosaic_layout,
      ),
  }
  if run_id:
    labels["tunix_run_id"] = label_value(run_id)
  return {
      "displayName": display_name,
      "dashboardFilters": dashboard_filters,
      "labels": labels,
      "mosaicLayout": mosaic_layout,
  }


_GCLOUD_TIMEOUT_S = 30.0


def _run_gcloud(
    args: Sequence[str],
    *,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
) -> str:
  """Runs a non-interactive `gcloud` command and returns its stripped stdout."""
  try:
    result = run_cmd(
        ["gcloud", *args, "--quiet"],
        check=False,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=_GCLOUD_TIMEOUT_S,
    )
  except (OSError, subprocess.TimeoutExpired) as exc:
    raise RuntimeError(f"failed to invoke gcloud: {exc}") from exc
  if result.returncode != 0:
    detail = result.stderr.strip() or result.stdout.strip()
    raise RuntimeError(
        f"gcloud {' '.join(args[:3])} exited {result.returncode}: {detail}"
    )
  return result.stdout.strip()


def _resolve_project(
    project: str | None,
    *,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
) -> str:
  """Resolves the target GCP project from argument, env, or gcloud config."""
  candidate = (project or "").strip() or os.environ.get(
      "GOOGLE_CLOUD_PROJECT", ""
  ).strip()
  if not candidate:
    raw = _run_gcloud(["config", "get-value", "project"], run_cmd=run_cmd)
    candidate = "" if raw == "(unset)" else raw
  if not candidate:
    raise RuntimeError(
        "No GCP project configured (set GOOGLE_CLOUD_PROJECT, --project, or"
        " `gcloud config set project`)."
    )
  return candidate


def _dashboard_id_from_name(name: str) -> str:
  """Extracts the trailing dashboard id from `projects/<p>/dashboards/<id>`."""
  dashboard_id = name.strip().rsplit("/", 1)[-1]
  if not dashboard_id:
    raise RuntimeError(f"Unexpected dashboard resource name: {name!r}")
  return dashboard_id


def _apply_dashboard_config(
    gcloud_subcmd: Sequence[str],
    payload: Mapping[str, object],
    *,
    project: str,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
) -> JsonObject:
  """Writes `payload` to a temp JSON file and runs `gcloud` create/update."""
  tmp_path: str | None = None
  try:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as tmp:
      json.dump(payload, tmp, indent=2)
      tmp_path = tmp.name
    raw = _run_gcloud(
        [
            *gcloud_subcmd,
            f"--project={project}",
            f"--config-from-file={tmp_path}",
            "--format=json",
        ],
        run_cmd=run_cmd,
    )
    return json.loads(raw)
  finally:
    if tmp_path is not None and os.path.exists(tmp_path):
      os.unlink(tmp_path)


def _find_owned_dashboard(
    listed: object, display_name: str
) -> tuple[str, str | None, str | None] | None:
  """Finds `(resource_name, existing_rev, etag)` for the shared template."""
  if not isinstance(listed, Sequence):
    return None
  for entry in listed:
    if (
        not isinstance(entry, Mapping)
        or entry.get("displayName") != display_name
    ):
      continue
    labels = entry.get("labels")
    if (
        not isinstance(labels, Mapping)
        or labels.get("tunix") != "rl"
        or "tunix_run_id" in labels
    ):
      continue
    rev = labels.get(DASHBOARD_REV_LABEL)
    etag = entry.get("etag")
    return (
        str(entry["name"]),
        str(rev) if isinstance(rev, str) else None,
        str(etag) if isinstance(etag, str) else None,
    )
  return None


def ensure_dashboard(
    *,
    display_name: str = DEFAULT_DISPLAY_NAME,
    project: str | None = None,
    specs: Sequence[otel_registry.InstrumentSpec] | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[str, str, EnsureAction]:
  """Finds, updates in place, or creates one shared template dashboard.

  The template dashboard always leaves `run_id=None` so every run in `project`
  shares one template and isolates its metric charts via URL filters (the
  `logsPanel` shows all runs in `project`; filter by `labels."tunix.run_id"` in
  Logs Explorer). Only shared template dashboards carrying
  `labels["tunix"] == "rl"` without `labels["tunix_run_id"]` are matched.
  Whenever registered instruments change (`labels["tunix_dashboard_rev"]`
  differs), the existing dashboard is updated in place so the `dashboard_id` and
  URL stay stable.

  Args:
    display_name: Shared template dashboard display name.
    project: Target GCP project ID, or None to resolve from env / gcloud.
    specs: Optional explicit instrument specs (defaults to global registry).
    run_cmd: Subprocess runner (injectable for tests).

  Returns:
    `(dashboard_id, resolved_project, action)` where `action` is `"created"`,
    `"reused"`, or `"updated"`.
  """
  resolved_project = _resolve_project(project, run_cmd=run_cmd)
  desired = render_dashboard(
      display_name=display_name,
      run_id=None,
      specs=specs,
  )
  desired_rev = cast(Mapping[str, str], desired["labels"])[DASHBOARD_REV_LABEL]
  list_args = [
      "monitoring",
      "dashboards",
      "list",
      f"--project={resolved_project}",
      "--format=json",
  ]
  listed = json.loads(_run_gcloud(list_args, run_cmd=run_cmd) or "[]")
  found = _find_owned_dashboard(listed, display_name)
  if found is None:
    created = _apply_dashboard_config(
        ["monitoring", "dashboards", "create"],
        desired,
        project=resolved_project,
        run_cmd=run_cmd,
    )
    return (
        _dashboard_id_from_name(str(created["name"])),
        resolved_project,
        "created",
    )
  resource_name, existing_rev, etag = found
  dash_id = _dashboard_id_from_name(resource_name)
  if existing_rev == desired_rev:
    return dash_id, resolved_project, "reused"
  update_payload = {**desired, **({"etag": etag} if etag else {})}
  _apply_dashboard_config(
      ["monitoring", "dashboards", "update", resource_name],
      update_payload,
      project=resolved_project,
      run_cmd=run_cmd,
  )
  return dash_id, resolved_project, "updated"


def main(argv: Sequence[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument(
      "--display_name",
      default=DEFAULT_DISPLAY_NAME,
      help="Dashboard display name.",
  )
  parser.add_argument(
      "--run_id",
      default="",
      help="Restrict every chart to this tunix_run_id (empty: all runs).",
  )
  parser.add_argument(
      "--project",
      default="",
      help=(
          "GCP project ID for --ensure (defaults to GOOGLE_CLOUD_PROJECT or"
          " gcloud config)."
      ),
  )
  parser.add_argument(
      "--output",
      default="-",
      help="Output JSON path (`-` for stdout).",
  )
  parser.add_argument(
      "--ensure",
      action="store_true",
      help=(
          "Ensure the shared template dashboard exists and is up to date in"
          " Cloud Monitoring, then print its URL."
      ),
  )
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)
  if args.ensure:
    dash_id, project, _ = ensure_dashboard(
        display_name=args.display_name,
        project=args.project or None,
    )
    sys.stdout.write(
        dashboard_url(
            dashboard_id=dash_id,
            project=project,
            run_id=args.run_id or None,
        )
        + "\n"
    )
    return
  dashboard = render_dashboard(
      display_name=args.display_name,
      run_id=args.run_id or None,
  )
  text = json.dumps(dashboard, indent=2) + "\n"
  if args.output == "-":
    sys.stdout.write(text)
  else:
    with open(args.output, "w") as f:
      f.write(text)


if __name__ == "__main__":
  main()
