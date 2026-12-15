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

r"""Exports Tunix RL OTel metrics grouped by performance factor.

Usage:

  # Online (Cloud Monitoring):
  python -m tunix.deployment.export_otel_metrics \
      --run_id=<tunix_run_id> --project=<gcp_project> --hours=2

  # Offline (local ChunkedJsonlMetricExporter directory):
  python -m tunix.deployment.export_otel_metrics \
      --jsonl_dir=/tmp/otel_export [--run_id=<tunix_run_id>] [--format=json]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
import datetime
import json
import math
import os
import pathlib
import subprocess
import sys
from typing import Any, NamedTuple
import urllib.error
import urllib.parse
import urllib.request

from tunix.deployment import otel_dashboard
from tunix.rl.common import otel_registry

_CM_URL = "https://monitoring.googleapis.com/v3/projects/{}/timeSeries"
_TIMEOUT_S = 30.0
_MAX_PAGES = 20
_ALIGN_S = int(otel_dashboard.ALIGNMENT_PERIOD.removesuffix("s"))

JsonObj = dict[str, Any]
FetchJson = Callable[[str], Mapping[str, Any]]
RunCmd = Callable[..., subprocess.CompletedProcess[str]]
_SeriesKey = tuple[str, tuple[tuple[str, str], ...], int]
_JsonlPoint = tuple[_SeriesKey, Mapping[str, Any]]


class _HistSample(NamedTuple):
  count: int
  total: float
  bounds: list[float]
  bucket_counts: list[int]
  max_val: float | None


def _parse_utc(raw: str) -> datetime.datetime:
  """Parses an ISO-8601 timestamp into UTC."""
  dt = datetime.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
  if dt.tzinfo is None:
    dt = dt.replace(tzinfo=datetime.timezone.utc)
  return dt.astimezone(datetime.timezone.utc)


def _resolve_window(
    hours: float, start: str | None, end: str | None
) -> tuple[str, str]:
  """Validates and formats UTC RFC3339 `(start, end)` query bounds."""
  utc = datetime.timezone.utc
  end_dt = _parse_utc(end) if end else datetime.datetime.now(utc)
  if start:
    start_dt = _parse_utc(start)
  else:
    if isinstance(hours, bool) or not math.isfinite(hours) or hours <= 0:
      raise ValueError(f"hours must be positive and finite, got {hours!r}.")
    start_dt = end_dt - datetime.timedelta(hours=hours)
  if start_dt >= end_dt:
    raise ValueError(f"start ({start_dt}) must precede end ({end_dt}).")
  fmt = "%Y-%m-%dT%H:%M:%SZ"
  return start_dt.strftime(fmt), end_dt.strftime(fmt)


def _percentile(
    bounds: Sequence[float],
    counts: Sequence[int],
    quantile: float,
    observed_max: float | None,
) -> tuple[float | None, bool]:
  """Interpolates `quantile` in [0, 1]; returns `(value, is_lower_bound)`."""
  total = sum(counts)
  if total <= 0 or not bounds:
    return None, False
  target, cumulative = quantile * total, 0
  for idx, count in enumerate(counts):
    if not count or cumulative + count < target:
      cumulative += count
      continue
    frac = (target - cumulative) / count
    # Overflow bucket (> bounds[-1]): interpolate to observed_max if known
    # (JSONL), else return bounds[-1] as an honest lower bound (CM).
    if idx >= len(bounds):
      if observed_max is not None and observed_max > bounds[-1]:
        return round(bounds[-1] + (observed_max - bounds[-1]) * frac, 4), False
      return round(bounds[-1], 4), True
    lower = 0.0 if idx == 0 else bounds[idx - 1]
    return round(lower + (bounds[idx] - lower) * frac, 4), False
  return None, False


def _merge_hist(
    group: dict[str, str], samples: Sequence[_HistSample]
) -> JsonObj | None:
  """Merges `_HistSample` entries into one summary row."""
  total_count = sum(sample.count for sample in samples)
  if total_count <= 0:
    return None
  distinct_bounds = {tuple(s.bounds) for s in samples if s.bounds}
  bounds = (
      list(next(iter(distinct_bounds))) if len(distinct_bounds) == 1 else []
  )
  width = max((len(s.bucket_counts) for s in samples), default=0)
  merged = [
      sum(s.bucket_counts[i] for s in samples if i < len(s.bucket_counts))
      for i in range(width)
  ]
  max_vals = [s.max_val for s in samples if s.max_val is not None]
  observed_max = max(max_vals) if max_vals else None
  row: JsonObj = {
      "group": group,
      "count": total_count,
      "mean": round(sum(s.total for s in samples) / total_count, 4),
  }
  for key, quantile in (("p50", 0.50), ("p99", 0.99)):
    val, is_lower = _percentile(bounds, merged, quantile, observed_max)
    if val is not None:
      row[key] = val
      if is_lower:
        row[f"{key}_lower_bound"] = True
  if observed_max is not None:
    row["max"] = round(observed_max, 4)
  return row


def _scalar_row(
    spec: otel_registry.InstrumentSpec,
    group: dict[str, str],
    values: Sequence[float],
) -> JsonObj:
  """Summarizes chronological scalar values into one compact dict."""
  row: JsonObj = {
      "group": group,
      "count": len(values),
      "latest": round(values[-1], 4),
      "mean": round(sum(values) / len(values), 4),
      "max": round(max(values), 4),
  }
  if spec.name == otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name:
    row["chip_hours"] = round(sum(values) * (_ALIGN_S / 3600.0), 4)
  return row


def _cm_fetcher(project: str, token: str) -> FetchJson:
  """Builds a Cloud Monitoring REST GET helper using a Bearer token."""

  def _fetch(url: str) -> Mapping[str, Any]:
    headers = {
        "Authorization": f"Bearer {token}",
        "x-goog-user-project": project,
    }
    try:
      with urllib.request.urlopen(
          urllib.request.Request(url, headers=headers), timeout=_TIMEOUT_S
      ) as resp:
        return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
      # 404 means the metric has never been written in this project (-> N/A).
      if exc.code == 404:
        return {"timeSeries": []}
      body = exc.read().decode("utf-8", errors="replace")[:300]
      raise RuntimeError(
          f"Cloud Monitoring HTTP {exc.code}: {body or exc.reason}"
      ) from exc

  return _fetch


def _cm_series_row(
    spec: otel_registry.InstrumentSpec, series: Mapping[str, Any]
) -> JsonObj | None:
  """Converts one Cloud Monitoring TimeSeries object into a summary row."""
  labels = series.get("metric", {}).get("labels", {})
  group = {k: str(labels[k]) for k in spec.group_by if k in labels}
  points = sorted(
      series.get("points", ()), key=lambda pt: pt["interval"]["endTime"]
  )
  if not points:
    return None
  if spec.kind == "histogram":
    samples: list[_HistSample] = []
    for pt in points:
      dist = pt["value"]["distributionValue"]
      count = int(dist.get("count", 0))
      bounds = [
          float(b)
          for b in (
              dist.get("bucketOptions", {})
              .get("explicitBuckets", {})
              .get("bounds", ())
          )
      ]
      samples.append(
          _HistSample(
              count=count,
              total=float(dist.get("mean", 0.0)) * count,
              bounds=bounds,
              bucket_counts=[int(c) for c in dist.get("bucketCounts", ())],
              max_val=None,
          )
      )
    return _merge_hist(group, samples)
  values = [
      float(v["doubleValue"] if "doubleValue" in v else v["int64Value"])
      for pt in points
      if (v := pt["value"]) and ("doubleValue" in v or "int64Value" in v)
  ]
  return _scalar_row(spec, group, values) if values else None


def _query_cm_spec(
    spec: otel_registry.InstrumentSpec,
    project: str,
    run_id: str,
    start: str,
    end: str,
    fetch_json: FetchJson,
) -> list[JsonObj]:
  """Queries Cloud Monitoring pages and summarizes one `InstrumentSpec`."""
  charts = otel_dashboard.charts_from_spec(spec)
  if not charts:
    # Specs with `show_on_dashboard=False` return no charts; skip CM queries.
    return []
  chart = charts[0]
  metric_type = f"{otel_dashboard.METRIC_PREFIX}/{spec.name}"
  metric_filter = (
      f"metric.type={json.dumps(metric_type)} AND"
      f" {otel_dashboard.RUN_ID_LABEL}={json.dumps(run_id)}"
  )
  aligner, reducer = (
      ("ALIGN_DELTA", "REDUCE_SUM")
      if spec.kind == "histogram"
      else (chart.aligner, chart.reducer)
  )
  params: list[tuple[str, str]] = [
      ("filter", metric_filter),
      ("interval.startTime", start),
      ("interval.endTime", end),
      ("aggregation.alignmentPeriod", otel_dashboard.ALIGNMENT_PERIOD),
      ("aggregation.perSeriesAligner", aligner),
      ("aggregation.crossSeriesReducer", reducer),
  ] + [("aggregation.groupByFields", field) for field in chart.group_by]
  rows: list[JsonObj] = []
  page_token = ""
  base_url = _CM_URL.format(urllib.parse.quote(project, safe=""))
  for _ in range(_MAX_PAGES):
    query_params = list(params)
    if page_token:
      query_params.append(("pageToken", page_token))
    body = fetch_json(f"{base_url}?{urllib.parse.urlencode(query_params)}")
    rows.extend(
        row
        for ts in body.get("timeSeries", ())
        if (row := _cm_series_row(spec, ts)) is not None
    )
    if not (page_token := str(body.get("nextPageToken", ""))):
      break
  else:
    raise RuntimeError(
        f"{spec.name}: Cloud Monitoring query exceeded {_MAX_PAGES} pages."
    )
  return sorted(rows, key=lambda r: tuple(sorted(r["group"].items())))


def _iter_jsonl_resources(
    root: pathlib.Path,
) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
  """Yields `(run_id, worker_key, resource_metrics)` from `metrics_*.jsonl`."""
  if not root.is_dir():
    raise ValueError(f"jsonl_dir does not exist: {root}")
  for path in sorted(root.glob("metrics_*.jsonl")):
    for raw in path.read_text(encoding="utf-8").splitlines():
      if not raw.strip():
        continue
      for res_metrics in json.loads(raw).get("resource_metrics", ()):
        res_attrs = res_metrics.get("resource", {}).get("attributes", {})
        rec_run_id = str(res_attrs.get("tunix.run_id", ""))
        worker_key = (
            f"{res_attrs.get('tunix.role', '')}:"
            f"{res_attrs.get('tunix.worker_id', '')}:"
            f"{res_attrs.get('service.name', '')}"
        )
        yield rec_run_id, worker_key, res_metrics


def _jsonl_hist_row(
    group: dict[str, str], items: Sequence[_JsonlPoint]
) -> JsonObj | None:
  """Merges cumulative JSONL histogram points by latest snapshot per series."""
  latest: dict[_SeriesKey, Mapping[str, Any]] = {}
  for series_key, dp in items:
    prev = latest.get(series_key)
    if prev is None or dp["time_unix_nano"] >= prev["time_unix_nano"]:
      latest[series_key] = dp
  samples: list[_HistSample] = []
  for dp in latest.values():
    raw_max = dp.get("max")
    # Empty OTel SDK histograms serialize `max` as `-inf`; ignore non-finite.
    max_val = (
        float(raw_max)
        if isinstance(raw_max, (int, float)) and math.isfinite(raw_max)
        else None
    )
    samples.append(
        _HistSample(
            count=int(dp["count"]),
            total=float(dp["sum"]),
            bounds=[float(b) for b in dp.get("explicit_bounds", ())],
            bucket_counts=[int(c) for c in dp.get("bucket_counts", ())],
            max_val=max_val,
        )
    )
  return _merge_hist(group, samples)


def _series_bucket_samples(
    kind: otel_registry.Kind,
    pts: Sequence[tuple[int, float]],
) -> Iterator[tuple[int, float]]:
  """Yields `(bucket_idx, value_or_delta)` for one JSONL series."""
  bucket_ns = _ALIGN_S * 1_000_000_000
  if kind != "counter":
    for t_ns, val in pts:
      yield t_ns // bucket_ns, val
    return
  prev_v = 0.0
  for t_ns, val in pts:
    if val >= prev_v:
      yield t_ns // bucket_ns, val - prev_v
    prev_v = val


def _jsonl_aligned_values(
    spec: otel_registry.InstrumentSpec, items: Sequence[_JsonlPoint]
) -> list[float]:
  """Aligns and reduces JSONL counter/gauge series to match Cloud Monitoring."""
  aligner, reducer = spec.effective_aggregations[0]
  by_series: dict[_SeriesKey, list[tuple[int, float]]] = {}
  for series_key, dp in items:
    by_series.setdefault(series_key, []).append(
        (int(dp["time_unix_nano"]), float(dp["value"]))
    )
  buckets: dict[int, dict[_SeriesKey, list[float]]] = {}
  for series_key, pts in by_series.items():
    pts.sort()
    for bucket, sample in _series_bucket_samples(spec.kind, pts):
      buckets.setdefault(bucket, {}).setdefault(series_key, []).append(sample)
  reduce_fn: Callable[[Sequence[float]], float] = {
      "REDUCE_SUM": sum,
      "REDUCE_MAX": max,
      "REDUCE_MEAN": lambda vals: sum(vals) / len(vals),
  }[reducer]
  align_fn: Callable[[Sequence[float]], float] = {
      "ALIGN_RATE": lambda vals: sum(vals) / _ALIGN_S,
      "ALIGN_MAX": max,
      "ALIGN_MEAN": lambda vals: sum(vals) / len(vals),
  }[aligner]
  return [
      reduce_fn([align_fn(vals) for vals in buckets[b].values()])
      for b in sorted(buckets)
  ]


def _summarize_jsonl_spec(
    spec: otel_registry.InstrumentSpec, points: Sequence[_JsonlPoint]
) -> list[JsonObj]:
  """Summarizes raw JSONL OTel data points for one `InstrumentSpec`."""
  by_group: dict[tuple[tuple[str, str], ...], list[_JsonlPoint]] = {}
  for series_key, dp in points:
    attrs = dp.get("attributes", {})
    group_key = tuple((k, str(attrs[k])) for k in spec.group_by if k in attrs)
    by_group.setdefault(group_key, []).append((series_key, dp))
  rows: list[JsonObj] = []
  for group_key in sorted(by_group):
    group, items = dict(group_key), by_group[group_key]
    if spec.kind == "histogram":
      row = _jsonl_hist_row(group, items)
    else:
      vals = _jsonl_aligned_values(spec, items)
      row = _scalar_row(spec, group, vals) if vals else None
    if row is not None:
      rows.append(row)
  return rows


def _build_report(
    source: Mapping[str, object],
    summarize: Callable[[otel_registry.InstrumentSpec], list[JsonObj]],
    specs: Sequence[otel_registry.InstrumentSpec] | None,
) -> JsonObj:
  """Packages per-metric summaries by bottleneck factor, then fallback role."""
  return {
      "source": dict(source),
      "sections": [
          {
              "section": sec,
              "title": otel_registry.section_title(sec),
              "metrics": [
                  {
                      "name": spec.name,
                      "kind": spec.kind,
                      "unit": spec.effective_y_label,
                      "series": summarize(spec),
                  }
                  for spec in sec_specs
              ],
          }
          for sec, sec_specs in otel_registry.specs_by_section(specs).items()
      ],
  }


def export_from_cloud_monitoring(
    *,
    run_id: str,
    project: str | None = None,
    hours: float = 2.0,
    start: str | None = None,
    end: str | None = None,
    specs: Sequence[otel_registry.InstrumentSpec] | None = None,
    run_cmd: RunCmd = subprocess.run,
    fetch_json: FetchJson | None = None,
) -> JsonObj:
  """Exports registered metrics for `run_id` from Cloud Monitoring.

  Args:
    run_id: `tunix_run_id` label value to query.
    project: Target GCP project ID (resolved from env/gcloud if omitted).
    hours: Lookback window in hours when `start` is omitted.
    start: Optional UTC ISO-8601 window start.
    end: Optional UTC ISO-8601 window end (defaults to now).
    specs: Optional explicit specs (defaults to global `otel_registry`).
    run_cmd: Injectable subprocess runner for tests.
    fetch_json: Injectable REST GET callable for tests.

  Returns:
    Report dictionary grouped by bottleneck factor, then fallback role.
  """
  if not run_id.strip():
    raise ValueError("run_id must be non-empty for Cloud Monitoring export.")
  start_s, end_s = _resolve_window(hours, start, end)
  proj = otel_dashboard.resolve_project(project, run_cmd=run_cmd)
  fetcher = fetch_json or _cm_fetcher(
      proj,
      otel_dashboard.run_gcloud(
          ["auth", "application-default", "print-access-token"],
          run_cmd=run_cmd,
      ),
  )
  source = {
      "mode": "cloud_monitoring",
      "project": proj,
      "run_id": run_id,
      "start": start_s,
      "end": end_s,
  }
  return _build_report(
      source,
      lambda spec: _query_cm_spec(spec, proj, run_id, start_s, end_s, fetcher),
      specs,
  )


def _collect_metric_points(
    worker_key: str,
    metric: Mapping[str, Any],
    points_by_name: dict[str, list[_JsonlPoint]],
) -> None:
  """Appends validated JSONL data points for one metric into `points_by_name`."""
  name, data = metric["name"], metric["data"]
  temp = data.get("aggregation_temporality")
  if temp is not None and int(temp) != 2:
    raise ValueError(
        f"{name}: expected cumulative temporality (2), got {temp!r}."
    )
  bucket = points_by_name.setdefault(name, [])
  for dp in data.get("data_points", ()):
    # Attributes define series identity; start time separates restarts
    # (OTel SDK emits `start_time_unix_nano: null` on synchronous DELTA gauges).
    attr_key = tuple(
        sorted((k, str(v)) for k, v in dp.get("attributes", {}).items())
    )
    series_key = (
        worker_key,
        attr_key,
        int(dp.get("start_time_unix_nano") or 0),
    )
    bucket.append((series_key, dp))


def export_from_jsonl(
    *,
    jsonl_dir: str | os.PathLike[str],
    run_id: str | None = None,
    specs: Sequence[otel_registry.InstrumentSpec] | None = None,
) -> JsonObj:
  """Exports registered metrics from local `ChunkedJsonlMetricExporter` files.

  Args:
    jsonl_dir: Local directory containing `metrics_*.jsonl` chunk files.
    run_id: Optional `tunix.run_id` filter; required if multiple runs exist.
    specs: Optional explicit specs (defaults to global `otel_registry`).

  Returns:
    Report dictionary grouped by bottleneck factor, then fallback role.
  """
  root = pathlib.Path(jsonl_dir)
  points_by_name: dict[str, list[_JsonlPoint]] = {}
  seen_runs: set[str] = set()
  for rec_run_id, worker_key, res_metrics in _iter_jsonl_resources(root):
    if rec_run_id:
      seen_runs.add(rec_run_id)
    if run_id and rec_run_id != run_id:
      continue
    for scope_metrics in res_metrics.get("scope_metrics", ()):
      for metric in scope_metrics.get("metrics", ()):
        _collect_metric_points(worker_key, metric, points_by_name)
  if not run_id and len(seen_runs) > 1:
    raise ValueError(
        f"Multiple tunix.run_id values found in {root}: {sorted(seen_runs)}."
        " Pass --run_id to select one."
    )
  source = {"mode": "jsonl", "jsonl_dir": str(root), "run_id": run_id or ""}
  return _build_report(
      source,
      lambda spec: _summarize_jsonl_spec(
          spec, points_by_name.get(spec.name, ())
      ),
      specs,
  )


def _fmt_num(val: float) -> str:
  return str(int(val)) if val.is_integer() else f"{val:.6g}"


def _format_series_line(
    metric: Mapping[str, Any], series: Mapping[str, Any]
) -> str:
  """Formats one grouped metric series as a Markdown table row."""
  group_str = ", ".join(f"{k}={v}" for k, v in series["group"].items()) or "-"
  parts = [
      f"{key}{'>=' if series.get(f'{key}_lower_bound') else '='}"
      f"{_fmt_num(float(series[key]))}"
      for key in ("p50", "p99", "latest", "mean", "max", "chip_hours")
      if key in series
  ]
  return (
      f"| `{metric['name']}` | {group_str} | {metric['unit']} |"
      f" {', '.join(parts)} (n={series['count']}) |"
  )


def format_markdown(report: Mapping[str, Any]) -> str:
  """Formats an exported metrics report as compact LLM-readable Markdown."""
  meta = ", ".join(f"{k}={v}" for k, v in report["source"].items() if v)
  lines = ["# Tunix RL OTel Metrics Export", f"- Source: {meta}", ""]
  for sec in report["sections"]:
    lines.extend((
        f"## {sec['title']}",
        "| Metric | Group | Unit | Summary |",
        "| :--- | :--- | :--- | :--- |",
    ))
    for metric in sec["metrics"]:
      if not metric["series"]:
        lines.append(f"| `{metric['name']}` | - | {metric['unit']} | N/A |")
      else:
        lines.extend(_format_series_line(metric, s) for s in metric["series"])
    lines.append("")
  return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses and validates CLI flags for online vs. offline export modes."""
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--run_id", default="", help="Filter by tunix_run_id.")
  parser.add_argument("--project", default="", help="GCP project (online).")
  parser.add_argument(
      "--hours", type=float, default=None, help="Lookback hours (online)."
  )
  parser.add_argument("--start", default="", help="UTC ISO-8601 window start.")
  parser.add_argument("--end", default="", help="UTC ISO-8601 window end.")
  parser.add_argument("--jsonl_dir", default="", help="Offline JSONL dir.")
  parser.add_argument(
      "--format", choices=("markdown", "json"), default="markdown", dest="fmt"
  )
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)
  if args.jsonl_dir and (
      args.project or args.start or args.end or args.hours is not None
  ):
    parser.error(
        "--project/--hours/--start/--end cannot be used with --jsonl_dir."
    )
  if not args.jsonl_dir and not args.run_id.strip():
    parser.error("Provide --run_id (online mode) or --jsonl_dir (offline).")
  return args


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entrypoint for exporting Tunix RL OTel metrics."""
  args = _parse_args(argv)
  if args.jsonl_dir:
    report = export_from_jsonl(
        jsonl_dir=args.jsonl_dir, run_id=args.run_id or None
    )
  else:
    report = export_from_cloud_monitoring(
        run_id=args.run_id,
        project=args.project or None,
        hours=2.0 if args.hours is None else args.hours,
        start=args.start or None,
        end=args.end or None,
    )
  has_data = any(
      any(m["series"] for m in sec["metrics"]) for sec in report["sections"]
  )
  if not has_data:
    sys.stderr.write("Warning: no OTel metric series matched the query.\n")
  if args.fmt == "json":
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
  else:
    sys.stdout.write(format_markdown(report))


if __name__ == "__main__":
  main()
