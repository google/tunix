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

"""Test helpers for reading back OpenTelemetry metrics in dist_rl tests."""

import collections
from collections.abc import Iterator
import itertools
from typing import Any

from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.dist_rl.common import otel_metrics
from tunix.dist_rl.common import otel_registry


def iter_metrics(
    reader: sdk_metrics_export.InMemoryMetricReader,
) -> Iterator[sdk_metrics_export.Metric]:
  """Yields every exported OTel metric currently held by `reader`."""
  data = reader.get_metrics_data()
  resource_metrics = data.resource_metrics if data is not None else ()
  scope_metrics = itertools.chain.from_iterable(
      rm.scope_metrics for rm in resource_metrics
  )
  return itertools.chain.from_iterable(sm.metrics for sm in scope_metrics)


def collect_metrics(
    reader: sdk_metrics_export.InMemoryMetricReader,
) -> collections.defaultdict[str, list[tuple[Any, int | None, dict[str, Any]]]]:
  """Reads every data point currently held by `reader`.

  Args:
    reader: The in-memory reader attached to the test `MeterProvider`.

  Returns:
    `{metric_name: [(value_or_sum, count_or_none, attributes), ...]}`, where
    histograms report `(sum, count, attributes)` and counters or gauges report
    `(value, None, attributes)`. Empty when nothing has been recorded.
  """
  collected = collections.defaultdict(list)
  for metric in iter_metrics(reader):
    for dp in metric.data.data_points:
      attributes = dict(dp.attributes or {})
      if isinstance(dp, sdk_metrics_export.NumberDataPoint):
        collected[metric.name].append((dp.value, None, attributes))
      else:
        collected[metric.name].append((dp.sum, dp.count, attributes))
  return collected


def collect_metric_kinds_and_points(
    reader: sdk_metrics_export.InMemoryMetricReader,
) -> tuple[
    dict[str, str],
    dict[str, list[tuple[dict[str, object], float]]],
]:
  """Returns `(kinds_by_name, numeric_points_by_name)` from `reader`."""
  kinds: dict[str, str] = {}
  points: dict[str, list[tuple[dict[str, object], float]]] = {}
  for metric in iter_metrics(reader):
    if isinstance(metric.data, sdk_metrics_export.Sum):
      kinds[metric.name] = "counter"
    elif isinstance(metric.data, sdk_metrics_export.Gauge):
      kinds[metric.name] = "gauge"
    else:
      kinds[metric.name] = "histogram"
    points[metric.name] = [
        (dict(dp.attributes or {}), float(dp.value))
        for dp in metric.data.data_points
        if isinstance(dp, sdk_metrics_export.NumberDataPoint)
    ]
  return kinds, points


def points_by_attr(
    points: dict[str, list[tuple[dict[str, object], float]]],
    spec: otel_registry.InstrumentSpec,
    attr: str,
) -> dict[object, float]:
  """Indexes collected numeric points for `spec` by attribute key `attr`."""
  return {a[attr]: v for a, v in points[spec.name]}


def full_ft_snapshot(**overrides: float) -> dict[str, float]:
  """Returns a complete fault-tolerance metrics snapshot with optional edits."""
  keys = (
      [key for _, key in otel_metrics.FT_FLEET_KEYS]
      + [otel_metrics.FT_ACTIVE_RATIO_KEY]
      + [key for _, key in otel_metrics.FT_DEGRADED_KEYS]
      + [key for _, key in otel_metrics.FT_EVENT_KEYS]
  )
  snap = {key: 0.0 for key in keys}
  snap.update(overrides)
  return snap
