# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cross-process reduction of buffered metrics for multi-controller jobs.

Summarizes each JAX process's buffered values into fixed `(6,)` `float64`
sufficient statistics, exchanges a small JSON metadata header and one lossless
`float64` table via `multihost_utils.process_allgather`, and combines them into
the exact global scalar without pickling or mutating a global reducer registry.

Unlike `tunix.perf.metrics`, this module depends on JAX.
"""

from __future__ import annotations

import collections
import json
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from absl import logging
import jax
from jax.experimental import multihost_utils
import numpy as np


class GlobalMetrics(dict):
  """Buffered metrics that already hold the globally reduced values."""


class _MetricPlan(NamedTuple):
  state: str
  wire_kind: str | None = None
  eps: float | None = None
  min_denom: float | None = None


_WEIGHTED_METRIC_FIELDS = ("unreduced_sum", "denominator", "eps", "min_denom")
_SENT, _GLOBAL, _UNSENDABLE, _UNSUPPORTED = (
    "sent",
    "global",
    "unsendable",
    "unsupported",
)
_NUM_STATS = 6
_EMPTY_SCALAR_STATS = np.array(
    [0.0, 0.0, 0.0, 0.0, np.inf, -np.inf], dtype=np.float64
)
_NUMPY_REDUCERS: tuple[tuple[Callable[..., Any], str], ...] = (
    (np.mean, "mean"),
    (np.sum, "sum"),
    (np.min, "min"),
    (np.max, "max"),
    (np.std, "std"),
    (np.nanmean, "nanmean"),
    (np.nansum, "nansum"),
    (np.nanmin, "nanmin"),
    (np.nanmax, "nanmax"),
    (np.nanstd, "nanstd"),
)
_TAGGED_REDUCER_KINDS = frozenset({
    "weighted_mean",
    "global_weighted_mean",
    "mean_of_means",
})
_WEIGHTED_KINDS = frozenset({"weighted_mean", "global_weighted_mean"})


def _keep_reduced(values: Any) -> float:
  """Returns the pre-reduced global scalar for `RLCluster._log_metrics`."""
  return float(np.asarray(values).item())


def _reducer_kind(reducer: Callable[..., Any]) -> str | None:
  """Maps a NumPy or `cross_process_kind`-tagged reducer to its wire kind."""
  for fn, kind in _NUMPY_REDUCERS:
    if reducer is fn:
      return kind
  kind = getattr(reducer, "cross_process_kind", None)
  if isinstance(kind, str) and kind in _TAGGED_REDUCER_KINDS:
    return kind
  return None


def _is_weighted_metric(value: Any) -> bool:
  return all(hasattr(value, field) for field in _WEIGHTED_METRIC_FIELDS)


def _is_pearson_metric(value: Any) -> bool:
  return getattr(value, "cross_process_weighted_kind", None) == "pearson"


def _to_numeric_float64(value: Any) -> np.ndarray | None:
  """Converts a host value to a float64 ndarray, or None if non-numeric."""
  if isinstance(value, (str, bytes)):
    return None
  try:
    array = np.asarray(value)
  except (TypeError, ValueError):
    return None
  if (
      array.dtype.kind not in "biuf"
      and array.dtype.type.__module__ != "ml_dtypes"
  ):
    return None
  return array.astype(np.float64)


def _scalar_stats(values: Sequence[Any], nan_aware: bool) -> np.ndarray | None:
  """Computes `[count, total, mean, m2, vmin, vmax]` from local scalar values."""
  parts = []
  for value in values:
    arr = _to_numeric_float64(value)
    if arr is None:
      return None
    parts.append(arr.reshape(-1))
  x = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
  if nan_aware:
    x = x[~np.isnan(x)]
  if x.size == 0:
    return _EMPTY_SCALAR_STATS.copy()
  if np.isnan(x).any():
    return np.array(
        [float(x.size), np.nan, np.nan, np.nan, np.nan, np.nan],
        dtype=np.float64,
    )
  n, total = float(x.size), float(x.sum())
  mean = total / n
  m2 = float(np.sum((x - mean) ** 2))
  return np.array(
      [n, total, mean, m2, float(x.min()), float(x.max())], dtype=np.float64
  )


def _combine_pearson_rows(rows: np.ndarray) -> np.ndarray:
  """Combines `(M, 6)` `[c_xy, c_xx, c_yy, count, mean_x, mean_y]` via Chan."""
  ns = rows[:, 3]
  total_n = float(np.sum(ns))
  if total_n <= 0.0:
    return np.zeros(_NUM_STATS, dtype=np.float64)
  idx = int(np.argmax(ns > 0))
  sx, sy = rows[:, 4] - rows[idx, 4], rows[:, 5] - rows[idx, 5]
  mean_sx = float(np.sum(ns * sx) / total_n)
  mean_sy = float(np.sum(ns * sy) / total_n)
  dx, dy = sx - mean_sx, sy - mean_sy
  return np.array(
      [
          float(np.sum(rows[:, 0] + ns * dx * dy)),
          float(np.sum(rows[:, 1] + ns * dx * dx)),
          float(np.sum(rows[:, 2] + ns * dy * dy)),
          total_n,
          rows[idx, 4] + mean_sx,
          rows[idx, 5] + mean_sy,
      ],
      dtype=np.float64,
  )


def _scalar_weighted_stats(values: Sequence[Any]) -> np.ndarray | None:
  """Summarizes scalar `WeightedMetric` values into `[1, sum, denom, 0, 0, 0]`."""
  if any(getattr(type(v), "reduce", None) is not None for v in values):
    return None
  total_num = total_denom = 0.0
  for v in values:
    num, denom = _to_numeric_float64(v.unreduced_sum), _to_numeric_float64(
        v.denominator
    )
    if num is None or denom is None or num.size != 1 or denom.size != 1:
      return None
    total_num += float(num.reshape(-1)[0])
    total_denom += float(denom.reshape(-1)[0])
  return np.array(
      [1.0, total_num, total_denom, 0.0, 0.0, 0.0], dtype=np.float64
  )


def _pearson_local_stats(values: Sequence[Any]) -> np.ndarray | None:
  """Summarizes local `PearsonMetric` values into `(6,)` via Chan's formula."""
  if not all(_is_pearson_metric(v) for v in values):
    return None
  blocks = []
  for v in values:
    raw_sum = _to_numeric_float64(v.unreduced_sum)
    raw_denom = _to_numeric_float64(v.denominator)
    if raw_sum is None or raw_denom is None:
      return None
    sums, denoms = np.atleast_2d(raw_sum), np.atleast_2d(raw_denom)
    if (
        sums.ndim != 2
        or sums.shape[0] == 0
        or sums.shape[-1] != 3
        or denoms.shape != sums.shape
    ):
      return None
    blocks.append(np.concatenate([sums, denoms], axis=1))
  return _combine_pearson_rows(np.concatenate(blocks, axis=0))


def _weighted_entry(
    name: str, values: Sequence[Any], kind: str
) -> tuple[list[Any], np.ndarray | None]:
  """Summarizes local `WeightedMetric` or `PearsonMetric` values into `(6,)`."""
  unsendable = ([name, _UNSENDABLE, None, None, None], None)
  if not values:
    return (
        [name, _SENT, f"{kind}:empty", None, None],
        np.zeros(_NUM_STATS, dtype=np.float64),
    )
  if not all(_is_weighted_metric(v) for v in values):
    return unsendable
  bounds = {
      (
          None if v.eps is None else float(v.eps),
          None if v.min_denom is None else float(v.min_denom),
      )
      for v in values
  }
  if len(bounds) > 1:
    raise ValueError("weighted metrics must use consistent denominator bounds")
  eps, min_denom = next(iter(bounds))
  if _is_pearson_metric(values[0]):
    stats, suffix = _pearson_local_stats(values), "p"
  else:
    stats, suffix = _scalar_weighted_stats(values), "w"
  if stats is None:
    return unsendable
  return [name, _SENT, f"{kind}:{suffix}", eps, min_denom], stats


def _weighted_value_to_scalar(value: Any) -> float | None:
  """Reduces a single host-resident weighted metric to a scalar, or None."""
  if _is_pearson_metric(value):
    stats, wire_kind = _pearson_local_stats([value]), "mean_of_means:p"
  else:
    stats, wire_kind = _scalar_weighted_stats([value]), "mean_of_means:w"
  if stats is None:
    return None
  eps = None if value.eps is None else float(value.eps)
  min_denom = None if value.min_denom is None else float(value.min_denom)
  return _combine_weighted(stats[None, :], wire_kind, eps, min_denom)


def _local_entry(
    name: str, values: Sequence[Any], reducer: Callable[..., Any]
) -> tuple[list[Any], np.ndarray | None]:
  """Summarizes one locally buffered reducible metric into metadata + stats."""
  if any(
      isinstance(x, jax.Array) and not x.is_fully_addressable
      for x in jax.tree.leaves(list(values))
  ):
    return [name, _GLOBAL, None, None, None], None
  kind = _reducer_kind(reducer)
  if kind is None:
    module = getattr(reducer, "__module__", None)
    qualname = getattr(reducer, "__qualname__", None) or repr(reducer)
    desc = f"{module}.{qualname}" if module else qualname
    return [name, _UNSUPPORTED, desc, None, None], None

  host_values = jax.device_get(list(values))
  if kind in _WEIGHTED_KINDS:
    return _weighted_entry(name, host_values, kind)

  if kind == "mean_of_means":
    scalars = []
    for v in host_values:
      if _is_weighted_metric(v):
        scalar = _weighted_value_to_scalar(v)
        if scalar is None:
          return [name, _UNSENDABLE, None, None, None], None
        scalars.append(scalar)
      else:
        scalars.append(v)
    host_values = scalars
  stats = _scalar_stats(host_values, nan_aware=kind.startswith("nan"))
  if stats is None:
    return [name, _UNSENDABLE, None, None, None], None
  return [name, _SENT, kind, None, None], stats


def _allgather_json(payload: dict[str, Any]) -> list[dict[str, Any]]:
  """All-gathers a small JSON metadata dict from every JAX process."""
  local = np.frombuffer(
      json.dumps(payload, separators=(",", ":")).encode("utf-8"), dtype=np.uint8
  )
  with jax.transfer_guard("allow"):
    sizes = np.asarray(
        multihost_utils.process_allgather(np.asarray([local.size], np.int32))
    ).reshape(-1)
    width = 1 << max(int(sizes.max()) - 1, 0).bit_length()
    padded = np.zeros((width,), np.uint8)
    padded[: local.size] = local
    gathered = np.asarray(multihost_utils.process_allgather(padded)).reshape(
        sizes.size, width
    )
  return [
      json.loads(gathered[i, : sizes[i]].tobytes().decode("utf-8"))
      for i in range(sizes.size)
  ]


def _allgather_float64(table: np.ndarray) -> np.ndarray:
  """All-gathers a `(K, 6)` float64 table losslessly even when x64 is off."""
  packed = np.ascontiguousarray(table, dtype=np.float64).view(np.uint32)
  with jax.transfer_guard("allow"):
    gathered = np.asarray(multihost_utils.process_allgather(packed))
  return np.ascontiguousarray(gathered, dtype=np.uint32).view(np.float64)


def _combine_scalar(rows: np.ndarray, kind: str) -> float:
  """Reduces `(P, 6)` scalar sufficient statistics to one global float."""
  base = kind.removeprefix("nan")
  active = rows[:, 0] > 0
  if base == "sum":
    return float(rows[active, 1].sum()) if active.any() else 0.0
  if not active.any():
    return float(np.nan)
  if base == "min":
    return float(np.min(rows[active, 4]))
  if base == "max":
    return float(np.max(rows[active, 5]))
  total_n = float(rows[active, 0].sum())
  if base in ("mean", "mean_of_means"):
    return float(rows[active, 1].sum() / total_n)
  a_n, a_mean, a_m2 = rows[active, 0], rows[active, 2], rows[active, 3]
  shifted = a_mean - a_mean[0]
  delta = shifted - float(np.sum(a_n * shifted) / total_n)
  total_m2 = float(np.sum(a_m2 + a_n * delta * delta))
  return float(np.sqrt(max(total_m2, 0.0) / total_n))


def _combine_weighted(
    rows: np.ndarray, wire_kind: str, eps: float | None, min_denom: float | None
) -> float:
  """Reduces `(P, 6)` weighted or Pearson sufficient statistics to a float."""
  if wire_kind.endswith(":empty"):
    return 0.0
  if wire_kind.endswith(":p"):
    c_xy, c_xx, c_yy, total_n, _, _ = _combine_pearson_rows(rows)
    if total_n <= 0.0:
      return 0.0
    num, denom = c_xy, float(np.sqrt(max(c_xx * c_yy, 0.0)))
  else:
    active = rows[:, 0] > 0
    if not active.any():
      return 0.0
    num, denom = float(rows[active, 1].sum()), float(rows[active, 2].sum())
  if eps is not None:
    denom += eps
  if min_denom is not None:
    denom = max(denom, min_denom)
  return float(num / denom) if denom != 0.0 else 0.0


def _resolve_sent_plan(
    name: str, entries: Sequence[tuple[int, list[Any]]]
) -> _MetricPlan | None:
  """Validates wire kinds and denominator bounds for `_SENT` entries."""
  base_kinds: dict[str, list[int]] = collections.defaultdict(list)
  subtypes: set[str] = set()
  bounds: set[tuple[float | None, float | None]] = set()
  for proc, (_, _, wire_kind, eps, min_denom) in entries:
    base_kinds[wire_kind.split(":", 1)[0]].append(proc)
    if not wire_kind.endswith(":empty"):
      subtypes.add(wire_kind)
      bounds.add((eps, min_denom))
  if len(base_kinds) > 1:
    logging.warning(
        "Cross-process metrics: not logging metric %s on any process: its"
        " reducer differs across processes: %s.",
        name,
        dict(base_kinds),
    )
    return None
  if len(subtypes) > 1:
    logging.warning(
        "Cross-process metrics: not logging metric %s on any process: mixed"
        " metric types across processes: %s.",
        name,
        sorted(subtypes),
    )
    return None
  if len(bounds) > 1:
    raise ValueError("weighted metrics must use consistent denominator bounds")
  resolved_kind = next(iter(subtypes)) if subtypes else entries[0][1][2]
  eps, min_denom = next(iter(bounds)) if bounds else (None, None)
  return _MetricPlan(_SENT, resolved_kind, eps, min_denom)


def _resolve_metric_plan(
    name: str, entries: Sequence[tuple[int, list[Any]]]
) -> _MetricPlan | None:
  """Validates per-process metadata for one metric."""
  states: dict[str, list[int]] = collections.defaultdict(list)
  for proc, entry in entries:
    states[entry[1]].append(proc)
  if _UNSENDABLE in states:
    logging.warning(
        "Cross-process metrics: not logging metric %s on any process: its"
        " values could not be sent from process(es) %s.",
        name,
        states[_UNSENDABLE],
    )
    return None
  if _UNSUPPORTED in states:
    desc = next(e[2] for _, e in entries if e[1] == _UNSUPPORTED)
    logging.warning(
        "Cross-process metrics: not logging metric %s on any process: its"
        " reducer %s is not supported on process(es) %s.",
        name,
        desc,
        states[_UNSUPPORTED],
    )
    return None
  if len(states) > 1:
    logging.warning(
        "Cross-process metrics: not logging metric %s on any process: its"
        " values are already global on process(es) %s but not on process(es)"
        " %s.",
        name,
        states[_GLOBAL],
        states[_SENT],
    )
    return None
  return (
      _MetricPlan(_GLOBAL)
      if _GLOBAL in states
      else _resolve_sent_plan(name, entries)
  )


def _gather_meta(
    metrics: Mapping[str, tuple[Sequence[Any], Callable[..., Any] | None]],
) -> tuple[list[dict[str, list[Any]]], dict[str, np.ndarray]]:
  """Prepares local stats and all-gathers metadata (or local errors)."""
  meta_entries: list[list[Any]] = []
  local_stats: dict[str, np.ndarray] = {}
  try:
    for name, (values, reducer) in metrics.items():
      if reducer is None:
        continue
      entry, stats = _local_entry(name, values, reducer)
      meta_entries.append(entry)
      if stats is not None:
        local_stats[name] = stats
  except Exception as local_error:  # pylint: disable=broad-exception-caught
    try:
      _allgather_json({
          "metrics": [],
          "error": f"{type(local_error).__name__}: {local_error}",
      })
    except Exception as gather_error:
      raise local_error from gather_error
    raise

  gathered_meta = _allgather_json({"metrics": meta_entries, "error": None})
  failed = [
      (p, m["error"])
      for p, m in enumerate(gathered_meta)
      if m["error"] is not None
  ]
  if failed:
    failed_procs = [p for p, _ in failed]
    details = "; ".join(f"process {p}: {msg}" for p, msg in failed)
    raise RuntimeError(
        f"Cross-process metrics: failed on process(es) {failed_procs}, so"
        f" process {jax.process_index()} stops too ({details})."
    )
  per_proc_entries = [
      {e[0]: e for e in meta["metrics"]} for meta in gathered_meta
  ]
  return per_proc_entries, local_stats


def _plan_metrics(
    metrics: Mapping[str, tuple[Sequence[Any], Callable[..., Any] | None]],
    per_proc_entries: Sequence[Mapping[str, list[Any]]],
) -> tuple[list[str], dict[str, _MetricPlan], list[str]]:
  """Resolves per-metric plans and the sorted `to_gather` row order."""
  all_names = dict.fromkeys(metrics)
  for proc_map in per_proc_entries:
    all_names.update(proc_map)

  # Build `to_gather` in a process-independent order so every process puts
  # the same metric at the same `local_table` row before `_allgather_float64`.
  plans: dict[str, _MetricPlan] = {}
  to_gather: list[str] = []
  for name in sorted(all_names):
    entries = [
        (p, m[name]) for p, m in enumerate(per_proc_entries) if name in m
    ]
    if not entries:
      continue
    plan = _resolve_metric_plan(name, entries)
    if plan is None:
      continue
    plans[name] = plan
    if plan.state == _SENT:
      to_gather.append(name)
  return list(all_names), plans, to_gather


def _assemble_global_metrics(
    metrics: Mapping[str, tuple[Sequence[Any], Callable[..., Any] | None]],
    all_names: Sequence[str],
    plans: Mapping[str, _MetricPlan],
    to_gather: Sequence[str],
    gathered_table: np.ndarray | None,
) -> GlobalMetrics:
  """Builds `GlobalMetrics` from reduced stats and pass-through entries."""
  reduced = GlobalMetrics()
  gather_idx = {name: i for i, name in enumerate(to_gather)}
  for name in all_names:
    plan = plans.get(name)
    if plan is not None and plan.state == _SENT:
      assert gathered_table is not None and plan.wire_kind is not None
      rows = gathered_table[:, gather_idx[name], :]
      val = (
          _combine_weighted(rows, plan.wire_kind, plan.eps, plan.min_denom)
          if ":" in plan.wire_kind
          else _combine_scalar(rows, plan.wire_kind)
      )
      reduced[name] = ([val], _keep_reduced)
    elif name in metrics and (plan is not None or metrics[name][1] is None):
      reduced[name] = metrics[name]
  return reduced


def reduce_metrics_across_processes(
    metrics: Mapping[str, tuple[Sequence[Any], Callable[..., Any] | None]],
) -> GlobalMetrics:
  """Reduces locally buffered metrics to exact global scalars across processes.

  A per-call scalar mean (`np.mean` of each call's values, reduced by
  `np.mean`) reduces to the unweighted mean of every process's per-call means;
  to export a mean with a data-dependent denominator exactly, buffer
  per-example values or a `WeightedMetric`. Metrics without a reducer or whose
  values already span processes are returned as buffered. Metrics with
  unsupported reducers, non-numeric values, or mismatched reducers across
  processes are dropped uniformly with a warning.

  This is a collective: every process must call it at the same point, on the
  thread that issues the other multi-process computations. If local metric
  preparation raises an unexpected exception (e.g. a `jax.device_get` failure)
  on some process, that process still participates in the all-gather with an
  error status so healthy peers do not hang; the failing process then re-raises
  its original exception and healthy peers raise a `RuntimeError`.

  Args:
    metrics: `{name: (buffered values, reducer or None)}`, e.g.
      `MetricsBuffer.metrics`.

  Returns:
    `GlobalMetrics` mapping each reduced metric to `([scalar], _keep_reduced)`,
    plus metrics without a reducer or whose values are already global, returned
    as buffered.

  Raises:
    RuntimeError: Another process raised an unexpected error while preparing
      its local metrics.
    ValueError: Weighted metrics have inconsistent `(eps, min_denom)` bounds.
    Exception: This process raised an unexpected error while preparing its
      local metrics.
  """
  per_proc_entries, local_stats = _gather_meta(metrics)
  all_names, plans, to_gather = _plan_metrics(metrics, per_proc_entries)
  gathered_table = None
  if to_gather:
    local_table = np.stack([
        local_stats.get(
            name,
            _EMPTY_SCALAR_STATS
            if ":" not in (plans[name].wire_kind or "")
            else np.zeros(_NUM_STATS, dtype=np.float64),
        )
        for name in to_gather
    ])
    gathered_table = _allgather_float64(local_table)
  return _assemble_global_metrics(
      metrics, all_names, plans, to_gather, gathered_table
  )
