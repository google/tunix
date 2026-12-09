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

r"""Converts dist_rl OTel event logs into a trace the Perfetto UI can open.

dist_rl processes emit structured OpenTelemetry log records (`tunix.lineage.*`
and `tunix.event.*`, carrying `tunix.component` and `tunix.operation`) plus one
`tunix.step.commit` record per train step. This module derives a Perfetto
timeline directly from the log records without a hardcoded event-to-label table:

* Every `tracking_id` keeps its own track (shared multi-parent entities such as
  packed microbatches render once under `shared` rather than duplicating onto
  every parent trajectory). Process groups are resolved by walking
  `parent_tracking_ids` to external roots.
* Paired `*_start` / `*_done` records on any track become execution slices named
  after the operation with `_start` stripped (for example `sample`, `fwd_bwd`,
  `install`), categorized by `tunix.component`.
* Single-point milestones outside paired intervals become stage slices up to the
  next event (until a terminal operation such as `committed`, `filtered`,
  `dropped`, or `invalid`), named `<component>.<operation>`. Every original
  record is also kept as an instant marker with its attributes.
* Perfetto flow arrows (`ph="s"` -> `ph="f"`, `bp="e"`) connect every causal
  `parent_tracking_ids` edge (many-to-one fan-in and one-to-many fan-out) as
  well as cross-track `tracking_id` references in slice `args` (such as
  `batch_id` or `microbatch_ids`).
* One `train steps` track with a slice per train step, ending at the step's
  commit and lasting its reported step time.

Timestamps are taken as recorded by each process, so slices that span two
machines (orchestrator to rollout worker) include any clock offset between
them.

Three input formats are detected automatically (passing a file or a directory):

* Direct SDK JSONL chunks (`ChunkedJsonlLogExporter`, written under
  `otel_config.export_dir` as `events_<role>_<worker_id>_*.jsonl`), one
  `ReadableLogRecord.to_json()` object per line. When `--input` is a directory,
  all `events_*.jsonl` chunks are loaded and `metrics_*.jsonl` files are skipped.
* The collector's JSONL file (`file/events` exporter of `otel-collector.yaml`),
  one OTLP `resourceLogs` JSON object per line.
* A Cloud Logging export: the JSON array `gcloud logging read --format=json`
  prints for the collector's event log.

The output uses the Chrome Trace Event JSON format, which https://ui.perfetto.dev
and Perfetto's `trace_processor` load directly.

Usage:

  python -m tunix.dist_rl.common.lineage_perfetto \
      --input=/tmp/tunix-otel-events.jsonl --run_id=run_20260101_000000 \
      --output=/tmp/lineage_trace.json
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import itertools
import json
import pathlib
import re
import sys
from typing import Any

JsonObject = dict[str, Any]
_TrackKey = tuple[str, str]

_LINEAGE_PREFIX = "tunix.lineage."
_EVENT_PREFIX = "tunix.event."
_EVENT_PREFIXES = (_LINEAGE_PREFIX, _EVENT_PREFIX)
_STEP_COMMIT = "tunix.step.commit"
_ATTRIBUTE_PREFIX = "tunix."

# Operations after which a trajectory is done, so no milestone slice follows.
_TERMINAL_OPS = frozenset({"filtered", "dropped", "committed", "invalid"})
_NON_REF_ARGS = frozenset(
    {"tracking_id", "parent_tracking_ids", "from_event", "to_event"}
)

_STEPS_PID = 1
_STEPS_TRACK_NAME = "train steps"
_SHARED_GROUP = "shared"
_UNGROUPED = "ungrouped"


@dataclasses.dataclass(frozen=True, kw_only=True)
class Event:
  """One lineage, telemetry, or step-commit log record.

  Attributes:
    name: Full event name (`tunix.lineage.<component>.<operation>`,
      `tunix.event.<component>.<operation>`, or `tunix.step.commit`).
    timestamp_s: Event time in seconds since the epoch.
    tracking_id: Entity the event belongs to; empty for step commits.
    parent_tracking_ids: Entities this entity was derived from.
    run_id: `tunix.run_id` of the emitting process; empty when the record does
      not carry it.
    attributes: Remaining `tunix.*` attributes, without the prefix.
  """

  name: str
  timestamp_s: float
  tracking_id: str
  parent_tracking_ids: tuple[str, ...]
  run_id: str
  attributes: Mapping[str, Any]

  @property
  def short_name(self) -> str:
    """`<component>.<operation>` of a lineage or telemetry event."""
    for prefix in _EVENT_PREFIXES:
      if self.name.startswith(prefix):
        return self.name.removeprefix(prefix)
    return self.name

  @property
  def component(self) -> str:
    """Emitting component (`tunix.component` or `short_name` prefix)."""
    if comp := self.attributes.get("component"):
      return str(comp)
    head, sep, _ = self.short_name.rpartition(".")
    return head if sep else self.short_name

  @property
  def operation(self) -> str:
    """Recorded operation (`tunix.operation` or `short_name` suffix)."""
    if op := self.attributes.get("operation"):
      return str(op)
    _, sep, tail = self.short_name.rpartition(".")
    return tail if sep else self.short_name


def _make_event(
    name: str, timestamp_s: float, attributes: Mapping[str, Any]
) -> Event:
  """Builds an `Event` from prefix-stripped `tunix.*` attributes."""
  attrs = dict(attributes)
  parents = attrs.pop("parent_tracking_ids", ())
  if isinstance(parents, str):
    # Cloud Logging labels are strings; the list arrives JSON-encoded.
    parents = json.loads(parents)
  return Event(
      name=name,
      timestamp_s=float(timestamp_s),
      tracking_id=str(attrs.pop("tracking_id", "")),
      parent_tracking_ids=tuple(str(p) for p in parents),
      run_id=str(attrs.pop("run_id", "")),
      attributes=attrs,
  )


def _otlp_value(value: Mapping[str, Any]) -> Any:
  """Decodes one OTLP JSON `AnyValue`."""
  if "stringValue" in value:
    return value["stringValue"]
  if "intValue" in value:
    return int(value["intValue"])
  if "doubleValue" in value:
    return float(value["doubleValue"])
  if "boolValue" in value:
    return bool(value["boolValue"])
  if "arrayValue" in value:
    return [_otlp_value(v) for v in value["arrayValue"].get("values", [])]
  if "kvlistValue" in value:
    return _otlp_attributes(value["kvlistValue"].get("values", []))
  return None


def _otlp_attributes(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  return {pair["key"]: _otlp_value(pair["value"]) for pair in pairs}


def _strip_prefix(attributes: Mapping[str, Any]) -> dict[str, Any]:
  return {
      key.removeprefix(_ATTRIBUTE_PREFIX): value
      for key, value in attributes.items()
      if key.startswith(_ATTRIBUTE_PREFIX)
  }


_BODY_METADATA_KEYS = ("step_clock", "metrics", "microbatch_ids")
_RFC3339_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})$"
)


def _is_supported_event(name: str) -> bool:
  return name == _STEP_COMMIT or name.startswith(_EVENT_PREFIXES)


def _merge_body_fields(merged: dict[str, Any], body: Any) -> None:
  """Copies step-commit metadata fields from a record body into `merged`."""
  if not isinstance(body, Mapping):
    return
  for key in _BODY_METADATA_KEYS:
    if key in body:
      merged[key] = body[key]


def _otlp_record_event(
    resource: Mapping[str, Any], record: Mapping[str, Any]
) -> Event | None:
  """Decodes one OTLP `logRecord` with inherited resource attributes."""
  attributes = _otlp_attributes(record.get("attributes") or [])
  event_name = str(
      attributes.get("event.name") or record.get("eventName") or ""
  )
  if not _is_supported_event(event_name):
    return None
  merged = {**resource, **_strip_prefix(attributes)}
  _merge_body_fields(merged, _otlp_value(record.get("body") or {}))
  raw_ns = record.get("timeUnixNano") or record["observedTimeUnixNano"]
  return _make_event(event_name, int(raw_ns) / 1e9, merged)


def _otlp_events(export: Mapping[str, Any]) -> list[Event]:
  """Reads the log records of one collector JSONL line."""
  events: list[Event] = []
  for resource_logs in export.get("resourceLogs") or []:
    resource = _strip_prefix(
        _otlp_attributes(
            (resource_logs.get("resource") or {}).get("attributes") or []
        )
    )
    for scope_logs in resource_logs.get("scopeLogs") or []:
      for record in scope_logs.get("logRecords") or []:
        event = _otlp_record_event(resource, record)
        if event is not None:
          events.append(event)
  return events


def _rfc3339_to_epoch_s(text: str) -> float:
  """Parses an RFC 3339 timestamp (`Z` or `±HH:MM`) up to nanosecond precision."""
  match = _RFC3339_RE.fullmatch(text)
  if match is None:
    return datetime.datetime.fromisoformat(text).timestamp()
  whole, fraction, tz = match.groups()
  seconds = datetime.datetime.fromisoformat(f"{whole}{tz}").timestamp()
  return seconds + (float("0." + fraction) if fraction else 0.0)


def _cloud_logging_event(entry: Mapping[str, Any]) -> Event | None:
  """Reads one Cloud Logging entry of the collector's event log."""
  labels = entry.get("labels") or {}
  event_name = str(labels.get("event.name", ""))
  if not _is_supported_event(event_name):
    return None
  payload = entry.get("jsonPayload") or {}
  # Lineage payloads carry the event time; step commits only have the entry's.
  timestamp_s = payload.get("timestamp_s")
  if timestamp_s is None:
    timestamp_s = _rfc3339_to_epoch_s(entry["timestamp"])
  merged = _strip_prefix(labels)
  _merge_body_fields(merged, payload)
  return _make_event(event_name, timestamp_s, merged)


def _sdk_jsonl_event(record: Mapping[str, Any]) -> Event | None:
  """Reads one `ReadableLogRecord.to_json()` line from `ChunkedJsonlLogExporter`."""
  raw_attrs = record.get("attributes") or {}
  event_name = str(
      raw_attrs.get("event.name") or record.get("event_name") or ""
  )
  if not _is_supported_event(event_name):
    return None
  resource = _strip_prefix(
      (record.get("resource") or {}).get("attributes") or {}
  )
  merged = {**resource, **_strip_prefix(raw_attrs)}
  body = record.get("body")
  _merge_body_fields(merged, body)
  timestamp_s = body.get("timestamp_s") if isinstance(body, Mapping) else None
  if timestamp_s is None:
    timestamp_s = _rfc3339_to_epoch_s(
        record.get("timestamp") or record["observed_timestamp"]
    )
  return _make_event(event_name, timestamp_s, merged)


def parse_events(text: str) -> list[Event]:
  """Parses lineage, telemetry, and step-commit events from any input format.

  Args:
    text: Contents of a collector OTLP JSONL file, a `ChunkedJsonlLogExporter`
      SDK JSONL file, or a Cloud Logging JSON export.

  Returns:
    The lineage, telemetry, and step-commit events in input order; other
    records are skipped.
  """
  events: list[Event] = []
  if text.lstrip().startswith("["):
    for entry in json.loads(text):
      event = _cloud_logging_event(entry)
      if event is not None:
        events.append(event)
    return events
  for line in text.splitlines():
    if not line.strip():
      continue
    obj = json.loads(line)
    if "resourceLogs" in obj:
      events.extend(_otlp_events(obj))
    else:
      event = _sdk_jsonl_event(obj)
      if event is not None:
        events.append(event)
  return events


def parse_path(path: str) -> list[Event]:
  """Parses events from a single file or a `ChunkedJsonlLogExporter` dir."""
  target = pathlib.Path(path)
  if target.is_dir():
    events: list[Event] = []
    for file_path in sorted(target.glob("events_*.jsonl")):
      events.extend(parse_events(file_path.read_text(encoding="utf-8")))
    return events
  return parse_events(target.read_text(encoding="utf-8"))


def _select_run(events: Sequence[Event], run_id: str | None) -> list[Event]:
  """Keeps one run's events, or all of them when the input has one run."""
  runs = sorted({event.run_id for event in events})
  if run_id is None:
    if len(runs) > 1:
      raise ValueError(
          f"Input holds events of {len(runs)} runs ({runs}); pass --run_id to"
          " pick one."
      )
    return list(events)
  selected = [event for event in events if event.run_id == run_id]
  if not selected:
    raise ValueError(
        f"No events with run_id {run_id!r}; runs in the input: {runs}."
    )
  return selected


def _natural_key(text: str) -> list[tuple[int, int | str]]:
  """Sort key that orders `prompt_2` before `prompt_10`."""
  return [
      (0, int(part)) if part.isdigit() else (1, part)
      for part in re.split(r"(\d+)", text)
  ]


def _resolve_root(
    entity_id: str,
    known_ids: set[str],
    entity_parents: Mapping[str, set[str]],
    cache: dict[str, str],
    visiting: set[str],
) -> str:
  """Resolves an entity's root process group by walking `parent_tracking_ids`."""
  if entity_id in cache:
    return cache[entity_id]
  if entity_id in visiting:
    return _UNGROUPED
  visiting.add(entity_id)
  roots: set[str] = set()
  for parent in entity_parents.get(entity_id, ()):
    roots.add(
        _resolve_root(parent, known_ids, entity_parents, cache, visiting)
        if parent in known_ids
        else parent
    )
  visiting.discard(entity_id)
  if len(roots) > 1:
    group = _SHARED_GROUP
  elif len(roots) == 1:
    group = next(iter(roots))
  else:
    group = _UNGROUPED
  cache[entity_id] = group
  return group


def _event_group(
    event: Event,
    known_ids: set[str],
    entity_parents: Mapping[str, set[str]],
    root_cache: dict[str, str],
) -> str | None:
  """Returns the process group for one event from its own `parent_tracking_ids`."""
  if not event.parent_tracking_ids:
    return None
  known_parents = [p for p in event.parent_tracking_ids if p in known_ids]
  if len(known_parents) > 1:
    return _SHARED_GROUP
  roots = {
      _resolve_root(p, known_ids, entity_parents, root_cache, set())
      if p in known_ids
      else p
      for p in event.parent_tracking_ids
  }
  return _SHARED_GROUP if len(roots) > 1 else next(iter(roots))


def _timelines(events: Sequence[Event]) -> dict[_TrackKey, list[Event]]:
  """Groups events by `(group, tracking_id)`, isolating distinct root namespaces."""
  known_ids = {event.tracking_id for event in events if event.tracking_id}
  entity_parents: dict[str, set[str]] = collections.defaultdict(set)
  for event in events:
    if event.tracking_id:
      entity_parents[event.tracking_id].update(event.parent_tracking_ids)
  root_cache: dict[str, str] = {}
  event_groups: list[str | None] = []
  explicit_groups: dict[str, set[str]] = collections.defaultdict(set)
  for event in events:
    group = _event_group(event, known_ids, entity_parents, root_cache)
    event_groups.append(group)
    if group is not None and event.tracking_id:
      explicit_groups[event.tracking_id].add(group)

  timelines: dict[_TrackKey, list[Event]] = collections.defaultdict(list)
  for event, group in zip(events, event_groups):
    if group is None:
      seen = explicit_groups.get(event.tracking_id, set())
      group = next(iter(seen)) if len(seen) == 1 else _UNGROUPED
    timelines[(group, event.tracking_id)].append(event)
  for items in timelines.values():
    items.sort(key=lambda e: e.timestamp_s)
  return timelines


def _metadata(name: str, pid: int, tid: int | None, value: Any) -> JsonObject:
  """Renders a process or thread metadata event (a name or a sort index)."""
  key = "sort_index" if name.endswith("sort_index") else "name"
  event: JsonObject = {"ph": "M", "name": name, "pid": pid}
  event["args"] = {key: value}
  if tid is not None:
    event["tid"] = tid
  return event


def _micros(timestamp_s: float, origin_s: float) -> int:
  return round((timestamp_s - origin_s) * 1e6)


def _step_window_s(step: Event) -> tuple[float, float]:
  """Returns `(start_s, end_s)` for a `tunix.step.commit` event."""
  clock = step.attributes.get("step_clock")
  if isinstance(clock, Sequence) and len(clock) == 2:
    start_s, end_s = float(clock[0]), float(clock[1])
    if end_s >= start_s:
      return start_s, end_s
  end_s = step.timestamp_s
  return end_s - float(step.attributes["step_time_sec"]), end_s


def _step_track(
    steps: Sequence[Event], *, tid: int, origin_s: float
) -> tuple[list[JsonObject], list[JsonObject]]:
  """Renders the `train steps` track: one slice per step commit."""
  trace_events = [
      _metadata("process_name", _STEPS_PID, None, _STEPS_TRACK_NAME),
      _metadata("process_sort_index", _STEPS_PID, None, _STEPS_PID),
      _metadata("thread_name", _STEPS_PID, tid, _STEPS_TRACK_NAME),
  ]
  slices: list[JsonObject] = []
  for step in sorted(steps, key=lambda e: e.timestamp_s):
    start_s, end_s = _step_window_s(step)
    begin = _micros(start_s, origin_s)
    slice_obj: JsonObject = {
        "ph": "X",
        "cat": "step",
        "name": f"step {step.attributes['step']}",
        "pid": _STEPS_PID,
        "tid": tid,
        "ts": begin,
        "dur": _micros(end_s, origin_s) - begin,
        "args": dict(step.attributes),
    }
    slices.append(slice_obj)
    trace_events.append(slice_obj)
  return trace_events, slices


def _pair_start_done(
    items: Sequence[Event],
) -> tuple[list[tuple[int, int]], set[int]]:
  """Matches `*_start`/`*_done` index pairs FIFO per `(component, op)`."""
  pending: dict[tuple[str, str], collections.deque[int]] = (
      collections.defaultdict(collections.deque)
  )
  pairs: list[tuple[int, int]] = []
  for idx, event in enumerate(items):
    op = event.operation
    if op.endswith("_start"):
      pending[(event.component, op.removesuffix("_start"))].append(idx)
    elif op.endswith("_done"):
      key = (event.component, op.removesuffix("_done"))
      if pending[key]:
        pairs.append((pending[key].popleft(), idx))
  covered: set[int] = set()
  for start_idx, end_idx in pairs:
    covered.update(range(start_idx, end_idx + 1))
  return pairs, covered


def _entity_track(
    tracking_id: str,
    items: Sequence[Event],
    *,
    pid: int,
    tid: int,
    origin_s: float,
) -> tuple[list[JsonObject], list[JsonObject]]:
  """Renders one entity track's slices and instant events."""
  trace_events = [
      _metadata("thread_name", pid, tid, tracking_id),
      _metadata("thread_sort_index", pid, tid, tid),
  ]
  pairs, covered = _pair_start_done(items)
  indexed_slices: list[tuple[int, JsonObject]] = []
  for start_idx, end_idx in pairs:
    start_ev = items[start_idx]
    done_ev = items[end_idx]
    begin = _micros(start_ev.timestamp_s, origin_s)
    end = _micros(done_ev.timestamp_s, origin_s)
    args: JsonObject = {
        "tracking_id": start_ev.tracking_id,
        "from_event": start_ev.short_name,
        "to_event": done_ev.short_name,
        **start_ev.attributes,
        **done_ev.attributes,
    }
    if start_ev.parent_tracking_ids:
      args["parent_tracking_ids"] = list(start_ev.parent_tracking_ids)
    indexed_slices.append((
        start_idx,
        {
            "ph": "X",
            "cat": start_ev.component,
            "name": start_ev.operation.removesuffix("_start"),
            "pid": pid,
            "tid": tid,
            "ts": begin,
            "dur": end - begin,
            "args": args,
        },
    ))
  for idx in range(len(items) - 1):
    if idx in covered:
      continue
    current = items[idx]
    op = current.operation
    if op in _TERMINAL_OPS or op.endswith("_start") or op.endswith("_done"):
      continue
    following = items[idx + 1]
    begin = _micros(current.timestamp_s, origin_s)
    end = _micros(following.timestamp_s, origin_s)
    args = {
        "tracking_id": current.tracking_id,
        "from_event": current.short_name,
        "to_event": following.short_name,
        **current.attributes,
    }
    if current.parent_tracking_ids:
      args["parent_tracking_ids"] = list(current.parent_tracking_ids)
    indexed_slices.append((
        idx,
        {
            "ph": "X",
            "cat": current.component,
            "name": current.short_name,
            "pid": pid,
            "tid": tid,
            "ts": begin,
            "dur": end - begin,
            "args": args,
        },
    ))
  indexed_slices.sort(key=lambda entry: entry[0])
  slices = [slice_obj for _, slice_obj in indexed_slices]
  trace_events.extend(slices)
  for event in items:
    inst_args: JsonObject = {
        "tracking_id": event.tracking_id,
        **event.attributes,
    }
    if event.parent_tracking_ids:
      inst_args["parent_tracking_ids"] = list(event.parent_tracking_ids)
    trace_events.append({
        "ph": "i",
        "s": "t",
        "cat": event.component,
        "name": event.short_name,
        "pid": pid,
        "tid": tid,
        "ts": _micros(event.timestamp_s, origin_s),
        "args": inst_args,
    })
  return trace_events, slices


def _is_paired_only(items: Sequence[Event]) -> bool:
  return bool(items) and all(
      e.operation.endswith(("_start", "_done")) for e in items
  )


def _track_groups(
    timelines: Mapping[_TrackKey, Sequence[Event]],
) -> list[tuple[str, list[_TrackKey]]]:
  """Groups tracks generically by root ancestor, putting shared/pool groups first."""
  groups: dict[str, list[_TrackKey]] = collections.defaultdict(list)
  for key in timelines:
    groups[key[0]].append(key)

  def _group_sort_key(group: str) -> tuple[int, list[tuple[int, int | str]]]:
    if group == _SHARED_GROUP:
      tier = 0
    elif all(_is_paired_only(timelines[key]) for key in groups[group]):
      tier = 1
    else:
      tier = 2
    return (tier, _natural_key(group))

  def _track_sort_key(
      group: str, key: _TrackKey
  ) -> tuple[int, list[tuple[int, int | str]]]:
    has_in_group_parent = any(
        (group, p) in timelines
        for e in timelines[key]
        for p in e.parent_tracking_ids
    )
    return (1 if has_in_group_parent else 0, _natural_key(key[1]))

  return [
      (group, sorted(groups[group], key=lambda k: _track_sort_key(group, k)))
      for group in sorted(groups, key=_group_sort_key)
  ]


def _pick_source_slice(
    slices: Sequence[JsonObject], target_ts: int
) -> JsonObject | None:
  """Picks the latest slice starting at or before `target_ts`, else the first."""
  if not slices:
    return None
  chosen = slices[0]
  for slice_obj in slices:
    if slice_obj["ts"] <= target_ts:
      chosen = slice_obj
    else:
      break
  return chosen


def _pick_target_slice(
    slices: Sequence[JsonObject], min_ts: int
) -> JsonObject | None:
  """Picks the earliest slice ending at or after `min_ts`, else the first."""
  if not slices:
    return None
  for slice_obj in slices:
    if slice_obj["ts"] + slice_obj["dur"] >= min_ts:
      return slice_obj
  return slices[0]


def _append_flow(
    flows: list[JsonObject],
    flow_ids: itertools.count,
    src: JsonObject | None,
    dst: JsonObject | None,
    *,
    name: str,
) -> None:
  """Appends a Perfetto `ph="s"` -> `ph="f"` flow pair binding two slices."""
  if src is None or dst is None:
    return
  src_ts = int(src["ts"])
  dst_start = int(dst["ts"])
  dst_end = dst_start + int(dst["dur"])
  if src_ts > dst_end:
    return
  dst_ts = max(dst_start, src_ts)
  fid = next(flow_ids)
  flows.append({
      "ph": "s",
      "cat": "lineage",
      "name": name,
      "id": fid,
      "pid": src["pid"],
      "tid": src["tid"],
      "ts": src_ts,
  })
  flows.append({
      "ph": "f",
      "bp": "e",
      "cat": "lineage",
      "name": name,
      "id": fid,
      "pid": dst["pid"],
      "tid": dst["tid"],
      "ts": dst_ts,
  })


def _referenced_ids(
    args: Mapping[str, Any], known: set[str], self_tid: str
) -> list[str]:
  """Finds other known `tracking_id`s referenced by a slice's `args`."""
  refs: list[str] = []
  for key, value in args.items():
    if key in _NON_REF_ARGS:
      continue
    if isinstance(value, str) and value in known and value != self_tid:
      refs.append(value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
      for item in value:
        if isinstance(item, str) and item in known and item != self_tid:
          refs.append(item)
  return refs


def _lookup_track_key(
    target_id: str,
    preferred_group: str,
    keys_by_id: Mapping[str, Sequence[_TrackKey]],
) -> _TrackKey | None:
  """Resolves `target_id` to its track key, preferring `preferred_group`."""
  candidates = keys_by_id.get(target_id)
  if not candidates:
    return None
  for key in candidates:
    if key[0] == preferred_group:
      return key
  return candidates[0] if len(candidates) == 1 else None


def _flow_events(
    timelines: Mapping[_TrackKey, Sequence[Event]],
    track_slices: Mapping[_TrackKey, Sequence[JsonObject]],
    step_slices: Sequence[JsonObject],
    origin_s: float,
) -> list[JsonObject]:
  """Emits Perfetto flow arrows for `parent_tracking_ids` and ID references."""
  flows: list[JsonObject] = []
  flow_ids = itertools.count(1)
  keys_by_id: dict[str, list[_TrackKey]] = collections.defaultdict(list)
  for key in timelines:
    if key[1]:
      keys_by_id[key[1]].append(key)
  known = set(keys_by_id)
  seen_edges: set[tuple[_TrackKey, _TrackKey, int]] = set()

  # 1. Causal `parent_tracking_ids` DAG edges (fan-in and fan-out alike).
  for child_key, items in timelines.items():
    child_group, child_tid = child_key
    child_slices = track_slices.get(child_key, ())
    if not child_slices:
      continue
    first_parent_ts: dict[_TrackKey, int] = {}
    for event in items:
      ev_ts = _micros(event.timestamp_s, origin_s)
      for parent_tid in event.parent_tracking_ids:
        if parent_tid in known and parent_tid != child_tid:
          parent_key = _lookup_track_key(parent_tid, child_group, keys_by_id)
          if parent_key is not None:
            first_parent_ts.setdefault(parent_key, ev_ts)
    for parent_key, edge_ts in first_parent_ts.items():
      dst = _pick_target_slice(child_slices, edge_ts)
      src = _pick_source_slice(
          track_slices.get(parent_key, ()), dst["ts"] if dst else edge_ts
      )
      if src is not None and dst is not None:
        edge_key = (parent_key, child_key, int(dst["ts"]))
        if edge_key not in seen_edges:
          seen_edges.add(edge_key)
          _append_flow(flows, flow_ids, src, dst, name="parent")

  # 2. Cross-track references in slice `args` (e.g. `batch_id`, `microbatch_ids`).
  step_key: _TrackKey = (_STEPS_TRACK_NAME, "")
  for dst_key, slices in list(track_slices.items()) + [(step_key, step_slices)]:
    dst_group, dst_tid = dst_key
    for dst in slices:
      dst_end = int(dst["ts"]) + int(dst["dur"])
      for ref_tid in _referenced_ids(dst["args"], known, dst_tid):
        ref_key = _lookup_track_key(ref_tid, dst_group, keys_by_id)
        if ref_key is None:
          continue
        src = _pick_source_slice(track_slices.get(ref_key, ()), dst_end)
        if src is not None:
          edge_key = (ref_key, dst_key, int(dst["ts"]))
          if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            _append_flow(flows, flow_ids, src, dst, name="ref")
  return flows


def build_trace(
    events: Sequence[Event], *, run_id: str | None = None
) -> JsonObject:
  """Builds a Chrome Trace Event JSON object from one run's events.

  Args:
    events: Parsed events, possibly of several runs.
    run_id: Run to draw. May be omitted when `events` holds a single run.

  Returns:
    The trace, ready for `json.dump`.

  Raises:
    ValueError: `events` is empty, holds several runs while `run_id` is unset,
      or has no event of `run_id`.
  """
  if not events:
    raise ValueError("No lineage or step-commit events in the input.")
  selected = _select_run(events, run_id)
  steps = [event for event in selected if event.name == _STEP_COMMIT]
  timelines = _timelines([e for e in selected if e.name != _STEP_COMMIT])
  # A step starts before its commit, possibly before the first lineage event.
  origin_s = min(
      [event.timestamp_s for event in selected]
      + [_step_window_s(step)[0] for step in steps]
  )
  # Thread IDs are unique across the whole trace rather than per process, so a
  # track never depends on a viewer telling apart a reused ID by its process.
  next_tid = itertools.count(1)
  trace_events: list[JsonObject] = []
  step_slices: list[JsonObject] = []
  if steps:
    step_events, step_slices = _step_track(
        steps, tid=next(next_tid), origin_s=origin_s
    )
    trace_events.extend(step_events)
  track_slices: dict[_TrackKey, list[JsonObject]] = {}
  for pid, (group, track_keys) in enumerate(
      _track_groups(timelines), _STEPS_PID + 1
  ):
    trace_events.append(_metadata("process_name", pid, None, group))
    trace_events.append(_metadata("process_sort_index", pid, None, pid))
    for key in track_keys:
      track_events, slices = _entity_track(
          key[1],
          timelines[key],
          pid=pid,
          tid=next(next_tid),
          origin_s=origin_s,
      )
      trace_events.extend(track_events)
      track_slices[key] = slices
  trace_events.extend(
      _flow_events(timelines, track_slices, step_slices, origin_s)
  )
  return {"traceEvents": trace_events, "displayTimeUnit": "ms"}


_CLI_FLAGS: tuple[tuple[str, str, str], ...] = (
    (
        "--input",
        "",
        (
            "Event JSONL file, `otel_config.export_dir` directory, or Cloud"
            " Logging JSON export to convert."
        ),
    ),
    (
        "--run_id",
        "",
        "Run to draw (optional when the input holds a single run).",
    ),
    ("--output", "-", "Output trace JSON path (`-` for stdout)."),
)


def main(argv: Sequence[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  for flag, default, help_text in _CLI_FLAGS:
    parser.add_argument(flag, default=default, help=help_text)
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)
  if not args.input:
    parser.error("--input is required.")
  events = parse_path(args.input)
  try:
    trace = build_trace(events, run_id=args.run_id or None)
  except ValueError as e:
    # Report an unusable input or run selection as a usage error.
    parser.error(str(e))
  text = json.dumps(trace) + "\n"
  if args.output == "-":
    sys.stdout.write(text)
  else:
    with open(args.output, "w") as f:
      f.write(text)


if __name__ == "__main__":
  main()
