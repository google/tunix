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

"""Unit tests for the lineage event log to Perfetto trace converter."""

import datetime
import json
import pathlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import resources as sdk_resources
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.dist_rl.common import lineage
from tunix.dist_rl.common import lineage_otel
from tunix.dist_rl.common import lineage_perfetto
from tunix.dist_rl.common import otel_events
from tunix.dist_rl.common import otel_jsonl_exporter

# 2026-01-01T00:00:00Z.
_EPOCH = 1767225600.0
_RUN = "run_1"
_TRAJ = "traj_prompt_0_g0"

# (event name, seconds after _EPOCH, tracking ID, parents, role, worker, extra).
_SPEC = (
    ("tunix.lineage.engine.dispatch.rollout", 100.0, _TRAJ, ["prompt_0"],
     "orchestrator", "", {"batch_idx": 0}),
    ("tunix.lineage.worker.received.generate", 100.5, _TRAJ, ["prompt_0"],
     "rollout", "roll-0", {}),
    ("tunix.lineage.worker.rollout.generate", 103.0, _TRAJ, ["prompt_0"],
     "rollout", "roll-0", {"execution_time_s": 2.5}),
    ("tunix.lineage.orchestrator.critique.scored", 104.0, _TRAJ, ["prompt_0"],
     "orchestrator", "", {"reward": 1.0}),
    ("tunix.lineage.orchestrator.assembler.pack", 105.0, "batch_0", [_TRAJ],
     "orchestrator", "", {"num_items": 1}),
    ("tunix.lineage.orchestrator.step.committed", 110.0, _TRAJ, ["prompt_0"],
     "orchestrator", "", {"step": 0}),
    ("tunix.lineage.engine.dispatch.rollout", 110.5, "traj_prompt_10_g0",
     ["prompt_10"], "orchestrator", "", {"batch_idx": 1}),
    ("tunix.lineage.engine.dispatch.rollout", 110.6, "traj_prompt_2_g0",
     ["prompt_2"], "orchestrator", "", {"batch_idx": 1}),
    ("tunix.step.commit", 110.0, "", [], "orchestrator", "",
     {"step": 0, "step_time_sec": 10.0}),
)  # pyformat: disable


def _otlp_value(value):
  if isinstance(value, bool):
    return {"boolValue": value}
  if isinstance(value, int):
    return {"intValue": str(value)}
  if isinstance(value, float):
    return {"doubleValue": value}
  if isinstance(value, list):
    return {"arrayValue": {"values": [_otlp_value(v) for v in value]}}
  if isinstance(value, dict):
    return {"kvlistValue": {"values": _otlp_pairs(value)}}
  return {"stringValue": value}


def _otlp_pairs(mapping):
  return [{"key": k, "value": _otlp_value(v)} for k, v in mapping.items()]


def _collector_jsonl(spec=_SPEC, run_id=_RUN):
  """Renders `spec` the way the collector's `file/events` exporter does."""
  lines = []
  for name, offset, tracking_id, parents, role, worker, extra in spec:
    resource = {"service.name": f"tunix-{role}", "tunix.role": role}
    if run_id:
      resource["tunix.run_id"] = run_id
    if worker:
      resource["tunix.worker_id"] = worker
    attributes = {"event.name": name}
    if tracking_id:
      attributes["tunix.tracking_id"] = tracking_id
      attributes["tunix.parent_tracking_ids"] = parents
    attributes.update({f"tunix.{k}": v for k, v in extra.items()})
    record = {
        "timeUnixNano": str(round((_EPOCH + offset) * 1e9)),
        "severityText": "INFO",
        "attributes": _otlp_pairs(attributes),
    }
    lines.append(
        json.dumps({
            "resourceLogs": [{
                "resource": {"attributes": _otlp_pairs(resource)},
                "scopeLogs": [{"logRecords": [record]}],
            }]
        })
    )
  return "\n".join(lines) + "\n"


def _cloud_logging_json(spec=_SPEC, run_id=_RUN):
  """Renders `spec` the way `gcloud logging read --format=json` does."""
  entries = []
  for name, offset, tracking_id, parents, role, worker, extra in spec:
    labels = {"event.name": name, "tunix.role": role, "tunix.run_id": run_id}
    if worker:
      labels["tunix.worker_id"] = worker
    payload = {}
    if tracking_id:
      labels["tunix.tracking_id"] = tracking_id
      labels["tunix.parent_tracking_ids"] = json.dumps(parents)
      payload["timestamp_s"] = _EPOCH + offset
    labels.update({f"tunix.{k}": str(v) for k, v in extra.items()})
    whole = datetime.datetime.fromtimestamp(
        int(_EPOCH + offset), tz=datetime.timezone.utc
    )
    nanos = round((offset % 1) * 1e9)
    entries.append({
        "labels": labels,
        "jsonPayload": payload,
        "timestamp": f"{whole:%Y-%m-%dT%H:%M:%S}.{nanos:09d}Z",
    })
  return json.dumps(entries)


def _sdk_jsonl(spec=_SPEC, run_id=_RUN):
  """Renders `spec` the way `ChunkedJsonlLogExporter` (`to_json()`) does."""
  lines = []
  for name, offset, tracking_id, parents, role, worker, extra in spec:
    resource = {"service.name": f"tunix-{role}", "tunix.role": role}
    if run_id:
      resource["tunix.run_id"] = run_id
    if worker:
      resource["tunix.worker_id"] = worker
    attributes = {"event.name": name}
    body = {}
    if tracking_id:
      attributes["tunix.tracking_id"] = tracking_id
      attributes["tunix.parent_tracking_ids"] = parents
      body["timestamp_s"] = _EPOCH + offset
    attributes.update({f"tunix.{k}": v for k, v in extra.items()})
    whole = datetime.datetime.fromtimestamp(
        int(_EPOCH + offset), tz=datetime.timezone.utc
    )
    nanos = round((offset % 1) * 1e9)
    lines.append(
        json.dumps({
            "event_name": name,
            "timestamp": f"{whole:%Y-%m-%dT%H:%M:%S}.{nanos:09d}Z",
            "body": body,
            "attributes": attributes,
            "resource": {"attributes": resource},
        })
    )
  return "\n".join(lines) + "\n"


def _trace(text, **kwargs):
  return lineage_perfetto.build_trace(
      lineage_perfetto.parse_events(text), **kwargs
  )


def _names(trace, metadata_name):
  return {
      (e["pid"], e.get("tid")): e["args"]["name"]
      for e in trace["traceEvents"]
      if e["ph"] == "M" and e["name"] == metadata_name
  }


def _slices(trace):
  """`(process, thread, slice name, start s, duration s)` of every slice."""
  processes = _names(trace, "process_name")
  threads = _names(trace, "thread_name")
  return [
      (
          processes[(e["pid"], None)],
          threads[(e["pid"], e["tid"])],
          e["name"],
          e["ts"] / 1e6,
          e["dur"] / 1e6,
      )
      for e in trace["traceEvents"]
      if e["ph"] == "X"
  ]


def _flows(trace):
  """`(flow name, src_proc, src_thread, dst_proc, dst_thread)` per flow."""
  processes = _names(trace, "process_name")
  threads = _names(trace, "thread_name")
  starts = {e["id"]: e for e in trace["traceEvents"] if e["ph"] == "s"}
  ends = {e["id"]: e for e in trace["traceEvents"] if e["ph"] == "f"}
  return [
      (
          starts[fid]["name"],
          processes[(starts[fid]["pid"], None)],
          threads[(starts[fid]["pid"], starts[fid]["tid"])],
          processes[(ends[fid]["pid"], None)],
          threads[(ends[fid]["pid"], ends[fid]["tid"])],
      )
      for fid in sorted(starts)
  ]


class ParseEventsTest(absltest.TestCase):

  def test_collector_jsonl_decodes_typed_values_and_resource_identity(self):
    events = lineage_perfetto.parse_events(_collector_jsonl())
    self.assertLen(events, len(_SPEC))
    generated = events[2]
    self.assertEqual(generated.short_name, "worker.rollout.generate")
    self.assertEqual(generated.timestamp_s, _EPOCH + 103.0)
    self.assertEqual(generated.tracking_id, _TRAJ)
    self.assertEqual(generated.parent_tracking_ids, ("prompt_0",))
    self.assertEqual(generated.run_id, _RUN)
    self.assertEqual(
        generated.attributes,
        {"role": "rollout", "worker_id": "roll-0", "execution_time_s": 2.5},
    )
    self.assertEqual(events[-1].name, "tunix.step.commit")
    self.assertEqual(events[-1].tracking_id, "")
    self.assertEqual(events[-1].attributes["step"], 0)

  def test_cloud_logging_export_reads_labels_and_entry_timestamp(self):
    events = lineage_perfetto.parse_events(_cloud_logging_json())
    self.assertLen(events, len(_SPEC))
    self.assertEqual(events[4].tracking_id, "batch_0")
    self.assertEqual(events[4].parent_tracking_ids, (_TRAJ,))
    self.assertEqual(events[1].timestamp_s, _EPOCH + 100.5)
    # Step commits carry no `timestamp_s` payload field.
    self.assertEqual(events[-1].timestamp_s, _EPOCH + 110.0)
    self.assertEqual(events[-1].attributes["step_time_sec"], "10.0")

  def test_records_that_are_not_lineage_or_step_commit_are_skipped(self):
    other = (("tunix.other.event", 1.0, "x", [], "rollout", "", {}),)
    self.assertEmpty(lineage_perfetto.parse_events(_collector_jsonl(other)))
    self.assertEmpty(lineage_perfetto.parse_events(_cloud_logging_json(other)))

  def test_explicit_component_and_operation_attributes_override_event_name(
      self,
  ):
    spec = (
        ("tunix.event.fallback.name", 1.0, _TRAJ, ["prompt_0"], "rollout", "r0",
         {"component": "custom.comp", "operation": "custom_op"}),
    )  # pyformat: disable
    events = lineage_perfetto.parse_events(_collector_jsonl(spec))
    self.assertLen(events, 1)
    self.assertEqual(events[0].component, "custom.comp")
    self.assertEqual(events[0].operation, "custom_op")

  def test_prefix_constants_match_otel_emitters(self):
    self.assertEqual(
        lineage_perfetto._LINEAGE_PREFIX,
        lineage_otel.LINEAGE_LOGGER_NAME + ".",
    )
    self.assertEqual(
        lineage_perfetto._EVENT_PREFIX,
        otel_events.EVENT_NAME_PREFIX + ".",
    )

  def test_non_tunix_records_with_null_timestamps_and_observed_fallbacks(self):
    # SDK JSONL: non-Tunix record with `"timestamp": null` must be skipped
    # before timestamp decoding; supported record falls back to
    # `observed_timestamp` and parses non-UTC ISO-8601 offsets.
    sdk_lines = "\n".join([
        json.dumps({
            "event_name": "other.library.log",
            "timestamp": None,
            "observed_timestamp": "2026-01-01T00:00:00Z",
            "body": "plain text",
            "attributes": None,
            "resource": None,
        }),
        json.dumps({
            "event_name": "tunix.event.worker.rollout.episode.start",
            "timestamp": None,
            "observed_timestamp": "2025-12-31T16:01:40.250000000-08:00",
            "body": {},
            "attributes": {
                "event.name": "tunix.event.worker.rollout.episode.start",
                "tunix.tracking_id": _TRAJ,
                "tunix.parent_tracking_ids": ["prompt_0"],
            },
            "resource": {"attributes": {"tunix.run_id": _RUN}},
        }),
    ])
    sdk_events = lineage_perfetto.parse_events(sdk_lines)
    self.assertLen(sdk_events, 1)
    self.assertAlmostEqual(sdk_events[0].timestamp_s, _EPOCH + 100.25)

    # OTLP JSONL: non-Tunix record omitting `timeUnixNano` is skipped;
    # supported record falls back to `observedTimeUnixNano`.
    otlp_line = json.dumps({
        "resourceLogs": [{
            "resource": {"attributes": _otlp_pairs({"tunix.run_id": _RUN})},
            "scopeLogs": [{
                "logRecords": [
                    {
                        "attributes": _otlp_pairs(
                            {"event.name": "unrelated.event"}
                        ),
                    },
                    {
                        "observedTimeUnixNano": str(
                            round((_EPOCH + 101.5) * 1e9)
                        ),
                        "attributes": _otlp_pairs({
                            "event.name": "tunix.lineage.worker.rollout.gen",
                            "tunix.tracking_id": _TRAJ,
                        }),
                    },
                ]
            }],
        }]
    })
    otlp_events = lineage_perfetto.parse_events(otlp_line)
    self.assertLen(otlp_events, 1)
    self.assertAlmostEqual(otlp_events[0].timestamp_s, _EPOCH + 101.5)

    # Cloud Logging JSON: explicit null `labels` / `jsonPayload` skipped safely
    # and `+00:00` offset parses identically to `Z`.
    cloud_json = json.dumps([
        {
            "labels": None,
            "jsonPayload": None,
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
        {
            "labels": {
                "event.name": "tunix.step.commit",
                "tunix.run_id": _RUN,
                "tunix.step": "0",
                "tunix.step_time_sec": "1.0",
            },
            "jsonPayload": None,
            "timestamp": "2026-01-01T00:01:42.500000000+00:00",
        },
    ])
    cloud_events = lineage_perfetto.parse_events(cloud_json)
    self.assertLen(cloud_events, 1)
    self.assertAlmostEqual(cloud_events[0].timestamp_s, _EPOCH + 102.5)


class BuildTraceTest(parameterized.TestCase):

  def test_consecutive_events_become_named_stage_slices(self):
    trace = _trace(_collector_jsonl())
    json.dumps(trace)
    self.assertEqual(
        _slices(trace),
        [
            ("train steps", "train steps", "step 0", 0.0, 10.0),
            ("prompt_0", _TRAJ, "engine.dispatch.rollout", 0.0, 0.5),
            ("prompt_0", _TRAJ, "worker.received.generate", 0.5, 2.5),
            ("prompt_0", _TRAJ, "worker.rollout.generate", 3.0, 1.0),
            ("prompt_0", _TRAJ, "orchestrator.critique.scored", 4.0, 6.0),
        ],
    )

  def test_both_input_formats_give_the_same_slices(self):
    expected = _slices(_trace(_collector_jsonl()))
    self.assertEqual(expected, _slices(_trace(_cloud_logging_json())))
    self.assertEqual(expected, _slices(_trace(_sdk_jsonl())))

  def test_out_of_order_events_are_sorted_by_timestamp(self):
    expected = _slices(_trace(_collector_jsonl()))
    reversed_spec = tuple(reversed(_SPEC))
    self.assertEqual(_slices(_trace(_collector_jsonl(reversed_spec))), expected)

  def test_every_event_is_kept_as_an_instant_on_its_own_track(self):
    trace = _trace(_collector_jsonl())
    threads = _names(trace, "thread_name")
    instants = [e for e in trace["traceEvents"] if e["ph"] == "i"]
    self.assertLen(instants, len(_SPEC) - 1)
    packed = [e for e in instants if e["name"] == "orchestrator.assembler.pack"]
    self.assertLen(packed, 1)
    # Every entity keeps its own track instead of cloning onto its parent.
    self.assertEqual(threads[(packed[0]["pid"], packed[0]["tid"])], "batch_0")
    self.assertEqual(
        packed[0]["args"],
        {
            "tracking_id": "batch_0",
            "parent_tracking_ids": [_TRAJ],
            "role": "orchestrator",
            "num_items": 1,
        },
    )

  def test_tracks_sort_naturally_and_thread_ids_are_unique(self):
    trace = _trace(_collector_jsonl())
    processes = _names(trace, "process_name")
    self.assertEqual(
        [name for _, name in sorted(processes.items())],
        ["train steps", "prompt_0", "prompt_2", "prompt_10"],
    )
    tids = [tid for _, tid in _names(trace, "thread_name")]
    self.assertLen(set(tids), len(tids))

  def test_trajectory_without_a_following_event_has_no_slice(self):
    slices = _slices(_trace(_collector_jsonl()))
    self.assertNotIn("traj_prompt_10_g0", [s[1] for s in slices])

  def test_equal_timestamps_preserve_input_order(self):
    spec = (
        ("tunix.lineage.engine.dispatch.rollout", 5.0, _TRAJ, ["prompt_0"],
         "orchestrator", "", {}),
        ("tunix.lineage.worker.received.generate", 5.0, _TRAJ, ["prompt_0"],
         "rollout", "roll-0", {}),
        ("tunix.event.worker.rollout.episode.sample_start", 5.5, _TRAJ,
         ["prompt_0"], "rollout", "roll-0", {}),
        ("tunix.event.worker.rollout.episode.sample_done", 5.5, _TRAJ,
         ["prompt_0"], "rollout", "roll-0", {}),
        ("tunix.lineage.worker.rollout.generate", 6.0, _TRAJ, ["prompt_0"],
         "rollout", "roll-0", {}),
    )  # pyformat: disable
    self.assertEqual(
        [s[2:] for s in _slices(_trace(_collector_jsonl(spec)))],
        [
            ("engine.dispatch.rollout", 0.0, 0.0),
            ("worker.received.generate", 0.0, 0.5),
            ("sample", 0.5, 0.0),
        ],
    )

  def test_arbitrary_events_render_without_converter_mapping(self):
    spec = (
        ("tunix.lineage.custom.stage", 1.0, _TRAJ, ["prompt_0"], "x", "", {}),
        ("tunix.event.worker.rollout.episode.tool_call_start", 1.5, _TRAJ,
         ["prompt_0"], "rollout", "r0", {"component": "worker.rollout.episode",
                                         "operation": "tool_call_start"}),
        ("tunix.event.worker.rollout.episode.tool_call_done", 2.0, _TRAJ,
         ["prompt_0"], "rollout", "r0", {"component": "worker.rollout.episode",
                                         "operation": "tool_call_done"}),
        ("tunix.lineage.orchestrator.step.invalid", 3.0, _TRAJ, ["prompt_0"],
         "orchestrator", "", {}),
        ("tunix.lineage.custom.after_terminal", 4.0, _TRAJ, ["prompt_0"],
         "x", "", {}),
        ("tunix.event.worker.trainer.jit_compiled_start", 1.0, "trainer:t0",
         ["trainer_workers"], "trainer", "t0",
         {"component": "worker.trainer", "operation": "jit_compiled_start"}),
        ("tunix.event.worker.trainer.jit_compiled_done", 2.5, "trainer:t0",
         ["trainer_workers"], "trainer", "t0",
         {"component": "worker.trainer", "operation": "jit_compiled_done"}),
    )  # pyformat: disable
    trace = _trace(_collector_jsonl(spec))
    self.assertEqual(
        _slices(trace),
        [
            ("trainer_workers", "trainer:t0", "jit_compiled", 0.0, 1.5),
            ("prompt_0", _TRAJ, "custom.stage", 0.0, 0.5),
            ("prompt_0", _TRAJ, "tool_call", 0.5, 0.5),
        ],
    )
    cats = {e["name"]: e["cat"] for e in trace["traceEvents"] if e["ph"] == "X"}
    self.assertEqual(
        cats,
        {
            "jit_compiled": "worker.trainer",
            "custom.stage": "custom",
            "tool_call": "worker.rollout.episode",
        },
    )

  def test_queue_filtered_terminates_trajectory_slice(self):
    spec = (
        ("tunix.lineage.worker.rollout.generate", 1.0, _TRAJ, ["prompt_0"],
         "rollout", "roll-0", {}),
        ("tunix.lineage.orchestrator.queue.filtered", 2.5, _TRAJ, ["prompt_0"],
         "orchestrator", "", {"filter_reason": "version_window"}),
        ("tunix.lineage.custom.after", 4.0, _TRAJ, ["prompt_0"], "x", "", {}),
    )  # pyformat: disable
    self.assertEqual(
        [s[2:] for s in _slices(_trace(_collector_jsonl(spec)))],
        [("worker.rollout.generate", 0.0, 1.5)],
    )

  def test_several_runs_need_a_run_id(self):
    text = _collector_jsonl() + _collector_jsonl(run_id="run_2")
    with self.assertRaisesRegex(ValueError, r"2 runs \(\['run_1', 'run_2'\]\)"):
      _trace(text)
    self.assertEqual(
        _slices(_trace(text, run_id="run_2")),
        _slices(_trace(_collector_jsonl())),
    )
    with self.assertRaisesRegex(ValueError, "No events with run_id 'run_3'"):
      _trace(text, run_id="run_3")

  def test_empty_input_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "No lineage or step-commit events"):
      _trace("")

  def test_main_writes_trace_file(self):
    source = self.create_tempfile(content=_cloud_logging_json()).full_path
    output = self.create_tempfile().full_path
    lineage_perfetto.main([f"--input={source}", f"--output={output}"])
    with open(output) as f:
      trace = json.load(f)
    self.assertEqual(trace["displayTimeUnit"], "ms")
    self.assertLen(_slices(trace), 5)

  def test_main_reads_chunked_jsonl_directory_and_skips_metrics(self):
    jsonl_dir = pathlib.Path(self.create_tempdir().full_path)
    (jsonl_dir / "events_orch_000000.jsonl").write_text(
        _sdk_jsonl(_SPEC[:4]), encoding="utf-8"
    )
    (jsonl_dir / "events_orch_000001.jsonl").write_text(
        _sdk_jsonl(_SPEC[4:]), encoding="utf-8"
    )
    # Metric chunks live beside event chunks in `otel_config.export_dir`.
    (jsonl_dir / "metrics_orch_000000.jsonl").write_text(
        '{"not_valid_event_schema": true}\n', encoding="utf-8"
    )
    output = self.create_tempfile().full_path
    lineage_perfetto.main([f"--input={jsonl_dir}", f"--output={output}"])
    with open(output) as f:
      trace = json.load(f)
    self.assertEqual(_slices(trace), _slices(_trace(_collector_jsonl())))

  def test_main_reports_ambiguous_run_as_usage_error(self):
    text = _collector_jsonl() + _collector_jsonl(run_id="run_2")
    source = self.create_tempfile(content=text).full_path
    with self.assertRaises(SystemExit) as raised:
      lineage_perfetto.main([f"--input={source}"])
    self.assertEqual(raised.exception.code, 2)

  def test_worker_tracks_leave_idle_gaps_and_sort_above_prompts(self):
    spec = (
        ("tunix.lineage.worker.trainer.fwd_bwd_start", 1.0, "trainer:t0",
         ["trainer_workers"], "trainer", "t0", {}),
        ("tunix.lineage.worker.trainer.fwd_bwd_done", 2.0, "trainer:t0",
         ["trainer_workers"], "trainer", "t0", {}),
        ("tunix.lineage.worker.trainer.optimizer_step_start", 4.0, "trainer:t0",
         ["trainer_workers"], "trainer", "t0", {}),
        ("tunix.lineage.worker.trainer.optimizer_step_done", 5.0, "trainer:t0",
         ["trainer_workers"], "trainer", "t0", {}),
        ("tunix.event.weight_sync.round_start", 5.0,
         "weight_sync:wsync-v1-r0", ["weight_sync"], "orchestrator", "", {}),
        ("tunix.event.weight_sync.transfer_start", 5.1,
         "weight_sync:wsync-v1-r0", ["weight_sync"], "orchestrator", "", {}),
        ("tunix.event.weight_sync.transfer_done", 5.4,
         "weight_sync:wsync-v1-r0", ["weight_sync"], "orchestrator", "", {}),
        ("tunix.event.weight_sync.install_start", 5.5,
         "rollout:r0", ["weight_sync:wsync-v1-r0"], "orchestrator", "r0", {}),
        ("tunix.event.weight_sync.install_done", 6.0,
         "rollout:r0", ["weight_sync:wsync-v1-r0"], "orchestrator", "r0", {}),
        ("tunix.event.weight_sync.round_done", 6.1,
         "weight_sync:wsync-v1-r0", ["weight_sync"], "orchestrator", "", {}),
        ("tunix.lineage.orchestrator.critique.scored", 1.0, _TRAJ,
         ["prompt_0"], "orchestrator", "", {}),
        ("tunix.lineage.orchestrator.scored_queue.dropped", 2.0, _TRAJ,
         ["prompt_0"], "orchestrator", "", {}),
        ("tunix.lineage.custom.after", 3.0, _TRAJ, ["prompt_0"],
         "orchestrator", "", {}),
    )  # pyformat: disable
    trace = _trace(_collector_jsonl(spec))
    processes = [
        name for _, name in sorted(_names(trace, "process_name").items())
    ]
    self.assertEqual(processes, ["trainer_workers", "weight_sync", "prompt_0"])
    self.assertEqual(
        _slices(trace),
        [
            ("trainer_workers", "trainer:t0", "fwd_bwd", 0.0, 1.0),
            ("trainer_workers", "trainer:t0", "optimizer_step", 3.0, 1.0),
            ("weight_sync", "weight_sync:wsync-v1-r0", "round", 4.0, 1.1),
            ("weight_sync", "weight_sync:wsync-v1-r0", "transfer", 4.1, 0.3),
            ("weight_sync", "rollout:r0", "install", 4.5, 0.5),
            ("prompt_0", _TRAJ, "orchestrator.critique.scored", 0.0, 1.0),
        ],
    )
    flows = _flows(trace)
    self.assertEqual(
        flows,
        [(
            "parent",
            "weight_sync",
            "weight_sync:wsync-v1-r0",
            "weight_sync",
            "rollout:r0",
        )],
    )

  def test_shared_batch_renders_once_with_flow_arrows_from_all_parents(self):
    traj_1 = "traj_prompt_1_g0"
    spec = (
        ("tunix.lineage.orchestrator.scored_queue.dequeued", 1.0, _TRAJ,
         ["prompt_0"], "orchestrator", "", {}),
        ("tunix.lineage.orchestrator.scored_queue.dequeued", 1.1, traj_1,
         ["prompt_1"], "orchestrator", "", {}),
        ("tunix.lineage.orchestrator.assembler.pack", 1.5, "batch_0",
         [_TRAJ, traj_1], "orchestrator", "", {"num_items": 2}),
        ("tunix.event.worker.trainer.per_token_logps_start", 2.0, "batch_0",
         [_TRAJ, traj_1], "trainer", "t0", {}),
        ("tunix.event.worker.trainer.per_token_logps_done", 3.0, "batch_0",
         [_TRAJ, traj_1], "trainer", "t0", {}),
        ("tunix.event.worker.trainer.fwd_bwd_start", 3.0, "batch_0",
         [_TRAJ, traj_1], "trainer", "t0", {}),
        ("tunix.event.worker.trainer.fwd_bwd_done", 4.0, "batch_0",
         [_TRAJ, traj_1], "trainer", "t0", {}),
        ("tunix.event.worker.trainer.fwd_bwd_start", 3.0, "trainer:t0",
         ["trainer_workers"], "trainer", "t0", {"batch_id": "batch_0"}),
        ("tunix.event.worker.trainer.fwd_bwd_done", 4.0, "trainer:t0",
         ["trainer_workers"], "trainer", "t0", {"batch_id": "batch_0"}),
        ("tunix.lineage.orchestrator.step.committed", 5.0, _TRAJ,
         ["prompt_0"], "orchestrator", "", {"step": 0}),
        ("tunix.lineage.orchestrator.step.committed", 5.0, traj_1,
         ["prompt_1"], "orchestrator", "", {"step": 0}),
    )  # pyformat: disable
    step_line = json.dumps({
        "resourceLogs": [{
            "resource": {
                "attributes": _otlp_pairs({
                    "service.name": "tunix-orchestrator",
                    "tunix.role": "orchestrator",
                    "tunix.run_id": _RUN,
                })
            },
            "scopeLogs": [{
                "logRecords": [{
                    "timeUnixNano": str(round((_EPOCH + 5.0) * 1e9)),
                    "severityText": "INFO",
                    "attributes": _otlp_pairs({
                        "event.name": "tunix.step.commit",
                        "tunix.step": 0,
                        "tunix.step_time_sec": 4.0,
                    }),
                    "body": _otlp_value({
                        "step_clock": [_EPOCH + 1.0, _EPOCH + 5.0],
                        "microbatch_ids": ["batch_0"],
                    }),
                }]
            }],
        }]
    })
    trace = _trace(_collector_jsonl(spec) + step_line + "\n")
    slices = _slices(trace)
    # `batch_0` ops render once under `shared`, never duplicated onto prompts.
    self.assertNotIn(
        "fwd_bwd",
        [name for proc, _, name, _, _ in slices if proc.startswith("prompt_")],
    )
    self.assertIn(("shared", "batch_0", "per_token_logps", 1.0, 1.0), slices)
    self.assertIn(("shared", "batch_0", "fwd_bwd", 2.0, 1.0), slices)
    self.assertEqual(
        _flows(trace),
        [
            ("parent", "prompt_0", _TRAJ, "shared", "batch_0"),
            ("parent", "prompt_1", traj_1, "shared", "batch_0"),
            ("ref", "shared", "batch_0", "trainer_workers", "trainer:t0"),
            ("ref", "shared", "batch_0", "train steps", "train steps"),
        ],
    )

  def test_roundtrip_real_sdk_chunked_jsonl_exporter(self):
    export_dir = pathlib.Path(self.create_tempdir().full_path)
    resource = sdk_resources.Resource.create({
        "service.name": "tunix-rollout",
        "tunix.role": "rollout",
        "tunix.run_id": _RUN,
        "tunix.worker_id": "roll-0",
    })
    exporter = otel_jsonl_exporter.ChunkedJsonlLogExporter(
        export_dir, role="rollout", worker_id="roll-0"
    )
    provider = sdk_logs.LoggerProvider(resource=resource)
    provider.add_log_record_processor(
        sdk_logs_export.BatchLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    prev_sink = lineage_otel.install(provider)
    self.addCleanup(lineage.set_event_sink, prev_sink)

    ctx = lineage.LineageContext(
        tracking_id=_TRAJ, parent_tracking_ids=["prompt_0"]
    )
    real_lineage_event = lineage.LineageEvent
    lineage_timestamps = iter((_EPOCH + 9.0, _EPOCH + 12.0))
    with mock.patch.object(
        lineage,
        "LineageEvent",
        side_effect=lambda **kw: real_lineage_event(
            timestamp_s=next(lineage_timestamps), **kw
        ),
    ):
      ctx.add_event("worker.received", "generate")
      ev = otel_events.OtelEventLogger(
          "tunix.rollout", logger_provider=provider
      )
      ev.emit(
          "worker.rollout.episode",
          "sample_start",
          lineage_ctx=ctx,
          attributes={"worker_id": "roll-0", "turn": 0},
          timestamp_s=_EPOCH + 10.0,
      )
      ev.emit(
          "worker.rollout.episode",
          "sample_done",
          lineage_ctx=ctx,
          attributes={"worker_id": "roll-0", "turn": 0, "duration_s": 1.5},
          timestamp_s=_EPOCH + 11.5,
      )
      ctx.add_event("worker.rollout", "generate")
    self.assertTrue(provider.force_flush())

    # Metric chunks coexist in `otel_config.export_dir` and must be ignored.
    (export_dir / "metrics_rollout_roll-0_000000.jsonl").write_text(
        '{"resource_metrics": []}\n', encoding="utf-8"
    )
    trace = lineage_perfetto.build_trace(
        lineage_perfetto.parse_path(str(export_dir)), run_id=_RUN
    )
    self.assertEqual(
        [
            (proc, track, name, round(start, 3), round(dur, 3))
            for proc, track, name, start, dur in _slices(trace)
        ],
        [
            ("prompt_0", _TRAJ, "worker.received.generate", 0.0, 1.0),
            ("prompt_0", _TRAJ, "sample", 1.0, 1.5),
        ],
    )
    rollout_instants = [
        e
        for e in trace["traceEvents"]
        if e["ph"] == "i" and e["name"] == "worker.rollout.generate"
    ]
    self.assertLen(rollout_instants, 1)
    self.assertEqual(rollout_instants[0]["ts"], 3_000_000)

  @parameterized.named_parameters(
      ("collector", "collector"),
      ("sdk", "sdk"),
      ("cloud_logging", "cloud_logging"),
  )
  def test_step_commit_body_fields(self, fmt):
    step_clock = [_EPOCH + 95.0, _EPOCH + 108.0]
    metrics = {"loss": 0.42, "reward_mean": 0.85}
    microbatch_ids = ["mb_0", "mb_1"]
    body_payload = {
        "step_clock": step_clock,
        "metrics": metrics,
        "microbatch_ids": microbatch_ids,
    }
    commit_ts_s = _EPOCH + 110.0
    iso_ts = datetime.datetime.fromtimestamp(
        int(commit_ts_s), tz=datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    if fmt == "collector":
      text = (
          json.dumps({
              "resourceLogs": [{
                  "resource": {
                      "attributes": _otlp_pairs({
                          "service.name": "tunix-orchestrator",
                          "tunix.role": "orchestrator",
                          "tunix.run_id": _RUN,
                      })
                  },
                  "scopeLogs": [{
                      "logRecords": [{
                          "timeUnixNano": str(round(commit_ts_s * 1e9)),
                          "severityText": "INFO",
                          "attributes": _otlp_pairs({
                              "event.name": "tunix.step.commit",
                              "tunix.step": 0,
                              "tunix.step_time_sec": 999.0,
                          }),
                          "body": _otlp_value(body_payload),
                      }]
                  }],
              }]
          })
          + "\n"
      )
    elif fmt == "sdk":
      text = (
          json.dumps({
              "event_name": "tunix.step.commit",
              "timestamp": iso_ts,
              "body": body_payload,
              "attributes": {
                  "event.name": "tunix.step.commit",
                  "tunix.step": 0,
                  "tunix.step_time_sec": 999.0,
              },
              "resource": {
                  "attributes": {
                      "service.name": "tunix-orchestrator",
                      "tunix.role": "orchestrator",
                      "tunix.run_id": _RUN,
                  }
              },
          })
          + "\n"
      )
    else:
      text = json.dumps([{
          "labels": {
              "event.name": "tunix.step.commit",
              "tunix.role": "orchestrator",
              "tunix.run_id": _RUN,
              "tunix.step": "0",
              "tunix.step_time_sec": "999.0",
          },
          "jsonPayload": body_payload,
          "timestamp": iso_ts,
      }])

    trace = _trace(text)
    step_slices = [
        e for e in trace["traceEvents"] if e["ph"] == "X" and e["cat"] == "step"
    ]
    self.assertLen(step_slices, 1)
    step_slice = step_slices[0]
    self.assertEqual(step_slice["name"], "step 0")
    self.assertEqual(step_slice["ts"], 0)
    self.assertEqual(step_slice["dur"], 13_000_000)
    self.assertEqual(step_slice["args"]["step_clock"], step_clock)
    self.assertEqual(step_slice["args"]["metrics"], metrics)
    self.assertEqual(step_slice["args"]["microbatch_ids"], microbatch_ids)

  def test_same_worker_id_under_distinct_root_groups_stays_isolated(self):
    spec = (
        ("tunix.event.worker.rollout.busy_start", 1.0, "rollout:r0",
         ["rollout_workers"], "rollout", "r0", {}),
        ("tunix.event.worker.rollout.busy_done", 2.0, "rollout:r0",
         ["rollout_workers"], "rollout", "r0", {}),
        ("tunix.event.weight_sync.round_start", 2.0,
         "weight_sync:wsync-v1-r0", ["weight_sync"], "orchestrator", "", {}),
        ("tunix.event.weight_sync.install_start", 2.2, "rollout:r0",
         ["weight_sync:wsync-v1-r0"], "orchestrator", "r0", {}),
        ("tunix.event.weight_sync.install_done", 2.8, "rollout:r0",
         ["weight_sync:wsync-v1-r0"], "orchestrator", "r0", {}),
        ("tunix.event.weight_sync.round_done", 3.0,
         "weight_sync:wsync-v1-r0", ["weight_sync"], "orchestrator", "", {}),
        # Non-step event with empty tracking_id must not pollute `known`.
        ("tunix.event.misc.ping_start", 1.0, "", [], "orchestrator", "", {}),
        ("tunix.event.misc.ping_done", 1.5, "", [], "orchestrator", "", {}),
    )  # pyformat: disable
    trace = _trace(_collector_jsonl(spec))
    self.assertEqual(
        _slices(trace),
        [
            ("rollout_workers", "rollout:r0", "busy", 0.0, 1.0),
            ("ungrouped", "", "ping", 0.0, 0.5),
            ("weight_sync", "weight_sync:wsync-v1-r0", "round", 1.0, 1.0),
            ("weight_sync", "rollout:r0", "install", 1.2, 0.6),
        ],
    )
    self.assertEqual(
        _flows(trace),
        [(
            "parent",
            "weight_sync",
            "weight_sync:wsync-v1-r0",
            "weight_sync",
            "rollout:r0",
        )],
    )


if __name__ == "__main__":
  absltest.main()
