# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for orchestrator OpenTelemetry structured event logging."""

import contextlib
import signal

from absl.testing import absltest
from absl.testing import parameterized
from opentelemetry import _logs as otel_logs
from opentelemetry.exporter.otlp.proto.common import _log_encoder
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.infra.orchestrator import otel_events


def _item(
    prompt_id: str,
    group_index: int,
    *,
    is_valid: bool = True,
) -> datatypes.TrajectoryItem:
  traj_id = datatypes.format_traj_id(prompt_id, group_index)
  ctx = lineage.LineageContext(
      tracking_id=traj_id, parent_tracking_ids=[prompt_id]
  )
  return datatypes.TrajectoryItem(
      prompt_id=prompt_id,
      group_index=group_index,
      is_valid=is_valid,
      metadata={"lineage": ctx},
  )


class OrchestratorEventLoggerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.provider = sdk_logs.LoggerProvider()
    self.provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.exporter)
    )
    self.addCleanup(self.provider.shutdown)

  def test_lifecycle_events_and_step_commit_body_vs_attributes(self):
    filtered_item = _item("p_filt", 0)
    scored_ok = _item("p_ok", 0, is_valid=True)
    scored_bad = _item("p_ok", 1, is_valid=False)
    dropped_item = _item("p_drop", 0)
    events = otel_events.OrchestratorEventLogger(
        mode="train", logger_provider=self.provider
    )
    events.record_filtered_group(
        [filtered_item],
        policy_version=2,
        filter_reason=otel_events.FILTER_REASON_VERSION_WINDOW,
    )
    events.record_scored_group([scored_ok, scored_bad], [1.0, 0.0])
    events.record_scored_group_dequeued([scored_ok, scored_bad], step=3)
    events.record_scored_group_dropped([dropped_item], policy_version=2)
    events.record_step_completion(
        stats=otel_events.StepCommitStats(
            step=3,
            consumed_policy_version=2,
            policy_version=3,
            num_microbatches=2,
            microbatch_ids=["batch_0", "batch_1"],
            step_time_sec=5.0,
            step_start_unix_s=100.0,
            step_end_unix_s=105.0,
            metrics={
                "rewards/mean": 0.75,
                "actor/loss": -1.25,
                "actor/grad_norm": float("nan"),
                "actor/perplexity": float("inf"),
            },
        ),
        step_items=[scored_ok, scored_bad],
        filtered_trajectory_ids=[filtered_item.traj_id],
    )

    for it in (filtered_item, scored_ok, scored_bad, dropped_item):
      self.assertEmpty(it.metadata["lineage"].events)
    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [r.event_name for r in records],
        [
            "tunix.event.orchestrator.queue.filtered",
            "tunix.event.orchestrator.critique.scored",
            "tunix.event.orchestrator.critique.scored",
            "tunix.event.orchestrator.scored_queue.dequeued",
            "tunix.event.orchestrator.scored_queue.dequeued",
            "tunix.event.orchestrator.scored_queue.dropped",
            "tunix.event.orchestrator.step.committed",
            "tunix.event.orchestrator.step.invalid",
            otel_events.STEP_COMMIT_EVENT_NAME,
        ],
    )
    for rec in records:
      attrs = rec.attributes
      assert attrs is not None
      self.assertEqual(attrs[otel_events.MODE_ATTRIBUTE], "train")
      self.assertNotIn("tunix.mode", attrs)
    r0 = records[0].attributes
    r1 = records[1].attributes
    r2 = records[2].attributes
    r3 = records[3].attributes
    r5 = records[5].attributes
    r6 = records[6].attributes
    r7 = records[7].attributes
    assert (
        r0 is not None
        and r1 is not None
        and r2 is not None
        and r3 is not None
        and r5 is not None
        and r6 is not None
        and r7 is not None
    )
    self.assertEqual(
        r0["tunix.filter_reason"], otel_events.FILTER_REASON_VERSION_WINDOW
    )
    self.assertEqual(r0["tunix.policy_version"], 2)
    self.assertEqual(r0["tunix.prompt_id"], "p_filt")
    self.assertEqual(r0["tunix.group_index"], 0)
    self.assertEqual(r1["tunix.reward"], 1.0)
    self.assertTrue(r1["tunix.is_valid"])
    self.assertEqual(r2["tunix.reward"], 0.0)
    self.assertFalse(r2["tunix.is_valid"])
    self.assertEqual(r3["tunix.step"], 3)
    self.assertEqual(r5["tunix.policy_version"], 2)
    self.assertEqual(r6["tunix.step"], 3)
    self.assertEqual(r6["tunix.consumed_policy_version"], 2)
    self.assertEqual(r6["tunix.policy_version"], 3)
    self.assertEqual(r7["tunix.step"], 3)
    self.assertEqual(r7["tunix.policy_version"], 3)

    commit_rec = records[-1]
    c_attrs = commit_rec.attributes
    c_body = commit_rec.body
    assert c_attrs is not None and isinstance(c_body, dict)
    self.assertEqual(commit_rec.timestamp, 105_000_000_000)
    self.assertEqual(c_attrs["tunix.step"], 3)
    self.assertEqual(c_attrs["tunix.consumed_policy_version"], 2)
    self.assertEqual(c_attrs["tunix.policy_version"], 3)
    self.assertEqual(c_attrs["tunix.rollouts.trained"], 1)
    self.assertEqual(c_attrs["tunix.rollouts.invalid"], 1)
    self.assertEqual(c_attrs["tunix.rollouts.filtered"], 1)
    self.assertEqual(c_attrs["tunix.num_microbatches"], 2)
    self.assertEqual(c_attrs["tunix.step_time_sec"], 5.0)
    self.assertEqual(
        c_body["metrics"], {"rewards/mean": 0.75, "actor/loss": -1.25}
    )
    self.assertEqual(c_body["step_clock"], [100.0, 105.0])
    self.assertEqual(c_body["microbatch_ids"], ["batch_0", "batch_1"])
    self.assertEqual(c_body["trained_trajectory_ids"], [scored_ok.traj_id])
    self.assertEqual(c_body["invalid_trajectory_ids"], [scored_bad.traj_id])
    self.assertEqual(c_body["filtered_trajectory_ids"], [filtered_item.traj_id])
    self.assertNotIn("tunix.microbatch_ids", c_attrs)
    self.assertNotIn("tunix.trained_trajectory_ids", c_attrs)

  def test_step_commit_sanitizes_non_finite_and_int64_overflow(self):
    events = otel_events.OrchestratorEventLogger(
        mode="train", logger_provider=self.provider
    )
    item = _item("p_s", 0)
    events.record_step_completion(
        stats=otel_events.StepCommitStats(
            step=1,
            consumed_policy_version=1 << 64,
            policy_version=2,
            num_microbatches=1,
            step_time_sec=float("nan"),
            step_start_unix_s=float("inf"),
            step_end_unix_s=105.0,
        ),
        step_items=[item],
    )
    events.record_step_completion(
        stats=otel_events.StepCommitStats(
            step=2,
            consumed_policy_version=2,
            policy_version=3,
            num_microbatches=1,
            step_time_sec=float("-inf"),
            step_start_unix_s=100.0,
            step_end_unix_s=float("nan"),
        ),
        step_items=[item],
    )
    finished = self.exporter.get_finished_logs()
    commits = [
        r.log_record
        for r in finished
        if r.log_record.event_name == otel_events.STEP_COMMIT_EVENT_NAME
    ]
    self.assertLen(commits, 2)
    for rec in commits:
      attrs = rec.attributes
      body = rec.body
      assert attrs is not None and isinstance(body, dict)
      self.assertNotIn("tunix.step_time_sec", attrs)
      self.assertNotIn("step_time_sec", body)
      self.assertNotIn("step_clock", body)
    c0_attrs = commits[0].attributes
    c0_body = commits[0].body
    c1_attrs = commits[1].attributes
    c1_body = commits[1].body
    assert (
        c0_attrs is not None
        and isinstance(c0_body, dict)
        and c1_attrs is not None
        and isinstance(c1_body, dict)
    )
    self.assertNotIn("tunix.consumed_policy_version", c0_attrs)
    self.assertNotIn("consumed_policy_version", c0_body)
    self.assertEqual(c0_attrs["tunix.policy_version"], 2)
    self.assertEqual(c0_body["policy_version"], 2)
    self.assertEqual(c1_attrs["tunix.consumed_policy_version"], 2)
    self.assertEqual(c1_body["consumed_policy_version"], 2)
    # Non-finite `step_end_unix_s` falls back to current finite timestamp.
    self.assertGreater(commits[1].timestamp or 0, 0)
    encoded = _log_encoder.encode_logs(finished)
    self.assertNotEmpty(encoded.resource_logs)

  @parameterized.named_parameters(
      dict(
          testcase_name="normal_exit",
          task_name="gsm8k",
          exc_to_raise=None,
          final_step=7,
          expected_status="finished",
          expected_exit_code=0,
          expected_final_step=7,
          expected_error_type=None,
          expected_severity="INFO",
      ),
      dict(
          testcase_name="empty_task_name",
          task_name="",
          exc_to_raise=None,
          final_step=1,
          expected_status="finished",
          expected_exit_code=0,
          expected_final_step=1,
          expected_error_type=None,
          expected_severity="INFO",
      ),
      dict(
          testcase_name="runtime_error",
          task_name="gsm8k",
          exc_to_raise=RuntimeError("boom"),
          final_step=3,
          expected_status="failed",
          expected_exit_code=1,
          expected_final_step=3,
          expected_error_type="RuntimeError",
          expected_severity="ERROR",
      ),
      dict(
          testcase_name="system_exit_none",
          task_name="gsm8k",
          exc_to_raise=SystemExit(None),
          final_step=2,
          expected_status="finished",
          expected_exit_code=0,
          expected_final_step=2,
          expected_error_type=None,
          expected_severity="INFO",
      ),
      dict(
          testcase_name="system_exit_nonzero",
          task_name="gsm8k",
          exc_to_raise=SystemExit(2),
          final_step=2,
          expected_status="failed",
          expected_exit_code=2,
          expected_final_step=2,
          expected_error_type="SystemExit",
          expected_severity="ERROR",
      ),
      dict(
          testcase_name="system_exit_non_int",
          task_name="gsm8k",
          exc_to_raise=SystemExit("bad"),
          final_step=2,
          expected_status="failed",
          expected_exit_code=1,
          expected_final_step=2,
          expected_error_type="SystemExit",
          expected_severity="ERROR",
      ),
      dict(
          testcase_name="keyboard_interrupt",
          task_name="gsm8k",
          exc_to_raise=KeyboardInterrupt(),
          final_step=2,
          expected_status="failed",
          expected_exit_code=128 + int(signal.SIGINT),
          expected_final_step=2,
          expected_error_type="KeyboardInterrupt",
          expected_severity="ERROR",
      ),
      dict(
          testcase_name="raising_final_step_fn",
          task_name="gsm8k",
          exc_to_raise=None,
          final_step=RuntimeError("step unavailable"),
          expected_status="finished",
          expected_exit_code=0,
          expected_final_step=None,
          expected_error_type=None,
          expected_severity="INFO",
      ),
  )
  def test_track_run_emits_start_and_end_and_flushes(
      self,
      task_name: str,
      exc_to_raise: BaseException | None,
      final_step: int | Exception,
      expected_status: str,
      expected_exit_code: int,
      expected_final_step: int | None,
      expected_error_type: str | None,
      expected_severity: str,
  ):
    batch_exp = sdk_logs_export.InMemoryLogRecordExporter()
    batch_prov = sdk_logs.LoggerProvider()
    batch_prov.add_log_record_processor(
        sdk_logs_export.BatchLogRecordProcessor(
            batch_exp, schedule_delay_millis=60_000
        )
    )
    self.addCleanup(batch_prov.shutdown)
    events = otel_events.OrchestratorEventLogger(
        mode="train", logger_provider=batch_prov
    )

    def _get_step() -> int | None:
      if isinstance(final_step, Exception):
        raise final_step
      return final_step

    exc_ctx = (
        contextlib.nullcontext()
        if exc_to_raise is None
        else self.assertRaises(type(exc_to_raise))
    )
    with exc_ctx:
      with events.track_run(
          run_id="run-1", task_name=task_name, final_step_fn=_get_step
      ):
        # Verify `tunix.run.start` flushes on entry before the body exits.
        in_body_events = [
            r.log_record.event_name for r in batch_exp.get_finished_logs()
        ]
        self.assertEqual(in_body_events, [otel_events.RUN_START_EVENT_NAME])
        if exc_to_raise is not None:
          raise exc_to_raise

    finished = batch_exp.get_finished_logs()
    recs = [r.log_record for r in finished]
    self.assertEqual(
        [r.event_name for r in recs],
        [otel_events.RUN_START_EVENT_NAME, otel_events.RUN_END_EVENT_NAME],
    )
    start_body, end_body = recs[0].body, recs[1].body
    start_attrs, end_attrs = recs[0].attributes, recs[1].attributes
    if not isinstance(start_body, dict) or not isinstance(end_body, dict):
      self.fail(f"Expected dict bodies, got {start_body!r} and {end_body!r}")
    if start_attrs is None or end_attrs is None:
      self.fail("Expected non-None attributes on lifecycle records.")
    self.assertEqual(
        (start_body["run_id"], start_body["tags"], start_attrs["tunix.run_id"]),
        ("run-1", [task_name] if task_name else [], "run-1"),
    )
    if task_name:
      self.assertEqual(
          (
              start_body["task_name"],
              start_attrs["tunix.task_name"],
              end_body["task_name"],
              end_attrs["tunix.task_name"],
          ),
          (task_name, task_name, task_name, task_name),
      )
    else:
      self.assertNotIn("task_name", start_body)
      self.assertNotIn("tunix.task_name", start_attrs)
      self.assertNotIn("task_name", end_body)
      self.assertNotIn("tunix.task_name", end_attrs)
    self.assertEqual(recs[1].severity_text, expected_severity)
    self.assertEqual(
        (
            end_body["status"],
            end_body["exit_code"],
            end_body.get("final_step"),
            end_body.get("error_type"),
            end_attrs["tunix.status"],
            end_attrs["tunix.exit_code"],
            end_attrs.get("tunix.step"),
            end_attrs.get("tunix.error_type"),
        ),
        (
            expected_status,
            expected_exit_code,
            expected_final_step,
            expected_error_type,
            expected_status,
            expected_exit_code,
            expected_final_step,
            expected_error_type,
        ),
    )
    self.assertNotEmpty(_log_encoder.encode_logs(finished).resource_logs)

  def test_disabled_logger_is_noop(self):
    orch = otel_events.OrchestratorEventLogger(
        mode="train", logger_provider=otel_logs.NoOpLoggerProvider()
    )
    self.assertFalse(orch.enabled)
    item = _item("p_noop", 0)
    with orch.track_run(
        run_id="r0", task_name="gsm8k", final_step_fn=lambda: None
    ):
      pass
    orch.record_filtered_group([item], policy_version=1)
    orch.record_scored_group([item], [1.0])
    orch.record_scored_group_dequeued([item], step=0)
    orch.record_scored_group_dropped([item], policy_version=1)
    orch.record_step_completion(
        stats=otel_events.StepCommitStats(
            step=0,
            consumed_policy_version=0,
            policy_version=1,
            num_microbatches=1,
            step_time_sec=1.0,
            step_start_unix_s=10.0,
            step_end_unix_s=11.0,
        ),
        step_items=[item],
    )
    self.assertEmpty(self.exporter.get_finished_logs())


if __name__ == "__main__":
  absltest.main()
