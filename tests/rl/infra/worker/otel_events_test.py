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

"""Unit tests for trainer OpenTelemetry structured event logging."""

import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_events as common_otel_events
from tunix.rl.infra.worker import device_idle_tracker
from tunix.rl.infra.worker import otel_events


class TrainerEventLoggerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.provider = sdk_logs.LoggerProvider()
    self.provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.exporter)
    )
    self.addCleanup(self.provider.shutdown)
    self.now = [0.0]
    self.tracker = device_idle_tracker.DeviceIdleTracker(
        clock=lambda: self.now[0], armed=True, initial_phase="default"
    )
    self.addCleanup(self.tracker.close, wait=False)

  def test_single_track_emission_links_batch_without_mutating_lineage(self):
    batch_ctx = lineage.LineageContext(
        tracking_id="batch_0",
        task_name="math",
        parent_tracking_ids=["traj_0", "traj_1"],
    )
    events = otel_events.TrainerEventLogger(
        "trainer_0",
        idle_tracker=self.tracker,
        logger_provider=self.provider,
        wall_clock=lambda: 1000.0,
    )
    done_attrs: dict[str, int] = {}
    self.now[0] = 1.0
    with events.track(
        "per_token_logps",
        lineage_ctx=batch_ctx,
        attributes={"request_id": "req-1"},
    ):
      self.now[0] = 1.25
    with events.track("optimizer_step", done_attrs=done_attrs):
      self.now[0] = 1.50
      done_attrs["train_step"] = 4

    self.assertEmpty(batch_ctx.events)
    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [(r.event_name, r.attributes["tunix.tracking_id"]) for r in records],
        [
            (
                "tunix.event.worker.trainer.per_token_logps_start",
                "trainer:trainer_0",
            ),
            (
                "tunix.event.worker.trainer.per_token_logps_done",
                "trainer:trainer_0",
            ),
            (
                "tunix.event.worker.trainer.optimizer_step_start",
                "trainer:trainer_0",
            ),
            (
                "tunix.event.worker.trainer.optimizer_step_done",
                "trainer:trainer_0",
            ),
        ],
    )
    self.assertEqual(records[0].attributes["tunix.task_name"], "math")
    self.assertEqual(records[0].attributes["tunix.batch_id"], "batch_0")
    self.assertEqual(records[1].attributes["tunix.duration_s"], 0.25)
    self.assertEqual(records[-1].attributes["tunix.worker_id"], "trainer_0")
    self.assertEqual(records[-1].attributes["tunix.train_step"], 4)
    self.assertEqual(records[-1].attributes["tunix.duration_s"], 0.25)
    self.assertTrue(records[-1].attributes["tunix.ok"])

  def test_pipelined_async_microbatches_and_deferred_optimizer_step(self):
    self.now[0] = 10.0
    tracker = device_idle_tracker.DeviceIdleTracker(
        clock=lambda: self.now[0], armed=False, initial_phase="warmup"
    )
    self.addCleanup(tracker.close, wait=True)
    tracker.reset()
    # Anchor wall_offset = 100.0 - 10.0 = 90.0 so mono 10.2 -> wall 100.2.
    events = otel_events.TrainerEventLogger(
        "trainer_0",
        idle_tracker=tracker,
        logger_provider=self.provider,
        wall_clock=lambda: 100.0,
    )

    mb0_gate = threading.Event()
    mb1_gate = threading.Event()
    mb0_ctx = lineage.LineageContext(
        tracking_id="batch_0", parent_tracking_ids=["traj_0"]
    )
    mb1_ctx = lineage.LineageContext(
        tracking_id="batch_1", parent_tracking_ids=["traj_1"]
    )

    def _wait_mb0() -> None:
      mb0_gate.wait(timeout=5.0)
      self.now[0] = 10.7

    def _wait_mb1() -> None:
      mb1_gate.wait(timeout=5.0)
      self.now[0] = 11.2

    self.now[0] = 10.2
    with (
        events.track_async("fwd_bwd", lineage_ctx=mb0_ctx) as handoff,
        tracker.busy_scope() as set_wait,
    ):
      handoff(set_wait, _wait_mb0)

    self.now[0] = 10.202
    with (
        events.track_async("fwd_bwd", lineage_ctx=mb1_ctx) as handoff,
        tracker.busy_scope() as set_wait,
    ):
      handoff(set_wait, _wait_mb1)

    self.now[0] = 10.204
    with events.track("optimizer_step"):
      with tracker.busy_scope():
        mb0_gate.set()
        mb1_gate.set()
      # Flushing inside `track()` drains once so `finish_sync_window()` hits
      # the O(1) fast path without a second observer barrier.
      waits = tracker.flush(next_phase="steady")
      self.now[0] = 11.25

    self.assertLen(waits, 2)
    self.assertAlmostEqual(waits[0], 0.2)
    self.assertAlmostEqual(waits[1], 0.0)

    recs = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [
            (
                r.attributes["tunix.operation"],
                round(r.body["timestamp_s"], 3),
                r.attributes.get("tunix.duration_s"),
            )
            for r in recs
        ],
        [
            ("fwd_bwd_start", 100.2, None),
            ("fwd_bwd_done", 100.7, 0.5),
            ("fwd_bwd_start", 100.7, None),
            ("fwd_bwd_done", 101.2, 0.5),
            ("optimizer_step_start", 101.2, None),
            ("optimizer_step_done", 101.25, 0.05),
        ],
    )
    self.assertTrue(recs[1].attributes["tunix.device_tracked"])
    self.assertEqual(recs[1].attributes["tunix.batch_id"], "batch_0")
    self.assertAlmostEqual(
        recs[3].attributes["tunix.queue_wait_s"], 0.498, places=6
    )

  def test_fallback_short_circuit_close_rejection_and_clamped_duration(self):
    self.now[0] = 200.0
    events = otel_events.TrainerEventLogger(
        "trainer_0",
        idle_tracker=self.tracker,
        logger_provider=self.provider,
        wall_clock=lambda: 200.0,
    )

    # 1. Sync fallback (`token=None` -> `handoff` not called).
    with events.track_async("fwd_bwd"), self.tracker.busy_scope():
      self.now[0] = 200.05

    # 2. Wedged async op in flight while failing RPCs skip wait & watermark.
    entered = threading.Event()
    wedged = threading.Event()
    self.addCleanup(wedged.set)

    def _wedged_wait() -> None:
      entered.set()
      wedged.wait(timeout=5.0)
      self.now[0] = 200.50

    self.now[0] = 200.10
    with (
        events.track_async(
            "fwd_bwd", attributes={"request_id": "wedged"}
        ) as handoff,
        self.tracker.busy_scope() as set_wait,
    ):
      handoff(set_wait, _wedged_wait)
    self.assertTrue(entered.wait(timeout=5.0))

    self.now[0] = 250.0
    with self.assertRaisesRegex(RuntimeError, "host fwd boom"):
      with events.track_async("fwd_bwd"), self.tracker.busy_scope():
        raise RuntimeError("host fwd boom")
    with self.assertRaisesRegex(RuntimeError, "opt boom"):
      done_attrs: dict[str, int] = {"train_step": 99}
      with (
          events.track("optimizer_step", done_attrs=done_attrs),
          self.tracker.busy_scope(),
      ):
        raise RuntimeError("opt boom")

    wedged.set()
    self.tracker.flush()

    # 3. Once drained, `track()` clamps `start_s` to watermark (200.50) and
    #    reports `duration_s == done_s - start_s` (0.10s, matching slice width).
    self.now[0] = 200.20
    with events.track("checkpoint_save"):
      in_flight = [
          (
              r.log_record.attributes["tunix.operation"],
              r.log_record.body["timestamp_s"],
          )
          for r in self.exporter.get_finished_logs()
          if r.log_record.attributes["tunix.operation"].startswith(
              "checkpoint_save"
          )
      ]
      self.assertEqual(in_flight, [("checkpoint_save_start", 200.50)])
      self.now[0] = 200.60

    ckpt_done = self.exporter.get_finished_logs()[-1].log_record
    self.assertAlmostEqual(ckpt_done.attributes["tunix.duration_s"], 0.10)

    # 4. Short-circuited queued microbatch after latched `_error` emits
    #    `device_tracked=False` rather than synthetic 0s TPU execution.
    self.exporter.clear()
    self.now[0] = 201.0

    def _failing_wait() -> None:
      self.now[0] = 201.2
      raise RuntimeError("device fault")

    with (
        events.track_async("fwd_bwd", attributes={"request_id": "bad"})
        as handoff,
        self.tracker.busy_scope() as set_wait,
    ):
      handoff(set_wait, _failing_wait)
    with (
        events.track_async("fwd_bwd", attributes={"request_id": "skipped"})
        as handoff,
        self.tracker.busy_scope() as set_wait,
    ):
      handoff(set_wait, lambda: None)
    with self.assertRaisesRegex(RuntimeError, "device fault"):
      self.tracker.flush()

    done_by_req = {
        r.log_record.attributes["tunix.request_id"]: (
            r.log_record.attributes["tunix.device_tracked"],
            r.log_record.attributes["tunix.ok"],
        )
        for r in self.exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "fwd_bwd_done"
    }
    self.assertEqual(
        done_by_req, {"bad": (True, False), "skipped": (False, False)}
    )

    # 5. Concurrent `close()` rejecting handoff falls back to host-bounded
    #    events regardless of `busy_scope()` / `track_async()` nesting order.
    self.exporter.clear()
    self.tracker.close(wait=True)
    self.now[0] = 202.0
    with (
        self.tracker.busy_scope() as set_wait,
        events.track_async("fwd_bwd", attributes={"request_id": "closed"})
        as handoff,
    ):
      handoff(set_wait, lambda: None)
      self.now[0] = 202.05

    closed_recs = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [r.attributes["tunix.operation"] for r in closed_recs],
        ["fwd_bwd_start", "fwd_bwd_done"],
    )
    self.assertFalse(closed_recs[1].attributes["tunix.device_tracked"])
    self.assertTrue(closed_recs[1].attributes["tunix.ok"])

  def test_disabled_skips_clock_and_forwards_device_wait(self):
    events = otel_events.TrainerEventLogger(
        "trainer_0",
        idle_tracker=self.tracker,
        wall_clock=lambda: 0.0,
    )
    self.assertFalse(events.enabled)
    ran = threading.Event()
    with mock.patch.object(
        self.tracker,
        "sync_window",
        side_effect=AssertionError("sync_window must not run when disabled"),
    ):
      with (
          events.track_async("fwd_bwd") as handoff,
          self.tracker.busy_scope() as set_wait,
      ):
        handoff(set_wait, ran.set)
      self.tracker.flush()
      self.assertTrue(ran.is_set())
      with events.track("optimizer_step"):
        pass

    with mock.patch.object(common_otel_events, "otel_logs", None):
      unavailable = otel_events.TrainerEventLogger(
          "trainer_0",
          idle_tracker=self.tracker,
          logger_provider=self.provider,
          wall_clock=lambda: 0.0,
      )
      self.assertFalse(unavailable.enabled)
      with unavailable.track("optimizer_step"):
        pass
    self.assertEmpty(self.exporter.get_finished_logs())

  @parameterized.named_parameters(
      ("explicit_int", 5, {"step": 1}, {"step": 5}),
      ("explicit_zero_overrides_metadata", 0, {"step": 9}, {"step": 0}),
      ("explicit_np_int64", np.int64(7), None, {"step": 7}),
      ("metadata_int", None, {"step": 42}, {"step": 42}),
      ("metadata_zero", None, {"step": 0}, {"step": 0}),
      ("metadata_np_int64", None, {"step": np.int64(3)}, {"step": 3}),
      ("none_step_and_metadata", None, None, {}),
      ("empty_metadata", None, {}, {}),
      ("non_mapping_metadata", None, [1, 2], {}),
      ("bool_step_rejected", True, None, {}),
      ("metadata_bool_rejected", None, {"step": True}, {}),
      ("metadata_np_bool_rejected", None, {"step": np.bool_(True)}, {}),
      ("metadata_float_rejected", None, {"step": 1.5}, {}),
      ("metadata_str_rejected", None, {"step": "7"}, {}),
  )
  def test_checkpoint_step_attrs(self, step, metadata, expected):
    self.assertEqual(
        otel_events.checkpoint_step_attrs(step=step, metadata=metadata),
        expected,
    )

  def test_logps_event_attrs(self):
    req = datatypes.LogprobsRequest(
        request_id="req-logps-42",
        prompt_tokens=np.zeros((2, 1), dtype=np.int32),
        completion_tokens=np.zeros((2, 3), dtype=np.int32),
        temperature=1.0,
        model_role="actor",
    )
    self.assertEqual(
        otel_events.logps_event_attrs(req, np.int64(2)),
        {
            "request_id": "req-logps-42",
            "model_role": "actor",
            "batch_size": 2,
        },
    )


if __name__ == "__main__":
  absltest.main()
