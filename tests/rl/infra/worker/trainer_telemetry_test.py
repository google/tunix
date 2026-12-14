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

"""Unit tests for `TrainerTelemetry` unified metrics and event tracking."""

import threading
from unittest import mock

from absl.testing import absltest
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl.common import lineage
from tunix.rl.infra.worker import otel_metrics
from tunix.rl.infra.worker import trainer_telemetry
from tunix.tests.rl import otel_testing


class TrainerTelemetryTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.metric_reader = sdk_metrics_export.InMemoryMetricReader()
    self.meter_provider = sdk_metrics.MeterProvider(
        metric_readers=[self.metric_reader]
    )
    self.addCleanup(self.meter_provider.shutdown)
    self.log_exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.logger_provider = sdk_logs.LoggerProvider()
    self.logger_provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.log_exporter)
    )
    self.addCleanup(self.logger_provider.shutdown)
    self.clock = [10.0]

  def _make_telemetry(
      self,
      *,
      worker_id: str = "trainer_0",
      with_events: bool = True,
  ) -> trainer_telemetry.TrainerTelemetry:
    tel = trainer_telemetry.TrainerTelemetry(
        worker_id=worker_id,
        meter_provider=self.meter_provider,
        logger_provider=self.logger_provider if with_events else None,
        idle_clock=lambda: self.clock[0],
    )
    self.addCleanup(tel.close, wait=True)
    return tel

  def test_track_async_rpc_handoff_records_host_device_tokens_and_events(self):
    tel = self._make_telemetry()
    tel.reset_idle()
    batch_ctx = lineage.LineageContext(
        tracking_id="batch_7",
        task_name="math",
        parent_tracking_ids=["traj_0"],
    )
    gate = threading.Event()
    self.addCleanup(gate.set)

    def _wait_device() -> None:
      gate.wait(timeout=5.0)
      self.clock[0] = 10.75

    with mock.patch.object(
        otel_metrics, "perf_counter_s", side_effect=[1.0, 1.02]
    ):
      self.clock[0] = 10.25
      with tel.track_async_rpc(
          "fwd_bwd",
          token_counts=(12, 4),
          lineage_ctx=batch_ctx,
          request_id="req-async",
      ) as track_device:
        track_device(_wait_device)

    gate.set()
    self.assertEqual(tel.complete_step_and_flush_waits(), (0.25,))

    metrics = otel_testing.collect_metrics(self.metric_reader)
    step_by_phase = {
        attrs["phase"]: (val, cnt)
        for val, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertAlmostEqual(step_by_phase["fwd_bwd"][0], 0.02, places=5)
    self.assertEqual(step_by_phase["fwd_bwd"][1], 1)
    self.assertAlmostEqual(step_by_phase["fwd_bwd_device"][0], 0.5, places=5)
    self.assertEqual(step_by_phase["fwd_bwd_device"][1], 1)
    tokens = {
        attrs["token_type"]: val
        for val, _, attrs in metrics["tunix.trainer.tokens.processed"]
    }
    self.assertEqual(tokens, {"valid": 12, "padded": 4})

    done_recs = [
        r.log_record.attributes
        for r in self.log_exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "fwd_bwd_done"
    ]
    self.assertLen(done_recs, 1)
    self.assertContainsSubset(
        {
            "tunix.worker_id": "trainer_0",
            "tunix.batch_id": "batch_7",
            "tunix.task_name": "math",
            "tunix.request_id": "req-async",
            "tunix.device_tracked": True,
            "tunix.ok": True,
        }.items(),
        done_recs[0].items(),
    )

  def test_track_async_rpc_sync_fallback_preserves_empty_request_id(self):
    tel = self._make_telemetry()
    tel.reset_idle()
    with mock.patch.object(
        otel_metrics, "perf_counter_s", side_effect=[2.0, 2.05]
    ):
      self.clock[0] = 11.0
      with tel.track_async_rpc("fwd_bwd", token_counts=(3, 1), request_id=""):
        self.clock[0] = 11.1

    metrics = otel_testing.collect_metrics(self.metric_reader)
    step_by_phase = {
        attrs["phase"]: (val, cnt)
        for val, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertEqual(set(step_by_phase), {"fwd_bwd"})
    self.assertAlmostEqual(step_by_phase["fwd_bwd"][0], 0.05, places=5)
    tokens = {
        attrs["token_type"]: val
        for val, _, attrs in metrics["tunix.trainer.tokens.processed"]
    }
    self.assertEqual(tokens, {"valid": 3, "padded": 1})

    done_recs = [
        r.log_record.attributes
        for r in self.log_exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "fwd_bwd_done"
    ]
    self.assertLen(done_recs, 1)
    self.assertEqual(done_recs[0]["tunix.request_id"], "")
    self.assertFalse(done_recs[0]["tunix.device_tracked"])
    self.assertTrue(done_recs[0]["tunix.ok"])

  def test_track_async_rpc_error_skips_metrics_and_omits_none_request_id(self):
    tel = self._make_telemetry()
    tel.reset_idle()
    with mock.patch.object(otel_metrics, "perf_counter_s", side_effect=[3.0]):
      with self.assertRaisesRegex(RuntimeError, "fwd boom"):
        with tel.track_async_rpc(
            "fwd_bwd", token_counts=(99, 99), request_id=None
        ):
          raise RuntimeError("fwd boom")

    metrics = otel_testing.collect_metrics(self.metric_reader)
    self.assertNotIn("tunix.trainer.step.duration", metrics)
    self.assertNotIn("tunix.trainer.tokens.processed", metrics)

    done_recs = [
        r.log_record.attributes
        for r in self.log_exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "fwd_bwd_done"
    ]
    self.assertLen(done_recs, 1)
    self.assertNotIn("tunix.request_id", done_recs[0])
    self.assertFalse(done_recs[0]["tunix.device_tracked"])
    self.assertFalse(done_recs[0]["tunix.ok"])

  def test_track_optimizer_step_excludes_flush_from_rpc_and_records_event(self):
    tel = self._make_telemetry()
    tel.reset_idle()
    release = threading.Event()
    self.addCleanup(release.set)

    # Queue an async op gated on `release` so clock mutations stay serialized.
    self.clock[0] = 10.2
    with tel.track_async_rpc("fwd_bwd", request_id="mb-0") as track_device:

      def _slow_device() -> None:
        release.wait(timeout=5.0)
        self.clock[0] = 12.0

      track_device(_slow_device)

    orig_flush = tel.complete_step_and_flush_waits
    flush_called = False

    with mock.patch.object(
        otel_metrics, "perf_counter_s", side_effect=[5.0, 5.15]
    ) as perf_mock:

      def _checked_flush() -> tuple[float, ...]:
        nonlocal flush_called
        flush_called = True
        # `opt_step.rpc()` must have already sampled its exit timestamp.
        self.assertEqual(perf_mock.call_count, 2)
        return orig_flush()

      with mock.patch.object(
          tel, "complete_step_and_flush_waits", side_effect=_checked_flush
      ):
        self.clock[0] = 10.3
        with tel.track_optimizer_step() as opt_step:
          with opt_step.rpc():
            self.clock[0] = 10.45
            release.set()
          waits = opt_step.flush_waits(np.int64(0))
          self.clock[0] = 12.5

    self.assertTrue(flush_called)
    self.assertLen(waits, 1)
    self.assertAlmostEqual(waits[0], 0.2, places=6)
    self.assertEqual(tel.idle_tracker.idle_snapshot().phase, "steady")

    metrics = otel_testing.collect_metrics(self.metric_reader)
    step_by_phase = {
        attrs["phase"]: (val, cnt)
        for val, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertAlmostEqual(step_by_phase["optimizer_step"][0], 0.15, places=5)
    self.assertEqual(step_by_phase["optimizer_step"][1], 1)

    opt_done = [
        r.log_record.attributes
        for r in self.log_exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "optimizer_step_done"
    ]
    self.assertLen(opt_done, 1)
    self.assertEqual(opt_done[0]["tunix.train_step"], 0)
    self.assertTrue(opt_done[0]["tunix.ok"])
    self.assertAlmostEqual(opt_done[0]["tunix.duration_s"], 0.5, places=5)

  def test_track_optimizer_step_rpc_error_skips_flush_and_phase_switch(self):
    tel = self._make_telemetry()
    tel.reset_idle()

    with self.assertRaisesRegex(RuntimeError, "rpc failed"):
      with tel.track_optimizer_step() as opt_step:
        with opt_step.rpc():
          raise RuntimeError("rpc failed")
        opt_step.flush_waits(99)  # pragma: no cover

    self.assertEqual(tel.idle_tracker.idle_snapshot().phase, "warmup")
    metrics = otel_testing.collect_metrics(self.metric_reader)
    self.assertNotIn("tunix.trainer.step.duration", metrics)
    done_recs = [
        r.log_record.attributes
        for r in self.log_exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "optimizer_step_done"
    ]
    self.assertLen(done_recs, 1)
    self.assertFalse(done_recs[0]["tunix.ok"])
    self.assertNotIn("tunix.train_step", done_recs[0])

  def test_track_optimizer_step_latched_flush_error_omits_train_step(self):
    tel = self._make_telemetry()
    tel.reset_idle()

    def _raise_device_fault() -> None:
      raise RuntimeError("device fault")

    with tel.track_async_rpc("fwd_bwd") as track_device:
      track_device(_raise_device_fault)
    with self.assertRaisesRegex(RuntimeError, "device fault"):
      with tel.track_optimizer_step() as opt_step:
        with opt_step.rpc():
          pass
        opt_step.flush_waits(7)

    opt_done = [
        r.log_record.attributes
        for r in self.log_exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "optimizer_step_done"
    ]
    self.assertLen(opt_done, 1)
    self.assertFalse(opt_done[0]["tunix.ok"])
    self.assertNotIn("tunix.train_step", opt_done[0])

  def test_track_sync_rpc_merges_done_attrs_and_records_duration(self):
    tel = self._make_telemetry()
    tel.reset_idle()
    batch_ctx = lineage.LineageContext(
        tracking_id="batch_3", task_name="code", parent_tracking_ids=["traj_1"]
    )

    with mock.patch.object(
        otel_metrics, "perf_counter_s", side_effect=[1.0, 1.4]
    ):
      with tel.track_sync_rpc(
          "checkpoint_restore",
          lineage_ctx=batch_ctx,
          attributes_fn=lambda: {"step": 5},
      ) as done_attrs:
        done_attrs["step"] = 42

    metrics = otel_testing.collect_metrics(self.metric_reader)
    step_by_phase = {
        attrs["phase"]: (val, cnt)
        for val, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertAlmostEqual(
        step_by_phase["checkpoint_restore"][0], 0.4, places=5
    )
    self.assertEqual(step_by_phase["checkpoint_restore"][1], 1)

    recs = [
        r.log_record.attributes for r in self.log_exporter.get_finished_logs()
    ]
    self.assertEqual(
        [r["tunix.operation"] for r in recs],
        ["checkpoint_restore_start", "checkpoint_restore_done"],
    )
    self.assertEqual(recs[0]["tunix.step"], 5)
    self.assertEqual(recs[0]["tunix.batch_id"], "batch_3")
    self.assertEqual(recs[1]["tunix.step"], 42)
    self.assertTrue(recs[1]["tunix.ok"])

  def test_track_sync_rpc_error_skips_metric_and_discards_done_attrs(self):
    tel = self._make_telemetry()
    tel.reset_idle()

    with mock.patch.object(otel_metrics, "perf_counter_s", side_effect=[2.0]):
      with self.assertRaisesRegex(RuntimeError, "restore boom"):
        with tel.track_sync_rpc(
            "checkpoint_restore",
            attributes_fn=lambda: {"step": 11},
        ) as done_attrs:
          done_attrs["step"] = 999
          raise RuntimeError("restore boom")

    metrics = otel_testing.collect_metrics(self.metric_reader)
    self.assertNotIn("tunix.trainer.step.duration", metrics)

    recs = [
        r.log_record.attributes for r in self.log_exporter.get_finished_logs()
    ]
    self.assertEqual(
        [r["tunix.operation"] for r in recs],
        ["checkpoint_restore_start", "checkpoint_restore_done"],
    )
    self.assertEqual(recs[0]["tunix.step"], 11)
    self.assertEqual(recs[1]["tunix.step"], 11)
    self.assertFalse(recs[1]["tunix.ok"])

  def test_disabled_events_skips_attributes_fn_and_sync_window(self):
    tel = self._make_telemetry(with_events=False)
    tel.reset_idle()
    ran = threading.Event()

    with mock.patch.object(
        tel.idle_tracker,
        "sync_window",
        side_effect=AssertionError("sync_window must not run when disabled"),
    ):
      with tel.track_sync_rpc(
          "checkpoint_restore",
          attributes_fn=mock.Mock(
              side_effect=AssertionError("attributes_fn must not run")
          ),
      ) as done_attrs:
        done_attrs["step"] = 10

      with tel.track_async_rpc("fwd_bwd", token_counts=(2, 3)) as track_device:
        track_device(ran.set)

      with tel.track_optimizer_step() as opt_step:
        with opt_step.rpc():
          pass
        opt_step.flush_waits(1)

    self.assertTrue(ran.is_set())
    self.assertEmpty(self.log_exporter.get_finished_logs())
    metrics = otel_testing.collect_metrics(self.metric_reader)
    step_phases = {
        attrs["phase"]: cnt
        for _, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertEqual(
        step_phases,
        {
            "checkpoint_restore": 1,
            "fwd_bwd": 1,
            "fwd_bwd_device": 1,
            "optimizer_step": 1,
        },
    )

  def test_disabled_otel_api_and_events_noop_safely(self):
    with mock.patch.object(otel_metrics, "otel_api", None):
      tel = self._make_telemetry(worker_id="trainer_noop", with_events=False)
      tel.reset_idle(enter_warmup=True)
      with tel.track_rpc(weight_sync_direction="send"):
        pass
      with tel.track_sync_rpc("checkpoint_save") as done_attrs:
        done_attrs["step"] = 1
      with tel.track_async_rpc("fwd_bwd", token_counts=(1, 1)) as track_device:
        track_device(lambda: None)
      with tel.track_optimizer_step() as opt_step:
        with opt_step.rpc():
          pass
        opt_step.flush_waits(1)
    self.assertEmpty(otel_testing.collect_metrics(self.metric_reader))
    self.assertEmpty(self.log_exporter.get_finished_logs())


if __name__ == "__main__":
  absltest.main()
