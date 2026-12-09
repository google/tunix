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

"""Unit tests for base dist_rl OpenTelemetry event-log emitter."""

import threading
from unittest import mock

from absl.testing import absltest
from opentelemetry import _logs as otel_logs
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.dist_rl.common import lineage
from tunix.dist_rl.common import otel_events


class OtelEventsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.provider = sdk_logs.LoggerProvider()
    self.provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.exporter)
    )
    self.addCleanup(self.provider.shutdown)

  def test_emit_reads_lineage_without_mutating_it_and_sanitizes_attrs(self):
    ctx = lineage.LineageContext(
        tracking_id="batch_0",
        task_name="math",
        parent_tracking_ids=["traj_0", "traj_1"],
    )
    events = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=self.provider
    )
    events.emit(
        "worker.test",
        "op_done",
        lineage_ctx=ctx,
        attributes={
            "request_id": "req-1",
            "ok": True,
            "count": 4,
            "duration_s": 0.25,
            "tags": ["a", "b"],
            "nan_val": float("nan"),
            "inf_val": float("inf"),
            "huge_int": 1 << 70,
            "mixed_seq": [1, "x"],
            "tracking_id": "must_not_override",
        },
        timestamp_s=123.5,
    )

    self.assertEmpty(ctx.events)
    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(records, 1)
    rec = records[0]
    self.assertEqual(rec.event_name, "tunix.event.worker.test.op_done")
    self.assertEqual(rec.timestamp, 123_500_000_000)
    self.assertEqual(rec.body, {"timestamp_s": 123.5})
    self.assertEqual(rec.attributes["tunix.tracking_id"], "batch_0")
    self.assertEqual(rec.attributes["tunix.task_name"], "math")
    self.assertEqual(
        rec.attributes["tunix.parent_tracking_ids"], ("traj_0", "traj_1")
    )
    self.assertEqual(rec.attributes["tunix.request_id"], "req-1")
    self.assertTrue(rec.attributes["tunix.ok"])
    self.assertEqual(rec.attributes["tunix.count"], 4)
    self.assertEqual(rec.attributes["tunix.duration_s"], 0.25)
    self.assertEqual(rec.attributes["tunix.tags"], ("a", "b"))
    self.assertNotIn("tunix.nan_val", rec.attributes)
    self.assertNotIn("tunix.inf_val", rec.attributes)
    self.assertNotIn("tunix.huge_int", rec.attributes)
    self.assertNotIn("tunix.mixed_seq", rec.attributes)

  def test_resolve_timestamp_guards_overflow_and_booleans(self):
    events = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=self.provider
    )
    bad_timestamps: tuple[object, ...] = (
        0.0,
        -0.0,
        -5.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        1e30,
        1.79e308,
        False,
    )
    for raw_ts in bad_timestamps:
      events.emit("worker.test", "ping", timestamp_s=raw_ts)  # type: ignore[arg-type]

    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(records, len(bad_timestamps))
    self.assertEqual(records[0].timestamp, 0)
    self.assertEqual(records[0].body, {"timestamp_s": 0.0})
    self.assertEqual(records[1].timestamp, 0)
    for rec in records[2:]:
      self.assertGreater(rec.timestamp, 0)
      self.assertLessEqual(rec.timestamp, (1 << 64) - 1)
      self.assertGreater(rec.body["timestamp_s"], 0.0)

  def test_noop_when_opentelemetry_unavailable_or_noop_provider(self):
    # Default unconfigured global provider (`ProxyLoggerProvider`) is a no-op.
    proxy_events = otel_events.OtelEventLogger("tunix.test")
    self.assertFalse(proxy_events.enabled)
    proxy_events.emit("worker.test", "ping")

    noop_events = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=otel_logs.NoOpLoggerProvider()
    )
    self.assertFalse(noop_events.enabled)
    noop_events.emit("worker.test", "ping")

    # A processor-less SDK LoggerProvider reports `logger.enabled() == False`.
    empty_provider = sdk_logs.LoggerProvider()
    self.addCleanup(empty_provider.shutdown)
    empty_events = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=empty_provider
    )
    self.assertFalse(empty_events.enabled)
    empty_events.emit("worker.test", "ping")

    # A provider returning `NoOpLogger` is treated as disabled.
    class _ReturnsNoOpProvider:

      def get_logger(self, scope: str):
        del scope
        return otel_logs.NoOpLogger("")

    noop_logger_events = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=_ReturnsNoOpProvider()  # type: ignore[arg-type]
    )
    self.assertFalse(noop_logger_events.enabled)
    noop_logger_events.emit("worker.test", "ping")

    with mock.patch.object(otel_events, "otel_logs", None):
      self.assertEqual(otel_events._collect_noop_logger_types(), ())
      unavailable_events = otel_events.OtelEventLogger("tunix.test")
      self.assertFalse(unavailable_events.enabled)
      unavailable_events.emit("worker.test", "ping")

  def test_legacy_otel_api_without_logger_enabled_method(self):
    # Verify real ProxyLogger (from opentelemetry._logs._internal) and
    # NoOpLogger are both captured in `_NOOP_LOGGERS`.
    default_logger = otel_logs.get_logger_provider().get_logger("tunix.test")
    self.assertIsInstance(default_logger, otel_events._NOOP_LOGGERS)
    self.assertIsInstance(otel_logs.NoOpLogger(""), otel_events._NOOP_LOGGERS)

    # opentelemetry-api <= 1.44.0 ProxyLogger / NoOpLogger lack `.enabled()`.
    proxy_emitted: list[object] = []

    class _LegacyProxyLogger:

      def emit(self, record):
        proxy_emitted.append(record)

    class _LegacyProxyProvider:

      def get_logger(self, scope: str):
        del scope
        return _LegacyProxyLogger()

    with mock.patch.object(otel_events, "_NOOP_LOGGERS", (_LegacyProxyLogger,)):
      legacy_proxy_events = otel_events.OtelEventLogger(
          "tunix.test", logger_provider=_LegacyProxyProvider()  # type: ignore[arg-type]
      )
      self.assertFalse(legacy_proxy_events.enabled)
      legacy_proxy_events.emit("worker.test", "ping")
    self.assertEmpty(proxy_emitted)

    # A real SDK logger on opentelemetry-api <= 1.44.0 without `.enabled()`
    # must stay enabled and still emit records.
    emitted: list[object] = []

    class _LegacySdkLogger:

      def emit(self, record):
        emitted.append(record)

    class _LegacySdkProvider:

      def get_logger(self, scope: str):
        del scope
        return _LegacySdkLogger()

    legacy_sdk_events = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=_LegacySdkProvider()  # type: ignore[arg-type]
    )
    self.assertTrue(legacy_sdk_events.enabled)
    legacy_sdk_events.emit("worker.test", "ping")
    self.assertLen(emitted, 1)

  def test_default_attributes_parent_str_rejection_and_emit_exception_guard(
      self,
  ):
    events = otel_events.OtelEventLogger(
        "tunix.test",
        logger_provider=self.provider,
        default_attributes={"worker_id": "w0", "bad": float("nan")},
    )
    disabled_events = otel_events.OtelEventLogger(
        "tunix.disabled", logger_provider=otel_logs.NoOpLoggerProvider()
    )
    ctx = lineage.LineageContext(
        tracking_id="traj_0", parent_tracking_ids=["p_ctx"]
    )
    for bad_parents in ("p0", b"p0", "", b""):
      with self.assertRaises(TypeError):
        events.emit(
            "worker.test",
            "ping",
            lineage_ctx=ctx,
            parent_tracking_ids=bad_parents,  # type: ignore[arg-type]
        )
      with self.assertRaises(TypeError):
        disabled_events.emit(
            "worker.test",
            "ping",
            lineage_ctx=ctx,
            parent_tracking_ids=bad_parents,  # type: ignore[arg-type]
        )
    with mock.patch.object(otel_events, "otel_logs", None):
      with self.assertRaises(TypeError):
        otel_events.emit_log_record(
            self.provider.get_logger("tunix.direct"),
            event_name="tunix.event.worker.test.ping",
            component="worker.test",
            operation="ping",
            parent_tracking_ids=b"p0",  # type: ignore[arg-type]
        )
    events.emit(
        "worker.test",
        "ping",
        parent_tracking_ids=("p0",),
        attributes={"step": 1},
    )
    events.emit(
        "worker.test",
        "ping",
        parent_tracking_ids=("p0",),
        attributes={"worker_id": "w1"},
    )
    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(records, 2)
    attrs0 = records[0].attributes
    attrs1 = records[1].attributes
    assert attrs0 is not None and attrs1 is not None
    self.assertEqual(attrs0["tunix.worker_id"], "w0")
    self.assertEqual(attrs0["tunix.step"], 1)
    self.assertNotIn("tunix.bad", attrs0)
    self.assertEqual(attrs1["tunix.worker_id"], "w1")

    # Direct `emit_log_record` callers also get `tunix.` prefixing,
    # sanitization, override precedence, and core-key protection on
    # `default_attributes`.
    direct_logger = self.provider.get_logger("tunix.direct")
    otel_events.emit_log_record(
        direct_logger,
        event_name="tunix.event.worker.test.direct",
        component="worker.test",
        operation="direct",
        tracking_id="traj_direct",
        default_attributes={
            "worker_id": "w_default",
            "role": "rollout",
            "bad": float("nan"),
            "tracking_id": "must_not_override",
        },
        attributes={
            "worker_id": "w_override",
            "role": float("nan"),
        },
    )
    direct_attrs = self.exporter.get_finished_logs()[-1].log_record.attributes
    assert direct_attrs is not None
    self.assertEqual(direct_attrs["tunix.worker_id"], "w_override")
    self.assertEqual(direct_attrs["tunix.role"], "rollout")
    self.assertEqual(direct_attrs["tunix.tracking_id"], "traj_direct")
    self.assertNotIn("worker_id", direct_attrs)
    self.assertNotIn("role", direct_attrs)
    self.assertNotIn("bad", direct_attrs)
    self.assertNotIn("tunix.bad", direct_attrs)

    class _FailingProcessor(sdk_logs.LogRecordProcessor):

      def on_emit(self, log_record):
        del log_record
        raise RuntimeError("exporter down")

      def shutdown(self, timeout_millis=30000):
        del timeout_millis

      def force_flush(self, timeout_millis=30000):
        del timeout_millis
        return True

    failing_provider = sdk_logs.LoggerProvider()
    failing_provider.add_log_record_processor(_FailingProcessor())
    self.addCleanup(failing_provider.shutdown)
    failing_events = otel_events.OtelEventLogger(
        "tunix.fail", logger_provider=failing_provider
    )
    with (
        mock.patch.object(otel_events, "_last_emit_error_s", float("-inf")),
        mock.patch.object(
            otel_events.time, "monotonic", side_effect=[100.0, 110.0, 160.0]
        ),
    ):
      with self.assertLogs(otel_events.__name__, level="WARNING") as logs:
        failing_events.emit("worker.test", "boom1")
        failing_events.emit("worker.test", "boom2")
        failing_events.emit("worker.test", "boom3")
    # Second failure inside the 60s throttle window is suppressed; third logs
    # again once the interval elapses.
    self.assertLen(logs.output, 2)
    self.assertIn("boom1", logs.output[0])
    self.assertIn("exporter down", logs.output[0])
    self.assertIn("boom3", logs.output[1])
    self.assertIn("exporter down", logs.output[1])

  def test_global_provider_resolution_and_concurrent_first_call(self):
    with mock.patch.object(
        otel_logs, "get_logger_provider", return_value=self.provider
    ):
      events = otel_events.OtelEventLogger("tunix.global")
      barrier = threading.Barrier(8)
      errors: list[BaseException] = []

      def _worker(idx: int) -> None:
        try:
          barrier.wait(timeout=5.0)
          events.emit("worker.test", "ping", attributes={"idx": idx})
        except BaseException as exc:  # pylint: disable=broad-exception-caught
          errors.append(exc)

      threads = [
          threading.Thread(target=_worker, args=(i,)) for i in range(8)
      ]
      for t in threads:
        t.start()
      for t in threads:
        t.join(timeout=5.0)

    self.assertEmpty(errors)
    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(records, 8)
    self.assertCountEqual(
        [r.attributes["tunix.idx"] for r in records], list(range(8))
    )

  def test_span_emits_paired_start_and_done_on_success_and_error(self):
    ctx = lineage.LineageContext(
        tracking_id="traj_span",
        task_name="coding",
        parent_tracking_ids=["p_span"],
    )
    events = otel_events.OtelEventLogger(
        "tunix.test",
        logger_provider=self.provider,
        default_attributes={"worker_id": "w0"},
    )
    base_attrs = {"turn": 2}
    done_attrs: dict[str, object] = {}
    with mock.patch.object(
        otel_events.time, "perf_counter", side_effect=[10.0, 10.1234567]
    ):
      with events.span(
          "worker.rollout.episode",
          "env_step",
          lineage_ctx=ctx,
          attributes=base_attrs,
          done_attributes=done_attrs,
      ):
        # Mutating caller's input dict must not leak into `_done`; populating
        # `done_attrs` inside the block attaches extra fields on `_done`.
        base_attrs["turn"] = 99
        done_attrs["extra"] = "kept"

    self.assertEmpty(ctx.events)
    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(records, 2)
    start_rec, done_rec = records
    self.assertEqual(
        start_rec.event_name,
        "tunix.event.worker.rollout.episode.env_step_start",
    )
    self.assertEqual(
        done_rec.event_name, "tunix.event.worker.rollout.episode.env_step_done"
    )
    for rec in (start_rec, done_rec):
      self.assertEqual(rec.attributes["tunix.tracking_id"], "traj_span")
      self.assertEqual(rec.attributes["tunix.parent_tracking_ids"], ("p_span",))
      self.assertEqual(rec.attributes["tunix.task_name"], "coding")
    self.assertEqual(start_rec.attributes["tunix.worker_id"], "w0")
    self.assertEqual(start_rec.attributes["tunix.turn"], 2)
    self.assertNotIn("tunix.ok", start_rec.attributes)
    self.assertEqual(done_rec.attributes["tunix.turn"], 2)
    self.assertEqual(done_rec.attributes["tunix.extra"], "kept")
    self.assertEqual(done_rec.attributes["tunix.duration_s"], 0.123457)
    self.assertTrue(done_rec.attributes["tunix.ok"])

    # Exception path sets ok=False, ignores done_attributes, and re-raises.
    self.exporter.clear()
    err_done: dict[str, object] = {}
    with mock.patch.object(
        otel_events.time, "perf_counter", side_effect=[20.0, 20.5]
    ):
      with self.assertRaisesRegex(RuntimeError, "step boom"):
        with events.span(
            "worker.rollout.episode",
            "env_step",
            lineage_ctx=ctx,
            done_attributes=err_done,
        ):
          err_done["ok"] = True
          err_done["duration_s"] = 0.0
          err_done["state"] = "committed"
          raise RuntimeError("step boom")
    err_records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(err_records, 2)
    self.assertFalse(err_records[1].attributes["tunix.ok"])
    self.assertEqual(err_records[1].attributes["tunix.duration_s"], 0.5)
    self.assertNotIn("tunix.state", err_records[1].attributes)

    # Explicit identity fields forward to both records, and caller
    # done_attributes can explicitly override ok=False on normal return.
    self.exporter.clear()
    override_done: dict[str, object] = {}
    with events.span(
        "weight_sync",
        "round",
        tracking_id="ws:1",
        parent_tracking_ids=("weight_sync",),
        task_name="sync_task",
        done_attributes=override_done,
    ):
      override_done["ok"] = False
      override_done["state"] = "aborted"
    ov_records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(ov_records, 2)
    ov_start, ov_done = ov_records
    for rec in (ov_start, ov_done):
      self.assertEqual(rec.attributes["tunix.tracking_id"], "ws:1")
      self.assertEqual(
          rec.attributes["tunix.parent_tracking_ids"], ("weight_sync",)
      )
      self.assertEqual(rec.attributes["tunix.task_name"], "sync_task")
    self.assertFalse(ov_done.attributes["tunix.ok"])
    self.assertEqual(ov_done.attributes["tunix.state"], "aborted")

  def test_span_noop_when_disabled_and_validates_parent_ids(self):
    disabled = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=otel_logs.NoOpLoggerProvider()
    )
    with self.assertRaisesRegex(TypeError, "parent_tracking_ids"):
      with disabled.span("worker.test", "op", parent_tracking_ids="bad"):
        pass
    ran = False
    with mock.patch.object(
        otel_events.time, "perf_counter", side_effect=AssertionError("called")
    ):
      with disabled.span("worker.test", "op"):
        ran = True
    self.assertTrue(ran)


if __name__ == "__main__":
  absltest.main()
