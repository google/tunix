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
      unavailable_events = otel_events.OtelEventLogger("tunix.test")
      self.assertFalse(unavailable_events.enabled)
      unavailable_events.emit("worker.test", "ping")

  def test_noop_when_logger_lacks_enabled_method(self):
    # Pre-1.45 `opentelemetry-api` loggers (such as `ProxyLogger` in 1.44.0)
    # do not define `Logger.enabled()`. Both the global provider path and
    # explicit providers must treat such loggers as disabled rather than
    # raising `AttributeError` or `TypeError`.
    emitted: list[object] = []

    class _LegacyLogger:

      def emit(self, record):
        emitted.append(record)

    class _LegacyProvider:

      def get_logger(self, scope: str):
        del scope
        return _LegacyLogger()

    with mock.patch.object(
        otel_logs, "get_logger_provider", return_value=_LegacyProvider()
    ):
      global_events = otel_events.OtelEventLogger("tunix.test")
      self.assertFalse(global_events.enabled)
      global_events.emit("worker.test", "ping")

    explicit_events = otel_events.OtelEventLogger(
        "tunix.test", logger_provider=_LegacyProvider()  # type: ignore[arg-type]
    )
    self.assertFalse(explicit_events.enabled)
    explicit_events.emit("worker.test", "ping")

    class _NonCallableEnabledLogger:
      enabled = True

      def emit(self, record):
        emitted.append(record)

    class _NonCallableEnabledProvider:

      def get_logger(self, scope: str):
        del scope
        return _NonCallableEnabledLogger()

    non_callable_events = otel_events.OtelEventLogger(
        "tunix.test",
        logger_provider=_NonCallableEnabledProvider(),  # type: ignore[arg-type]
    )
    self.assertFalse(non_callable_events.enabled)
    non_callable_events.emit("worker.test", "ping")

    none_logger_events = otel_events.OtelEventLogger(
        "tunix.test",
        logger_provider=mock.Mock(get_logger=mock.Mock(return_value=None)),
    )
    self.assertFalse(none_logger_events.enabled)
    none_logger_events.emit("worker.test", "ping")
    self.assertEmpty(emitted)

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


if __name__ == "__main__":
  absltest.main()
