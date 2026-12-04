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

    with mock.patch.object(otel_events, "otel_logs", None):
      unavailable_events = otel_events.OtelEventLogger("tunix.test")
      self.assertFalse(unavailable_events.enabled)
      unavailable_events.emit("worker.test", "ping")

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
