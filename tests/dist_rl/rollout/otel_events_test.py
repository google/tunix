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

"""Unit tests for rollout OpenTelemetry structured event logging."""

from absl.testing import absltest
from opentelemetry import _logs as otel_logs
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.dist_rl.common import lineage
from tunix.dist_rl.rollout import otel_events


class RolloutEventLoggerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.provider = sdk_logs.LoggerProvider()
    self.provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.exporter)
    )
    self.addCleanup(self.provider.shutdown)

  def test_record_episode_event_emits_and_tags_worker_id(self):
    traj_ctx = lineage.LineageContext(
        tracking_id="traj_p0_0", parent_tracking_ids=["p0"]
    )
    events = otel_events.RolloutEventLogger(
        "rollout_0", logger_provider=self.provider
    )
    events.record_episode_event(None, "start", {"policy_version": 2})
    events.record_episode_event(traj_ctx, "start", {"policy_version": 2})
    events.record_episode_event(
        traj_ctx, "sample_done", {"turn": 0, "ok": False}
    )

    self.assertEmpty(traj_ctx.events)
    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [r.event_name for r in records],
        [
            "tunix.event.worker.rollout.episode.start",
            "tunix.event.worker.rollout.episode.sample_done",
        ],
    )
    for rec in records:
      attrs = rec.attributes
      self.assertIsNotNone(attrs)
      assert attrs is not None
      self.assertEqual(attrs["tunix.tracking_id"], "traj_p0_0")
      self.assertEqual(attrs["tunix.parent_tracking_ids"], ("p0",))
      self.assertEqual(attrs["tunix.worker_id"], "rollout_0")
    first_attrs = records[0].attributes
    second_attrs = records[1].attributes
    assert first_attrs is not None and second_attrs is not None
    self.assertEqual(first_attrs["tunix.policy_version"], 2)
    self.assertFalse(second_attrs["tunix.ok"])

    # Empty worker_id omits `tunix.worker_id`.
    anonymous_events = otel_events.RolloutEventLogger(
        logger_provider=self.provider
    )
    anonymous_events.record_episode_event(traj_ctx, "start")
    anon_attrs = self.exporter.get_finished_logs()[-1].log_record.attributes
    assert anon_attrs is not None
    self.assertNotIn("tunix.worker_id", anon_attrs)

  def test_failing_processor_does_not_raise(self):
    class _FailingProcessor(sdk_logs.LogRecordProcessor):

      def __init__(self):
        self.calls = 0

      def on_emit(self, log_record):
        del log_record
        self.calls += 1
        raise RuntimeError("processor boom")

      def shutdown(self, timeout_millis=30000):
        del timeout_millis

      def force_flush(self, timeout_millis=30000):
        del timeout_millis
        return True

    processor = _FailingProcessor()
    failing_provider = sdk_logs.LoggerProvider()
    failing_provider.add_log_record_processor(processor)
    self.addCleanup(failing_provider.shutdown)
    events = otel_events.RolloutEventLogger(
        "rollout_0", logger_provider=failing_provider
    )
    traj_ctx = lineage.LineageContext(tracking_id="traj_fail")
    events.record_episode_event(traj_ctx, "start", {"policy_version": 1})
    self.assertEqual(processor.calls, 1)

  def test_disabled_logger_is_noop(self):
    traj_ctx = lineage.LineageContext(tracking_id="traj_0")
    for logger in (
        otel_events.RolloutEventLogger("rollout_0"),
        otel_events.RolloutEventLogger(
            "rollout_0", logger_provider=otel_logs.NoOpLoggerProvider()
        ),
    ):
      self.assertFalse(logger.enabled)
      logger.record_episode_event(traj_ctx, "sample_start", {"turn": 0})
    self.assertEmpty(self.exporter.get_finished_logs())


if __name__ == "__main__":
  absltest.main()
