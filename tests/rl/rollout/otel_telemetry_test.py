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

"""Unit tests for `RolloutEpisodeTracer` in `rl/rollout/otel_telemetry.py`."""

import asyncio
from typing import Any
from unittest import mock

from absl.testing import absltest
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.rollout import otel_telemetry
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import sampler_turn


def _attrs(record: Any) -> dict[str, Any]:
  """Returns the emitted LogRecord attributes as a non-None dict."""
  return dict(record.attributes or {})


def _make_turn_result(
    *,
    token_ids: list[int] | None = None,
    policy_version: int = 3,
    elapsed_s: float = 0.125,
    error: datatypes.ErrorInfo | None = None,
) -> sampler_turn.SamplerTurnResult:
  tokens = [10, 11, 12] if token_ids is None else token_ids
  return sampler_turn.SamplerTurnResult(
      response=sampler_lib.SamplingResponse(
          request_id="traj_1:t0:a0",
          text="ok" if error is None else "",
          token_ids=np.array(tokens, dtype=np.int32),
          prompt_token_ids=np.array([1, 2], dtype=np.int32),
          finish_reason="stop" if error is None else "error",
          error=error,
      ),
      policy_version=policy_version,
      elapsed_s=elapsed_s,
      request_id="traj_1:t0:a0",
  )


class RolloutEpisodeTracerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.provider = sdk_logs.LoggerProvider()
    self.provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.exporter)
    )
    self.addCleanup(self.provider.shutdown)
    self.tracer = otel_telemetry.RolloutEpisodeTracer(
        worker_id="rollout_0", logger_provider=self.provider
    )
    self.ctx = lineage.LineageContext(
        tracking_id="traj_42_g0",
        task_name="math",
        parent_tracking_ids=["prompt_42"],
    )

  def test_emit_episode_start_emits_when_enabled_with_lineage(self):
    req = datatypes.RolloutRequest(
        prompt="hi",
        prompt_id="42",
        target_policy_version=5,
        metadata={"lineage": self.ctx},
    )
    self.tracer.emit_episode_start(req)

    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(records, 1)
    rec = records[0]
    rec_attrs = _attrs(rec)
    self.assertEqual(
        rec.event_name, "tunix.event.worker.rollout.episode.start"
    )
    self.assertEqual(rec_attrs["tunix.worker_id"], "rollout_0")
    self.assertEqual(rec_attrs["tunix.tracking_id"], "traj_42_g0")
    self.assertEqual(rec_attrs["tunix.task_name"], "math")
    self.assertEqual(rec_attrs["tunix.policy_version"], 5)
    self.assertEmpty(self.ctx.events)

  def test_omitted_worker_id_omits_worker_id_attribute(self):
    tracer = otel_telemetry.RolloutEpisodeTracer(logger_provider=self.provider)
    req = datatypes.RolloutRequest(
        prompt="hi",
        prompt_id="42",
        target_policy_version=2,
        metadata={"lineage": self.ctx},
    )
    tracer.emit_episode_start(req)

    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertLen(records, 1)
    rec_attrs = _attrs(records[0])
    self.assertNotIn("tunix.worker_id", rec_attrs)
    self.assertEqual(rec_attrs["tunix.policy_version"], 2)

  def test_emit_episode_start_skips_when_disabled_or_no_lineage(self):
    disabled = otel_telemetry.RolloutEpisodeTracer()
    disabled.emit_episode_start(
        datatypes.RolloutRequest(
            prompt="hi",
            prompt_id="42",
            metadata={"lineage": self.ctx},
        )
    )
    self.tracer.emit_episode_start(
        datatypes.RolloutRequest(prompt="hi", prompt_id="42")
    )
    self.assertEmpty(self.exporter.get_finished_logs())

  def test_make_env_op_span_emits_start_and_done_or_returns_none(self):
    self.assertIsNone(self.tracer.make_env_op_span(None))
    self.assertIsNone(
        otel_telemetry.RolloutEpisodeTracer().make_env_op_span(self.ctx)
    )

    span_fn = self.tracer.make_env_op_span(self.ctx)
    self.assertIsNotNone(span_fn)
    assert span_fn is not None
    with span_fn("env_reset", None):
      pass
    with span_fn("env_step", 2):
      pass

    records = [r.log_record for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [_attrs(r)["tunix.operation"] for r in records],
        [
            "env_reset_start",
            "env_reset_done",
            "env_step_start",
            "env_step_done",
        ],
    )
    self.assertNotIn("tunix.turn", _attrs(records[0]))
    self.assertEqual(_attrs(records[2])["tunix.turn"], 2)
    self.assertEqual(_attrs(records[3])["tunix.turn"], 2)
    self.assertTrue(_attrs(records[3])["tunix.ok"])

  def test_track_turn_emits_start_and_done_for_success_and_error_response(self):
    with self.tracer.track_turn(self.ctx, turn_idx=0) as span:
      span.on_start(3)
      span.set_result(_make_turn_result(token_ids=[1, 2, 3, 4], elapsed_s=0.25))

    with self.tracer.track_turn(self.ctx, turn_idx=1) as span:
      span.on_start(4)
      span.set_result(
          _make_turn_result(
              token_ids=[],
              policy_version=4,
              elapsed_s=0.1,
              error=datatypes.ErrorInfo(
                  error_type="EmptyOutput", message="empty"
              ),
          )
      )

    records = [_attrs(r.log_record) for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [r["tunix.operation"] for r in records],
        ["sample_start", "sample_done", "sample_start", "sample_done"],
    )
    self.assertEqual(records[0]["tunix.turn"], 0)
    self.assertEqual(records[0]["tunix.policy_version"], 3)
    self.assertEqual(records[1]["tunix.duration_s"], 0.25)
    self.assertEqual(records[1]["tunix.completion_tokens"], 4)
    self.assertTrue(records[1]["tunix.ok"])

    self.assertEqual(records[2]["tunix.turn"], 1)
    self.assertEqual(records[2]["tunix.policy_version"], 4)
    self.assertEqual(records[3]["tunix.duration_s"], 0.1)
    self.assertEqual(records[3]["tunix.completion_tokens"], 0)
    self.assertFalse(records[3]["tunix.ok"])

  def test_track_turn_exception_and_cancel_after_start_use_perf_counter(self):
    ticks = [100.0, 100.375]
    with mock.patch.object(otel_telemetry, "perf_counter_s", side_effect=ticks):
      with self.assertRaisesRegex(RuntimeError, "sampler boom"):
        with self.tracer.track_turn(self.ctx, turn_idx=2) as span:
          span.on_start(7)
          raise RuntimeError("sampler boom")

    async def _cancel_turn():
      ticks_cancel = [200.0, 200.5]
      with mock.patch.object(
          otel_telemetry, "perf_counter_s", side_effect=ticks_cancel
      ):
        with self.assertRaises(asyncio.CancelledError):
          with self.tracer.track_turn(self.ctx, turn_idx=3) as span:
            span.on_start(8)
            raise asyncio.CancelledError()

    asyncio.run(_cancel_turn())

    records = [_attrs(r.log_record) for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [r["tunix.operation"] for r in records],
        ["sample_start", "sample_done", "sample_start", "sample_done"],
    )
    for done_attrs, turn_idx, pv, dt in (
        (records[1], 2, 7, 0.375),
        (records[3], 3, 8, 0.5),
    ):
      self.assertEqual(done_attrs["tunix.turn"], turn_idx)
      self.assertEqual(done_attrs["tunix.policy_version"], pv)
      self.assertEqual(done_attrs["tunix.duration_s"], dt)
      self.assertFalse(done_attrs["tunix.ok"])
      self.assertNotIn("tunix.completion_tokens", done_attrs)

  def test_track_turn_exception_before_on_start_emits_nothing(self):
    with self.assertRaisesRegex(RuntimeError, "pre-start fail"):
      with self.tracer.track_turn(self.ctx, turn_idx=0):
        raise RuntimeError("pre-start fail")
    self.assertEmpty(self.exporter.get_finished_logs())

  def test_track_turn_disabled_or_no_lineage_reuses_noop_span(self):
    disabled = otel_telemetry.RolloutEpisodeTracer()
    seen: list[int] = []
    cb = seen.append
    for tracer, ctx in ((disabled, self.ctx), (self.tracer, None)):
      span = tracer.track_turn(ctx, turn_idx=0)
      self.assertIs(span, otel_telemetry._NOOP_TURN_SPAN)  # pylint: disable=protected-access
      with span:
        bound = span.bind(cb)
        self.assertIs(bound, cb)
        bound(9)
        span.on_start(9)
        span.set_result(_make_turn_result())
      self.assertIsNone(span._started_policy_version)  # pylint: disable=protected-access
      self.assertIsNone(span._result)  # pylint: disable=protected-access
    self.assertEqual(seen, [9, 9])
    self.assertEmpty(self.exporter.get_finished_logs())

  def test_turn_span_bind_runs_caller_callback_before_sample_start(self):
    order: list[str] = []

    def _caller_cb(pv: int) -> None:
      order.append(f"caller:{pv}")
      self.assertEmpty(self.exporter.get_finished_logs())

    with self.tracer.track_turn(self.ctx, turn_idx=0) as span:
      bound = span.bind(_caller_cb)
      bound(6)
      order.append(
          f"emitted:{len(self.exporter.get_finished_logs())}"
      )
      span.set_result(_make_turn_result(policy_version=6))

    self.assertEqual(order, ["caller:6", "emitted:1"])
    records = [_attrs(r.log_record) for r in self.exporter.get_finished_logs()]
    self.assertEqual(
        [r["tunix.operation"] for r in records],
        ["sample_start", "sample_done"],
    )
    self.assertEqual(records[0]["tunix.policy_version"], 6)
    self.assertEqual(records[1]["tunix.policy_version"], 6)

  def test_failing_processor_does_not_mask_caller_exceptions(self):
    class _FailingProcessor(sdk_logs.LogRecordProcessor):

      def on_emit(self, log_record):
        del log_record
        raise RuntimeError("processor boom")

      def shutdown(self, timeout_millis=30000):
        del timeout_millis

      def force_flush(self, timeout_millis=30000):
        del timeout_millis
        return True

    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(_FailingProcessor())
    self.addCleanup(provider.shutdown)
    tracer = otel_telemetry.RolloutEpisodeTracer(
        worker_id="rollout_fail", logger_provider=provider
    )

    span_fn = tracer.make_env_op_span(self.ctx)
    assert span_fn is not None
    with self.assertRaisesRegex(RuntimeError, "real env error"):
      with span_fn("env_step", 0):
        raise RuntimeError("real env error")

    with self.assertRaisesRegex(RuntimeError, "real sampler error"):
      with tracer.track_turn(self.ctx, turn_idx=0) as span:
        span.on_start(1)
        raise RuntimeError("real sampler error")


if __name__ == "__main__":
  absltest.main()
