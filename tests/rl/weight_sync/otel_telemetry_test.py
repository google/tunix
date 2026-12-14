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

"""Unit tests for zero-JAX `WeightSyncTelemetry`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
import dataclasses
import enum
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl.common import otel_registry
from tunix.rl.weight_sync import otel_telemetry
from tunix.tests.rl import otel_testing


class _FakeRoundState(enum.Enum):
  PREPARING = "preparing"
  COMMITTED = "committed"
  ABORTED = "aborted"
  FAILED_NEEDS_RESTART = "failed_needs_restart"
  UNKNOWN_TRANSFER_STATE = "unknown_transfer_state"


@dataclasses.dataclass
class _FakeRoundContext:
  req_id: str = "wsync-v3-r2"
  policy_version: int = 3
  round_index: int = 2
  state: _FakeRoundState = _FakeRoundState.PREPARING


class _BrokenStateContext:
  """RoundContext whose `.state` raises to exercise `finally:` fail-open."""

  req_id = "wsync-v3-r2"
  policy_version = 3
  round_index = 2

  @property
  def state(self) -> _FakeRoundState:
    raise RuntimeError("state unavailable")


def _patch_round_done_emit_failure(
    telemetry: otel_telemetry.WeightSyncTelemetry,
) -> contextlib.AbstractContextManager[Any]:
  real_emit = telemetry._events.emit  # pylint: disable=protected-access

  def _fail_on_round_done(
      component: str, operation: str, **kwargs: Any
  ) -> None:
    if operation == "round_done":
      raise RuntimeError("emit broken")
    real_emit(component, operation, **kwargs)

  return mock.patch.object(
      telemetry._events, "emit", side_effect=_fail_on_round_done  # pylint: disable=protected-access
  )


class _SteppingClock:
  """Deterministic monotonic clock returning successive ticks."""

  def __init__(self, ticks: tuple[float, ...]):
    self._ticks = ticks
    self._idx = 0

  def __call__(self) -> float:
    val = self._ticks[min(self._idx, len(self._ticks) - 1)]
    self._idx += 1
    return val


class WeightSyncTelemetryTest(parameterized.TestCase):

  def _make_providers(
      self,
  ) -> tuple[
      sdk_metrics_export.InMemoryMetricReader,
      sdk_metrics.MeterProvider,
      sdk_logs_export.InMemoryLogRecordExporter,
      sdk_logs.LoggerProvider,
  ]:
    reader = sdk_metrics_export.InMemoryMetricReader()
    meter_provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(meter_provider.shutdown)
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    logger_provider = sdk_logs.LoggerProvider()
    logger_provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(logger_provider.shutdown)
    return reader, meter_provider, exporter, logger_provider

  def _records(
      self, exporter: sdk_logs_export.InMemoryLogRecordExporter
  ) -> list[dict[str, Any]]:
    return [
        dict(r.log_record.attributes or {})
        for r in exporter.get_finished_logs()
    ]

  def test_constructor_validates_mode_and_auto_h2d_fail_early(self):
    with self.assertRaises(ValueError):
      otel_telemetry.WeightSyncTelemetry(mode="invalid_mode", auto_h2d=True)
    with self.assertRaises(TypeError):
      otel_telemetry.WeightSyncTelemetry(
          mode="raiden", auto_h2d=1  # type: ignore[arg-type]
      )

  @parameterized.named_parameters(
      dict(testcase_name="auto_h2d_true", auto_h2d=True),
      dict(testcase_name="auto_h2d_false", auto_h2d=False),
  )
  def test_track_round_normal_committed_exit_emits_start_and_done(
      self, auto_h2d: bool
  ):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=auto_h2d,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((10.0, 11.25)),
    )
    ctx = _FakeRoundContext()
    with telemetry.track_round(
        ctx, num_sources=2, num_destinations=4
    ) as round_done:
      ctx.state = _FakeRoundState.COMMITTED
      telemetry.record_round_breakdown(
          round_mode="delta",
          subphases_sec={"d2h": 0.15, "delta_apply": 0.02},
          reported_replicas=3,
          total_replicas=4,
          round_done=round_done,
      )

    records = self._records(exporter)
    self.assertLen(records, 2)
    start_attrs, done_attrs = records
    self.assertEqual(
        start_attrs["event.name"], "tunix.event.weight_sync.round_start"
    )
    self.assertEqual(
        start_attrs["tunix.tracking_id"], "weight_sync:wsync-v3-r2"
    )
    self.assertEqual(start_attrs["tunix.parent_tracking_ids"], ("weight_sync",))
    self.assertEqual(start_attrs["tunix.req_id"], "wsync-v3-r2")
    self.assertEqual(start_attrs["tunix.policy_version"], 3)
    self.assertEqual(start_attrs["tunix.round_index"], 2)
    self.assertEqual(start_attrs["tunix.auto_h2d"], auto_h2d)
    self.assertEqual(start_attrs["tunix.num_sources"], 2)
    self.assertEqual(start_attrs["tunix.num_destinations"], 4)

    self.assertEqual(
        done_attrs["event.name"], "tunix.event.weight_sync.round_done"
    )
    self.assertEqual(done_attrs["tunix.tracking_id"], "weight_sync:wsync-v3-r2")
    self.assertEqual(done_attrs["tunix.parent_tracking_ids"], ("weight_sync",))
    self.assertAlmostEqual(done_attrs["tunix.duration_s"], 1.25)
    self.assertEqual(done_attrs["tunix.state"], "committed")
    self.assertTrue(done_attrs["tunix.ok"])
    self.assertEqual(done_attrs["tunix.round_mode"], "delta")
    self.assertEqual(done_attrs["tunix.reported_replicas"], 3)
    self.assertEqual(done_attrs["tunix.total_replicas"], 4)
    self.assertAlmostEqual(done_attrs["tunix.d2h_s"], 0.15)
    self.assertAlmostEqual(done_attrs["tunix.delta_apply_s"], 0.02)

  def test_track_round_normal_exit_uncommitted_state_marks_ok_false(self):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((1.0, 1.5)),
    )
    ctx = _FakeRoundContext(state=_FakeRoundState.ABORTED)
    with telemetry.track_round(ctx, num_sources=1, num_destinations=1):
      pass

    records = self._records(exporter)
    self.assertLen(records, 2)
    self.assertEqual(records[1]["tunix.state"], "aborted")
    self.assertFalse(records[1]["tunix.ok"])
    self.assertAlmostEqual(records[1]["tunix.duration_s"], 0.5)

  @parameterized.named_parameters(
      dict(
          testcase_name="aborted_runtime_error",
          final_state=_FakeRoundState.ABORTED,
      ),
      dict(
          testcase_name="unknown_transfer_state",
          final_state=_FakeRoundState.UNKNOWN_TRANSFER_STATE,
      ),
  )
  def test_track_round_exception_emits_round_done_with_state_and_ok_false(
      self, final_state: _FakeRoundState
  ):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((5.0, 5.75)),
    )
    ctx = _FakeRoundContext()
    with self.assertRaisesRegex(RuntimeError, "round failed"):
      with telemetry.track_round(
          ctx, num_sources=1, num_destinations=2
      ) as round_done:
        telemetry.record_round_breakdown(
            round_mode="delta",
            subphases_sec={"d2h": 0.12},
            reported_replicas=1,
            total_replicas=2,
            round_done=round_done,
        )
        ctx.state = final_state
        raise RuntimeError("round failed")

    records = self._records(exporter)
    self.assertLen(records, 2)
    self.assertEqual(records[0]["tunix.operation"], "round_start")
    self.assertEqual(records[1]["tunix.operation"], "round_done")
    self.assertEqual(records[1]["tunix.state"], final_state.value)
    self.assertFalse(records[1]["tunix.ok"])
    self.assertAlmostEqual(records[1]["tunix.duration_s"], 0.75)
    self.assertEqual(records[1]["tunix.round_mode"], "delta")
    self.assertAlmostEqual(records[1]["tunix.d2h_s"], 0.12)

  def test_track_round_cancelled_error_emits_round_done_and_propagates(self):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=False,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((20.0, 20.4)),
    )
    ctx = _FakeRoundContext()

    async def _run() -> None:
      with telemetry.track_round(
          ctx, num_sources=1, num_destinations=1
      ) as round_done:
        telemetry.record_round_breakdown(
            round_mode="full",
            subphases_sec={"d2h": 0.08},
            reported_replicas=1,
            total_replicas=1,
            round_done=round_done,
        )
        try:
          raise asyncio.CancelledError()
        except asyncio.CancelledError:
          ctx.state = _FakeRoundState.FAILED_NEEDS_RESTART
          raise

    with self.assertRaises(asyncio.CancelledError):
      asyncio.run(_run())

    records = self._records(exporter)
    self.assertLen(records, 2)
    self.assertEqual(records[0]["tunix.operation"], "round_start")
    self.assertEqual(records[1]["tunix.operation"], "round_done")
    self.assertEqual(records[1]["tunix.state"], "failed_needs_restart")
    self.assertFalse(records[1]["tunix.ok"])
    self.assertAlmostEqual(records[1]["tunix.duration_s"], 0.4)
    self.assertEqual(records[1]["tunix.round_mode"], "full")
    self.assertAlmostEqual(records[1]["tunix.d2h_s"], 0.08)

  @parameterized.named_parameters(
      dict(
          testcase_name="emit_failure_during_value_error",
          make_ctx=lambda: _FakeRoundContext(state=_FakeRoundState.ABORTED),
          patch_telemetry=_patch_round_done_emit_failure,
          primary_exc_cls=ValueError,
      ),
      dict(
          testcase_name="emit_failure_during_cancelled_error",
          make_ctx=lambda: _FakeRoundContext(state=_FakeRoundState.ABORTED),
          patch_telemetry=_patch_round_done_emit_failure,
          primary_exc_cls=asyncio.CancelledError,
      ),
      dict(
          testcase_name="ctx_state_failure_during_value_error",
          make_ctx=_BrokenStateContext,
          patch_telemetry=lambda _: contextlib.nullcontext(),
          primary_exc_cls=ValueError,
      ),
      dict(
          testcase_name="ctx_state_failure_during_cancelled_error",
          make_ctx=_BrokenStateContext,
          patch_telemetry=lambda _: contextlib.nullcontext(),
          primary_exc_cls=asyncio.CancelledError,
      ),
  )
  def test_track_round_exit_failure_never_masks_primary_exception(
      self,
      make_ctx: Callable[[], otel_telemetry.RoundContext],
      patch_telemetry: Callable[
          [otel_telemetry.WeightSyncTelemetry],
          contextlib.AbstractContextManager[Any],
      ],
      primary_exc_cls: type[BaseException],
  ):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((1.0, 1.5)),
    )
    ctx = make_ctx()
    with patch_telemetry(telemetry), self.assertLogs(level="WARNING") as logs:
      with self.assertRaises(primary_exc_cls) as cm:
        with telemetry.track_round(ctx, num_sources=1, num_destinations=1):
          raise primary_exc_cls("primary failure")
    self.assertEqual(str(cm.exception), "primary failure")
    self.assertTrue(
        any(
            "Failed to emit weight-sync OTel round_done event" in m
            for m in logs.output
        )
    )
    self.assertEqual(
        [r["tunix.operation"] for r in self._records(exporter)],
        ["round_start"],
    )

  def test_track_round_emit_failure_on_normal_exit_logs_and_completes(self):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((1.0, 1.5)),
    )
    ctx = _FakeRoundContext()
    with (
        _patch_round_done_emit_failure(telemetry),
        self.assertLogs(level="WARNING") as logs,
    ):
      with telemetry.track_round(ctx, num_sources=1, num_destinations=1):
        ctx.state = _FakeRoundState.COMMITTED
    self.assertTrue(
        any(
            "Failed to emit weight-sync OTel round_done event" in m
            for m in logs.output
        )
    )
    self.assertEqual(
        [r["tunix.operation"] for r in self._records(exporter)],
        ["round_start"],
    )

  def test_track_round_disabled_events_skips_emit_and_clock(self):
    clock = mock.MagicMock(return_value=1.0)
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        clock=clock,
    )
    ctx = _FakeRoundContext()
    with (
        mock.patch.object(telemetry._events, "emit") as mock_emit,  # pylint: disable=protected-access
        mock.patch.object(telemetry._events, "span") as mock_span,  # pylint: disable=protected-access
    ):
      with telemetry.track_round(
          ctx, num_sources=1, num_destinations=1
      ) as round_done:
        self.assertEqual(round_done, {})
    mock_emit.assert_not_called()
    mock_span.assert_not_called()
    clock.assert_not_called()

  def test_track_transfer_records_both_phase_metric_and_event_span(self):
    reader, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=False,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((1.0, 1.3)),
    )
    ctx = _FakeRoundContext()
    with telemetry.track_transfer(ctx) as transfer_done:
      transfer_done["ok"] = True

    collected = otel_testing.collect_metrics(reader)
    phase_points = collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name]
    self.assertLen(phase_points, 1)
    val, cnt, attrs = phase_points[0]
    self.assertAlmostEqual(val, 0.3)
    self.assertEqual(cnt, 1)
    self.assertEqual(
        attrs, {"mode": "raiden", "auto_h2d": "false", "phase": "transfer"}
    )

    records = self._records(exporter)
    self.assertEqual(
        [r["tunix.operation"] for r in records],
        ["transfer_start", "transfer_done"],
    )
    self.assertEqual(records[1]["tunix.tracking_id"], "weight_sync:wsync-v3-r2")
    self.assertEqual(records[1]["tunix.parent_tracking_ids"], ("weight_sync",))
    self.assertTrue(records[1]["tunix.ok"])

  def test_track_transfer_soft_failure_and_exception_emit_ok_false(self):
    reader, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="basic",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        clock=_SteppingClock((0.0, 0.2, 1.0, 1.4)),
    )
    ctx = _FakeRoundContext()
    with telemetry.track_transfer(ctx) as transfer_done:
      transfer_done["ok"] = False

    with self.assertRaises(TimeoutError):
      with telemetry.track_transfer(ctx):
        raise TimeoutError("transfer deadline")

    collected = otel_testing.collect_metrics(reader)
    phase_points = collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name]
    self.assertEqual(phase_points[0][1], 2)
    self.assertAlmostEqual(phase_points[0][0], 0.6)

    done_records = [
        r
        for r in self._records(exporter)
        if r["tunix.operation"] == "transfer_done"
    ]
    self.assertLen(done_records, 2)
    self.assertFalse(done_records[0]["tunix.ok"])
    self.assertFalse(done_records[1]["tunix.ok"])

  def test_track_transfer_with_disabled_events_still_records_phase_metric(self):
    reader, meter_provider, _, _ = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        clock=_SteppingClock((2.0, 2.5)),
    )
    ctx = _FakeRoundContext()
    with mock.patch.object(telemetry._events, "span") as mock_span:  # pylint: disable=protected-access
      with telemetry.track_transfer(ctx) as transfer_done:
        transfer_done["ok"] = True
    mock_span.assert_not_called()
    collected = otel_testing.collect_metrics(reader)
    phase_points = collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name]
    self.assertLen(phase_points, 1)
    self.assertAlmostEqual(phase_points[0][0], 0.5)

  def test_track_worker_phase_soft_failure_and_cancellation_emit_ok_false(self):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    with telemetry.track_worker_phase(
        "pre_weight_sync",
        req_id="wsync-v1-r0",
        policy_version=1,
        round_index=0,
        worker_id="w0",
        worker_role="rollout",
    ) as phase_done:
      phase_done["ok"] = False

    with self.assertRaises(asyncio.CancelledError):
      with telemetry.track_worker_phase(
          "weight_sync",
          req_id="wsync-v1-r0",
          policy_version=1,
          round_index=0,
          worker_id="w0",
          worker_role="rollout",
      ):
        raise asyncio.CancelledError()

    dones = [
        r
        for r in self._records(exporter)
        if r["tunix.operation"].endswith("_done")
    ]
    self.assertEqual(
        [r["tunix.operation"] for r in dones], ["pre_done", "install_done"]
    )
    self.assertFalse(dones[0]["tunix.ok"])
    self.assertFalse(dones[1]["tunix.ok"])

  @parameterized.named_parameters(
      dict(testcase_name="rpc_pre", method="pre_weight_sync", expected="pre"),
      dict(
          testcase_name="rpc_install",
          method="weight_sync",
          expected="install",
      ),
      dict(
          testcase_name="rpc_post",
          method="post_weight_sync",
          expected="post",
      ),
      dict(
          testcase_name="rpc_abort",
          method="abort_weight_sync",
          expected="abort",
      ),
      dict(
          testcase_name="rpc_prepare",
          method="prepare_weight_sync",
          expected="prepare",
      ),
      dict(
          testcase_name="rpc_release",
          method="release_weight_sync",
          expected="release",
      ),
  )
  def test_track_worker_phase_maps_event_name_and_worker_track(
      self, method: str, expected: str
  ):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    with telemetry.track_worker_phase(
        method,
        req_id="wsync-v1-r0",
        policy_version=1,
        round_index=0,
        worker_id="w0",
        worker_role="rollout",
    ) as phase_done:
      phase_done["ok"] = True

    records = self._records(exporter)
    self.assertEqual(
        [r["tunix.operation"] for r in records],
        [f"{expected}_start", f"{expected}_done"],
    )
    self.assertEqual(records[0]["tunix.tracking_id"], "rollout:w0")
    self.assertEqual(
        records[0]["tunix.parent_tracking_ids"], ("weight_sync:wsync-v1-r0",)
    )
    self.assertEqual(records[0]["tunix.worker_id"], "w0")
    self.assertEqual(records[0]["tunix.worker_role"], "rollout")
    self.assertTrue(records[1]["tunix.ok"])

  def test_track_worker_phase_without_role_or_worker_id_matches_head_tracks(
      self,
  ):
    _, meter_provider, exporter, logger_provider = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden",
        auto_h2d=True,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    with telemetry.track_worker_phase(
        "prepare_weight_sync",
        req_id="wsync-v1-r0",
        policy_version=1,
        round_index=0,
        worker_id="trainer-0",
    ):
      pass
    with telemetry.track_worker_phase(
        "pre_weight_sync",
        req_id="wsync-v1-r0",
        policy_version=1,
        round_index=0,
        worker_id="",
        worker_role="rollout",
    ):
      pass

    records = self._records(exporter)
    self.assertLen(records, 4)
    self.assertEqual(records[0]["tunix.tracking_id"], "trainer-0")
    self.assertNotIn("tunix.worker_role", records[0])
    # Empty worker_id stays fail-open on the round track (matching HEAD).
    self.assertEqual(records[2]["tunix.tracking_id"], "weight_sync:wsync-v1-r0")
    self.assertEqual(records[2]["tunix.parent_tracking_ids"], ("weight_sync",))

  def test_track_worker_phase_rejects_unknown_method_even_when_disabled(self):
    telemetry = otel_telemetry.WeightSyncTelemetry(mode="raiden", auto_h2d=True)
    with self.assertRaises(KeyError):
      with telemetry.track_worker_phase(
          "bogus_rpc",
          req_id="r",
          policy_version=1,
          round_index=0,
          worker_id="w0",
      ):
        pass

  def test_record_bytes_delegates_and_validates(self):
    reader, meter_provider, _, _ = self._make_providers()
    active = otel_telemetry.WeightSyncTelemetry(
        mode="raiden", auto_h2d=True, meter_provider=meter_provider
    )
    active.record_bytes(0)
    active.record_bytes(256)
    collected = otel_testing.collect_metrics(reader)
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [(256, None, {"mode": "raiden", "auto_h2d": "true"})],
    )
    with self.assertRaises(TypeError):
      active.record_bytes(True)
    with self.assertRaises(ValueError):
      active.record_bytes(-1)

  def test_record_round_breakdown_validates_before_mutating_round_done(self):
    reader, meter_provider, _, _ = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="raiden", auto_h2d=True, meter_provider=meter_provider
    )
    round_done: dict[str, Any] = {}
    with self.assertRaises(ValueError):
      telemetry.record_round_breakdown(
          round_mode="invalid",  # type: ignore[arg-type]
          subphases_sec={"d2h": 0.1},
          reported_replicas=1,
          total_replicas=1,
          round_done=round_done,
      )
    self.assertEqual(round_done, {})

    telemetry.record_round_breakdown(
        round_mode="full",
        subphases_sec={"d2h": 0.25, "h2d_active": 0.5},
        reported_replicas=2,
        total_replicas=2,
        round_done=round_done,
    )
    self.assertEqual(
        round_done,
        {
            "round_mode": "full",
            "reported_replicas": 2,
            "total_replicas": 2,
            "d2h_s": 0.25,
            "h2d_active_s": 0.5,
        },
    )
    collected = otel_testing.collect_metrics(reader)
    by_subphase = {
        attrs["subphase"]: val
        for val, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC.name
        ]
    }
    self.assertAlmostEqual(by_subphase["d2h"], 0.25)
    self.assertAlmostEqual(by_subphase["h2d_active"], 0.5)

  def test_track_phase_records_duration_and_rejects_invalid_phase(self):
    reader, meter_provider, _, _ = self._make_providers()
    telemetry = otel_telemetry.WeightSyncTelemetry(
        mode="fs",
        auto_h2d=True,
        meter_provider=meter_provider,
        clock=_SteppingClock((3.0, 3.2)),
    )
    with telemetry.track_phase("register"):
      pass
    collected = otel_testing.collect_metrics(reader)
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name],
        [(
            mock.ANY,
            1,
            {"mode": "fs", "auto_h2d": "true", "phase": "register"},
        )],
    )
    self.assertAlmostEqual(
        collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name][0][0], 0.2
    )
    with self.assertRaises(ValueError):
      with telemetry.track_phase("not_a_phase"):  # type: ignore[arg-type]
        pass


if __name__ == "__main__":
  absltest.main()
