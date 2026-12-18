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

"""Unit tests for OrchestratorTelemetry and OrchestratorStepScope."""

import asyncio
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from opentelemetry import _logs as otel_logs
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry
from tunix.rl.infra.orchestrator import otel_events
from tunix.rl.infra.orchestrator import otel_telemetry
from tunix.tests.rl import otel_testing


def _item(
    prompt_id: str,
    group_index: int,
    *,
    is_valid: bool = True,
    with_lineage: bool = True,
) -> datatypes.TrajectoryItem:
  traj_id = datatypes.format_traj_id(prompt_id, group_index)
  metadata: dict[str, Any] = {}
  if with_lineage:
    metadata["lineage"] = lineage.LineageContext(
        tracking_id=traj_id, parent_tracking_ids=[prompt_id]
    )
  return datatypes.TrajectoryItem(
      prompt_id=prompt_id,
      group_index=group_index,
      is_valid=is_valid,
      metadata=metadata,
  )


def _fake_extract_scalar(val: float | np.ndarray) -> float | None:
  if isinstance(val, np.ndarray):
    return float(np.mean(val)) if val.size > 0 else None
  if isinstance(val, (int, float)) and not isinstance(val, bool):
    return float(val)
  return None


class OrchestratorTelemetryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.log_exporter = sdk_logs_export.InMemoryLogRecordExporter()
    self.logger_provider = sdk_logs.LoggerProvider()
    self.logger_provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(self.log_exporter)
    )
    self.addCleanup(self.logger_provider.shutdown)

    self.metric_reader = sdk_metrics_export.InMemoryMetricReader()
    self.meter_provider = sdk_metrics.MeterProvider(
        metric_readers=[self.metric_reader]
    )
    self.addCleanup(self.meter_provider.shutdown)

  def _make_telemetry(
      self,
      *,
      mode: str = "train",
      step_ref: list[int] | None = None,
      depths: dict[otel_registry.OrchestratorQueue, int] | None = None,
      logger_provider: otel_logs.LoggerProvider | None = None,
      meter_provider: sdk_metrics.MeterProvider | None = None,
  ) -> otel_telemetry.OrchestratorTelemetry:
    step_box = step_ref if step_ref is not None else [0]
    queue_depths = (
        depths
        if depths is not None
        else {"raw_partial": 1, "raw_ready": 2, "scored": 3}
    )
    telemetry = otel_telemetry.OrchestratorTelemetry(
        mode=mode,
        step_fn=lambda: step_box[0],
        queue_depths_fn=lambda: queue_depths,
        meter_provider=meter_provider or self.meter_provider,
        logger_provider=(
            logger_provider
            if logger_provider is not None
            else self.logger_provider
        ),
    )
    self.addCleanup(telemetry.close)
    return telemetry

  def test_metrics_phase_duration_observables_and_close(self):
    step_box = [4]
    telemetry = self._make_telemetry(mode="eval", step_ref=step_box)
    telemetry.metrics.record_phase_time("critique", 1.25)
    telemetry.metrics.record_phase_time("packing", 0.5)

    # `begin_step_commit` records `step.duration` synchronously before commit.
    telemetry.begin_step_commit(
        step=4,
        step_time_sec=3.5,
        step_start_unix_s=100.0,
        step_end_unix_s=103.5,
    )

    _, collected = otel_testing.collect_metric_kinds_and_points(
        self.metric_reader
    )
    raw = otel_testing.collect_metrics(self.metric_reader)
    self.assertEqual(
        collected[otel_registry.ORCHESTRATOR_STEP_SPEC.name],
        [({otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "eval"}, 4.0)],
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            collected, otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC, "queue"
        ),
        {"raw_partial": 1.0, "raw_ready": 2.0, "scored": 3.0},
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            collected, otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC, "phase"
        ),
        {"critique": 1.25, "packing": 0.5},
    )
    step_dur = raw[otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name]
    self.assertLen(step_dur, 1)
    self.assertAlmostEqual(step_dur[0][0], 3.5)
    self.assertEqual(step_dur[0][1], 1)
    self.assertEqual(
        step_dur[0][2], {otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "eval"}
    )

    telemetry.close()
    _, after_close = otel_testing.collect_metric_kinds_and_points(
        self.metric_reader
    )
    self.assertNotIn(otel_registry.ORCHESTRATOR_STEP_SPEC.name, after_close)

  def test_lineage_metadata_enabled_and_disabled(self):
    enabled = self._make_telemetry()
    ctx = lineage.LineageContext(tracking_id="traj_1")
    self.assertEqual(
        enabled.lineage_metadata({"lineage": ctx}), {"lineage": ctx}
    )
    self.assertEqual(enabled.lineage_metadata({"other": 1}), {})
    self.assertEqual(enabled.lineage_metadata(None), {})

    disabled = self._make_telemetry(
        logger_provider=otel_logs.NoOpLoggerProvider()
    )
    self.assertEqual(disabled.lineage_metadata({"lineage": ctx}), {})

  def test_events_wiring_uses_mode_and_provider(self):
    telemetry = self._make_telemetry(mode="eval")
    telemetry.events.record_filtered_group(
        [_item("p_stale", 0)], policy_version=2
    )
    records = [r.log_record for r in self.log_exporter.get_finished_logs()]
    self.assertLen(records, 1)
    self.assertEqual(
        records[0].event_name, "tunix.event.orchestrator.queue.filtered"
    )
    attrs = records[0].attributes
    assert attrs is not None
    self.assertEqual(attrs[otel_events.MODE_ATTRIBUTE], "eval")

  def test_wrap_log_metric_tees_returned_keys_and_forwards_commit_fields(self):
    async def _run() -> None:
      telemetry = self._make_telemetry(mode="eval")
      logged: list[tuple[str, float | np.ndarray, int, str | None]] = []

      def _log_fn(
          metric_name: str,
          scalar_value: float | np.ndarray,
          step: int,
          *,
          prefix: str | None = None,
      ) -> str:
        logged.append((metric_name, scalar_value, step, prefix))
        return f"k:{prefix}:{metric_name}"

      scope = telemetry.begin_step_commit(
          step=7,
          step_time_sec=2.25,
          step_start_unix_s=100.5,
          step_end_unix_s=102.75,
      )
      wrapped = scope.wrap_log_metric(
          _log_fn, extract_scalar=_fake_extract_scalar
      )
      self.assertIsNot(wrapped, _log_fn)

      arr_val = np.array([1.0, 4.0])
      empty_arr = np.array([], dtype=np.float32)
      self.assertEqual(wrapped("loss", 0.5, 7, prefix="actor"), "k:actor:loss")
      self.assertEqual(
          wrapped("custom_scalar", arr_val, 7),
          "k:None:custom_scalar",
      )
      self.assertEqual(wrapped("bare", 3.0, 7, prefix=""), "k::bare")
      self.assertEqual(
          wrapped("rollout/ignored", empty_arr, 7),
          "k:None:rollout/ignored",
      )

      self.assertEqual(
          [(n, s, p) for n, _, s, p in logged],
          [
              ("loss", 7, "actor"),
              ("custom_scalar", 7, None),
              ("bare", 7, ""),
              ("rollout/ignored", 7, None),
          ],
      )
      self.assertEqual(logged[0][1], 0.5)
      self.assertIs(logged[1][1], arr_val)
      self.assertEqual(logged[2][1], 3.0)
      self.assertIs(logged[3][1], empty_arr)

      step_ok = _item("p_ok", 0, is_valid=True)
      step_bad = _item("p_ok", 1, is_valid=False)
      await scope.commit(
          consumed_policy_version=3,
          policy_version=5,
          num_microbatches=4,
          microbatch_ids=["mb_a", "mb_b"],
          step_items=[step_ok, step_bad],
      )

      commits = [
          r.log_record
          for r in self.log_exporter.get_finished_logs()
          if r.log_record.event_name == otel_events.STEP_COMMIT_EVENT_NAME
      ]
      self.assertLen(commits, 1)
      attrs = commits[0].attributes
      assert attrs is not None
      self.assertEqual(attrs[otel_events.MODE_ATTRIBUTE], "eval")
      self.assertEqual(attrs["tunix.step"], 7)
      self.assertEqual(attrs["tunix.consumed_policy_version"], 3)
      self.assertEqual(attrs["tunix.policy_version"], 5)
      self.assertEqual(attrs["tunix.num_microbatches"], 4)
      self.assertEqual(attrs["tunix.step_time_sec"], 2.25)

      body = commits[0].body
      assert isinstance(body, dict)
      self.assertEqual(body["mode"], "eval")
      self.assertEqual(body["step"], 7)
      self.assertEqual(body["consumed_policy_version"], 3)
      self.assertEqual(body["policy_version"], 5)
      self.assertEqual(body["num_microbatches"], 4)
      self.assertEqual(body["microbatch_ids"], ["mb_a", "mb_b"])
      self.assertEqual(body["step_time_sec"], 2.25)
      self.assertEqual(body["step_clock"], [100.5, 102.75])
      self.assertEqual(body["trained_trajectory_ids"], [step_ok.traj_id])
      self.assertEqual(body["invalid_trajectory_ids"], [step_bad.traj_id])
      self.assertEqual(
          body["metrics"],
          {
              "k:actor:loss": 0.5,
              "k:None:custom_scalar": 2.5,
              "k::bare": 3.0,
          },
      )

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("none_return", None),
      ("int_return", 123),
  )
  def test_wrap_log_metric_rejects_non_str_key(self, bad_key: Any):
    telemetry = self._make_telemetry()
    scope = telemetry.begin_step_commit(
        step=0,
        step_time_sec=1.0,
        step_start_unix_s=10.0,
        step_end_unix_s=11.0,
    )

    def _bad_log_fn(
        metric_name: str,
        scalar_value: float | np.ndarray,
        step: int,
        *,
        prefix: str | None = None,
    ) -> Any:
      del metric_name, scalar_value, step, prefix
      return bad_key

    wrapped = scope.wrap_log_metric(
        _bad_log_fn, extract_scalar=_fake_extract_scalar
    )
    with self.assertRaisesRegex(TypeError, "must return a str metric key"):
      wrapped("loss", 0.5, 0)

  def test_disabled_events_returns_log_fn_verbatim_and_skips_thread_offload(
      self,
  ):
    async def _run() -> None:
      telemetry = self._make_telemetry(
          logger_provider=otel_logs.NoOpLoggerProvider()
      )
      # Disabled event logging still counts tied drops, without buffering IDs.
      telemetry.record_tied_drop([_item("p_tied", 0), _item("p_tied", 1)])
      self.assertEmpty(telemetry._tied_dropped_trajectory_ids)  # pylint: disable=protected-access

      def _log_fn(
          metric_name: str,
          scalar_value: float | np.ndarray,
          step: int,
          *,
          prefix: str | None = None,
      ) -> str:
        del scalar_value, step, prefix
        return metric_name

      scope = telemetry.begin_step_commit(
          step=0,
          step_time_sec=1.5,
          step_start_unix_s=10.0,
          step_end_unix_s=11.5,
      )
      self.assertEqual(scope.tied_dropped_groups_count, 1)
      self.assertEqual(scope.tied_dropped_trajectories_count, 2)
      # Disabled event logger returns `log_fn` verbatim with zero wrapper.
      self.assertIs(
          scope.wrap_log_metric(_log_fn, extract_scalar=_fake_extract_scalar),
          _log_fn,
      )

      with mock.patch.object(
          asyncio, "to_thread", wraps=asyncio.to_thread
      ) as spy_to_thread:
        await scope.commit(
            consumed_policy_version=0,
            policy_version=1,
            num_microbatches=1,
            microbatch_ids=["batch_0"],
            step_items=[_item("p_ok", 0)],
        )
        spy_to_thread.assert_not_called()

      # Metrics are still recorded even when event logs are disabled.
      raw = otel_testing.collect_metrics(self.metric_reader)
      step_dur = raw[otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name]
      self.assertLen(step_dur, 1)
      self.assertAlmostEqual(step_dur[0][0], 1.5)
      self.assertEqual(step_dur[0][1], 1)
      self.assertEqual(
          step_dur[0][2], {otel_metrics.ORCHESTRATOR_MODE_ATTRIBUTE: "train"}
      )
      self.assertEmpty(self.log_exporter.get_finished_logs())

    asyncio.run(_run())

  def test_tied_drop_snapshot_in_begin_step_commit_isolates_concurrent_drops(
      self,
  ):
    async def _run() -> None:
      telemetry = self._make_telemetry()
      tied_step0 = [_item("p_tied_0", 0), _item("p_tied_0", 1)]
      tied_concurrent = [
          _item("p_tied_1", 0),
          _item("p_tied_1", 1),
          _item("p_tied_1", 2),
      ]
      stale_step0 = [_item("p_stale_0", 0)]

      telemetry.record_tied_drop(tied_step0)
      scope0 = telemetry.begin_step_commit(
          step=0,
          step_time_sec=1.0,
          step_start_unix_s=10.0,
          step_end_unix_s=11.0,
      )
      self.assertEqual(scope0.tied_dropped_groups_count, 1)
      self.assertEqual(scope0.tied_dropped_trajectories_count, 2)
      # Concurrent drop arriving after `begin_step_commit(0)` lands in step 1.
      telemetry.record_tied_drop(tied_concurrent)

      with mock.patch.object(
          asyncio, "to_thread", wraps=asyncio.to_thread
      ) as spy_to_thread:
        await scope0.commit(
            consumed_policy_version=0,
            policy_version=1,
            num_microbatches=1,
            microbatch_ids=["mb_0"],
            step_items=[_item("p_train_0", 0)],
            filtered_groups=[stale_step0],
        )
        spy_to_thread.assert_called_once()

      scope1 = telemetry.begin_step_commit(
          step=1,
          step_time_sec=1.0,
          step_start_unix_s=11.0,
          step_end_unix_s=12.0,
      )
      self.assertEqual(scope1.tied_dropped_groups_count, 1)
      self.assertEqual(scope1.tied_dropped_trajectories_count, 3)
      await scope1.commit(
          consumed_policy_version=1,
          policy_version=2,
          num_microbatches=1,
          microbatch_ids=["mb_1"],
          step_items=[_item("p_train_1", 0)],
      )

      commits = [
          r.log_record
          for r in self.log_exporter.get_finished_logs()
          if r.log_record.event_name == otel_events.STEP_COMMIT_EVENT_NAME
      ]
      self.assertLen(commits, 2)
      body0 = commits[0].body
      body1 = commits[1].body
      assert isinstance(body0, dict) and isinstance(body1, dict)
      self.assertEqual(
          body0["filtered_trajectory_ids"],
          [
              stale_step0[0].traj_id,
              tied_step0[0].traj_id,
              tied_step0[1].traj_id,
          ],
      )
      self.assertEqual(
          body1["filtered_trajectory_ids"],
          [
              tied_concurrent[0].traj_id,
              tied_concurrent[1].traj_id,
              tied_concurrent[2].traj_id,
          ],
      )

    asyncio.run(_run())

  def test_clear_tied_drops_discards_buffered_counts_and_ids(self):
    async def _run() -> None:
      telemetry = self._make_telemetry()
      telemetry.record_tied_drop([_item("p_discard", 0), _item("p_discard", 1)])
      telemetry.clear_tied_drops()

      scope = telemetry.begin_step_commit(
          step=0,
          step_time_sec=1.0,
          step_start_unix_s=10.0,
          step_end_unix_s=11.0,
      )
      self.assertEqual(scope.tied_dropped_groups_count, 0)
      self.assertEqual(scope.tied_dropped_trajectories_count, 0)
      await scope.commit(
          consumed_policy_version=0,
          policy_version=1,
          num_microbatches=1,
          microbatch_ids=["mb_0"],
          step_items=[_item("p_ok", 0)],
      )

      commits = [
          r.log_record
          for r in self.log_exporter.get_finished_logs()
          if r.log_record.event_name == otel_events.STEP_COMMIT_EVENT_NAME
      ]
      self.assertLen(commits, 1)
      body = commits[0].body
      assert isinstance(body, dict)
      self.assertEqual(body["filtered_trajectory_ids"], [])

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
