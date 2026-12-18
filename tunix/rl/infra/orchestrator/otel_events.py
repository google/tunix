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

"""OpenTelemetry structured event-log emitter for the RL orchestrator."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import logging
import math
import signal
from typing import Any, TYPE_CHECKING

from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.infra.orchestrator import step_telemetry

_logger = logging.getLogger(__name__)

try:
  # pylint: disable=g-import-not-at-top
  from opentelemetry import _logs as otel_logs
  # pylint: enable=g-import-not-at-top
except ImportError:  # pragma: no cover
  otel_logs = None

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top,g-importing-member
  from opentelemetry._logs import LoggerProvider
  # pylint: enable=g-import-not-at-top,g-importing-member

_MODE_ATTR_KEY = "training.mode"
MODE_ATTRIBUTE = f"tunix.{_MODE_ATTR_KEY}"
STEP_COMMIT_EVENT_NAME = "tunix.step.commit"
RUN_START_EVENT_NAME = "tunix.run.start"
RUN_END_EVENT_NAME = "tunix.run.end"
FilterReason = step_telemetry.FilterReason
FILTER_REASON_VERSION_WINDOW: FilterReason = (
    step_telemetry.FILTER_REASON_VERSION_WINDOW
)
FILTER_REASON_TIED_REWARDS: FilterReason = (
    step_telemetry.FILTER_REASON_TIED_REWARDS
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepCommitStats:
  """Step-level timing, versioning, and metric scalars for `step.commit`."""

  step: int
  consumed_policy_version: int
  policy_version: int
  num_microbatches: int
  step_time_sec: float
  step_start_unix_s: float
  step_end_unix_s: float
  microbatch_ids: Sequence[str] = ()
  metrics: Mapping[str, float] = dataclasses.field(default_factory=dict)


class OrchestratorEventLogger(otel_events.OtelEventLogger):
  """Stateless OTel event-log and `tunix.step.commit` emitter for orchestrator."""

  def __init__(
      self,
      *,
      mode: str,
      logger_provider: LoggerProvider | None = None,
  ):
    super().__init__("tunix.orchestrator", logger_provider=logger_provider)
    self._mode = mode

  def record_filtered_group(
      self,
      group: Sequence[datatypes.TrajectoryItem],
      *,
      policy_version: int,
      filter_reason: FilterReason = FILTER_REASON_VERSION_WINDOW,
  ) -> None:
    """Emits `orchestrator.queue.filtered` events immediately on drop."""
    if not group or not self.enabled:
      return
    for item in group:
      lineage_ctx = lineage.extract_lineage(item.metadata)
      if lineage_ctx is not None:
        self.emit(
            "orchestrator.queue",
            "filtered",
            lineage_ctx=lineage_ctx,
            attributes={
                "filter_reason": filter_reason,
                "policy_version": int(policy_version),
                _MODE_ATTR_KEY: self._mode,
                "prompt_id": str(item.prompt_id),
                "group_index": int(item.group_index),
            },
        )

  def record_scored_group(
      self,
      items: Sequence[datatypes.TrajectoryItem],
      rewards: Sequence[float],
  ) -> None:
    """Emits `orchestrator.critique.scored` events on critique finish."""
    if not self.enabled:
      return
    for item, reward_val in zip(items, rewards, strict=True):
      lineage_ctx = lineage.extract_lineage(item.metadata)
      if lineage_ctx is not None:
        self.emit(
            "orchestrator.critique",
            "scored",
            lineage_ctx=lineage_ctx,
            attributes={
                "prompt_id": str(item.prompt_id),
                "group_index": int(item.group_index),
                "reward": float(reward_val),
                "is_valid": bool(item.is_valid),
                _MODE_ATTR_KEY: self._mode,
            },
        )

  def record_scored_group_dequeued(
      self,
      items: Sequence[datatypes.TrajectoryItem],
      *,
      step: int,
  ) -> None:
    """Emits `orchestrator.scored_queue.dequeued` events on dequeue."""
    if not self.enabled:
      return
    attrs = {"step": int(step), _MODE_ATTR_KEY: self._mode}
    for item in items:
      lineage_ctx = lineage.extract_lineage(item.metadata)
      if lineage_ctx is not None:
        self.emit(
            "orchestrator.scored_queue",
            "dequeued",
            lineage_ctx=lineage_ctx,
            attributes=attrs,
        )

  def record_scored_group_dropped(
      self,
      items: Sequence[datatypes.TrajectoryItem],
      *,
      policy_version: int,
  ) -> None:
    """Emits `orchestrator.scored_queue.dropped` events on discard."""
    if not self.enabled:
      return
    for item in items:
      lineage_ctx = lineage.extract_lineage(item.metadata)
      if lineage_ctx is not None:
        self.emit(
            "orchestrator.scored_queue",
            "dropped",
            lineage_ctx=lineage_ctx,
            attributes={
                "policy_version": int(policy_version),
                _MODE_ATTR_KEY: self._mode,
                "prompt_id": str(item.prompt_id),
                "group_index": int(item.group_index),
            },
        )

  def _emit_run_event(
      self,
      event_name: str,
      body: dict[str, Any],
      attrs: dict[str, Any],
      *,
      is_error: bool = False,
  ) -> None:
    """Emits and flushes one run lifecycle `LogRecord`."""
    logger = self._get_logger()
    if logger is None or otel_logs is None:
      return
    now_ns, body_ts = otel_events.resolve_timestamp(None)
    severity = (
        otel_logs.SeverityNumber.ERROR
        if is_error
        else otel_logs.SeverityNumber.INFO
    )
    try:
      logger.emit(
          otel_logs.LogRecord(
              timestamp=now_ns,
              observed_timestamp=now_ns,
              severity_number=severity,
              severity_text="ERROR" if is_error else "INFO",
              event_name=event_name,
              body={
                  "event": event_name,
                  "mode": self._mode,
                  "timestamp_s": body_ts,
                  **body,
              },
              attributes={
                  "event.name": event_name,
                  MODE_ATTRIBUTE: self._mode,
                  **attrs,
              },
          )
      )
      provider = (
          self._explicit_provider
          if self._explicit_provider is not None
          else otel_logs.get_logger_provider()
      )
      flush_fn = getattr(provider, "force_flush", None)
      if callable(flush_fn):
        flush_fn(5_000)
    except Exception:  # pylint: disable=broad-exception-caught
      _logger.warning("Failed to emit %s.", event_name, exc_info=True)

  @contextlib.contextmanager
  def track_run(
      self,
      *,
      run_id: str,
      task_name: str,
      final_step_fn: Callable[[], int | None],
  ) -> Iterator[None]:
    """Emits `tunix.run.start` on entry and `tunix.run.end` on exit."""
    if not self.enabled:
      yield
      return
    base_fields = {"run_id": run_id}
    base_attrs = {"tunix.run_id": run_id}
    if task_name:
      base_fields["task_name"] = task_name
      base_attrs["tunix.task_name"] = task_name
    start_body: dict[str, Any] = {
        **base_fields,
        "tags": [task_name] if task_name else [],
    }
    status = "failed"
    exit_code = 1
    error_type = ""
    try:
      self._emit_run_event(RUN_START_EVENT_NAME, start_body, base_attrs)
      yield
      status, exit_code = "finished", 0
    except SystemExit as exc:
      if exc.code is None:
        exit_code = 0
      elif isinstance(exc.code, int):
        exit_code = int(exc.code)
      else:
        exit_code = 1
      if exit_code == 0:
        status = "finished"
      else:
        error_type = type(exc).__name__
      raise
    except KeyboardInterrupt as exc:
      exit_code = 128 + int(signal.SIGINT)
      error_type = type(exc).__name__
      raise
    except BaseException as exc:
      error_type = type(exc).__name__
      raise
    finally:
      end_body: dict[str, Any] = {**base_fields, "status": status}
      end_attrs: dict[str, Any] = {**base_attrs, "tunix.status": status}
      sanitized_code = otel_events.sanitize_attr(exit_code)
      if sanitized_code is not None:
        end_attrs["tunix.exit_code"] = end_body["exit_code"] = sanitized_code
      if error_type:
        end_attrs["tunix.error_type"] = end_body["error_type"] = error_type
      try:
        step = final_step_fn()
      except Exception:  # pylint: disable=broad-exception-caught
        _logger.warning("Failed to resolve final_step.", exc_info=True)
        step = None
      if step is not None:
        sanitized_step = otel_events.sanitize_attr(step)
        if sanitized_step is not None:
          end_attrs["tunix.step"] = end_body["final_step"] = sanitized_step
      self._emit_run_event(
          RUN_END_EVENT_NAME, end_body, end_attrs, is_error=status == "failed"
      )

  def _emit_step_commit(
      self,
      *,
      stats: StepCommitStats,
      trained_trajectory_ids: Sequence[str],
      invalid_trajectory_ids: Sequence[str],
      filtered_trajectory_ids: Sequence[str],
  ) -> None:
    """Emits the `tunix.step.commit` `LogRecord` for one committed step."""
    logger = self._get_logger()
    if logger is None or otel_logs is None:
      return
    now_ns, _ = otel_events.resolve_timestamp(stats.step_end_unix_s)
    trained_ids = [str(t) for t in trained_trajectory_ids if t]
    invalid_ids = [str(t) for t in invalid_trajectory_ids if t]
    filtered_ids = [str(t) for t in filtered_trajectory_ids if t]
    mb_ids = [str(m) for m in stats.microbatch_ids if m]
    step_scalars: dict[str, float] = {}
    for key, raw_val in stats.metrics.items():
      scalar = float(raw_val)
      if math.isfinite(scalar):
        step_scalars[str(key)] = scalar
    # Keep small scalar filter keys in `attributes` (exported as Cloud Logging
    # labels) and store large trajectory/microbatch-ID lists and per-step scalar
    # dicts exclusively in `body` to stay well under Cloud Logging's 256 KB cap.
    raw_scalars = {
        "step": int(stats.step),
        "consumed_policy_version": int(stats.consumed_policy_version),
        "policy_version": int(stats.policy_version),
        "trained": len(trained_ids),
        "invalid": len(invalid_ids),
        "filtered": len(filtered_ids),
        "num_microbatches": int(stats.num_microbatches),
        "step_time_sec": float(stats.step_time_sec),
    }
    sanitized_scalars = {
        key: sanitized
        for key, raw_value in raw_scalars.items()
        if (sanitized := otel_events.sanitize_attr(raw_value)) is not None
    }
    sanitized_attrs: dict[str, Any] = {
        "event.name": STEP_COMMIT_EVENT_NAME,
        MODE_ATTRIBUTE: self._mode,
    }
    for body_key, attr_key in (
        ("step", "tunix.step"),
        ("consumed_policy_version", "tunix.consumed_policy_version"),
        ("policy_version", "tunix.policy_version"),
        ("trained", "tunix.rollouts.trained"),
        ("invalid", "tunix.rollouts.invalid"),
        ("filtered", "tunix.rollouts.filtered"),
        ("num_microbatches", "tunix.num_microbatches"),
        ("step_time_sec", "tunix.step_time_sec"),
    ):
      if body_key in sanitized_scalars:
        sanitized_attrs[attr_key] = sanitized_scalars[body_key]
    body: dict[str, Any] = {
        "event": STEP_COMMIT_EVENT_NAME,
        "mode": self._mode,
        **sanitized_scalars,
        "microbatch_ids": mb_ids,
        "trained_trajectory_ids": trained_ids,
        "invalid_trajectory_ids": invalid_ids,
        "filtered_trajectory_ids": filtered_ids,
        "metrics": step_scalars,
    }
    start_val = float(stats.step_start_unix_s)
    end_val = float(stats.step_end_unix_s)
    if math.isfinite(start_val) and math.isfinite(end_val):
      body["step_clock"] = [start_val, end_val]
    try:
      logger.emit(
          otel_logs.LogRecord(
              timestamp=now_ns,
              observed_timestamp=now_ns,
              severity_number=otel_logs.SeverityNumber.INFO,
              severity_text="INFO",
              event_name=STEP_COMMIT_EVENT_NAME,
              body=body,
              attributes=sanitized_attrs,
          )
      )
    except Exception:  # pylint: disable=broad-exception-caught
      _logger.warning(
          "Failed to emit %s for step %s.",
          STEP_COMMIT_EVENT_NAME,
          stats.step,
          exc_info=True,
      )

  def record_step_completion(
      self,
      *,
      stats: StepCommitStats,
      step_items: Sequence[datatypes.TrajectoryItem],
      filtered_trajectory_ids: Sequence[str] = (),
  ) -> None:
    """Emits `step.{committed,invalid}` events and `tunix.step.commit`."""
    if not self.enabled:
      return
    trained_ids: list[str] = []
    invalid_ids: list[str] = []
    step_attrs = {
        "step": int(stats.step),
        "consumed_policy_version": int(stats.consumed_policy_version),
        "policy_version": int(stats.policy_version),
        _MODE_ATTR_KEY: self._mode,
    }
    for item in step_items:
      (trained_ids if item.is_valid else invalid_ids).append(item.traj_id)
      lineage_ctx = lineage.extract_lineage(item.metadata)
      if lineage_ctx is not None:
        self.emit(
            "orchestrator.step",
            "committed" if item.is_valid else "invalid",
            lineage_ctx=lineage_ctx,
            attributes=step_attrs,
        )
    self._emit_step_commit(
        stats=stats,
        trained_trajectory_ids=trained_ids,
        invalid_trajectory_ids=invalid_ids,
        filtered_trajectory_ids=filtered_trajectory_ids,
    )
