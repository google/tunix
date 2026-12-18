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

"""Cohesive zero-JAX OpenTelemetry collaborator for the RL orchestrator."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import itertools
from typing import Any, Protocol, TYPE_CHECKING

import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry
from tunix.rl.infra.orchestrator import otel_events

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top


class LogMetricFn(Protocol):
  """Callable that logs one step scalar and returns its bare metric key."""

  def __call__(
      self,
      metric_name: str,
      scalar_value: float | np.ndarray,
      step: int,
      *,
      prefix: str | None = None,
  ) -> str:
    ...


class OrchestratorStepScope:
  """Per-step OTel scalar capture and off-loop `tunix.step.commit` handle."""

  def __init__(
      self,
      *,
      events: otel_events.OrchestratorEventLogger,
      step: int,
      step_time_sec: float,
      step_start_unix_s: float,
      step_end_unix_s: float,
      tied_dropped_groups_count: int,
      tied_dropped_trajectories_count: int,
      tied_dropped_trajectory_ids: list[str],
  ) -> None:
    self._events = events
    self._step = step
    self._step_time_sec = step_time_sec
    self._step_start_unix_s = step_start_unix_s
    self._step_end_unix_s = step_end_unix_s
    self.tied_dropped_groups_count = tied_dropped_groups_count
    self.tied_dropped_trajectories_count = tied_dropped_trajectories_count
    self._tied_dropped_trajectory_ids = tied_dropped_trajectory_ids
    self._scalars: dict[str, float] | None = {} if events.enabled else None

  def wrap_log_metric(
      self,
      log_fn: LogMetricFn,
      *,
      extract_scalar: Callable[[float | np.ndarray], float | None],
  ) -> LogMetricFn:
    """Returns a teeing wrapper that captures logged scalars when enabled.

    When OTel event logging is disabled, returns `log_fn` verbatim so disabled
    runs incur zero wrapper overhead.

    Args:
      log_fn: Underlying metric logger returning its bare `<prefix>/<name>` key.
      extract_scalar: Pure extractor converting a logged value to `float | None`
        (passed by caller to keep this module free of `tunix.sft` / JAX deps).

    Returns:
      Either `log_fn` verbatim (disabled) or a key-preserving teeing callable.
    """
    scalars = self._scalars
    if scalars is None:
      return log_fn

    def _tee_log_metric(
        metric_name: str,
        scalar_value: float | np.ndarray,
        step: int,
        *,
        prefix: str | None = None,
    ) -> str:
      resolved_key = log_fn(metric_name, scalar_value, step, prefix=prefix)
      if not isinstance(resolved_key, str):
        raise TypeError(
            "log_fn must return a str metric key, got"
            f" {type(resolved_key).__name__}"
        )
      otel_value = extract_scalar(scalar_value)
      if otel_value is not None:
        scalars[resolved_key] = otel_value
      return resolved_key

    return _tee_log_metric

  async def commit(
      self,
      *,
      consumed_policy_version: int,
      policy_version: int,
      num_microbatches: int,
      microbatch_ids: Sequence[str],
      step_items: Sequence[datatypes.TrajectoryItem],
      filtered_groups: Sequence[Sequence[datatypes.TrajectoryItem]] = (),
  ) -> None:
    """Offloads step-completion OTel events and `tunix.step.commit`."""
    if self._scalars is None:
      return
    filtered_trajectory_ids = [
        item.traj_id
        for item in itertools.chain.from_iterable(filtered_groups)
        if item.traj_id
    ] + self._tied_dropped_trajectory_ids
    stats = otel_events.StepCommitStats(
        step=self._step,
        consumed_policy_version=consumed_policy_version,
        policy_version=policy_version,
        num_microbatches=num_microbatches,
        microbatch_ids=microbatch_ids,
        step_time_sec=self._step_time_sec,
        step_start_unix_s=self._step_start_unix_s,
        step_end_unix_s=self._step_end_unix_s,
        metrics=self._scalars,
    )
    await asyncio.to_thread(
        self._events.record_step_completion,
        stats=stats,
        step_items=step_items,
        filtered_trajectory_ids=filtered_trajectory_ids,
    )


class OrchestratorTelemetry:
  """Unifies orchestrator OTel metrics, event logs, lineage, and step commits.

  Exposes `metrics` (`OrchestratorOtelMetrics`) and `events`
  (`OrchestratorEventLogger`) directly to avoid 1-line forwarding wrappers while
  owning cross-cutting orchestrator telemetry state (lineage gating, tied-drop
  counts and ID buffering, step-duration recording, and off-loop step-commit
  scopes).
  """

  def __init__(
      self,
      *,
      mode: str,
      step_fn: Callable[[], int],
      queue_depths_fn: Callable[
          [], Mapping[otel_registry.OrchestratorQueue, int]
      ],
      meter_provider: otel_api_types.MeterProvider | None = None,
      logger_provider: otel_logs_types.LoggerProvider | None = None,
  ) -> None:
    self.metrics = otel_metrics.OrchestratorOtelMetrics(
        mode=mode,
        step_fn=step_fn,
        queue_depths_fn=queue_depths_fn,
        meter_provider=meter_provider,
    )
    self.events = otel_events.OrchestratorEventLogger(
        mode=mode,
        logger_provider=logger_provider,
    )
    self._tied_dropped_groups_count = 0
    self._tied_dropped_trajectories_count = 0
    self._tied_dropped_trajectory_ids: list[str] = []

  def close(self) -> None:
    """Detaches OTel observable callbacks for a closed program."""
    self.metrics.close()

  def lineage_metadata(
      self, metadata: Mapping[str, Any] | None
  ) -> dict[str, Any]:
    """Returns `{"lineage": ctx}` only when OTel event logging is active."""
    if not self.events.enabled:
      return {}
    lineage_ctx = lineage.extract_lineage(metadata)
    return {"lineage": lineage_ctx} if lineage_ctx is not None else {}

  def record_tied_drop(self, group: Sequence[datatypes.TrajectoryItem]) -> None:
    """Counts a tied-drop group and buffers its IDs when events are enabled."""
    self._tied_dropped_groups_count += 1
    self._tied_dropped_trajectories_count += len(group)
    if self.events.enabled:
      self._tied_dropped_trajectory_ids.extend(
          item.traj_id for item in group if item.traj_id
      )

  def clear_tied_drops(self) -> None:
    """Discards buffered tied-drop counts and trajectory IDs without commit."""
    self._tied_dropped_groups_count = 0
    self._tied_dropped_trajectories_count = 0
    self._tied_dropped_trajectory_ids.clear()

  def begin_step_commit(
      self,
      *,
      step: int,
      step_time_sec: float,
      step_start_unix_s: float,
      step_end_unix_s: float,
  ) -> OrchestratorStepScope:
    """Records step duration and atomically snapshots tied-drop counts & IDs.

    Args:
      step: Zero-based global step index being committed.
      step_time_sec: Elapsed monotonic duration of the step in seconds.
      step_start_unix_s: Wall-clock Unix timestamp when the step began.
      step_end_unix_s: Wall-clock Unix timestamp when the step ended.

    Returns:
      An `OrchestratorStepScope` holding the snapshotted tied-drop counts and
      IDs for scalar capture and `tunix.step.commit` emission.
    """
    self.metrics.record_step_duration(step_time_sec)
    tied_dropped_groups_count = self._tied_dropped_groups_count
    tied_dropped_trajectories_count = self._tied_dropped_trajectories_count
    self._tied_dropped_groups_count = 0
    self._tied_dropped_trajectories_count = 0
    tied_dropped_ids, self._tied_dropped_trajectory_ids = (
        self._tied_dropped_trajectory_ids,
        [],
    )
    return OrchestratorStepScope(
        events=self.events,
        step=step,
        step_time_sec=step_time_sec,
        step_start_unix_s=step_start_unix_s,
        step_end_unix_s=step_end_unix_s,
        tied_dropped_groups_count=tied_dropped_groups_count,
        tied_dropped_trajectories_count=tied_dropped_trajectories_count,
        tied_dropped_trajectory_ids=tied_dropped_ids,
    )
