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

"""Cohesive OpenTelemetry metrics and event-log collaborator for TrainerWorker."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import contextlib
import functools
from typing import Any, TYPE_CHECKING

from tunix.rl.common import lineage
from tunix.rl.infra.worker import otel_events as worker_otel_events
from tunix.rl.infra.worker import otel_metrics

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

_OPTIMIZER_STEP_PHASE = "optimizer_step"


class OptimizerStepScope:
  """Separates `optimizer_step` RPC timing from post-step wait flushing.

  `rpc()` records `tunix.trainer.step.duration{phase="optimizer_step"}` over
  only the trainer update and metric fetch, while `flush_waits()` runs outside
  `rpc()` yet inside the surrounding `optimizer_step` event window so
  `DeviceIdleTracker.sync_window()` reuses the single observer flush barrier.
  """

  def __init__(
      self,
      metrics: otel_metrics.TrainerWorkerOtelMetrics,
      done_attrs: dict[str, Any] | None,
  ):
    self._metrics = metrics
    self._done_attrs = done_attrs

  def rpc(self) -> contextlib.AbstractContextManager[Any]:
    """Times the `optimizer_step` RPC excluding post-step wait flush."""
    return self._metrics.track_rpc(phase=_OPTIMIZER_STEP_PHASE)

  def flush_waits(self, train_step: int) -> tuple[float, ...]:
    """Records `train_step` on the done event and flushes microbatch waits.

    Args:
      train_step: Completed optimizer step index to attach to
        `optimizer_step_done` on normal exit.

    Returns:
      Flushed per-microbatch data wait durations in seconds.
    """
    if self._done_attrs is not None:
      self._done_attrs["train_step"] = int(train_step)
    return self._metrics.complete_step_and_flush_waits()


class TrainerTelemetry(otel_metrics.TrainerWorkerOtelMetrics):
  """Unified OTel metrics and structured event-log collaborator for TrainerWorker.

  Inherits `TrainerWorkerOtelMetrics` (`track_rpc`, `reset_idle`, `close`,
  `idle_tracker`) directly to avoid pass-through shims and composes
  `TrainerEventLogger` on the shared `DeviceIdleTracker` so `TrainerWorker`
  enters one context manager per RPC.
  """

  def __init__(
      self,
      worker_id: str,
      *,
      meter_provider: otel_api_types.MeterProvider | None = None,
      logger_provider: otel_logs_types.LoggerProvider | None = None,
      idle_clock: Callable[[], float] | None = None,
  ):
    """Initializes unified trainer metrics and structured event logging.

    Args:
      worker_id: Worker identifier stamped on every metric and event record.
      meter_provider: Optional `MeterProvider` override for testing; defaults
        to the global provider when None.
      logger_provider: Optional `LoggerProvider` override; when None, event
        logging stays disabled unless a global provider is active.
      idle_clock: Optional monotonic clock override for device idle tracking in
        tests; inherits `TrainerWorkerOtelMetrics`'s default when None.
    """
    super().__init__(
        worker_id=worker_id,
        meter_provider=meter_provider,
        **(dict(idle_clock=idle_clock) if idle_clock is not None else {}),
    )
    self._events = worker_otel_events.TrainerEventLogger(
        worker_id=worker_id,
        idle_tracker=self.idle_tracker,
        logger_provider=logger_provider,
    )

  @contextlib.contextmanager
  def track_async_rpc(
      self,
      operation: str,
      *,
      token_counts: tuple[int, int] | None = None,
      lineage_ctx: lineage.LineageContext | None = None,
      request_id: str | None = None,
  ) -> Iterator[Callable[[Callable[[], object]], None]]:
    """Tracks an async-dispatched trainer RPC (`fwd_bwd`) for metrics and events.

    Note: `TrainerWorkerOtelMetrics.track_rpc` records the async device-duration
    histogram (`phase="fwd_bwd_device"`) specifically when `operation` is
    `"fwd_bwd"`.

    Args:
      operation: Metric phase and event operation name (e.g. `"fwd_bwd"`).
      token_counts: Optional `(valid, padded)` token counts for
        `tunix.trainer.tokens.processed`.
      lineage_ctx: Optional microbatch lineage context linked via `batch_id` and
        `task_name`.
      request_id: Optional request identifier stamped on the event log.

    Yields:
      `track_device(wait_until_done)` so callers hand off async device readiness
      without touching `WaitSetter` plumbing directly.
    """
    attributes = {"request_id": request_id} if self._events.enabled else None
    with (
        self._events.track_async(
            operation,
            lineage_ctx=lineage_ctx,
            attributes=attributes,
        ) as handoff,
        self.track_rpc(
            phase=operation, token_counts=token_counts
        ) as set_device_wait,
    ):
      yield functools.partial(handoff, set_device_wait)

  @contextlib.contextmanager
  def track_optimizer_step(self) -> Iterator[OptimizerStepScope]:
    """Tracks `optimizer_step` events around `opt_step.rpc()` and wait flush.

    Yields:
      An `OptimizerStepScope` exposing `rpc()` (histogram-timed) and
      `flush_waits(train_step)` (outside histogram, inside event window).
    """
    done_attrs: dict[str, Any] | None = {} if self._events.enabled else None
    with self._events.track(_OPTIMIZER_STEP_PHASE, done_attrs=done_attrs):
      yield OptimizerStepScope(self, done_attrs)

  @contextlib.contextmanager
  def track_sync_rpc(
      self,
      operation: str,
      *,
      lineage_ctx: lineage.LineageContext | None = None,
      attributes_fn: Callable[[], Mapping[str, Any]] | None = None,
  ) -> Iterator[dict[str, Any]]:
    """Tracks a synchronous trainer RPC for both OTel metrics and events.

    Evaluates `attributes_fn` only when event logging is enabled so disabled
    runs avoid attribute-dict allocations.

    Args:
      operation: Metric phase and event operation name.
      lineage_ctx: Optional microbatch lineage context linked onto the event.
      attributes_fn: Optional zero-arg callable returning start event
        attributes, evaluated only when event logging is enabled.

    Yields:
      A mutable `done_attrs` mapping merged into `{operation}_done` on normal
      exit.
    """
    done_attrs: dict[str, Any] = {}
    attributes = (
        attributes_fn()
        if attributes_fn is not None and self._events.enabled
        else None
    )
    with (
        self._events.track(
            operation,
            lineage_ctx=lineage_ctx,
            attributes=attributes,
            done_attrs=done_attrs,
        ),
        self.track_rpc(phase=operation),
    ):
      yield done_attrs
