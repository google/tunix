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

"""OpenTelemetry structured event-log emitter for `TrainerWorker` RPCs."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import contextlib
import functools
import numbers
import time
from typing import Any, TYPE_CHECKING

from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.infra.worker import device_idle_tracker

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top,g-importing-member
  from opentelemetry._logs import LoggerProvider
  from tunix.rl.common import datatypes
  # pylint: enable=g-import-not-at-top,g-importing-member

_AsyncHandoff = Callable[
    [device_idle_tracker.WaitSetter, Callable[[], object]], None
]


def _passthrough_handoff(
    set_wait: device_idle_tracker.WaitSetter,
    wait_until_done: Callable[[], object],
) -> None:
  """Forwards `wait_until_done` directly when event logging is disabled."""
  set_wait(wait_until_done)


def checkpoint_step_attrs(
    *,
    step: int | numbers.Integral | None = None,
    metadata: Any = None,
) -> dict[str, int]:
  """Extracts a validated integer `step` event attribute, or `{}`."""
  resolved_step = (
      metadata.get("step")
      if step is None and isinstance(metadata, Mapping)
      else step
  )
  if isinstance(resolved_step, numbers.Integral) and not isinstance(
      resolved_step, bool
  ):
    return {"step": int(resolved_step)}
  return {}


def logps_event_attrs(
    items: datatypes.LogprobsRequest,
    batch_size: int,
) -> dict[str, Any]:
  """Builds structured event attributes for `TrainerWorker.per_token_logps`."""
  return {
      "request_id": items.request_id,
      "model_role": items.model_role,
      "batch_size": int(batch_size),
  }


class TrainerEventLogger(otel_events.OtelEventLogger):
  """Structured OTel event-log emitter for `TrainerWorker` RPCs.

  Emits single-track `tunix.event.worker.trainer.<op>_{start,done}` logs on
  `trainer:<worker_id>` (`parent_tracking_ids=("trainer_workers",)`), linking
  microbatch operations (`fwd_bwd`, `per_token_logps`) to their `LineageContext`
  via `tunix.batch_id` and `tunix.task_name` without duplicating records onto
  `batch_*` tracks. Reuses `DeviceIdleTracker` as the single source of truth for
  device execution windows and async completion ordering.
  """

  def __init__(
      self,
      worker_id: str,
      *,
      idle_tracker: device_idle_tracker.DeviceIdleTracker,
      logger_provider: LoggerProvider | None = None,
      wall_clock: Callable[[], float] = time.time,
  ):
    super().__init__(
        "tunix.trainer",
        logger_provider=logger_provider,
        default_attributes={"worker_id": worker_id},
    )
    self._idle_tracker = idle_tracker
    self._track_id = f"trainer:{worker_id}"
    self._wall_offset_s: float = wall_clock() - idle_tracker.clock()

  def _to_wall_s(self, mono_s: float) -> float:
    return self._wall_offset_s + mono_s

  def _build_attrs(
      self,
      attributes: Mapping[str, Any] | None,
      lineage_ctx: lineage.LineageContext | None,
  ) -> tuple[dict[str, Any], str]:
    attrs: dict[str, Any] = dict(attributes) if attributes else {}
    task_name = ""
    if lineage_ctx is not None:
      attrs["batch_id"] = lineage_ctx.tracking_id
      task_name = lineage_ctx.task_name
    return attrs, task_name

  def _emit_worker(
      self,
      operation: str,
      *,
      task_name: str,
      attributes: Mapping[str, Any],
      timestamp_s: float,
  ) -> None:
    """Emits one trainer event record on `trainer:<worker_id>`."""
    self.emit(
        "worker.trainer",
        operation,
        tracking_id=self._track_id,
        parent_tracking_ids=("trainer_workers",),
        task_name=task_name,
        attributes=attributes,
        timestamp_s=timestamp_s,
    )

  def _emit_start(
      self,
      operation: str,
      task_name: str,
      base_attrs: Mapping[str, Any],
      start_mono_s: float,
  ) -> None:
    """Emits `{operation}_start` at `start_mono_s` converted to wall time."""
    self._emit_worker(
        f"{operation}_start",
        task_name=task_name,
        attributes=base_attrs,
        timestamp_s=self._to_wall_s(start_mono_s),
    )

  def _emit_async_done(
      self,
      operation: str,
      task_name: str,
      base_attrs: Mapping[str, Any],
      host_dispatch_s: list[float],
      window: device_idle_tracker.DeviceWindow,
  ) -> None:
    """Emits `{operation}_done` for an async-capable op from `DeviceWindow`."""
    done_attrs: dict[str, Any] = {
        **base_attrs,
        "duration_s": round(window.duration_s, 6),
        "host_dispatch_s": host_dispatch_s[0],
        "device_tracked": window.device_tracked,
        "ok": window.ok,
    }
    if window.device_tracked:
      done_attrs["queue_wait_s"] = round(window.queue_wait_s, 6)
    self._emit_worker(
        f"{operation}_done",
        task_name=task_name,
        attributes=done_attrs,
        timestamp_s=self._to_wall_s(window.done_s),
    )

  def _emit_sync_done(
      self,
      operation: str,
      task_name: str,
      base_attrs: Mapping[str, Any],
      done_attrs: Mapping[str, Any] | None,
      window: device_idle_tracker.DeviceWindow,
  ) -> None:
    """Emits `{operation}_done` for a synchronous RPC from `DeviceWindow`."""
    final_attrs: dict[str, Any] = {
        **base_attrs,
        "duration_s": round(window.duration_s, 6),
        "ok": window.ok,
    }
    if window.ok and done_attrs:
      final_attrs.update(done_attrs)
    self._emit_worker(
        f"{operation}_done",
        task_name=task_name,
        attributes=final_attrs,
        timestamp_s=self._to_wall_s(window.done_s),
    )

  @contextlib.contextmanager
  def track_async(
      self,
      operation: str,
      *,
      lineage_ctx: lineage.LineageContext | None = None,
      attributes: Mapping[str, Any] | None = None,
  ) -> Iterator[_AsyncHandoff]:
    """Tracks an async-dispatched trainer op (`fwd_bwd`) via `WaitSetter`.

    Yields `handoff(set_wait, wait_until_done)`. When called, attaches
    `on_start`/`on_done(DeviceWindow)` onto `DeviceIdleTracker.busy_scope()`
    (which also emits the host fallback directly if `close()` rejects handoff).
    When not called (`token is None` or host exception), `sync_window()` emits
    the host-bounded fallback on exit.
    """
    if not self.enabled:
      yield _passthrough_handoff
      return
    base_attrs, task_name = self._build_attrs(attributes, lineage_ctx)
    t0 = time.perf_counter()
    host_dispatch_s = [0.0]
    on_start = functools.partial(
        self._emit_start, operation, task_name, base_attrs
    )
    on_done = functools.partial(
        self._emit_async_done,
        operation,
        task_name,
        base_attrs,
        host_dispatch_s,
    )
    handed_off = False
    with self._idle_tracker.sync_window(
        on_start=on_start, on_done=on_done, defer_start=True
    ) as cancel_sync:

      def _handoff(
          set_wait: device_idle_tracker.WaitSetter,
          wait_until_done: Callable[[], object],
      ) -> None:
        nonlocal handed_off
        handed_off = True
        host_dispatch_s[0] = round(time.perf_counter() - t0, 6)
        cancel_sync()
        set_wait(wait_until_done, on_start=on_start, on_done=on_done)

      try:
        yield _handoff
      finally:
        if not handed_off:
          host_dispatch_s[0] = round(time.perf_counter() - t0, 6)

  @contextlib.contextmanager
  def track(
      self,
      operation: str,
      *,
      lineage_ctx: lineage.LineageContext | None = None,
      attributes: Mapping[str, Any] | None = None,
      done_attrs: Mapping[str, Any] | None = None,
  ) -> Iterator[None]:
    """Emits paired `{operation}_start` and `{operation}_done` event logs.

    Delegates non-overlapping `(start_s, done_s)` tracking and deferred
    observer draining directly to `DeviceIdleTracker.sync_window()`.
    """
    if not self.enabled:
      yield
      return
    base_attrs, task_name = self._build_attrs(attributes, lineage_ctx)
    on_start = functools.partial(
        self._emit_start, operation, task_name, base_attrs
    )
    on_done = functools.partial(
        self._emit_sync_done, operation, task_name, base_attrs, done_attrs
    )
    with self._idle_tracker.sync_window(on_start=on_start, on_done=on_done):
      yield
