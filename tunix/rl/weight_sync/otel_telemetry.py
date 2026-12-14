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

"""Zero-JAX OpenTelemetry telemetry collaborator for `WeightSyncCoordinator`."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import contextlib
import enum
import logging
import time
import types
from typing import Any, Protocol, TYPE_CHECKING

from tunix.rl.common import otel_events
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

_logger = logging.getLogger(__name__)

_EVENT_SCOPE = "tunix.weight_sync"
_EVENT_COMPONENT = "weight_sync"
# Mirrors `weight_sync_coordinator.RoundState.COMMITTED.value` without importing
# the coordinator (avoids a cycle); pinned by `OtelEventLogsTest` in
# `weight_sync_coordinator_test.py`.
_COMMITTED_ROUND_STATE = "committed"

_RPC_EVENT_PHASES: Mapping[str, str] = types.MappingProxyType({
    "prepare_weight_sync": "prepare",
    "release_weight_sync": "release",
    "pre_weight_sync": "pre",
    "weight_sync": "install",
    "post_weight_sync": "post",
    "abort_weight_sync": "abort",
})


class RoundContext(Protocol):
  """Minimal structural view of coordinator round state for telemetry."""

  @property
  def req_id(self) -> str:
    ...

  @property
  def policy_version(self) -> int:
    ...

  @property
  def round_index(self) -> int:
    ...

  @property
  def state(self) -> enum.Enum:
    ...


class WeightSyncTelemetry:
  """Unifies weight-sync OTel metrics and structured Perfetto event logs.

  Consolidates `WeightSyncOtelMetrics` and `OtelEventLogger` behind a single
  zero-JAX collaborator owned by `WeightSyncCoordinator`, keeping Perfetto
  track-ID formatting, paired round/transfer/worker event spans, and breakdown
  recording out of coordinator control flow.
  """

  def __init__(
      self,
      *,
      mode: str,
      auto_h2d: bool,
      meter_provider: otel_api_types.MeterProvider | None = None,
      logger_provider: otel_logs_types.LoggerProvider | None = None,
      clock: Callable[[], float] = time.perf_counter,
  ) -> None:
    self._metrics = otel_metrics.WeightSyncOtelMetrics(
        mode=mode,
        auto_h2d=auto_h2d,
        meter_provider=meter_provider,
        clock=clock,
    )
    self._events = otel_events.OtelEventLogger(
        _EVENT_SCOPE,
        logger_provider=logger_provider,
    )
    self._auto_h2d = auto_h2d
    self._clock = clock

  def _event_context(
      self,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
      worker_id: str = "",
      worker_role: str = "",
      extra_attrs: Mapping[str, Any] | None = None,
  ) -> tuple[str, tuple[str, ...], dict[str, Any]]:
    """Builds `(tracking_id, parent_tracking_ids, attributes)` for an event."""
    round_track = f"{_EVENT_COMPONENT}:{req_id}"
    if worker_id:
      track_id = f"{worker_role}:{worker_id}" if worker_role else worker_id
      parents = (round_track,)
    else:
      track_id = round_track
      parents = (_EVENT_COMPONENT,)
    attrs: dict[str, Any] = {
        "req_id": req_id,
        "policy_version": int(policy_version),
        "round_index": int(round_index),
        "auto_h2d": bool(self._auto_h2d),
    }
    if worker_id:
      attrs["worker_id"] = worker_id
    if worker_role:
      attrs["worker_role"] = worker_role
    if extra_attrs:
      attrs.update(extra_attrs)
    return track_id, parents, attrs

  def _event_span(
      self,
      phase: str,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
      worker_id: str = "",
      worker_role: str = "",
      done_attrs: Mapping[str, Any] | None = None,
  ) -> contextlib.AbstractContextManager[None]:
    """Returns a paired `weight_sync.{phase}_{start,done}` OTel event span."""
    if not self._events.enabled:
      return contextlib.nullcontext()
    track_id, parents, attrs = self._event_context(
        req_id=req_id,
        policy_version=policy_version,
        round_index=round_index,
        worker_id=worker_id,
        worker_role=worker_role,
    )
    return self._events.span(
        _EVENT_COMPONENT,
        phase,
        tracking_id=track_id,
        parent_tracking_ids=parents,
        attributes=attrs,
        done_attributes=done_attrs,
    )

  def track_phase(
      self, phase: otel_registry.WeightSyncPhase
  ) -> contextlib.AbstractContextManager[None]:
    """Times one coordinator phase histogram and records it even on failure."""
    return self._metrics.track_phase(phase)

  @contextlib.contextmanager
  def track_round(
      self,
      ctx: RoundContext,
      *,
      num_sources: int,
      num_destinations: int,
  ) -> Iterator[dict[str, Any]]:
    """Emits paired `weight_sync.round_{start,done}` events for one round.

    Unlike `OtelEventLogger.span()` (which merges `done_attributes` only on
    normal exit), this merges `state`, `ok`, and caller-populated `round_done`
    breakdown attributes on every exit, including `WeightSyncError` and
    `asyncio.CancelledError`, while failing open so telemetry errors never mask
    the caller's exception.
    """
    round_done: dict[str, Any] = {}
    if not self._events.enabled:
      yield round_done
      return
    track_id, parents, base_attrs = self._event_context(
        req_id=ctx.req_id,
        policy_version=ctx.policy_version,
        round_index=ctx.round_index,
        extra_attrs={
            "num_sources": num_sources,
            "num_destinations": num_destinations,
        },
    )
    self._events.emit(
        _EVENT_COMPONENT,
        "round_start",
        tracking_id=track_id,
        parent_tracking_ids=parents,
        attributes=base_attrs,
    )
    t0 = self._clock()
    try:
      yield round_done
    finally:
      try:
        state_value = ctx.state.value
        final_attrs: dict[str, Any] = {
            **base_attrs,
            **round_done,
            "state": state_value,
            "ok": state_value == _COMMITTED_ROUND_STATE,
            "duration_s": round(self._clock() - t0, 6),
        }
        self._events.emit(
            _EVENT_COMPONENT,
            "round_done",
            tracking_id=track_id,
            parent_tracking_ids=parents,
            attributes=final_attrs,
        )
      except Exception:  # pylint: disable=broad-except
        # Telemetry must never abort a live weight-sync round or mask a primary
        # WeightSyncError / CancelledError during unwinding.
        _logger.warning(
            "Failed to emit weight-sync OTel round_done event for %r.",
            ctx.req_id,
            exc_info=True,
        )

  @contextlib.contextmanager
  def track_transfer(self, ctx: RoundContext) -> Iterator[dict[str, Any]]:
    """Times the `transfer` phase histogram and emits `transfer_{start,done}`."""
    transfer_done: dict[str, Any] = {}
    with (
        self._metrics.track_phase("transfer"),
        self._event_span(
            "transfer",
            req_id=ctx.req_id,
            policy_version=ctx.policy_version,
            round_index=ctx.round_index,
            done_attrs=transfer_done,
        ),
    ):
      yield transfer_done

  @contextlib.contextmanager
  def track_worker_phase(
      self,
      method_name: str,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
      worker_id: str,
      worker_role: str = "",
  ) -> Iterator[dict[str, Any]]:
    """Emits paired `weight_sync.{phase}_{start,done}` for one worker RPC."""
    event_phase = _RPC_EVENT_PHASES[method_name]
    phase_done: dict[str, Any] = {}
    with self._event_span(
        event_phase,
        req_id=req_id,
        policy_version=policy_version,
        round_index=round_index,
        worker_id=worker_id,
        worker_role=worker_role,
        done_attrs=phase_done,
    ):
      yield phase_done

  def record_bytes(self, num_bytes: int) -> None:
    """Adds `num_bytes` of delivered logical weight payload to `bytes_total`."""
    self._metrics.record_bytes(num_bytes)

  def record_round_breakdown(
      self,
      *,
      round_mode: otel_registry.WeightSyncRoundMode,
      subphases_sec: Mapping[otel_registry.WeightSyncBreakdownStage, float],
      reported_replicas: int,
      total_replicas: int,
      round_done: dict[str, Any],
  ) -> None:
    """Records OTel breakdown latencies and populates `round_done` attrs."""
    self._metrics.record_breakdown(
        round_mode=round_mode, subphases_sec=subphases_sec
    )
    round_done["round_mode"] = round_mode
    round_done["reported_replicas"] = reported_replicas
    round_done["total_replicas"] = total_replicas
    for subphase, sec in subphases_sec.items():
      round_done[f"{subphase}_s"] = sec
