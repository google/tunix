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

"""OpenTelemetry structured event tracing for rollout episodes and turns."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import time
import types
from typing import Any, TYPE_CHECKING

from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.rollout import sampler_turn

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

EPISODE_EVENT_COMPONENT = "worker.rollout.episode"

# Clock seam for deterministic unit tests without patching global `time` hooks.
perf_counter_s: Callable[[], float] = time.perf_counter


class TurnSpan:
  """Context manager for tracing one rollout sampler turn.

  Owns both `sample_start` and `sample_done` emission so all per-turn state
  stays cohesive inside one handle. When constructed with `events=None` (the
  shared `_NOOP_TURN_SPAN` singleton), every method is a side-effect-free
  no-op and `bind()` returns the caller's callback unchanged.
  """

  __slots__ = (
      "_events",
      "_lineage_ctx",
      "_turn_idx",
      "_started_policy_version",
      "_sample_start_s",
      "_result",
  )

  def __init__(
      self,
      *,
      events: otel_events.OtelEventLogger | None = None,
      lineage_ctx: lineage.LineageContext | None = None,
      turn_idx: int = 0,
  ) -> None:
    self._events = events
    self._lineage_ctx = lineage_ctx
    self._turn_idx = turn_idx
    self._started_policy_version: int | None = None
    self._sample_start_s: float = 0.0
    self._result: sampler_turn.SamplerTurnResult | None = None

  def __enter__(self) -> TurnSpan:
    return self

  def on_start(self, policy_version: int) -> None:
    """Emits `sample_start` and records the turn's resolved policy version."""
    if self._events is None:
      return
    self._events.emit(
        EPISODE_EVENT_COMPONENT,
        "sample_start",
        lineage_ctx=self._lineage_ctx,
        attributes={
            "turn": self._turn_idx,
            "policy_version": policy_version,
        },
    )
    self._started_policy_version = policy_version
    self._sample_start_s = perf_counter_s()

  def bind(
      self, on_policy_version: Callable[[int], None]
  ) -> Callable[[int], None]:
    """Chains `on_policy_version` before `on_start`, or passes through."""
    if self._events is None:
      return on_policy_version

    def _chained(policy_version: int) -> None:
      on_policy_version(policy_version)
      self.on_start(policy_version)

    return _chained

  def set_result(self, turn_result: sampler_turn.SamplerTurnResult) -> None:
    """Attaches the completed `SamplerTurnResult` for `sample_done`."""
    if self._events is None:
      return
    self._result = turn_result

  def __exit__(
      self,
      exc_type: type[BaseException] | None,
      exc: BaseException | None,
      tb: types.TracebackType | None,
  ) -> None:
    del exc_type, exc, tb
    if self._events is None or self._started_policy_version is None:
      return
    turn_result = self._result
    sample_res = turn_result.response if turn_result is not None else None
    sample_dt = (
        turn_result.elapsed_s
        if turn_result is not None
        else perf_counter_s() - self._sample_start_s
    )
    done_attrs: dict[str, Any] = {
        "turn": self._turn_idx,
        "policy_version": self._started_policy_version,
        "duration_s": round(sample_dt, 6),
        "ok": sample_res is not None and sample_res.error is None,
    }
    if sample_res is not None:
      done_attrs["completion_tokens"] = len(sample_res.token_ids)
    self._events.emit(
        EPISODE_EVENT_COMPONENT,
        "sample_done",
        lineage_ctx=self._lineage_ctx,
        attributes=done_attrs,
    )


# Shared immutable no-op span for disabled OTel or missing lineage fast paths.
_NOOP_TURN_SPAN = TurnSpan()


class RolloutEpisodeTracer:
  """Emits rollout episode, environment-op, and per-turn sampler OTel events."""

  def __init__(
      self,
      *,
      worker_id: str = "",
      logger_provider: otel_logs_types.LoggerProvider | None = None,
  ) -> None:
    self._events = otel_events.OtelEventLogger(
        "tunix.rollout",
        logger_provider=logger_provider,
        default_attributes={"worker_id": worker_id} if worker_id else None,
    )

  def emit_episode_start(self, request: datatypes.RolloutRequest) -> None:
    """Emits the episode admission `start` event when tracing is active."""
    if not self._events.enabled:
      return
    lineage_ctx = lineage.extract_lineage(request.metadata)
    if lineage_ctx is None:
      return
    self._events.emit(
        EPISODE_EVENT_COMPONENT,
        "start",
        lineage_ctx=lineage_ctx,
        attributes={"policy_version": int(request.target_policy_version)},
    )

  def make_env_op_span(
      self,
      lineage_ctx: lineage.LineageContext | None,
  ) -> (
      Callable[[str, int | None], contextlib.AbstractContextManager[None]]
      | None
  ):
    """Builds a context manager emitting `{op}_start` and `{op}_done` events."""
    if lineage_ctx is None or not self._events.enabled:
      return None
    return lambda op, turn: self._events.span(
        EPISODE_EVENT_COMPONENT,
        op,
        lineage_ctx=lineage_ctx,
        attributes=None if turn is None else {"turn": int(turn)},
    )

  def track_turn(
      self,
      lineage_ctx: lineage.LineageContext | None,
      turn_idx: int,
  ) -> TurnSpan:
    """Returns a `TurnSpan` context manager for one sampler turn.

    Caller contract:
      1. Pass `span.bind(on_policy_version)` (or `span.on_start`) to
         `SamplerTurnExecutor.sample_turn(..., on_policy_version=...)` so
         `sample_start` fires with the resolved turn policy version; if never
         invoked (for example, cancelled before sampling starts), neither
         `sample_start` nor `sample_done` is emitted.
      2. Call `span.set_result(turn_result)` after `sample_turn()` returns;
         omitting it causes `sample_done` to report `ok=False` with fallback
         wall-clock duration and no `completion_tokens`.

    When tracing is disabled or `lineage_ctx` is `None`, returns the shared
    no-op span with zero per-turn allocations.

    Args:
      lineage_ctx: Episode `LineageContext`, or `None` when lineage is absent.
      turn_idx: Zero-based sampler turn index within the episode.

    Returns:
      An active `TurnSpan` or the shared no-op span when tracing is skipped.
    """
    # NOMUTANTS(LCR): Fast-path skip avoids span/dict allocs; emit() no-ops.
    if lineage_ctx is None or not self._events.enabled:
      return _NOOP_TURN_SPAN
    return TurnSpan(
        events=self._events,
        lineage_ctx=lineage_ctx,
        turn_idx=turn_idx,
    )
