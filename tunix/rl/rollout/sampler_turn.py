# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared per-episode sampler turn executor for rollout drivers."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import threading
import time

import numpy as np
from tunix.rl.common import otel_registry
from tunix.rl.rollout import sampler as sampler_lib

SamplingPrompt = str | np.ndarray | Sequence[object] | Mapping[str, object]
IntLike = int | np.integer


def _validate_non_empty_str(value: str, name: str) -> str:
  if not isinstance(value, str) or not value:
    raise ValueError(f"{name} must be a non-empty str, got {value!r}.")
  return value


def _validate_int_bound(value: IntLike, *, name: str, min_value: int) -> int:
  """Validates `value` is a non-bool integer >= `min_value` and returns `int`."""
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, np.integer))
      or value < min_value
  ):
    bound = "positive" if min_value == 1 else "non-negative"
    raise ValueError(f"{name} must be a {bound} int, got {value!r}.")
  return int(value)


def _validate_stop_arg(stop: tuple[str, ...] | None) -> None:
  """Validates `stop` is `None` or a tuple of non-empty strings."""
  if stop is None:
    return
  if not isinstance(stop, tuple) or any(
      not isinstance(item, str) for item in stop
  ):
    raise TypeError(
        f"stop must be a tuple of non-empty strings or None, got {stop!r}."
    )
  if any(not item for item in stop):
    raise ValueError("stop entries must be non-empty strings.")


def format_turn_request_id(
    traj_id: str,
    turn_idx: IntLike,
    attempt: IntLike = 0,
) -> str:
  """Formats a unique per-turn-attempt `SamplingRequest.request_id`.

  Args:
    traj_id: Non-empty episode trajectory identifier.
    turn_idx: Non-negative 0-based turn index.
    attempt: Non-negative retry attempt index for `turn_idx`.

  Returns:
    Formatted request identifier `f"{traj_id}:t{turn_idx}:a{attempt}"`.

  Raises:
    ValueError: If `traj_id` is empty/non-str or `turn_idx`/`attempt` is not a
      non-negative non-bool integer.
  """
  _validate_non_empty_str(traj_id, "traj_id")
  turn_int = _validate_int_bound(turn_idx, name="turn_idx", min_value=0)
  attempt_int = _validate_int_bound(attempt, name="attempt", min_value=0)
  return f"{traj_id}:t{turn_int}:a{attempt_int}"


@dataclasses.dataclass(frozen=True)
class SamplerTurnResult:
  """Typed result of executing a single turn against a `Sampler`.

  Attributes:
    response: The `SamplingResponse` returned by `sampler.sample()`.
    policy_version: Effective policy version active when the turn started.
    elapsed_s: Wall-clock seconds spent awaiting `sampler.sample()`.
    request_id: Exact `SamplingRequest.request_id` sent to the sampler.
  """

  response: sampler_lib.SamplingResponse
  policy_version: int
  elapsed_s: float
  request_id: str


class SamplerTurnExecutor:
  """Shared sampler-turn helper for `TrajectoryCollectorEngine` and session drivers.

  Owns the turn-boundary pause gate, thread-safe `inflight_phase` tracking,
  per-turn policy-version resolution, `partial_rollout` Turn-0 `cache_salt`
  pinning, sticky DP `route_key` lifecycle (`release_route`), per-turn-attempt
  `request_id` formatting, and cumulative `sampler_time_s` accounting.
  """

  def __init__(
      self,
      *,
      traj_id: str,
      sampler: sampler_lib.Sampler,
      target_policy_version: IntLike = 0,
      policy_version_fn: Callable[[], IntLike] | None = None,
      partial_rollout: bool = False,
      route_key: str | None = None,
      clock: Callable[[], float] | None = None,
      pause_clock: Callable[[], float] | None = None,
      on_policy_version: Callable[[int], None] | None = None,
  ) -> None:
    """Initializes the per-episode sampler turn executor.

    Args:
      traj_id: Non-empty episode trajectory identifier used as the prefix for
        per-turn-attempt `SamplingRequest.request_id` values.
      sampler: Backing `Sampler` implementation invoked on each turn.
      target_policy_version: Non-negative baseline policy version floor for the
        episode.
      policy_version_fn: Optional zero-argument callable returning the worker's
        current live policy version; each turn resolves
        `max(target_policy_version, policy_version_fn())`.
      partial_rollout: Whether partial-rollout KV cache pinning is enabled. When
        `True`, Turn 0 pins `f"policy_v{turn_policy_version}"` for the remainder
        of the episode.
      route_key: Optional sticky data-parallel routing affinity key forwarded on
        every `SamplingRequest` and released via `release_route()`.
      clock: Optional monotonic wall-clock callable returning seconds, used
        strictly around `await sampler.sample(...)` for `sampler_time_s`
        accounting. Defaults to `time.perf_counter()` resolved per call.
      pause_clock: Optional monotonic wall-clock callable returning seconds,
        used strictly around `wait_unpaused()` for `pause_wait_s` accounting.
        Defaults to `time.perf_counter()` resolved per call.
      on_policy_version: Optional callback invoked with the resolved start-of-
        turn `policy_version` immediately before `await sampler.sample(...)`.

    Raises:
      ValueError: If `traj_id` or `route_key` is empty/non-str, `sampler` is
        `None`, or `target_policy_version` is negative/non-int.
      TypeError: If `partial_rollout` is not a `bool`, or any provided callable
        hook (`policy_version_fn`, `clock`, `pause_clock`, `on_policy_version`)
        is not callable.
    """
    _validate_non_empty_str(traj_id, "traj_id")
    if sampler is None:
      raise ValueError("sampler must not be None.")
    target_pv_int = _validate_int_bound(
        target_policy_version, name="target_policy_version", min_value=0
    )
    if policy_version_fn is not None and not callable(policy_version_fn):
      raise TypeError(
          "policy_version_fn must be callable or None, got"
          f" {type(policy_version_fn).__name__}."
      )
    if not isinstance(partial_rollout, bool):
      raise TypeError(
          f"partial_rollout must be a bool, got {partial_rollout!r}."
      )
    if route_key is not None:
      _validate_non_empty_str(route_key, "route_key")
    if clock is not None and not callable(clock):
      raise TypeError(
          f"clock must be callable or None, got {type(clock).__name__}."
      )
    if pause_clock is not None and not callable(pause_clock):
      raise TypeError(
          "pause_clock must be callable or None, got"
          f" {type(pause_clock).__name__}."
      )
    if on_policy_version is not None and not callable(on_policy_version):
      raise TypeError(
          "on_policy_version must be callable or None, got"
          f" {type(on_policy_version).__name__}."
      )

    self._traj_id = traj_id
    self._sampler = sampler
    self._target_policy_version = target_pv_int
    self._policy_version_fn = policy_version_fn
    self._partial_rollout = partial_rollout
    self._route_key = route_key
    self._episode_cache_salt: str | None = None
    self._clock = clock
    self._pause_clock = pause_clock
    self._on_policy_version = on_policy_version

    self._unpaused = asyncio.Event()
    self._unpaused.set()
    self._phase_lock = threading.Lock()
    self._inflight_phase: otel_registry.RolloutInflightPhase = "env"
    self._in_turn = False
    self._route_lock = threading.Lock()
    self._route_released = False
    self._in_sample = False
    self._release_pending = False
    self._next_turn_idx = 0
    self._sampler_time_s = 0.0
    self._pause_wait_s = 0.0

  @property
  def traj_id(self) -> str:
    """Episode trajectory identifier."""
    return self._traj_id

  @property
  def route_key(self) -> str | None:
    """Sticky data-parallel routing key, or `None` when unpinned."""
    return self._route_key

  @property
  def is_paused(self) -> bool:
    """Whether the turn-boundary pause gate is currently closed."""
    return not self._unpaused.is_set()

  @property
  def inflight_phase(self) -> otel_registry.RolloutInflightPhase:
    """Thread-safe execution phase (`"env"`, `"paused"`, or `"sampling"`).

    Matches `ROLLOUT_REQUESTS_INFLIGHT_SPEC`;
    `RolloutManager.inflight_phase_counts()` reclassifies `"sampling"` as
    `"paused"` while `partial_rollout` weight sync freezes the sampler in place.
    """
    with self._phase_lock:
      return self._inflight_phase

  @property
  def episode_cache_salt(self) -> str | None:
    """Current episode-pinned KV prefix `cache_salt`, or `None` if unset."""
    return self._episode_cache_salt

  @property
  def sampler_time_s(self) -> float:
    """Cumulative wall-clock seconds spent awaiting `sampler.sample()`."""
    return self._sampler_time_s

  @property
  def pause_wait_s(self) -> float:
    """Cumulative wall-clock seconds spent blocked at the pause gate."""
    return self._pause_wait_s

  def _now(self) -> float:
    return time.perf_counter() if self._clock is None else self._clock()

  def _set_inflight_phase(
      self, phase: otel_registry.RolloutInflightPhase
  ) -> None:
    with self._phase_lock:
      self._inflight_phase = phase

  def reset(self) -> None:
    """Resets per-episode counters and salt pin while preserving pause state.

    Clears accumulated `sampler_time_s` and `pause_wait_s`, clears
    `episode_cache_salt`, resets the implicit turn counter, and re-arms
    `release_route()` for a fresh episode run. Preserves `is_paused` so a pause
    requested prior to episode start remains in effect.

    Raises:
      RuntimeError: If called while a turn is actively paused or sampling
        (`inflight_phase != "env"`).
    """
    phase = self.inflight_phase
    if self._in_turn or phase != "env":
      raise RuntimeError(
          "Cannot reset SamplerTurnExecutor while a turn is active"
          f" (inflight_phase={phase!r})."
      )
    self._sampler_time_s = 0.0
    self._pause_wait_s = 0.0
    self._episode_cache_salt = None
    self._next_turn_idx = 0
    with self._route_lock:
      self._route_released = False
      self._release_pending = False

  def pause(self) -> None:
    """Closes the turn-boundary pause gate for subsequent turns."""
    self._unpaused.clear()

  def resume(self) -> None:
    """Reopens the turn-boundary pause gate."""
    self._unpaused.set()

  async def wait_unpaused(self) -> None:
    """Blocks at the turn-boundary pause gate, marking phase as `"paused"`."""
    # Short-circuit when already unpaused so an off-loop scrape cannot observe
    # a brief false `"paused"` blip before `Event.wait()` returns without yield.
    if self._unpaused.is_set():
      return
    # Separate turn-boundary weight-sync pauses from `env` so dashboards and
    # autoscalers do not misread paused episodes as stalled environments.
    pause_clock = (
        time.perf_counter if self._pause_clock is None else self._pause_clock
    )
    pause_start = pause_clock()
    try:
      self._set_inflight_phase("paused")
      while not self._unpaused.is_set():
        await self._unpaused.wait()
    finally:
      try:
        self._pause_wait_s += pause_clock() - pause_start
      finally:
        self._set_inflight_phase("env")

  def _invoke_sampler_release_route(self) -> None:
    # Sampler is a typing.Protocol, so duck-typed structural conformers that do
    # not nominally subclass Sampler omit release_route.
    release_fn = getattr(self._sampler, "release_route", None)
    if callable(release_fn) and self._route_key is not None:
      release_fn(self._route_key)

  def release_route(self) -> None:
    """Idempotently releases the sticky DP route pin on the sampler.

    If called while `sample_turn()` is active (whether parked at the turn-
    boundary pause gate or awaiting `sampler.sample()`), marks a pending
    post-turn release so `sample_turn()`'s `finally` re-releases the route once
    the turn exits (avoiding leaks if `sampler.sample()` inserts the route pin
    after this call).
    """
    if self._route_key is None:
      return
    with self._route_lock:
      if self._in_sample:
        self._release_pending = True
      if self._route_released:
        return
      self._route_released = True
    self._invoke_sampler_release_route()

  def _resolve_policy_version(self) -> int:
    """Computes effective turn policy version without mutating state."""
    if self._policy_version_fn is None:
      return self._target_policy_version
    live_version = self._policy_version_fn()
    if isinstance(live_version, bool) or not isinstance(
        live_version, (int, np.integer)
    ):
      raise TypeError(
          f"policy_version_fn must return an int, got {live_version!r}."
      )
    live_int = int(live_version)
    if live_int < 0:
      raise ValueError(
          "policy_version_fn must return a non-negative int, got"
          f" {live_version!r}."
      )
    return max(self._target_policy_version, live_int)

  def _resolve_cache_salt(self, turn_policy_version: int) -> str | None:
    if self._episode_cache_salt is None and self._partial_rollout:
      self._episode_cache_salt = f"policy_v{turn_policy_version}"
    return self._episode_cache_salt

  def _validate_request_id_args(
      self,
      *,
      turn_idx: IntLike | None,
      attempt: IntLike,
      request_id: str | None,
  ) -> tuple[int | None, int]:
    """Validates `request_id` vs `(turn_idx, attempt)` inputs fail-fast."""
    attempt_int = _validate_int_bound(attempt, name="attempt", min_value=0)
    if request_id is not None:
      _validate_non_empty_str(request_id, "request_id")
      if turn_idx is not None or attempt_int != 0:
        raise ValueError(
            "Cannot specify explicit request_id together with turn_idx or"
            " non-zero attempt."
        )
      return None, 0
    turn_int = (
        _validate_int_bound(turn_idx, name="turn_idx", min_value=0)
        if turn_idx is not None
        else None
    )
    return turn_int, attempt_int

  def _allocate_request_id(
      self,
      *,
      turn_idx: int | None,
      attempt: int,
      request_id: str | None,
  ) -> str:
    """Returns the effective `SamplingRequest.request_id` for this turn."""
    if request_id is not None:
      return request_id
    if turn_idx is None:
      effective_turn_idx = self._next_turn_idx
      self._next_turn_idx += 1
    else:
      effective_turn_idx = turn_idx
      self._next_turn_idx = max(self._next_turn_idx, turn_idx + 1)
    prefix = self._route_key or self._traj_id
    return format_turn_request_id(prefix, effective_turn_idx, attempt)

  async def sample_turn(
      self,
      *,
      prompt: SamplingPrompt,
      max_tokens: IntLike | None = None,
      turn_idx: IntLike | None = None,
      attempt: IntLike = 0,
      request_id: str | None = None,
      routed_experts_prompt_start: IntLike = 0,
      stop: tuple[str, ...] | None = None,
  ) -> SamplerTurnResult:
    """Executes one sampler turn through the pause gate with phase & time tracking.

    Args:
      prompt: Prompt text, token array, or structured message payload forwarded
        to `SamplingRequest.prompt`.
      max_tokens: Positive token budget for this turn, or `None` to use the
        sampler's configured default.
      turn_idx: Optional 0-based turn index used to format a unique `request_id`
        (`f"{route_key or traj_id}:t{turn_idx}:a{attempt}"`). When omitted along
        with `request_id`, uses an auto-incrementing per-executor turn counter.
      attempt: Non-negative attempt index for retries of `turn_idx`.
      request_id: Explicit `SamplingRequest.request_id` override (mutually
        exclusive with `turn_idx` and non-zero `attempt`).
      routed_experts_prompt_start: Non-negative prompt token offset for delta
        MoE router-replay capture.
      stop: Optional tuple of non-empty per-request stop strings forwarded to
        `SamplingRequest.stop`.

    Returns:
      A frozen `SamplerTurnResult` carrying the `SamplingResponse`, active
      `policy_version`, turn `elapsed_s`, and exact `request_id`. Error
      responses returned by the sampler (such as
      `SamplingResponse(error=ErrorInfo(...))` from `VllmSampler`) are surfaced
      verbatim on `result.response` for callers to inspect.

    Raises:
      ValueError: If any numeric/string argument fails boundary validation, if
        both `request_id` and `turn_idx`/`attempt` are specified, or if
        `policy_version_fn()` returns a negative integer.
      TypeError: If `stop` is neither `None` nor a tuple of strings, if
        `policy_version_fn()` returns a non-integer, or if `sampler.sample()`
        does not return a `SamplingResponse`.
      RuntimeError: If called concurrently while another `sample_turn()` is
        already active on this executor.
    """
    resolved_max_tokens = (
        _validate_int_bound(max_tokens, name="max_tokens", min_value=1)
        if max_tokens is not None
        else None
    )
    resolved_prompt_start = _validate_int_bound(
        routed_experts_prompt_start,
        name="routed_experts_prompt_start",
        min_value=0,
    )
    resolved_turn_idx, resolved_attempt = self._validate_request_id_args(
        turn_idx=turn_idx, attempt=attempt, request_id=request_id
    )
    _validate_stop_arg(stop)
    if self._in_turn:
      raise RuntimeError(
          "Concurrent sample_turn() calls on the same SamplerTurnExecutor"
          " are not supported."
      )
    self._in_turn = True
    if self._route_key is not None:
      with self._route_lock:
        self._route_released = False
        self._release_pending = False
        self._in_sample = True
    try:
      await self.wait_unpaused()

      turn_policy_version = self._resolve_policy_version()
      if self._on_policy_version is not None:
        self._on_policy_version(turn_policy_version)
      resolved_cache_salt = self._resolve_cache_salt(turn_policy_version)
      effective_request_id = self._allocate_request_id(
          turn_idx=resolved_turn_idx,
          attempt=resolved_attempt,
          request_id=request_id,
      )
      sampling_req = sampler_lib.SamplingRequest(
          request_id=effective_request_id,
          prompt=prompt,
          max_tokens=resolved_max_tokens,
          cache_salt=resolved_cache_salt,
          routed_experts_prompt_start=resolved_prompt_start,
          route_key=self._route_key,
          stop=stop,
      )

      elapsed_s = 0.0
      sample_start = self._now()
      self._set_inflight_phase("sampling")
      try:
        response = await self._sampler.sample(sampling_req)
      finally:
        try:
          elapsed_s = self._now() - sample_start
          self._sampler_time_s += elapsed_s
        finally:
          self._set_inflight_phase("env")
    finally:
      self._in_turn = False
      need_post_release = False
      if self._route_key is not None:
        with self._route_lock:
          self._in_sample = False
          if self._release_pending:
            self._release_pending = False
            self._route_released = True
            need_post_release = True
      if need_post_release:
        self._invoke_sampler_release_route()

    if not isinstance(response, sampler_lib.SamplingResponse):
      raise TypeError(
          "Sampler.sample() for a single SamplingRequest must return a"
          f" SamplingResponse, got {type(response).__name__}."
      )
    return SamplerTurnResult(
        response=response,
        policy_version=turn_policy_version,
        elapsed_s=elapsed_s,
        request_id=effective_request_id,
    )
