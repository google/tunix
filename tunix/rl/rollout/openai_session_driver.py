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

"""OpenAI-compatible TITO RL session driver for Tunix rollouts."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import concurrent.futures
import dataclasses
import functools
import secrets
import sys
import threading
import time
from typing import Any, TypeVar
import uuid

from absl import logging
import numpy as np
from tunix.common import configs as common_configs
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.trajectory import router_replay_assembler
from tunix.rl.agentic.trajectory import tito_stream
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.common import packing
from tunix.rl.rollout import openai_messages
from tunix.rl.rollout import openai_renderer
from tunix.rl.rollout import openai_server
from tunix.rl.rollout import openai_types
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import sampler_turn
from tunix.rl.rollout import session_runner
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import trajectory as trajectory_lib

_T = TypeVar("_T")
_FATAL_RENDER_ERRORS: tuple[tuple[type[Exception], str], ...] = (
    (openai_types.TemplateStrippingError, "template_stripping_error"),
    (openai_types.StructuralCutError, "structural_cut_error"),
    (openai_types.BpeBoundaryError, "bpe_boundary_error"),
)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class PreparedOpenAITurn:
  """Validated, pre-rendered turn payload passed from `prepare_turn` to execute.

  Attributes:
    turn_idx: Zero-based assistant turn index being prepared.
    parsed_req: Normalized and validated OpenAI chat completion request.
    prompt_token_ids: Read-only 1D `int32` prompt token IDs submitted to the
      sampler.
    delta_messages: Normalized wire messages appended on this turn (all Turn-0
      messages on Turn 0, or new environment/user messages on Turn `t > 0`).
    delta_token_ids: Read-only 1D `int32` delta environment/user token IDs on
      Turn `t > 0`, or `None` on Turn 0.
    max_generation_steps: Effective per-turn generation token cap forwarded to
      the sampler and completion parser, or `None` when unbounded.
    routed_experts_prompt_start: Cumulative routed token offset for MoE delta
      capture.
    expected_prefill_delta: Number of newly prefilled prompt tokens expected
      from the sampler on this turn.
    rerendered_assistant_count: Cumulative re-rendered assistant slots observed
      during prefix matching on this turn.
    dropped_assistant_count: Cumulative dropped assistant slots observed during
      prefix matching on this turn.
    template_thinking_preserved: Whether this turn's template strips historical
      thinking that the TITO token buffer preserves.
  """

  turn_idx: int
  parsed_req: openai_wire.ParsedChatCompletionRequest
  prompt_token_ids: np.ndarray
  delta_messages: tuple[Mapping[str, Any], ...]
  delta_token_ids: np.ndarray | None
  max_generation_steps: int | None
  routed_experts_prompt_start: int
  expected_prefill_delta: int
  rerendered_assistant_count: int = 0
  dropped_assistant_count: int = 0
  template_thinking_preserved: bool = False


def _call_renderer(fn: Callable[[], _T]) -> _T:
  """Invokes `fn`, mapping template failures to Class B/C protocol errors."""
  try:
    return fn()
  except Exception as exc:
    for err_cls, code in _FATAL_RENDER_ERRORS:
      if isinstance(exc, err_cls):
        raise openai_wire.SessionFatalError(
            str(exc), http_status=400, code=code
        ) from exc
    jinja2_mod = sys.modules.get("jinja2")
    if isinstance(exc, (ValueError, TypeError)) or (
        jinja2_mod is not None and isinstance(exc, jinja2_mod.TemplateError)
    ):
      raise openai_wire.SessionRequestError(
          f"Chat template rendering failed: {exc}", code="template_render_error"
      ) from exc
    raise


def _validate_turn_routed_experts(
    routed: np.ndarray | None,
    *,
    stream: tito_stream.TitoTokenStream,
    expected_prefill: int,
    n_sampled: int,
    excludes_last_token: bool,
    turn_idx: int,
) -> None:
  """Validates R3 presence consistency and per-turn row bounds."""
  stream.routing.validate_presence(has_routed_experts=routed is not None)
  if routed is None:
    return
  if routed.ndim < 1:
    raise ValueError(
        f"Turn {turn_idx} routed_experts needs >= 1 dim, got {routed.shape}."
    )
  raw_len = int(routed.shape[0])
  if excludes_last_token:
    expected = expected_prefill + max(0, n_sampled - 1)
    if raw_len != expected:
      raise ValueError(
          f"Turn {turn_idx} routed_experts len {raw_len} != {expected}"
          f" (P={expected_prefill}, G={n_sampled})."
      )
    return
  max_expected = expected_prefill + n_sampled
  if not expected_prefill <= raw_len <= max_expected:
    raise ValueError(
        f"Turn {turn_idx} routed_experts len {raw_len} outside"
        f" [{expected_prefill}, {max_expected}] (G={n_sampled})."
    )


def _annotate_response_budget(
    *,
    traj_id: str,
    conversation_tokens: np.ndarray,
    last_finish_reason: openai_types.FinishReason | None,
    max_response_length: int | None,
    metadata: dict[str, Any],
) -> None:
  """Annotates `raw_length` and `clipped` from the final committed turn."""
  if (
      max_response_length is None
      or max_response_length <= 0
      or last_finish_reason is None
  ):
    logging.log_first_n(
        logging.WARNING,
        "Skipping clipped/raw_length for %s: budget=%r, finish_reason=%r.",
        1,
        traj_id,
        max_response_length,
        last_finish_reason,
    )
    return
  raw_len = int(conversation_tokens.size)
  stopped_cleanly = 0 < raw_len <= max_response_length and (
      last_finish_reason != "length"
  )
  metadata["raw_length"] = min(raw_len, max_response_length)
  metadata["clipped"] = raw_len >= max_response_length and not stopped_cleanly


def _consume_runner_task_exception(
    task: asyncio.Task[session_runner.SessionOutcome], *, traj_id: str
) -> None:
  """Logs and consumes exceptions if a runner outlives `teardown_timeout_s`."""
  if not task.cancelled() and (exc := task.exception()) is not None:
    logging.warning(
        "Detached runner raised after teardown for traj_id=%s: %r", traj_id, exc
    )


def _resolve_driver_bounds(
    request: datatypes.RolloutRequest,
    rollout_config: common_configs.RolloutConfig,
    server_config: openai_wire.OpenAIServerConfig,
    *,
    max_prompt_length: int | None,
) -> tuple[int, int | None, int | None, float]:
  """Resolves episode turn, token, and timeout bounds."""
  eff_turns = (
      min(server_config.max_turns, request.max_turns)
      if request.max_turns is not None
      else server_config.max_turns
  )
  if max_prompt_length is not None:
    eff_prompt: int | None = openai_wire.require_int(
        max_prompt_length, "max_prompt_length", min_value=1
    )
  elif request.stage_routed_experts:
    eff_prompt = rollout_config.max_prompt_length
  else:
    eff_prompt = None
  eff_resp = (
      request.max_response_length
      if request.max_response_length is not None
      else rollout_config.max_response_length
  )
  return eff_turns, eff_prompt, eff_resp, float(rollout_config.episode_timeout)


class OpenAISessionDriver:
  """Drives one agentic RL episode over an in-process OpenAI HTTP session.

  Implements `RolloutEpisodeDriver` for `RolloutManager` and
  `RLSessionHandler[PreparedOpenAITurn]` for `OpenAIRolloutServer`. Staging
  buffer reservations remain solely owned by `RolloutManager`. The driver's
  `episode_timeout_s` countdown suspends while `pause()` is active (matching
  `EpisodeRunner`); external sandbox wall-clock TTLs should still be
  sized to tolerate weight-sync pauses.
  """

  def __init__(
      self,
      *,
      traj_id: str,
      request: datatypes.RolloutRequest,
      sampler: sampler_lib.Sampler,
      renderer: openai_renderer.HfJinjaChatRenderer,
      server: openai_server.OpenAIRolloutServer,
      runner: session_runner.AgentSessionRunner,
      rollout_config: common_configs.RolloutConfig,
      policy_version_fn: Callable[[], int] | None = None,
      trajectory_store: (
          store_lib.TrajectoryWriter[trajectory_lib.TunixTrajectoryMetadata]
          | None
      ) = None,
      on_generation_ended: Callable[[], None] | None = None,
      max_prompt_length: int | None = None,
      executor: concurrent.futures.Executor | None = None,
      clock: Callable[[], float] | None = None,
  ) -> None:
    """Initializes the per-episode OpenAI TITO session driver.

    Args:
      traj_id: Non-empty trajectory identifier for this episode.
      request: Typed rollout request carrying prompt, metadata, and overrides.
      sampler: Backing `Sampler` invoked through `SamplerTurnExecutor`.
      renderer: `HfJinjaChatRenderer` used for Turn-0/delta tokenization and
        completion parsing.
      server: `OpenAIRolloutServer` running in `RL_SESSION` mode (supplies
        `server.config` and default off-loop executor).
      runner: `AgentSessionRunner` driving the external harness and verifier.
      rollout_config: Rollout configuration for generation caps, episode
        timeout, overlong filtering, and MoE routing encoding.
      policy_version_fn: Optional callable returning the live policy version.
      trajectory_store: Optional `TrajectoryWriter` for live step persistence.
      on_generation_ended: Optional zero-arg callback invoked at most once when
        generation ends and any active turn unwinds (including cancel and
        pre-start cancel paths).
      max_prompt_length: Optional explicit Turn-0 prompt token cap. When `None`,
        enforces `rollout_config.max_prompt_length` only if
        `request.stage_routed_experts` is `True` (matching `RolloutManager` so
        dense recipes are not clipped by `RolloutConfig`'s default).
      executor: Optional `Executor` for off-loop completion parsing and R3
        encoding; `None` defaults to `server.executor` (falling back to the
        event loop's default thread pool when `server` has no executor).
      clock: Optional monotonic clock hook used for `sampler_time_s`,
        `pause_wait_s`, and pause-aware `episode_timeout_s` accounting.

    Raises:
      ValueError: If `traj_id` is empty, `server` is not in `RL_SESSION` mode,
        or any numeric bound is invalid.
      TypeError: If `on_generation_ended` or `clock` is non-`None` and not
        callable.
    """
    if not isinstance(traj_id, str) or not traj_id.strip():
      raise ValueError(f"traj_id must be a non-empty str, got {traj_id!r}.")
    if server.mode != openai_wire.OpenAIServerMode.RL_SESSION:
      raise ValueError(
          "OpenAISessionDriver requires server.mode=RL_SESSION, got"
          f" {server.mode.value!r}."
      )
    if on_generation_ended is not None and not callable(on_generation_ended):
      raise TypeError(
          "on_generation_ended must be callable or None, got"
          f" {type(on_generation_ended).__name__}."
      )
    if clock is not None and not callable(clock):
      raise TypeError(
          f"clock must be callable or None, got {type(clock).__name__}."
      )

    self._traj_id = traj_id
    self._request = request
    self._sampler = sampler
    self._renderer = renderer
    self._server = server
    self._runner = runner
    self._rollout_config = rollout_config
    self._server_config = server.config
    self._trajectory_store = trajectory_store
    self._on_generation_ended = on_generation_ended
    self._executor = executor
    self._now: Callable[[], float] = (
        time.perf_counter if clock is None else clock
    )

    (
        self._max_turns,
        self._max_prompt_length,
        self._max_response_length,
        self._episode_timeout_s,
    ) = _resolve_driver_bounds(
        request,
        rollout_config,
        self._server_config,
        max_prompt_length=max_prompt_length,
    )
    self._session_id = f"sess_{secrets.token_urlsafe(16)}"
    self._turn_executor = sampler_turn.SamplerTurnExecutor(
        traj_id=traj_id,
        sampler=sampler,
        target_policy_version=request.target_policy_version,
        policy_version_fn=policy_version_fn,
        partial_rollout=rollout_config.partial_rollout,
        route_key=self._session_id,
        clock=clock,
    )
    self._stream = tito_stream.TitoTokenStream(
        max_response_length=self._max_response_length,
        max_close_tokens=renderer.max_close_tokens,
        overlong_filter=rollout_config.overlong_filter,
        routed_experts_encode_mode=rollout_config.routed_experts_encode_mode,
        routed_experts_num_experts=rollout_config.routed_experts_num_experts,
    )

    self._state_lock = threading.Lock()
    self._stream_lock = threading.RLock()
    self._stream_finalized = False
    self._started = False
    self._is_done = False
    self._cancelled = False
    self._generation_ended = False
    self._on_generation_ended_fired = False
    self._teardown_begun = False
    self._terminal_reason: openai_wire.SessionTerminalReason | None = None
    self._sealed_error: openai_wire.SessionSealedError | None = None
    self._fatal_error: Exception | None = None
    self._runner_task: asyncio.Task[session_runner.SessionOutcome] | None = None
    self._active_turn_task: asyncio.Task[Any] | None = None
    self._pending_detached_tasks: list[asyncio.Task[Any]] = []
    self._budget_start_ts: float | None = None
    self._budget_paused_since: float | None = None
    self._budget_paused_total_s: float = 0.0
    self._budget_deadline: asyncio.Timeout | None = None
    self._budget_loop: asyncio.AbstractEventLoop | None = None

    self._history_slots: tuple[openai_types.HistorySlot, ...] = ()
    self._turn0_tools: tuple[Mapping[str, Any], ...] | None = None
    self._turn0_tools_digest: str = ""
    self._prev_tool_calls: tuple[openai_types.WireToolCall, ...] = ()
    self._last_finish_reason: openai_types.FinishReason | None = None
    self._conversation_text: list[dict[str, str]] = []
    self._steps: list[agent_types.Step] = []
    self._prefix_match_attempts = 0
    self._prefix_match_hits = 0
    self._rerendered_replies_count = 0
    self._dropped_replies_count = 0
    self._template_thinking_preserved = False
    self._store_metadata: trajectory_lib.TunixTrajectoryMetadata | None = None
    if self._trajectory_store is not None:
      self._init_store_metadata()

  @property
  def traj_id(self) -> str:
    return self._traj_id

  @property
  def session_id(self) -> str:
    return self._session_id

  @property
  def route_key(self) -> str:
    return self._session_id

  @property
  def is_done(self) -> bool:
    with self._state_lock:
      return self._is_done

  @property
  def is_paused(self) -> bool:
    return self._turn_executor.is_paused

  @property
  def inflight_phase(self) -> otel_registry.RolloutInflightPhase:
    return self._turn_executor.inflight_phase

  @property
  def committed_turns(self) -> int:
    return self._stream.num_turns

  def get_terminal_reason(self) -> openai_wire.SessionTerminalReason | None:
    with self._state_lock:
      return self._terminal_reason

  def pause(self) -> None:
    """Pauses new sampler turns and suspends the `episode_timeout_s` clock.

    Must be invoked on the rollout worker's asyncio event loop (matching
    `RolloutManager` and `EpisodeRunner.pause()`). External
    sandbox wall-clock TTLs are unaffected and should be sized for weight-sync
    pauses.
    """
    self._turn_executor.pause()
    with self._state_lock:
      if self._is_done or self._budget_paused_since is not None:
        return
      self._budget_paused_since = self._now()
      deadline, loop = self._budget_deadline, self._budget_loop
    if deadline is not None and loop is not None and not deadline.expired():
      deadline.reschedule(None)

  def resume(self) -> None:
    """Resumes sampler turns and restarts the `episode_timeout_s` clock.

    Must be invoked on the rollout worker's asyncio event loop.
    """
    self._turn_executor.resume()
    with self._state_lock:
      if self._budget_paused_since is None:
        return
      now = self._now()
      self._budget_paused_total_s += now - self._budget_paused_since
      self._budget_paused_since = None
      deadline, loop = self._budget_deadline, self._budget_loop
      start_ts = self._budget_start_ts
      paused_total = self._budget_paused_total_s
    if (
        deadline is not None
        and loop is not None
        and start_ts is not None
        and not deadline.expired()
    ):
      remaining = self._episode_timeout_s - (now - start_ts - paused_total)
      deadline.reschedule(loop.time() + max(0.0, remaining))

  def get_accumulated_token_ids(self) -> list[int]:
    with self._stream_lock:
      if self._stream.num_turns == 0:
        return []
      return [int(tok) for tok in self._stream.build_prompt_tokens()]

  def _cancel_task_once(self, task: asyncio.Task[Any]) -> None:
    """Cancels `task` on the event loop if not already done or cancelling."""
    if not task.done() and task.cancelling() == 0:
      task.cancel()

  def _fire_on_generation_ended_once(self) -> None:
    """Invokes `on_generation_ended` at most once after active turn unwind."""
    with self._state_lock:
      if self._on_generation_ended_fired:
        return
      self._on_generation_ended_fired = True
    if self._on_generation_ended is not None:
      try:
        self._on_generation_ended()
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception(
            "on_generation_ended callback failed for traj_id=%s", self._traj_id
        )

  def _seal_generation_state(
      self,
  ) -> tuple[openai_wire.SessionSealedError | None, asyncio.Task[Any] | None]:
    """Marks generation ended, prepares seal, and flags any active turn task."""
    seal_to_apply: openai_wire.SessionSealedError | None = None
    active_task: asyncio.Task[Any] | None = None
    with self._state_lock:
      if self._terminal_reason is None:
        self._terminal_reason = (
            openai_wire.SessionTerminalReason.GENERATION_ENDED
        )
      if (
          self._sealed_error is None
          and not self._cancelled
          and self._fatal_error is None
      ):
        seal_to_apply = openai_wire.SessionSealedError(
            "Generation ended for this session.",
            terminal_reason=openai_wire.SessionTerminalReason.GENERATION_ENDED,
            code="generation_ended",
        )
        self._sealed_error = seal_to_apply
      self._generation_ended = True
      if (
          self._active_turn_task is not None
          and not self._active_turn_task.done()
      ):
        active_task = self._active_turn_task
    return seal_to_apply, active_task

  def _begin_session_teardown(self, *, mark_cancelled: bool) -> None:
    """Seals, unregisters, cancels active turn or releases idle route/slot.

    When a turn is active, cancels it at most once so its unwind releases the
    sticky DP route and fires `on_generation_ended`. When idle (`active_task is
    None`), immediately releases the sticky DP route and fires
    `on_generation_ended` before runner teardown and detached-task drain so the
    inference concurrency slot is freed immediately.

    Args:
      mark_cancelled: Whether to transition episode state to cancelled first.
    """
    if mark_cancelled:
      self._mark_cancelled_state()
    with self._state_lock:
      if self._teardown_begun:
        return
      self._teardown_begun = True
    seal_to_apply, active_task = self._seal_generation_state()
    if seal_to_apply is not None:
      self._server.seal_session(self._session_id, seal_to_apply)
    cancelled_tasks = self._server.unregister_session(self._session_id)
    with self._state_lock:
      for task in cancelled_tasks:
        if task not in self._pending_detached_tasks:
          self._pending_detached_tasks.append(task)
      if (
          active_task is not None
          and active_task not in self._pending_detached_tasks
      ):
        self._pending_detached_tasks.append(active_task)
    if active_task is not None:
      self._cancel_task_once(active_task)
    else:
      self._turn_executor.release_route()
      self._fire_on_generation_ended_once()

  def cancel(self) -> None:
    """Marks the episode cancelled and aborts active work on the event loop.

    Must be invoked on the rollout worker's asyncio event loop. When the
    episode has already started, terminal store metadata and `is_done=True` are
    finalized by `run_episode()` after detached turns finish draining; before
    `run_episode()` starts, `cancel()` finalizes immediately.
    """
    with self._state_lock:
      if self._is_done:
        return
      self._cancelled = True
      self._terminal_reason = openai_wire.SessionTerminalReason.CANCELLED
      started = self._started
      runner_task = self._runner_task

    if runner_task is not None:
      self._cancel_task_once(runner_task)
    self._begin_session_teardown(mark_cancelled=False)
    if not started:
      self._finish_cancelled()

  def end_generation(self) -> None:
    """Idempotently seals generation, cancels active turns, and releases slot.

    When an `execute_turn()` call is actively in flight, cancels that task and
    defers `on_generation_ended` until the turn unwinds and releases its sticky
    DP route; when idle, releases the route and fires `on_generation_ended`
    synchronously.
    """
    seal_to_apply, active_task = self._seal_generation_state()
    if seal_to_apply is not None:
      self._server.seal_session(self._session_id, seal_to_apply)
    if active_task is not None:
      with self._state_lock:
        if active_task not in self._pending_detached_tasks:
          self._pending_detached_tasks.append(active_task)
      self._cancel_task_once(active_task)
      return
    self._turn_executor.release_route()
    self._fire_on_generation_ended_once()

  def on_fatal_error(self, exc: Exception) -> None:
    """Records a Class B fatal error unless cancelled or generation ended."""
    with self._state_lock:
      if self._cancelled or self._generation_ended:
        return
      if self._fatal_error is None:
        self._fatal_error = exc
      self._terminal_reason = (
          openai_wire.SessionTerminalReason.FATAL_PROTOCOL_ERROR
      )

  def _check_open_for_prepare(self) -> None:
    with self._state_lock:
      if self._cancelled or self._fatal_error is not None:
        raise openai_wire.SessionGoneError(
            f"Session {self._session_id!r} is closed or aborted."
        )
      if self._sealed_error is not None:
        raise self._sealed_error

  def prepare_turn(
      self, parsed_req: openai_wire.ParsedChatCompletionRequest
  ) -> PreparedOpenAITurn:
    """Validates, prefix-matches, and renders one turn off-loop."""
    self._check_open_for_prepare()
    with self._stream_lock:
      if self._stream_finalized:
        raise openai_wire.SessionGoneError(
            f"Session {self._session_id!r} is already finalized."
        )
      turn_idx = self._stream.num_turns
    if turn_idx >= self._max_turns:
      self._seal_and_raise(
          f"Session reached max_turns ({self._max_turns}).",
          terminal_reason=openai_wire.SessionTerminalReason.MAX_STEPS_REACHED,
          code="max_turns_reached",
      )
    if turn_idx == 0:
      return self._prepare_turn0(parsed_req)
    return self._prepare_continuation_turn(parsed_req, turn_idx=turn_idx)

  def _cap_turn_tokens(
      self, req_max: int | None, remaining: int | None
  ) -> int | None:
    """Returns the tightest non-None generation token cap for one turn."""
    caps = [
        c
        for c in (
            self._rollout_config.max_tokens_to_generate,
            req_max,
            remaining,
        )
        if c is not None
    ]
    return min(caps) if caps else None

  def _check_budget_or_seal(self, remaining: int | None, message: str) -> None:
    if remaining is not None and remaining <= 0:
      self._seal_and_raise(
          message,
          terminal_reason=(
              openai_wire.SessionTerminalReason.MAX_CONTEXT_LIMIT_REACHED
          ),
          code="context_limit_reached",
      )

  def _prepare_turn0(
      self, parsed_req: openai_wire.ParsedChatCompletionRequest
  ) -> PreparedOpenAITurn:
    """Renders Turn 0 and enforces prompt and response budget limits."""
    prompt_tokens = _call_renderer(
        lambda: self._renderer.render_turn0(
            parsed_req.messages, tools=parsed_req.tools
        )
    )
    prompt_len = int(prompt_tokens.size)
    if (
        self._max_prompt_length is not None
        and prompt_len > self._max_prompt_length
    ):
      raise openai_wire.SessionFatalError(
          f"Turn-0 prompt length ({prompt_len}) exceeds max_prompt_length"
          f" ({self._max_prompt_length}).",
          http_status=400,
          code="prompt_too_long",
      )
    with self._stream_lock:
      self._check_open_for_prepare()
      if self._stream_finalized:
        raise openai_wire.SessionGoneError(
            f"Session {self._session_id!r} is already finalized."
        )
      remaining = self._stream.remaining_generation_budget()
    self._check_budget_or_seal(
        remaining, "Response token budget exhausted before Turn 0."
    )
    prompt_ro = np.array(prompt_tokens, dtype=np.int32, copy=True)
    prompt_ro.flags.writeable = False
    return PreparedOpenAITurn(
        turn_idx=0,
        parsed_req=parsed_req,
        prompt_token_ids=prompt_ro,
        delta_messages=parsed_req.messages,
        delta_token_ids=None,
        max_generation_steps=self._cap_turn_tokens(
            parsed_req.max_tokens, remaining
        ),
        routed_experts_prompt_start=0,
        expected_prefill_delta=prompt_len,
    )

  def _prepare_continuation_turn(
      self,
      parsed_req: openai_wire.ParsedChatCompletionRequest,
      *,
      turn_idx: int,
  ) -> PreparedOpenAITurn:
    """Checks tools immutability, matches prefix, renders delta, and budgets."""
    with self._stream_lock:
      if self._stream_finalized:
        raise openai_wire.SessionGoneError(
            f"Session {self._session_id!r} is already finalized."
        )
      turn0_tools = self._turn0_tools
      turn0_tools_digest = self._turn0_tools_digest
      history_slots = self._history_slots
      prev_tool_calls = self._prev_tool_calls

    if (
        openai_messages.compute_request_digest((), parsed_req.tools)
        != turn0_tools_digest
    ):
      raise openai_wire.SessionFatalError(
          "Request 'tools' changed mid-session; tools must remain immutable.",
          http_status=422,
          code="tools_changed",
      )
    match = openai_messages.match_history_prefix(
        history_slots,
        parsed_req.messages,
        allow_dropped_replies=self._server_config.allow_dropped_replies,
    )
    if not match.matched:
      with self._state_lock:
        self._prefix_match_attempts += 1
      raise openai_wire.SessionFatalError(
          f"History prefix diverged: {match.mismatch_reason}",
          http_status=422,
          code="prefix_divergence",
      )
    delta_messages = parsed_req.messages[match.delta_start_index :]
    if not delta_messages:
      raise openai_wire.SessionRequestError(
          "Request contains no new messages after matched history prefix.",
          code="empty_delta_messages",
      )
    delta_result = _call_renderer(
        lambda: self._renderer.render_delta_tokens(
            delta_messages,
            prev_tool_calls=prev_tool_calls,
            tools=turn0_tools,
        )
    )
    delta_len = int(delta_result.token_ids.size)
    with self._stream_lock:
      self._check_open_for_prepare()
      if self._stream_finalized:
        raise openai_wire.SessionGoneError(
            f"Session {self._session_id!r} is already finalized."
        )
      remaining = self._stream.remaining_generation_budget(
          extra_tokens=delta_len
      )
      self._check_budget_or_seal(
          remaining,
          f"Response token budget exhausted after Turn {turn_idx} delta"
          f" ({delta_len} tokens).",
      )
      prompt_tokens = np.concatenate(
          [self._stream.build_prompt_tokens(), delta_result.token_ids], axis=0
      )
      routed_start = self._stream.routing.cumulative_routed_tokens
    prompt_tokens.flags.writeable = False
    with self._state_lock:
      self._prefix_match_attempts += 1
      self._prefix_match_hits += 1
    return PreparedOpenAITurn(
        turn_idx=turn_idx,
        parsed_req=parsed_req,
        prompt_token_ids=prompt_tokens,
        delta_messages=delta_messages,
        delta_token_ids=delta_result.token_ids,
        max_generation_steps=self._cap_turn_tokens(
            parsed_req.max_tokens, remaining
        ),
        routed_experts_prompt_start=routed_start,
        expected_prefill_delta=int(prompt_tokens.size) - routed_start,
        rerendered_assistant_count=match.rerendered_assistant_count,
        dropped_assistant_count=match.dropped_assistant_count,
        template_thinking_preserved=delta_result.template_thinking_preserved,
    )

  def _seal_after_commit(
      self,
      message: str,
      *,
      terminal_reason: openai_wire.SessionTerminalReason,
      code: str,
  ) -> None:
    """Seals the session after a turn commits without failing that turn."""
    seal_err = openai_wire.SessionSealedError(
        message, terminal_reason=terminal_reason, code=code
    )
    apply_seal = False
    with self._state_lock:
      if not self._cancelled and self._fatal_error is None:
        if self._terminal_reason is None:
          self._terminal_reason = seal_err.terminal_reason
        if self._sealed_error is None:
          self._sealed_error = seal_err
          apply_seal = True
    if apply_seal:
      self._server.seal_session(self._session_id, seal_err)

  async def _sample_and_postprocess_turn(
      self, prepared: PreparedOpenAITurn
  ) -> tuple[
      np.ndarray,
      np.ndarray,
      sampler_lib.SamplingResponse,
      np.ndarray,
      openai_types.ParsedCompletion,
      router_replay_assembler.EncodedTurnRouting | None,
      int,
  ]:
    """Samples one turn and runs completion parsing + R3 encoding off-loop."""
    turn_result = await self._turn_executor.sample_turn(
        prompt=prepared.prompt_token_ids,
        max_tokens=prepared.max_generation_steps,
        turn_idx=prepared.turn_idx,
        attempt=0,
        routed_experts_prompt_start=prepared.routed_experts_prompt_start,
    )
    resp = turn_result.response
    if resp.error is not None:
      raise RuntimeError(
          f"Sampler returned error ({resp.error.error_type}):"
          f" {resp.error.message}"
      )
    echoed_prompt = packing.as_token_ids(resp.prompt_token_ids)
    if not np.array_equal(echoed_prompt, prepared.prompt_token_ids):
      raise ValueError(
          f"Turn {prepared.turn_idx} echoed prompt (len {echoed_prompt.size})"
          " differs from prepared prompt (len"
          f" {prepared.prompt_token_ids.size})."
      )
    sampled_tokens = packing.as_token_ids(resp.token_ids)
    with self._stream_lock:
      _validate_turn_routed_experts(
          resp.routed_experts,
          stream=self._stream,
          expected_prefill=prepared.expected_prefill_delta,
          n_sampled=int(sampled_tokens.size),
          excludes_last_token=self._sampler.routed_experts_excludes_last_token,
          turn_idx=prepared.turn_idx,
      )
    executor = (
        self._executor if self._executor is not None else self._server.executor
    )
    (
        missing_close,
        parsed_completion,
        encoded_routing,
    ) = await asyncio.get_running_loop().run_in_executor(
        executor,
        functools.partial(
            self._postprocess_turn_offloop,
            prepared=prepared,
            sampled_tokens=sampled_tokens,
            raw_routed=resp.routed_experts,
        ),
    )
    return (
        echoed_prompt,
        sampled_tokens,
        resp,
        missing_close,
        parsed_completion,
        encoded_routing,
        turn_result.policy_version,
    )

  def _begin_active_turn(self, cur_task: asyncio.Task[Any] | None) -> None:
    """Validates session liveness and registers `cur_task` as the active turn."""
    with self._state_lock:
      if self._cancelled:
        raise asyncio.CancelledError(
            f"Session {self._session_id!r} was cancelled before sampling."
        )
      if self._sealed_error is not None:
        raise self._sealed_error
      if self._fatal_error is not None:
        raise self._fatal_error
      self._active_turn_task = cur_task

  def _finish_active_turn(self, cur_task: asyncio.Task[Any] | None) -> None:
    """Clears `cur_task` and triggers deferred route/slot release if ended."""
    with self._state_lock:
      if self._active_turn_task is cur_task:
        self._active_turn_task = None
      should_release = self._generation_ended or self._cancelled
    if should_release:
      self._turn_executor.release_route()
      self._fire_on_generation_ended_once()

  def _maybe_seal_context_limit_after_commit(
      self,
      *,
      turn_idx: int,
      finish_reason: openai_types.FinishReason,
  ) -> None:
    """Seals the session if a truncated turn exhausted `max_response_length`."""
    if (
        finish_reason == "length"
        and self._max_response_length is not None
        and self._stream.response_token_count >= self._max_response_length
    ):
      self._seal_after_commit(
          f"Response token budget reached after Turn {turn_idx}"
          f" ({self._stream.response_token_count}/"
          f"{self._max_response_length} tokens).",
          terminal_reason=(
              openai_wire.SessionTerminalReason.MAX_CONTEXT_LIMIT_REACHED
          ),
          code="context_limit_reached",
      )

  async def execute_turn(
      self, prepared: PreparedOpenAITurn
  ) -> openai_wire.WireTurnResult:
    """Samples one prepared turn, post-processes off-loop, and commits atomically."""
    cur_task = asyncio.current_task()
    self._begin_active_turn(cur_task)
    try:
      try:
        (
            echoed_prompt,
            sampled_tokens,
            resp,
            missing_close,
            parsed_completion,
            encoded_routing,
            policy_version,
        ) = await self._sample_and_postprocess_turn(prepared)
      except asyncio.CancelledError:
        with self._state_lock:
          seal_cancelled = (
              self._generation_ended
              and not self._cancelled
              and self._sealed_error is not None
          )
          sealed_err = self._sealed_error
        if seal_cancelled and sealed_err is not None:
          raise sealed_err from None
        raise

      try:
        committed, cur_step, prev_step = self._commit_turn_atomic(
            prepared,
            echoed_prompt,
            sampled_tokens,
            resp,
            missing_close,
            parsed_completion,
            encoded_routing,
            policy_version,
        )
      except Exception as exc:
        if not isinstance(
            exc, (openai_wire.SessionSealedError, openai_wire.SessionGoneError)
        ):
          self.on_fatal_error(exc)
        raise

      self._persist_committed_turn_steps(
          prepared.turn_idx,
          committed,
          cur_step,
          prev_step,
          policy_version,
      )
      self._maybe_seal_context_limit_after_commit(
          turn_idx=prepared.turn_idx,
          finish_reason=parsed_completion.finish_reason,
      )
      return openai_wire.WireTurnResult(
          completion_id=f"chatcmpl-{uuid.uuid4().hex}",
          created=int(time.time()),
          model=self._server_config.served_model_name,
          completion=parsed_completion,
          usage=openai_wire.ChatCompletionUsage(
              prompt_tokens=int(echoed_prompt.size),
              completion_tokens=int(sampled_tokens.size),
          ),
      )
    finally:
      self._finish_active_turn(cur_task)

  def _postprocess_turn_offloop(
      self,
      *,
      prepared: PreparedOpenAITurn,
      sampled_tokens: np.ndarray,
      raw_routed: np.ndarray | None,
  ) -> tuple[
      np.ndarray,
      openai_types.ParsedCompletion,
      router_replay_assembler.EncodedTurnRouting | None,
  ]:
    """Computes missing close tokens, wire parsing, and R3 encoding off-loop."""
    with self._stream_lock:
      encoded = (
          self._stream.routing.encode_pure(raw_routed)
          if raw_routed is not None
          else None
      )
    return (
        self._renderer.compute_missing_close_tokens(sampled_tokens),
        self._renderer.parse_completion(
            sampled_tokens,
            turn_idx=prepared.turn_idx,
            max_generation_steps=prepared.max_generation_steps,
            stop_strings=None,
            tools_enabled=prepared.parsed_req.tools_enabled,
            tools_for_vllm=prepared.parsed_req.tools,
        ),
        encoded,
    )

  def _commit_turn_atomic(
      self,
      prepared: PreparedOpenAITurn,
      echoed_prompt: np.ndarray,
      sampled_tokens: np.ndarray,
      resp: sampler_lib.SamplingResponse,
      missing_close: np.ndarray,
      parsed: openai_types.ParsedCompletion,
      encoded_routing: router_replay_assembler.EncodedTurnRouting | None,
      policy_version: int,
  ) -> tuple[
      tito_stream.CommittedTurn, agent_types.Step, agent_types.Step | None
  ]:
    """Synchronously and atomically commits one turn to stream and history."""
    with self._stream_lock:
      with self._state_lock:
        if self._cancelled or self._fatal_error is not None:
          raise openai_wire.SessionGoneError(
              f"Session {self._session_id!r} was closed or aborted before"
              " commit."
          )
        if self._sealed_error is not None:
          raise self._sealed_error

      prev_step: agent_types.Step | None = None
      env_masks: np.ndarray | None = None
      if prepared.turn_idx > 0:
        assert prepared.delta_token_ids is not None
        env_masks = np.zeros(prepared.delta_token_ids.shape, dtype=np.int32)
        committed = self._stream.commit_env_and_turn(
            env_tokens=prepared.delta_token_ids,
            env_masks=env_masks,
            echoed_prompt_tokens=echoed_prompt,
            echoed_prompt_length=int(echoed_prompt.size),
            sampled_token_ids=sampled_tokens,
            missing_close_token_ids=missing_close,
            sampled_logprobs=resp.logprobs,
            topk_token_ids=resp.topk_token_ids,
            topk_logprobs=resp.topk_logprobs,
            encoded_routing=encoded_routing,
            policy_version=policy_version,
        )
      else:
        committed = self._stream.commit_turn(
            plan=self._stream.plan_turn(),
            echoed_prompt_tokens=echoed_prompt,
            echoed_prompt_length=int(echoed_prompt.size),
            sampled_token_ids=sampled_tokens,
            missing_close_token_ids=missing_close,
            sampled_logprobs=resp.logprobs,
            topk_token_ids=resp.topk_token_ids,
            topk_logprobs=resp.topk_logprobs,
            encoded_routing=encoded_routing,
            policy_version=policy_version,
        )

      if prepared.turn_idx == 0:
        self._turn0_tools = prepared.parsed_req.tools
        self._turn0_tools_digest = openai_messages.compute_request_digest(
            (), prepared.parsed_req.tools
        )
      else:
        prev_step = self._steps[-1]
        prev_step.observation = "\n".join(
            str(m["content"]) for m in prepared.delta_messages
        )
        prev_step.env_tokens = prepared.delta_token_ids
        prev_step.env_masks = env_masks

      self._history_slots = (
          *openai_messages.append_history_slots(
              self._history_slots, prepared.delta_messages
          ),
          openai_messages.build_assistant_history_slot(parsed),
      )
      self._prev_tool_calls = parsed.tool_calls
      self._last_finish_reason = parsed.finish_reason
      self._conversation_text.extend(
          {"role": str(m["role"]), "content": str(m["content"])}
          for m in prepared.delta_messages
      )
      self._conversation_text.append(
          {"role": "assistant", "content": parsed.raw_decoded_text}
      )
      self._rerendered_replies_count = max(
          self._rerendered_replies_count, prepared.rerendered_assistant_count
      )
      self._dropped_replies_count = max(
          self._dropped_replies_count, prepared.dropped_assistant_count
      )
      if prepared.template_thinking_preserved:
        self._template_thinking_preserved = True

      action = None
      if parsed.tool_calls:
        action = agent_types.Action(
            action=[tc.to_openai_dict() for tc in parsed.tool_calls]
        )
      cur_step = agent_types.Step(
          model_response=parsed.raw_decoded_text,
          thought=parsed.reasoning_content or "",
          action=action,
          assistant_tokens=committed.assistant_tokens,
          assistant_masks=committed.assistant_masks,
          logprobs=committed.logprobs,
          topk_token_ids=committed.topk_token_ids,
          topk_logprobs=committed.topk_logprobs,
          info={"policy_version": policy_version},
      )
      self._steps.append(cur_step)
      return committed, cur_step, prev_step

  async def run_episode(
      self,
  ) -> agent_types.TrajectoryItem | trajectory_lib.TrajectoryError:
    """Runs the session end-to-end and returns `TrajectoryItem` or error."""
    with self._state_lock:
      if self._started:
        raise RuntimeError(
            "OpenAISessionDriver.run_episode() already started for"
            f" {self._traj_id!r}."
        )
      self._started = True
      pre_cancelled = self._cancelled

    if pre_cancelled:
      self.end_generation()
      self._finish_cancelled()
      raise asyncio.CancelledError(f"Episode {self._traj_id!r} was cancelled.")

    try:
      api_key = secrets.token_urlsafe(32)
      base_url = self._server.register_session(
          session_id=self._session_id, api_key=api_key, handler=self
      )
      endpoint = session_runner.SessionEndpoint(
          base_url=base_url,
          model=self._server_config.served_model_name,
          api_key=api_key,
          session_id=self._session_id,
          get_terminal_reason=self.get_terminal_reason,
          end_generation=self.end_generation,
      )
      outcome, runner_exc = await self._run_with_timeout(endpoint)
    except asyncio.CancelledError:
      await self._abort_cancelled_cleanup()
      raise
    except BaseException:
      await self._abort_failed_cleanup()
      raise

    try:
      await self._cleanup_session_resources()
    except asyncio.CancelledError:
      self._mark_cancelled_state()
      self._finish_cancelled()
      raise
    except BaseException:
      self._finish_failed_state()
      raise
    return self._resolve_and_finalize(outcome=outcome, runner_exc=runner_exc)

  def _mark_cancelled_state(self) -> None:
    with self._state_lock:
      self._cancelled = True
      self._terminal_reason = openai_wire.SessionTerminalReason.CANCELLED

  async def _abort_cancelled_cleanup(self) -> None:
    self._mark_cancelled_state()
    try:
      await self._cleanup_session_resources()
    finally:
      self._finish_cancelled()

  async def _abort_failed_cleanup(self) -> None:
    try:
      await self._cleanup_session_resources()
    finally:
      self._finish_failed_state()

  def _finish_failed_state(self) -> None:
    self._persist_terminal_metadata(
        status=agent_types.TrajectoryStatus.FAILED, reward=None, masked_out=None
    )
    self._trajectory_store = None
    self._mark_done()

  def _resolve_and_finalize(
      self,
      *,
      outcome: Any,
      runner_exc: Exception | None,
  ) -> agent_types.TrajectoryItem | trajectory_lib.TrajectoryError:
    """Maps post-run state to `TrajectoryItem`, `TrajectoryError`, or cancel."""
    with self._state_lock:
      was_cancelled = self._cancelled
      terminal_reason = self._terminal_reason
      fatal_error = self._fatal_error

    if was_cancelled:
      self._finish_cancelled()
      raise asyncio.CancelledError(f"Episode {self._traj_id!r} was cancelled.")

    has_outcome = isinstance(outcome, session_runner.SessionOutcome)
    if fatal_error is not None and (runner_exc is not None or not has_outcome):
      err_msg = (
          str(fatal_error).strip()
          or f"Session aborted with {type(fatal_error).__name__}."
      )
      return self._finalize_error(
          type(fatal_error).__name__, err_msg, outcome=None
      )
    if runner_exc is not None:
      msg = (
          str(runner_exc).strip()
          or f"Session runner raised {type(runner_exc).__name__}."
      )
      return self._finalize_error(type(runner_exc).__name__, msg, outcome=None)
    if not has_outcome:
      return self._finalize_error(
          "TypeError",
          "AgentSessionRunner.run() must return a SessionOutcome, got"
          f" {type(outcome).__name__}.",
          outcome=None,
      )

    try:
      res = session_runner.resolve_session_outcome(
          outcome=outcome,
          terminal_reason=terminal_reason,
          committed_turns=self._stream.num_turns,
          runner_provides_reward=self._server_config.runner_provides_reward,
          fatal_error=fatal_error,
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return self._finalize_error(type(exc).__name__, str(exc), outcome=None)

    if isinstance(res, session_runner.ErrorResolution):
      return self._finalize_error(
          res.error_type, res.error_message, outcome=outcome
      )
    return self._finalize_trajectory(res.status, res.reward, outcome)

  def _is_outer_cancel(self) -> bool:
    cur_task = asyncio.current_task()
    with self._state_lock:
      is_cancelled = self._cancelled
    return is_cancelled or (cur_task is not None and cur_task.cancelling() > 0)

  async def _await_runner_under_budget(
      self, runner_task: asyncio.Task[session_runner.SessionOutcome]
  ) -> bool:
    """Awaits `runner_task` under a pause-aware timeout; returns if timed out."""
    now = self._now()
    with self._state_lock:
      self._budget_start_ts = now
      self._budget_paused_total_s = 0.0
      if self._budget_paused_since is not None:
        self._budget_paused_since = now
      self._budget_loop = asyncio.get_running_loop()

    try:
      async with asyncio.timeout(self._episode_timeout_s) as deadline:
        with self._state_lock:
          self._budget_deadline = deadline
          already_paused = self._budget_paused_since is not None
        if already_paused:
          deadline.reschedule(None)
        await asyncio.wait({runner_task})
      return False
    except TimeoutError:
      return True
    finally:
      with self._state_lock:
        self._budget_deadline = None
        self._budget_loop = None

  async def _run_with_timeout(
      self, endpoint: session_runner.SessionEndpoint
  ) -> tuple[Any, Exception | None]:
    """Runs `runner.run(...)` under a pause-aware timeout with bounded teardown."""
    runner_task = asyncio.create_task(
        self._runner.run(
            request=self._request,
            endpoint=endpoint,
            episode_timeout_s=self._episode_timeout_s,
            teardown_timeout_s=self._server_config.teardown_timeout_s,
        )
    )
    with self._state_lock:
      self._runner_task = runner_task

    try:
      try:
        timed_out = await self._await_runner_under_budget(runner_task)
      except asyncio.CancelledError:
        self._begin_session_teardown(mark_cancelled=True)
        await self._cancel_runner_task(runner_task)
        raise

      if timed_out:
        self._begin_session_teardown(mark_cancelled=False)
        await self._cancel_runner_task(runner_task)
        timeout_outcome = session_runner.SessionOutcome(
            exit_reason=session_runner.RunnerExitReason.TIMEOUT
        )
        return timeout_outcome, None

      if runner_task.cancelled():
        if self._is_outer_cancel():
          raise asyncio.CancelledError(
              f"Episode {self._traj_id!r} was cancelled."
          )
        return None, RuntimeError(
            "Session runner exited via internal CancelledError."
        )
      try:
        return runner_task.result(), None
      except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.exception(
            "AgentSessionRunner.run() raised for traj_id=%s", self._traj_id
        )
        return None, exc
    finally:
      with self._state_lock:
        if self._runner_task is runner_task:
          self._runner_task = None

  async def _cancel_runner_task(
      self, runner_task: asyncio.Task[session_runner.SessionOutcome]
  ) -> None:
    """Cancels `runner_task` at most once and awaits bounded teardown."""
    self._cancel_task_once(runner_task)
    try:
      done, _ = await asyncio.wait(
          {runner_task}, timeout=self._server_config.teardown_timeout_s
      )
      if done and not runner_task.cancelled():
        if (exc := runner_task.exception()) is not None:
          logging.warning(
              "Runner teardown raised for traj_id=%s",
              self._traj_id,
              exc_info=exc,
          )
    finally:
      if not runner_task.done():
        logging.warning(
            "Session runner for traj_id=%s outlived teardown_timeout_s=%.2fs;"
            " abandoning detached task.",
            self._traj_id,
            self._server_config.teardown_timeout_s,
        )
        runner_task.add_done_callback(
            functools.partial(
                _consume_runner_task_exception, traj_id=self._traj_id
            )
        )

  async def _drain_detached_tasks_shielded(
      self, tasks: list[asyncio.Task[Any]]
  ) -> None:
    """Drains detached turn tasks within `teardown_timeout_s`, surviving cancel."""
    pending: set[asyncio.Task[Any]] = {t for t in tasks if not t.done()}
    if not pending:
      return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + self._server_config.teardown_timeout_s
    outer_cancelled = False
    while pending:
      remaining = deadline - loop.time()
      if remaining <= 0.0:
        logging.warning(
            "Detached OpenAI turn tasks for traj_id=%s outlived"
            " teardown_timeout_s=%.2fs; abandoning %d task(s).",
            self._traj_id,
            self._server_config.teardown_timeout_s,
            len(pending),
        )
        break
      try:
        _, pending = await asyncio.wait(pending, timeout=remaining)
      except asyncio.CancelledError:
        outer_cancelled = True
    if outer_cancelled:
      raise asyncio.CancelledError(
          f"Episode {self._traj_id!r} cancelled during detached-task drain."
      )

  async def _cleanup_session_resources(self) -> None:
    """Seals generation, unregisters session, drains turns, then releases slot."""
    try:
      self._begin_session_teardown(mark_cancelled=False)
      with self._state_lock:
        tasks = list(self._pending_detached_tasks)
        self._pending_detached_tasks.clear()
      await self._drain_detached_tasks_shielded(tasks)
    finally:
      self._turn_executor.release_route()
      self._fire_on_generation_ended_once()

  def _finalize_trajectory(
      self,
      status: agent_types.TrajectoryStatus,
      reward: float,
      outcome: session_runner.SessionOutcome,
  ) -> agent_types.TrajectoryItem | trajectory_lib.TrajectoryError:
    """Finalizes Token-mode tensors with leak protection."""
    try:
      with self._stream_lock:
        self._stream_finalized = True
        tensors = self._stream.finalize(status=status)
        last_finish_reason = self._last_finish_reason
      with self._state_lock:
        attempts, hits = self._prefix_match_attempts, self._prefix_match_hits
      session_metrics = {
          **outcome.metrics,
          "tito_prefix_hit_rate": (
              float(hits) / float(attempts) if attempts > 0 else 1.0
          ),
          "rerendered_replies_total": float(self._rerendered_replies_count),
          "dropped_replies_total": float(self._dropped_replies_count),
          "pause_wait_seconds": float(self._turn_executor.pause_wait_s),
          "sampler_time_s": float(self._turn_executor.sampler_time_s),
      }
      rl_traj: dict[str, Any] = {
          "conversation_text": list(self._conversation_text),
          "prompt_tokens": tensors.prompt_tokens,
          "conversation_tokens": tensors.conversation_tokens,
          "conversation_masks": tensors.conversation_masks,
          "assistant_turn_lengths": tensors.assistant_turn_lengths,
          "status": status.name,
          "trajectory_reward": float(reward),
          "env_time": {
              "reset_latency": 0.0,
              "step_latency": [],
              "close_latency": 0.0,
          },
          "reward_time": {"reward_latency": 0.0},
          "old_logprobs": (
              tensors.old_logprobs
              if self._rollout_config.return_logprobs
              else None
          ),
          "old_topk_token_ids": tensors.old_topk_token_ids,
          "old_topk_logprobs": tensors.old_topk_logprobs,
          "routed_experts": tensors.routed_experts,
          "policy_versions": tensors.policy_versions,
          "original_input": self._request.prompt,
          "group_id": self._request.metadata.get("group_id"),
          "sampler_time_s": self._turn_executor.sampler_time_s,
          "session_metrics": session_metrics,
      }
      if tensors.prompt_length is not None:
        rl_traj["prompt_length"] = tensors.prompt_length

      metadata = {
          **self._base_item_metadata(),
          "status": status.name,
          "session_diagnostics": dict(outcome.diagnostics),
          "template_thinking_preserved": self._template_thinking_preserved,
      }
      _annotate_response_budget(
          traj_id=self._traj_id,
          conversation_tokens=tensors.conversation_tokens,
          last_finish_reason=last_finish_reason,
          max_response_length=self._max_response_length,
          metadata=metadata,
      )
      item = agent_types.TrajectoryItem(
          prompt_id=self._request.prompt_id,
          group_index=self._request.group_index,
          start_step=0,
          traj=rl_traj,
          metadata=metadata,
      )
      self._persist_terminal_metadata(
          status=status, reward=reward, masked_out=tensors.masked_out
      )
      self._trajectory_store = None
      self._mark_done()
      return item
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logging.exception(
          "Failed to finalize trajectory for traj_id=%s", self._traj_id
      )
      msg = (
          str(exc).strip()
          or f"Trajectory finalization raised {type(exc).__name__}."
      )
      return self._finalize_error(type(exc).__name__, msg, outcome=outcome)
    except BaseException:
      self._finish_failed_state()
      raise

  def _finalize_error(
      self,
      error_type: str,
      error_message: str,
      *,
      outcome: session_runner.SessionOutcome | None,
  ) -> trajectory_lib.TrajectoryError:
    """Emits a structured `TrajectoryError` and marks terminal store FAILED."""
    meta = self._base_item_metadata()
    meta["policy_version"] = int(self._request.target_policy_version)
    if outcome is not None and outcome.diagnostics:
      meta["session_diagnostics"] = dict(outcome.diagnostics)
    self._persist_terminal_metadata(
        status=agent_types.TrajectoryStatus.FAILED, reward=None, masked_out=None
    )
    self._trajectory_store = None
    self._mark_done()
    return trajectory_lib.TrajectoryError(
        trajectory_id=self._traj_id,
        prompt_id=self._request.prompt_id,
        error_message=error_message,
        error_type=error_type,
        metadata=meta,
    )

  def _base_item_metadata(self) -> dict[str, Any]:
    meta: dict[str, Any] = dict(self._request.metadata)
    meta.pop("env_config", None)
    meta["prompt_id"] = self._request.prompt_id
    meta["group_index"] = self._request.group_index
    return meta

  def _finish_cancelled(self) -> None:
    self._persist_terminal_metadata(
        status=agent_types.TrajectoryStatus.CANCELLED,
        reward=None,
        masked_out=None,
    )
    self._trajectory_store = None
    self._mark_done()

  def _seal_and_raise(
      self,
      message: str,
      *,
      terminal_reason: openai_wire.SessionTerminalReason,
      code: str,
  ) -> None:
    """Records a Class A seal on this session and raises `SessionSealedError`."""
    seal_err = openai_wire.SessionSealedError(
        message, terminal_reason=terminal_reason, code=code
    )
    with self._state_lock:
      if self._terminal_reason is None:
        self._terminal_reason = seal_err.terminal_reason
      if self._sealed_error is None:
        self._sealed_error = seal_err
    raise seal_err

  def _mark_done(self) -> None:
    with self._state_lock:
      self._is_done = True

  def _init_store_metadata(self) -> None:
    """Initializes ATIF `TunixTrajectoryMetadata` for live store writes."""
    cfg = self._rollout_config
    try:
      self._store_metadata = converter_lib.create_trajectory_metadata(
          self._traj_id,
          self._request,
          agent=trajectory_lib.Agent(
              name=self._server_config.runner_name, version="1.0"
          ),
          target_policy_versions=[self._request.target_policy_version],
          hyperparams={
              "temperature": cfg.temperature,
              "top_p": cfg.top_p,
              "top_k": cfg.top_k,
              "max_tokens_to_generate": cfg.max_tokens_to_generate,
          },
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to create trajectory metadata for %s.",
          self._traj_id,
          exc_info=True,
      )

  def _persist_committed_turn_steps(
      self,
      turn_idx: int,
      committed: tito_stream.CommittedTurn,
      cur_step: agent_types.Step,
      prev_step: agent_types.Step | None,
      policy_version: int,
  ) -> None:
    """Persists step records to `TrajectoryWriter` strictly after commit."""
    store, meta = self._trajectory_store, self._store_metadata
    if store is None or meta is None:
      return
    try:
      converter_lib.update_trajectory_metadata(
          metadata=meta, policy_version=policy_version
      )
      if turn_idx == 0:
        user_msg = next(
            (
                m["content"]
                for m in self._conversation_text
                if m["role"] == "user"
            ),
            "",
        )
        pt, pl = committed.prompt_tokens, committed.prompt_length
        prompt_ids = (
            packing.unpad_prompt(pt, pl)
            if pt is not None and pl is not None
            else None
        )
        store.add_step(
            trajectory_lib.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message=user_msg,
                env_tokens=prompt_ids,
            ),
            meta,
        )
      elif prev_step is not None:
        env_step = converter_lib.create_env_step(
            prev_step, tunix_step_id=turn_idx - 1
        )
        if env_step is not None:
          store.add_step(env_step, meta)

      prefill_rows, prefill_start, prefill_num_context = None, None, None
      if (
          committed.routing is not None
          and self._rollout_config.store_routed_experts
      ):
        prefill_rows, prefill_start, prefill_num_context = (
            committed.routing.prefill_record
        )
      agent_step = converter_lib.create_agent_step(
          cur_step,
          tunix_step_id=turn_idx,
          policy_version=policy_version,
          prefill_routed_experts=prefill_rows,
          prefill_start=prefill_start,
          prefill_num_context=prefill_num_context,
      )
      if agent_step is not None:
        store.add_step(agent_step, meta)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to persist committed turn %d for %s.",
          turn_idx,
          self._traj_id,
          exc_info=True,
      )

  def _persist_terminal_metadata(
      self,
      *,
      status: agent_types.TrajectoryStatus,
      reward: float | None,
      masked_out: bool | None,
  ) -> None:
    """Persists final episode status, reward, and metrics to `TrajectoryWriter`."""
    store, meta = self._trajectory_store, self._store_metadata
    if store is None or meta is None:
      return
    try:
      if reward is not None and self._steps:
        last_step = self._steps[-1]
        last_step.reward = float(reward)
        last_step.done = True
        running_return = 0.0
        for step in reversed(self._steps):
          running_return += step.reward
          step.mc_return = running_return
        term_env_step = converter_lib.create_env_step(
            last_step, tunix_step_id=len(self._steps) - 1
        )
        if term_env_step is not None:
          store.add_step(term_env_step, meta)
      prompt_toks = (
          self._stream.prompt_tokens
          if self._stream.prompt_tokens is not None
          else []
      )
      traj_snapshot = agent_types.Trajectory(
          task=self._request.prompt,
          steps=self._steps,
          reward=float(reward) if reward is not None else 0.0,
          status=status,
          masked_out=masked_out,
          prompt_tokens=prompt_toks,
          prompt_length=self._stream.prompt_length,
      )
      final_metrics = converter_lib.compute_final_metrics(traj_snapshot)
      meta.status = status.name
      if reward is not None:
        meta.total_reward = float(reward)
      if masked_out is not None:
        meta.masked_out = masked_out
      if final_metrics is not None:
        meta.final_metrics = final_metrics
      store.update_metadata(meta)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to update terminal metadata for %s.",
          self._traj_id,
          exc_info=True,
      )
