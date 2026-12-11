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
from tunix.rl.infra.worker import staging_buffer as staging_buffer_lib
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
    stop: Optional tuple of custom stop strings for this turn.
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
  stop: tuple[str, ...] | None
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
    last_sampled_token_id: int | None,
    max_response_length: int | None,
    eos_ids: frozenset[int],
    metadata: dict[str, Any],
) -> None:
  """Annotates `raw_length` and `clipped` from `last_sampled_token_id`."""
  if max_response_length is None or max_response_length <= 0 or not eos_ids:
    logging.log_first_n(
        logging.WARNING,
        "Skipping clipped/raw_length for %s: budget=%r, eos_count=%d.",
        1,
        traj_id,
        max_response_length,
        len(eos_ids),
    )
    return
  raw_len = int(conversation_tokens.size)
  stopped_on_eos = (
      0 < raw_len <= max_response_length
      and last_sampled_token_id is not None
      and last_sampled_token_id in eos_ids
  )
  metadata["raw_length"] = min(raw_len, max_response_length)
  metadata["clipped"] = raw_len >= max_response_length and not stopped_on_eos


def _consume_runner_task_exception(
    task: asyncio.Task[session_runner.SessionOutcome], *, traj_id: str
) -> None:
  """Logs and consumes exceptions if a runner outlives `teardown_timeout_s`."""
  if not task.cancelled() and (exc := task.exception()) is not None:
    logging.warning(
        "Detached runner raised after teardown for traj_id=%s: %r", traj_id, exc
    )


def _opt_pos_int(name: str, *candidates: int | None) -> int | None:
  val = next((v for v in candidates if v is not None), None)
  if val is None:
    return None
  return openai_wire.require_int(val, name, min_value=1)


def _resolve_driver_bounds(
    request: datatypes.RolloutRequest,
    rollout_config: common_configs.RolloutConfig,
    server_config: openai_wire.OpenAIServerConfig,
    *,
    max_turns: int | None,
    max_prompt_length: int | None,
    max_response_length: int | None,
    episode_timeout_s: float | None,
) -> tuple[int, int | None, int | None, float]:
  """Resolves and validates episode turn, token, and timeout bounds."""
  if max_turns is not None:
    eff_turns = openai_wire.require_int(max_turns, "max_turns", min_value=1)
  elif request.max_turns is not None:
    eff_turns = min(
        server_config.max_turns,
        openai_wire.require_int(
            request.max_turns, "request.max_turns", min_value=1
        ),
    )
  else:
    eff_turns = server_config.max_turns

  staged_prompt_cap = (
      rollout_config.max_prompt_length if request.stage_routed_experts else None
  )
  eff_prompt = _opt_pos_int(
      "max_prompt_length", max_prompt_length, staged_prompt_cap
  )
  eff_resp = _opt_pos_int(
      "max_response_length",
      max_response_length,
      request.max_response_length,
      rollout_config.max_response_length,
  )
  raw_timeout = (
      episode_timeout_s
      if episode_timeout_s is not None
      else rollout_config.episode_timeout
  )
  eff_timeout = openai_wire.require_positive_finite_float(
      raw_timeout, "episode_timeout_s"
  )
  return eff_turns, eff_prompt, eff_resp, eff_timeout


class OpenAISessionDriver:
  """Drives one agentic RL episode over an in-process OpenAI HTTP session.

  Implements `RolloutEpisodeDriver` for `RolloutManager` and
  `RLSessionHandler[PreparedOpenAITurn]` for `OpenAIRolloutServer`. The driver's
  `episode_timeout_s` countdown suspends while `pause()` is active (matching
  `TrajectoryCollectorEngine`); external sandbox wall-clock TTLs should still be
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
      server_config: openai_wire.OpenAIServerConfig,
      policy_version_fn: Callable[[], int] | None = None,
      trajectory_store: (
          store_lib.TrajectoryWriter[trajectory_lib.TunixTrajectoryMetadata]
          | None
      ) = None,
      staging_buffer: staging_buffer_lib.RolloutStagingBuffer | None = None,
      staging_reservation: staging_buffer_lib.StagingReservation | None = None,
      on_generation_ended: Callable[[], None] | None = None,
      max_turns: int | None = None,
      max_prompt_length: int | None = None,
      max_response_length: int | None = None,
      episode_timeout_s: float | None = None,
      executor: concurrent.futures.Executor | None = None,
      clock: Callable[[], float] | None = None,
      pause_clock: Callable[[], float] | None = None,
  ) -> None:
    """Initializes the per-episode OpenAI TITO session driver.

    Args:
      traj_id: Non-empty trajectory identifier for this episode.
      request: Typed rollout request carrying prompt, metadata, and overrides.
      sampler: Backing `Sampler` invoked through `SamplerTurnExecutor`.
      renderer: `HfJinjaChatRenderer` used for Turn-0/delta tokenization and
        completion parsing.
      server: `OpenAIRolloutServer` running in `RL_SESSION` mode.
      runner: `AgentSessionRunner` driving the external harness and verifier.
      rollout_config: Rollout configuration for generation caps, EOS tokens,
        overlong filtering, and MoE routing encoding.
      server_config: OpenAI server configuration in `RL_SESSION` mode.
      policy_version_fn: Optional callable returning the live policy version.
      trajectory_store: Optional `TrajectoryWriter` for live step persistence.
      staging_buffer: Optional `RolloutStagingBuffer` for MoE `routed_experts`.
      staging_reservation: Optional pre-acquired `StagingReservation` owned by
        this driver; staged on successful finalization or cancelled on error,
        cancellation, or registration failure.
      on_generation_ended: Optional zero-arg callback invoked at most once when
        `end_generation()` runs (including cancel and pre-start cancel paths).
      max_turns: Optional explicit turn cap; overrides `min(server_config,
        request.max_turns)`.
      max_prompt_length: Optional explicit Turn-0 prompt token cap. When `None`,
        enforces `rollout_config.max_prompt_length` only if
        `request.stage_routed_experts` is `True` (matching `RolloutManager` so
        dense recipes are not clipped by `RolloutConfig`'s default).
      max_response_length: Optional cumulative response token cap; precedence is
        constructor > `request.max_response_length` >
        `rollout_config.max_response_length`.
      episode_timeout_s: Optional episode timeout in seconds; defaults to
        `rollout_config.episode_timeout` and suspends while paused.
      executor: Optional `Executor` for off-loop completion parsing and R3
        encoding; `None` uses the event loop's default thread pool.
      clock: Optional monotonic clock hook for `sampler_time_s` accounting.
      pause_clock: Optional monotonic clock hook for `pause_wait_s` accounting.

    Raises:
      ValueError: If `traj_id` is empty, `server` or `server_config` is not in
        `RL_SESSION` mode, `staging_reservation` is given without
        `staging_buffer`, or any numeric bound is invalid.
      TypeError: If `on_generation_ended` is non-`None` and not callable.
    """
    if not isinstance(traj_id, str) or not traj_id.strip():
      raise ValueError(f"traj_id must be a non-empty str, got {traj_id!r}.")
    for label, mode in (
        ("server_config", server_config.mode),
        ("server", server.mode),
    ):
      if mode != openai_wire.OpenAIServerMode.RL_SESSION:
        raise ValueError(
            f"OpenAISessionDriver requires {label}.mode=RL_SESSION, got"
            f" {mode.value!r}."
        )
    if staging_reservation is not None and staging_buffer is None:
      raise ValueError(
          "staging_buffer is required when staging_reservation is provided."
      )
    if on_generation_ended is not None and not callable(on_generation_ended):
      raise TypeError(
          "on_generation_ended must be callable or None, got"
          f" {type(on_generation_ended).__name__}."
      )

    self._traj_id = traj_id
    self._request = request
    self._sampler = sampler
    self._renderer = renderer
    self._server = server
    self._runner = runner
    self._rollout_config = rollout_config
    self._server_config = server_config
    self._trajectory_store = trajectory_store
    self._staging_buffer = staging_buffer
    self._staging_reservation = staging_reservation
    self._on_generation_ended = on_generation_ended
    self._executor = executor

    (
        self._max_turns,
        self._max_prompt_length,
        self._max_response_length,
        self._episode_timeout_s,
    ) = _resolve_driver_bounds(
        request,
        rollout_config,
        server_config,
        max_turns=max_turns,
        max_prompt_length=max_prompt_length,
        max_response_length=max_response_length,
        episode_timeout_s=episode_timeout_s,
    )
    self._eos_ids: frozenset[int] = (
        frozenset(int(tok) for tok in rollout_config.eos_tokens)
        if rollout_config.eos_tokens
        else renderer.eos_token_ids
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
        pause_clock=pause_clock,
    )
    self._stream = tito_stream.TitoTokenStream(
        max_response_length=self._max_response_length,
        max_close_tokens=renderer.max_close_tokens,
        overlong_filter=rollout_config.overlong_filter,
        routed_experts_encode_mode=rollout_config.routed_experts_encode_mode,
        routed_experts_num_experts=rollout_config.routed_experts_num_experts,
    )

    self._state_lock = threading.Lock()
    self._started = False
    self._is_done = False
    self._cancelled = False
    self._generation_ended = False
    self._terminal_reason: openai_wire.SessionTerminalReason | None = None
    self._sealed_error: openai_wire.SessionSealedError | None = None
    self._fatal_error: Exception | None = None
    self._runner_task: asyncio.Task[session_runner.SessionOutcome] | None = None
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

    External sandbox wall-clock TTLs are unaffected and should be sized for
    weight-sync pauses.
    """
    self._turn_executor.pause()
    with self._state_lock:
      if self._is_done or self._budget_paused_since is not None:
        return
      self._budget_paused_since = time.perf_counter()
      deadline, loop = self._budget_deadline, self._budget_loop
    if deadline is not None and loop is not None:
      self._reschedule_deadline(loop, deadline, None)

  def resume(self) -> None:
    """Resumes sampler turns and restarts the `episode_timeout_s` clock."""
    self._turn_executor.resume()
    with self._state_lock:
      if self._budget_paused_since is None:
        return
      now = time.perf_counter()
      self._budget_paused_total_s += now - self._budget_paused_since
      self._budget_paused_since = None
      deadline, loop = self._budget_deadline, self._budget_loop
      start_ts = self._budget_start_ts
      paused_total = self._budget_paused_total_s
    if deadline is not None and loop is not None and start_ts is not None:
      remaining = self._episode_timeout_s - (now - start_ts - paused_total)
      self._reschedule_deadline(loop, deadline, max(0.0, remaining))

  def _reschedule_deadline(
      self,
      loop: asyncio.AbstractEventLoop,
      deadline: asyncio.Timeout,
      remaining: float | None,
  ) -> None:
    """Reschedules the active episode `asyncio.Timeout` on `loop`."""

    def _apply() -> None:
      with self._state_lock:
        active = self._budget_deadline is deadline
      if active and not deadline.expired():
        when = None if remaining is None else loop.time() + remaining
        deadline.reschedule(when)

    try:
      running = asyncio.get_running_loop()
    except RuntimeError:
      running = None
    if running is loop:
      _apply()
    elif not loop.is_closed():
      loop.call_soon_threadsafe(_apply)

  def get_accumulated_token_ids(self) -> list[int]:
    if self._stream.num_turns == 0:
      return []
    return [int(tok) for tok in self._stream.build_prompt_tokens()]

  def cancel(self) -> None:
    """Marks the episode cancelled, aborts active work, and stops store I/O."""
    with self._state_lock:
      if self._is_done:
        return
      self._cancelled = True
      self._is_done = True
      self._terminal_reason = openai_wire.SessionTerminalReason.CANCELLED
      runner_task = self._runner_task

    if runner_task is not None and not runner_task.done():
      runner_task.cancel()
    cancelled_tasks = self._server.unregister_session(self._session_id)
    if cancelled_tasks:
      with self._state_lock:
        self._pending_detached_tasks.extend(cancelled_tasks)
    self.end_generation()
    self._finish_cancelled()
    self._trajectory_store = None

  def end_generation(self) -> None:
    """Idempotently seals generation and releases DP route and inference slot."""
    seal_to_apply: openai_wire.SessionSealedError | None = None
    invoke_callback = False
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
      if not self._generation_ended:
        self._generation_ended = True
        invoke_callback = True

    if seal_to_apply is not None:
      self._server.seal_session(self._session_id, seal_to_apply)
    self._turn_executor.release_route()
    if invoke_callback and self._on_generation_ended is not None:
      try:
        self._on_generation_ended()
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception(
            "on_generation_ended callback failed for traj_id=%s", self._traj_id
        )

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

  def prepare_turn(
      self, parsed_req: openai_wire.ParsedChatCompletionRequest
  ) -> PreparedOpenAITurn:
    """Validates, prefix-matches, and renders one turn off-loop."""
    with self._state_lock:
      if self._cancelled or self._fatal_error is not None:
        raise openai_wire.SessionGoneError(
            f"Session {self._session_id!r} is closed or aborted."
        )
      if self._sealed_error is not None:
        raise self._sealed_error

    turn_idx = self._stream.num_turns
    if turn_idx >= self._max_turns:
      self._seal_and_raise(
          f"Session reached max_turns ({self._max_turns}).",
          terminal_reason=openai_wire.SessionTerminalReason.MAX_STEPS_REACHED,
          code="max_turns_reached",
      )
    if parsed_req.stop is not None and not self._sampler.supports_stop_strings:
      raise openai_wire.SessionFatalError(
          "Custom 'stop' strings are not supported by the active Sampler.",
          http_status=400,
          code="stop_strings_unsupported",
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
        stop=parsed_req.stop,
    )

  def _prepare_continuation_turn(
      self,
      parsed_req: openai_wire.ParsedChatCompletionRequest,
      *,
      turn_idx: int,
  ) -> PreparedOpenAITurn:
    """Checks tools immutability, matches prefix, renders delta, and budgets."""
    if (
        openai_messages.compute_request_digest((), parsed_req.tools)
        != self._turn0_tools_digest
    ):
      raise openai_wire.SessionFatalError(
          "Request 'tools' changed mid-session; tools must remain immutable.",
          http_status=422,
          code="tools_changed",
      )
    match = openai_messages.match_history_prefix(
        self._history_slots,
        parsed_req.messages,
        allow_dropped_replies=self._server_config.allow_dropped_replies,
    )
    with self._state_lock:
      self._prefix_match_attempts += 1
      if match.matched:
        self._prefix_match_hits += 1
    if not match.matched:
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
            prev_tool_calls=self._prev_tool_calls,
            tools=self._turn0_tools,
        )
    )
    delta_len = int(delta_result.token_ids.size)
    remaining = self._stream.remaining_generation_budget(extra_tokens=delta_len)
    self._check_budget_or_seal(
        remaining,
        f"Response token budget exhausted after Turn {turn_idx} delta"
        f" ({delta_len} tokens).",
    )
    prompt_tokens = np.concatenate(
        [self._stream.build_prompt_tokens(), delta_result.token_ids], axis=0
    )
    prompt_tokens.flags.writeable = False
    routed_start = self._stream.routing.cumulative_routed_tokens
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
        stop=parsed_req.stop,
        rerendered_assistant_count=match.rerendered_assistant_count,
        dropped_assistant_count=match.dropped_assistant_count,
        template_thinking_preserved=delta_result.template_thinking_preserved,
    )

  async def execute_turn(
      self, prepared: PreparedOpenAITurn
  ) -> openai_wire.WireTurnResult:
    """Samples one prepared turn, post-processes off-loop, and commits atomically."""
    with self._state_lock:
      if self._cancelled:
        raise asyncio.CancelledError(
            f"Session {self._session_id!r} was cancelled before sampling."
        )
      if self._sealed_error is not None:
        raise self._sealed_error
      if self._fatal_error is not None:
        raise self._fatal_error

    turn_result = await self._turn_executor.sample_turn(
        prompt=prepared.prompt_token_ids,
        max_tokens=prepared.max_generation_steps,
        turn_idx=prepared.turn_idx,
        attempt=0,
        routed_experts_prompt_start=prepared.routed_experts_prompt_start,
        stop=prepared.stop,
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
    _validate_turn_routed_experts(
        resp.routed_experts,
        stream=self._stream,
        expected_prefill=prepared.expected_prefill_delta,
        n_sampled=int(sampled_tokens.size),
        excludes_last_token=self._sampler.routed_experts_excludes_last_token,
        turn_idx=prepared.turn_idx,
    )
    (
        missing_close,
        parsed_completion,
        encoded_routing,
    ) = await asyncio.get_running_loop().run_in_executor(
        self._executor,
        functools.partial(
            self._postprocess_turn_offloop,
            prepared=prepared,
            sampled_tokens=sampled_tokens,
            raw_routed=resp.routed_experts,
        ),
    )
    committed, cur_step, prev_step = self._commit_turn_atomic(
        prepared,
        echoed_prompt,
        sampled_tokens,
        resp,
        missing_close,
        parsed_completion,
        encoded_routing,
        turn_result.policy_version,
    )
    self._persist_committed_turn_steps(
        prepared.turn_idx,
        committed,
        cur_step,
        prev_step,
        turn_result.policy_version,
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
            stop_strings=prepared.stop,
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
    with self._state_lock:
      if self._cancelled or self._fatal_error is not None:
        raise openai_wire.SessionGoneError(
            f"Session {self._session_id!r} was closed or aborted before commit."
        )
      if self._sealed_error is not None:
        raise self._sealed_error

    prev_step: agent_types.Step | None = None
    env_masks: np.ndarray | None = None
    if prepared.turn_idx > 0:
      assert prepared.delta_token_ids is not None
      env_masks = np.zeros(prepared.delta_token_ids.shape, dtype=np.int32)
      if not self._stream.commit_env_tokens(
          prepared.delta_token_ids, env_masks
      ):
        raise RuntimeError(
            f"Response budget exhausted during Turn {prepared.turn_idx} commit."
        )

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
      await self._cleanup_session_resources(cancel_reservation=False)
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
      await self._cleanup_session_resources(cancel_reservation=True)
    finally:
      self._finish_cancelled()

  async def _abort_failed_cleanup(self) -> None:
    try:
      await self._cleanup_session_resources(cancel_reservation=True)
    finally:
      self._finish_failed_state()

  def _finish_failed_state(self) -> None:
    self._cancel_reservation()
    self._persist_terminal_metadata(
        status=agent_types.TrajectoryStatus.FAILED, reward=None, masked_out=None
    )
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
    now = time.perf_counter()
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
        await self._cancel_runner_task(runner_task)
        raise

      if timed_out:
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
    """Cancels `runner_task` and awaits bounded teardown without leaking."""
    if not runner_task.done():
      runner_task.cancel()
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

  async def _cleanup_session_resources(
      self, *, cancel_reservation: bool
  ) -> None:
    """Seals generation, unregisters session, and awaits detached turns."""
    try:
      self.end_generation()
      new_tasks = self._server.unregister_session(self._session_id)
      with self._state_lock:
        tasks = list(self._pending_detached_tasks)
        self._pending_detached_tasks.clear()
      if new_tasks:
        tasks.extend(new_tasks)
      if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
      self.end_generation()
      if cancel_reservation:
        self._cancel_reservation()

  def _finalize_trajectory(
      self,
      status: agent_types.TrajectoryStatus,
      reward: float,
      outcome: session_runner.SessionOutcome,
  ) -> agent_types.TrajectoryItem | trajectory_lib.TrajectoryError:
    """Finalizes Token-mode tensors and stages routing with leak protection."""
    try:
      return self._build_and_stage_trajectory_item(status, reward, outcome)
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

  def _build_and_stage_trajectory_item(
      self,
      status: agent_types.TrajectoryStatus,
      reward: float,
      outcome: session_runner.SessionOutcome,
  ) -> agent_types.TrajectoryItem:
    """Builds Token-mode tensors, stages routing, and updates terminal store."""
    tensors = self._stream.finalize(status=status)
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
        last_sampled_token_id=self._stream.last_sampled_token_id,
        max_response_length=self._max_response_length,
        eos_ids=self._eos_ids,
        metadata=metadata,
    )
    item = agent_types.TrajectoryItem(
        prompt_id=self._request.prompt_id,
        group_index=self._request.group_index,
        start_step=0,
        traj=rl_traj,
        metadata=metadata,
    )
    if self._staging_reservation is not None:
      assert self._staging_buffer is not None
      self._staging_buffer.stage_trajectory_item(
          self._staging_reservation, item, traj_id=self._traj_id
      )
    self._persist_terminal_metadata(
        status=status, reward=reward, masked_out=tensors.masked_out
    )
    self._mark_done()
    return item

  def _finalize_error(
      self,
      error_type: str,
      error_message: str,
      *,
      outcome: session_runner.SessionOutcome | None,
  ) -> trajectory_lib.TrajectoryError:
    """Cancels staging reservation and emits a structured `TrajectoryError`."""
    self._cancel_reservation()
    meta = self._base_item_metadata()
    meta["policy_version"] = int(self._request.target_policy_version)
    if outcome is not None and outcome.diagnostics:
      meta["session_diagnostics"] = dict(outcome.diagnostics)
    self._persist_terminal_metadata(
        status=agent_types.TrajectoryStatus.FAILED, reward=None, masked_out=None
    )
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

  def _cancel_reservation(self) -> None:
    if self._staging_reservation is not None:
      self._staging_reservation.cancel()

  def _finish_cancelled(self) -> None:
    self._cancel_reservation()
    self._persist_terminal_metadata(
        status=agent_types.TrajectoryStatus.CANCELLED,
        reward=None,
        masked_out=None,
    )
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
