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

"""In-process OpenAI-compatible HTTP/SSE server for Tunix RL."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import functools
import hmac
import importlib
import secrets
import sys
import time
from typing import Any, Protocol, TYPE_CHECKING, TypeVar
import uuid

from absl import logging
import numpy as np
from tunix.rl.rollout import openai_renderer
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import sampler as sampler_lib

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top
  from aiohttp import web as aiohttp_web
  # pylint: enable=g-import-not-at-top

PreparedTurnT = TypeVar("PreparedTurnT")
_ResultT = TypeVar("_ResultT")

_SESSION_HEADER = "X-Tunix-Session-Id"
_DEFAULT_SHUTDOWN_TIMEOUT_S = 5.0


class EvalSamplerLike(Protocol):
  """Minimal `Sampler` contract required by `STATELESS_EVAL` serving."""

  @property
  def supports_stop_strings(self) -> bool:
    ...

  @property
  def supports_sampling_overrides(self) -> bool:
    ...

  async def sample(
      self,
      sampling_requests: (
          sampler_lib.SamplingRequest | Sequence[sampler_lib.SamplingRequest]
      ),
  ) -> sampler_lib.SamplingResponse | Sequence[sampler_lib.SamplingResponse]:
    """Samples completions for `sampling_requests`.

    When `pause_for_weight_sync()` is used, cancelling `sample()` must abort or
    quiesce underlying accelerator inference before returning/propagating
    `asyncio.CancelledError` so weight sync never races a disconnected client.

    Args:
      sampling_requests: Single `SamplingRequest` or batch of requests.
    """
    ...

  def release_route(self, route_key: str) -> None:
    ...


class RLSessionHandler(Protocol[PreparedTurnT]):
  """Per-session turn preparation, execution, and fatal-abort contract."""

  def prepare_turn(
      self,
      parsed_req: openai_wire.ParsedChatCompletionRequest,
  ) -> PreparedTurnT:
    """Validates and prepares one turn off-loop before HTTP 200 headers.

    Executed on `OpenAIRolloutServer`'s worker `ThreadPoolExecutor`. Because
    `unregister_session()` cancels the awaiting coroutine without waiting for
    an already-running worker thread to exit, implementations must synchronize
    any state shared between `prepare_turn()` and session teardown/finalization.

    Args:
      parsed_req: Validated OpenAI chat completion request for this turn.
    """

  async def execute_turn(
      self, prepared: PreparedTurnT
  ) -> openai_wire.WireTurnResult:
    """Samples and atomically commits one prepared turn in a detached task."""

  def on_fatal_error(self, exc: Exception) -> None:
    """Notifies the session owner when a Class B error aborts the session."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CachedTurn:
  request_digest: str
  result: openai_wire.WireTurnResult


@dataclasses.dataclass
class _ActiveTurn:
  request_digest: str
  prepared_event: asyncio.Event
  task: asyncio.Task[openai_wire.WireTurnResult]


@dataclasses.dataclass
class _RegisteredSession:
  session_id: str
  api_key_bytes: bytes
  handler: RLSessionHandler[Any]
  invalid_request_count: int = 0
  sealed_error: openai_wire.SessionSealedError | None = None
  aborted: bool = False
  closed: bool = False
  active_turn: _ActiveTurn | None = None
  last_turn: _CachedTurn | None = None


def _consume_task_or_future_exception(fut: asyncio.Future[Any]) -> None:
  """Marks failed detached futures retrieved and logs unexpected errors."""
  if fut.cancelled():
    return
  exc = fut.exception()
  if exc is not None and not isinstance(
      exc, (openai_wire.OpenAIProtocolError, asyncio.CancelledError)
  ):
    logging.warning(
        "Detached OpenAI rollout server task failed unexpectedly: %r",
        exc,
        exc_info=(type(exc), exc, exc.__traceback__),
    )


def _verify_bearer_token(
    auth_header: str | None, expected_key_bytes: bytes
) -> bool:
  """Verifies an `Authorization: Bearer <token>` header in constant time."""
  if not auth_header:
    return False
  parts = auth_header.strip().split(None, 1)
  if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
    return False
  provided_bytes = parts[1].encode("utf-8", errors="surrogateescape")
  return hmac.compare_digest(provided_bytes, expected_key_bytes)


def _validate_route_segment(value: Any, name: str) -> str:
  if not isinstance(value, str) or not value.strip() or "/" in value:
    raise ValueError(
        f"{name} must be a non-empty string without '/', got {value!r}."
    )
  return value


def _protocol_error_from_stopped() -> openai_wire.OpenAIProtocolError:
  return openai_wire.OpenAIProtocolError(
      "OpenAI rollout server is stopped.",
      http_status=503,
      error_type="server_error",
      code="server_stopped",
  )


def _unexpected_turn_error(
    exc: BaseException,
) -> openai_wire.OpenAIProtocolError:
  logging.warning(
      "Unexpected error during OpenAI rollout turn: %r",
      exc,
      exc_info=(type(exc), exc, exc.__traceback__),
  )
  return openai_wire.OpenAIProtocolError(
      "Internal server error.",
      http_status=500,
      error_type="server_error",
      code="internal_server_error",
  )


def _format_url_host(host: str) -> str:
  if ":" in host and not host.startswith("["):
    return f"[{host}]"
  return host


def _is_template_render_error(exc: Exception) -> bool:
  if isinstance(exc, (TypeError, ValueError)):
    return True
  jinja2_mod = sys.modules.get("jinja2")
  return jinja2_mod is not None and isinstance(exc, jinja2_mod.TemplateError)


class OpenAIRolloutServer:
  """In-process OpenAI-compatible HTTP/SSE server for Tunix RL.

  Runs in one strictly separated startup mode (`OpenAIServerMode.RL_SESSION` or
  `OpenAIServerMode.STATELESS_EVAL`). Lazily imports `aiohttp.web` only inside
  `start()` so non-OpenAI workflows incur zero `aiohttp` import overhead.
  """

  def __init__(
      self,
      config: openai_wire.OpenAIServerConfig,
      *,
      worker_id: str,
      instance_id: str | None = None,
      sampler: EvalSamplerLike | None = None,
      renderer: openai_renderer.HfJinjaChatRenderer | None = None,
      max_model_len: int | None = None,
      default_max_tokens: int | None = None,
      supports_tool_parsing: bool | None = None,
      clock_fn: Callable[[], float] = time.monotonic,
  ) -> None:
    """Initializes the OpenAI rollout server without binding a socket yet.

    In `STATELESS_EVAL` mode, pass `max_model_len` and/or `default_max_tokens`
    so length-truncated completions without client `max_tokens` accurately
    report `finish_reason="length"`.

    Args:
      config: Frozen OpenAI server configuration (`RL_SESSION` or
        `STATELESS_EVAL`).
      worker_id: Worker identifier embedded in `RL_SESSION` route paths.
      instance_id: Optional per-process instance token; auto-generated if None.
      sampler: Backing sampler required in `STATELESS_EVAL` mode.
      renderer: Chat template renderer required in `STATELESS_EVAL` mode.
      max_model_len: Optional maximum prompt+completion length for eval mode.
      default_max_tokens: Optional fallback completion cap for eval mode.
      supports_tool_parsing: Optional override for tool-call parsing support.
      clock_fn: Monotonic clock for `EvalRouteReaper` TTL tracking.
    """
    if config.mode == openai_wire.OpenAIServerMode.DISABLED:
      raise ValueError(
          "OpenAIRolloutServer cannot be initialized with mode=DISABLED."
      )
    self._max_model_len = (
        openai_wire.require_int(max_model_len, "max_model_len", min_value=1)
        if max_model_len is not None
        else None
    )
    self._default_max_tokens = None
    if default_max_tokens is not None:
      self._default_max_tokens = openai_wire.require_int(
          default_max_tokens, "default_max_tokens", min_value=1
      )
    self._config = config
    self._worker_id = _validate_route_segment(worker_id, "worker_id")
    self._instance_id = (
        _validate_route_segment(instance_id, "instance_id")
        if instance_id is not None
        else f"inst_{secrets.token_hex(8)}"
    )
    self._sampler = sampler
    self._renderer = renderer
    if supports_tool_parsing is not None:
      self._supports_tool_parsing = supports_tool_parsing
    elif renderer is not None:
      self._supports_tool_parsing = renderer.supports_tool_parsing
    else:
      self._supports_tool_parsing = False
    self._warnings = openai_wire.OnceWarningTracker()
    self._created_ts = int(time.time())

    self._route_reaper: openai_wire.EvalRouteReaper | None = None
    if config.mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
      if sampler is None or renderer is None:
        raise ValueError(
            "STATELESS_EVAL mode requires both sampler and renderer."
        )
      self._route_reaper = openai_wire.EvalRouteReaper(
          max_routes=config.eval_max_pinned_routes,
          ttl_s=config.eval_route_ttl_s,
          release_route_fn=sampler.release_route,
          clock_fn=clock_fn,
      )

    self._sessions: dict[str, _RegisteredSession] = {}
    self._web: Any = None
    self._loop: asyncio.AbstractEventLoop | None = None
    self._runner: aiohttp_web.AppRunner | None = None
    self._executor: concurrent.futures.ThreadPoolExecutor | None = None
    self._bound_port: int | None = None
    self._cleanup_task: asyncio.Task[None] | None = None
    self._starting = False
    self._stopped = False

    self._eval_paused = False
    self._eval_inflight = 0
    self._eval_tasks: set[asyncio.Task[Any]] = set()
    self._eval_unpaused_event: asyncio.Event | None = None
    self._eval_drained_event: asyncio.Event | None = None

  @property
  def config(self) -> openai_wire.OpenAIServerConfig:
    return self._config

  @property
  def mode(self) -> openai_wire.OpenAIServerMode:
    return self._config.mode

  @property
  def worker_id(self) -> str:
    return self._worker_id

  @property
  def instance_id(self) -> str:
    return self._instance_id

  @property
  def port(self) -> int:
    if self._bound_port is None:
      raise RuntimeError("OpenAIRolloutServer has not been started yet.")
    return self._bound_port

  @property
  def base_url(self) -> str:
    """Origin HTTP URL (`http://{advertise_host}:{port}`) after `start()`."""
    host = self._config.advertise_host
    if host is None:
      if self._config.bind_host in ("0.0.0.0", "::"):
        fallback = "::1" if self._config.bind_host == "::" else "127.0.0.1"
        if self._config.mode == openai_wire.OpenAIServerMode.RL_SESSION:
          self._warnings.warn_once(
              "wildcard_bind_without_advertise_host",
              "RL_SESSION server bound to wildcard %r without explicit"
              " advertise_host; falling back to %r in base_url.",
              self._config.bind_host,
              fallback,
          )
        host = fallback
      else:
        host = self._config.bind_host
    return f"http://{_format_url_host(host)}:{self.port}"

  @property
  def is_stopped(self) -> bool:
    return self._stopped

  @property
  def route_reaper(self) -> openai_wire.EvalRouteReaper | None:
    return self._route_reaper

  @property
  def executor(self) -> concurrent.futures.ThreadPoolExecutor | None:
    """Bounded CPU worker pool owned by the server while running."""
    return self._executor

  def session_base_url(self, session_id: str) -> str:
    """Returns the canonical OpenAI `/v1` base URL for `session_id`."""
    validated_sid = _validate_route_segment(session_id, "session_id")
    return (
        f"{self.base_url}/w/{self._worker_id}/{self._instance_id}"
        f"/s/{validated_sid}/v1"
    )

  # ---------------------------------------------------------------------------
  # Lifecycle: start, stop, mark_stopped, close_immediately
  # ---------------------------------------------------------------------------

  async def start(self) -> None:
    """Lazily imports `aiohttp.web`, binds the TCP listener, and starts."""
    if self._stopped:
      raise RuntimeError("Cannot start a stopped OpenAIRolloutServer.")
    if self._runner is not None or self._starting:
      raise RuntimeError("OpenAIRolloutServer is already started or starting.")
    self._starting = True
    runner: Any = None
    try:
      web = importlib.import_module("aiohttp.web")
      self._web = web
      self._loop = asyncio.get_running_loop()
      if self._config.mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
        self._eval_unpaused_event = asyncio.Event()
        if not self._eval_paused:
          self._eval_unpaused_event.set()
        self._eval_drained_event = asyncio.Event()
        self._eval_drained_event.set()

      app = web.Application(client_max_size=self._config.max_request_bytes)
      app.router.add_get("/healthz", self._handle_healthz)
      if self._config.mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_post(
            "/v1/chat/completions", self._handle_eval_chat_completions
        )
      else:
        session_prefix = "/w/{worker_id}/{instance_id}/s/{session_id}/v1"
        app.router.add_get(f"{session_prefix}/models", self._handle_models)
        app.router.add_post(
            f"{session_prefix}/chat/completions",
            self._handle_rl_chat_completions,
        )

      runner = web.AppRunner(
          app,
          handler_cancellation=True,
          access_log=None,
          shutdown_timeout=_DEFAULT_SHUTDOWN_TIMEOUT_S,
      )
      await runner.setup()
      site = web.TCPSite(runner, self._config.bind_host, self._config.bind_port)
      await site.start()

      if self._stopped:
        raise RuntimeError(
            "OpenAIRolloutServer was stopped while start() was in progress."
        )
      addresses = runner.addresses
      if not addresses:
        raise RuntimeError(
            "TCPSite started without any bound socket addresses."
        )
      self._executor = concurrent.futures.ThreadPoolExecutor(
          max_workers=self._config.parser_thread_pool_size,
          thread_name_prefix=f"tunix-openai-{self._worker_id}",
      )
      self._runner = runner
      self._bound_port = int(addresses[0][1])
    except BaseException:
      if runner is not None:
        await runner.cleanup()
      self._shutdown_executor()
      raise
    finally:
      self._starting = False

  def mark_stopped(self) -> None:
    """Marks the server `STOPPED` so subsequent requests immediately get 503."""
    self._stopped = True
    if self._eval_unpaused_event is not None and self._loop is not None:
      try:
        self._loop.call_soon_threadsafe(self._eval_unpaused_event.set)
      except RuntimeError:
        pass

  async def stop(self) -> None:
    """Gracefully stops serving, cancels detached tasks, and releases routes."""
    self._stopped = True
    if self._eval_unpaused_event is not None:
      self._eval_unpaused_event.set()

    tasks = self._cancel_all_sessions()
    tasks.extend(self._cancel_eval_tasks())
    if tasks:
      await asyncio.gather(*tasks, return_exceptions=True)

    if self._route_reaper is not None:
      self._route_reaper.release_all()

    if self._cleanup_task is not None:
      await asyncio.gather(self._cleanup_task, return_exceptions=True)
      self._cleanup_task = None
    elif self._runner is not None:
      await self._cleanup_runner()

    self._shutdown_executor()

  def close_immediately(self) -> None:
    """Synchronously marks `STOPPED`, cancels tasks, and closes sockets."""
    self._stopped = True

    loop = self._loop
    if loop is None:
      self._sessions.clear()
      if self._route_reaper is not None:
        self._route_reaper.release_all()
      self._shutdown_executor()
      return
    try:
      running = asyncio.get_running_loop()
    except RuntimeError:
      running = None
    if running is loop:
      self._shutdown_on_loop_sync()
      return
    try:
      loop.call_soon_threadsafe(self._shutdown_on_loop_sync)
    except RuntimeError:
      self._sessions.clear()
      if self._route_reaper is not None:
        self._route_reaper.release_all()
      self._shutdown_executor()

  def _shutdown_on_loop_sync(self) -> None:
    """Cancels sessions and schedules async `AppRunner.cleanup()` on loop."""
    if self._eval_unpaused_event is not None:
      self._eval_unpaused_event.set()
    self._cancel_all_sessions()
    self._cancel_eval_tasks()
    if self._route_reaper is not None:
      self._route_reaper.release_all()
    self._shutdown_executor()
    if (
        self._runner is not None
        and self._cleanup_task is None
        and self._loop is not None
        and not self._loop.is_closed()
    ):
      self._cleanup_task = self._loop.create_task(self._cleanup_runner())
      self._cleanup_task.add_done_callback(_consume_task_or_future_exception)

  async def _cleanup_runner(self) -> None:
    runner = self._runner
    self._runner = None
    if runner is not None:
      await runner.cleanup()

  def _shutdown_executor(self) -> None:
    executor = self._executor
    self._executor = None
    if executor is not None:
      executor.shutdown(wait=False, cancel_futures=True)

  async def _run_off_loop(self, fn: Callable[[], _ResultT]) -> _ResultT:
    """Executes `fn` on the bounded worker pool, mapping shutdown to 503."""
    executor = self._executor
    loop = self._loop
    if self._stopped or executor is None or loop is None:
      raise _protocol_error_from_stopped()
    try:
      fut = loop.run_in_executor(executor, fn)
    except RuntimeError as exc:
      if self._stopped or self._executor is None:
        raise _protocol_error_from_stopped() from exc
      raise
    try:
      return await fut
    except asyncio.CancelledError as exc:
      if fut.cancelled() and self._stopped:
        raise _protocol_error_from_stopped() from exc
      raise

  # ---------------------------------------------------------------------------
  # RL_SESSION Registration & Lifecycle
  # ---------------------------------------------------------------------------

  def register_session(
      self,
      *,
      session_id: str,
      api_key: str,
      handler: RLSessionHandler[Any],
  ) -> str:
    """Registers an active `RL_SESSION` and returns its OpenAI `/v1` URL."""
    if self._config.mode != openai_wire.OpenAIServerMode.RL_SESSION:
      raise RuntimeError("register_session() is only valid in RL_SESSION mode.")
    if self._stopped:
      raise RuntimeError("Cannot register session on a stopped server.")
    validated_sid = _validate_route_segment(session_id, "session_id")
    if not isinstance(api_key, str) or not api_key.strip():
      raise ValueError("api_key must be a non-empty string.")
    if validated_sid in self._sessions:
      raise ValueError(f"Session {validated_sid!r} is already registered.")

    base_url = self.session_base_url(validated_sid)
    self._sessions[validated_sid] = _RegisteredSession(
        session_id=validated_sid,
        api_key_bytes=api_key.encode("utf-8"),
        handler=handler,
    )
    return base_url

  def seal_session(
      self, session_id: str, error: openai_wire.SessionSealedError
  ) -> None:
    """Seals a registered session with a Class A `SessionSealedError`."""
    entry = self._sessions.get(session_id)
    if entry is not None and not entry.aborted and not entry.closed:
      entry.sealed_error = error

  def unregister_session(
      self, session_id: str
  ) -> tuple[asyncio.Task[Any], ...]:
    """Unregisters a session and returns any cancelled in-flight tasks."""
    entry = self._sessions.pop(session_id, None)
    if entry is None:
      return ()
    entry.closed = True
    return tuple(self._cancel_session_tasks(entry))

  def _cancel_session_tasks(
      self, entry: _RegisteredSession
  ) -> list[asyncio.Task[Any]]:
    """Cancels and returns any active session turn task."""
    tasks: list[asyncio.Task[Any]] = []
    active = entry.active_turn
    entry.active_turn = None
    if active is not None:
      if not active.task.done() and active.task is not asyncio.current_task():
        if active.task.cancelling() == 0:
          active.task.cancel()
        tasks.append(active.task)
    return tasks

  def _cancel_all_sessions(self) -> list[asyncio.Task[Any]]:
    tasks: list[asyncio.Task[Any]] = []
    entries = list(self._sessions.values())
    self._sessions.clear()
    for entry in entries:
      entry.closed = True
      tasks.extend(self._cancel_session_tasks(entry))
    return tasks

  def _cancel_eval_tasks(self) -> list[asyncio.Task[Any]]:
    tasks = [t for t in self._eval_tasks if not t.done()]
    for task in tasks:
      task.cancel()
    self._eval_tasks.clear()
    return tasks

  # ---------------------------------------------------------------------------
  # STATELESS_EVAL Weight-Sync Pause Gate
  # ---------------------------------------------------------------------------

  async def pause_for_weight_sync(
      self, *, drain_timeout_s: float = 30.0
  ) -> None:
    """Gates new eval requests, drains in-flight turns, and releases routes.

    If `drain_timeout_s` expires with a `TimeoutError`, the server remains
    paused until `resume_after_weight_sync()` or `stop()` is called.

    Args:
      drain_timeout_s: Maximum seconds to wait for in-flight eval turns.

    Raises:
      RuntimeError: If called outside `STATELESS_EVAL` mode.
    """
    if self._config.mode != openai_wire.OpenAIServerMode.STATELESS_EVAL:
      raise RuntimeError(
          "pause_for_weight_sync() is only valid in STATELESS_EVAL mode."
      )
    timeout_s = openai_wire.require_positive_finite_float(
        drain_timeout_s, "drain_timeout_s"
    )
    self._eval_paused = True
    if self._eval_unpaused_event is not None:
      self._eval_unpaused_event.clear()
    if self._eval_inflight > 0 and self._eval_drained_event is not None:
      await asyncio.wait_for(self._eval_drained_event.wait(), timeout=timeout_s)
    assert self._route_reaper is not None
    self._route_reaper.release_all()

  def resume_after_weight_sync(self) -> None:
    """Reopens the `STATELESS_EVAL` pause gate after checkpoint hot-swap."""
    if self._config.mode != openai_wire.OpenAIServerMode.STATELESS_EVAL:
      raise RuntimeError(
          "resume_after_weight_sync() is only valid in STATELESS_EVAL mode."
      )
    self._eval_paused = False
    if self._eval_unpaused_event is not None:
      self._eval_unpaused_event.set()

  # ---------------------------------------------------------------------------
  # Shared HTTP Response & SSE Helpers
  # ---------------------------------------------------------------------------

  def _json_error_response(
      self,
      message: str,
      *,
      status: int,
      error_type: str = "invalid_request_error",
      code: str | None = None,
  ) -> aiohttp_web.Response:
    return self._web.json_response(
        openai_wire.format_error_json(
            message, error_type=error_type, code=code
        ),
        status=status,
        headers=openai_wire.NO_RETRY_HEADERS,
    )

  def _error_response_from_exc(
      self, exc: openai_wire.OpenAIProtocolError
  ) -> aiohttp_web.Response:
    return self._json_error_response(
        str(exc),
        status=exc.http_status,
        error_type=exc.error_type,
        code=exc.code,
    )

  def _session_gone_response(self, session_id: str) -> aiohttp_web.Response:
    return self._json_error_response(
        f"Session {session_id!r} is unknown, aborted, or closed.",
        status=410,
        code="session_gone",
    )

  async def _read_body_bytes(self, request: aiohttp_web.Request) -> bytes:
    try:
      return await request.read()
    except self._web.HTTPRequestEntityTooLarge as exc:
      raise openai_wire.SessionRequestError(
          "Request body exceeds max_request_bytes"
          f" ({self._config.max_request_bytes} bytes).",
          http_status=413,
          code="request_too_large",
      ) from exc

  async def _await_and_stream_future(
      self,
      request: aiohttp_web.Request,
      turn_future: asyncio.Future[openai_wire.WireTurnResult],
      *,
      stream: bool,
      include_usage: bool,
  ) -> aiohttp_web.StreamResponse:
    """Awaits `turn_future` without cancelling it and renders JSON or SSE."""
    if stream:
      return await self._stream_future_sse(
          request, turn_future, include_usage=include_usage
      )
    try:
      result = await asyncio.shield(turn_future)
    except asyncio.CancelledError:
      if turn_future.cancelled():
        return self._error_response_from_exc(self._cancelled_turn_error())
      raise
    except openai_wire.OpenAIProtocolError as exc:
      return self._error_response_from_exc(exc)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return self._error_response_from_exc(_unexpected_turn_error(exc))
    return self._web.json_response(
        openai_wire.format_chat_completion_json(result), status=200
    )

  def _resolve_sse_error(
      self, exc: BaseException
  ) -> openai_wire.OpenAIProtocolError:
    if isinstance(exc, asyncio.CancelledError):
      return self._cancelled_turn_error()
    if isinstance(exc, openai_wire.OpenAIProtocolError):
      return exc
    return _unexpected_turn_error(exc)

  async def _stream_future_sse(
      self,
      request: aiohttp_web.Request,
      turn_future: asyncio.Future[openai_wire.WireTurnResult],
      *,
      include_usage: bool,
  ) -> aiohttp_web.StreamResponse:
    """Sends HTTP 200 SSE headers, emits keepalives, and writes final frames."""
    if turn_future.done():
      if turn_future.cancelled():
        return self._error_response_from_exc(self._cancelled_turn_error())
      exc = turn_future.exception()
      if exc is not None:
        return self._error_response_from_exc(self._resolve_sse_error(exc))

    response = self._web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
        },
    )
    try:
      await response.prepare(request)
      while not turn_future.done():
        done, _ = await asyncio.wait(
            (turn_future,), timeout=self._config.sse_keepalive_interval_s
        )
        if done:
          break
        await response.write(b": keepalive\n\n")
      try:
        result = turn_future.result()
      except (  # pylint: disable=broad-exception-caught
          asyncio.CancelledError,
          openai_wire.OpenAIProtocolError,
          Exception,
      ) as exc:
        err = self._resolve_sse_error(exc)
        err_frame = openai_wire.format_sse_error_event(
            str(err), error_type=err.error_type, code=err.code
        )
        await response.write(err_frame.encode("utf-8"))
        await response.write_eof()
        return response
      for frame in openai_wire.format_chat_completion_sse_events(
          result, include_usage=include_usage
      ):
        await response.write(frame.encode("utf-8"))
      await response.write_eof()
    except ConnectionError:
      return response
    return response

  def _cancelled_turn_error(self) -> openai_wire.OpenAIProtocolError:
    if self._stopped:
      return _protocol_error_from_stopped()
    return openai_wire.SessionGoneError("Turn was cancelled.")

  # ---------------------------------------------------------------------------
  # Health & STATELESS_EVAL Handlers
  # ---------------------------------------------------------------------------

  async def _handle_healthz(
      self, request: aiohttp_web.Request
  ) -> aiohttp_web.Response:
    """Handles `GET /healthz` liveness checks."""
    del request
    if self._stopped:
      return self._error_response_from_exc(_protocol_error_from_stopped())
    body: dict[str, Any] = {
        "status": "ok",
        "mode": self._config.mode.value,
        "worker_id": self._worker_id,
        "instance_id": self._instance_id,
    }
    if self._config.mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
      assert self._route_reaper is not None
      self._route_reaper.reap_expired()
      body["paused"] = self._eval_paused
      body["pinned_routes"] = self._route_reaper.active_count
    return self._web.json_response(body, status=200)

  async def _handle_models(
      self, request: aiohttp_web.Request
  ) -> aiohttp_web.Response:
    if self._config.mode == openai_wire.OpenAIServerMode.RL_SESSION:
      _, err_resp = self._resolve_and_authenticate_rl_session(request)
      if err_resp is not None:
        return err_resp
    elif self._stopped:
      return self._error_response_from_exc(_protocol_error_from_stopped())
    return self._web.json_response(
        openai_wire.format_models_json(
            self._config.served_model_name, created=self._created_ts
        ),
        status=200,
    )

  async def _handle_eval_chat_completions(
      self, request: aiohttp_web.Request
  ) -> aiohttp_web.StreamResponse:
    """Handles `POST /v1/chat/completions` in `STATELESS_EVAL` mode."""
    if self._stopped:
      return self._error_response_from_exc(_protocol_error_from_stopped())
    assert self._loop is not None
    try:
      raw_body = await self._read_body_bytes(request)
      if self._stopped:
        return self._error_response_from_exc(_protocol_error_from_stopped())
      parsed_req, prompt_tokens, effective_max_tokens = (
          await self._prepare_eval_request(raw_body)
      )
    except openai_wire.OpenAIProtocolError as exc:
      return self._error_response_from_exc(exc)
    if self._stopped:
      return self._error_response_from_exc(_protocol_error_from_stopped())

    route_key = request.headers.get(_SESSION_HEADER, "").strip() or None
    eval_task = self._loop.create_task(
        self._execute_eval_turn(
            parsed_req=parsed_req,
            prompt_tokens=prompt_tokens,
            effective_max_tokens=effective_max_tokens,
            route_key=route_key,
        )
    )
    self._eval_tasks.add(eval_task)
    eval_task.add_done_callback(self._eval_tasks.discard)
    eval_task.add_done_callback(_consume_task_or_future_exception)
    try:
      return await self._await_and_stream_future(
          request,
          eval_task,
          stream=parsed_req.stream,
          include_usage=parsed_req.include_usage,
      )
    finally:
      if not eval_task.done():
        eval_task.cancel()

  async def _prepare_eval_request(
      self, raw_body: bytes
  ) -> tuple[openai_wire.ParsedChatCompletionRequest, np.ndarray, int | None]:
    """Parses, validates, renders, and applies budget caps for eval mode."""
    assert self._sampler is not None and self._renderer is not None
    parsed_req = await self._run_off_loop(
        functools.partial(
            openai_wire.parse_chat_completion_bytes,
            raw_body,
            mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
            served_model_name=self._config.served_model_name,
            supports_tool_parsing=self._supports_tool_parsing,
            warnings=self._warnings,
        )
    )
    if parsed_req.stop is not None and not self._sampler.supports_stop_strings:
      raise openai_wire.SessionRequestError(
          "Custom 'stop' strings are not supported by the active Sampler.",
          code="stop_strings_unsupported",
      )
    if (
        parsed_req.temperature is not None or parsed_req.top_p is not None
    ) and not self._sampler.supports_sampling_overrides:
      raise openai_wire.SessionRequestError(
          "Per-request 'temperature'/'top_p' overrides are not supported by"
          " the active Sampler.",
          code="sampling_overrides_unsupported",
      )
    try:
      prompt_tokens = await self._run_off_loop(
          functools.partial(
              self._renderer.render_turn0,
              parsed_req.messages,
              tools=parsed_req.tools,
          )
      )
    except openai_wire.OpenAIProtocolError:
      raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if _is_template_render_error(exc):
        raise openai_wire.SessionRequestError(
            f"Chat template rendering failed: {exc}",
            code="template_render_error",
        ) from exc
      logging.exception("STATELESS_EVAL renderer.render_turn0() failed")
      raise openai_wire.OpenAIProtocolError(
          "Chat template rendering failed unexpectedly.",
          http_status=500,
          error_type="server_error",
          code="template_render_internal_error",
      ) from exc

    prompt_len = int(prompt_tokens.shape[0])
    effective_max_tokens = (
        parsed_req.max_tokens
        if parsed_req.max_tokens is not None
        else self._default_max_tokens
    )
    if self._max_model_len is None:
      return parsed_req, prompt_tokens, effective_max_tokens
    remaining = self._max_model_len - prompt_len
    if remaining <= 0:
      raise openai_wire.SessionRequestError(
          f"Prompt length ({prompt_len}) exceeds or equals max_model_len"
          f" ({self._max_model_len}).",
          code="context_length_exceeded",
      )
    effective_max_tokens = (
        remaining
        if effective_max_tokens is None
        else min(effective_max_tokens, remaining)
    )
    return parsed_req, prompt_tokens, effective_max_tokens

  async def _execute_eval_turn(
      self,
      *,
      parsed_req: openai_wire.ParsedChatCompletionRequest,
      prompt_tokens: np.ndarray,
      effective_max_tokens: int | None,
      route_key: str | None,
  ) -> openai_wire.WireTurnResult:
    """Runs one `STATELESS_EVAL` sampling turn behind the weight-sync gate."""
    assert self._sampler is not None and self._renderer is not None
    assert self._route_reaper is not None and self._loop is not None
    assert self._eval_unpaused_event is not None
    assert self._eval_drained_event is not None

    while self._eval_paused and not self._stopped:
      await self._eval_unpaused_event.wait()
    if self._stopped:
      raise _protocol_error_from_stopped()

    self._eval_inflight += 1
    self._eval_drained_event.clear()
    try:
      if route_key is not None:
        self._route_reaper.touch(route_key)
      sampling_req = sampler_lib.SamplingRequest(
          request_id=f"eval-{uuid.uuid4().hex}",
          prompt=prompt_tokens,
          max_tokens=effective_max_tokens,
          route_key=route_key,
          stop=parsed_req.stop,
          temperature=parsed_req.temperature,
          top_p=parsed_req.top_p,
      )
      try:
        raw_resp = await self._sampler.sample(sampling_req)
      except Exception as exc:
        logging.exception("STATELESS_EVAL sampler.sample() failed")
        raise openai_wire.OpenAIProtocolError(
            "Sampler request failed unexpectedly.",
            http_status=500,
            error_type="server_error",
            code="sampler_error",
        ) from exc
      if not isinstance(raw_resp, sampler_lib.SamplingResponse):
        logging.error(
            "STATELESS_EVAL sampler.sample() returned unexpected type %s",
            type(raw_resp).__name__,
        )
        raise openai_wire.OpenAIProtocolError(
            "Sampler returned an invalid response.",
            http_status=500,
            error_type="server_error",
            code="sampler_error",
        )
      if raw_resp.error is not None:
        logging.error(
            "STATELESS_EVAL sampler returned error (%s): %s",
            raw_resp.error.error_type,
            raw_resp.error.message,
        )
        raise openai_wire.OpenAIProtocolError(
            "Sampler returned an internal error.",
            http_status=500,
            error_type="server_error",
            code="sampler_error",
        )
      turn_idx = sum(
          1 for msg in parsed_req.messages if msg["role"] == "assistant"
      )
      try:
        parsed_completion = await self._run_off_loop(
            functools.partial(
                self._renderer.parse_completion,
                raw_resp.token_ids,
                turn_idx=turn_idx,
                max_generation_steps=effective_max_tokens,
                stop_strings=parsed_req.stop,
                tools_enabled=parsed_req.tools_enabled,
                tools_for_vllm=parsed_req.tools,
            )
        )
      except openai_wire.OpenAIProtocolError:
        raise
      except Exception as exc:
        logging.exception("STATELESS_EVAL renderer.parse_completion() failed")
        raise openai_wire.OpenAIProtocolError(
            "Completion parsing failed unexpectedly.",
            http_status=500,
            error_type="server_error",
            code="completion_parse_error",
        ) from exc
      return openai_wire.WireTurnResult(
          completion_id=f"chatcmpl-{uuid.uuid4().hex}",
          created=int(time.time()),
          model=self._config.served_model_name,
          completion=parsed_completion,
          usage=openai_wire.ChatCompletionUsage(
              prompt_tokens=int(prompt_tokens.shape[0]),
              completion_tokens=int(raw_resp.token_ids.shape[0]),
          ),
      )
    finally:
      self._eval_inflight -= 1
      if self._eval_inflight == 0:
        self._eval_drained_event.set()

  # ---------------------------------------------------------------------------
  # RL_SESSION Handlers
  # ---------------------------------------------------------------------------

  def _resolve_and_authenticate_rl_session(
      self, request: aiohttp_web.Request
  ) -> tuple[_RegisteredSession | None, aiohttp_web.Response | None]:
    """Enforces validation order: 503 stopped -> 410 resolve -> 401 auth."""
    if self._stopped:
      return None, self._error_response_from_exc(_protocol_error_from_stopped())

    req_worker = request.match_info["worker_id"]
    req_instance = request.match_info["instance_id"]
    req_session = request.match_info["session_id"]
    if req_worker != self._worker_id or req_instance != self._instance_id:
      return None, self._json_error_response(
          "Worker or instance route does not match this server.",
          status=410,
          code="instance_mismatch",
      )
    entry = self._sessions.get(req_session)
    if entry is None or entry.aborted or entry.closed:
      return None, self._session_gone_response(req_session)
    if not _verify_bearer_token(
        request.headers.get("Authorization"), entry.api_key_bytes
    ):
      # Must touch ZERO per-session state on HTTP 401.
      return None, self._json_error_response(
          "Invalid or missing bearer token.",
          status=401,
          error_type="authentication_error",
          code="invalid_api_key",
      )
    return entry, None

  def _abort_session(self, entry: _RegisteredSession, exc: Exception) -> None:
    """Marks a session `ABORTED` and notifies `on_fatal_error` at most once."""
    if entry.aborted or entry.closed:
      return
    entry.aborted = True
    self._cancel_session_tasks(entry)
    try:
      entry.handler.on_fatal_error(exc)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception(
          "RLSessionHandler.on_fatal_error raised for session %s",
          entry.session_id,
      )

  def _record_class_c_error(
      self, entry: _RegisteredSession, exc: openai_wire.SessionRequestError
  ) -> openai_wire.OpenAIProtocolError:
    """Increments `invalid_request_count` and escalates to Class B at cap."""
    if entry.sealed_error is not None:
      return entry.sealed_error
    entry.invalid_request_count += 1
    if (
        entry.invalid_request_count
        >= self._config.max_invalid_requests_per_session
    ):
      fatal = openai_wire.SessionFatalError(
          f"Session {entry.session_id!r} aborted after"
          f" {entry.invalid_request_count} invalid requests; last error: {exc}",
          http_status=400,
          code="max_invalid_requests_exceeded",
      )
      self._abort_session(entry, fatal)
      return fatal
    return exc

  def _raise_if_stopped_or_closed(self, entry: _RegisteredSession) -> None:
    if self._stopped:
      raise _protocol_error_from_stopped()
    if (
        entry.aborted
        or entry.closed
        or self._sessions.get(entry.session_id) is not entry
    ):
      raise openai_wire.SessionGoneError(
          f"Session {entry.session_id!r} was closed or aborted."
      )

  def _clear_active_turn(self, entry: _RegisteredSession) -> None:
    if (
        entry.active_turn is not None
        and entry.active_turn.task is asyncio.current_task()
    ):
      entry.active_turn = None

  async def _handle_rl_chat_completions(
      self, request: aiohttp_web.Request
  ) -> aiohttp_web.StreamResponse:
    """Handles `POST /w/.../v1/chat/completions` in `RL_SESSION` mode."""
    entry, err_resp = self._resolve_and_authenticate_rl_session(request)
    if err_resp is not None:
      return err_resp
    assert entry is not None and self._loop is not None

    try:
      raw_body = await self._read_body_bytes(request)
      self._raise_if_stopped_or_closed(entry)
      parsed_req = await self._run_off_loop(
          functools.partial(
              openai_wire.parse_chat_completion_bytes,
              raw_body,
              mode=openai_wire.OpenAIServerMode.RL_SESSION,
              served_model_name=self._config.served_model_name,
              supports_tool_parsing=self._supports_tool_parsing,
              warnings=self._warnings,
          )
      )
    except openai_wire.SessionRequestError as exc:
      if self._stopped:
        return self._error_response_from_exc(_protocol_error_from_stopped())
      if entry.aborted or entry.closed:
        return self._session_gone_response(entry.session_id)
      return self._error_response_from_exc(
          self._record_class_c_error(entry, exc)
      )
    except openai_wire.OpenAIProtocolError as exc:
      return self._error_response_from_exc(exc)

    if self._stopped:
      return self._error_response_from_exc(_protocol_error_from_stopped())
    if (
        entry.aborted
        or entry.closed
        or self._sessions.get(entry.session_id) is not entry
    ):
      return self._session_gone_response(entry.session_id)

    return await self._dispatch_rl_turn(request, entry, parsed_req)

  async def _dispatch_rl_turn(
      self,
      request: aiohttp_web.Request,
      entry: _RegisteredSession,
      parsed_req: openai_wire.ParsedChatCompletionRequest,
  ) -> aiohttp_web.StreamResponse:
    """Handles post-commit replay, in-flight dedup, and pre-header admission."""
    assert self._loop is not None
    digest = parsed_req.request_digest

    if entry.last_turn is not None and entry.last_turn.request_digest == digest:
      cached_future: asyncio.Future[openai_wire.WireTurnResult] = (
          self._loop.create_future()
      )
      cached_future.set_result(entry.last_turn.result)
      return await self._await_and_stream_future(
          request,
          cached_future,
          stream=parsed_req.stream,
          include_usage=parsed_req.include_usage,
      )

    active = entry.active_turn
    if active is not None:
      if active.request_digest != digest:
        conflict = openai_wire.SessionRequestError(
            "Concurrent distinct turn rejected while another turn is active.",
            code="concurrent_turn_conflict",
        )
        return self._error_response_from_exc(
            self._record_class_c_error(entry, conflict)
        )
    else:
      if entry.sealed_error is not None:
        return self._error_response_from_exc(entry.sealed_error)
      prepared_event = asyncio.Event()
      turn_task = self._loop.create_task(
          self._run_rl_turn(entry, parsed_req, prepared_event)
      )
      turn_task.add_done_callback(lambda _: prepared_event.set())
      turn_task.add_done_callback(_consume_task_or_future_exception)
      active = _ActiveTurn(
          request_digest=digest, prepared_event=prepared_event, task=turn_task
      )
      entry.active_turn = active

    if not active.prepared_event.is_set():
      await active.prepared_event.wait()

    return await self._await_and_stream_future(
        request,
        active.task,
        stream=parsed_req.stream,
        include_usage=parsed_req.include_usage,
    )

  async def _run_rl_prepare(
      self,
      entry: _RegisteredSession,
      parsed_req: openai_wire.ParsedChatCompletionRequest,
  ) -> Any:
    """Runs `prepare_turn` off-loop and maps errors onto session state."""
    try:
      prepared = await self._run_off_loop(
          functools.partial(entry.handler.prepare_turn, parsed_req)
      )
    except asyncio.CancelledError:
      raise
    except openai_wire.SessionSealedError as exc:
      self._raise_if_stopped_or_closed(entry)
      entry.sealed_error = exc
      raise
    except openai_wire.SessionFatalError as exc:
      self._raise_if_stopped_or_closed(entry)
      self._clear_active_turn(entry)
      self._abort_session(entry, exc)
      raise
    except openai_wire.SessionRequestError as exc:
      self._raise_if_stopped_or_closed(entry)
      raise self._record_class_c_error(entry, exc) from exc
    except openai_wire.OpenAIProtocolError:
      self._raise_if_stopped_or_closed(entry)
      raise
    except Exception as exc:
      logging.exception(
          "Unexpected error in prepare_turn for session %s", entry.session_id
      )
      self._raise_if_stopped_or_closed(entry)
      self._clear_active_turn(entry)
      self._abort_session(entry, exc)
      raise openai_wire.OpenAIProtocolError(
          "Internal server error preparing turn.",
          http_status=500,
          error_type="server_error",
          code="internal_prepare_error",
      ) from exc

    self._raise_if_stopped_or_closed(entry)
    if entry.sealed_error is not None:
      raise entry.sealed_error
    return prepared

  async def _run_rl_execute(
      self, entry: _RegisteredSession, prepared: Any
  ) -> openai_wire.WireTurnResult:
    """Runs `execute_turn` decoupled and maps errors onto session state."""
    try:
      result = await entry.handler.execute_turn(prepared)
    except asyncio.CancelledError:
      raise
    except openai_wire.SessionSealedError as exc:
      if not self._stopped and not entry.aborted and not entry.closed:
        entry.sealed_error = exc
      raise
    except openai_wire.SessionFatalError as exc:
      self._clear_active_turn(entry)
      self._abort_session(entry, exc)
      raise
    except openai_wire.SessionRequestError as exc:
      self._raise_if_stopped_or_closed(entry)
      raise self._record_class_c_error(entry, exc) from exc
    except openai_wire.OpenAIProtocolError:
      raise
    except Exception as exc:
      logging.exception(
          "Unexpected error in execute_turn for session %s", entry.session_id
      )
      self._clear_active_turn(entry)
      self._abort_session(entry, exc)
      raise openai_wire.OpenAIProtocolError(
          "Internal server error executing turn.",
          http_status=500,
          error_type="server_error",
          code="internal_execute_error",
      ) from exc

    if entry.aborted or entry.closed:
      raise openai_wire.SessionGoneError(
          f"Session {entry.session_id!r} was closed or aborted."
      )
    return result

  async def _run_rl_turn(
      self,
      entry: _RegisteredSession,
      parsed_req: openai_wire.ParsedChatCompletionRequest,
      prepared_event: asyncio.Event,
  ) -> openai_wire.WireTurnResult:
    """Runs `prepare_turn` off-loop then executes the turn decoupled."""
    try:
      prepared = await self._run_rl_prepare(entry, parsed_req)
      prepared_event.set()
      result = await self._run_rl_execute(entry, prepared)
      entry.last_turn = _CachedTurn(
          request_digest=parsed_req.request_digest, result=result
      )
      return result
    finally:
      self._clear_active_turn(entry)
      prepared_event.set()
