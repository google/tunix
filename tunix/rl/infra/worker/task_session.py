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

"""Multiplexed out-of-order task execution session (`TaskSession`, `DefaultRouter`)."""

import asyncio
import contextlib
import dataclasses
import pickle
import random
import time
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from absl import logging
from tunix.common import routing
from tunix.rl.infra.worker import remote_execution

ActorHandle = remote_execution.ActorHandle
ExecutionResponse = remote_execution.ExecutionResponse
LONG_POLL_TIMEOUT_S = remote_execution.LONG_POLL_TIMEOUT_S
TransientTransportError = remote_execution.TransientTransportError

DEFAULT_POLL_RETRY_BUDGET_S: float = 300.0
DEFAULT_POLL_RETRY_INITIAL_BACKOFF_S: float = 0.5
DEFAULT_POLL_RETRY_MAX_BACKOFF_S: float = 10.0
MAX_IN_PLACE_DISPATCH_ATTEMPTS: int = 3
MAX_DRAIN_REDIRECTS: int = 32

_monotonic: Callable[[], float] = time.monotonic

RouteFn = Callable[[Sequence[ActorHandle], Optional[Any]], ActorHandle]
OnWorkerUnreachableFn = Callable[[ActorHandle, Exception], None]

_CALLER_ERRORS = (TypeError, ValueError, pickle.PickleError)


@dataclasses.dataclass(frozen=True)
class TaskSessionFaultToleranceConfig:
  """Fault-tolerance configuration for `TaskSession`.

  Attributes:
    max_task_retries: Maximum number of times an in-flight task is re-dispatched
      onto surviving healthy workers when its assigned worker fails with an
      unrecoverable transport error. Defaults to `0` (disabled). Requires
      `on_worker_unreachable` to be set when `> 0`.
    on_worker_unreachable: Optional synchronous upward notification callback
      `(actor, exc) -> None` invoked on the event loop when `TaskSession`
      detects an unrecoverable worker-level transport failure. Must not block,
      must be idempotent (it may be invoked more than once for the same worker
      when concurrent dispatches or pollers fail), and must remove `actor` from
      the live membership source backing `actors`. Defaults to `None`.
  """

  # Standalone `TaskSession` defaults to `max_task_retries=0` and
  # `on_worker_unreachable=None` because direct callers may pass a static
  # `actors` sequence without membership eviction; production sessions build
  # this config via `FaultToleranceManager.task_session_fault_tolerance_config`
  # (`FaultToleranceConfig.enabled=True` by default).
  max_task_retries: int = 0
  on_worker_unreachable: Optional[OnWorkerUnreachableFn] = None

  def __post_init__(self) -> None:
    if self.max_task_retries < 0:
      raise ValueError(
          f"max_task_retries must be >= 0, got {self.max_task_retries}."
      )
    if self.max_task_retries > 0 and self.on_worker_unreachable is None:
      raise ValueError(
          "max_task_retries > 0 requires on_worker_unreachable to evict "
          "failed workers from the active actors view before retrying."
      )


@dataclasses.dataclass(slots=True)
class _InFlightTask:
  """State of an in-flight task retained until completion for fault retry."""

  request_id: str
  method_name: Optional[str]
  args: Tuple[Any, ...]
  kwargs: Dict[str, Any]
  route_key: Optional[Any] = None
  preferred_actor: Optional[ActorHandle] = None
  retries: int = 0
  drain_redirects: int = 0
  dispatching: bool = False


@dataclasses.dataclass(slots=True, eq=False)
class _WorkerRetryState:
  """Serializes in-place retry probes for a worker after a transient error."""

  outage_start: float
  next_probe_at: float
  last_error: TransientTransportError
  probe_attempts: int = 1
  # Tasks currently inside `_retry_in_place` for this state.
  waiters: int = 0
  # Whether one waiter has a probe `dispatch_task` in flight.
  probing: bool = False
  # Wakes every waiter when the state changes: a probe ends, a response is
  # delivered for the worker, or the state is dropped.
  wakeup: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)

  def wake_waiters(self) -> None:
    """Wakes current waiters; later waiters wait on a fresh event."""
    self.wakeup.set()
    self.wakeup = asyncio.Event()


class WorkerUnreachableError(ConnectionError):
  """Raised when a worker remains unreachable past the poll retry budget."""


# Re-exported: `tunix.rl.infra.worker` exposes it as part of its API.
stable_route_hash = routing.stable_route_hash


class DefaultRouter:
  """Routes by process-stable `route_key` hash when given, else round-robin."""

  def __init__(self) -> None:
    self._idx = 0

  def __call__(
      self,
      actors: Sequence[ActorHandle],
      route_key: Optional[Any] = None,
  ) -> ActorHandle:
    """Selects a target `ActorHandle` from `actors`.

    Args:
      actors: Available worker `ActorHandle` sequence.
      route_key: Optional sticky routing key.

    Returns:
      The selected target `ActorHandle`.

    Raises:
      RuntimeError: If `actors` is empty.
    """
    if not actors:
      raise RuntimeError("TaskSession has no registered ActorHandles.")
    if route_key is not None:
      # Not builtin `hash()`: it salts `str` per process, so placement would
      # not survive a restart.
      # TODO(tunix-dev): `% len(actors)` remaps every key when pool
      # membership changes, not just the keys on the affected actor. Switch to
      # rendezvous (HRW) hashing before adding actor eviction.
      return actors[stable_route_hash(route_key) % len(actors)]
    actor = actors[self._idx % len(actors)]
    self._idx += 1
    return actor


class TaskSession:
  """Multiplexed out-of-order task execution session over ActorHandles."""

  def __init__(
      self,
      actors: Union[
          Sequence[ActorHandle],
          Callable[[], Sequence[ActorHandle]],
      ],
      *,
      route_fn: Optional[RouteFn] = None,
      poll_retry_budget_s: float = DEFAULT_POLL_RETRY_BUDGET_S,
      poll_retry_initial_backoff_s: float = DEFAULT_POLL_RETRY_INITIAL_BACKOFF_S,
      poll_retry_max_backoff_s: float = DEFAULT_POLL_RETRY_MAX_BACKOFF_S,
      fault_tolerance_config: Optional[TaskSessionFaultToleranceConfig] = None,
      retained_actors: Optional[Callable[[], Sequence[ActorHandle]]] = None,
      on_actor_draining: Optional[Callable[[ActorHandle], None]] = None,
  ):
    """Initializes the task execution session.

    Args:
      actors: A sequence of `ActorHandle` instances or a zero-arg callable
        returning the current sequence of `ActorHandle`s.
      route_fn: Optional routing callable `(actors, route_key) -> ActorHandle`.
        Defaults to `DefaultRouter()`.
      poll_retry_budget_s: Maximum wall-clock duration in seconds to retry
        consecutive `TransientTransportError` failures when polling a worker
        (or, with fault tolerance enabled, when dispatching to it) before
        failing all of its in-flight tasks with `WorkerUnreachableError`. Set to
        `0.0` to fail immediately on the first transient error.
      poll_retry_initial_backoff_s: Initial exponential backoff delay in seconds
        after the first transient poll or dispatch failure.
      poll_retry_max_backoff_s: Maximum backoff delay cap in seconds between
        transient poll or dispatch retries.
      fault_tolerance_config: Optional `TaskSessionFaultToleranceConfig`
        controlling task retry budget (`max_task_retries`) and upward worker
        eviction notification (`on_worker_unreachable`). Defaults to
        `TaskSessionFaultToleranceConfig()` (`max_task_retries=0`,
        `on_worker_unreachable=None`).
      retained_actors: Optional zero-arg callable returning handles still
        retained by the caller (e.g. `ACTIVE` plus `DRAINING` workers). Handles
        present here but absent from `actors` receive no new dispatches and are
        not watched while idle, yet keep polling while they have in-flight tasks
        instead of being treated as evicted. Defaults to `None` (same as
        `actors`).
      on_actor_draining: Optional synchronous callback invoked with an
        `ActorHandle` when that worker rejects a task with
        `WorkerDrainingError`, so the caller can idempotently mark the worker
        `DRAINING` before the task is redirected to surviving routable actors.

    Raises:
      TypeError: If any item in a static `actors` sequence is not an
        `ActorHandle`.
      ValueError: If any poll retry or fault-tolerance parameter is invalid.
    """
    if poll_retry_budget_s < 0.0:
      raise ValueError(
          f"poll_retry_budget_s must be >= 0.0, got {poll_retry_budget_s}."
      )
    if poll_retry_initial_backoff_s <= 0.0:
      raise ValueError(
          "poll_retry_initial_backoff_s must be > 0.0, got"
          f" {poll_retry_initial_backoff_s}."
      )
    if poll_retry_max_backoff_s < poll_retry_initial_backoff_s:
      raise ValueError(
          "poll_retry_max_backoff_s"
          f" ({poll_retry_max_backoff_s}) must be >="
          f" poll_retry_initial_backoff_s ({poll_retry_initial_backoff_s})."
      )
    ft_cfg = (
        fault_tolerance_config
        if fault_tolerance_config is not None
        else TaskSessionFaultToleranceConfig()
    )
    if (
        ft_cfg.max_task_retries > 0 or ft_cfg.on_worker_unreachable is not None
    ) and not callable(actors):
      raise ValueError(
          "TaskSession fault tolerance requires a dynamic `actors` callable "
          "so `on_worker_unreachable` can remove evicted workers from routing."
      )
    if callable(actors):
      self._actors_fn: Callable[[], Sequence[ActorHandle]] = actors
      self._retain_payload = True
    else:
      for actor in actors:
        if not isinstance(actor, ActorHandle):
          raise TypeError(f"Expected ActorHandle, got {type(actor)}")
      static_actors = tuple(actors)
      self._actors_fn = lambda: static_actors
      self._retain_payload = False
    self._retained_actors_fn: Optional[Callable[[], Sequence[ActorHandle]]] = (
        retained_actors
    )
    self._on_actor_draining: Optional[Callable[[ActorHandle], None]] = (
        on_actor_draining
    )

    self._route_fn: RouteFn = (
        route_fn if route_fn is not None else DefaultRouter()
    )
    self._poll_retry_budget_s = float(poll_retry_budget_s)
    self._poll_retry_initial_backoff_s = float(poll_retry_initial_backoff_s)
    self._poll_retry_max_backoff_s = float(poll_retry_max_backoff_s)
    self._max_task_retries = int(ft_cfg.max_task_retries)
    self._on_worker_unreachable = ft_cfg.on_worker_unreachable
    self._fault_tolerance_enabled = (
        self._max_task_retries > 0 or self._on_worker_unreachable is not None
    )
    self._response_queue: asyncio.Queue[Any] = asyncio.Queue()
    self._dispatched_tasks: Dict[ActorHandle, Dict[str, _InFlightTask]] = {}
    self._retry_states: Dict[ActorHandle, _WorkerRetryState] = {}
    self._poll_tasks: Dict[ActorHandle, asyncio.Task[Any]] = {}
    self._retry_tasks: set[asyncio.Task[Any]] = set()
    self._in_flight = 0
    self._closed = False
    self._sentinel = object()
    self._task_retries_total = 0
    self._task_unrecovered_total = 0
    self._stale_responses_total = 0

  async def __aenter__(self) -> "TaskSession":
    return self

  async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    del exc_type, exc_val, exc_tb
    await self.close()

  @property
  def task_retries_total(self) -> int:
    """Number of times a task was re-dispatched (in place or across workers).

    Intentionally counts both fault-tolerance retries (in-place probes and
    crash failovers) and `WorkerDrainingError` drain redirects (exported as
    `ft/rollout/task_retries_total`).

    Written only on the asyncio event-loop thread; read concurrently by live
    OTel scrapes via atomic `int` attribute reads under CPython's GIL.
    """
    return self._task_retries_total

  @property
  def task_unrecovered_total(self) -> int:
    """Tasks lost to a worker/transport fault or empty pool, not retried.

    Written only on the asyncio event-loop thread; read concurrently by live
    OTel scrapes via atomic `int` attribute reads under CPython's GIL.
    """
    return self._task_unrecovered_total

  @property
  def stale_responses_total(self) -> int:
    """Responses dropped because their task was no longer pending.

    Written only on the asyncio event-loop thread; read concurrently by live
    OTel scrapes via atomic `int` attribute reads under CPython's GIL.
    """
    return self._stale_responses_total

  def _notify_if_zero_flight(self) -> None:
    if self._in_flight == 0:
      self._response_queue.put_nowait(self._sentinel)

  def route(self, route_key: Optional[Any] = None) -> ActorHandle:
    """Selects a target `ActorHandle` from current live actors via `route_fn`."""
    # TODO(tunix-dev): Incorporate per-worker in-flight load
    # (`len(self._dispatched_tasks.get(actor, ()))`) into routing so retried
    # and newly submitted tasks avoid queueing behind heavily loaded workers.
    actors = self._actors_fn()
    if not actors:
      raise RuntimeError("TaskSession has no registered ActorHandles.")
    return self._route_fn(actors, route_key)

  def worker_inflight_loads(self) -> list[tuple[ActorHandle, int]]:
    """Returns `(actor, in_flight_count)` pairs for each current live actor."""
    return [
        (
            actor,
            len(self._dispatched_tasks[actor])
            if actor in self._dispatched_tasks
            else 0,
        )
        for actor in self._actors_fn()
    ]

  async def submit(
      self,
      request_id: str,
      method_name: Optional[str] = None,
      *args: Any,
      route_key: Optional[Any] = None,
      preferred_actor: Optional[ActorHandle] = None,
      **kwargs: Any,
  ) -> str:
    """Dispatches a task to a routed worker and tracks its completion.

    Args:
      request_id: Unique identifier for the in-flight request.
      method_name: Remote method name to invoke on the selected worker.
      *args: Positional arguments forwarded to `dispatch_task`.
      route_key: Optional sticky routing key consumed by `route_fn` when
        `preferred_actor` is omitted, no longer live, or retried after failure.
      preferred_actor: Optional initial target `ActorHandle`. Used on the first
        dispatch attempt if still present in live `actors`; stale handles and
        fault-tolerant retries fall back to `route_fn(..., route_key)`.
      **kwargs: Keyword arguments forwarded to `dispatch_task`.

    Returns:
      The submitted `request_id`.

    Raises:
      TypeError: If `preferred_actor` is neither `None` nor an `ActorHandle`.
      RuntimeError: If the session is closed or no `ActorHandle`s are
        available.
      WorkerUnreachableError: If the routed worker failed and the task could
        not be re-dispatched onto a surviving worker.
    """
    if self._closed:
      raise RuntimeError("TaskSession is closed.")
    if preferred_actor is not None and not isinstance(
        preferred_actor, ActorHandle
    ):
      raise TypeError(
          "Expected ActorHandle for preferred_actor, got"
          f" {type(preferred_actor)}"
      )
    task = _InFlightTask(
        request_id=request_id,
        method_name=method_name,
        args=args,
        kwargs=dict(kwargs) if self._retain_payload else kwargs,
        route_key=route_key,
        preferred_actor=preferred_actor,
    )
    # Increment in_flight BEFORE awaiting dispatch_task so a fast worker
    # completing before dispatch_task's coroutine resumes always finds
    # request_id in _dispatched_tasks[actor].
    self._in_flight += 1
    try:
      await self._dispatch_with_retries(task)
    except BaseException as exc:
      # `task.dispatching` stays True only if another path (the poller or
      # `close()`) already accounted for this task's `_in_flight` slot.
      if not task.dispatching:
        if (
            not self._closed
            and isinstance(exc, Exception)
            and (task.retries > 0 or not isinstance(exc, _CALLER_ERRORS))
        ):
          self._task_unrecovered_total += 1
        self._in_flight = max(0, self._in_flight - 1)
        self._notify_if_zero_flight()
      raise
    return request_id

  def _fail_task_to_queue(self, exc: Exception) -> None:
    """Delivers a terminal `(None, exc)` outcome and releases its slot."""
    if not self._closed:
      self._task_unrecovered_total += 1
    self._response_queue.put_nowait((None, exc))
    self._in_flight = max(0, self._in_flight - 1)
    self._notify_if_zero_flight()

  def _has_surviving_actors(self, excluded_actor: ActorHandle) -> bool:
    if self._closed:
      return False
    actors = self._actors_fn()
    return bool(actors) and excluded_actor not in actors

  def _can_retry(self, task: _InFlightTask, failed_actor: ActorHandle) -> bool:
    return task.retries < self._max_task_retries and self._has_surviving_actors(
        failed_actor
    )

  def _compute_retry_backoff_s(self, attempt: int, elapsed_s: float) -> float:
    remaining_budget_s = self._poll_retry_budget_s - elapsed_s
    raw_backoff_s = min(
        self._poll_retry_max_backoff_s,
        self._poll_retry_initial_backoff_s * (2 ** min(attempt - 1, 60)),
    )
    return min(raw_backoff_s * random.uniform(0.8, 1.0), remaining_budget_s)

  async def _retry_in_place(
      self,
      actor: ActorHandle,
      task: _InFlightTask,
      exc: TransientTransportError,
  ) -> None:
    """Retries `task` in place on `actor` after a transient dispatch error.

    Tasks that fail on the same worker share one `_WorkerRetryState`: one
    waiter at a time sends a probe, at most one per backoff interval, and the
    worker is declared unreachable once `MAX_IN_PLACE_DISPATCH_ATTEMPTS` or
    `poll_retry_budget_s` is used up. Once a probe succeeds the state is
    dropped, and the remaining waiters re-send their own dispatch concurrently.
    The outage a task waited on still counts toward that task's attempts and
    budget (measured from its first failure), so a task whose re-sends keep
    failing on a flapping worker is bounded too. The state is also dropped when
    its last waiter leaves, so a later blip never inherits a finished outage.

    Args:
      actor: The worker whose `dispatch_task` raised `exc`.
      task: The task whose dispatch outcome is ambiguous.
      exc: The transient error raised by the first dispatch attempt.

    Raises:
      TransientTransportError: If fault tolerance is disabled, or this
        coroutine is being cancelled.
      WorkerUnreachableError: If `actor` was evicted or the retry budget ran
        out.
      RuntimeError: If the session is closed.
    """
    curr = asyncio.current_task()
    if not self._fault_tolerance_enabled or (
        curr is not None and curr.cancelling() > 0
    ):
      raise exc
    if self._poll_retry_budget_s <= 0.0 or MAX_IN_PLACE_DISPATCH_ATTEMPTS <= 1:
      raise WorkerUnreachableError(
          f"Worker {actor!r} failed dispatch attempt 1 for"
          f" request_id={task.request_id!r}: {exc}"
      ) from exc
    retry_start = _monotonic()
    attempts = 1
    while True:
      if self._retry_settled(actor, task, exc):
        return
      state = self._retry_states.get(actor)
      if state is None:
        now = _monotonic()
        elapsed_s = now - retry_start
        state = _WorkerRetryState(
            outage_start=retry_start,
            next_probe_at=now
            + self._compute_retry_backoff_s(attempts, elapsed_s),
            last_error=exc,
            probe_attempts=attempts,
        )
        self._retry_states[actor] = state
      state.waiters += 1
      try:
        if await self._probe_until_recovered(actor, task, state):
          return
      finally:
        state.waiters -= 1
        if state.waiters == 0 and self._retry_states.get(actor) is state:
          del self._retry_states[actor]
      attempts = max(attempts, state.probe_attempts)
      if self._retry_states.get(actor) is not None:
        continue  # A newer outage replaced `state`; wait on that one.
      # Another task's probe succeeded: re-send concurrently.
      if self._retry_settled(actor, task, exc):
        return
      try:
        self._task_retries_total += 1
        await actor.dispatch_task(
            task.request_id, task.method_name, *task.args, **task.kwargs
        )
        return
      except TransientTransportError as replay_exc:
        if curr is not None and curr.cancelling() > 0:
          raise
        exc = replay_exc
        attempts += 1
        elapsed_s = _monotonic() - retry_start
        if (
            attempts >= MAX_IN_PLACE_DISPATCH_ATTEMPTS
            or elapsed_s >= self._poll_retry_budget_s
        ):
          raise WorkerUnreachableError(
              f"Worker {actor!r} failed {attempts} dispatch attempts across"
              f" {elapsed_s:.1f}s for request_id={task.request_id!r}: {exc}"
          ) from exc

  async def _probe_until_recovered(
      self,
      actor: ActorHandle,
      task: _InFlightTask,
      state: _WorkerRetryState,
  ) -> bool:
    """Waits on `state`, probing `actor` with `task` when a probe is due.

    At most one waiter probes at a time (`state.probing`). Every other waiter
    sleeps on `state.wakeup`, so a response the poller delivers for any waiter
    releases that waiter immediately.

    Args:
      actor: The worker being probed.
      task: The task to re-send as the probe.
      state: The worker's current retry state.

    Returns:
      `True` if `task` is done: its own probe succeeded (dropping `state`) or
      the poller delivered its response. `False` if another task's probe
      resolved `state` (or a newer outage replaced it) first.

    Raises:
      WorkerUnreachableError: If `actor` was evicted or the retry budget ran
        out.
      RuntimeError: If the session is closed.
    """
    curr = asyncio.current_task()
    while True:
      # Snapshot before the checks: any change after them sets this event.
      wakeup = state.wakeup
      if self._retry_settled(actor, task, state.last_error):
        return True
      if self._retry_states.get(actor) is not state:
        return False
      if state.probing:
        await wakeup.wait()
        continue
      if state.probe_attempts >= MAX_IN_PLACE_DISPATCH_ATTEMPTS:
        raise WorkerUnreachableError(
            f"Worker {actor!r} failed {state.probe_attempts} dispatch"
            f" attempts for request_id={task.request_id!r}:"
            f" {state.last_error}"
        ) from state.last_error
      delay_s = state.next_probe_at - _monotonic()
      if delay_s > 0.0:
        with contextlib.suppress(asyncio.TimeoutError):
          await asyncio.wait_for(wakeup.wait(), timeout=delay_s)
        continue
      state.probing = True
      try:
        self._task_retries_total += 1
        await actor.dispatch_task(
            task.request_id, task.method_name, *task.args, **task.kwargs
        )
      except TransientTransportError as probe_exc:
        if curr is not None and curr.cancelling() > 0:
          raise
        state.last_error = probe_exc
        state.probe_attempts += 1
        now = _monotonic()
        elapsed_s = now - state.outage_start
        # Checked right after the probe fails, so the last backoff (clamped to
        # the remaining budget) still ends in a probe.
        if elapsed_s >= self._poll_retry_budget_s:
          raise WorkerUnreachableError(
              f"Worker {actor!r} stayed unreachable for {elapsed_s:.1f}s"
              f" across {state.probe_attempts} dispatch attempts for"
              f" request_id={task.request_id!r}: {probe_exc}"
          ) from probe_exc
        state.next_probe_at = now + self._compute_retry_backoff_s(
            state.probe_attempts, elapsed_s
        )
      else:
        if self._retry_states.get(actor) is state:
          del self._retry_states[actor]
        return True
      finally:
        state.probing = False
        state.wake_waiters()

  def _retry_settled(
      self,
      actor: ActorHandle,
      task: _InFlightTask,
      last_error: TransientTransportError,
  ) -> bool:
    """Returns whether `task` no longer needs an in-place retry on `actor`.

    Args:
      actor: The worker `task` is being retried on.
      task: The task being retried.
      last_error: The latest transient error, chained onto raised errors.

    Returns:
      `True` if the poller already delivered `task`'s response.

    Raises:
      RuntimeError: If the session is closed.
      WorkerUnreachableError: If `actor` is no longer retained by the session
        (evicted or replaced).
    """
    if self._dispatched_tasks.get(actor, {}).get(task.request_id) is not task:
      return True
    if self._closed:
      raise RuntimeError("TaskSession is closed.")
    if actor not in self._poll_tasks or not self._is_actor_retained(actor):
      raise WorkerUnreachableError(
          f"Worker {actor!r} failed while retrying"
          f" request_id={task.request_id!r}: {last_error}"
      ) from last_error
    return False

  async def _dispatch_with_retries(self, task: _InFlightTask) -> None:
    """Routes and dispatches `task`, retrying on surviving workers on failure.

    Returns normally once `task` is acknowledged by a worker, or if another
    path (the poller) already settled it. Raises only while this coroutine still
    owns `task` (after removing it from the ledger), or on cancellation.

    Args:
      task: The in-flight task to route and dispatch.

    Raises:
      RuntimeError: If no `ActorHandle`s are registered in the session.
      WorkerUnreachableError: If the target worker raises an unexpected
        transport-level `asyncio.CancelledError`, or fails while dispatching
        with fault tolerance enabled and no retry succeeds.
    """
    while True:
      live_actors = self._actors_fn()
      if not live_actors:
        raise RuntimeError("TaskSession has no registered ActorHandles.")
      preferred = task.preferred_actor
      task.preferred_actor = None
      actor = (
          preferred
          if preferred is not None and preferred in live_actors
          else self._route_fn(live_actors, task.route_key)
      )
      dispatched_map = self._dispatched_tasks.setdefault(actor, {})
      task.dispatching = True
      dispatched_map[task.request_id] = task
      self._ensure_worker_polling(actor)
      dedup_eviction = False
      try:
        if task.retries + task.drain_redirects > 0:
          self._task_retries_total += 1
        try:
          await actor.dispatch_task(
              task.request_id, task.method_name, *task.args, **task.kwargs
          )
        except TransientTransportError as exc:
          dedup_eviction = True
          await self._retry_in_place(actor, task, exc)
        # `_ensure_worker_polling` registered a poller for `actor` above; it
        # can only have disappeared if `_handle_worker_failure(actor, ...)` ran
        # while `dispatch_task` was awaiting.
        if (
            task.request_id in dispatched_map
            and not self._closed
            and actor not in self._poll_tasks
        ):
          if self._fault_tolerance_enabled:
            # `actor` was evicted; never respawn a poller on it.
            dedup_eviction = True
            raise WorkerUnreachableError(
                f"Worker {actor!r} failed while dispatching"
                f" request_id={task.request_id!r}."
            )
          # Without fault tolerance `actor` stays a member (existing
          # behavior): poll it again so this task completes or fails there.
          self._ensure_worker_polling(actor)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        current = asyncio.current_task()
        if (
            isinstance(exc, asyncio.CancelledError)
            and not self._closed
            and current is not None
            and current.cancelling() == 0
        ):
          # Not a cancellation of this coroutine: the transport cancelled the
          # in-flight call, e.g. because the worker's channel was closed after
          # eviction or concurrent unregistration. Treat it as a worker-level
          # transport fault so FT-enabled sessions re-dispatch and FT-disabled
          # drain redirects fail fast via `_fail_task_to_queue` instead of
          # leaking `_in_flight` or surfacing a spurious cancellation.
          cancel_err = WorkerUnreachableError(
              f"Worker {actor!r} dispatch_task raised unexpected"
              f" CancelledError for request_id={task.request_id!r}."
          )
          cancel_err.__cause__ = exc
          exc = cancel_err
        if dispatched_map.get(task.request_id) is not task:
          # The poller already delivered this task's result and released its
          # `_in_flight` slot (or `close()` cleared it).
          if isinstance(exc, Exception):
            task.dispatching = False
            return
          raise
        poller_alive = actor in self._poll_tasks
        del dispatched_map[task.request_id]
        task.dispatching = False
        if not dispatched_map and not self._watches_idle_workers:
          poll_task = self._poll_tasks.pop(actor, None)
          if poll_task is not None and not poll_task.done():
            poll_task.cancel()
        if (
            isinstance(exc, Exception)
            and not isinstance(exc, _CALLER_ERRORS)
            and not self._closed
            and self._fault_tolerance_enabled
            and (current is None or current.cancelling() == 0)
        ):
          if poller_alive or not dedup_eviction:
            self._handle_worker_failure(actor, exc)
          if self._can_retry(task, actor):
            task.retries += 1
            continue
        raise exc
      else:
        task.dispatching = False
        if not self._retain_payload:
          task.args = ()
          task.kwargs = {}
        return

  def _handle_worker_failure(self, actor: ActorHandle, exc: Exception) -> None:
    """Evicts a failed worker and schedules retry or terminal failure for orphans."""
    poll_task = self._poll_tasks.pop(actor, None)
    if (
        poll_task is not None
        and poll_task is not asyncio.current_task()
        and not poll_task.done()
    ):
      poll_task.cancel()
    state = self._retry_states.pop(actor, None)
    if state is not None:
      state.wake_waiters()
    if self._on_worker_unreachable is not None:
      try:
        self._on_worker_unreachable(actor, exc)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception(
            "Error in on_worker_unreachable callback for worker %r", actor
        )
    dispatched_map = self._dispatched_tasks.get(actor)
    if not dispatched_map:
      return
    # Tasks still awaiting `dispatch_task` are owned by their own
    # `_dispatch_with_retries` coroutine, which retries or fails them itself.
    orphaned_tasks = [
        task for task in dispatched_map.values() if not task.dispatching
    ]
    for task in orphaned_tasks:
      dispatched_map.pop(task.request_id, None)
      if self._can_retry(task, actor):
        task.retries += 1
        retry_task = asyncio.create_task(self._retry_or_fail_task(task, exc))
        self._retry_tasks.add(retry_task)
        retry_task.add_done_callback(self._retry_tasks.discard)
      else:
        self._fail_task_to_queue(exc)

  async def _retry_or_fail_task(
      self, task: _InFlightTask, worker_exc: Exception
  ) -> None:
    """Re-dispatches an orphaned `task` onto a surviving worker or fails it."""
    try:
      await self._dispatch_with_retries(task)
    except Exception as retry_exc:  # pylint: disable=broad-exception-caught
      if retry_exc.__cause__ is None and retry_exc is not worker_exc:
        # Keep the original worker failure visible, e.g. when no surviving
        # worker remains to route the retry to.
        retry_exc.__cause__ = worker_exc
      self._fail_task_to_queue(retry_exc)

  def _ensure_worker_polling(self, actor: ActorHandle) -> None:
    if actor in self._poll_tasks:
      return
    if not self._dispatched_tasks.get(actor):
      return
    self._poll_tasks[actor] = asyncio.create_task(self._poll_worker_loop(actor))

  @property
  def _watches_idle_workers(self) -> bool:
    """Whether live workers stay polled while idle so their death is noticed.

    Only meaningful when `on_worker_unreachable` can evict a dead worker from
    the live actors; otherwise a dead idle worker would be polled forever.
    """
    return self._on_worker_unreachable is not None

  def _watch_idle_workers(self) -> None:
    """Starts a long poll on every live worker that has none, even if idle.

    A worker without in-flight tasks is otherwise never polled, so its death
    goes unnoticed until the next RPC to it (e.g. a weight sync round, which
    then fails). The same poll loop that delivers results turns a dead idle
    worker's transport errors into eviction through `on_worker_unreachable`.
    """
    if not self._watches_idle_workers:
      return
    for actor in self._actors_fn():
      if actor not in self._poll_tasks:
        self._poll_tasks[actor] = asyncio.create_task(
            self._poll_worker_loop(actor)
        )

  def _keeps_polling(
      self, actor: ActorHandle, dispatched_map: Dict[str, _InFlightTask]
  ) -> bool:
    """Whether `_poll_worker_loop` should keep polling `actor`."""
    if dispatched_map:
      return True
    return self._watches_idle_workers and actor in self._actors_fn()

  def _is_actor_retained(self, actor: ActorHandle) -> bool:
    """Returns whether `actor` is still retained (routable or draining)."""
    actors_fn = (
        self._retained_actors_fn
        if self._retained_actors_fn is not None
        else self._actors_fn
    )
    return actor in actors_fn()

  def _maybe_redirect_draining(
      self,
      actor: ActorHandle,
      task: _InFlightTask,
      exc: Exception,
  ) -> bool:
    """Marks `actor` draining and schedules a redirect to a surviving actor."""
    if not remote_execution.is_worker_draining(exc):
      return False
    if self._on_actor_draining is not None:
      try:
        self._on_actor_draining(actor)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception(
            "on_actor_draining callback raised for actor %r.", actor
        )
    if (
        task.drain_redirects >= MAX_DRAIN_REDIRECTS
        or not self._has_surviving_actors(actor)
    ):
      return False
    redirect_copy = dataclasses.replace(
        task,
        drain_redirects=task.drain_redirects + 1,
        dispatching=False,
        preferred_actor=None,
    )
    retry_task = asyncio.create_task(
        self._retry_or_fail_task(redirect_copy, exc)
    )
    self._retry_tasks.add(retry_task)
    retry_task.add_done_callback(self._retry_tasks.discard)
    return True

  def _deliver_or_retry_response(
      self,
      actor: ActorHandle,
      task: _InFlightTask,
      response: ExecutionResponse,
  ) -> None:
    """Enqueues a response, or redirects a `WorkerDrainingError` to a survivor."""
    try:
      item: Tuple[Any, Optional[Exception]] = (response.unwrap(), None)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if self._maybe_redirect_draining(actor, task, exc):
        return
      item = (None, exc)
    self._in_flight = max(0, self._in_flight - 1)
    self._response_queue.put_nowait(item)
    self._notify_if_zero_flight()

  async def _poll_worker_loop(self, actor: ActorHandle) -> None:
    """Long-polls a single worker while it has in-flight tasks.

    With `on_worker_unreachable` set, also keeps polling an idle worker while it
    stays in the live actors (see `_watch_idle_workers`).
    """
    # TODO(b/577214994): Detect same-port server restarts for static-handle
    # callers (e.g. via a per-process incarnation token). Discovery-backed
    # rollout workers replace `actor` in `self._actors_fn()` on rejoin, whereas
    # static-handle `TaskSession` callers (pinned by
    # `test_bug_pin_same_port_worker_restart_loses_in_flight_task`) can still
    # reconnect to an empty restarted server and stall.
    outage_start: Optional[float] = None
    retry_attempts = 0
    try:
      while not self._closed:
        dispatched_map = self._dispatched_tasks.setdefault(actor, {})
        if not self._keeps_polling(actor, dispatched_map):
          break
        if (
            dispatched_map
            and (self._fault_tolerance_enabled or outage_start is not None)
            and not self._is_actor_retained(actor)
        ):
          self._handle_worker_failure(
              actor,
              WorkerUnreachableError(
                  f"Worker {actor!r} is no longer retained by the session"
                  " (evicted or replaced) while tasks remained in flight."
              ),
          )
          break
        backoff_s: Optional[float] = None
        try:
          poll_timeout_s = (
              0.0 if outage_start is not None else LONG_POLL_TIMEOUT_S
          )
          response = await actor.poll_responses(timeout_s=poll_timeout_s)
          if self._closed or not self._keeps_polling(actor, dispatched_map):
            break
          outage_start = None
          retry_attempts = 0
          if isinstance(response, ExecutionResponse):
            if not response.request_id:
              raise RuntimeError(
                  "Received ExecutionResponse with missing"
                  f" request_id={response.request_id!r}; in-flight"
                  f" request_ids={sorted(dispatched_map)!r}."
              )
            if response.request_id not in dispatched_map:
              self._stale_responses_total += 1
              logging.log_every_n_seconds(
                  logging.WARNING,
                  "Dropping response for request_id=%r from worker %r that is"
                  " no longer pending (stale_responses_total=%d).",
                  10.0,
                  response.request_id,
                  actor,
                  self._stale_responses_total,
              )
              continue
            task = dispatched_map.pop(response.request_id)
            # Wake retry waiters on this worker so a delivered task stops
            # waiting.
            state = self._retry_states.get(actor)
            if state is not None:
              state.wake_waiters()
            self._deliver_or_retry_response(actor, task, response)
        except asyncio.CancelledError as exc:
          if self._closed or not self._keeps_polling(actor, dispatched_map):
            break
          curr_task = asyncio.current_task()
          if curr_task is not None and curr_task.cancelling() > 0:
            break
          cancel_err = RuntimeError(
              f"Worker {actor!r} poll_responses raised unexpected"
              " CancelledError while session is active."
          )
          cancel_err.__cause__ = exc
          self._handle_worker_failure(actor, cancel_err)
          break
        except TransientTransportError as exc:
          if self._closed or not self._keeps_polling(actor, dispatched_map):
            break
          if dispatched_map and not self._is_actor_retained(actor):
            evicted_err = WorkerUnreachableError(
                f"Worker {actor!r} is no longer retained by the session"
                f" (evicted or replaced) during a transient poll error: {exc}"
            )
            evicted_err.__cause__ = exc
            self._handle_worker_failure(actor, evicted_err)
            break
          now = _monotonic()
          if outage_start is None:
            outage_start = now
          elapsed_s = now - outage_start
          retry_attempts += 1
          if (
              self._poll_retry_budget_s <= 0.0
              or elapsed_s >= self._poll_retry_budget_s
          ):
            unreachable_err = WorkerUnreachableError(
                f"Worker {actor!r} remained unreachable for {elapsed_s:.1f}s"
                f" (budget {self._poll_retry_budget_s:.1f}s) across"
                f" {retry_attempts} poll retry attempt(s): {exc}"
            )
            unreachable_err.__cause__ = exc
            self._handle_worker_failure(actor, unreachable_err)
            break
          backoff_s = self._compute_retry_backoff_s(retry_attempts, elapsed_s)
          if retry_attempts == 1:
            logging.warning(
                "Transient transport error polling worker %r (attempt %d,"
                " retrying in %.2fs, budget=%.1fs): %s",
                actor,
                retry_attempts,
                backoff_s,
                self._poll_retry_budget_s,
                exc,
            )
          else:
            logging.debug(
                "Transient transport error polling worker %r (attempt %d,"
                " elapsed=%.1fs/%.1fs, retrying in %.2fs): %s",
                actor,
                retry_attempts,
                elapsed_s,
                self._poll_retry_budget_s,
                backoff_s,
                exc,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
          if self._closed or not self._keeps_polling(actor, dispatched_map):
            break
          # Non-transient transport or polling failure on this worker; evict
          # and retry or fail all dispatched tasks on this worker immediately.
          self._handle_worker_failure(actor, exc)
          break
        if backoff_s is not None:
          await asyncio.sleep(backoff_s)
    finally:
      # No respawn here: a normal exit only happens once the worker no longer
      # needs polling (with no `await` in between), and every other exit is
      # either a worker failure handled by `_handle_worker_failure` or session
      # close.
      if self._poll_tasks.get(actor) is asyncio.current_task():
        self._poll_tasks.pop(actor, None)

  async def poll_completed(
      self, timeout_s: float = LONG_POLL_TIMEOUT_S
  ) -> List[Tuple[Any, Optional[Exception]]]:
    """Waits up to `timeout_s` for the first completion, then drains ready items.

    Also starts long polls on idle live workers (see `_watch_idle_workers`), so
    the caller's polling loop keeps every worker watched.
    """
    if self._closed:
      return []
    self._watch_idle_workers()

    batch: List[Tuple[Any, Optional[Exception]]] = []
    # When idle (_in_flight == 0), yield briefly (<= 50ms) so concurrent
    # dispatch coroutines can run without stalling for the full 50s timeout.
    wait_s = (
        min(timeout_s, 0.05)
        if (self._in_flight == 0 and self._response_queue.empty())
        else timeout_s
    )
    try:
      # Block until the first real (result, exc) completion arrives.
      while not batch:
        item = await asyncio.wait_for(
            self._response_queue.get(), timeout=wait_s
        )
        if item is self._sentinel:
          # Sentinel marks _in_flight reaching 0 or session close; return early
          # if drained, otherwise skip stale sentinels when new tasks are in
          # flight or queued behind it.
          if self._in_flight == 0 and self._response_queue.empty():
            return []
          continue
        batch.append(item)
    except asyncio.TimeoutError:
      return []

    # Greedily drain any additional completions already queued by background
    # worker loops.
    while not self._response_queue.empty():
      item = self._response_queue.get_nowait()
      if item is not self._sentinel:
        batch.append(item)
    return batch

  async def as_completed(
      self,
  ) -> AsyncIterator[Tuple[Any, Optional[Exception]]]:
    """Yields `(result, exception)` tuples as tasks complete out-of-order."""
    while not self._closed:
      item = await self._response_queue.get()
      if item is self._sentinel:
        if self._in_flight == 0 and self._response_queue.empty():
          break
        continue
      result, exc = item
      yield result, exc

  async def abandon_in_flight(self) -> None:
    """Abandons in-flight tasks and drains buffered responses without closing.

    Unlike `close()`, leaves `_closed == False` and does not invoke
    `_handle_worker_failure` or evict workers, so an engine reused across
    multiple program runs starts the next run with a clean `_response_queue`.
    Callers should stop submitting new tasks before calling `abandon_in_flight`;
    any poller or retry task spawned during cancellation is also cancelled and
    drained before returning.
    """
    while True:
      for dispatched_map in self._dispatched_tasks.values():
        dispatched_map.clear()
      self._dispatched_tasks.clear()
      self._in_flight = 0
      for state in self._retry_states.values():
        state.wake_waiters()
      self._retry_states.clear()
      tasks = [
          t
          for t in (*self._poll_tasks.values(), *self._retry_tasks)
          if not t.done()
      ]
      if not tasks:
        break
      for t in tasks:
        t.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)
    self._poll_tasks.clear()
    self._retry_tasks.clear()
    old_queue = self._response_queue
    while not old_queue.empty():
      queued = old_queue.get_nowait()
      if queued is not self._sentinel:
        self._stale_responses_total += 1
    self._response_queue = asyncio.Queue()
    old_queue.put_nowait(self._sentinel)

  async def close(self) -> None:
    """Closes the session and cancels all background polling and retry tasks."""
    self._closed = True
    for state in self._retry_states.values():
      state.wake_waiters()
    self._retry_states.clear()
    self._response_queue.put_nowait(self._sentinel)
    tasks = list(self._poll_tasks.values()) + list(self._retry_tasks)
    for t in tasks:
      if not t.done():
        t.cancel()
    if tasks:
      await asyncio.gather(*tasks, return_exceptions=True)
