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

"""Measures how long a device sat idle before and between computations."""

from collections.abc import Callable, Iterator
from concurrent import futures
import contextlib
import dataclasses
import functools
import logging
import queue
import threading
import time
from typing import Any, Protocol, TypeVar

_logger = logging.getLogger(__name__)
_T = TypeVar("_T")
# A call to run on the observer thread, and the future awaiting its result.
_Task = tuple[Callable[[], Any], futures.Future[Any] | None]


@dataclasses.dataclass(frozen=True, slots=True)
class DeviceWindow:
  """Monotonic execution window of one device computation."""

  enter_s: float
  start_s: float
  done_s: float
  ok: bool
  device_tracked: bool

  @property
  def duration_s(self) -> float:
    return max(0.0, self.done_s - self.start_s)

  @property
  def queue_wait_s(self) -> float:
    return max(0.0, self.start_s - self.enter_s)


class WaitSetter(Protocol):
  """Setter yielded by `busy_scope()` for async device readiness handoff."""

  def __call__(
      self,
      wait_until_done: Callable[[], object],
      /,
      *,
      on_start: Callable[[float], None] | None = None,
      on_done: Callable[[DeviceWindow], None] | None = None,
  ) -> None:
    ...


def _run_callback(fn: Callable[..., None], *args: Any) -> None:
  """Invokes an optional observer hook without propagating hook failures."""
  try:
    fn(*args)
  except Exception:  # pylint: disable=broad-exception-caught
    _logger.warning(
        "DeviceIdleTracker observer callback failed.", exc_info=True
    )


@dataclasses.dataclass(frozen=True, slots=True)
class IdleSnapshot:
  """Point-in-time O(1) snapshot of live and cumulative idle time."""

  armed: bool
  phase: str
  current_sec: float
  total_sec: float


class DeviceIdleTracker:
  """Records per-computation and real-time monotonic idle time of a device.

  Dispatch returns before the device finishes, so the caller cannot tell when
  the device became free. Synchronous work that occupies the device is
  bracketed with `busy_scope()`, and asynchronous computations pass a readiness
  callback to the setter yielded by `busy_scope()` so a daemon observer thread
  waits in dispatch order and records how long the device had been free.

  Live OpenTelemetry scrape callbacks read `idle_snapshot()` under `self._lock`
  in `O(1)` without waiting on `wait_until_done()`.

  Threading contract: `busy_scope()`, `flush()`, `reset()`, and `close()` are
  driven sequentially by the owning worker thread; `idle_snapshot()` is safe to
  call from any thread. State ownership: `_free_at`, `_armed`, `_phase`,
  `_sync_busy`, `_async_in_flight`, `_banked_idle_by_phase`, `_error`,
  `_closed`, and `_thread` are guarded by `_lock`; `_idle_times` is confined to
  the observer thread.
  """

  def __init__(
      self,
      clock: Callable[[], float] = time.monotonic,
      *,
      armed: bool,
      initial_phase: str,
  ) -> None:
    self._clock = clock
    self._free_at: float = clock()
    self._last_device_done_s: float = float("-inf")
    self._armed: bool = armed
    self._armed_at: float | None = self._free_at if armed else None
    self._closed_at: float | None = None
    self._phase: str = initial_phase
    self._sync_busy: int = 0
    self._async_device_busy: int = 0
    self._async_in_flight: int = 0
    self._banked_idle_by_phase: dict[str, float] = {}
    self._idle_times: list[float] = []
    self._error: Exception | None = None
    self._lock = threading.Lock()
    self._closed: bool = False
    self._tasks: queue.SimpleQueue[_Task | None] = queue.SimpleQueue()
    self._thread: threading.Thread | None = None

  def _switch_phase_locked(
      self, next_phase: str | None, now: float | None = None
  ) -> None:
    """Banks open idle and transitions into `next_phase`; caller holds lock."""
    if self._closed or next_phase is None or next_phase == self._phase:
      return
    t = self._clock() if now is None else now
    # Bank any open idle into the leaving phase before switching so re-entering
    # that phase later can never regress below a previously scraped total.
    self._bank_open_idle_locked(t)
    self._phase = next_phase
    self._free_at = max(self._free_at, t)

  def idle_snapshot(self) -> IdleSnapshot:
    """Returns a point-in-time `IdleSnapshot` in `O(1)` time.

    Safe to call from background OpenTelemetry reader threads while the
    observer thread is blocked inside `wait_until_done()`. Before `armed` is
    True, `current_sec` and `total_sec` are `0.0`; after `close()`,
    `current_sec` is `0.0` and `total_sec` stays frozen at its final monotonic
    value.
    """
    with self._lock:
      banked = self._banked_idle_by_phase.get(self._phase, 0.0)
      if (
          not self._armed
          or self._closed
          or self._sync_busy > 0
          or self._async_device_busy > 0
      ):
        return IdleSnapshot(
            armed=self._armed,
            phase=self._phase,
            current_sec=0.0,
            total_sec=banked,
        )
      open_idle_s = max(0.0, self._clock() - self._free_at)
      return IdleSnapshot(
          armed=True,
          phase=self._phase,
          current_sec=open_idle_s,
          total_sec=banked + open_idle_s,
      )

  def elapsed_sec(self) -> tuple[float, float] | None:
    """Returns monotonic `(wall_elapsed_s, active_busy_s)`, or None unarmed."""
    with self._lock:
      if not self._armed or self._armed_at is None:
        return None
      now = (
          self._closed_at
          if self._closed and self._closed_at is not None
          else self._clock()
      )
      wall_s = max(0.0, now - self._armed_at)
      is_idle = (
          not self._closed
          and self._sync_busy == 0
          and self._async_device_busy == 0
      )
      open_idle = max(0.0, now - self._free_at) if is_idle else 0.0
      total_idle = sum(self._banked_idle_by_phase.values()) + open_idle
      return wall_s, max(0.0, wall_s - total_idle)

  def _bank_open_idle_locked(self, t: float) -> float:
    """Banks open idle up to `t` if idle; caller must hold `self._lock`."""
    if self._sync_busy > 0 or self._async_device_busy > 0:
      return 0.0
    idle_s = max(0.0, t - self._free_at)
    if self._armed and not self._closed:
      self._banked_idle_by_phase[self._phase] = (
          self._banked_idle_by_phase.get(self._phase, 0.0) + idle_s
      )
    self._free_at = max(self._free_at, t)
    return idle_s

  @contextlib.contextmanager
  def busy_scope(self) -> Iterator[WaitSetter]:
    """Marks the device busy across a host call; optionally hands off a token.

    Entering takes `self._lock`, reads the clock, and banks any open idle
    interval up to entry so live `idle_snapshot()` reads `0.0` current idle
    without ever regressing cumulative phase totals. If the caller passes a
    `wait_until_done` callback to the yielded setter (as `fwd_bwd` does when
    returning a device readiness token), ownership of the busy state transfers
    atomically to the observer thread without dropping to idle in between;
    otherwise the device is marked free on scope exit.

    Yields:
      A `WaitSetter` accepting `wait_until_done` plus optional observer hooks
      `on_start(start_mono_s)` and `on_done(DeviceWindow)` invoked on the
      observer thread before/after awaiting `wait_until_done` (with `t_done`
      sampled before `on_done` and `_async_in_flight` decremented after
      `on_done`). If `close()` prevents handoff on scope exit, `busy_scope()`
      invokes `on_start`/`on_done` directly with `device_tracked=False`.
    """
    with self._lock:
      t_enter = self._clock()
      idle_s = self._bank_open_idle_locked(t_enter)
      self._sync_busy += 1

    wait_fn: Callable[[], object] | None = None
    on_start_fn: Callable[[float], None] | None = None
    on_done_fn: Callable[[DeviceWindow], None] | None = None

    def _set_wait(
        wait_until_done: Callable[[], object],
        /,
        *,
        on_start: Callable[[float], None] | None = None,
        on_done: Callable[[DeviceWindow], None] | None = None,
    ) -> None:
      nonlocal wait_fn, on_start_fn, on_done_fn
      wait_fn = wait_until_done
      on_start_fn = on_start
      on_done_fn = on_done

    body_ok = False
    try:
      yield _set_wait
      body_ok = True
    finally:
      handed_off = False
      if wait_fn is not None:
        handed_off = self._handoff_from_scope(
            idle_s=idle_s,
            t_enter=t_enter,
            wait_until_done=wait_fn,
            on_start=on_start_fn,
            on_done=on_done_fn,
        )
      if not handed_off:
        if wait_fn is not None:
          self._finish_rejected_handoff(
              t_enter=t_enter,
              body_ok=body_ok,
              on_start=on_start_fn,
              on_done=on_done_fn,
          )
        else:
          with self._lock:
            self._sync_busy -= 1
            self._free_at = max(self._free_at, self._clock())

  @property
  def clock(self) -> Callable[[], float]:
    """Returns the monotonic clock driving this tracker."""
    return self._clock

  def _wait_for_pending(self) -> None:
    """Waits for previously queued observer work without mutating idle state."""
    with self._lock:
      if (
          self._thread is None
          or self._closed
          or self._async_in_flight == 0
      ):
        return
    try:
      self._call(lambda: None)
    except RuntimeError:
      # Tracker closed concurrently before the barrier ran.
      pass

  def _finish_rejected_handoff(
      self,
      *,
      t_enter: float,
      body_ok: bool,
      on_start: Callable[[float], None] | None,
      on_done: Callable[[DeviceWindow], None] | None,
  ) -> None:
    """Completes an async handoff rejected on `close()` as a host fallback."""
    with self._lock:
      self._sync_busy -= 1
      t_done = self._clock()
      self._free_at = max(self._free_at, t_done)
      t_start = max(t_enter, self._last_device_done_s) if body_ok else t_enter
      t_win_done = max(t_start, t_done)
      if body_ok:
        self._last_device_done_s = max(self._last_device_done_s, t_win_done)
    if on_start is not None:
      _run_callback(on_start, t_start)
    if on_done is not None:
      _run_callback(
          on_done,
          DeviceWindow(
              enter_s=t_enter,
              start_s=t_start,
              done_s=t_win_done,
              ok=body_ok,
              device_tracked=False,
          ),
      )

  def _complete_sync_window(
      self,
      *,
      enter_s: float,
      start_s: float | None,
      ok: bool,
      on_start: Callable[[float], None] | None,
      on_done: Callable[[DeviceWindow], None] | None,
  ) -> None:
    """Resolves a synchronous `DeviceWindow` and fires deferred callbacks."""
    if start_s is None and ok:
      self._wait_for_pending()
    with self._lock:
      if start_s is not None:
        resolved_start = start_s
      elif ok:
        resolved_start = max(enter_s, self._last_device_done_s)
      else:
        resolved_start = enter_s
      done_s = max(resolved_start, self._clock())
      if ok:
        self._last_device_done_s = max(self._last_device_done_s, done_s)
    if start_s is None and on_start is not None:
      _run_callback(on_start, resolved_start)
    if on_done is not None:
      _run_callback(
          on_done,
          DeviceWindow(
              enter_s=enter_s,
              start_s=resolved_start,
              done_s=done_s,
              ok=ok,
              device_tracked=False,
          ),
      )

  @contextlib.contextmanager
  def sync_window(
      self,
      *,
      on_start: Callable[[float], None] | None = None,
      on_done: Callable[[DeviceWindow], None] | None = None,
      defer_start: bool = False,
  ) -> Iterator[Callable[[], None]]:
    """Brackets a synchronous op with a non-overlapping monotonic `DeviceWindow`.

    When no async work is in flight and `defer_start` is False, invokes
    `on_start(start_s)` immediately on entry. Otherwise defers `on_start` until
    exit, draining pending observer work on normal completion without mutating
    idle state (`_idle_times`, `_phase`, or `_error`).

    Args:
      on_start: Optional callback receiving monotonic `start_s`.
      on_done: Optional callback receiving the resolved `DeviceWindow`
        (`device_tracked=False`).
      defer_start: Always defer `on_start` until exit (used by async-capable
        ops that may cancel the sync fallback via the yielded callable).

    Yields:
      A zero-arg `cancel()` callable that suppresses fallback emission on exit
      when async handoff takes over via `busy_scope()`.
    """
    with self._lock:
      enter_s = self._clock()
      defer = defer_start or self._async_in_flight > 0
      start_s = None if defer else max(enter_s, self._last_device_done_s)
    if start_s is not None and on_start is not None:
      _run_callback(on_start, start_s)

    cancelled = False

    def _cancel() -> None:
      nonlocal cancelled
      cancelled = True

    ok = False
    try:
      yield _cancel
      ok = True
    finally:
      if not cancelled:
        self._complete_sync_window(
            enter_s=enter_s,
            start_s=start_s,
            ok=ok,
            on_start=on_start,
            on_done=on_done,
        )

  def reset(self, *, next_phase: str | None = None) -> None:
    """Banks open idle, arms the tracker, clears waits, and optionally flips.

    When `next_phase` differs from the current phase (for example, re-entering
    `"warmup"` on a checkpoint restore after `"steady"`), switches to
    `next_phase` while keeping per-phase cumulative totals monotonic and
    resetting live `current_sec` to `0.0`.

    Args:
      next_phase: Optional phase label to transition into on reset.
    """
    self._call(functools.partial(self._reset, next_phase))

  def flush(self, *, next_phase: str | None = None) -> tuple[float, ...]:
    """Returns and clears idle times in seconds in dispatch order.

    Waits for every recorded computation to finish first. When `next_phase` is
    provided and no queued computation errored, banks open idle into the
    leaving phase and switches to `next_phase`, keeping per-phase cumulative
    totals monotonic while resetting live `current_sec` to `0.0`.

    Args:
      next_phase: Optional phase to transition into once all queued waits have
        been drained without error.

    Raises:
      Exception: The first error raised while waiting for a computation since
        the last `flush()` or `reset()`.
    """
    return self._call(functools.partial(self._flush, next_phase))

  def close(self, *, wait: bool) -> None:
    """Stops the observer thread, joining it only when `wait=True`.

    With `wait=False` a computation that never finishes cannot block the
    caller: queued work is dropped and pending calls fail.
    """
    with self._lock:
      thread = self._thread
      if not self._closed:
        t = self._clock()
        self._bank_open_idle_locked(t)
        self._closed_at = t
        self._closed = True
        if thread is not None:
          if not wait:
            self._fail_queued_tasks()
          self._tasks.put(None)
    if wait and thread is not None:
      thread.join()

  def _ensure_thread_locked(self) -> None:
    if self._thread is None:
      self._thread = threading.Thread(
          target=self._run, name="device_idle_tracker", daemon=True
      )
      self._thread.start()

  def _handoff_from_scope(
      self,
      *,
      idle_s: float,
      t_enter: float,
      wait_until_done: Callable[[], object],
      on_start: Callable[[float], None] | None = None,
      on_done: Callable[[DeviceWindow], None] | None = None,
  ) -> bool:
    """Transfers busy count from `_sync_busy` to `_async_in_flight`."""
    with self._lock:
      if self._closed:
        return False
      t_dispatch = self._clock()
      self._async_device_busy += 1
      self._async_in_flight += 1
      self._sync_busy -= 1
      self._ensure_thread_locked()
      self._tasks.put((
          functools.partial(
              self._observe,
              idle_s,
              t_enter,
              t_dispatch,
              wait_until_done,
              on_start,
              on_done,
          ),
          None,
      ))
      return True

  def _post(
      self, fn: Callable[[], _T], future: futures.Future[_T] | None = None
  ) -> bool:
    """Queues `fn` for the observer thread; returns False once closed."""
    with self._lock:
      if self._closed:
        return False
      self._ensure_thread_locked()
      self._tasks.put((fn, future))
      return True

  def _call(self, fn: Callable[[], _T]) -> _T:
    """Runs `fn` on the observer thread after all queued work."""
    future: futures.Future[_T] = futures.Future()
    if not self._post(fn, future):
      raise RuntimeError("DeviceIdleTracker is closed.")
    return future.result()

  def _fail_queued_tasks(self) -> None:
    while True:
      try:
        task = self._tasks.get_nowait()
      except queue.Empty:
        return
      if task is not None and task[1] is not None:
        task[1].set_exception(
            RuntimeError("DeviceIdleTracker closed before the call completed.")
        )

  def _run(self) -> None:
    while True:
      task = self._tasks.get()
      if task is None:
        return
      fn, future = task
      if future is None:
        fn()
      else:
        try:
          future.set_result(fn())
        except Exception as exc:  # pylint: disable=broad-exception-caught
          future.set_exception(exc)
      # Do not keep a finished computation alive while idle.
      del task, fn, future

  def _reset(self, next_phase: str | None) -> None:
    with self._lock:
      t = self._clock()
      self._bank_open_idle_locked(t)
      if self._armed_at is None:
        self._armed_at = t
      self._armed = True
      self._free_at = max(self._free_at, t)
      self._switch_phase_locked(next_phase, t)
      self._error = None
    self._idle_times.clear()

  def _observe(
      self,
      idle_s: float,
      t_enter: float,
      t_dispatch: float,
      wait_until_done: Callable[[], object],
      on_start: Callable[[float], None] | None = None,
      on_done: Callable[[DeviceWindow], None] | None = None,
  ) -> None:
    device_busy_done = False
    in_flight_done = False
    try:
      with self._lock:
        short_circuited = self._error is not None
        t_start = max(t_enter, self._last_device_done_s)
        t_done = max(t_start, t_dispatch)
        if short_circuited:
          self._free_at = max(self._free_at, t_dispatch, self._clock())
          self._last_device_done_s = max(self._last_device_done_s, t_done)
          self._async_device_busy -= 1
          device_busy_done = True
      if short_circuited:
        # Short-circuited microbatches never ran `wait_until_done()`, so report
        # `device_tracked=False` and run callbacks before decrementing
        # `_async_in_flight` so `wait_for_pending()` observes all emissions.
        if on_start is not None:
          _run_callback(on_start, t_start)
        if on_done is not None:
          _run_callback(
              on_done,
              DeviceWindow(
                  enter_s=t_enter,
                  start_s=t_start,
                  done_s=t_done,
                  ok=False,
                  device_tracked=False,
              ),
          )
        with self._lock:
          self._async_in_flight -= 1
          in_flight_done = True
        return
      self._idle_times.append(idle_s)
      if on_start is not None:
        _run_callback(on_start, t_start)
      caught: Exception | None = None
      try:
        wait_until_done()
      except Exception as exc:  # pylint: disable=broad-exception-caught
        caught = exc
      # Sample `t_done`, advance `_free_at`, and clear `_async_device_busy`
      # atomically BEFORE invoking `on_done` so live scrapes during callback
      # I/O stay monotonic while `_async_in_flight` keeps `wait_for_pending()`
      # blocked until event emission completes.
      with self._lock:
        if caught is not None:
          self._error = caught
        t_done = max(t_start, self._clock())
        self._free_at = max(self._free_at, t_dispatch, t_done)
        self._last_device_done_s = max(self._last_device_done_s, t_done)
        self._async_device_busy -= 1
        device_busy_done = True
        if on_done is None:
          self._async_in_flight -= 1
          in_flight_done = True
      if on_done is not None:
        _run_callback(
            on_done,
            DeviceWindow(
                enter_s=t_enter,
                start_s=t_start,
                done_s=t_done,
                ok=caught is None,
                device_tracked=True,
            ),
        )
        with self._lock:
          self._async_in_flight -= 1
          in_flight_done = True
    finally:
      if not device_busy_done or not in_flight_done:
        with self._lock:
          self._async_device_busy -= int(not device_busy_done)
          self._async_in_flight -= int(not in_flight_done)

  def _flush(self, next_phase: str | None) -> tuple[float, ...]:
    """Drains per-microbatch idle waits and applies `next_phase` on success."""
    with self._lock:
      error, self._error = self._error, None
      if error is None:
        self._switch_phase_locked(next_phase)
    idle_times = tuple(self._idle_times)
    self._idle_times.clear()
    if error is not None:
      raise error
    return idle_times
