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
import queue
import threading
import time
from typing import Any, TypeVar

_T = TypeVar("_T")
# A call to run on the observer thread, and the future awaiting its result.
_Task = tuple[Callable[[], Any], futures.Future[Any] | None]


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
  `_sync_busy`, `_async_in_flight`, `_banked_idle_s`, `_error`,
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
    self._armed: bool = armed
    self._phase: str = initial_phase
    self._sync_busy: int = 0
    self._async_in_flight: int = 0
    self._banked_idle_s: float = 0.0
    self._idle_times: list[float] = []
    self._error: Exception | None = None
    self._lock = threading.Lock()
    self._closed: bool = False
    self._tasks: queue.SimpleQueue[_Task | None] = queue.SimpleQueue()
    self._thread: threading.Thread | None = None

  def idle_snapshot(self) -> IdleSnapshot:
    """Returns a point-in-time `IdleSnapshot` in `O(1)` time.

    Safe to call from background OpenTelemetry reader threads while the
    observer thread is blocked inside `wait_until_done()`. Before `armed` is
    True, `current_sec` and `total_sec` are `0.0`; after `close()`,
    `current_sec` is `0.0` and `total_sec` stays frozen at its final monotonic
    value.
    """
    with self._lock:
      if (
          not self._armed
          or self._closed
          or self._sync_busy > 0
          or self._async_in_flight > 0
      ):
        return IdleSnapshot(
            armed=self._armed,
            phase=self._phase,
            current_sec=0.0,
            total_sec=self._banked_idle_s,
        )
      open_idle_s = max(0.0, self._clock() - self._free_at)
      return IdleSnapshot(
          armed=True,
          phase=self._phase,
          current_sec=open_idle_s,
          total_sec=self._banked_idle_s + open_idle_s,
      )

  def _bank_open_idle_locked(self, t: float) -> float:
    """Banks open idle up to `t` if idle; caller must hold `self._lock`."""
    if self._sync_busy > 0 or self._async_in_flight > 0:
      return 0.0
    idle_s = max(0.0, t - self._free_at)
    if self._armed and not self._closed:
      self._banked_idle_s += idle_s
    self._free_at = max(self._free_at, t)
    return idle_s

  @contextlib.contextmanager
  def busy_scope(self) -> Iterator[Callable[[Callable[[], object]], None]]:
    """Marks the device busy across a host call; optionally hands off a token.

    Entering takes `self._lock`, reads the clock, and banks any open idle
    interval up to entry so live `idle_snapshot()` reads `0.0` current idle
    without ever regressing cumulative phase totals. If the caller passes a
    `wait_until_done` callback to the yielded setter (as `fwd_bwd` does when
    returning a device readiness token), ownership of the busy state transfers
    atomically to the observer thread without dropping to idle in between;
    otherwise the device is marked free on scope exit.

    Yields:
      A setter `set_wait_until_done(fn)` for async device completion handoff.
    """
    with self._lock:
      idle_s = self._bank_open_idle_locked(self._clock())
      self._sync_busy += 1

    wait_fn: Callable[[], object] | None = None

    def _set_wait(fn: Callable[[], object]) -> None:
      nonlocal wait_fn
      wait_fn = fn

    try:
      yield _set_wait
    finally:
      handed_off = False
      if wait_fn is not None:
        handed_off = self._handoff_from_scope(
            idle_s=idle_s,
            wait_until_done=wait_fn,
        )
      if not handed_off:
        with self._lock:
          self._sync_busy -= 1
          self._free_at = max(self._free_at, self._clock())

  def reset(self) -> None:
    """Banks any open idle, arms the tracker, and clears step waits/errors."""
    self._call(self._reset)

  def flush(self, *, next_phase: str | None = None) -> tuple[float, ...]:
    """Returns and clears idle times in seconds in dispatch order.

    Waits for every recorded computation to finish first. When `next_phase` is
    provided and no queued computation errored, switches subsequent idle
    accumulation to `next_phase`, resetting the active phase total to `0.0` and
    advancing `_free_at` to now so earlier phase idle never leaks into
    `next_phase`.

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
        self._bank_open_idle_locked(self._clock())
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
      wait_until_done: Callable[[], object],
  ) -> bool:
    """Transfers busy count from `_sync_busy` to `_async_in_flight`."""
    with self._lock:
      if self._closed:
        return False
      t_dispatch = self._clock()
      self._async_in_flight += 1
      self._sync_busy -= 1
      self._ensure_thread_locked()
      self._tasks.put((
          functools.partial(
              self._observe,
              idle_s,
              t_dispatch,
              wait_until_done,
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

  def _reset(self) -> None:
    with self._lock:
      t = self._clock()
      self._bank_open_idle_locked(t)
      self._armed = True
      self._free_at = max(self._free_at, t)
      self._error = None
    self._idle_times.clear()

  def _observe(
      self,
      idle_s: float,
      t_dispatch: float,
      wait_until_done: Callable[[], object],
  ) -> None:
    decremented = False
    try:
      with self._lock:
        if self._error is not None:
          self._free_at = max(self._free_at, t_dispatch)
          self._async_in_flight -= 1
          decremented = True
          return
      self._idle_times.append(idle_s)
      caught: Exception | None = None
      try:
        wait_until_done()
      except Exception as exc:  # pylint: disable=broad-exception-caught
        caught = exc
      with self._lock:
        if caught is not None:
          self._error = caught
        t_done = self._clock()
        self._free_at = max(self._free_at, t_dispatch, t_done)
        self._async_in_flight -= 1
        decremented = True
    finally:
      if not decremented:
        with self._lock:
          self._async_in_flight -= 1

  def _flush(self, next_phase: str | None) -> tuple[float, ...]:
    """Drains per-microbatch idle waits and applies `next_phase` on success."""
    with self._lock:
      error, self._error = self._error, None
      if (
          error is None
          and not self._closed
          and next_phase is not None
          and next_phase != self._phase
      ):
        self._phase = next_phase
        self._banked_idle_s = 0.0
        self._free_at = max(self._free_at, self._clock())
    idle_times = tuple(self._idle_times)
    self._idle_times.clear()
    if error is not None:
      raise error
    return idle_times
