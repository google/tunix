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

"""Traffic controller for rollout worker admission and state management."""

import asyncio
import threading
from typing import Any

from tunix.rl.common import datatypes

WorkerState = datatypes.WorkerState


class AdmissionClosedError(RuntimeError):
  """A request arrived while worker admission is closed (draining, stopped, or staging revoked)."""


class TrafficController:
  """Encapsulates worker lifecycle state and task admission control.

  Provides a single source of truth for the rollout worker's state and active
  async tasks, avoiding distributed locks across the worker and manager.
  """

  def __init__(self):
    self._loop = asyncio.get_running_loop()
    self._lock = threading.RLock()
    self._state = WorkerState.READY
    self._drain_requested = False
    self._sync_gate_open = asyncio.Event()
    self._run_threadsafe(self._loop, self._sync_gate_open.set)
    self._active_tasks: set[asyncio.Task[Any]] = set()

  def _run_threadsafe(
      self,
      loop: asyncio.AbstractEventLoop,
      callback,
      *,
      allow_closed: bool = False,
  ) -> None:
    """Runs `callback` on `loop`, optionally ignoring closed-loop teardown."""
    try:
      current_loop = asyncio.get_running_loop()
    except RuntimeError:
      current_loop = None
    if current_loop is loop:
      callback()
      return
    try:
      loop.call_soon_threadsafe(callback)
    except RuntimeError:
      if not (allow_closed and loop.is_closed()):
        raise

  @property
  def state(self) -> WorkerState:
    """Returns the current worker state."""
    with self._lock:
      return self._state

  @property
  def is_drain_requested(self) -> bool:
    """Returns whether draining has been requested (latched)."""
    with self._lock:
      return self._drain_requested

  def check_admission_open(self) -> None:
    """Raises `AdmissionClosedError` if draining, drain-requested, or stopped."""
    with self._lock:
      if self._state == WorkerState.STOPPED:
        raise AdmissionClosedError("rollout worker is stopped")
      if self._state == WorkerState.DRAINING or self._drain_requested:
        raise AdmissionClosedError("rollout worker is draining")

  async def wait_for_admission(self) -> None:
    """Blocks while paused for `SYNCING`, raising `AdmissionClosedError` if closed."""
    self.check_admission_open()
    await self._sync_gate_open.wait()
    self.check_admission_open()

  def is_admission_open(self) -> bool:
    """Returns True if admission is currently open (`READY`)."""
    with self._lock:
      return self._state == WorkerState.READY

  def try_admit(self, task: asyncio.Task[Any]) -> bool:
    """Attempts to admit a task if the gate is open.

    If admission is open and the state is READY, the task is tracked.
    If not, the task is immediately cancelled.

    Args:
      task: An asyncio.Task to admit.

    Returns:
      True if admitted, False if rejected.
    """
    with self._lock:
      if self._state != WorkerState.READY:
        self._run_threadsafe(task.get_loop(), task.cancel)
        return False
      self.track(task)
      return True

  def track(self, task: asyncio.Task[Any]) -> None:
    """Tracks an in-flight task; it removes itself on completion."""
    with self._lock:
      self._active_tasks.add(task)
    task.add_done_callback(self._on_task_done)

  def _on_task_done(self, task: asyncio.Task[Any]) -> None:
    with self._lock:
      self._active_tasks.discard(task)

  def get_active_tasks(self) -> list[asyncio.Task[Any]]:
    """Returns a snapshot of currently running tasks."""
    with self._lock:
      return list(self._active_tasks)

  async def wait_for_active_tasks(self, timeout_s: float | None = None) -> None:
    """Waits for tracked tasks to finish, up to `timeout_s` (or forever if None)."""
    with self._lock:
      tasks = list(self._active_tasks)
    if tasks:
      await asyncio.wait(tasks, timeout=timeout_s)

  def request_drain(self) -> bool:
    """Requests draining, transitioning immediately when `READY` (idempotent).

    When `SYNCING`, latches drain without perturbing the in-flight sync round
    so `reopen()` transitions atomically from `SYNCING` to `DRAINING`.

    Returns:
      True if state is now `DRAINING`, False if still `SYNCING` awaiting
      weight-sync exit.

    Raises:
      RuntimeError: If transitioning from a state other than `READY`,
        `SYNCING`, or `DRAINING`.
    """
    with self._lock:
      if self._state in (WorkerState.READY, WorkerState.DRAINING):
        self._drain_requested = True
        self._state = WorkerState.DRAINING
        return True
      if self._state == WorkerState.SYNCING:
        self._drain_requested = True
        return False
      raise RuntimeError(
          f"Cannot transition to DRAINING from {self._state.value}"
      )

  async def wait_for_sync_exit(self, timeout_s: float | None = None) -> bool:
    """Waits up to `timeout_s` for an active `SYNCING` phase to exit.

    Args:
      timeout_s: Maximum seconds to wait, or `None` to wait indefinitely.

    Returns:
      True if the sync gate opened (sync finished or worker stopped), False on
      timeout.
    """
    if self._sync_gate_open.is_set():
      return True
    if timeout_s is not None and timeout_s <= 0.0:
      return False
    try:
      await asyncio.wait_for(self._sync_gate_open.wait(), timeout=timeout_s)
      return True
    except TimeoutError:
      return False

  def transition_to_syncing(self) -> None:
    """Transitions state to SYNCING and closes admission.

    Raises:
      AdmissionClosedError: If draining, drain-requested, or stopped.
      RuntimeError: If transitioning from another invalid state.
    """
    with self._lock:
      if self._state in (WorkerState.DRAINING, WorkerState.STOPPED):
        raise AdmissionClosedError(
            f"Cannot transition to SYNCING from {self._state.value}"
        )
      if self._drain_requested:
        raise AdmissionClosedError(
            f"Cannot transition to SYNCING from {self._state.value}"
            " (drain requested)"
        )
      if self._state not in (WorkerState.READY, WorkerState.SYNCING):
        raise RuntimeError(
            f"Cannot transition to SYNCING from {self._state.value}"
        )
      self._state = WorkerState.SYNCING
      self._run_threadsafe(self._loop, self._sync_gate_open.clear)

  def reopen(self) -> bool:
    """Reopens admission (`READY`), or enters `DRAINING` if drain was latched.

    Returns:
      True if reopened to `READY`, False if `STOPPED`, `DRAINING`, or
      transitioned to `DRAINING` due to a latched drain request.
    """
    with self._lock:
      if self._state in (WorkerState.STOPPED, WorkerState.DRAINING):
        return False
      if self._drain_requested:
        self._state = WorkerState.DRAINING
        self._run_threadsafe(self._loop, self._sync_gate_open.set)
        return False
      self._state = WorkerState.READY
      self._run_threadsafe(self._loop, self._sync_gate_open.set)
      return True

  def stop_and_cancel_all(self) -> list[asyncio.Task[Any]]:
    """Permanently sets state to STOPPED, closes admission, and cancels tasks.

    Returns:
      A list of the cancelled tasks.
    """
    with self._lock:
      self._state = WorkerState.STOPPED
      # Wake wait_for_admission and wait_for_sync_exit waiters so they observe
      # STOPPED.
      self._run_threadsafe(
          self._loop, self._sync_gate_open.set, allow_closed=True
      )
      tasks = list(self._active_tasks)

    # Cancel outside the lock to avoid reentrancy if callbacks are invoked immediately
    for task in tasks:
      self._run_threadsafe(task.get_loop(), task.cancel, allow_closed=True)
    return tasks
