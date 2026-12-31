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
from collections.abc import Callable
import functools
import threading

from tunix.rl.common import datatypes

WorkerState = datatypes.WorkerState


class AdmissionClosedError(RuntimeError):
  """A request arrived while worker admission is closed (draining, stopped, or staging revoked)."""


class WorkerDrainingError(AdmissionClosedError):
  """A request arrived while the rollout worker is draining or drain-requested."""


def run_threadsafe(
    loop: asyncio.AbstractEventLoop,
    callback: Callable[[], object],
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


class TrafficController:
  """Single owner of rollout worker lifecycle state and sync admission gating.

  Constructible without a running event loop so `RolloutWorker` and
  `RolloutManager` share one authoritative `WorkerState` and sync gate from
  initialization through shutdown.
  """

  def __init__(self, *, initial_state: WorkerState = WorkerState.READY):
    self._lock = threading.RLock()
    self._state = initial_state
    self._drain_requested = initial_state == WorkerState.DRAINING
    self._sync_gate_open: asyncio.Event | None = None
    self._sync_gate_loop: asyncio.AbstractEventLoop | None = None

  def _sync_gate_from_state(self, event: asyncio.Event) -> None:
    """Reconciles `event` with `_state` on the gate's owning event loop."""
    with self._lock:
      if self._sync_gate_open is not event:
        return
      if self._state != WorkerState.SYNCING:
        event.set()
      else:
        event.clear()

  def _get_sync_gate_locked(self) -> asyncio.Event:
    """Returns the sync gate bound to the running loop (must hold `_lock`)."""
    loop = asyncio.get_running_loop()
    if self._sync_gate_open is None or self._sync_gate_loop is not loop:
      if self._sync_gate_loop is not None and self._sync_gate_loop.is_running():
        raise RuntimeError(
            "TrafficController sync gate is already bound to a running event"
            " loop."
        )
      self._sync_gate_open = asyncio.Event()
      self._sync_gate_loop = loop
    self._sync_gate_from_state(self._sync_gate_open)
    return self._sync_gate_open

  def _set_sync_gate_locked(self) -> None:
    event = self._sync_gate_open
    loop = self._sync_gate_loop
    if event is None or loop is None:
      return
    if loop.is_closed():
      self._sync_gate_open = None
      self._sync_gate_loop = None
      return
    run_threadsafe(
        loop,
        functools.partial(self._sync_gate_from_state, event),
        allow_closed=True,
    )

  @property
  def state(self) -> WorkerState:
    """Returns the current worker state."""
    with self._lock:
      return self._state

  @state.setter
  def state(self, new_state: WorkerState) -> None:
    """Validates and applies a lifecycle transition, keeping sync gate in sync."""
    with self._lock:
      if self._state == new_state:
        return
      if not self._state.can_transition_to(new_state):
        raise RuntimeError(
            f"Invalid transition from {self._state.name} to {new_state.name}"
        )
      if self._drain_requested and new_state not in (
          WorkerState.DRAINING,
          WorkerState.STOPPED,
          WorkerState.ERROR,
      ):
        raise RuntimeError(
            f"Invalid transition from {self._state.name} to {new_state.name}"
            " (drain requested)"
        )
      self._state = new_state
      if new_state == WorkerState.DRAINING:
        self._drain_requested = True
      self._set_sync_gate_locked()

  @property
  def is_drain_requested(self) -> bool:
    """Returns whether draining has been requested (latched)."""
    with self._lock:
      return self._drain_requested

  def check_admission_open(self) -> None:
    """Raises if admission is closed (draining, stopped, or not ready/syncing)."""
    with self._lock:
      if self._state == WorkerState.DRAINING or self._drain_requested:
        raise WorkerDrainingError("rollout worker is draining")
      if self._state == WorkerState.STOPPED:
        raise AdmissionClosedError("rollout worker is stopped")
      if self._state not in (WorkerState.READY, WorkerState.SYNCING):
        raise AdmissionClosedError(
            f"rollout worker is not ready (state={self._state.name})"
        )

  async def wait_for_admission(self) -> None:
    """Blocks while paused for `SYNCING`, raising if admission is closed."""
    while True:
      with self._lock:
        self.check_admission_open()
        if self._state != WorkerState.SYNCING:
          return
        gate = self._get_sync_gate_locked()
      await gate.wait()

  def is_admission_open(self) -> bool:
    """Returns True if admission is currently open (`READY`)."""
    with self._lock:
      return self._state == WorkerState.READY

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
          f"Invalid transition from {self._state.name} to DRAINING"
      )

  async def wait_for_sync_exit(self, timeout_s: float | None = None) -> bool:
    """Waits up to `timeout_s` for an active `SYNCING` phase to exit.

    Args:
      timeout_s: Maximum seconds to wait, or `None` to wait indefinitely.

    Returns:
      True if the sync gate opened (sync finished or worker stopped), False on
      timeout.
    """
    with self._lock:
      if self._state != WorkerState.SYNCING:
        return True
      gate = self._get_sync_gate_locked()
    try:
      await asyncio.wait_for(gate.wait(), timeout=timeout_s)
      return True
    except TimeoutError:
      return False

  def transition_to_syncing(self, *, allow_active_sync: bool = False) -> None:
    """Transitions state to `SYNCING` and closes the sync admission gate.

    Args:
      allow_active_sync: When True, permits a call belonging to an already
        active `SYNCING` round (such as H2D `weight_sync`) even if drain was
        latched mid-round.

    Raises:
      WorkerDrainingError: If `DRAINING`, or if drain is latched and
        `allow_active_sync` is False.
      AdmissionClosedError: If `STOPPED`.
      RuntimeError: If transitioning from another invalid state.
    """
    with self._lock:
      if self._state == WorkerState.STOPPED:
        if self._drain_requested:
          raise WorkerDrainingError(
              "Invalid transition from STOPPED to SYNCING (drain requested)"
          )
        raise AdmissionClosedError("Invalid transition from STOPPED to SYNCING")
      if self._state == WorkerState.DRAINING:
        raise WorkerDrainingError("Invalid transition from DRAINING to SYNCING")
      if self._drain_requested and not allow_active_sync:
        raise WorkerDrainingError(
            f"Invalid transition from {self._state.name} to SYNCING"
            " (drain requested)"
        )
      if self._state == WorkerState.SYNCING:
        return
      if not self._state.can_transition_to(WorkerState.SYNCING):
        raise RuntimeError(
            f"Invalid transition from {self._state.name} to SYNCING"
        )
      self._state = WorkerState.SYNCING
      self._set_sync_gate_locked()

  def reopen(self) -> bool:
    """Exits `SYNCING` to `READY`, or atomically to `DRAINING` if latched.

    Returns:
      True if admission is `READY`, False if `DRAINING`, `STOPPED`,
      transitioned to `DRAINING` due to a latched drain request, or in another
      non-`READY` state.
    """
    with self._lock:
      if self._state != WorkerState.SYNCING:
        return self._state == WorkerState.READY
      if self._drain_requested:
        self._state = WorkerState.DRAINING
        self._set_sync_gate_locked()
        return False
      self._state = WorkerState.READY
      self._set_sync_gate_locked()
      return True

  def stop(self) -> None:
    """Permanently transitions to `STOPPED` and wakes blocked waiters."""
    self.state = WorkerState.STOPPED
