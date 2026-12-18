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

"""Control-plane fault-tolerance policy for distributed RL workers."""

import collections
from collections.abc import Callable, Sequence
import threading
import time
from typing import Literal
import weakref

from absl import logging
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import lifecycle
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import task_session


_monotonic: Callable[[], float] = time.monotonic
_GraceTransition = Literal["recovered", "dropped"]
_ROLLOUT_ONLY_ROLES: frozenset[str] = frozenset({datatypes.Role.ROLLOUT.value})

StagingSlotsFn = Callable[
    [Sequence[tuple[datatypes.WorkerInfo, remote_execution.ActorHandle]]],
    int,
]


def _advance_grace_timer(
    is_below: bool,
    since: float | None,
    now_fn: Callable[[], float],
) -> tuple[float | None, _GraceTransition | None, float | None]:
  """Advances one grace timer, returning `(since, transition, elapsed_s)`."""
  if not is_below:
    return None, ("recovered" if since is not None else None), None
  now = now_fn()
  if since is None:
    return now, "dropped", 0.0
  return since, None, now - since


class RolloutCapacityError(RuntimeError):
  """Raised when active rollout capacity stays below the configured floor."""


class FaultToleranceManager:
  """Applies `FaultToleranceConfig` to worker eviction and task retries.

  Derives the `TaskSession` fault-tolerance config, evicts unreachable worker
  handles from `WorkerRegistry`, enforces the rollout capacity floor, and
  aggregates `ft/*` fleet gauges and cumulative fault-tolerance counters. Holds
  no task ledger; worker bring-up, admission, and shutdown belong to
  `LifecycleDriver`.
  """

  def __init__(
      self,
      registry: worker_registry.WorkerRegistry,
      config: datatypes.FaultToleranceConfig | None = None,
      *,
      lifecycle_driver: lifecycle.LifecycleDriver | None = None,
  ):
    """Initializes the manager.

    Args:
      registry: Registry that unreachable worker handles are evicted from.
      config: Fault-tolerance config; `None` uses the defaults (disabled).
      lifecycle_driver: Optional lifecycle driver exposing late rollout worker
        bring-up failure counters.
    """
    self._registry = registry
    self._config = (
        config if config is not None else datatypes.FaultToleranceConfig()
    )
    self._lifecycle_driver = lifecycle_driver
    self._lock = threading.Lock()
    # Serializes `_update_rollout_capacity_state()` outside `self._lock` so
    # `slots_fn` never blocks `metrics()` while concurrent callers cannot commit
    # stale capacity snapshots. Lock order: `_capacity_lock` -> `registry._lock`
    # / `self._lock`.
    self._capacity_lock = threading.Lock()
    self._task_session_evictions_total = 0
    self._weight_sync_evictions_total = 0
    self._heartbeat_failed_since: weakref.WeakKeyDictionary[
        remote_execution.ActorHandle, float
    ] = weakref.WeakKeyDictionary()
    self._promoted_total = 0
    self._peak_active_rollout_workers = 0
    self._below_min_workers_since: float | None = None
    self._staging_slots_fn: StagingSlotsFn | None = None
    self._required_staging_slots: int = 0
    self._below_staging_slots_since: float | None = None

  @property
  def config(self) -> datatypes.FaultToleranceConfig:
    """Returns the active `FaultToleranceConfig`."""
    return self._config

  @property
  def weight_sync_evictions_total(self) -> int:
    """Returns cumulative rollout evictions triggered by weight sync."""
    with self._lock:
      return self._weight_sync_evictions_total

  @property
  def peak_active_rollout_workers(self) -> int:
    """Returns the highest `ACTIVE` rollout worker count observed so far."""
    with self._lock:
      return self._peak_active_rollout_workers

  def record_rejoin_promoted(self) -> None:
    """Counts a late-arriving or rejoined rollout worker promoted to ACTIVE."""
    with self._lock:
      self._promoted_total += 1

  def set_staging_slot_floor(
      self,
      slots_fn: StagingSlotsFn | None,
      required_slots: int = 0,
  ) -> None:
    """Installs or clears the cluster-wide Relay staging-slot capacity floor.

    Args:
      slots_fn: Callback receiving the current `ACTIVE` rollout `(WorkerInfo,
        ActorHandle)` sequence (invoked outside `FaultToleranceManager`'s lock)
        and returning total cluster-wide staging slots, or `None` to clear the
        floor. Any `ValueError` or `RuntimeError` raised by `slots_fn` (such as
        missing worker metadata or 0 physical slots) is surfaced immediately by
        `check_rollout_capacity()` without a grace window.
      required_slots: Minimum cluster-wide staging slots required (`<= 0`
        disables the floor).
    """
    with self._lock:
      if slots_fn is None or required_slots <= 0:
        self._staging_slots_fn = None
        self._required_staging_slots = 0
      else:
        self._staging_slots_fn = slots_fn
        self._required_staging_slots = required_slots
      self._below_staging_slots_since = None

  def metrics(
      self,
      *,
      rollout_session: task_session.TaskSession | None = None,
  ) -> dict[str, float]:
    """Returns rollout fleet gauges and cumulative fault-tolerance counters.

    `ft/fleet/*` counts rollout workers in each `AdmissionStatus` now,
    `ft/fleet/rollout_active_ratio` reports `active / peak_active` (or `1.0`
    before any rollout worker has reached `ACTIVE`, indicating no capacity lost
    yet), and `ft/fleet/degraded_sec/*` reports elapsed seconds spent below
    each configured capacity floor (`0.0` when healthy). Every other metric is
    a monotonic total since the manager was created, exported live via
    OpenTelemetry (`common.otel_metrics`).

    `ft/rollout/task_unrecovered_total` counts tasks lost to worker/transport
    faults (retries exhausted, or no surviving worker), not application errors
    returned by a worker (covered by `rollout/status/*_frac` or run abort). A
    non-zero value means the run is aborting because `poll_rollouts()` re-raises
    the terminal error; teardown detaches OTel callbacks before worker stop RPCs
    so live export of the terminal increment is best-effort and it remains
    primarily a log/post-mortem signal.

    Args:
      rollout_session: Optional rollout `TaskSession` supplying cumulative task
        retry, unrecovered task, and stale response counters.
    """
    statuses = collections.Counter(
        status
        for _, _, status in self._registry.targets_with_status(
            datatypes.Role.ROLLOUT, statuses=None
        )
    )
    active = statuses[worker_registry.AdmissionStatus.ACTIVE]
    with self._lock:
      task_session_evictions = self._task_session_evictions_total
      promoted = self._promoted_total
      peak_active = max(self._peak_active_rollout_workers, active)
      below_min_workers_since = self._below_min_workers_since
      below_staging_slots_since = self._below_staging_slots_since
    active_ratio = (
        float(active) / float(peak_active) if peak_active > 0 else 1.0
    )
    now = 0.0
    if (
        below_min_workers_since is not None
        or below_staging_slots_since is not None
    ):
      now = _monotonic()
    return {
        **{
            f"ft/fleet/rollout_{status.value}": float(statuses[status])
            for status in worker_registry.AdmissionStatus
        },
        "ft/fleet/rollout_active_ratio": active_ratio,
        "ft/fleet/degraded_sec/min_workers": (
            0.0
            if below_min_workers_since is None
            else now - below_min_workers_since
        ),
        "ft/fleet/degraded_sec/staging_slots": (
            0.0
            if below_staging_slots_since is None
            else now - below_staging_slots_since
        ),
        "ft/evictions_total/task_session": float(task_session_evictions),
        "ft/rollout/task_retries_total": (
            float(rollout_session.task_retries_total)
            if rollout_session is not None
            else 0.0
        ),
        "ft/rollout/task_unrecovered_total": (
            float(rollout_session.task_unrecovered_total)
            if rollout_session is not None
            else 0.0
        ),
        "ft/rollout/stale_responses_total": (
            float(rollout_session.stale_responses_total)
            if rollout_session is not None
            else 0.0
        ),
        "ft/rejoin/promoted_total": float(promoted),
        "ft/rejoin/bring_up_failures_total": (
            float(self._lifecycle_driver.bring_up_failures_total)
            if self._lifecycle_driver is not None
            else 0.0
        ),
    }

  def _evaluate_min_workers_floor_locked(
      self,
      active: int,
      peak: int,
      now_fn: Callable[[], float],
  ) -> tuple[_GraceTransition | None, RolloutCapacityError | None]:
    """Evaluates the absolute active-worker count floor under `self._lock`."""
    threshold = self._config.min_active_rollout_workers
    if not self._config.enabled or threshold is None or peak == 0:
      return None, None
    grace_s = self._config.min_active_rollout_grace_s
    self._below_min_workers_since, event, elapsed_s = _advance_grace_timer(
        active < threshold, self._below_min_workers_since, now_fn
    )
    if elapsed_s is not None and elapsed_s >= grace_s:
      return (
          event,
          RolloutCapacityError(
              "Active rollout workers remained below minimum count for"
              f" {elapsed_s:.1f}s (grace {grace_s:.1f}s):"
              f" {active} < {threshold} active."
          ),
      )
    return event, None

  def _evaluate_staging_floor_locked(
      self,
      active: int,
      total_slots: int,
      required_slots: int,
      slots_exc: Exception | None,
      now_fn: Callable[[], float],
  ) -> tuple[_GraceTransition | None, Exception | None]:
    """Evaluates a pre-sampled Relay staging-slot count under `self._lock`."""
    if slots_exc is not None:
      return None, slots_exc
    if not self._config.enabled:
      if total_slots < required_slots:
        return (
            None,
            RolloutCapacityError(
                f"Active rollout pool has only {total_slots} staging slots"
                f" across {active} worker(s), below required deadlock-free"
                f" lower bound {required_slots}. Increase"
                " RolloutConfig.staging_max_bytes, rollout_replicas, or"
                " staging_overcommit_factor."
            ),
        )
      return None, None
    grace_s = self._config.min_active_rollout_grace_s
    self._below_staging_slots_since, event, elapsed_s = _advance_grace_timer(
        total_slots < required_slots,
        self._below_staging_slots_since,
        now_fn,
    )
    error = None
    if elapsed_s is not None and elapsed_s >= grace_s:
      error = RolloutCapacityError(
          "Active rollout staging slots remained below required bound for"
          f" {elapsed_s:.1f}s (grace {grace_s:.1f}s): {total_slots} <"
          f" {required_slots} across {active} worker(s)."
      )
    return event, error

  def _update_rollout_capacity_state(self) -> Exception | None:
    """Updates rollout capacity watermarks/timers and returns any floor error."""
    # Serialized by `_capacity_lock` so concurrent callers (for example, a
    # periodic health-monitor poll thread and `check_rollout_capacity()`) cannot
    # commit a stale capacity snapshot over a newer recovery.
    grace_s = self._config.min_active_rollout_grace_s
    now: float | None = None

    def _now() -> float:
      nonlocal now
      if now is None:
        now = _monotonic()
      return now

    with self._capacity_lock:
      targets = self._registry.targets(
          datatypes.Role.ROLLOUT,
          statuses=(worker_registry.AdmissionStatus.ACTIVE,),
      )
      with self._lock:
        slots_fn = self._staging_slots_fn
        required_slots = self._required_staging_slots

      total_slots = 0
      slots_exc: Exception | None = None
      if slots_fn is not None and required_slots > 0:
        try:
          total_slots = slots_fn(targets)
        except (ValueError, RuntimeError) as exc:
          slots_exc = exc

      active = len(targets)
      slots_event: _GraceTransition | None = None
      slots_err: Exception | None = None
      with self._lock:
        if active > self._peak_active_rollout_workers:
          self._peak_active_rollout_workers = active
        peak = self._peak_active_rollout_workers
        # Evaluate both floors before combining so each grace timer advances.
        min_workers_event, min_workers_err = (
            self._evaluate_min_workers_floor_locked(active, peak, _now)
        )
        if (
            slots_fn is not None
            and required_slots > 0
            and self._staging_slots_fn is slots_fn
            and self._required_staging_slots == required_slots
        ):
          slots_event, slots_err = self._evaluate_staging_floor_locked(
              active, total_slots, required_slots, slots_exc, _now
          )
        error: Exception | None = min_workers_err or slots_err

    if min_workers_event == "recovered":
      logging.info(
          "Rollout active worker count recovered to %d >= %d.",
          active,
          self._config.min_active_rollout_workers,
      )
    elif min_workers_event == "dropped":
      logging.warning(
          "Rollout active worker count dropped below minimum: %d < %d; will"
          " abort if not recovered within %.1fs.",
          active,
          self._config.min_active_rollout_workers,
          grace_s,
      )
    if slots_event == "recovered":
      logging.info(
          "Active rollout staging slots recovered to %d >= %d across %d"
          " worker(s).",
          total_slots,
          required_slots,
          active,
      )
    elif slots_event == "dropped":
      logging.warning(
          "Active rollout staging slots dropped below required bound: %d < %d"
          " across %d worker(s); will abort if not recovered within %.1fs.",
          total_slots,
          required_slots,
          active,
          grace_s,
      )
    return error

  def check_rollout_capacity(self) -> None:
    """Updates the peak active rollout count and enforces capacity floors.

    Enforces the absolute active-worker count floor (armed once at least one
    rollout worker has reached `AdmissionStatus.ACTIVE`) and any Relay
    staging-slot floor installed via `set_staging_slot_floor`. Under
    `config.enabled=True`, starts monotonic grace timers on shortfall
    (including at worker eviction via `on_worker_unreachable()`,
    `on_weight_sync_destination_failed()`, or `on_heartbeat_result()`), resets
    them on recovery, and raises
    `RolloutCapacityError` once `config.min_active_rollout_grace_s` elapses.

    Raises:
      RolloutCapacityError: If the active rollout worker count or staging-slot
        count remains below its floor for at least
        `config.min_active_rollout_grace_s` seconds (or immediately when
        `config.enabled=False` for staging slots).
      ValueError: If an active worker is missing required staging metadata.
      RuntimeError: If an active worker has 0 physical staging slots.
    """
    error = self._update_rollout_capacity_state()
    if error is not None:
      raise error

  def task_session_fault_tolerance_config(
      self,
  ) -> task_session.TaskSessionFaultToleranceConfig:
    """Derives the `TaskSessionFaultToleranceConfig` for `TaskSession`."""
    return task_session.TaskSessionFaultToleranceConfig(
        max_task_retries=self._config.effective_max_task_retries,
        on_worker_unreachable=(
            self.on_worker_unreachable if self._config.enabled else None
        ),
    )

  def on_worker_unreachable(
      self,
      handle: remote_execution.ActorHandle,
      exc: Exception,
  ) -> None:
    """Evicts a worker handle that `TaskSession` found unreachable."""
    worker_id = self._registry.unregister_handle(handle)
    if worker_id is None:
      return
    logging.warning(
        "Evicted failed worker %r from WorkerRegistry (task_session): %s",
        worker_id,
        exc,
    )
    # Arm the capacity grace timer at eviction time without raising inside
    # TaskSession's callback; check_rollout_capacity() raises on the next poll
    # or weight-sync boundary once the grace window elapses.
    self._update_rollout_capacity_state()
    with self._lock:
      self._heartbeat_failed_since.pop(handle, None)
      self._task_session_evictions_total += 1

  def on_weight_sync_destination_failed(
      self,
      handle: remote_execution.ActorHandle,
      reason: str,
      allow_active: bool = True,
  ) -> bool:
    """Evicts an eligible failed weight-sync destination from `WorkerRegistry`.

    Unpromoted `PENDING_WEIGHT_SYNC` newcomers are always evictable so a broken
    late joiner cannot abort a healthy `ACTIVE` fleet even when
    `config.enabled=False`. `ACTIVE` destinations are evictable only when
    `config.enabled=True` and `allow_active=True` (transport faults and
    delta-stale resets), keeping application and local validation errors
    fail-fast on `ACTIVE` workers.

    Args:
      handle: The exact `ActorHandle` of the failed destination (ABA-safe).
      reason: Human-readable failure reason logged on eviction.
      allow_active: Whether this failure class is eligible to evict an `ACTIVE`
        worker (True for transport errors and delta-stale resets; False for
        application errors and local preflight/validation/registration errors).

    Returns:
      True if the handle was evicted or was already absent from the registry,
      False if the handle is still registered with a disallowed status.
    """
    if self._config.enabled and allow_active:
      allowed = (
          worker_registry.AdmissionStatus.ACTIVE,
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
    else:
      allowed = (worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,)
    worker_id = self._registry.unregister_handle(
        handle,
        allowed_statuses=allowed,
        allowed_roles=(datatypes.Role.ROLLOUT,),
    )
    if worker_id is None:
      return all(
          registered_handle is not handle
          for registered_handle in self._registry.handles(
              role=None, statuses=None
          )
      )
    logging.warning(
        "Evicted failed rollout destination %r from WorkerRegistry"
        " (weight_sync): %s",
        worker_id,
        reason,
    )
    self._update_rollout_capacity_state()
    with self._lock:
      self._heartbeat_failed_since.pop(handle, None)
      self._weight_sync_evictions_total += 1
    return True

  def on_heartbeat_result(
      self,
      handle: remote_execution.ActorHandle,
      exc: Exception | None,
  ) -> bool:
    """Records a heartbeat outcome and evicts a rollout-only worker past budget.

    When `exc is None` (healthy heartbeat), clears any consecutive-failure timer
    for `handle` and returns `True`. When `exc` is an exception, returns `False`
    if `config.enabled=False` or `handle` is not a rollout-only worker (for
    example, `ACTOR` or a fused `ACTOR` + `ROLLOUT` worker) so the caller fails
    fast. Already-absent handles return `True` after clearing any stale timer.
    Registered rollout-only workers start a monotonic timer on the first
    consecutive failure and are evicted (ABA-safe) once elapsed time reaches
    `config.effective_poll_retry_budget_s` (`0.0` evicts on the first failure).

    Args:
      handle: The exact `ActorHandle` whose heartbeat RPC completed (ABA-safe).
      exc: Exception raised by the heartbeat RPC, or `None` on success.

    Returns:
      True if the outcome was handled (success, already absent, still within
      retry budget, or evicted); False if the caller should propagate `exc`.
    """
    if exc is None:
      with self._lock:
        self._heartbeat_failed_since.pop(handle, None)
      return True
    if not self._config.enabled:
      return False
    match = next(
        (
            info
            for info, registered in self._registry.targets(statuses=None)
            if registered is handle
        ),
        None,
    )
    if match is None:
      with self._lock:
        self._heartbeat_failed_since.pop(handle, None)
      return True
    if match.roles != _ROLLOUT_ONLY_ROLES:
      return False
    budget_s = self._config.effective_poll_retry_budget_s
    with self._lock:
      now = _monotonic()
      first_failed_at = self._heartbeat_failed_since.get(handle, now)
      elapsed_s = now - first_failed_at
      should_evict = elapsed_s >= budget_s
      if should_evict:
        self._heartbeat_failed_since.pop(handle, None)
      else:
        self._heartbeat_failed_since[handle] = first_failed_at
    if not should_evict:
      logging.warning(
          "Rollout worker %r heartbeat failed (%.1fs/%.1fs retry budget"
          " elapsed): %s",
          match.worker_id,
          elapsed_s,
          budget_s,
          exc,
      )
      return True
    worker_id = self._registry.unregister_handle(
        handle,
        allowed_roles=(datatypes.Role.ROLLOUT,),
    )
    # Pop again after removal so a concurrent call arriving before
    # `unregister_handle()` completed cannot leave a stale timer behind.
    with self._lock:
      self._heartbeat_failed_since.pop(handle, None)
    if worker_id is None:
      return True
    logging.warning(
        "Evicted failed rollout worker %r from WorkerRegistry (heartbeat,"
        " unhealthy for %.1fs >= %.1fs): %s",
        worker_id,
        elapsed_s,
        budget_s,
        exc,
    )
    self._update_rollout_capacity_state()
    return True
