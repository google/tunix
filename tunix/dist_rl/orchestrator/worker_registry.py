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

"""Worker registry for the orchestrator control plane.

The orchestrator addresses workers by role, not by identity: a role like
"trainer" or "inference" is the unit it schedules against. The `WorkerRegistry`
owns all cluster `ActorHandle`s and `WorkerInfo`s indexed by id and by declared
role, so a fused worker (e.g. one serving both "trainer" and "inference") joins
every matching role query. Role membership is snapshotted at registration time.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
import itertools
import pickle
import threading
import time
from typing import Any

from absl import logging
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.distributed.runtime.discovery import discovery
from tunix.dist_rl.worker import abstract_worker
from tunix.dist_rl.worker import remote_execution

# TODO(b/577214994): Make the liveness probe timeout configurable through the
# cluster or fault-tolerance config.
_LIVENESS_PROBE_TIMEOUT_S = 5.0

AdmissionStatus = datatypes.AdmissionStatus

_STATUS_PRECEDENCE: Mapping[AdmissionStatus, int] = {
    AdmissionStatus.PENDING_WEIGHT_SYNC: 1,
    AdmissionStatus.ACTIVE: 2,
}


@dataclasses.dataclass(frozen=True, slots=True)
class _ChipTransition:
  """Snapshot of a live chip-count change logged outside the registry lock."""

  event: str
  worker_id: str
  before: Mapping[tuple[str, str], int]
  after: Mapping[tuple[str, str], int]
  family: str | None = None


def _higher_status(
    existing: tuple[AdmissionStatus, int] | None,
    status: AdmissionStatus,
    chips: int,
) -> tuple[AdmissionStatus, int]:
  """Returns `(status, chips)` if `status` outranks `existing`, else `existing`."""
  if (
      existing is None
      or _STATUS_PRECEDENCE[status] > _STATUS_PRECEDENCE[existing[0]]
  ):
    return (status, chips)
  return existing


def _emit_chip_transition(transition: _ChipTransition) -> None:
  """Logs a structured chip-delta line outside the registry lock."""
  if all(
      transition.before.get(k, 0) == transition.after.get(k, 0)
      for k in transition.before.keys() | transition.after.keys()
  ):
    return
  active_key = ("all", AdmissionStatus.ACTIVE.value)
  pending_key = ("all", AdmissionStatus.PENDING_WEIGHT_SYNC.value)
  active_before = transition.before.get(active_key, 0)
  active_after = transition.after.get(active_key, 0)
  pending_before = transition.before.get(pending_key, 0)
  pending_after = transition.after.get(pending_key, 0)
  role_summary = ", ".join(
      f"{role}={transition.after[(role, AdmissionStatus.ACTIVE.value)]}"
      for role in sorted(datatypes.COMPUTE_ROLES)
      if (role, AdmissionStatus.ACTIVE.value) in transition.after
  )
  logging.info(
      "[cluster-chips] event=%s worker=%s family=%s"
      " active_total=%d->%d (%+d) pending_total=%d->%d (%+d)"
      " active_by_role={%s}",
      transition.event,
      transition.worker_id,
      transition.family or "unknown",
      active_before,
      active_after,
      active_after - active_before,
      pending_before,
      pending_after,
      pending_after - pending_before,
      role_summary,
  )


@dataclasses.dataclass
class _WorkerEntry:
  """Internal registry record for a single registered worker."""

  info: datatypes.WorkerInfo
  handle: remote_execution.ActorHandle
  status: AdmissionStatus = AdmissionStatus.REGISTERED
  compute_roles: frozenset[str] = frozenset()


def _is_same_instance(a: datatypes.WorkerInfo, b: datatypes.WorkerInfo) -> bool:
  """Returns True when `a` and `b` represent the same live worker process."""
  return (
      bool(a.instance_id)
      and a.instance_id == b.instance_id
      and a.roles == b.roles
      and a.resources.get("address") == b.resources.get("address")
  )


class WorkerRegistry:
  """Single source of truth owning all cluster ActorHandles and WorkerInfos."""

  def __init__(self, *, clock: Callable[[], float] = time.monotonic):
    self._lock = threading.Lock()
    self._condition = threading.Condition(self._lock)
    self._entries: dict[str, _WorkerEntry] = {}
    self._closed: bool = False
    self._clock = clock
    self._last_flush_ts: float = self._clock()
    self._observed_compute_roles: set[str] = set()
    self._chip_seconds: dict[str, float] = {
        role: 0.0 for role in (*datatypes.COMPUTE_ROLES, "all")
    }

  @property
  def is_closed(self) -> bool:
    """Returns whether worker registration has been closed."""
    with self._lock:
      return self._closed

  def close_registration(self) -> None:
    """Closes the registry to any further worker registrations."""
    with self._condition:
      self._closed = True
      self._condition.notify_all()

  def wait_for_registered(
      self, exclude: Collection[remote_execution.ActorHandle]
  ) -> list[tuple[datatypes.WorkerInfo, remote_execution.ActorHandle]]:
    """Blocks until some `REGISTERED` worker's handle is not in `exclude`.

    Args:
      exclude: Handles the caller is already handling.

    Returns:
      Every `REGISTERED` worker, including those in `exclude`, sorted by
      worker_id; or an empty list once registration is closed.
    """
    with self._condition:
      while not self._closed:
        registered = [
            (entry.info, entry.handle)
            for entry in self._matching_entries_locked(
                statuses=(AdmissionStatus.REGISTERED,)
            )
        ]
        if any(handle not in exclude for _, handle in registered):
          return registered
        self._condition.wait()
      return []

  def _compute_chip_counts_locked(self) -> dict[tuple[str, str], int]:
    """Computes pool-deduplicated post-bring-up chip counts by `(role, status)`."""
    per_role_pools: dict[tuple[str, str], tuple[AdmissionStatus, int]] = {}
    all_pools: dict[str, tuple[AdmissionStatus, int]] = {}
    for entry in self._entries.values():
      acc = entry.info.accelerator_info
      if acc is None or entry.status not in _STATUS_PRECEDENCE:
        continue
      all_pools[acc.pool_id] = _higher_status(
          all_pools.get(acc.pool_id), entry.status, acc.num_chips
      )
      for role in entry.compute_roles:
        self._observed_compute_roles.add(role)
        key = (role, acc.pool_id)
        per_role_pools[key] = _higher_status(
            per_role_pools.get(key), entry.status, acc.num_chips
        )

    counts: dict[tuple[str, str], int] = dict.fromkeys(
        itertools.product(
            (*sorted(self._observed_compute_roles), "all"),
            tuple(s.value for s in _STATUS_PRECEDENCE),
        ),
        0,
    )
    for (role, _), (status, chips) in per_role_pools.items():
      counts[(role, status.value)] += chips
    for status, chips in all_pools.values():
      counts[("all", status.value)] += chips
    return counts

  def _chip_transition_locked(
      self,
      event: str,
      worker_id: str,
      before: Mapping[tuple[str, str], int],
      acc: datatypes.AcceleratorInfo | None = None,
  ) -> _ChipTransition:
    """Builds a `_ChipTransition` from `before` to the current chip counts."""
    return _ChipTransition(
        event=event,
        worker_id=worker_id,
        before=before,
        after=self._compute_chip_counts_locked(),
        family=acc.family if acc is not None else None,
    )

  def _flush_chip_seconds_locked(
      self,
  ) -> tuple[dict[tuple[str, str], int], float]:
    """Advances piecewise-constant active chip-seconds up to `self._clock()`."""
    counts = self._compute_chip_counts_locked()
    now = self._clock()
    dt = now - self._last_flush_ts
    if dt > 0.0:
      active_label = AdmissionStatus.ACTIVE.value
      for role in (*datatypes.COMPUTE_ROLES, "all"):
        active_chips = counts.get((role, active_label), 0)
        if active_chips:
          self._chip_seconds[role] += active_chips * dt
      self._last_flush_ts = now
    return counts, self._last_flush_ts

  def chip_counts(self) -> dict[tuple[str, str], int]:
    """Returns pool-deduplicated post-bring-up chip counts by `(role, status)`."""
    with self._lock:
      return self._compute_chip_counts_locked()

  def chip_telemetry_snapshot(self) -> datatypes.ChipTelemetrySnapshot:
    """Atomically flushes and returns live counts and cumulative chip-seconds."""
    with self._lock:
      counts, now = self._flush_chip_seconds_locked()
      return datatypes.ChipTelemetrySnapshot(
          counts=counts,
          chip_seconds=dict(self._chip_seconds),
          timestamp_s=now,
      )

  def _validate_pool_consistency_locked(
      self, worker_id: str, info: datatypes.AcceleratorInfo
  ) -> None:
    """Fails fast if another live worker in `info.pool_id` reports different hardware."""
    expected = (info.accelerator_kind, info.family, info.num_chips)
    for other_wid, other in self._entries.items():
      if other_wid == worker_id or other.info.accelerator_info is None:
        continue
      other_acc = other.info.accelerator_info
      if other_acc.pool_id != info.pool_id:
        continue
      actual = (
          other_acc.accelerator_kind,
          other_acc.family,
          other_acc.num_chips,
      )
      if actual != expected:
        raise ValueError(
            f"AcceleratorInfo mismatch within shared pool {info.pool_id!r}:"
            f" worker {worker_id!r} reported {expected}, but live worker"
            f" {other_wid!r} reported {actual}."
        )

  def _insert_locked(
      self,
      info: datatypes.WorkerInfo,
      handle: remote_execution.ActorHandle,
      override: bool,
  ) -> tuple[remote_execution.ActorHandle | None, _ChipTransition]:
    worker_id = info.worker_id
    if not info.roles:
      raise ValueError(f"worker {worker_id!r} declares no roles")
    if info.accelerator_info is not None:
      raise ValueError(
          f"worker {worker_id!r} passed pre-populated accelerator_info;"
          " AcceleratorInfo must be recorded via set_accelerator_info()"
          " during bring-up."
      )
    if self._closed:
      raise discovery.RegistrationUnavailableError(
          f"Worker registration is closed; cannot register {worker_id!r}."
      )
    if worker_id in self._entries and not override:
      raise ValueError(f"duplicate worker_id: {worker_id!r}")

    before, _ = self._flush_chip_seconds_locked()
    old_entry = self._entries.get(worker_id)
    displaced_handle = (
        old_entry.handle
        if old_entry is not None and old_entry.handle is not handle
        else None
    )
    self._entries[worker_id] = _WorkerEntry(info=info, handle=handle)
    transition = self._chip_transition_locked(
        "displace",
        worker_id,
        before,
        old_entry.info.accelerator_info if old_entry is not None else None,
    )
    self._condition.notify_all()
    return displaced_handle, transition

  def register(
      self, worker: abstract_worker.Worker, override: bool = False
  ) -> datatypes.WorkerInfo:
    """Wraps a local Worker in an InProcessActorHandle and registers it.

    Args:
      worker: The worker to register; its `info()` supplies id and roles.
      override: If true, silently overwrites an existing registration with the
        same id.

    Returns:
      The snapshotted `WorkerInfo`.

    Raises:
      ValueError: If the worker declares no roles, or its id is already
        registered (and `override` is False).
      RuntimeError: If worker registration has been closed.
    """
    info = worker.info()
    handle = remote_execution.InProcessActorHandle(
        remote_execution.InProcessRemoteExecutionServer(worker)
    )
    try:
      with self._condition:
        displaced_handle, transition = self._insert_locked(
            info, handle, override=override
        )
    except BaseException:
      handle.sync_close()
      raise
    _emit_chip_transition(transition)
    if displaced_handle is not None:
      displaced_handle.sync_close()
    return info

  def register_handle(
      self,
      worker_id: str,
      roles: Sequence[datatypes.Role | str],
      handle: remote_execution.ActorHandle,
      *,
      instance_id: str = "",
      resources: Mapping[str, Any] | None = None,
      override: bool = False,
  ) -> datatypes.WorkerInfo:
    """Registers an ActorHandle under its declared id and roles."""
    if not isinstance(handle, remote_execution.ActorHandle):
      raise TypeError(
          "register_handle expects a remote_execution.ActorHandle, got "
          f"{type(handle)}"
      )
    role_names = frozenset(
        role.value if isinstance(role, datatypes.Role) else role
        for role in roles
    )
    info = datatypes.WorkerInfo(
        worker_id=worker_id,
        instance_id=instance_id,
        roles=role_names,
        resources={"remote": True, **dict(resources or {})},
    )
    with self._condition:
      displaced_handle, transition = self._insert_locked(
          info, handle, override=override
      )
    _emit_chip_transition(transition)
    if displaced_handle is not None:
      displaced_handle.sync_close()
    logging.info(
        "Registered remote worker %r with roles %s.",
        worker_id,
        sorted(info.roles),
    )
    return info

  def _is_remote_worker_alive(self, address: str) -> bool:
    """Probes `address` via a short-timeout `heartbeat` RPC."""
    probe = remote_execution.ActorHandle.from_address(
        f"grpc://{address}",
        rpc_timeout_s=_LIVENESS_PROBE_TIMEOUT_S,
    )
    try:
      probe.submit("heartbeat")
      return True
    except Exception:  # pylint: disable=broad-exception-caught
      return False
    finally:
      probe.sync_close()

  def register_from_hostname(
      self,
      hostname: str,
      _: int,
      metadata: bytes,
      rpc_timeout_s: float = 1800.0,
  ) -> datatypes.WorkerInfo:
    """Registers a remote worker handle from a hostname and metadata.

    A worker in `AdmissionStatus.REGISTERED` (before `bring_up`) or a rollout
    worker re-registering under an existing `worker_id` replaces the existing
    entry if it reuses the same address, or if the existing worker at a
    different address fails a `heartbeat` liveness probe.

    Args:
      hostname: Discovered peer hostname or IP address.
      _: Unused discovery server port supplied by the discovery callback.
      metadata: Pickled worker registration metadata dictionary.
      rpc_timeout_s: Per-RPC timeout in seconds for the created `ActorHandle`.

    Returns:
      The registered `WorkerInfo`.

    Raises:
      RuntimeError: If `service_type` is unknown.
      discovery.RegistrationUnavailableError: If registration is closed. It
        is a `RuntimeError`; discovery reports it as `UNAVAILABLE`, so the
        worker retries, e.g. until a restarted orchestrator takes over.
      ValueError: If `worker_id` collides with a worker of a different role, a
        non-rollout worker already promoted past `REGISTERED`, a worker with no
        address, or a live worker at a different address.
    """
    md = pickle.loads(metadata)

    # NB: this should align with workers
    service_type = md["service_type"]
    service_address = f"{hostname}:{md['service_port']}"
    worker_id = md["worker_id"]
    instance_id = md.get("instance_id", "")

    logging.info(
        "Discovered %s service (%s) at %s.",
        service_type,
        worker_id,
        service_address,
    )

    match service_type:
      case "trainer":
        role = datatypes.Role.ACTOR
      case "rollout":
        role = datatypes.Role.ROLLOUT
      case "inference":
        role = datatypes.Role.REFERENCE
      case _:
        raise RuntimeError(f"unknown service type {service_type}")

    resources: dict[str, Any] = {"remote": True, "address": service_address}
    if "trajectory_store_config" in md:
      resources["trajectory_store_config"] = md["trajectory_store_config"]
    info = datatypes.WorkerInfo(
        worker_id=worker_id,
        instance_id=instance_id,
        roles=frozenset({role.value}),
        resources=resources,
    )
    handle = remote_execution.ActorHandle.from_address(
        f"grpc://{service_address}",
        rpc_timeout_s=rpc_timeout_s,
    )
    displaced_handle: remote_execution.ActorHandle | None = None
    transition: _ChipTransition | None = None
    duplicate_info: datatypes.WorkerInfo | None = None
    to_probe: tuple[remote_execution.ActorHandle, str] | None = None
    try:
      with self._condition:
        if self._closed:
          # Fail before the up-to-5s liveness probe below.
          raise discovery.RegistrationUnavailableError(
              f"Worker registration is closed; cannot register {worker_id!r}."
          )
        existing = self._entries.get(worker_id)
        if existing is not None:
          existing_addr = existing.info.resources.get("address")
          if _is_same_instance(existing.info, info):
            # Duplicate `discovery.register` retry from the same live process.
            duplicate_info = existing.info
          # TODO(linchai): Support runtime re-registration for non-rollout roles
          # once trainer/reference worker fault tolerance is implemented.
          elif existing.info.roles != info.roles or (
              existing.status is not AdmissionStatus.REGISTERED
              and role != datatypes.Role.ROLLOUT
          ):
            raise ValueError(
                f"duplicate worker_id {worker_id!r} for role {role.value!r}"
                f" (existing roles {sorted(existing.info.roles)}, status"
                f" {existing.status.value!r}); only pre-bring_up (REGISTERED)"
                " workers or rollout workers support re-registration"
            )
          elif not existing_addr:
            raise ValueError(
                f"duplicate worker_id {worker_id!r}: existing worker"
                " has no address to probe (registered via `register()` or"
                " `register_handle()`)"
            )
          elif existing_addr != service_address:
            # A remote worker at a different address may still be alive: probe
            # it outside the lock before replacing it.
            to_probe = (existing.handle, existing_addr)
        if duplicate_info is None and to_probe is None:
          displaced_handle, transition = self._insert_locked(
              info, handle, override=True
          )
      if to_probe is not None:
        existing_handle, existing_addr = to_probe
        if self._is_remote_worker_alive(existing_addr):
          raise ValueError(
              f"duplicate worker_id {worker_id!r}: existing worker at"
              f" {existing_addr} is still alive when {service_address}"
              " attempted to register"
          )
        with self._condition:
          current = self._entries.get(worker_id)
          if current is not None and (
              current.handle is not existing_handle
              or current.info.roles != info.roles
              or (
                  current.status is not AdmissionStatus.REGISTERED
                  and role != datatypes.Role.ROLLOUT
              )
          ):
            raise ValueError(
                f"duplicate worker_id {worker_id!r}: re-registered"
                f" concurrently or promoted to {current.status.value!r} while"
                f" {service_address} was registering"
            )
          displaced_handle, transition = self._insert_locked(
              info, handle, override=True
          )
    except BaseException:
      handle.sync_close()
      raise
    if duplicate_info is not None:
      handle.sync_close()
      logging.info(
          "Ignoring duplicate discovery registration for %r"
          " (instance_id=%r) at %s.",
          worker_id,
          instance_id,
          service_address,
      )
      return duplicate_info
    if transition is not None:
      _emit_chip_transition(transition)
    if displaced_handle is not None:
      displaced_handle.sync_close()
    logging.info(
        "Registered remote worker %r with roles %s.",
        worker_id,
        sorted(info.roles),
    )
    return info

  def wait_for_workers(
      self,
      min_workers: Mapping[datatypes.Role | str, int],
      timeout: float | None = None,
      *,
      statuses: Collection[AdmissionStatus] | None = None,
  ) -> None:
    """Waits for registered workers to meet the minimum required counts.

    Args:
      min_workers: Mapping from Role or role name to the minimum number of
        workers required.
      timeout: Maximum duration to wait in seconds before raising TimeoutError.
        If None, waits indefinitely until requirements are met.
      statuses: If set, only counts workers in one of these statuses.

    Raises:
      TimeoutError: If the required worker counts are not met within timeout.
    """
    with self._condition:

      def _counts() -> dict[datatypes.Role | str, int]:
        return {
            role: len(self._matching_entries_locked(role, statuses))
            for role in min_workers
        }

      def _satisfied() -> bool:
        current = _counts()
        return all(
            current[role] >= target_count
            for role, target_count in min_workers.items()
        )

      if not self._condition.wait_for(_satisfied, timeout=timeout):
        current_counts = _counts()
        raise TimeoutError(
            f"Timed out after {timeout}s waiting for workers. "
            f"Required: {min_workers}, Current: {current_counts}"
        )
      logging.info(
          "All required workers are ready. Current counts: %s",
          _counts(),
      )

  def update_resources(
      self,
      worker_id: str,
      resources: Mapping[str, Any],
      *,
      expected_handle: remote_execution.ActorHandle,
  ) -> bool:
    """Updates `info.resources` for `worker_id` under the registry lock if `expected_handle` matches."""
    with self._lock:
      entry = self._entries.get(worker_id)
      if entry is None or entry.handle is not expected_handle:
        return False
      entry.info.resources.update(resources)
      return True

  def set_accelerator_info(
      self,
      worker_id: str,
      accelerator_info: datatypes.AcceleratorInfo,
      *,
      expected_handle: remote_execution.ActorHandle,
  ) -> bool:
    """Stores verified `AcceleratorInfo` on `worker_id` if `expected_handle` matches.

    Enforces fail-fast hardware equality across all live workers sharing the
    same `pool_id` and normalizes `worker_id`'s compute roles once on write.

    Args:
      worker_id: Registered worker identifier.
      accelerator_info: Verified `AcceleratorInfo` reported by the worker.
      expected_handle: Handle `worker_id` must still be registered with.

    Returns:
      True if stored, False if `worker_id` is absent or bound to another handle.

    Raises:
      TypeError: If `accelerator_info` is not a `datatypes.AcceleratorInfo`.
      ValueError: If `worker_id` has an invalid compute role or conflicts with
        another live worker in the same `pool_id`.
    """
    if not isinstance(accelerator_info, datatypes.AcceleratorInfo):
      raise TypeError(
          "set_accelerator_info expects datatypes.AcceleratorInfo, got"
          f" {type(accelerator_info).__name__}."
      )
    with self._lock:
      entry = self._entries.get(worker_id)
      if entry is None or entry.handle is not expected_handle:
        return False
      compute_roles = datatypes.normalize_compute_roles(entry.info.roles)
      self._validate_pool_consistency_locked(worker_id, accelerator_info)
      before, _ = self._flush_chip_seconds_locked()
      entry.compute_roles = compute_roles
      entry.info = dataclasses.replace(
          entry.info, accelerator_info=accelerator_info
      )
      transition = self._chip_transition_locked(
          "accelerator_info", worker_id, before, accelerator_info
      )
    _emit_chip_transition(transition)
    return True

  def info_for_handle(
      self,
      worker_id: str,
      *,
      expected_handle: remote_execution.ActorHandle,
  ) -> datatypes.WorkerInfo | None:
    """Returns `WorkerInfo` if `worker_id` is still bound to `expected_handle`."""
    with self._lock:
      entry = self._entries.get(worker_id)
      if entry is None or entry.handle is not expected_handle:
        return None
      return entry.info

  def status(self, worker_id: str) -> AdmissionStatus:
    """Returns the current `AdmissionStatus` for `worker_id`."""
    with self._lock:
      return self._entries[worker_id].status

  def set_status(
      self,
      worker_id: str,
      status: AdmissionStatus,
      *,
      expected_handle: remote_execution.ActorHandle,
      expected_status: AdmissionStatus,
  ) -> bool:
    """Moves `worker_id` from `expected_status` to `status`.

    Args:
      worker_id: The worker to update.
      status: The new status.
      expected_handle: The handle `worker_id` must still be registered with.
      expected_status: The status `worker_id` must currently be in.

    Returns:
      Whether the status changed: False if `worker_id` is no longer registered
      with `expected_handle` or is not in `expected_status`.
    """
    with self._condition:
      entry = self._entries.get(worker_id)
      if (
          entry is None
          or entry.handle is not expected_handle
          or entry.status is not expected_status
      ):
        return False
      before, _ = self._flush_chip_seconds_locked()
      entry.status = status
      transition = self._chip_transition_locked(
          f"status:{expected_status.value}->{status.value}",
          worker_id,
          before,
          entry.info.accelerator_info,
      )
      self._condition.notify_all()
    _emit_chip_transition(transition)
    return True

  def unregister(self, worker_id: str) -> None:
    """Removes a worker from the registry and closes its ActorHandle outside the lock."""
    with self._condition:
      before, _ = self._flush_chip_seconds_locked()
      entry = self._entries.pop(worker_id)
      transition = self._chip_transition_locked(
          "unregister", worker_id, before, entry.info.accelerator_info
      )
      self._condition.notify_all()
    _emit_chip_transition(transition)
    entry.handle.sync_close()

  def unregister_handle(
      self, handle: remote_execution.ActorHandle
  ) -> datatypes.WorkerInfo | None:
    """Evicts the worker owning `handle` (if still registered) and closes it.

    Args:
      handle: The `ActorHandle` of the worker to evict.

    Returns:
      The evicted `WorkerInfo`, or None if `handle` is not registered.
    """
    with self._condition:
      worker_id = next(
          (wid for wid, e in self._entries.items() if e.handle is handle), None
      )
      if worker_id is None:
        return None
      before, _ = self._flush_chip_seconds_locked()
      entry = self._entries.pop(worker_id)
      transition = self._chip_transition_locked(
          "evict", worker_id, before, entry.info.accelerator_info
      )
      self._condition.notify_all()
    _emit_chip_transition(transition)
    handle.sync_close()
    return entry.info

  def close(self) -> None:
    """Closes all registered ActorHandles outside the lock and clears registry state."""
    with self._condition:
      before, _ = self._flush_chip_seconds_locked()
      handles = [self._entries[wid].handle for wid in sorted(self._entries)]
      self._entries.clear()
      transition = self._chip_transition_locked("close", "*", before)
      self._closed = True
      self._condition.notify_all()
    _emit_chip_transition(transition)

    errors: list[BaseException] = []
    for handle in handles:
      try:
        handle.sync_close()
      except Exception as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)
    if errors:
      raise RuntimeError(
          f"Failed to close {len(errors)} ActorHandle(s): {errors!r}"
      ) from errors[0]

  def _matching_entries_locked(
      self,
      role: datatypes.Role | str | None = None,
      statuses: Collection[AdmissionStatus] | None = None,
  ) -> list[_WorkerEntry]:
    """Returns entries sorted by `worker_id` matching `role` and `statuses`."""
    allowed = None if statuses is None else frozenset(statuses)
    return [
        entry
        for _, entry in sorted(self._entries.items())
        if (role is None or role in entry.info.roles)
        and (allowed is None or entry.status in allowed)
    ]

  def _matching_entries(
      self,
      role: datatypes.Role | str | None = None,
      statuses: Collection[AdmissionStatus] | None = None,
  ) -> list[_WorkerEntry]:
    with self._lock:
      return self._matching_entries_locked(role, statuses)

  def handle(self, worker_id: str) -> remote_execution.ActorHandle:
    with self._lock:
      return self._entries[worker_id].handle

  def handles(
      self,
      role: datatypes.Role | str,
      *,
      statuses: Collection[AdmissionStatus] | None = (AdmissionStatus.ACTIVE,),
  ) -> list[remote_execution.ActorHandle]:
    """Returns the (possibly empty) list of ActorHandles serving `role`.

    Args:
      role: Role to look up.
      statuses: Statuses to include. Defaults to `ACTIVE` only, so data-plane
        callers never route to workers that are not yet admitted; pass `None` to
        include every registered worker (e.g. before bring-up).
    """
    return [entry.handle for entry in self._matching_entries(role, statuses)]

  def info(self, worker_id: str) -> datatypes.WorkerInfo:
    with self._lock:
      return self._entries[worker_id].info

  def infos(
      self, role: datatypes.Role | str | None = None
  ) -> list[datatypes.WorkerInfo]:
    """Returns WorkerInfos sorted by worker_id (all workers when role is None, or filtered by role)."""
    return [entry.info for entry in self._matching_entries(role)]

  def targets(
      self,
      role: datatypes.Role | str | None = None,
      *,
      statuses: Collection[AdmissionStatus] | None,
  ) -> list[tuple[datatypes.WorkerInfo, remote_execution.ActorHandle]]:
    """Returns `(WorkerInfo, ActorHandle)` pairs sorted by worker_id.

    Args:
      role: Role to filter by, or None for all roles.
      statuses: Statuses to include, or None for every registered worker.
    """
    return [
        (entry.info, entry.handle)
        for entry in self._matching_entries(role, statuses)
    ]

  def targets_with_status(
      self,
      role: datatypes.Role | str | None = None,
      *,
      statuses: Collection[AdmissionStatus] | None,
  ) -> list[
      tuple[datatypes.WorkerInfo, remote_execution.ActorHandle, AdmissionStatus]
  ]:
    """Returns `(info, handle, status)` triples sorted by worker_id.

    Args:
      role: Role to filter by, or None for all roles.
      statuses: Statuses to include, or None for every registered worker.

    Returns:
      List of `(WorkerInfo, ActorHandle, AdmissionStatus)` triples ordered by
      `worker_id`.
    """
    return [
        (entry.info, entry.handle, entry.status)
        for entry in self._matching_entries(role, statuses)
    ]

  def roles(self) -> set[str]:
    with self._lock:
      return set().union(*(e.info.roles for e in self._entries.values()))

  def worker_ids(self) -> list[str]:
    with self._lock:
      return sorted(self._entries)

  def __len__(self) -> int:
    with self._lock:
      return len(self._entries)

  def __contains__(self, worker_id: str) -> bool:
    with self._lock:
      return worker_id in self._entries
