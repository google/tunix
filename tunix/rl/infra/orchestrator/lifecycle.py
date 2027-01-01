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

"""Lifecycle driver for bringing a fleet of workers up and down.

Sequences the worker lifecycle (`initialize` -> `compile` -> `start`) across an
entire registry, phase by phase, so every worker finishes one phase before the
next begins (e.g. all compiles happen before any worker starts serving). Also
drives background bring-up (`REGISTERED` -> `PENDING_WEIGHT_SYNC` or `ACTIVE`)
for late-joining rollout workers. Shutdown closes registration, stops background
bring-up, unregisters late-joining workers still in `REGISTERED`, and runs
best-effort `stop()` across every remaining worker.
"""

from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import threading
import time
from typing import Any, TypeAlias

from absl import logging
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution

_INIT_METADATA_KEYS = (
    "trajectory_store_config",
    "drain_timeout_s",
    "partial_rollout",
    "routed_experts_shape",
    "staging_max_bytes",
)
# Default cap on concurrent lifecycle RPCs. `ThreadPoolExecutor` starts threads
# only as tasks arrive, so a pool sized to this cap still runs one thread per
# target worker up to the cap; the cap only bounds pathological fleet sizes.
_DEFAULT_MAX_WORKERS: int = 512

WorkerTarget: TypeAlias = tuple[
    datatypes.WorkerInfo, remote_execution.ActorHandle
]
PreCompileFn: TypeAlias = Callable[
    [Sequence[WorkerTarget]], Mapping[str, Any] | None
]


class LifecycleError(RuntimeError):
  """Aggregated failures from a lifecycle phase across multiple workers."""

  def __init__(self, phase: str, failures: list[tuple[str, BaseException]]):
    self.phase = phase
    self.failures = failures
    detail = "; ".join(f"{wid}: {err!r}" for wid, err in failures)
    super().__init__(f"{phase} failed for {len(failures)} worker(s): {detail}")


class LifecycleDriver:
  """Drives a WorkerRegistry through the worker lifecycle phases."""

  def __init__(
      self,
      registry: worker_registry.WorkerRegistry,
      max_workers: int = _DEFAULT_MAX_WORKERS,
      verify_fn: Callable[[Sequence[datatypes.WorkerInfo]], None] | None = None,
  ):
    """Initializes the driver.

    Args:
      registry: Registry whose workers are brought up and shut down.
      max_workers: Maximum number of concurrent lifecycle RPCs per phase, so
        fleets up to this size run each bring-up and shutdown phase in a single
        wave. Also caps how many late rollout workers are brought up at once;
        each of those holds two threads (one in the late pool, one running its
        RPCs).
      verify_fn: Optional check run on the brought-up workers' `WorkerInfo`s
        after `initialize` and before `compile`; raises to abort bring-up.

    Raises:
      TypeError: If `max_workers` is not an `int`.
      ValueError: If `max_workers` is `< 1`.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, int):
      raise TypeError(
          f"max_workers must be an int, got {type(max_workers).__name__}."
      )
    if max_workers < 1:
      raise ValueError(f"max_workers must be >= 1, got {max_workers}.")
    self._registry = registry
    self._max_workers = max_workers
    self._verify_fn = verify_fn
    self._late_lock = threading.Lock()
    self._late_executor: concurrent.futures.ThreadPoolExecutor | None = None
    self._reconciler_thread: threading.Thread | None = None
    self._bring_up_failures_total = 0

  @property
  def bring_up_failures_total(self) -> int:
    """Number of late or rejoined rollout workers that failed bring-up."""
    with self._late_lock:
      return self._bring_up_failures_total

  def _warn_if_exceeds_max_workers(self, phase: str, num_workers: int) -> None:
    """Warns that `num_workers` RPCs will run in more than one wave."""
    if num_workers <= self._max_workers:
      return
    logging.warning(
        "Lifecycle %s: %d workers exceed max_workers=%d, so RPCs run in %d"
        " waves and the extra workers wait for a free slot. Pass a larger"
        " LifecycleDriver(max_workers=...) to run them in one wave.",
        phase,
        num_workers,
        self._max_workers,
        -(-num_workers // self._max_workers),
    )

  def _run_bring_up_phases(
      self,
      resolved_targets: Sequence[WorkerTarget],
      dummy_data: Any = None,
      *,
      pre_compile_fn: PreCompileFn | None = None,
  ) -> None:
    """Runs initialize -> verify -> pre_compile_fn -> compile -> start.

    When both rollout-only workers and non-rollout workers (e.g. trainer,
    reference) are present, rollout bring-up (`initialize -> verify -> compile
    -> start`) overlaps with non-rollout bring-up (`initialize -> wait for
    verify -> pre_compile_fn -> compile -> start`) so slow rollout compilation
    does not sit idle behind trainer restore and AOT compilation.

    Args:
      resolved_targets: Sequence of `(WorkerInfo, WorkerHandle)` pairs to bring
        up.
      dummy_data: Default dummy input passed to `compile` when `pre_compile_fn`
        does not supply a per-worker payload.
      pre_compile_fn: Optional callback run before `compile` for non-rollout
        workers, returning per-worker dummy data overrides.
    """

    def _init_worker(target: WorkerTarget) -> None:
      info, handle = target
      t0 = time.monotonic()
      resp = handle.submit("initialize")
      metadata = {
          k: resp.metadata[k] for k in _INIT_METADATA_KEYS if k in resp.metadata
      }
      if not self._registry.update_resources(
          info.worker_id, metadata, expected_handle=handle
      ):
        raise RuntimeError(
            f"worker {info.worker_id!r} was unregistered or re-registered"
            " with a different handle during bring-up"
        )
      logging.info(
          "Lifecycle bring-up: worker %r finished initialize in %.2fs.",
          info.worker_id,
          time.monotonic() - t0,
      )

    def _compile_and_start(
        pool: concurrent.futures.ThreadPoolExecutor,
        targets: Sequence[WorkerTarget],
        per_worker_dummy: Mapping[str, Any],
    ) -> None:
      wids = [info.worker_id for info, _ in targets]

      def _compile_worker(target: WorkerTarget) -> None:
        info, handle = target
        worker_dummy = (
            per_worker_dummy[info.worker_id]
            if info.worker_id in per_worker_dummy
            else dummy_data
        )
        handle.submit("compile", worker_dummy)

      t_compile = time.monotonic()
      if wids:
        logging.info("Lifecycle bring-up: starting compile for %s.", wids)
      list(pool.map(_compile_worker, targets))
      if wids:
        logging.info(
            "Lifecycle bring-up: finished compile for %s in %.2fs.",
            wids,
            time.monotonic() - t_compile,
        )
      t_start = time.monotonic()
      if wids:
        logging.info("Lifecycle bring-up: starting start for %s.", wids)
      list(pool.map(lambda target: target[1].submit("start"), targets))
      if wids:
        logging.info(
            "Lifecycle bring-up: finished start for %s in %.2fs.",
            wids,
            time.monotonic() - t_start,
        )

    rollout_only_roles = frozenset({datatypes.Role.ROLLOUT.value})
    rollout_targets = [
        t for t in resolved_targets if t[0].roles == rollout_only_roles
    ]
    other_targets = [
        t for t in resolved_targets if t[0].roles != rollout_only_roles
    ]

    self._warn_if_exceeds_max_workers("bring-up", len(resolved_targets))

    # Single-group fast path (all rollout or all non-rollout): run phase by
    # phase across the group.
    if not rollout_targets or not other_targets:
      worker_ids = [info.worker_id for info, _ in resolved_targets]
      with concurrent.futures.ThreadPoolExecutor(
          max_workers=self._max_workers
      ) as pool:
        if worker_ids:
          logging.info(
              "Lifecycle bring-up: starting initialize for %s.", worker_ids
          )
        list(pool.map(_init_worker, resolved_targets))
        if self._verify_fn is not None:
          self._verify_fn([info for info, _ in resolved_targets])
        per_worker_dummy: Mapping[str, Any] = {}
        if pre_compile_fn is not None:
          resolved_dummies = pre_compile_fn(resolved_targets)
          if resolved_dummies is not None:
            per_worker_dummy = resolved_dummies
        _compile_and_start(pool, resolved_targets, per_worker_dummy)
      return

    # Mixed fleet: overlap rollout bring-up (initialize -> verify -> compile ->
    # start) with non-rollout bring-up (initialize -> wait for verify ->
    # pre_compile_fn -> compile -> start).
    verify_done = threading.Event()
    verify_error: list[BaseException] = []

    def _bring_up_rollouts() -> None:
      rollout_ids = [info.worker_id for info, _ in rollout_targets]
      try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers
        ) as pool:
          logging.info(
              "Lifecycle bring-up: starting initialize for %s.", rollout_ids
          )
          list(pool.map(_init_worker, rollout_targets))
          if self._verify_fn is not None:
            self._verify_fn([info for info, _ in rollout_targets])
          verify_done.set()
          _compile_and_start(pool, rollout_targets, {})
      except BaseException as exc:
        verify_error.append(exc)
        verify_done.set()
        raise

    def _bring_up_others() -> None:
      other_ids = [info.worker_id for info, _ in other_targets]
      with concurrent.futures.ThreadPoolExecutor(
          max_workers=self._max_workers
      ) as pool:
        logging.info(
            "Lifecycle bring-up: starting initialize for %s.", other_ids
        )
        list(pool.map(_init_worker, other_targets))
        verify_done.wait()
        if verify_error:
          return
        per_worker_dummy: Mapping[str, Any] = {}
        if pre_compile_fn is not None:
          resolved_dummies = pre_compile_fn(other_targets)
          if resolved_dummies is not None:
            per_worker_dummy = resolved_dummies
        _compile_and_start(pool, other_targets, per_worker_dummy)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as group_pool:
      f_rollout = group_pool.submit(_bring_up_rollouts)
      f_other = group_pool.submit(_bring_up_others)
      f_rollout.result()
      f_other.result()

  def bring_up(
      self,
      dummy_data: Any = None,
      *,
      pre_compile_fn: PreCompileFn | None = None,
  ) -> None:
    """Runs initialize -> verify -> pre_compile_fn -> compile -> start.

    Brings up all currently `REGISTERED` workers and promotes them to `ACTIVE`
    on completion. Each phase runs across all target workers before the next
    phase begins. If any worker raises an exception during a phase, the
    exception is re-raised after all workers have attempted the phase, preventing
    subsequent phases from running.

    Args:
      dummy_data: Default dummy data each worker uses during `compile`.
      pre_compile_fn: Optional hook called after `initialize` and `verify_fn`
        with the brought-up `(WorkerInfo, ActorHandle)` targets; may return a
        `{worker_id: dummy}` mapping overriding `dummy_data` for `compile`
        (including explicit `None` entries).

    Raises:
      RuntimeError: If a target worker was unregistered or re-registered with a
        different handle during bring-up.
    """
    resolved_targets = self._registry.targets(
        statuses=(worker_registry.AdmissionStatus.REGISTERED,)
    )
    self._run_bring_up_phases(
        resolved_targets, dummy_data, pre_compile_fn=pre_compile_fn
    )
    for info, handle in resolved_targets:
      if not self._registry.set_status(
          info.worker_id,
          worker_registry.AdmissionStatus.ACTIVE,
          expected_handle=handle,
          expected_status=worker_registry.AdmissionStatus.REGISTERED,
      ):
        raise RuntimeError(
            f"worker {info.worker_id!r} was unregistered or re-registered"
            " with a different handle during bring-up"
        )

  def enable_late_registration(
      self,
      *,
      require_weight_sync: bool = True,
  ) -> None:
    """Starts the background reconciler for late-registering rollout workers.

    Only `Role.ROLLOUT` workers may register after initial cluster bring-up, and
    `RolloutWorker.compile` ignores `dummy_data`. If late-registering workers
    ever require warmup data, inject a per-role provider (e.g.
    `warmup_data_fn(info) -> Any`) rather than caching the initial bring-up
    `dummy_data`.

    Args:
      require_weight_sync: If True (default), late rollout workers transition to
        `PENDING_WEIGHT_SYNC` after bring-up and await weight sync promotion. If
        False (e.g. `weight_sync_mode in (None, "none")`), late rollout workers
        transition directly to `ACTIVE`.
    """
    with self._late_lock:
      # Checked under `_late_lock` so a concurrent `shutdown()` cannot finish
      # between this check and starting the reconciler.
      if self._registry.is_closed or self._reconciler_thread is not None:
        return
      self._late_executor = concurrent.futures.ThreadPoolExecutor(
          max_workers=self._max_workers,
          thread_name_prefix="late-rollout-bringup",
      )
      target_status = (
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC
          if require_weight_sync
          else worker_registry.AdmissionStatus.ACTIVE
      )
      self._reconciler_thread = threading.Thread(
          target=self._reconcile_loop,
          args=(target_status,),
          name="late-rollout-reconciler",
          daemon=True,
      )
      self._reconciler_thread.start()

  def _reconcile_loop(
      self, target_status: worker_registry.AdmissionStatus
  ) -> None:
    """Watches `WorkerRegistry` for `REGISTERED` workers and brings them up."""
    rollout_roles = frozenset({datatypes.Role.ROLLOUT.value})
    # Handles already submitted to `_late_executor`. Owned by this thread only.
    # A dispatched worker stays `REGISTERED` until its bring-up finishes, so
    # pruning against the current `REGISTERED` snapshot drops exactly the
    # finished ones (promoted, unregistered, or displaced).
    dispatched: set[remote_execution.ActorHandle] = set()
    while registered := self._registry.wait_for_registered(exclude=dispatched):
      dispatched.intersection_update(handle for _, handle in registered)
      for info, handle in registered:
        if handle in dispatched:
          continue
        # TODO(linchai): Support late registration and background bring-up for
        # non-rollout roles (e.g. trainer/reference) once role-specific warmup
        # data providers and checkpoint recovery are wired up.
        if info.roles != rollout_roles:
          logging.warning(
              "Rejecting late registration for worker %r with non-rollout"
              " roles %s; only %r is permitted after initial bring-up.",
              info.worker_id,
              sorted(info.roles),
              datatypes.Role.ROLLOUT.value,
          )
          self._registry.unregister_handle(handle)
          continue
        with self._late_lock:
          # `shutdown()` cleared the executor; it unregisters all remaining
          # `REGISTERED` workers after joining this thread.
          if self._late_executor is None:
            return
          self._late_executor.submit(
              self._bring_up_late_worker, info, handle, target_status
          )
          dispatched.add(handle)

  def _bring_up_late_worker(
      self,
      info: datatypes.WorkerInfo,
      handle: remote_execution.ActorHandle,
      target_status: worker_registry.AdmissionStatus,
  ) -> None:
    """Brings up a late rollout worker and promotes it to `target_status`."""
    worker_id = info.worker_id
    if self._registry.is_closed:
      self._registry.unregister_handle(handle)
      return
    try:
      self._run_bring_up_phases([(info, handle)])
      if self._registry.set_status(
          worker_id,
          target_status,
          expected_handle=handle,
          expected_status=worker_registry.AdmissionStatus.REGISTERED,
      ):
        logging.info(
            "Late rollout worker %r finished bring-up and entered status %s.",
            worker_id,
            target_status.value,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if self._registry.unregister_handle(handle) is not None:
        with self._late_lock:
          self._bring_up_failures_total += 1
        logging.warning(
            "Late rollout worker %r failed background bring-up; unregistering:"
            " %s",
            worker_id,
            exc,
        )

  # TODO(b/577214994): Add `stop_workers: bool = True` (also on
  # `ClusterOrchestrator.shutdown()`) so `stop_workers_on_exit=False` callers
  # still close registration, the late bring-up executor, and local handles
  # without sending `stop` to remote workers.
  def shutdown(self, *, abort: bool = False) -> None:
    """Closes registration, stops late bring-up tasks, and stops all workers.

    Args:
      abort: Whether this is an abnormal teardown (an unrecoverable error or
        preemption). If True, passes `abort=True` to each worker's `stop` RPC;
        see `Worker.stop`.

    Raises:
      LifecycleError: If stopping any worker fails.
    """
    self._registry.close_registration()
    with self._late_lock:
      reconciler = self._reconciler_thread
      executor = self._late_executor
      self._late_executor = None
    if reconciler is not None and reconciler is not threading.current_thread():
      reconciler.join()
    if executor is not None:
      # Registration is closed, so no new `REGISTERED` workers can appear. Close
      # their handles before waiting on the background executor so in-flight
      # initialize/compile/start RPCs abort immediately and queued futures that
      # get cancelled still have their handles closed.
      for _, handle in self._registry.targets(
          statuses=(worker_registry.AdmissionStatus.REGISTERED,)
      ):
        self._registry.unregister_handle(handle)
      executor.shutdown(wait=True, cancel_futures=True)

    failures: list[tuple[str, BaseException]] = []
    targets = self._registry.targets(statuses=None)
    # Only pass `abort` when set, so a clean shutdown sends the same `stop` RPC
    # as before (older workers and test doubles take no `abort` argument).
    stop_kwargs = {"abort": True} if abort else {}

    def _stop_worker(
        info: datatypes.WorkerInfo, handle: remote_execution.ActorHandle
    ) -> None:
      wid = info.worker_id
      try:
        current_handle = self._registry.handle(wid)
      except KeyError:
        current_handle = None
      if current_handle is not handle:
        logging.warning(
            "Worker %r unregistered concurrently, nothing to stop.", wid
        )
        return
      handle.submit("stop", **stop_kwargs)

    self._warn_if_exceeds_max_workers("shutdown", len(targets))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=self._max_workers
    ) as pool:
      futures = {
          pool.submit(_stop_worker, info, handle): info.worker_id
          for info, handle in targets
      }
      for future in concurrent.futures.as_completed(futures):
        wid = futures[future]
        try:
          future.result()
        except Exception as err:  # pylint: disable=broad-except
          failures.append((wid, err))
    if failures:
      raise LifecycleError("shutdown", failures)
