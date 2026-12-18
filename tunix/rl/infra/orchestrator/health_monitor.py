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

"""Health monitor for the control plane.

Concurrently polls each worker's `heartbeat()` across the WorkerRegistry.
"""

from collections.abc import Callable, Collection
import concurrent.futures
import threading
import time

from absl import logging
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution

# Default cap on concurrent heartbeat RPCs. `ThreadPoolExecutor` starts threads
# only as tasks arrive, so the owned pool grows to one thread per polled worker
# up to this cap; the cap only bounds pathological fleet sizes.
_DEFAULT_MAX_WORKERS: int = 512
# Minimum seconds between repeated over-cap warnings from `poll()`.
_OVER_CAP_WARNING_INTERVAL_S: float = 600.0


class HealthMonitor:
  """Polls registered workers' heartbeat RPCs using a thread pool."""

  def __init__(
      self,
      registry: worker_registry.WorkerRegistry,
      *,
      max_workers: int = _DEFAULT_MAX_WORKERS,
      executor: concurrent.futures.ThreadPoolExecutor | None = None,
      on_heartbeat_result: (
          Callable[[remote_execution.ActorHandle, Exception | None], bool]
          | None
      ) = None,
  ):
    """Initializes the monitor.

    Args:
      registry: Registry whose workers are polled.
      max_workers: Maximum number of concurrent heartbeat RPCs for the owned
        executor. Ignored when `executor` is provided.
      executor: Optional caller-owned executor; not shut down by `close()`.
      on_heartbeat_result: Optional `(handle, exc) -> bool` callback invoked on
        the calling thread of `poll()` after each still-current worker's
        heartbeat completes (`exc=None` on success, whose return value is
        ignored; the raised `Exception` on failure). On failure, return `True`
        to absorb/handle the error and continue polling remaining workers, or
        `False` to abort and re-raise (aborting remaining queued workers in
        subsequent waves when `len(targets) > max_workers` is best-effort
        because the callback runs on the calling thread). When `None`, any
        heartbeat failure sets `abort_event` on the worker thread and re-raises.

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
    self._on_heartbeat_result = on_heartbeat_result
    if executor is not None:
      self._executor = executor
      self._owns_executor = False
    else:
      self._executor = concurrent.futures.ThreadPoolExecutor(
          max_workers=self._max_workers
      )
      self._owns_executor = True
    # Monotonic time of the last over-cap warning, or None if never warned.
    self._last_over_cap_warning_s: float | None = None

  def close(self) -> None:
    """Shuts down the thread pool executor if owned by this monitor."""
    if self._owns_executor:
      self._executor.shutdown(wait=True)

  def _warn_exceeds_max_workers(self, num_workers: int) -> None:
    """Warns that heartbeats run in waves, at most once per interval."""
    now = time.monotonic()
    if (
        self._last_over_cap_warning_s is not None
        and now - self._last_over_cap_warning_s < _OVER_CAP_WARNING_INTERVAL_S
    ):
      return
    self._last_over_cap_warning_s = now
    logging.warning(
        "HealthMonitor: %d workers exceed max_workers=%d, so heartbeats run in"
        " %d waves. Pass a larger HealthMonitor(max_workers=...) to poll them"
        " in one wave.",
        num_workers,
        self._max_workers,
        -(-num_workers // self._max_workers),
    )

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()
    return False

  def _is_current_handle(
      self, wid: str, handle: remote_execution.ActorHandle
  ) -> bool:
    """Returns True if `handle` is still the active registered handle for `wid`."""
    try:
      return self._registry.handle(wid) is handle
    except KeyError:
      return False

  def _poll_worker(
      self,
      info: datatypes.WorkerInfo,
      handle: remote_execution.ActorHandle,
      abort_event: threading.Event,
  ) -> tuple[
      str,
      remote_execution.ActorHandle,
      datatypes.HealthReport | None,
      Exception | None,
  ]:
    """Polls `handle` if still current, skipping concurrent displacements."""
    wid = info.worker_id
    if abort_event.is_set():
      return wid, handle, None, None
    if not self._is_current_handle(wid, handle):
      logging.warning(
          "Worker %r unregistered or re-registered concurrently, skipping"
          " poll.",
          wid,
      )
      return wid, handle, None, None
    try:
      return wid, handle, handle.submit("heartbeat"), None
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if not self._is_current_handle(wid, handle):
        logging.warning(
            "Worker %r unregistered or re-registered during heartbeat, skipping"
            " poll.",
            wid,
        )
        return wid, handle, None, None
      if self._on_heartbeat_result is not None:
        return wid, handle, None, exc
      abort_event.set()
      raise
    except BaseException:
      abort_event.set()
      raise

  def poll(
      self,
      *,
      statuses: Collection[worker_registry.AdmissionStatus] | None = None,
  ) -> dict[str, datatypes.HealthReport]:
    """Polls matching workers once.

    Args:
      statuses: Admission statuses to include, or `None` to poll every
        registered worker regardless of admission status.

    Returns:
      A mapping of worker_id -> the HealthReport captured this poll.
    """
    reports: dict[str, datatypes.HealthReport] = {}
    targets = self._registry.targets(statuses=statuses)
    if self._owns_executor and len(targets) > self._max_workers:
      self._warn_exceeds_max_workers(len(targets))
    abort_event = threading.Event()
    futures = [
        self._executor.submit(self._poll_worker, info, handle, abort_event)
        for info, handle in targets
    ]
    try:
      for future in concurrent.futures.as_completed(futures):
        wid, handle, report, exc = future.result()
        if exc is not None:
          assert self._on_heartbeat_result is not None
          if not self._on_heartbeat_result(handle, exc):
            abort_event.set()
            raise exc
          continue
        if report is None:
          continue
        if self._on_heartbeat_result is not None:
          self._on_heartbeat_result(handle, None)
        reports[wid] = report
    finally:
      abort_event.set()
      for future in futures:
        future.cancel()

    return reports
