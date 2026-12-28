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

"""Asynchronous queue and worker thread engine for Trajectory Store."""

import abc
import atexit
from collections.abc import Collection, Sequence
import dataclasses
import queue
import threading
import time
from typing import Any, Final, Generic, TypeVar
import weakref

from absl import logging
import numpy as np
from tunix.trajectory import telemetry as telemetry_lib
from tunix.trajectory import trajectory as trajectory_lib

# Default maximum number of pending WriteTasks buffered in AsyncWriter's queue.
# Bounds queue depth for small-payload writes so storage stalls cannot cause
# unbounded heap growth, pymalloc fragmentation, or Gen-2 GC pauses.
DEFAULT_MAX_QUEUE_SIZE: Final[int] = 10_000

# Default maximum estimated payload bytes buffered in AsyncWriter's queue
# (1 GiB). Bounds memory retention for large-payload writes (such as steps with
# NumPy arrays or long text observations) before hitting `max_queue_size`.
DEFAULT_MAX_QUEUE_BYTES: Final[int] = 1024 * 1024 * 1024

# Fixed per-task byte overhead added to every queued WriteTask estimate to
# cover the task container, TrajectoryMetadata, and TrajectoryMetrics envelope
# without traversing those fields on the caller thread.
_BASE_TASK_OVERHEAD_BYTES: Final[int] = 2048

# Estimated CPython heap bytes per element in a Python list of boxed scalars
# (8-byte pointer plus ~24-28 byte float/int object).
_SCALAR_LIST_ITEM_BYTES: Final[int] = 32

# Fraction of `BatchConfig.max_wait_s` added to `_batch_wait_s` when a backend
# reports a retryable error (+20%, or +50 ms when `max_wait_s == 0.25`).
_BATCH_WAIT_STEP_UP_FRACTION: Final[float] = 0.2

# Fraction of `BatchConfig.max_wait_s` subtracted from `_batch_wait_s` on each
# successful batch (-4%, or -10 ms when `max_wait_s == 0.25`). Because
# step-down is 5x smaller than step-up, 1 error decays in 5 clean batches, 2
# errors decay in 10 clean batches, and full saturation decays in 25 clean
# batches.
_BATCH_WAIT_STEP_DOWN_FRACTION: Final[float] = 0.04


# Default maximum time in seconds `close()` waits for the worker thread to drain
# queued writes before discarding remaining tasks.
DEFAULT_CLOSE_TIMEOUT_S: Final[float] = 60.0


@dataclasses.dataclass(frozen=True)
class BatchConfig:
  """Configuration for adaptive worker write batching.

  When `batch_wait_s == 0.0`, the worker drains any already-queued tasks up to
  `max_items` with zero waiting so backlogged writes coalesce per trajectory.
  On a retryable storage error (`_is_retryable_error`), `batch_wait_s` steps up
  toward `max_wait_s` to wait for more arrivals.

  Attributes:
    max_items: Maximum number of `WriteTask` items collected into one batch.
      Defaults to 32.
    max_wait_s: Upper bound in seconds on how long the worker waits for
      additional tasks when contention-driven waiting is active. Defaults to
      0.25 seconds.
  """

  max_items: int = 32
  max_wait_s: float = 0.25

  def __post_init__(self) -> None:
    """Validates batch item and wait bounds."""
    if self.max_items <= 0:
      raise ValueError(
          f"BatchConfig.max_items must be positive, got {self.max_items}."
      )
    if self.max_wait_s < 0.0:
      raise ValueError(
          f"BatchConfig.max_wait_s must be non-negative, got {self.max_wait_s}."
      )


DEFAULT_BATCH_CONFIG: Final[BatchConfig] = BatchConfig()


@dataclasses.dataclass(frozen=True, kw_only=True)
class WriteTask:
  """Container for an asynchronous trajectory write operation.

  Encapsulates all necessary data transferred across the thread boundary from
  the frontend calling thread (e.g. rollout worker) to the background worker
  thread. `metadata` and `metrics` are always deep copied on initialization so
  caller mutations cannot leak in. `step` is transferred with zero-copy
  ownership by default, or deep copied by `AsyncWriter._enqueue` when the
  writer's `copy_step` is True.
  """

  metadata: trajectory_lib.TrajectoryMetadata | None = None
  step: trajectory_lib.Step | None = None
  run_id: str | None = None
  trajectory_id: str = ""
  metrics: trajectory_lib.TrajectoryMetrics | None = None

  def __post_init__(self) -> None:
    """Deep copies metadata and metrics to isolate caller mutations."""
    if self.metadata is not None:
      object.__setattr__(
          self, "metadata", trajectory_lib.deep_copy(self.metadata)
      )
      if not self.trajectory_id and self.metadata.trajectory_id:
        object.__setattr__(self, "trajectory_id", self.metadata.trajectory_id)
    if self.metrics is not None:
      if not isinstance(self.metrics, trajectory_lib.TrajectoryMetrics):
        raise TypeError(
            "WriteTask.metrics must be an instance of TrajectoryMetrics, got"
            f" {type(self.metrics)!r}."
        )
      object.__setattr__(
          self, "metrics", trajectory_lib.deep_copy(self.metrics)
      )
    if not self.trajectory_id or not self.trajectory_id.strip():
      if self.metadata is not None:
        raise ValueError("WriteTask requires metadata.trajectory_id.")
      raise ValueError("WriteTask requires trajectory_id.")

  def to_atif(self) -> None:
    """Projects `metadata` and `step` to base ATIF models in-place.

    Called by the background worker thread before processing the task. Mutates
    the frozen instance in-place to avoid a second deep copy. Replaces the task
    references with projected models; the caller's input turn object is never
    mutated.
    """
    if self.metadata is not None:
      object.__setattr__(self, "metadata", self.metadata.to_atif_metadata())
    if self.step is not None:
      object.__setattr__(self, "step", self.step.to_atif_step())


_TaskT = TypeVar("_TaskT", bound=WriteTask)


def _describe_task_kind(task: WriteTask) -> str:
  """Returns a concise human-readable label for a write task payload."""
  if task.metrics is not None:
    return "metrics"
  if task.step is not None:
    return f"step (step_id={task.step.step_id})"
  return "metadata"


def _task_record_type(task: WriteTask) -> str:
  """Returns the bounded record-type label for `task`."""
  if task.metrics is not None:
    return "metrics"
  if task.step is not None:
    return "step"
  return "metadata"


def _estimate_task_bytes(task: WriteTask) -> int:
  """Estimates retained memory bytes for a queued WriteTask without recursion."""
  total = _BASE_TASK_OVERHEAD_BYTES
  step = task.step
  if step is None:
    return total
  total += len(step.message)
  if step.reasoning_content is not None:
    total += len(step.reasoning_content)
  if step.observation is not None:
    for result in step.observation.results:
      if result.content is not None:
        total += len(result.content)
  if step.metrics is not None:
    for field_name in step.metrics.SCALAR_LIST_FIELDS:
      values = getattr(step.metrics, field_name)
      if isinstance(values, list):
        total += len(values) * _SCALAR_LIST_ITEM_BYTES
  for field_name in step.EXCLUDABLE_ARRAY_FIELDS:
    array = getattr(step, field_name)
    if isinstance(array, np.ndarray):
      total += int(array.nbytes)
    elif isinstance(array, list):
      total += len(array) * _SCALAR_LIST_ITEM_BYTES
  return total


def _merge_queued_metrics_tasks(
    metrics_tasks: Sequence[_TaskT],
) -> _TaskT | None:
  """Merges `TrajectoryMetrics` across queued `metrics_tasks` in arrival order."""
  if not metrics_tasks:
    return None
  if len(metrics_tasks) == 1:
    return metrics_tasks[0]

  merged_fields: dict[str, Any] = {}
  merged_extra: dict[str, Any] | None = None
  latest_metrics: trajectory_lib.TrajectoryMetrics | None = None
  for task in metrics_tasks:
    if task.metrics is None:
      continue
    latest_metrics = task.metrics
    for field, value in latest_metrics.__dict__.items():
      if field != "extra" and value is not None:
        merged_fields[field] = value
    if latest_metrics.extra is not None:
      if merged_extra is None:
        merged_extra = dict(latest_metrics.extra)
      else:
        merged_extra.update(latest_metrics.extra)

  if latest_metrics is None:
    return metrics_tasks[-1]
  merged_fields["extra"] = merged_extra
  return dataclasses.replace(
      metrics_tasks[-1],
      metadata=None,
      step=None,
      metrics=latest_metrics.model_copy(update=merged_fields),
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class TrajectoryBatch(Generic[_TaskT]):
  """Batched write tasks grouped for a single `(run_id, trajectory_id)` pair.

  When multiple tasks for the same trajectory arrive in one batch,
  `TrajectoryBatch` keeps only the newest `metadata` task
  (`latest_metadata_task`), collects all `step` tasks in arrival order
  (`step_tasks`), and merges all queued `metrics` tasks into a single
  `merged_queued_metrics_task` so backends write metadata and metrics at most
  once per trajectory per batch.

  Attributes:
    run_id: Optional run identifier shared by tasks in this trajectory batch.
    trajectory_id: Trajectory identifier shared by tasks in this batch.
    latest_metadata_task: Latest task carrying non-None `metadata` for this
      trajectory, or `None` if all tasks in the group are metrics-only.
    step_tasks: Ordered tuple of tasks carrying a `Step` payload (`step is not
      None`), in arrival order.
    merged_queued_metrics_task: Single task carrying the merged
      `TrajectoryMetrics` (`extra` dict shallow-merged in arrival order) across
      all queued tasks with `metrics is not None` for this trajectory, or `None`
      if no task carries `metrics`.
  """

  run_id: str | None
  trajectory_id: str
  latest_metadata_task: _TaskT | None = None
  step_tasks: tuple[_TaskT, ...] = ()
  merged_queued_metrics_task: _TaskT | None = None


class RetryableBatchError(Exception, Generic[_TaskT]):
  """Raised when a subset of batch tasks fails with a retryable error.

  Carries the unpersisted tasks so `AsyncWriter` hands only those tasks to
  `_on_batch_failed` without re-spilling tasks that already succeeded, along
  with `source_tasks` pointing back to the original queued tasks for telemetry
  accounting when coalesced or stripped copies are handed off.
  """

  def __init__(
      self,
      tasks: Sequence[_TaskT],
      *,
      source_tasks: Sequence[_TaskT] | None = None,
  ) -> None:
    super().__init__(f"{len(tasks)} task(s) failed with a retryable error.")
    self.tasks: tuple[_TaskT, ...] = tuple(tasks)
    self.source_tasks: tuple[_TaskT, ...] = (
        self.tasks if source_tasks is None else tuple(source_tasks)
    )


def group_tasks_by_trajectory(
    tasks: Sequence[_TaskT],
) -> tuple[TrajectoryBatch[_TaskT], ...]:
  """Groups `tasks` by `(run_id, trajectory_id)` into `TrajectoryBatch` items.

  Preserves first-seen `(run_id, trajectory_id)` order so storage backends can
  write each trajectory's latest metadata, ordered steps, and merged metrics in
  one operation while isolating distinct trajectories.

  Args:
    tasks: Sequence of `WriteTask` instances collected from the queue.

  Returns:
    Ordered tuple of `TrajectoryBatch` items in first-seen trajectory order.
  """
  tasks_by_trajectory_key: dict[tuple[str | None, str], list[_TaskT]] = {}
  for task in tasks:
    trajectory_key = (task.run_id, task.trajectory_id)
    tasks_by_trajectory_key.setdefault(trajectory_key, []).append(task)

  trajectory_batches: list[TrajectoryBatch[_TaskT]] = []
  for (
      run_id,
      trajectory_id,
  ), trajectory_tasks in tasks_by_trajectory_key.items():
    latest_metadata_task: _TaskT | None = None
    step_tasks: list[_TaskT] = []
    metrics_tasks: list[_TaskT] = []
    for task in trajectory_tasks:
      if task.metadata is not None:
        latest_metadata_task = task
      if task.step is not None:
        step_tasks.append(task)
      if task.metrics is not None:
        metrics_tasks.append(task)

    trajectory_batches.append(
        TrajectoryBatch(
            run_id=run_id,
            trajectory_id=trajectory_id,
            latest_metadata_task=latest_metadata_task,
            step_tasks=tuple(step_tasks),
            merged_queued_metrics_task=_merge_queued_metrics_tasks(
                metrics_tasks
            ),
        )
    )

  return tuple(trajectory_batches)


# Every live (i.e. not garbage collected) AsyncWriter, so that
# `_close_live_writers` can drain them at interpreter shutdown. Weak references
# are used so registration does not keep writers alive.
_LIVE_WRITERS: "weakref.WeakSet[AsyncWriter[Any]]" = weakref.WeakSet()


def _close_live_writers() -> None:
  """Closes every live AsyncWriter, draining its pending writes.

  Registered with `atexit`, which runs while daemon threads are still alive but
  before the interpreter kills them. Without this, write operations still
  sitting in a writer's queue when the process ends are silently lost, because
  the worker is a daemon thread and `__del__` is not guaranteed to run for
  objects that are still referenced at shutdown.
  """
  for writer in list(_LIVE_WRITERS):
    try:
      writer.close()
    except Exception:  # pylint: disable=broad-exception-caught
      # Best-effort error handling: a failure to persist diagnostic data must
      # not turn into a non-zero exit status for training jobs.
      logging.exception(
          "%s failed to close at interpreter exit.", writer.worker_name
      )


atexit.register(_close_live_writers)


class AsyncWriter(abc.ABC, Generic[_TaskT]):
  """Abstract asynchronous queue writer managing worker thread lifecycle.

  Architectural Decisions & Invariants:
    1. Single Dedicated Background Worker Thread:
       A single background daemon thread processes write tasks sequentially
       from a bounded FIFO queue (`queue.Queue`). Using a single sequential
       worker ensures chronological order per entity without requiring complex
       per-record locking, while keeping memory and thread overhead minimal in
       distributed training environments.

    2. Unified Bounded Queue with Byte Budget:
       To prevent unbounded memory growth or caller-thread blocking during
       storage latency spikes without dropping steps earlier than metadata, the
       queue enforces unified size-blind FIFO admission across steps, metrics,
       and metadata capped by both `max_queue_size` and `max_queue_bytes`. Once
       either watermark is reached, all incoming tasks drop non-blockingly with
       an error log regardless of payload size.

    3. Lazy Worker Thread Initialization:
       The worker thread is not spawned during `__init__`. Instead, it is
       lazily initialized under a thread lock on the first enqueue operation.
       This prevents unnecessary OS thread allocation in read-only processes.

    4. Opportunistic Coalescing & Adaptive Contention-Driven Waiting:
       `BatchConfig` is active by default (`DEFAULT_BATCH_CONFIG`). In normal
       operation (`batch_wait_s == 0.0`), the worker never artificially waits:
       it writes single tasks immediately when the queue is idle and drains
       already-queued tasks up to `max_items` via `get_nowait()` when backlogged
       so stores can coalesce per-trajectory writes. When a backend subclass
       reports a retryable error via `_is_retryable_error`,
       `_increase_batch_wait` steps `batch_wait_s` up by 20% of `max_wait_s`
       (up to `max_wait_s`), adding a bounded `queue.get(timeout=...)` wait
       window to collect more tasks per batch. Each clean batch decays
       `batch_wait_s` by 4% of `max_wait_s` down to `0.0` (5 clean batches per
       step-up, up to 25 clean batches from full saturation).

    5. Fault Isolation & Failure Handoff:
       Persistence errors (e.g. disk full, transient network database errors)
       must never crash distributed training loops. Retryable batch errors
       (`_is_retryable_error` or `RetryableBatchError`) step up `_batch_wait_s`
       and hand unpersisted tasks to `_on_batch_failed` without sleeping on the
       worker thread. Non-retryable batch errors isolate per task immediately so
       healthy sibling writes still commit. Persistence errors never propagate
       to callers or `flush()`.

    6. Strict Barrier Synchronization:
       `flush()` blocks on `_queue.join()`. When `flush()` returns, all tasks
       enqueued prior to the call are guaranteed to have completed execution.

    7. Safe Lifecycle & Shutdown Hook:
       `close()` enqueues a sentinel None task, joins the worker thread with a
       configurable timeout, and deregisters from `_LIVE_WRITERS`. The `atexit`
       hook drains all live instances when the interpreter exits.
  """

  def __init__(
      self,
      thread_name: str | None = None,
      max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
      batching: BatchConfig | None = DEFAULT_BATCH_CONFIG,
      copy_step: bool = False,
      exclude_step_arrays: Collection[str] = (),
      *,
      max_queue_bytes: int = DEFAULT_MAX_QUEUE_BYTES,
      backend: str | None = None,
      telemetry: telemetry_lib.StoreTelemetry | None = None,
  ):
    """Initializes AsyncWriter without starting the background worker.

    Args:
      thread_name: Descriptive name for the background worker thread. Defaults
        to '<ClassName>Worker'.
      max_queue_size: Maximum number of pending tasks buffered in the queue
        before dropping incoming writes. Defaults to `DEFAULT_MAX_QUEUE_SIZE`
        (10,000).
      batching: Configuration governing batch item limits and maximum batch wait
        time. Defaults to `DEFAULT_BATCH_CONFIG`.
      copy_step: If True, deep copies step objects before enqueuing to prevent
        caller mutations from leaking. Defaults to False (zero-copy step
        handover) to avoid synchronous GIL contention on rollout workers.
      exclude_step_arrays: Names of step array fields that `_enqueue` drops (via
        `Step.without_excluded_fields`) before queueing a step write. Only the
        container type is checked here; field names are validated against the
        step schema by the owning store. Defaults to keeping all arrays.
      max_queue_bytes: Maximum estimated payload bytes buffered in the queue
        before dropping incoming writes. Defaults to `DEFAULT_MAX_QUEUE_BYTES`
        (1 GiB).
      backend: Optional storage backend label (such as `"file"` or `"sql"`)
        passed to the registered `StoreTelemetry` factory when `telemetry` is
        None.
      telemetry: Optional explicit `StoreTelemetry` adapter; when None, uses
        `telemetry_lib.create_telemetry(backend, self._queue.qsize)`.

    Raises:
      ValueError: If `max_queue_size` or `max_queue_bytes` is not positive.
      TypeError: If `exclude_step_arrays` is a single string or contains
        non-string entries.
    """
    if isinstance(max_queue_size, bool) or max_queue_size <= 0:
      raise ValueError(
          f"max_queue_size must be positive, got {max_queue_size}."
      )
    if isinstance(max_queue_bytes, bool) or max_queue_bytes <= 0:
      raise ValueError(
          f"max_queue_bytes must be positive, got {max_queue_bytes}."
      )
    self._exclude_step_arrays: frozenset[str] = (
        trajectory_lib.validate_step_array_exclusions(exclude_step_arrays)
    )
    self._thread_name = thread_name or f"{type(self).__name__}Worker"
    self._max_queue_size = max_queue_size
    self._max_queue_bytes = max_queue_bytes
    self._copy_step = copy_step
    self._batching: BatchConfig = (
        batching if batching is not None else DEFAULT_BATCH_CONFIG
    )
    # FIFO queue storing `(task, estimated_bytes)` pairs so byte accounting
    # decrements by the exact enqueued estimate on dequeue. Capacity limits
    # (`_max_queue_size` and `_max_queue_bytes`) are enforced under `self._lock`
    # in `_enqueue` so `close()` can always append the `None` shutdown sentinel
    # without blocking when the queue is full.
    self._queue: queue.Queue[tuple[_TaskT, int] | None] = queue.Queue()
    # Lock protecting lazy thread spawning, queue admission, byte accounting,
    # and closed state.
    self._lock = threading.Lock()
    self._queued_bytes: int = 0
    # Current adaptive batch wait time in seconds (`0.0` by default, where
    # already-queued tasks still drain opportunistically without waiting; scales
    # up to `_batching.max_wait_s` on retryable errors and decays back to `0.0`
    # across clean batches). Mutated only by the worker thread.
    self._batch_wait_s: float = 0.0
    # Users are not expected to explicitly call close() on the writer, as its
    # lifecycle is managed automatically.
    self._closed: bool = False
    self._worker_thread: threading.Thread | None = None
    self._batch_failed_lock = threading.Lock()
    self._batch_failed_ids: set[int] = set()
    self._telemetry: telemetry_lib.StoreTelemetry = (
        telemetry
        if telemetry is not None
        else telemetry_lib.create_telemetry(backend, self._queue.qsize)
    )
    # Drained by `_close_live_writers` at interpreter exit.
    _LIVE_WRITERS.add(self)

  @property
  def worker_name(self) -> str:
    """Returns the name of the background worker thread."""
    return self._thread_name

  @property
  def max_queue_size(self) -> int:
    """Returns the hard maximum item capacity of the write queue."""
    return self._max_queue_size

  @property
  def max_queue_bytes(self) -> int:
    """Returns the hard maximum estimated byte capacity of the write queue."""
    return self._max_queue_bytes

  @property
  def queued_bytes(self) -> int:
    """Returns the current estimated bytes buffered in the write queue."""
    with self._lock:
      return self._queued_bytes

  @property
  def batching(self) -> BatchConfig:
    """Returns the active `BatchConfig` for this writer."""
    return self._batching

  @property
  def exclude_step_arrays(self) -> frozenset[str]:
    """Returns the step array fields dropped before queueing step writes."""
    return self._exclude_step_arrays

  @property
  def batch_wait_s(self) -> float:
    """Returns the current adaptive batch wait duration in seconds."""
    return self._batch_wait_s

  @property
  def copy_step(self) -> bool:
    """Returns True if step objects are deep copied on enqueue."""
    return self._copy_step

  @property
  def is_closed(self) -> bool:
    """Returns True if the writer has been closed."""
    with self._lock:
      return self._closed

  @property
  def telemetry(self) -> telemetry_lib.StoreTelemetry:
    """Returns the `StoreTelemetry` adapter for this writer."""
    return self._telemetry

  def _release_dequeued_item(
      self, item: tuple[_TaskT, int] | None
  ) -> _TaskT | None:
    """Extracts a dequeued task and releases its exact queued byte estimate."""
    if item is None:
      return None
    task, task_bytes = item
    with self._lock:
      self._queued_bytes -= task_bytes
    return task

  def _enqueue(self, task: _TaskT) -> None:
    """Enqueues a task for asynchronous processing by the worker thread.

    Lazily spawns the background worker thread under lock if not already
    running, and drops incoming tasks non-blockingly with an error log when
    queue capacity is reached.

    Args:
      task: Container holding task payload.

    Raises:
      RuntimeError: If the writer has already been closed.
    """
    trajectory_id = task.trajectory_id
    # Drop excluded arrays via a shallow copy (the caller's step is untouched)
    # before any deep copy or byte estimation, so excluded arrays are never
    # copied, counted, or queued.
    if self._exclude_step_arrays and task.step is not None:
      object.__setattr__(
          task,
          "step",
          task.step.without_excluded_fields(self._exclude_step_arrays),
      )
    if self._copy_step and task.step is not None:
      object.__setattr__(task, "step", trajectory_lib.deep_copy(task.step))

    task_bytes = _estimate_task_bytes(task)

    with self._lock:
      if self._closed:
        raise RuntimeError(
            f"Cannot write to a closed writer ({self._thread_name})."
        )

      queue_size = self._queue.qsize()
      if queue_size >= self._max_queue_size:
        overflow_limit = f"item limit ({queue_size}/{self._max_queue_size})"
      elif self._queued_bytes >= self._max_queue_bytes:
        overflow_limit = (
            f"byte limit ({self._queued_bytes}/{self._max_queue_bytes} bytes)"
        )
      else:
        if self._worker_thread is None:
          self._worker_thread = threading.Thread(
              target=self._worker_loop,
              name=self._thread_name,
              daemon=True,
          )
          self._worker_thread.start()
        self._queued_bytes += task_bytes
        self._queue.put_nowait((task, task_bytes))
        return

    self._telemetry.record_lost_tasks("queue_full")
    logging.error(
        "%s queue overflow at %s: dropped %s for trajectory_id=%s.",
        self._thread_name,
        overflow_limit,
        _describe_task_kind(task),
        trajectory_id,
    )

  def _worker_loop(self) -> None:
    """Collects task batches from the queue and passes them to `_process_batch`.

    Always drains already-queued tasks up to `max_items` with zero waiting, and
    additionally waits up to `_batch_wait_s` when contention-driven batching is
    active. Calls `task_done()` in a `finally` block for every dequeued item so
    `flush()` barriers never hang.
    """
    try:
      while True:
        tasks = self._collect_next_batch()
        if not tasks:
          break
        try:
          self._execute_batch(tasks)
        finally:
          for _ in tasks:
            self._queue.task_done()
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("%s exited on an unhandled error.", self._thread_name)
    finally:
      self._on_worker_exit()

  def _execute_batch(self, tasks: Sequence[_TaskT]) -> None:
    """Projects, writes, and records telemetry for one collected task batch."""
    with self._batch_failed_lock:
      self._batch_failed_ids.clear()
    # Estimate payload bytes before `to_atif()` converts subclass steps into
    # base ATIF `Step` objects whose `EXCLUDABLE_ARRAY_FIELDS` is empty.
    bytes_by_task_id = {id(t): _estimate_task_bytes(t) for t in tasks}
    ready_tasks = [t for t in tasks if self._project_task_to_atif(t)]
    if not ready_tasks:
      self._decrease_batch_wait()
      return
    try:
      with self._telemetry.track_write():
        self._try_process_batch(ready_tasks)
    except RetryableBatchError as err:
      self._record_batch_write_errors(err.source_tasks)
      self._increase_batch_wait()
      self._safe_on_batch_failed(err.tasks, err.__cause__ or err)
      self._safe_record_batch_success(ready_tasks, bytes_by_task_id)
    except Exception:  # pylint: disable=broad-exception-caught
      with self._batch_failed_lock:
        already_recorded = len(self._batch_failed_ids)
      remaining_failed = len(ready_tasks) - already_recorded
      if remaining_failed > 0:
        self._telemetry.record_lost_tasks("write_error", remaining_failed)
      logging.exception(
          "%s failed to process a write batch.", self._thread_name
      )
    else:
      self._decrease_batch_wait()
      self._safe_record_batch_success(ready_tasks, bytes_by_task_id)

  def _on_worker_exit(self) -> None:
    """Lifecycle hook invoked on the worker thread before it terminates."""

  def _project_task_to_atif(self, task: _TaskT) -> bool:
    """Projects `task` to ATIF in-place, logging and returning False on error."""
    try:
      task.to_atif()
      return True
    except Exception:  # pylint: disable=broad-exception-caught
      self._telemetry.record_lost_tasks("write_error")
      self._safe_log_task_error(task)
      return False

  def _drain_queued_tasks(
      self,
      collected_tasks: list[_TaskT],
      max_items: int,
      *,
      deadline: float | None = None,
  ) -> bool:
    """Appends queued tasks up to `max_items`; returns True if shutdown seen."""
    while len(collected_tasks) < max_items:
      try:
        if deadline is None:
          next_item = self._queue.get_nowait()
        else:
          remaining_wait_s = deadline - time.monotonic()
          if remaining_wait_s <= 0.0:
            break
          next_item = self._queue.get(timeout=remaining_wait_s)
      except queue.Empty:
        break
      next_task = self._release_dequeued_item(next_item)
      if next_task is None:
        # Re-queue the shutdown signal so this partial batch flushes first
        # and the next loop iteration exits cleanly.
        self._queue.put_nowait(None)
        self._queue.task_done()
        return True
      collected_tasks.append(next_task)
    return False

  def _collect_next_batch(self) -> list[_TaskT]:
    """Waits for a task and collects up to `max_items` queued tasks.

    Already-queued tasks are always drained opportunistically via `get_nowait()`
    with zero added wait so backlogged writes coalesce immediately. When
    adaptive batching is active (`_batch_wait_s > 0.0`) and the batch is not yet
    full, waits up to `_batch_wait_s` for additional arrivals.

    Returns:
      The collected batch of write tasks, or an empty list on shutdown.
    """
    # Wait until at least one task (or the `None` shutdown signal) arrives so
    # the worker thread sleeps when the queue is empty.
    first_task = self._release_dequeued_item(self._queue.get())
    if first_task is None:
      self._queue.task_done()
      return []

    collected_tasks: list[_TaskT] = [first_task]
    max_items = self._batching.max_items
    if self._drain_queued_tasks(collected_tasks, max_items):
      return collected_tasks
    if self._batch_wait_s > 0.0 and len(collected_tasks) < max_items:
      self._drain_queued_tasks(
          collected_tasks,
          max_items,
          deadline=time.monotonic() + self._batch_wait_s,
      )
    return collected_tasks

  def _record_batch_write_errors(self, failed_tasks: Sequence[_TaskT]) -> None:
    """Marks `failed_tasks` as failed in the active batch and records loss."""
    if not failed_tasks:
      return
    new_count = 0
    with self._batch_failed_lock:
      for task in failed_tasks:
        task_id = id(task)
        if task_id not in self._batch_failed_ids:
          self._batch_failed_ids.add(task_id)
          new_count += 1
    if new_count > 0:
      self._telemetry.record_lost_tasks("write_error", new_count)

  def _safe_record_batch_success(
      self,
      ready_tasks: Sequence[_TaskT],
      bytes_by_task_id: dict[int, int],
  ) -> None:
    """Records batch success telemetry while suppressing adapter errors."""
    try:
      self._record_batch_success(ready_tasks, bytes_by_task_id)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception(
          "%s failed to record batch success telemetry.", self._thread_name
      )

  def _record_batch_success(
      self,
      ready_tasks: Sequence[_TaskT],
      bytes_by_task_id: dict[int, int],
  ) -> None:
    """Records succeeded task count and estimated bytes for a finished batch."""
    with self._batch_failed_lock:
      failed_ids = set(self._batch_failed_ids)
    succeeded = [t for t in ready_tasks if id(t) not in failed_ids]
    if not succeeded:
      return
    self._telemetry.record_tasks_written(len(succeeded))
    bytes_by_type: dict[str, int] = {}
    for task in succeeded:
      record_type = _task_record_type(task)
      bytes_by_type[record_type] = (
          bytes_by_type.get(record_type, 0) + bytes_by_task_id[id(task)]
      )
    for record_type, num_bytes in bytes_by_type.items():
      self._telemetry.record_bytes_written(record_type, num_bytes)

  def _increase_batch_wait(self) -> None:
    """Steps `_batch_wait_s` up by 20% of `max_wait_s` (up to `max_wait_s`)."""
    step_up_s = self._batching.max_wait_s * _BATCH_WAIT_STEP_UP_FRACTION
    self._batch_wait_s = min(
        self._batching.max_wait_s,
        round(self._batch_wait_s + step_up_s, 6),
    )

  def _decrease_batch_wait(self) -> None:
    """Decays `_batch_wait_s` by 4% of `max_wait_s` down to `0.0`."""
    if self._batch_wait_s <= 0.0:
      return
    step_down_s = self._batching.max_wait_s * _BATCH_WAIT_STEP_DOWN_FRACTION
    self._batch_wait_s = max(0.0, round(self._batch_wait_s - step_down_s, 6))

  def _process_batch(self, tasks: Sequence[_TaskT]) -> None:
    """Processes a batch of `WriteTask` items collected from the queue.

    Stores that write a batch as a whole (such as a single SQL transaction or
    a chunked JSONL file) override this method. Raising a retryable exception
    marks the full batch as failed; raising `RetryableBatchError` marks only
    the unpersisted subset as failed. The default implementation iterates
    through `tasks` and calls `_process_task` for each task.

    Args:
      tasks: Non-empty sequence of write tasks to persist.
    """
    self._process_tasks_individually(tasks)

  def _process_tasks_individually(
      self,
      tasks: Sequence[_TaskT],
      *,
      source_tasks: Sequence[_TaskT] | None = None,
  ) -> None:
    """Processes tasks one by one, isolating non-retryable errors cleanly."""
    originals = tasks if source_tasks is None else source_tasks
    for idx, task in enumerate(tasks):
      try:
        self._process_task(task)
      except RetryableBatchError as err:
        raise RetryableBatchError(
            (*err.tasks, *tasks[idx + 1 :]),
            source_tasks=originals[idx:],
        ) from (err.__cause__ or err)
      except Exception as exc:  # pylint: disable=broad-exception-caught
        if self._is_retryable_error(exc):
          raise RetryableBatchError(
              tasks[idx:], source_tasks=originals[idx:]
          ) from exc
        self._record_batch_write_errors((originals[idx],))
        self._safe_log_task_error(task)

  def _try_process_batch(self, tasks: Sequence[_TaskT]) -> None:
    """Runs `_process_batch(tasks)` once and isolates non-retryable errors."""
    try:
      self._process_batch(tasks)
      return
    except RetryableBatchError:
      raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if self._is_retryable_error(exc):
        raise RetryableBatchError(tasks) from exc
      if len(tasks) == 1:
        self._record_batch_write_errors(tasks)
        self._safe_log_task_error(tasks[0])
        return
      logging.warning(
          "%s batch write failed for %d tasks; falling back to per-task"
          " replay.",
          self._thread_name,
          len(tasks),
          exc_info=True,
      )
    # Replay outside the `except` block so per-task errors do not inherit the
    # bulk exception as implicit `__context__`.
    self._process_tasks_individually(tasks)

  def _is_retryable_error(self, exc: BaseException) -> bool:
    """Returns True if `exc` is a transient error eligible for recovery.

    Defaults to standard Python network and timeout errors (`TimeoutError`,
    `ConnectionError`) so unknown exceptions fail fast instead of masking bugs.
    Concrete store writers (such as `SqlTrajectoryStore` and
    `FileTrajectoryStore`) override this for backend-native exceptions and
    delegate remaining errors to `super()._is_retryable_error(exc)`.

    Args:
      exc: Exception raised while persisting a task or batch.

    Returns:
      True if the failing write should trigger adaptive batching and
      `_on_batch_failed`.
    """
    return isinstance(exc, (TimeoutError, ConnectionError))

  @abc.abstractmethod
  def _process_task(self, task: _TaskT) -> None:
    """Processes a single write task dequeued from the queue.

    Args:
      task: Container holding task payload.
    """
    ...

  def _safe_on_batch_failed(
      self, tasks: Sequence[_TaskT], exc: BaseException
  ) -> None:
    """Calls `_on_batch_failed` while suppressing any hook failure."""
    try:
      self._on_batch_failed(tasks, exc)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception(
          "%s failed while handling a failed write batch.",
          self._thread_name,
      )

  def _on_batch_failed(
      self, tasks: Sequence[_TaskT], exc: BaseException
  ) -> None:
    """Handles retryable tasks that failed persistence."""
    trajectory_ids = sorted({t.trajectory_id for t in tasks})
    logging.error(
        "%s failed to process a write batch: dropped %d task(s) for"
        " trajectory_ids=%s.",
        self._thread_name,
        len(tasks),
        trajectory_ids,
        exc_info=exc,
    )

  def _safe_log_task_error(self, task: _TaskT) -> None:
    """Calls `_log_task_error(task)` while suppressing any logging failure."""
    try:
      self._log_task_error(task)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("%s failed to log a task error.", self._thread_name)

  def _log_task_error(self, task: _TaskT) -> None:
    """Logs an exception that occurred while processing a task.

    Can be overridden by subclasses to provide domain-specific error details.

    Args:
      task: The write task that failed to process.
    """
    logging.exception(
        "%s failed to write %s for trajectory_id=%s.",
        self._thread_name,
        _describe_task_kind(task),
        task.trajectory_id,
    )

  def flush(self) -> None:
    """Blocks until all queued write operations have been processed.

    Users do not need to call flush() in normal usage; it is primarily for
    testing.

    Provides strict barrier synchronization: when this method returns, all
    tasks enqueued prior to the call have been executed by the worker thread.
    The barrier does not apply to a closed writer, for which this is a no-op;
    `close()` already drains the queue.
    """
    if self.is_closed:
      return
    with self._telemetry.track_caller_stall("flush"):
      self._queue.join()

  def _discard_remaining_tasks(self, timeout: float | None) -> None:
    """Drains and discards remaining queued tasks after a close timeout."""
    discarded_traj_ids: set[str] = set()
    discarded_count = 0
    while True:
      try:
        task = self._release_dequeued_item(self._queue.get_nowait())
        self._queue.task_done()
        if task is not None:
          discarded_count += 1
          if task.trajectory_id:
            discarded_traj_ids.add(task.trajectory_id)
      except queue.Empty:
        break
    self._queue.put(None)
    self._telemetry.record_lost_tasks("close_timeout", discarded_count)
    logging.warning(
        "%s did not finish within the %s second timeout. Discarded"
        " remaining tasks for trajectory IDs: %s",
        self._thread_name,
        timeout,
        sorted(discarded_traj_ids),
    )

  def close(self, timeout: float | None = DEFAULT_CLOSE_TIMEOUT_S) -> None:
    """Flushes pending writes and shuts down the background worker thread.

    Users are not expected to explicitly call close() on the writer, as its
    lifecycle is managed automatically.

    Enqueues a sentinel `None` task to signal the worker thread to exit after
    draining all previously queued tasks, then joins the worker thread.

    The timeout is a hard limit that discards any remaining unfinished tasks if
    the worker thread fails to complete within the specified duration.

    Calling `close()` more than once is safe; subsequent calls are no-ops.

    Args:
      timeout: Maximum time in seconds to wait for the worker thread to
        terminate. Defaults to `DEFAULT_CLOSE_TIMEOUT_S`.
    """
    _LIVE_WRITERS.discard(self)
    try:
      with self._lock:
        worker = self._worker_thread
        first_close = not self._closed
        if first_close:
          self._closed = True
          if worker is not None:
            self._queue.put(None)

      if worker is not None and (first_close or worker.is_alive()):
        with self._telemetry.track_caller_stall("close"):
          worker.join(timeout=timeout)
        if worker.is_alive():
          self._discard_remaining_tasks(timeout)
    finally:
      self._telemetry.close()

  def __del__(self) -> None:
    """Destructor to ensure worker thread shutdown is signaled.

    Runs upon garbage collection to signal worker thread termination.
    """
    try:
      self.close(timeout=1.0)
    except BaseException:  # pylint: disable=broad-exception-caught
      pass
