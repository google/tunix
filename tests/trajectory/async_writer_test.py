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

"""Unit tests verifying lifecycle and queue mechanics of AsyncWriter."""

from collections.abc import Iterator, Sequence
import concurrent.futures
import contextlib
import dataclasses
import threading
from typing import Any, Final
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.trajectory import async_writer
from tunix.trajectory import telemetry as telemetry_lib
from tunix.trajectory import telemetry_testing
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing

# Bounds for barriers that must never be hit on a healthy run; generous enough
# to stay reliable on a loaded test machine.
_WORKER_START_TIMEOUT_S: Final[float] = 10.0
_WORKER_BLOCK_TIMEOUT_S: Final[float] = 30.0
# Deliberately short so close() gives up on the stalled worker.
_CLOSE_TIMEOUT_S: Final[float] = 0.05
_NUM_RACING_THREADS: Final[int] = 10


@dataclasses.dataclass(frozen=True, kw_only=True)
class _TestWriteTask(async_writer.WriteTask):
  """Minimal concrete write task for testing AsyncWriter."""


class _TestAsyncWriter(async_writer.AsyncWriter[_TestWriteTask]):
  """In-memory AsyncWriter recording the tasks its worker thread processes."""

  def __init__(
      self,
      thread_name: str | None = None,
      fail_on_step_id: int | None = None,
      retryable_error_step_ids: Sequence[int] = (),
      batch_error_on_call: int | None = None,
      block_on_batch_call: int | None = None,
      max_queue_size: int = async_writer.DEFAULT_MAX_QUEUE_SIZE,
      max_queue_bytes: int = async_writer.DEFAULT_MAX_QUEUE_BYTES,
      batching: async_writer.BatchConfig | None = (
          async_writer.DEFAULT_BATCH_CONFIG
      ),
      copy_step: bool = False,
      exclude_step_arrays: Sequence[str] = (),
      backend: str | None = None,
      telemetry: telemetry_lib.StoreTelemetry | None = None,
  ):
    super().__init__(
        thread_name=thread_name,
        max_queue_size=max_queue_size,
        max_queue_bytes=max_queue_bytes,
        batching=batching,
        copy_step=copy_step,
        exclude_step_arrays=exclude_step_arrays,
        backend=backend,
        telemetry=telemetry,
    )
    self.processed_tasks: list[_TestWriteTask] = []
    self.processed_batches: list[tuple[_TestWriteTask, ...]] = []
    self.failed_batches: list[
        tuple[tuple[_TestWriteTask, ...], BaseException]
    ] = []
    self.processing_thread_ids: list[int] = []
    self.fail_on_step_id = fail_on_step_id
    self.retryable_error_step_ids: set[int] = set(retryable_error_step_ids)
    self.batch_error_on_call = batch_error_on_call
    self.block_on_batch_call = block_on_batch_call
    self.batch_started_event = threading.Event()
    self.unblock_batch_event = threading.Event()
    self._batch_call_count = 0

  def enqueue(
      self,
      trajectory_id: str = trajectory_testing.TRAJECTORY_ID_1,
      step_id: int | None = None,
      step: trajectory_lib.Step | None = None,
      run_id: str | None = None,
      metadata: trajectory_lib.TrajectoryMetadata | None = None,
      metrics: trajectory_lib.TrajectoryMetrics | None = None,
  ) -> _TestWriteTask:
    """Builds a task and submits it through the engine's `_enqueue` entry."""
    if metrics is not None:
      task = _TestWriteTask(
          trajectory_id=trajectory_id,
          metrics=metrics,
          run_id=run_id,
      )
    else:
      if step is not None and step_id is not None:
        raise ValueError("Pass either step or step_id, not both.")
      resolved_step = step
      if resolved_step is None and step_id is not None:
        resolved_step = trajectory_testing.make_step(step_id=step_id)
      task = _TestWriteTask(
          metadata=(
              metadata
              if metadata is not None
              else trajectory_testing.make_metadata(trajectory_id=trajectory_id)
          ),
          step=resolved_step,
          run_id=run_id,
      )
    self._enqueue(task)
    return task

  def _process_batch(self, tasks: Sequence[_TestWriteTask]) -> None:
    self._batch_call_count += 1
    if self._batch_call_count == self.block_on_batch_call:
      self.batch_started_event.set()
      self.unblock_batch_event.wait(timeout=_WORKER_BLOCK_TIMEOUT_S)
    if self._batch_call_count == self.batch_error_on_call:
      raise RuntimeError("429 ResourceExhausted: batch rate limit exceeded")
    self.processed_batches.append(tuple(tasks))
    super()._process_batch(tasks)

  def _on_batch_failed(
      self, tasks: Sequence[_TestWriteTask], exc: BaseException
  ) -> None:
    self.failed_batches.append((tuple(tasks), exc))
    super()._on_batch_failed(tasks, exc)

  def _is_retryable_error(self, exc: BaseException) -> bool:
    if "429" in str(exc):
      return True
    return super()._is_retryable_error(exc)

  def _process_task(self, task: _TestWriteTask) -> None:
    if task.step is not None and task.step.step_id is not None:
      if task.step.step_id in self.retryable_error_step_ids:
        raise RuntimeError(f"429 ResourceExhausted on step {task.step.step_id}")
      if (
          self.fail_on_step_id is not None
          and task.step.step_id == self.fail_on_step_id
      ):
        raise ValueError(
            f"Intentional test failure on step {task.step.step_id}"
        )
    self.processing_thread_ids.append(threading.get_ident())
    self.processed_tasks.append(task)


class AsyncWriterTest(trajectory_testing.TrajectoryTestCase):
  """Unit tests for AsyncWriter lifecycle and queue mechanics."""

  def _create_writer(
      self,
      thread_name: str | None = None,
      fail_on_step_id: int | None = None,
      retryable_error_step_ids: Sequence[int] = (),
      batch_error_on_call: int | None = None,
      block_on_batch_call: int | None = None,
      max_queue_size: int = async_writer.DEFAULT_MAX_QUEUE_SIZE,
      max_queue_bytes: int = async_writer.DEFAULT_MAX_QUEUE_BYTES,
      batching: async_writer.BatchConfig | None = (
          async_writer.DEFAULT_BATCH_CONFIG
      ),
      copy_step: bool = False,
      exclude_step_arrays: Sequence[str] = (),
  ) -> _TestAsyncWriter:
    """Creates a test writer with guaranteed cleanup on test completion."""
    writer = _TestAsyncWriter(
        thread_name=thread_name,
        fail_on_step_id=fail_on_step_id,
        retryable_error_step_ids=retryable_error_step_ids,
        batch_error_on_call=batch_error_on_call,
        block_on_batch_call=block_on_batch_call,
        max_queue_size=max_queue_size,
        max_queue_bytes=max_queue_bytes,
        batching=batching,
        copy_step=copy_step,
        exclude_step_arrays=exclude_step_arrays,
    )
    self.addCleanup(writer.close)
    return writer

  # ============================================================================
  # 1. Worker Thread Initialization & Lazy Startup
  # ============================================================================

  def test_enqueue_on_unstarted_writer_spawns_worker_thread_lazily(
      self,
  ) -> None:
    writer = self._create_writer(thread_name="LazyWorkerThread")
    self.assertIsNone(writer._worker_thread)

    writer.enqueue(step_id=1)

    self.assertIsNotNone(writer._worker_thread)
    self.assertTrue(writer._worker_thread.is_alive())
    self.assertTrue(writer._worker_thread.daemon)

  def test_writer_without_thread_name_uses_default_class_worker_name(
      self,
  ) -> None:
    writer = self._create_writer()
    writer.enqueue(step_id=1)

    self.assertIsNotNone(writer._worker_thread)
    self.assertEqual(writer._worker_thread.name, "_TestAsyncWriterWorker")

  def test_writer_with_thread_name_uses_custom_worker_name(self) -> None:
    writer = self._create_writer(thread_name="CustomWorkerThread")
    writer.enqueue(step_id=1)

    self.assertIsNotNone(writer._worker_thread)
    self.assertEqual(writer._worker_thread.name, "CustomWorkerThread")

  def test_enqueue_from_simultaneous_threads_spawns_exactly_one_worker_thread(
      self,
  ) -> None:
    worker_name = "SimultaneousWorkerThread"
    writer = self._create_writer(thread_name=worker_name)
    self.assertIsNone(writer._worker_thread)
    barrier = threading.Barrier(_NUM_RACING_THREADS)

    def racing_enqueue(idx: int) -> None:
      # All threads are released at once, so they race on the lazy spawn.
      barrier.wait()
      writer.enqueue(step_id=idx + 1, run_id=f"run_{idx}")

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=_NUM_RACING_THREADS
    ) as executor:
      futures = [
          executor.submit(racing_enqueue, i) for i in range(_NUM_RACING_THREADS)
      ]
      for f in futures:
        f.result()

    active_workers = [t for t in threading.enumerate() if t.name == worker_name]
    self.assertLen(active_workers, 1)
    worker_thread = writer._worker_thread
    self.assertIsNotNone(worker_thread)
    self.assertIs(active_workers[0], worker_thread)
    self.assertTrue(worker_thread.is_alive())

  def test_enqueue_after_worker_started_reuses_existing_worker_thread(
      self,
  ) -> None:
    worker_name = "ReusedWorkerThread"
    writer = self._create_writer(thread_name=worker_name)
    writer.enqueue(step_id=1)
    initial_worker = writer._worker_thread
    self.assertIsNotNone(initial_worker)

    def later_enqueue(idx: int) -> None:
      writer.enqueue(step_id=idx + 2)

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=_NUM_RACING_THREADS
    ) as executor:
      futures = [
          executor.submit(later_enqueue, i) for i in range(_NUM_RACING_THREADS)
      ]
      for f in futures:
        f.result()

    active_workers = [t for t in threading.enumerate() if t.name == worker_name]
    self.assertLen(active_workers, 1)
    self.assertIs(writer._worker_thread, initial_worker)

  # ============================================================================
  # 2. Task Enqueue & FIFO Queue Processing
  # ============================================================================

  def test_flush_after_enqueues_processes_all_tasks_in_fifo_order(self) -> None:
    writer = self._create_writer()
    step_ids = [1, 2, 3, 4, 5]
    for step_id in step_ids:
      writer.enqueue(step_id=step_id)
    writer.flush()

    processed_step_ids = [
        t.step.step_id for t in writer.processed_tasks if t.step is not None
    ]
    self.assertEqual(processed_step_ids, step_ids)

  def test_enqueue_preserves_all_task_fields_through_the_queue(self) -> None:
    writer = self._create_writer()
    enqueued_task = writer.enqueue(
        trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
        step_id=1,
        run_id="run_100",
    )
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)
    processed_task = writer.processed_tasks[0]
    self.assertEqual(processed_task, enqueued_task)
    self.assertEqual(processed_task.run_id, "run_100")
    self.assertEqual(
        processed_task.trajectory_id, trajectory_testing.TRAJECTORY_ID_1
    )

  def test_trajectory_id_is_derived_from_task_metadata(self) -> None:
    task = _TestWriteTask(
        metadata=trajectory_testing.make_metadata(trajectory_id="traj_derived")
    )

    self.assertEqual(task.trajectory_id, "traj_derived")

  def test_write_task_deep_copies_on_init_and_projects_on_worker(self) -> None:
    writer = self._create_writer(copy_step=True)
    meta = trajectory_types_testing.TUNIX_METADATA_1.model_copy(deep=True)
    step = trajectory_types_testing.TUNIX_AGENT_STEP_1.model_copy(deep=True)
    task = _TestWriteTask(metadata=meta, step=step)

    # WriteTask deep-copies metadata on init; _enqueue deep-copies step when
    # writer.copy_step is True.
    self.assertIsNot(task.metadata, meta)
    self.assertIs(
        type(task.metadata), trajectory_types.TunixTrajectoryMetadata
    )
    self.assertEqual(task.metadata, trajectory_types_testing.TUNIX_METADATA_1)
    writer._enqueue(task)

    # Mutate base ATIF containers after enqueue.
    meta.agent.tool_definitions[0]["name"] = "mutated_tool"
    meta.agent.tool_definitions.append({"name": "extra_tool"})
    meta.final_metrics.extra["final_key"] = "mutated_final"
    meta.extra["user_meta"] = "mutated_meta"
    step.tool_calls[0].arguments["query"] = "mutated_query"
    step.observation.results[0].extra["obs_res_key"] = "mutated_obs"
    step.metrics.prompt_token_ids.extend([101, 202, 303])
    step.extra["user_key"] = "mutated_step"

    # Mutate Tunix subclass containers (packed into TUNIX_EXTENSIONS_KEY).
    meta.target_policy_versions.extend([4, 5, 6])
    meta.hyperparams["temperature"] = 1.5
    meta.env_time["step_0"] = 12.3
    meta.reward_time["step_1"] = 45.6
    step.assistant_tokens[0] = 777
    step.assistant_masks[0] = 0
    step.logprobs[0] = -9.9

    # Worker thread projects to base ATIF when draining the queue.
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)
    processed_task = writer.processed_tasks[0]
    self.assertIs(
        type(processed_task.metadata), trajectory_lib.TrajectoryMetadata
    )
    self.assertEqual(
        processed_task.metadata,
        trajectory_types_testing.TUNIX_METADATA_1.to_atif_metadata(),
    )
    self.assertIs(type(processed_task.step), trajectory_lib.Step)
    self.assertEqual(
        processed_task.step,
        trajectory_types_testing.TUNIX_AGENT_STEP_1.to_atif_step(),
    )

  def test_write_task_zero_copy_step_by_default(self) -> None:
    writer = self._create_writer()
    meta = trajectory_types_testing.TUNIX_METADATA_1.model_copy(deep=True)
    step = trajectory_types_testing.TUNIX_AGENT_STEP_1.model_copy(deep=True)
    task = _TestWriteTask(metadata=meta, step=step)

    # By default, step is not copied (zero-copy handover to avoid GIL cost).
    self.assertIs(task.step, step)
    # Metadata is always defensively copied.
    self.assertIsNot(task.metadata, meta)
    self.assertEqual(task.metadata, meta)

    writer._enqueue(task)
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)
    processed_task = writer.processed_tasks[0]
    self.assertEqual(
        processed_task.step,
        trajectory_types_testing.TUNIX_AGENT_STEP_1.to_atif_step(),
    )
    # Worker ATIF projection replaces task.step without mutating caller's step.
    self.assertStepEqual(step, trajectory_types_testing.TUNIX_AGENT_STEP_1)

  def test_writer_copy_step_property(self) -> None:
    writer_default = self._create_writer()
    self.assertFalse(writer_default.copy_step)

    writer_copy = self._create_writer(copy_step=True)
    self.assertTrue(writer_copy.copy_step)

  # ============================================================================
  # 3. Barrier Synchronization (flush)
  # ============================================================================

  def test_flush_on_empty_writer_succeeds(self) -> None:
    writer = self._create_writer()
    writer.flush()

    self.assertIsNone(writer._worker_thread)
    self.assertTrue(writer._queue.empty())
    self.assertEmpty(writer.processed_tasks)
    self.assertFalse(writer.is_closed)

  def test_flush_when_called_multiple_times_is_idempotent(self) -> None:
    writer = self._create_writer()
    writer.enqueue(step_id=1)
    writer.flush()
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)

  def test_flush_when_closed_skips_queue_join(self) -> None:
    writer = self._create_writer()
    writer.close()

    # Flushing a closed writer must return immediately without joining queue.
    with mock.patch.object(writer._queue, "join") as mock_join:
      writer.flush()
      mock_join.assert_not_called()
    self.assertTrue(writer.is_closed)

  # ============================================================================
  # 4. Fault Tolerance & Error Suppression
  # ============================================================================

  def test_process_task_on_failure_continues_processing_remaining_queue(
      self,
  ) -> None:
    writer = self._create_writer(fail_on_step_id=2)

    with mock.patch.object(logging, "exception") as mock_log_exception:
      writer.enqueue(step_id=1)
      writer.enqueue(step_id=2)
      writer.enqueue(step_id=3)
      writer.flush()

    # Steps 1 and 3 should be processed despite failure on step 2.
    processed_step_ids = [
        t.step.step_id for t in writer.processed_tasks if t.step is not None
    ]
    self.assertEqual(processed_step_ids, [1, 3])
    mock_log_exception.assert_called_once_with(
        "%s failed to write %s for trajectory_id=%s.",
        "_TestAsyncWriterWorker",
        "step (step_id=2)",
        trajectory_testing.TRAJECTORY_ID_1,
    )

  def test_log_task_error_with_step_logs_step_task_type(self) -> None:
    writer = self._create_writer()
    task = _TestWriteTask(
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.STEP_1_1,
    )

    with mock.patch.object(logging, "exception") as mock_log_exc:
      writer._log_task_error(task)

      mock_log_exc.assert_called_once_with(
          "%s failed to write %s for trajectory_id=%s.",
          "_TestAsyncWriterWorker",
          f"step (step_id={trajectory_testing.STEP_1_1.step_id})",
          trajectory_testing.TRAJECTORY_ID_1,
      )

  def test_log_task_error_without_step_logs_metadata_task_type(self) -> None:
    writer = self._create_writer()
    task = _TestWriteTask(metadata=trajectory_testing.METADATA_1, step=None)

    with mock.patch.object(logging, "exception") as mock_log_exc:
      writer._log_task_error(task)

      mock_log_exc.assert_called_once_with(
          "%s failed to write %s for trajectory_id=%s.",
          "_TestAsyncWriterWorker",
          "metadata",
          trajectory_testing.TRAJECTORY_ID_1,
      )

  def test_log_task_error_with_metrics_logs_metrics_task_type(self) -> None:
    writer = self._create_writer()
    task = _TestWriteTask(
        trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
        metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 100}),
    )

    with mock.patch.object(logging, "exception") as mock_log_exc:
      writer._log_task_error(task)

      mock_log_exc.assert_called_once_with(
          "%s failed to write %s for trajectory_id=%s.",
          "_TestAsyncWriterWorker",
          "metrics",
          trajectory_testing.TRAJECTORY_ID_1,
      )

  def test_worker_loop_when_log_task_error_raises_continues_processing(
      self,
  ) -> None:
    writer = self._create_writer(fail_on_step_id=1)

    with mock.patch.object(
        writer,
        "_log_task_error",
        side_effect=RuntimeError("Logging handler crashed!"),
    ):
      with mock.patch.object(logging, "exception") as mock_log_exc:
        writer.enqueue(step_id=1)
        writer.enqueue(step_id=2)
        writer.flush()

    # Step 2 must be processed even when _log_task_error raised on step 1.
    processed_step_ids = [
        t.step.step_id for t in writer.processed_tasks if t.step is not None
    ]
    self.assertEqual(processed_step_ids, [2])
    mock_log_exc.assert_called_once_with(
        "%s failed to log a task error.", "_TestAsyncWriterWorker"
    )

  # ============================================================================
  # 5. Multi-Threaded Concurrency
  # ============================================================================

  def test_enqueue_from_multiple_threads_processes_all_tasks(self) -> None:
    writer = self._create_writer()
    num_threads = 5
    tasks_per_thread = 20

    def concurrent_enqueue(thread_idx: int) -> None:
      for i in range(tasks_per_thread):
        writer.enqueue(
            trajectory_id=f"{trajectory_testing.TRAJECTORY_ID_1}_{thread_idx}",
            step_id=i + 1,
            run_id=f"run_{thread_idx}",
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=num_threads
    ) as executor:
      futures = [
          executor.submit(concurrent_enqueue, t) for t in range(num_threads)
      ]
      for f in futures:
        f.result()
    writer.flush()

    self.assertLen(writer.processed_tasks, num_threads * tasks_per_thread)
    self.assertIsNotNone(writer._worker_thread)
    self.assertEqual(
        set(writer.processing_thread_ids), {writer._worker_thread.ident}
    )

  # ============================================================================
  # 6. Shutdown & Destructor Teardown
  # ============================================================================

  def test_close_shuts_down_worker_and_prevents_further_writes(self) -> None:
    writer = self._create_writer()
    writer.enqueue(step_id=1)
    writer.close()

    self.assertLen(writer.processed_tasks, 1)
    self.assertTrue(writer.is_closed)
    self.assertIsNotNone(writer._worker_thread)
    self.assertFalse(writer._worker_thread.is_alive())

    with self.assertRaisesRegex(RuntimeError, r"Cannot write to a closed"):
      writer.enqueue(step_id=2)

    # Calling close again is safe and idempotent.
    writer.close()
    self.assertTrue(writer.is_closed)

  def test_close_concurrent_with_enqueues_processes_every_accepted_task(
      self,
  ) -> None:
    num_enqueue_threads = 8
    num_steps = 10
    accepted_steps: list[tuple[str, int]] = []
    lock = threading.Lock()
    first_task_accepted = threading.Event()
    writer = self._create_writer()

    def enqueue_worker(thread_idx: int) -> None:
      traj_id = f"concurrent_close_traj_{thread_idx}"
      for step_id in range(1, num_steps + 1):
        try:
          writer.enqueue(trajectory_id=traj_id, step_id=step_id)
        except RuntimeError as e:
          if "Cannot write to a closed" in str(e):
            break
          raise
        with lock:
          accepted_steps.append((traj_id, step_id))
        first_task_accepted.set()

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=num_enqueue_threads + 1
    ) as executor:
      enqueue_futures = [
          executor.submit(enqueue_worker, i) for i in range(num_enqueue_threads)
      ]
      # Close once writes are genuinely in flight, without relying on sleeps.
      self.assertTrue(first_task_accepted.wait(_WORKER_START_TIMEOUT_S))
      close_future = executor.submit(writer.close)

      for f in enqueue_futures:
        f.result()
      close_future.result()

    processed_keys = [
        (t.trajectory_id, t.step.step_id)
        for t in writer.processed_tasks
        if t.step is not None
    ]
    self.assertCountEqual(processed_keys, accepted_steps)

  def test_multiple_concurrent_close_calls_safe(self) -> None:
    writer = self._create_writer()
    writer.enqueue(step_id=1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
      futures = [executor.submit(writer.close) for _ in range(5)]
      for f in futures:
        f.result()

    self.assertLen(writer.processed_tasks, 1)
    self.assertTrue(writer.is_closed)

  def test_close_when_worker_exceeds_timeout_logs_discarded_trajectories(
      self,
  ) -> None:
    writer = self._create_writer()
    worker_started = threading.Event()
    unblock_worker = threading.Event()
    self.addCleanup(unblock_worker.set)

    def blocking_process_task(task: _TestWriteTask) -> None:
      del task  # Stalls the worker instead of recording the task.
      worker_started.set()
      unblock_worker.wait(timeout=_WORKER_BLOCK_TIMEOUT_S)

    with mock.patch.object(
        writer, "_process_task", side_effect=blocking_process_task
    ):
      writer.enqueue(trajectory_id="traj_in_flight")
      # Barrier: the first task is dequeued and stalled before the remaining
      # tasks are queued, so the discarded set is deterministic.
      self.assertTrue(worker_started.wait(timeout=_WORKER_START_TIMEOUT_S))
      writer.enqueue(trajectory_id=trajectory_testing.TRAJECTORY_ID_2)
      writer.enqueue(trajectory_id="traj_discarded_3")

      with mock.patch.object(logging, "warning") as mock_log_warning:
        writer.close(timeout=_CLOSE_TIMEOUT_S)

    mock_log_warning.assert_called_once_with(
        "%s did not finish within the %s second timeout. Discarded"
        " remaining tasks for trajectory IDs: %s",
        "_TestAsyncWriterWorker",
        _CLOSE_TIMEOUT_S,
        sorted([trajectory_testing.TRAJECTORY_ID_2, "traj_discarded_3"]),
    )
    self.assertTrue(writer.is_closed)

  def test_del_on_unstarted_writer_marks_writer_closed(self) -> None:
    unstarted_writer = _TestAsyncWriter()
    self.assertIsNone(unstarted_writer._worker_thread)

    unstarted_writer.__del__()

    self.assertTrue(unstarted_writer.is_closed)

  def test_del_on_started_writer_drains_queue_and_stops_worker(self) -> None:
    fresh_writer = _TestAsyncWriter()
    fresh_writer.enqueue(step_id=1)
    worker_thread = fresh_writer._worker_thread
    self.assertIsNotNone(worker_thread)
    self.assertTrue(worker_thread.is_alive())

    fresh_writer.__del__()

    self.assertFalse(worker_thread.is_alive())
    self.assertLen(fresh_writer.processed_tasks, 1)

  # ============================================================================
  # 7. Unified Bounded Queue & Byte Budget
  # ============================================================================

  def test_writer_without_queue_limits_uses_default_queue_limits(
      self,
  ) -> None:
    writer = self._create_writer()

    self.assertEqual(writer.max_queue_size, async_writer.DEFAULT_MAX_QUEUE_SIZE)
    self.assertEqual(
        writer.max_queue_bytes, async_writer.DEFAULT_MAX_QUEUE_BYTES
    )
    self.assertEqual(writer.queued_bytes, 0)

  @parameterized.parameters((10, 4096), (1, 1024))
  def test_writer_with_custom_queue_limits_sets_limits(
      self,
      max_queue_size: int,
      max_queue_bytes: int,
  ) -> None:
    writer = self._create_writer(
        max_queue_size=max_queue_size, max_queue_bytes=max_queue_bytes
    )

    self.assertEqual(writer.max_queue_size, max_queue_size)
    self.assertEqual(writer.max_queue_bytes, max_queue_bytes)

  def test_write_task_metrics_only(self) -> None:
    metrics = trajectory_lib.TrajectoryMetrics(extra={"scalar": 42.0})
    task = async_writer.WriteTask(
        trajectory_id="metrics_traj",
        metrics=metrics,
    )
    self.assertEqual(task.trajectory_id, "metrics_traj")
    self.assertIsNone(task.metadata)
    self.assertIsNone(task.step)
    self.assertEqual(task.metrics, metrics)
    task.to_atif()
    self.assertEqual(task.trajectory_id, "metrics_traj")
    self.assertEqual(task.metrics, metrics)

  def test_write_task_missing_trajectory_id_raises(self) -> None:
    metrics = trajectory_lib.TrajectoryMetrics(extra={})
    with self.assertRaises(ValueError):
      async_writer.WriteTask(metrics=metrics)

  def test_enqueue_metrics_task_enqueues_and_processes(self) -> None:
    writer = self._create_writer()
    metrics = trajectory_lib.TrajectoryMetrics(extra={"reward": 1.0})
    writer.enqueue(
        trajectory_id=trajectory_testing.TRAJECTORY_ID_1, metrics=metrics
    )
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)
    task = writer.processed_tasks[0]
    self.assertEqual(task.trajectory_id, trajectory_testing.TRAJECTORY_ID_1)
    self.assertEqual(task.metrics, metrics)
    self.assertIsNone(task.metadata)
    self.assertIsNone(task.step)

  def test_write_task_snapshots_nested_dicts_and_numpy_arrays(self) -> None:
    writer = self._create_writer()
    arr = np.array([1.0, 2.0, 3.0])
    metrics = trajectory_lib.TrajectoryMetrics(
        extra={"arr": arr, "nested": {"val": 10}}
    )
    writer.enqueue(
        trajectory_id=trajectory_testing.TRAJECTORY_ID_1, metrics=metrics
    )

    # Mutate caller's objects
    arr[0] = 999.0
    self.assertIsNotNone(metrics.extra)
    metrics.extra["nested"]["val"] = 999
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)
    task_metrics = writer.processed_tasks[0].metrics
    self.assertIsNotNone(task_metrics)
    stored_extra = task_metrics.extra
    self.assertIsNotNone(stored_extra)
    self.assertEqual(stored_extra["nested"]["val"], 10)
    np.testing.assert_array_equal(
        stored_extra["arr"], np.array([1.0, 2.0, 3.0])
    )

  def test_write_task_invalid_metrics_type_raises_type_error(self) -> None:
    with self.assertRaises(TypeError):
      async_writer.WriteTask(
          trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
          metrics={"not": "metrics"},  # type: ignore
      )

  @parameterized.parameters("", "   ")
  def test_write_task_invalid_trajectory_id_raises_value_error(
      self, invalid_id: str
  ) -> None:
    metrics = trajectory_lib.TrajectoryMetrics(extra={})
    with self.assertRaises(ValueError):
      async_writer.WriteTask(trajectory_id=invalid_id, metrics=metrics)

  def test_enqueue_on_closed_writer_raises_runtime_error(self) -> None:
    writer = self._create_writer()
    writer.close()
    metrics = trajectory_lib.TrajectoryMetrics(extra={})
    with self.assertRaisesRegex(
        RuntimeError, r"Cannot write to a closed writer"
    ):
      writer.enqueue(
          trajectory_id=trajectory_testing.TRAJECTORY_ID_1, metrics=metrics
      )

  @contextlib.contextmanager
  def _stalled_worker(
      self,
      writer: _TestAsyncWriter,
      *,
      initial_step: trajectory_lib.Step | None = None,
      initial_metadata: trajectory_lib.TrajectoryMetadata | None = None,
  ) -> Iterator[threading.Event]:
    """Stalls `writer`'s worker on its first task and unblocks it on exit."""
    worker_started = threading.Event()
    unblock_worker = threading.Event()
    self.addCleanup(unblock_worker.set)
    original_process_task = writer._process_task

    def stalled_process_task(task: _TestWriteTask) -> None:
      if not worker_started.is_set():
        worker_started.set()
        unblock_worker.wait(timeout=_WORKER_BLOCK_TIMEOUT_S)
      original_process_task(task)

    with mock.patch.object(
        writer, "_process_task", side_effect=stalled_process_task
    ):
      if initial_step is not None:
        writer.enqueue(metadata=initial_metadata, step=initial_step)
      else:
        writer.enqueue(metadata=initial_metadata, step_id=1)
      self.assertTrue(worker_started.wait(timeout=_WORKER_START_TIMEOUT_S))
      try:
        yield unblock_worker
      finally:
        unblock_worker.set()

  def test_enqueue_unified_admission_handles_steps_metrics_and_metadata(
      self,
  ) -> None:
    writer = self._create_writer(max_queue_size=4)
    metrics = trajectory_lib.TrajectoryMetrics(extra={"score": 100})
    completed_meta = trajectory_testing.make_metadata(
        trajectory_id=trajectory_testing.TRAJECTORY_ID_2,
        session_id="session_end",
    )

    with self._stalled_worker(writer):
      # Task 1 stalls the worker; enqueue metadata and metrics first so steps
      # occupy slots 2 and 3 (above the removed 80% step_queue_limit=3).
      writer.enqueue(metadata=completed_meta)
      writer.enqueue(
          trajectory_id=trajectory_testing.TRAJECTORY_ID_1, metrics=metrics
      )
      writer.enqueue(step_id=2)
      writer.enqueue(step_id=3)

      # Once full, steps, metrics, and metadata all drop with an error log.
      with mock.patch.object(logging, "error") as mock_log_error:
        writer.enqueue(step_id=4)
        writer.enqueue(
            trajectory_id=trajectory_testing.TRAJECTORY_ID_1, metrics=metrics
        )
        writer.enqueue(metadata=completed_meta)

      self.assertEqual(
          mock_log_error.call_args_list,
          [
              mock.call(
                  "%s queue overflow at %s: dropped %s for trajectory_id=%s.",
                  "_TestAsyncWriterWorker",
                  "item limit (4/4)",
                  "step (step_id=4)",
                  trajectory_testing.TRAJECTORY_ID_1,
              ),
              mock.call(
                  "%s queue overflow at %s: dropped %s for trajectory_id=%s.",
                  "_TestAsyncWriterWorker",
                  "item limit (4/4)",
                  "metrics",
                  trajectory_testing.TRAJECTORY_ID_1,
              ),
              mock.call(
                  "%s queue overflow at %s: dropped %s for trajectory_id=%s.",
                  "_TestAsyncWriterWorker",
                  "item limit (4/4)",
                  "metadata",
                  trajectory_testing.TRAJECTORY_ID_2,
              ),
          ],
      )

    writer.flush()

    self.assertLen(writer.processed_tasks, 5)
    processed_step_ids = [
        t.step.step_id for t in writer.processed_tasks if t.step is not None
    ]
    self.assertEqual(processed_step_ids, [1, 2, 3])
    self.assertLen(
        [t for t in writer.processed_tasks if t.metrics is not None], 1
    )
    self.assertLen(
        [
            t
            for t in writer.processed_tasks
            if t.step is None and t.metrics is None
        ],
        1,
    )
    self.assertEqual(writer.queued_bytes, 0)

  def test_enqueue_unified_admission_admits_metrics_into_final_queue_slot(
      self,
  ) -> None:
    writer = self._create_writer(max_queue_size=4)
    metrics = trajectory_lib.TrajectoryMetrics(extra={"score": 100})

    with self._stalled_worker(writer):
      # Task 1 stalls the worker; tasks 2-4 fill slots 0-2, and metrics enters
      # slot 3 (above the removed 95% metrics_queue_limit=3).
      writer.enqueue(step_id=2)
      writer.enqueue(step_id=3)
      writer.enqueue(step_id=4)
      with mock.patch.object(logging, "error") as mock_log_error:
        writer.enqueue(
            trajectory_id=trajectory_testing.TRAJECTORY_ID_1, metrics=metrics
        )
      mock_log_error.assert_not_called()

    writer.flush()

    self.assertLen(writer.processed_tasks, 5)
    self.assertLen(
        [t for t in writer.processed_tasks if t.metrics is not None], 1
    )
    self.assertEqual(writer.queued_bytes, 0)

  @parameterized.parameters(0, -1, -100, True, False)
  def test_writer_with_non_positive_max_queue_size_raises_value_error(
      self, invalid_max_queue_size: int
  ) -> None:
    with self.assertRaisesRegex(ValueError, r"max_queue_size must be positive"):
      _TestAsyncWriter(max_queue_size=invalid_max_queue_size)

  @parameterized.parameters(0, -1, -1024, True, False)
  def test_writer_with_non_positive_max_queue_bytes_raises_value_error(
      self, invalid_max_queue_bytes: int
  ) -> None:
    with self.assertRaisesRegex(
        ValueError, r"max_queue_bytes must be positive"
    ):
      _TestAsyncWriter(max_queue_bytes=invalid_max_queue_bytes)

  def test_enqueue_exceeding_max_queue_bytes_drops_steps_and_metadata_equally(
      self,
  ) -> None:
    # Each heavy step carries a 16 KiB NumPy array (~18 KiB total with
    # overhead). With max_queue_bytes=16_000, buffering 1 heavy step crosses
    # the byte watermark so both subsequent steps and small metadata drop.
    writer = self._create_writer(max_queue_size=100, max_queue_bytes=16_000)

    def make_heavy_step(step_id: int) -> trajectory_types.TunixAgentStep:
      return trajectory_types.TunixAgentStep(
          step_id=step_id,
          source=trajectory_lib.Source.AGENT,
          message="ok",
          assistant_tokens=np.zeros(2048, dtype=np.int64),
      )

    meta = trajectory_testing.make_metadata(
        trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
    )
    completed_meta = meta.model_copy(update={"status": "SUCCEEDED"})

    with self._stalled_worker(
        writer, initial_step=make_heavy_step(1), initial_metadata=meta
    ):
      # Task 2 crosses max_queue_bytes (16_000 bytes).
      writer.enqueue(metadata=meta, step=make_heavy_step(2))
      self.assertGreaterEqual(writer.queued_bytes, 16_000)

      # Both a heavy step and a small metadata-only update drop identically.
      with mock.patch.object(logging, "error") as mock_log_error:
        writer.enqueue(metadata=meta, step=make_heavy_step(3))
        writer.enqueue(metadata=completed_meta)
      self.assertEqual(mock_log_error.call_count, 2)
      step_call, metadata_call = mock_log_error.call_args_list
      _, _, step_limit, step_kind, step_traj_id = step_call.args
      _, _, meta_limit, meta_kind, meta_traj_id = metadata_call.args
      self.assertIn("byte limit", step_limit)
      self.assertEqual(step_kind, "step (step_id=3)")
      self.assertEqual(step_traj_id, trajectory_testing.TRAJECTORY_ID_1)
      self.assertIn("byte limit", meta_limit)
      self.assertEqual(meta_kind, "metadata")
      self.assertEqual(meta_traj_id, trajectory_testing.TRAJECTORY_ID_1)

    writer.flush()

    self.assertEqual(writer.queued_bytes, 0)
    self.assertLen(writer.processed_tasks, 2)
    # After the queue drains, subsequent writes are admitted again.
    writer.enqueue(metadata=meta, step=make_heavy_step(4))
    writer.flush()
    self.assertLen(writer.processed_tasks, 3)
    self.assertEqual(writer.queued_bytes, 0)

  def test_enqueue_excluded_step_arrays_do_not_count_toward_byte_budget(
      self,
  ) -> None:
    heavy_step = trajectory_types.TunixAgentStep(
        step_id=2,
        source=trajectory_lib.Source.AGENT,
        message="ok",
        assistant_tokens=np.zeros(4096, dtype=np.int64),
    )

    def enqueue_pair_while_stalled(writer: _TestAsyncWriter) -> int:
      with self._stalled_worker(writer):
        # Buffers heavy_step; without exclusion this crosses 8_000 bytes.
        writer.enqueue(step=heavy_step)
        with mock.patch.object(logging, "error") as mock_log_error:
          writer.enqueue(step_id=3)
        drop_count = mock_log_error.call_count
      writer.flush()
      return drop_count

    # Negative control: without exclusion, the 32 KiB array trips the cap.
    unfiltered_writer = self._create_writer(max_queue_bytes=8_000)
    self.assertEqual(enqueue_pair_while_stalled(unfiltered_writer), 1)
    self.assertLen(unfiltered_writer.processed_tasks, 2)

    # With exclusion, the dropped array does not trip max_queue_bytes.
    filtered_writer = self._create_writer(
        max_queue_bytes=8_000,
        exclude_step_arrays=("assistant_tokens",),
    )
    self.assertEqual(enqueue_pair_while_stalled(filtered_writer), 0)
    self.assertLen(filtered_writer.processed_tasks, 3)
    self.assertEqual(filtered_writer.queued_bytes, 0)

  def test_enqueue_counts_step_arrays_lists_text_and_metadata_metrics_bytes(
      self,
  ) -> None:
    # Step payload breakdown: 2,048 base overhead + 1,000 message + 500
    # reasoning + 4,000 observation + 4,096 ndarray (16*16*8*2) + 3,200 Python
    # list (100 * 32) = 14,844 bytes. Also includes content=None to pin the
    # None-content guard.
    moe_step = trajectory_types.TunixAgentStep(
        step_id=2,
        source=trajectory_lib.Source.AGENT,
        message="m" * 1000,
        reasoning_content="r" * 500,
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(content=None),
                trajectory_lib.ObservationResult(content="o" * 4000),
            ]
        ),
        assistant_tokens=[1] * 100,
        prefill_routed_experts=np.zeros((16, 16, 8), dtype=np.int16),
        prefill_start=0,
        prefill_num_context=4,
    )
    expected_step_bytes = 2_048 + 1_000 + 500 + 4_000 + 4_096 + 3_200
    # Set max_queue_bytes to the exact buffered total (18_940) to pin the `>=`
    # boundary check.
    exact_watermark_bytes = 4_096 + expected_step_bytes
    writer = self._create_writer(max_queue_bytes=exact_watermark_bytes)

    with self._stalled_worker(writer):
      # Metadata-only and metrics-only tasks each accrue base overhead (2,048).
      writer.enqueue(metadata=trajectory_testing.METADATA_1)
      self.assertEqual(writer.queued_bytes, 2_048)
      writer.enqueue(
          trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
          metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 1.0}),
      )
      self.assertEqual(writer.queued_bytes, 4_096)

      # Step task brings queued_bytes to exact equality with max_queue_bytes.
      writer.enqueue(step=moe_step)
      self.assertEqual(writer.queued_bytes, exact_watermark_bytes)

      # At exact equality (`queued_bytes == max_queue_bytes`), next task drops.
      with mock.patch.object(logging, "error") as mock_log_error:
        writer.enqueue(step=moe_step)
      mock_log_error.assert_called_once()

    writer.flush()

    self.assertLen(writer.processed_tasks, 4)
    self.assertEqual(writer.queued_bytes, 0)

  def test_enqueue_counts_base_atif_step_metrics_scalar_list_bytes(
      self,
  ) -> None:
    # Base ATIF Step has no EXCLUDABLE_ARRAY_FIELDS; per-token lists live in
    # step.metrics. Breakdown: 2,048 base + 2 message + (100 + 50) * 32 = 6,850
    # bytes (logprobs=None is skipped).
    atif_step = trajectory_lib.Step(
        step_id=2,
        source=trajectory_lib.Source.AGENT,
        message="ok",
        metrics=trajectory_lib.Metrics(
            prompt_token_ids=[1] * 100,
            completion_token_ids=[2] * 50,
            logprobs=None,
        ),
    )
    expected_step_bytes = 2_048 + 2 + (100 + 50) * 32
    writer = self._create_writer(max_queue_bytes=expected_step_bytes)

    with self._stalled_worker(writer):
      writer.enqueue(step=atif_step)
      self.assertEqual(writer.queued_bytes, expected_step_bytes)

      with mock.patch.object(logging, "error") as mock_log_error:
        writer.enqueue(step=atif_step)
      mock_log_error.assert_called_once()

    writer.flush()

    self.assertLen(writer.processed_tasks, 2)
    self.assertEqual(writer.queued_bytes, 0)

  def test_init_preserves_positional_args_and_requires_keyword_max_queue_bytes(
      self,
  ) -> None:
    class _PositionalWriter(async_writer.AsyncWriter[_TestWriteTask]):

      def _process_task(self, task: _TestWriteTask) -> None:
        del task

    custom_batching = async_writer.BatchConfig(max_items=16, max_wait_s=0.1)
    writer = _PositionalWriter(
        "PosWorker", 128, custom_batching, True, ("logprobs",)
    )
    self.addCleanup(writer.close)

    self.assertEqual(writer.max_queue_size, 128)
    self.assertEqual(
        writer.max_queue_bytes, async_writer.DEFAULT_MAX_QUEUE_BYTES
    )
    self.assertEqual(writer.exclude_step_arrays, frozenset({"logprobs"}))

    ctor: Any = _PositionalWriter
    with self.assertRaises(TypeError):
      ctor("PosWorker", 128, custom_batching, True, (), 4096)

  def test_close_timeout_discard_releases_queued_bytes_to_zero(self) -> None:
    writer = self._create_writer(max_queue_size=10)
    worker_started = threading.Event()
    unblock_worker = threading.Event()
    self.addCleanup(unblock_worker.set)

    def blocked_process_task(task: _TestWriteTask) -> None:
      del task
      worker_started.set()
      unblock_worker.wait(timeout=_WORKER_BLOCK_TIMEOUT_S)

    with mock.patch.object(
        writer, "_process_task", side_effect=blocked_process_task
    ):
      writer.enqueue(step_id=1)
      self.assertTrue(worker_started.wait(timeout=_WORKER_START_TIMEOUT_S))
      writer.enqueue(step_id=2)
      writer.enqueue(step_id=3)
      self.assertGreater(writer.queued_bytes, 0)

      writer.close(timeout=_CLOSE_TIMEOUT_S)

    self.assertEqual(writer.queued_bytes, 0)


class StepArrayFilteringTest(trajectory_testing.TrajectoryTestCase):
  """Tests configurable pre-queue dropping of step array fields."""

  def _create_writer(self, **kwargs) -> _TestAsyncWriter:
    writer = _TestAsyncWriter(**kwargs)
    self.addCleanup(writer.close)
    return writer

  def test_writer_rejects_string_exclusions(self) -> None:
    with self.assertRaisesRegex(TypeError, r"not a string"):
      _TestAsyncWriter(exclude_step_arrays="logprobs")

  def test_writer_exposes_exclusions_without_checking_names(self) -> None:
    # Field names are schema-specific and validated by the owning store.
    writer = self._create_writer(exclude_step_arrays=["logprobs", "unknown"])

    self.assertEqual(
        writer.exclude_step_arrays, frozenset({"logprobs", "unknown"})
    )

  def test_enqueue_drops_excluded_arrays_without_mutating_caller_step(
      self,
  ) -> None:
    writer = self._create_writer(
        exclude_step_arrays=["assistant_tokens", "logprobs"]
    )
    step = trajectory_types_testing.TUNIX_AGENT_STEP_1.model_copy(deep=True)

    writer._enqueue(
        _TestWriteTask(
            metadata=trajectory_types_testing.TUNIX_METADATA_1, step=step
        )
    )
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)
    processed_task = writer.processed_tasks[0]
    self.assertEqual(
        processed_task.step,
        trajectory_types_testing.TUNIX_AGENT_STEP_1.without_excluded_fields(
            frozenset({"assistant_tokens", "logprobs"})
        ).to_atif_step(),
    )
    self.assertStepEqual(step, trajectory_types_testing.TUNIX_AGENT_STEP_1)

  def test_enqueue_filters_before_deep_copy(self) -> None:
    writer = self._create_writer(
        copy_step=True, exclude_step_arrays=["assistant_tokens", "logprobs"]
    )
    task = _TestWriteTask(
        metadata=trajectory_types_testing.TUNIX_METADATA_1,
        step=trajectory_types_testing.TUNIX_AGENT_STEP_1,
    )

    with mock.patch.object(
        trajectory_lib, "deep_copy", wraps=trajectory_lib.deep_copy
    ) as mock_deep_copy:
      writer._enqueue(task)

    (copied_step,) = [
        call.args[0]
        for call in mock_deep_copy.call_args_list
        if isinstance(call.args[0], trajectory_lib.Step)
    ]
    self.assertIsNone(copied_step.assistant_tokens)
    self.assertIsNone(copied_step.logprobs)
    self.assertIsNotNone(copied_step.assistant_masks)
    self.assertIsNotNone(
        trajectory_types_testing.TUNIX_AGENT_STEP_1.assistant_tokens
    )


class AsyncWriterShutdownHookTest(parameterized.TestCase):
  """Tests the atexit hook that drains writers still live at process exit."""

  def test_live_writer_is_registered_and_unregistered_on_close(self) -> None:
    writer = _TestAsyncWriter()
    self.assertIn(writer, async_writer._LIVE_WRITERS)

    writer.close()

    self.assertNotIn(writer, async_writer._LIVE_WRITERS)

  def test_pending_writes_persisted_by_shutdown_hook(self) -> None:
    writer = _TestAsyncWriter()
    self.addCleanup(async_writer._LIVE_WRITERS.discard, writer)
    self.addCleanup(writer.close)
    writer.enqueue(step_id=1)

    async_writer._close_live_writers()

    self.assertTrue(writer.is_closed)
    self.assertLen(writer.processed_tasks, 1)

  def test_shutdown_hook_suppresses_close_errors(self) -> None:
    failing_writer = _TestAsyncWriter()
    healthy_writer = _TestAsyncWriter()
    self.addCleanup(async_writer._LIVE_WRITERS.discard, failing_writer)
    self.addCleanup(async_writer._LIVE_WRITERS.discard, healthy_writer)
    self.addCleanup(failing_writer.close)
    self.addCleanup(healthy_writer.close)
    failing_writer.enqueue(trajectory_id=trajectory_testing.TRAJECTORY_ID_1)
    healthy_writer.enqueue(trajectory_id=trajectory_testing.TRAJECTORY_ID_2)

    with mock.patch.object(
        failing_writer, "close", side_effect=RuntimeError("close failed")
    ):
      with mock.patch.object(logging, "exception") as mock_log_exception:
        async_writer._close_live_writers()

    mock_log_exception.assert_called_once()
    self.assertTrue(healthy_writer.is_closed)
    self.assertLen(healthy_writer.processed_tasks, 1)


class AsyncWriterBatchingTest(trajectory_testing.TrajectoryTestCase):
  """Unit tests for BatchConfig, TrajectoryBatch, and adaptive batching."""

  def _create_writer(
      self,
      batching: async_writer.BatchConfig | None = (
          async_writer.DEFAULT_BATCH_CONFIG
      ),
      fail_on_step_id: int | None = None,
      retryable_error_step_ids: Sequence[int] = (),
      batch_error_on_call: int | None = None,
      block_on_batch_call: int | None = None,
      telemetry: telemetry_lib.StoreTelemetry | None = None,
  ) -> _TestAsyncWriter:
    """Creates a test writer with guaranteed cleanup on test completion."""
    writer = _TestAsyncWriter(
        batching=batching,
        fail_on_step_id=fail_on_step_id,
        retryable_error_step_ids=retryable_error_step_ids,
        batch_error_on_call=batch_error_on_call,
        block_on_batch_call=block_on_batch_call,
        telemetry=telemetry,
    )
    self.addCleanup(writer.close)
    self.addCleanup(writer.unblock_batch_event.set)
    return writer

  @parameterized.named_parameters(
      dict(
          testcase_name="defaults",
          kwargs={},
          expected_max_items=32,
          expected_max_wait_s=0.25,
      ),
      dict(
          testcase_name="custom_limits",
          kwargs={"max_items": 8, "max_wait_s": 0.5},
          expected_max_items=8,
          expected_max_wait_s=0.5,
      ),
      dict(
          testcase_name="zero_max_wait_s",
          kwargs={"max_items": 16, "max_wait_s": 0.0},
          expected_max_items=16,
          expected_max_wait_s=0.0,
      ),
  )
  def test_batch_config_init_with_valid_limits_sets_expected_fields(
      self,
      kwargs: dict[str, int | float],
      expected_max_items: int,
      expected_max_wait_s: float,
  ) -> None:
    config = async_writer.BatchConfig(**kwargs)

    self.assertEqual(config.max_items, expected_max_items)
    self.assertEqual(config.max_wait_s, expected_max_wait_s)

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_max_items",
          max_items=0,
          max_wait_s=0.25,
          expected_error=r"BatchConfig\.max_items must be positive",
      ),
      dict(
          testcase_name="negative_max_items",
          max_items=-1,
          max_wait_s=0.25,
          expected_error=r"BatchConfig\.max_items must be positive",
      ),
      dict(
          testcase_name="negative_max_wait_s",
          max_items=8,
          max_wait_s=-0.1,
          expected_error=r"BatchConfig\.max_wait_s must be non-negative",
      ),
  )
  def test_batch_config_init_with_invalid_limits_raises_value_error(
      self,
      max_items: int,
      max_wait_s: float,
      expected_error: str,
  ) -> None:
    with self.assertRaisesRegex(ValueError, expected_error):
      async_writer.BatchConfig(
          max_items=max_items,
          max_wait_s=max_wait_s,
      )

  def test_writer_init_with_none_batching_uses_default_batch_config(
      self,
  ) -> None:
    writer = self._create_writer(batching=None)

    self.assertEqual(writer.batching, async_writer.DEFAULT_BATCH_CONFIG)

  def test_group_tasks_by_trajectory_with_empty_sequence_returns_empty_tuple(
      self,
  ) -> None:
    self.assertEmpty(async_writer.group_tasks_by_trajectory([]))

  def test_group_tasks_by_trajectory_with_mixed_tasks_groups_by_run_and_id(
      self,
  ) -> None:
    meta_1_v1 = trajectory_testing.make_metadata(
        trajectory_id="traj_1", session_id="s1_v1"
    )
    meta_1_v2 = trajectory_testing.make_metadata(
        trajectory_id="traj_1", session_id="s1_v2"
    )
    meta_2_v1 = trajectory_testing.make_metadata(
        trajectory_id="traj_2", session_id="s2_v1"
    )
    meta_1_run_b = trajectory_testing.make_metadata(
        trajectory_id="traj_1", session_id="s1_run_b"
    )

    t1_step1 = _TestWriteTask(
        metadata=meta_1_v1,
        step=trajectory_testing.make_step(step_id=1),
        run_id="run_a",
    )
    t2_step1 = _TestWriteTask(
        metadata=meta_2_v1,
        step=trajectory_testing.make_step(step_id=1),
        run_id="run_a",
    )
    t1_step2 = _TestWriteTask(
        metadata=meta_1_v2,
        step=trajectory_testing.make_step(step_id=2),
        run_id="run_a",
    )
    t1_metrics1 = _TestWriteTask(
        trajectory_id="traj_1",
        metrics=trajectory_lib.TrajectoryMetrics(
            extra={"reward": 0.5, "kl": 0.1}
        ),
        run_id="run_a",
    )
    t1_metrics2 = _TestWriteTask(
        trajectory_id="traj_1",
        metrics=trajectory_lib.TrajectoryMetrics(
            extra={"reward": 1.0, "entropy": 0.2}
        ),
        run_id="run_a",
    )
    t2_metrics1 = _TestWriteTask(
        trajectory_id="traj_2",
        metrics=trajectory_lib.TrajectoryMetrics(extra={"reward": -1.0}),
        run_id="run_a",
    )
    t1_run_b_step1 = _TestWriteTask(
        metadata=meta_1_run_b,
        step=trajectory_testing.make_step(step_id=1),
        run_id="run_b",
    )

    trajectory_batches = async_writer.group_tasks_by_trajectory([
        t1_step1,
        t2_step1,
        t1_step2,
        t1_metrics1,
        t1_metrics2,
        t2_metrics1,
        t1_run_b_step1,
    ])

    self.assertLen(trajectory_batches, 3)

    traj_batch_1, traj_batch_2, traj_batch_1_run_b = trajectory_batches
    self.assertEqual(traj_batch_1.trajectory_id, "traj_1")
    self.assertEqual(traj_batch_1.run_id, "run_a")
    self.assertIsNotNone(traj_batch_1.latest_metadata_task)
    self.assertEqual(
        traj_batch_1.latest_metadata_task.metadata.session_id, "s1_v2"
    )
    self.assertEqual(
        [t.step.step_id for t in traj_batch_1.step_tasks if t.step is not None],
        [1, 2],
    )
    self.assertIsNotNone(traj_batch_1.merged_queued_metrics_task)
    self.assertEqual(
        traj_batch_1.merged_queued_metrics_task.metrics.extra,
        {"reward": 1.0, "kl": 0.1, "entropy": 0.2},
    )

    # Distinct trajectory `traj_2` retains its own latest metadata and metrics.
    self.assertEqual(traj_batch_2.trajectory_id, "traj_2")
    self.assertEqual(traj_batch_2.run_id, "run_a")
    self.assertIsNotNone(traj_batch_2.latest_metadata_task)
    self.assertEqual(
        traj_batch_2.latest_metadata_task.metadata.session_id, "s2_v1"
    )
    self.assertEqual(
        [t.step.step_id for t in traj_batch_2.step_tasks if t.step is not None],
        [1],
    )
    self.assertIsNotNone(traj_batch_2.merged_queued_metrics_task)
    self.assertEqual(
        traj_batch_2.merged_queued_metrics_task.metrics.extra, {"reward": -1.0}
    )

    # Same trajectory_id `traj_1` under a different `run_id` stays isolated.
    self.assertEqual(traj_batch_1_run_b.trajectory_id, "traj_1")
    self.assertEqual(traj_batch_1_run_b.run_id, "run_b")
    self.assertIsNotNone(traj_batch_1_run_b.latest_metadata_task)
    self.assertEqual(
        traj_batch_1_run_b.latest_metadata_task.metadata.session_id,
        "s1_run_b",
    )

  def test_group_tasks_by_trajectory_with_metrics_and_step_only_sets_fields(
      self,
  ) -> None:
    metrics_none_1 = _TestWriteTask(
        trajectory_id="traj_metrics_none",
        metrics=trajectory_lib.TrajectoryMetrics(extra=None),
    )
    metrics_none_2 = _TestWriteTask(
        trajectory_id="traj_metrics_none",
        metrics=trajectory_lib.TrajectoryMetrics(extra=None),
    )
    step_only = _TestWriteTask(
        metadata=trajectory_testing.make_metadata(
            trajectory_id="traj_step_only"
        ),
        step=trajectory_testing.make_step(step_id=1),
    )

    none_batch, step_batch = async_writer.group_tasks_by_trajectory(
        [metrics_none_1, metrics_none_2, step_only]
    )

    self.assertIsNone(none_batch.latest_metadata_task)
    self.assertEmpty(none_batch.step_tasks)
    self.assertIsNotNone(none_batch.merged_queued_metrics_task)
    self.assertIsNone(none_batch.merged_queued_metrics_task.metrics.extra)

    self.assertIsNotNone(step_batch.latest_metadata_task)
    self.assertLen(step_batch.step_tasks, 1)
    self.assertIsNone(step_batch.merged_queued_metrics_task)

  def test_group_tasks_by_trajectory_merges_queued_metrics_and_preserves_empty_extra(
      self,
  ) -> None:
    class _CustomTrajectoryMetrics(trajectory_lib.TrajectoryMetrics):
      reward: float | None = None
      kl_divergence: float | None = None

    empty_extra_1 = _TestWriteTask(
        trajectory_id="traj_empty_extra",
        metrics=trajectory_lib.TrajectoryMetrics(extra={}),
    )
    empty_extra_2 = _TestWriteTask(
        trajectory_id="traj_empty_extra",
        metrics=trajectory_lib.TrajectoryMetrics(extra=None),
    )
    custom_metrics_1 = _TestWriteTask(
        trajectory_id="traj_custom_metrics",
        metrics=_CustomTrajectoryMetrics(
            reward=1.5, kl_divergence=0.1, extra={"a": 1}
        ),
    )
    custom_metrics_2 = _TestWriteTask(
        trajectory_id="traj_custom_metrics",
        metrics=_CustomTrajectoryMetrics(reward=2.0, extra={"b": 2}),
    )

    empty_extra_batch, custom_batch = async_writer.group_tasks_by_trajectory([
        empty_extra_1,
        empty_extra_2,
        custom_metrics_1,
        custom_metrics_2,
    ])

    self.assertIsNotNone(empty_extra_batch.merged_queued_metrics_task)
    self.assertEqual(
        empty_extra_batch.merged_queued_metrics_task.metrics.extra, {}
    )
    self.assertIsNotNone(custom_batch.merged_queued_metrics_task)
    self.assertEqual(
        custom_batch.merged_queued_metrics_task.metrics,
        _CustomTrajectoryMetrics(
            reward=2.0, kl_divergence=0.1, extra={"a": 1, "b": 2}
        ),
    )

  def test_enqueue_with_non_retryable_error_keeps_zero_wait(
      self,
  ) -> None:
    writer = self._create_writer(fail_on_step_id=1)

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=1)
      writer.flush()

    self.assertTrue(
        any(
            "failed to write step (step_id=1)" in msg
            for msg in log_output.output
        )
    )
    self.assertEmpty(writer.failed_batches)
    # Non-retryable ValueError on step 1 leaves `batch_wait_s` at 0.0.
    self.assertEqual(writer.batch_wait_s, 0.0)

  def test_enqueue_when_batch_wait_is_zero_writes_idle_tasks_immediately(
      self,
  ) -> None:
    writer = self._create_writer()
    self.assertEqual(writer.batching, async_writer.DEFAULT_BATCH_CONFIG)
    self.assertEqual(writer.batch_wait_s, 0.0)

    for step_id in (1, 2, 3):
      writer.enqueue(step_id=step_id)
      writer.flush()

    # When the queue is idle at `batch_wait_s == 0.0`, each task runs
    # immediately as a 1-task batch with zero artificial waiting.
    self.assertEqual(writer.batch_wait_s, 0.0)
    self.assertEqual([len(b) for b in writer.processed_batches], [1, 1, 1])
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [1, 2, 3],
    )

  def test_enqueue_when_batch_wait_is_zero_drains_backlogged_queue_up_to_max_items(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=3, max_wait_s=0.25),
        block_on_batch_call=1,
    )
    self.assertEqual(writer.batch_wait_s, 0.0)

    writer.enqueue(step_id=1)
    self.assertTrue(
        writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
    )
    # Enqueue 5 more tasks while task 1 is executing at `batch_wait_s == 0.0`.
    for step_id in (2, 3, 4, 5, 6):
      writer.enqueue(step_id=step_id)
    writer.unblock_batch_event.set()
    writer.flush()

    # Even with `batch_wait_s == 0.0`, already-queued tasks are drained via
    # `get_nowait()` up to `max_items=3` with zero waiting: [1, 3, 2].
    self.assertEqual(writer.batch_wait_s, 0.0)
    self.assertEqual([len(b) for b in writer.processed_batches], [1, 3, 2])
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [1, 2, 3, 4, 5, 6],
    )

  def test_close_with_backlogged_tasks_at_zero_wait_coalesces_and_drains_all(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=8, max_wait_s=0.25),
        block_on_batch_call=1,
    )

    writer.enqueue(step_id=1)
    self.assertTrue(
        writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
    )
    writer.enqueue(step_id=2)
    writer.enqueue(step_id=3)
    writer.enqueue(step_id=4)
    # Signal close while tasks 2..4 are queued behind in-flight task 1; wait
    # until `None` is queued behind task 4 so zero-wait drain must hit and
    # re-queue `None` before flushing [2, 3, 4] and exiting.
    sentinel_queued = threading.Event()
    orig_put = writer._queue.put

    def notify_on_sentinel(
        item: tuple[_TestWriteTask, int] | None,
        *args: object,
        **kwargs: object,
    ) -> None:
      orig_put(item, *args, **kwargs)
      if item is None:
        sentinel_queued.set()

    with mock.patch.object(
        writer._queue, "put", side_effect=notify_on_sentinel
    ):
      close_thread = threading.Thread(target=writer.close)
      close_thread.start()
      self.assertTrue(sentinel_queued.wait(timeout=_WORKER_START_TIMEOUT_S))
    writer.unblock_batch_event.set()
    close_thread.join(timeout=_WORKER_START_TIMEOUT_S)

    self.assertFalse(close_thread.is_alive())
    self.assertTrue(writer.is_closed)
    self.assertEqual([len(b) for b in writer.processed_batches], [1, 3])
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [1, 2, 3, 4],
    )
    self.assertEqual(writer._queue.unfinished_tasks, 0)

  def test_enqueue_after_retryable_error_hands_off_batches_and_decays_wait_to_zero(
      self,
  ) -> None:
    config = async_writer.BatchConfig(max_items=4, max_wait_s=0.25)
    # Call 1 fails with 429 and hands step 1 to `_on_batch_failed`, call 2
    # blocks on step 2 so steps 3..6 coalesce into batch 3.
    writer = self._create_writer(
        batching=config,
        batch_error_on_call=1,
        block_on_batch_call=2,
    )

    with self.assertLogs(level=logging.ERROR) as log_output:
      # 1. Step 1 triggers a retryable 429 (`batch_wait_s` -> 0.05s) and hands
      # off to `_on_batch_failed`.
      writer.enqueue(step_id=1)
      writer.flush()
      self.assertAlmostEqual(writer.batch_wait_s, 0.05)

      # 2. Step 2 starts call 2; while it runs, enqueue steps 3..6 so the
      # worker collects all 4 together up to `max_items=4`.
      writer.enqueue(step_id=2)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      for step_id in (3, 4, 5, 6):
        writer.enqueue(step_id=step_id)
      writer.unblock_batch_event.set()
      writer.flush()

      # 2 clean batches completed (step 2 and steps 3..6) -> `0.03s`.
      self.assertAlmostEqual(writer.batch_wait_s, 0.03)
      self.assertEqual([len(b) for b in writer.processed_batches], [1, 4])

      # 3. Complete 3 more clean batches to decay `batch_wait_s` to `0.0`.
      for step_id in (7, 8, 9):
        writer.enqueue(step_id=step_id)
        writer.flush()

    self.assertTrue(
        any(
            "failed to process a write batch" in msg
            for msg in log_output.output
        )
    )
    self.assertLen(writer.failed_batches, 1)
    failed_tasks, failed_exc = writer.failed_batches[0]
    self.assertEqual(
        [t.step.step_id for t in failed_tasks if t.step is not None], [1]
    )
    self.assertIn("429", str(failed_exc))
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [2, 3, 4, 5, 6, 7, 8, 9],
    )
    self.assertEqual(writer.batch_wait_s, 0.0)

  def test_increase_and_decrease_batch_wait_adjust_wait_s_and_cap_at_max(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=8, max_wait_s=0.25)
    )

    # 1 retryable error -> +0.05s (`batch_wait_s == 0.05s`).
    writer._increase_batch_wait()
    self.assertAlmostEqual(writer.batch_wait_s, 0.05)

    # 3 clean batches -> -0.03s (`batch_wait_s == 0.02s`).
    for _ in range(3):
      writer._decrease_batch_wait()
    self.assertAlmostEqual(writer.batch_wait_s, 0.02)

    # Another error before reaching 0.0 -> adds +0.05s (`0.07s`),
    # requiring 7 clean batches (instead of 5) to decay back to 0.0.
    writer._increase_batch_wait()
    self.assertAlmostEqual(writer.batch_wait_s, 0.07)

    # 5 more errors saturate and cap `batch_wait_s` at `max_wait_s` (`0.25s`).
    for _ in range(5):
      writer._increase_batch_wait()
    self.assertAlmostEqual(writer.batch_wait_s, 0.25)

    # 25 clean batches decay `0.25s` by `0.01s` per batch back to `0.0s`.
    for _ in range(25):
      writer._decrease_batch_wait()
    self.assertEqual(writer.batch_wait_s, 0.0)

    # Extra `_decrease_batch_wait()` at `0.0s` is a no-op.
    writer._decrease_batch_wait()
    self.assertEqual(writer.batch_wait_s, 0.0)

  def test_increase_batch_wait_with_zero_max_wait_s_keeps_zero_wait(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=8, max_wait_s=0.0)
    )

    writer._increase_batch_wait()

    self.assertEqual(writer.batch_wait_s, 0.0)

  def test_collect_next_batch_when_max_items_reached_splits_batches(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=2, max_wait_s=0.25),
        block_on_batch_call=1,
    )
    writer._increase_batch_wait()

    writer.enqueue(step_id=1)
    self.assertTrue(
        writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
    )
    for step_id in (2, 3, 4, 5):
      writer.enqueue(step_id=step_id)
    writer.unblock_batch_event.set()
    writer.flush()

    # Task 1 runs in batch 1; tasks 2..5 split into two 2-task batches by
    # `max_items=2`.
    self.assertEqual([len(b) for b in writer.processed_batches], [1, 2, 2])

  def test_drain_queued_tasks_stops_when_deadline_expires(self) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=4, max_wait_s=0.25)
    )
    task_1 = _TestWriteTask(
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.make_step(step_id=1),
    )
    task_2 = _TestWriteTask(
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.make_step(step_id=2),
    )
    task_3 = _TestWriteTask(
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.make_step(step_id=3),
    )
    writer._queue.put_nowait((task_2, 0))
    writer._queue.put_nowait((task_3, 0))
    collected = [task_1]

    # First check pulls task_2; second sees an expired deadline and breaks
    # instead of calling queue.get() with a negative timeout.
    with mock.patch.object(
        async_writer.time, "monotonic", side_effect=[10.0, 10.5]
    ):
      shutdown_seen = writer._drain_queued_tasks(
          collected, max_items=4, deadline=10.25
      )

    self.assertFalse(shutdown_seen)
    self.assertEqual(collected, [task_1, task_2])
    self.assertIs(
        writer._release_dequeued_item(writer._queue.get_nowait()), task_3
    )

  def test_drain_queued_tasks_requeues_shutdown_sentinel_and_returns_true(
      self,
  ) -> None:
    writer = self._create_writer()
    task_1 = _TestWriteTask(
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.make_step(step_id=1),
    )
    writer._queue.put_nowait(None)
    collected = [task_1]

    shutdown_seen = writer._drain_queued_tasks(collected, max_items=4)

    self.assertTrue(shutdown_seen)
    self.assertEqual(collected, [task_1])
    self.assertIsNone(writer._queue.get_nowait())
    writer._queue.task_done()
    self.assertEqual(writer._queue.unfinished_tasks, 0)

  def test_collect_next_batch_waits_for_arrivals_when_batch_wait_positive(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=4, max_wait_s=5.0)
    )
    writer._batch_wait_s = 5.0
    waiting_for_more = threading.Event()
    orig_get = writer._queue.get

    def notify_on_timed_get(
        *args: object, **kwargs: object
    ) -> tuple[_TestWriteTask, int] | None:
      if kwargs.get("timeout") is not None:
        waiting_for_more.set()
      return orig_get(*args, **kwargs)

    with mock.patch.object(
        writer._queue, "get", side_effect=notify_on_timed_get
    ):
      writer.enqueue(step_id=1)
      self.assertTrue(waiting_for_more.wait(timeout=2.0))
      writer.enqueue(step_id=2)
      # Close sends the sentinel so [1, 2] flushes immediately without waiting
      # out the remaining 5s window.
      writer.close(timeout=_WORKER_START_TIMEOUT_S)

    self.assertEqual([len(b) for b in writer.processed_batches], [2])
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [1, 2],
    )

  def test_close_during_batch_collection_flushes_partial_batch_and_exits(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=8, max_wait_s=5.0)
    )
    writer._increase_batch_wait()

    # Enqueue 1 task so the worker enters `queue.get(timeout=remaining_s)`
    # waiting for up to 7 more tasks, then call `close()` to enqueue `None`.
    writer.enqueue(step_id=1)
    writer.close(timeout=_WORKER_START_TIMEOUT_S)

    self.assertTrue(writer.is_closed)
    self.assertIsNotNone(writer._worker_thread)
    self.assertFalse(writer._worker_thread.is_alive())
    (processed_task,) = writer.processed_tasks
    self.assertEqual(processed_task.step.step_id, 1)

  def test_process_batch_when_task_raises_permanent_error_isolates_and_decays_wait(
      self,
  ) -> None:
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=4, max_wait_s=0.25),
        fail_on_step_id=3,
        block_on_batch_call=1,
    )
    writer._increase_batch_wait()

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=1)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      for step_id in (2, 3, 4, 5):
        writer.enqueue(step_id=step_id)
      writer.unblock_batch_event.set()
      writer.flush()

    self.assertTrue(
        any(
            "_TestAsyncWriterWorker failed to write step (step_id=3)" in msg
            for msg in log_output.output
        )
    )
    self.assertEmpty(writer.failed_batches)
    self.assertAlmostEqual(writer.batch_wait_s, 0.03)
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [1, 2, 4, 5],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="mid_batch_error_hands_off_fifo_tail",
          retryable_error_step_ids=(3,),
          expected_processed_step_ids=[1, 2],
          expected_failed_step_ids=[3, 4, 5],
      ),
      dict(
          testcase_name="first_task_error_hands_off_full_batch",
          retryable_error_step_ids=(2, 3, 4),
          expected_processed_step_ids=[1],
          expected_failed_step_ids=[2, 3, 4, 5],
      ),
  )
  def test_process_batch_when_task_raises_retryable_error_hands_off_fifo_tail(
      self,
      retryable_error_step_ids: Sequence[int],
      expected_processed_step_ids: Sequence[int],
      expected_failed_step_ids: Sequence[int],
  ) -> None:
    telemetry = telemetry_testing.RecordingTelemetry()
    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=4, max_wait_s=0.25),
        retryable_error_step_ids=retryable_error_step_ids,
        block_on_batch_call=1,
        telemetry=telemetry,
    )
    writer._increase_batch_wait()

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=1)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      for step_id in (2, 3, 4, 5):
        writer.enqueue(step_id=step_id)
      writer.unblock_batch_event.set()
      writer.flush()

    self.assertTrue(
        any(
            "failed to process a write batch" in msg
            for msg in log_output.output
        )
    )
    self.assertLen(writer.failed_batches, 1)
    failed_tasks, failed_exc = writer.failed_batches[0]
    self.assertIsInstance(failed_exc, RuntimeError)
    self.assertIn("429", str(failed_exc))
    self.assertEqual(
        [t.step.step_id for t in failed_tasks if t.step is not None],
        expected_failed_step_ids,
    )
    self.assertAlmostEqual(writer.batch_wait_s, 0.09)
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        expected_processed_step_ids,
    )
    self.assertEqual(telemetry.tasks_written, len(expected_processed_step_ids))
    self.assertEqual(
        telemetry.lost_tasks["write_error"], len(expected_failed_step_ids)
    )

  def test_worker_loop_when_to_atif_raises_logs_error_and_processes_siblings(
      self,
  ) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _BrokenProjectionTask(_TestWriteTask):
      fail_projection: bool = False

      def to_atif(self) -> None:
        if self.fail_projection:
          raise ValueError("Custom step projection failed")
        super().to_atif()

    writer = self._create_writer(
        batching=async_writer.BatchConfig(max_items=4, max_wait_s=0.25),
        block_on_batch_call=1,
    )
    writer._increase_batch_wait()

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=1)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      writer.enqueue(step_id=2)
      writer._enqueue(
          _BrokenProjectionTask(
              metadata=trajectory_testing.METADATA_1,
              step=trajectory_testing.make_step(step_id=3),
              fail_projection=True,
          )
      )
      writer.enqueue(step_id=4)
      writer.unblock_batch_event.set()
      writer.flush()
      self.assertAlmostEqual(writer.batch_wait_s, 0.03)

      # A batch where every task fails `to_atif()` (`ready_tasks` is empty)
      # still decays `batch_wait_s` by one step (`0.03s -> 0.02s`).
      writer._enqueue(
          _BrokenProjectionTask(
              metadata=trajectory_testing.METADATA_1,
              step=trajectory_testing.make_step(step_id=5),
              fail_projection=True,
          )
      )
      writer.flush()

    self.assertAlmostEqual(writer.batch_wait_s, 0.02)
    self.assertTrue(
        any(
            "_TestAsyncWriterWorker failed to write step (step_id=3)" in msg
            for msg in log_output.output
        )
    )
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [1, 2, 4],
    )

  def test_telemetry_tracks_queue_full_and_close_timeout(self):
    telemetry = telemetry_testing.RecordingTelemetry()

    # Item-limit overflow (`max_queue_size=2`) plus close_timeout while worker
    # thread is blocked on batch 1.
    stalled = _TestAsyncWriter(
        max_queue_size=2,
        block_on_batch_call=1,
        telemetry=telemetry,
    )
    self.addCleanup(stalled.close)
    self.addCleanup(stalled.unblock_batch_event.set)
    lock_free_on_queue_full: list[bool] = []
    orig_record_lost = telemetry.record_lost_tasks

    def _record_lost_and_check_lock(reason: str, count: int = 1) -> None:
      if reason == "queue_full":
        acquired = stalled._lock.acquire(blocking=False)
        if acquired:
          stalled._lock.release()
        lock_free_on_queue_full.append(acquired)
      orig_record_lost(reason, count)

    telemetry.record_lost_tasks = _record_lost_and_check_lock
    stalled.enqueue(step_id=1)
    self.assertTrue(
        stalled.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
    )
    stalled.enqueue(step_id=2)  # Queued (qsize=1).
    stalled.enqueue(step_id=3)  # Queued (qsize=2 == max_queue_size).
    stalled.enqueue(step_id=4)  # Dropped: item limit.
    stalled.enqueue(
        metrics=trajectory_lib.TrajectoryMetrics(extra={"k": 1})
    )  # Dropped: item limit.
    stalled.enqueue(
        metadata=trajectory_testing.METADATA_1
    )  # Dropped: item limit.
    stalled.close(timeout=_CLOSE_TIMEOUT_S)
    stalled.unblock_batch_event.set()
    stalled.close(timeout=_WORKER_START_TIMEOUT_S)

    self.assertEqual(lock_free_on_queue_full, [True, True, True])
    self.assertEqual(telemetry.lost_tasks["queue_full"], 3)
    self.assertEqual(telemetry.lost_tasks["close_timeout"], 2)
    self.assertEqual(telemetry.lost_tasks["write_error"], 0)
    self.assertEqual(telemetry.tasks_written, 1)
    self.assertGreater(telemetry.bytes_written["step"], 0)
    self.assertGreaterEqual(telemetry.caller_ops["close"], 1)

    # Byte-limit overflow (`max_queue_bytes=1`) also records `queue_full`.
    byte_telemetry = telemetry_testing.RecordingTelemetry()
    byte_capped = _TestAsyncWriter(
        max_queue_size=10,
        max_queue_bytes=1,
        block_on_batch_call=1,
        telemetry=byte_telemetry,
    )
    self.addCleanup(byte_capped.close)
    self.addCleanup(byte_capped.unblock_batch_event.set)
    byte_capped.enqueue(step_id=1)
    self.assertTrue(
        byte_capped.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
    )
    byte_capped.enqueue(step_id=2)  # Queued (queued_bytes >= 1).
    byte_capped.enqueue(step_id=3)  # Dropped: byte limit.
    byte_capped.unblock_batch_event.set()
    byte_capped.flush()
    self.assertEqual(byte_telemetry.lost_tasks["queue_full"], 1)
    self.assertEqual(byte_telemetry.tasks_written, 2)

  def test_telemetry_tracks_per_task_write_error(self):
    telemetry = telemetry_testing.RecordingTelemetry()
    failing = _TestAsyncWriter(fail_on_step_id=2, telemetry=telemetry)
    self.addCleanup(failing.close)
    failing.enqueue(step_id=1)
    failing.enqueue(step_id=2)
    failing.flush()

    self.assertEqual(telemetry.lost_tasks["write_error"], 1)
    self.assertEqual(telemetry.tasks_written, 1)
    self.assertGreater(telemetry.bytes_written["step"], 0)

  def test_telemetry_tracks_whole_batch_write_error(self):
    telemetry = telemetry_testing.RecordingTelemetry()
    batch_failing = _TestAsyncWriter(
        batch_error_on_call=2,
        block_on_batch_call=1,
        telemetry=telemetry,
    )
    self.addCleanup(batch_failing.close)
    self.addCleanup(batch_failing.unblock_batch_event.set)
    batch_failing.enqueue(step_id=1)
    self.assertTrue(
        batch_failing.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
    )
    batch_failing.enqueue(step_id=2)
    batch_failing.enqueue(step_id=3)
    batch_failing.enqueue(step_id=4)
    batch_failing.unblock_batch_event.set()
    batch_failing.flush()

    self.assertEqual(telemetry.lost_tasks["write_error"], 3)
    self.assertEqual(telemetry.tasks_written, 1)

  def test_telemetry_does_not_double_count_partial_then_batch_write_error(self):
    telemetry = telemetry_testing.RecordingTelemetry()
    writer = _TestAsyncWriter(block_on_batch_call=1, telemetry=telemetry)
    self.addCleanup(writer.close)
    self.addCleanup(writer.unblock_batch_event.set)
    orig_process_batch = writer._process_batch
    call_count = 0

    def _partial_then_raise(tasks):
      nonlocal call_count
      call_count += 1
      if call_count == 2:
        writer._record_batch_write_errors([tasks[0]])
        raise TimeoutError("batch boom after partial failure")
      orig_process_batch(tasks)

    with mock.patch.object(
        writer, "_process_batch", side_effect=_partial_then_raise
    ):
      writer.enqueue(step_id=1)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      writer.enqueue(step_id=2)
      writer.enqueue(step_id=3)
      writer.enqueue(step_id=4)
      writer.unblock_batch_event.set()
      writer.flush()

    self.assertEqual(telemetry.lost_tasks["write_error"], 3)
    self.assertEqual(telemetry.tasks_written, 1)

  def test_telemetry_tracks_atif_projection_error_without_write_sec(self):
    telemetry = telemetry_testing.RecordingTelemetry()
    proj_failing = _TestAsyncWriter(telemetry=telemetry)
    self.addCleanup(proj_failing.close)
    bad_task = _TestWriteTask(
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.make_step(step_id=1),
    )
    with mock.patch.object(
        _TestWriteTask, "to_atif", side_effect=ValueError("bad atif")
    ):
      proj_failing._enqueue(bad_task)
      proj_failing.flush()

    self.assertEqual(telemetry.lost_tasks["write_error"], 1)
    self.assertEqual(telemetry.tasks_written, 0)
    self.assertEqual(telemetry.write_count, 0)

  def test_telemetry_adapter_error_in_success_callback_does_not_misreport_loss(
      self,
  ):
    telemetry = telemetry_testing.RecordingTelemetry()
    writer = _TestAsyncWriter(telemetry=telemetry)
    self.addCleanup(writer.close)
    with mock.patch.object(
        telemetry,
        "record_tasks_written",
        side_effect=RuntimeError("telemetry boom"),
    ):
      writer.enqueue(step_id=1)
      writer.flush()
    writer.enqueue(step_id=2)
    writer.flush()

    self.assertEqual(telemetry.lost_tasks["write_error"], 0)
    self.assertEqual(writer.batch_wait_s, 0.0)
    self.assertEqual(telemetry.tasks_written, 1)
    self.assertLen(writer.processed_tasks, 2)

  def test_telemetry_counts_step_array_bytes_after_atif_projection_flush(self):
    telemetry = telemetry_testing.RecordingTelemetry()
    writer = _TestAsyncWriter(telemetry=telemetry)
    self.addCleanup(writer.close)
    arr = np.zeros(32, dtype=np.int32)
    step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="hello",
        reasoning_content="think",
        assistant_tokens=arr,
    )
    writer._enqueue(
        _TestWriteTask(metadata=trajectory_testing.METADATA_1, step=step)
    )
    writer.flush()

    self.assertLen(writer.processed_tasks, 1)
    self.assertIs(type(writer.processed_tasks[0].step), trajectory_lib.Step)
    self.assertEqual(
        telemetry.bytes_written["step"],
        async_writer._BASE_TASK_OVERHEAD_BYTES + 5 + 5 + arr.nbytes,
    )
    self.assertEqual(telemetry.tasks_written, 1)
    self.assertEqual(telemetry.write_count, 1)

  def test_estimate_task_bytes_counts_text_and_excludable_arrays(self):
    meta_task = _TestWriteTask(metadata=trajectory_testing.METADATA_1)
    self.assertEqual(
        async_writer._estimate_task_bytes(meta_task),
        async_writer._BASE_TASK_OVERHEAD_BYTES,
    )
    arr = np.zeros(32, dtype=np.int32)
    step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="hello",
        reasoning_content="think",
        assistant_tokens=arr,
    )
    step_task = _TestWriteTask(
        metadata=trajectory_testing.METADATA_1, step=step
    )
    self.assertEqual(
        async_writer._estimate_task_bytes(step_task),
        async_writer._BASE_TASK_OVERHEAD_BYTES + 5 + 5 + arr.nbytes,
    )

  def test_telemetry_close_guard_handles_exited_repeat_and_timed_out_workers(
      self,
  ):
    telemetry = telemetry_testing.RecordingTelemetry()

    # 1. First close after the started worker already exited still records once.
    exited = _TestAsyncWriter(telemetry=telemetry)
    self.addCleanup(exited.close)
    exited.enqueue(step_id=1)
    exited.flush()
    exited_worker = exited._worker_thread
    if exited_worker is None:
      self.fail("Expected exited writer worker thread to start.")
    exited._queue.put(None)
    exited_worker.join(timeout=_WORKER_START_TIMEOUT_S)
    self.assertFalse(exited_worker.is_alive())
    exited.close()
    self.assertEqual(telemetry.caller_ops["close"], 1)

    # 2. Repeat close on an already-exited worker does not double-count.
    exited.close()
    self.assertEqual(telemetry.caller_ops["close"], 1)

    # 3. Follow-up close after a timed-out close still joins the live worker.
    blocked = _TestAsyncWriter(block_on_batch_call=1, telemetry=telemetry)
    self.addCleanup(blocked.close)
    self.addCleanup(blocked.unblock_batch_event.set)
    blocked.enqueue(step_id=1)
    self.assertTrue(
        blocked.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
    )
    blocked.close(timeout=_CLOSE_TIMEOUT_S)
    blocked_worker = blocked._worker_thread
    if blocked_worker is None:
      self.fail("Expected blocked writer worker thread to start.")
    self.assertTrue(blocked_worker.is_alive())
    self.assertEqual(telemetry.caller_ops["close"], 2)

    orig_join = blocked_worker.join

    def unblock_and_join(timeout: float | None = None) -> None:
      blocked.unblock_batch_event.set()
      orig_join(timeout=timeout)

    with mock.patch.object(
        blocked_worker, "join", side_effect=unblock_and_join
    ):
      blocked.close(timeout=_WORKER_START_TIMEOUT_S)
    self.assertFalse(blocked_worker.is_alive())
    self.assertEqual(telemetry.caller_ops["close"], 3)

  @parameterized.named_parameters(
      ("timeout_error", TimeoutError("timed out"), True),
      ("connection_reset", ConnectionResetError("reset"), True),
      ("value_error", ValueError("bad"), False),
      ("runtime_error", RuntimeError("bug"), False),
      ("bare_os_error", OSError("generic io error"), False),
  )
  def test_default_is_retryable_error_matches_network_and_timeout_only(
      self, exc: Exception, expected: bool
  ) -> None:
    writer = self._create_writer()
    self.assertEqual(
        async_writer.AsyncWriter._is_retryable_error(writer, exc), expected
    )

  def test_whole_batch_retryable_error_calls_on_batch_failed_with_all_tasks(
      self,
  ) -> None:
    class _FailingBatchWriter(_TestAsyncWriter):

      def _process_batch(self, tasks: Sequence[_TestWriteTask]) -> None:
        if len(tasks) > 1:
          raise TimeoutError("persistent storage timeout")
        super()._process_batch(tasks)

    writer = _FailingBatchWriter(
        batching=async_writer.BatchConfig(max_items=4, max_wait_s=0.25),
        block_on_batch_call=1,
    )
    self.addCleanup(writer.close)
    self.addCleanup(writer.unblock_batch_event.set)

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=0)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      writer.enqueue(step_id=1)
      writer.enqueue(step_id=2)
      writer.unblock_batch_event.set()
      writer.flush()

    self.assertLen(writer.failed_batches, 1)
    failed_tasks, failed_exc = writer.failed_batches[0]
    self.assertEqual(
        [t.step.step_id for t in failed_tasks if t.step is not None], [1, 2]
    )
    self.assertIsInstance(failed_exc, TimeoutError)
    self.assertAlmostEqual(writer.batch_wait_s, 0.05)
    self.assertTrue(
        any(
            "failed to process a write batch" in msg
            for msg in log_output.output
        )
    )

  def test_unknown_runtime_error_fails_fast_without_calling_on_batch_failed(
      self,
  ) -> None:
    attempts = 0

    class _BuggyWriter(_TestAsyncWriter):

      def _process_task(self, task: _TestWriteTask) -> None:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("unexpected programming bug")

    writer = _BuggyWriter()
    self.addCleanup(writer.close)

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=1)
      writer.flush()

    self.assertEqual(attempts, 1)
    self.assertEmpty(writer.failed_batches)
    self.assertTrue(
        any(
            "failed to write step (step_id=1)" in msg
            for msg in log_output.output
        )
    )

  def test_non_retryable_batch_error_isolates_poison_pill(self) -> None:
    batch_attempts = 0

    class _PoisonBatchWriter(_TestAsyncWriter):

      def _process_batch(self, tasks: Sequence[_TestWriteTask]) -> None:
        nonlocal batch_attempts
        if len(tasks) > 1:
          batch_attempts += 1
          raise ValueError("poison batch payload")
        super()._process_batch(tasks)

      def _process_task(self, task: _TestWriteTask) -> None:
        if task.step is not None and task.step.step_id == 2:
          raise ValueError("poison step 2")
        super()._process_task(task)

    writer = _PoisonBatchWriter(
        batching=async_writer.BatchConfig(max_items=4, max_wait_s=0.25),
        block_on_batch_call=1,
    )
    self.addCleanup(writer.close)
    self.addCleanup(writer.unblock_batch_event.set)

    with self.assertLogs(level=logging.ERROR) as log_output:
      # Hold the worker on step 0 so steps 1..3 drain together as one batch.
      writer.enqueue(step_id=0)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      writer.enqueue(step_id=1)
      writer.enqueue(step_id=2)
      writer.enqueue(step_id=3)
      writer.unblock_batch_event.set()
      writer.flush()

    # Non-retryable batch fails once, then isolates step 2 via per-task replay.
    self.assertEqual(batch_attempts, 1)
    self.assertEmpty(writer.failed_batches)
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [0, 1, 3],
    )
    self.assertTrue(
        any(
            "failed to write step (step_id=2)" in msg
            for msg in log_output.output
        )
    )

  def test_on_batch_failed_raising_keeps_worker_alive_and_flush_completes(
      self,
  ) -> None:
    class _BrokenHandoffWriter(_TestAsyncWriter):

      def _process_task(self, task: _TestWriteTask) -> None:
        if task.step is not None and task.step.step_id == 1:
          raise TimeoutError("transient storage timeout")
        super()._process_task(task)

      def _on_batch_failed(
          self, tasks: Sequence[_TestWriteTask], exc: BaseException
      ) -> None:
        raise OSError("local disk full")

    writer = _BrokenHandoffWriter()
    self.addCleanup(writer.close)

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=1)
      writer.flush()
      writer.enqueue(step_id=2)
      writer.flush()

    self.assertTrue(
        any(
            "failed while handling a failed write batch" in msg
            for msg in log_output.output
        )
    )
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [2],
    )

  def test_single_task_non_retryable_process_batch_error_logs_directly(
      self,
  ) -> None:
    task_calls = 0

    class _SingleBatchFailWriter(_TestAsyncWriter):

      def _process_batch(self, tasks: Sequence[_TestWriteTask]) -> None:
        raise ValueError("direct single-task batch error")

      def _process_task(self, task: _TestWriteTask) -> None:
        nonlocal task_calls
        task_calls += 1

    telemetry = telemetry_testing.RecordingTelemetry()
    writer = _SingleBatchFailWriter(telemetry=telemetry)
    self.addCleanup(writer.close)

    with self.assertLogs(level=logging.ERROR) as log_output:
      writer.enqueue(step_id=1)
      writer.flush()

    self.assertEqual(task_calls, 0)
    self.assertEmpty(writer.failed_batches)
    self.assertEqual(writer.batch_wait_s, 0.0)
    self.assertEqual(telemetry.lost_tasks["write_error"], 1)
    self.assertEqual(telemetry.tasks_written, 0)
    self.assertTrue(
        any(
            "failed to write step (step_id=1)" in msg
            for msg in log_output.output
        )
    )

  def test_execute_batch_unexpected_error_records_remaining_loss_and_stays_alive(
      self,
  ) -> None:
    telemetry = telemetry_testing.RecordingTelemetry()
    writer = _TestAsyncWriter(block_on_batch_call=1, telemetry=telemetry)
    self.addCleanup(writer.close)
    self.addCleanup(writer.unblock_batch_event.set)
    orig_try_process_batch = writer._try_process_batch
    call_count = 0

    def _partial_then_unexpected(tasks: Sequence[_TestWriteTask]) -> None:
      nonlocal call_count
      call_count += 1
      if call_count == 2:
        writer._record_batch_write_errors([tasks[0]])
        raise RuntimeError("unexpected internal error")
      orig_try_process_batch(tasks)

    with (
        mock.patch.object(
            writer,
            "_try_process_batch",
            autospec=True,
            side_effect=_partial_then_unexpected,
        ),
        self.assertLogs(level=logging.ERROR),
    ):
      writer.enqueue(step_id=1)
      self.assertTrue(
          writer.batch_started_event.wait(timeout=_WORKER_START_TIMEOUT_S)
      )
      writer.enqueue(step_id=2)
      writer.enqueue(step_id=3)
      writer.enqueue(step_id=4)
      writer.unblock_batch_event.set()
      writer.flush()
      writer.enqueue(step_id=5)
      writer.flush()

    self.assertEqual(telemetry.lost_tasks["write_error"], 3)
    self.assertEqual(telemetry.tasks_written, 2)
    self.assertEqual(
        [t.step.step_id for t in writer.processed_tasks if t.step is not None],
        [1, 5],
    )


if __name__ == "__main__":
  absltest.main()
