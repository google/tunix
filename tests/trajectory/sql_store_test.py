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

"""Unit and contract tests for SqlTrajectoryStore."""

from collections.abc import Iterator, Sequence
from concurrent import futures
import contextlib
import datetime
import json
import logging
import math
import os
import threading
from typing import Any, ClassVar
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import pydantic
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from tunix.trajectory import async_writer
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import db_engine
from tunix.trajectory import schema
from tunix.trajectory import schema_testing
from tunix.trajectory import sql_store
from tunix.trajectory import store as store_module
from tunix.trajectory import store_testing
from tunix.trajectory import telemetry as telemetry_lib
from tunix.trajectory import telemetry_testing
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing

_POSTGRES_URL = "postgresql+psycopg2://user@host/db"


class _TestAsyncSqlWriter(sql_store._AsyncSqlWriter):
  """Testable `_AsyncSqlWriter` with explicit failure injection hooks."""

  def __init__(
      self,
      engine: sa.Engine,
      max_cached_trajectories: int = sql_store._MAX_CACHED_TRAJECTORIES,
      bulk_transaction_error: Exception | None = None,
      error_by_step_id: dict[int, Exception] | None = None,
      batch_mode: bool = False,
      telemetry: telemetry_lib.StoreTelemetry | None = None,
  ) -> None:
    super().__init__(
        engine=engine,
        max_cached_trajectories=max_cached_trajectories,
        telemetry=telemetry,
    )
    self.bulk_transaction_error = bulk_transaction_error
    self.error_by_step_id: dict[int, Exception] = (
        dict(error_by_step_id) if error_by_step_id is not None else {}
    )
    self._holding_batch: bool = False
    self._held_tasks: list[async_writer.WriteTask] = []
    self._held_batch_sizes: list[int] = []
    if batch_mode:
      self._increase_batch_wait()

  @contextlib.contextmanager
  def hold_batch(self) -> Iterator[None]:
    """Defers `_enqueue` calls until block exit so all tasks enter one batch."""
    self._holding_batch = True
    try:
      yield
    finally:
      self._holding_batch = False
      if self._held_tasks:
        self._held_batch_sizes.append(len(self._held_tasks))
        for task in self._held_tasks:
          super()._enqueue(task)
        self._held_tasks.clear()

  def _enqueue(self, task: async_writer.WriteTask) -> None:
    if self._holding_batch:
      self._held_tasks.append(task)
      return
    super()._enqueue(task)

  def _collect_next_batch(self) -> list[async_writer.WriteTask]:
    first_task = self._release_dequeued_item(self._queue.get())
    if first_task is None:
      self._queue.task_done()
      return []
    collected: list[async_writer.WriteTask] = [first_task]
    if self._held_batch_sizes and self._batch_wait_s > 0.0:
      expected_size = self._held_batch_sizes.pop(0)
      while len(collected) < expected_size:
        task = self._release_dequeued_item(self._queue.get())
        if task is None:
          self._queue.put_nowait(None)
          self._queue.task_done()
          break
        collected.append(task)
    return collected

  def _upsert_step_rows(
      self, conn: sa.Connection, step_rows: Sequence[dict[str, Any]]
  ) -> None:
    if self.bulk_transaction_error is not None:
      err = self.bulk_transaction_error
      self.bulk_transaction_error = None
      raise err
    for row in step_rows:
      step_id = row["step_id"]
      if step_id in self.error_by_step_id:
        raise self.error_by_step_id.pop(step_id)
    super()._upsert_step_rows(conn, step_rows)


class SqlStoreWriterTest(parameterized.TestCase):
  """Tests for the SQL behavior of _AsyncSqlWriter."""

  def setUp(self) -> None:
    super().setUp()
    self.engine = schema_testing.create_sqlite_memory_engine()
    self.addCleanup(self.engine.dispose)
    schema.METADATA.create_all(self.engine)
    self.executed_sql: list[str] = []
    self.transaction_begins: int = 0
    sa.event.listen(
        self.engine,
        "before_cursor_execute",
        self._record_sql_statement,
    )
    sa.event.listen(
        self.engine,
        "begin",
        self._record_transaction_begin,
    )

  def _record_sql_statement(
      self,
      conn: Any,
      cursor: Any,
      statement: str,
      parameters: Any,
      context: Any,
      executemany: bool,
  ) -> None:
    del conn, cursor, parameters, context, executemany
    self.executed_sql.append(statement)

  def _record_transaction_begin(self, conn: Any) -> None:
    del conn
    self.transaction_begins += 1

  def _reset_sql_tracking(self) -> None:
    """Clears recorded SQL statements and transaction begin counts."""
    self.executed_sql.clear()
    self.transaction_begins = 0

  def _count_sql(self, prefix: str) -> int:
    """Returns the number of executed SQL statements starting with `prefix`."""
    return sum(stmt.startswith(prefix) for stmt in self.executed_sql)

  def _create_writer(
      self,
      max_cached_trajectories: int = sql_store._MAX_CACHED_TRAJECTORIES,
      bulk_transaction_error: Exception | None = None,
      error_by_step_id: dict[int, Exception] | None = None,
      batch_mode: bool = False,
  ) -> _TestAsyncSqlWriter:
    """Returns a writer bound to the test engine, closed on teardown."""
    writer = _TestAsyncSqlWriter(
        engine=self.engine,
        max_cached_trajectories=max_cached_trajectories,
        bulk_transaction_error=bulk_transaction_error,
        error_by_step_id=error_by_step_id,
        batch_mode=batch_mode,
    )
    self.addCleanup(writer.close)
    return writer

  def _fetch_runs(self) -> list[dict[str, Any]]:
    """Returns every row in the runs table."""
    return schema_testing.fetch_all(self.engine, sa.select(schema.RUNS_TABLE))

  def _fetch_runs_by_id(self) -> dict[str, dict[str, Any]]:
    """Returns every row in the runs table keyed by `run_id`."""
    return {row["run_id"]: row for row in self._fetch_runs()}

  def _fetch_trajectories(self) -> list[dict[str, Any]]:
    """Returns every row in the trajectories table."""
    return schema_testing.fetch_all(
        self.engine, sa.select(schema.TRAJECTORIES_TABLE)
    )

  def _fetch_trajectories_by_id(self) -> dict[str, dict[str, Any]]:
    """Returns every row in the trajectories table keyed by `trajectory_id`."""
    return {row["trajectory_id"]: row for row in self._fetch_trajectories()}

  def _fetch_steps(self) -> list[dict[str, Any]]:
    """Returns every row in the steps table, ordered by step id."""
    return schema_testing.fetch_all(
        self.engine,
        sa.select(schema.STEPS_TABLE).order_by(schema.STEPS_TABLE.c.step_id),
    )

  def _fetch_metrics(self) -> list[dict[str, Any]]:
    """Returns every row in the trajectory_metrics table."""
    return schema_testing.fetch_all(
        self.engine, sa.select(schema.TRAJECTORY_METRICS_TABLE)
    )

  def _fetch_metrics_by_id(self) -> dict[str, dict[str, Any]]:
    """Returns every row in trajectory_metrics keyed by `trajectory_id`."""
    return {row["trajectory_id"]: row for row in self._fetch_metrics()}

  def _find_error_exceptions(
      self, records: Sequence[logging.LogRecord]
  ) -> list[BaseException]:
    """Returns exception instances attached to ERROR-level log records."""
    exceptions: list[BaseException] = []
    for record in records:
      if record.levelno == logging.ERROR and record.exc_info is not None:
        _, exc_value, _ = record.exc_info
        if exc_value is not None:
          exceptions.append(exc_value)
    return exceptions

  def test_init_with_postgresql_engine_binds_postgresql_insert(self) -> None:
    mock_engine = mock.MagicMock()
    mock_engine.dialect.name = db_engine.Dialect.POSTGRESQL

    writer = sql_store._AsyncSqlWriter(engine=mock_engine)

    self.assertIs(writer._insert_fn, sql_store.postgresql.insert)

  def test_init_with_sqlite_engine_binds_sqlite_insert(self) -> None:
    writer = self._create_writer()

    self.assertIs(writer._insert_fn, sql_store.sqlite.insert)

  def test_init_with_unsupported_dialect_raises_value_error(self) -> None:
    mock_engine = mock.MagicMock()
    mock_engine.dialect.name = "oracle"

    with self.assertRaisesRegex(ValueError, r"Unsupported database dialect"):
      sql_store._AsyncSqlWriter(engine=mock_engine)

  def test_init_with_negative_max_cached_trajectories_raises_value_error(
      self,
  ) -> None:
    with self.assertRaisesRegex(
        ValueError, r"max_cached_trajectories must be non-negative"
    ):
      sql_store._AsyncSqlWriter(engine=self.engine, max_cached_trajectories=-1)

  def test_resolve_status_with_stated_status_returns_status_as_is(
      self,
  ) -> None:
    atif_metadata = trajectory_testing.CUSTOM_METADATA_1.to_atif_metadata()
    self.assertEqual(
        sql_store._resolve_status(atif_metadata),
        "SUCCEEDED",
    )

  @parameterized.named_parameters(
      ("custom_status", "MAX_STEPS_REACHED", "MAX_STEPS_REACHED"),
      ("padded_status", "  FAILED  ", "FAILED"),
      ("empty_string", "", schema.Status.UNKNOWN),
      ("whitespace_only", "   ", schema.Status.UNKNOWN),
      ("non_string", 123, schema.Status.UNKNOWN),
  )
  def test_resolve_status_strips_whitespace_and_ignores_blank_or_non_string_values(
      self, raw_status: Any, expected: str
  ) -> None:
    metadata = trajectory_testing.METADATA_1.model_copy(
        update={"status": raw_status}
    )
    self.assertEqual(sql_store._resolve_status(metadata), expected)

  def test_resolve_status_reads_canonical_base_metadata_status(self) -> None:
    metadata = trajectory_testing.METADATA_1.model_copy(
        update={"status": "  SUCCEEDED  "}
    )
    self.assertEqual(sql_store._resolve_status(metadata), "SUCCEEDED")

  def test_resolve_status_reads_legacy_packed_extension_status(self) -> None:
    metadata = trajectory_testing.METADATA_1.model_copy(
        update={
            "extra": {
                trajectory_testing.CUSTOM_EXTENSIONS_KEY: {
                    "status": "  SUCCEEDED  "
                }
            }
        }
    )
    self.assertEqual(sql_store._resolve_status(metadata), "SUCCEEDED")

  def test_resolve_status_with_final_metrics_returns_unknown(self) -> None:
    metadata = trajectory_testing.METADATA_1.model_copy(
        update={"final_metrics": trajectory_lib.FinalMetrics(total_steps=5)}
    )
    self.assertEqual(sql_store._resolve_status(metadata), schema.Status.UNKNOWN)

  def test_resolve_status_without_stated_status_returns_unknown(self) -> None:
    self.assertEqual(
        sql_store._resolve_status(trajectory_testing.METADATA_1),
        schema.Status.UNKNOWN,
    )

  @parameterized.named_parameters(
      ("none", None),
      ("empty", ""),
      ("whitespace", "   "),
  )
  def test_enqueue_write_with_blank_run_id_raises_value_error(
      self, blank_run_id: Any
  ) -> None:
    writer = self._create_writer()
    metadata = trajectory_testing.make_metadata(trajectory_id="traj_valid")

    with self.assertRaisesRegex(
        ValueError, r"run_id must be a non-empty string"
    ):
      writer.enqueue_write(run_id=blank_run_id, metadata=metadata)

  @parameterized.named_parameters(
      ("empty", ""),
      ("whitespace", "   "),
  )
  def test_enqueue_write_with_blank_trajectory_id_raises_value_error(
      self, blank_trajectory_id: str
  ) -> None:
    writer = self._create_writer()
    metadata = trajectory_testing.make_metadata(
        trajectory_id=blank_trajectory_id
    )

    with self.assertRaisesRegex(
        ValueError, r"trajectory_id must be a non-empty string"
    ):
      writer.enqueue_write(run_id="run_valid", metadata=metadata)

  def test_enqueue_write_with_none_step_id_raises_value_error(self) -> None:
    writer = self._create_writer()
    step_without_id = trajectory_testing.STEP_1_1.model_copy(
        update={"step_id": None}
    )

    with self.assertRaisesRegex(
        ValueError, r"Step must have a non-empty step_id"
    ):
      writer.enqueue_write(
          run_id="run_valid",
          metadata=trajectory_testing.METADATA_1,
          step=step_without_id,
      )

  def test_enqueue_write_with_step_persists_run_trajectory_and_step_rows(
      self,
  ) -> None:
    writer = self._create_writer()

    writer.enqueue_write(
        run_id="run_sync",
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.STEP_1_1,
    )
    writer.flush()

    runs = self._fetch_runs()
    self.assertLen(runs, 1)
    self.assertEqual(runs[0]["run_id"], "run_sync")

    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(
        trajectories[0]["trajectory_id"], trajectory_testing.TRAJECTORY_ID_1
    )
    self.assertEqual(trajectories[0]["status"], schema.Status.UNKNOWN)

    steps = self._fetch_steps()
    self.assertLen(steps, 1)
    self.assertEqual(steps[0]["step_id"], trajectory_testing.STEP_1_1.step_id)
    self.assertEqual(
        steps[0]["payload"]["message"], trajectory_testing.STEP_1_1.message
    )

  def test_enqueue_write_without_step_persists_trajectory_and_no_step_row(
      self,
  ) -> None:
    writer = self._create_writer()

    writer.enqueue_write(
        run_id="meta_only_run",
        metadata=trajectory_testing.METADATA_1,
        step=None,
    )
    writer.flush()

    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(
        trajectories[0]["trajectory_id"], trajectory_testing.TRAJECTORY_ID_1
    )
    self.assertEqual(trajectories[0]["status"], schema.Status.UNKNOWN)
    self.assertEmpty(self._fetch_steps())

  def test_enqueue_write_populates_run_row_columns(self) -> None:
    writer = self._create_writer()
    metadata = trajectory_testing.make_metadata(
        trajectory_id="traj_run_cols",
        agent=trajectory_lib.Agent(name="agent_named", version="1.0"),
    )

    writer.enqueue_write(run_id="run_cols", metadata=metadata)
    writer.flush()

    runs = self._fetch_runs()
    self.assertLen(runs, 1)
    self.assertEqual(runs[0]["agent_name"], "agent_named")
    self.assertEqual(runs[0]["status"], schema.Status.PENDING)
    self.assertEqual(runs[0]["config"], {})

  def test_enqueue_write_ignores_session_id_when_persisting_run_id(
      self,
  ) -> None:
    writer = self._create_writer()
    metadata = trajectory_testing.make_metadata(
        trajectory_id="traj_verbatim", session_id="ignored_session_run"
    )

    writer.enqueue_write(run_id="explicit_run", metadata=metadata)
    writer.flush()

    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(trajectories[0]["run_id"], "explicit_run")

  def test_enqueue_write_with_multiple_steps_persists_one_row_per_step(
      self,
  ) -> None:
    writer = self._create_writer()
    steps = [
        trajectory_testing.STEP_2_1,
        trajectory_testing.STEP_2_2,
        trajectory_testing.STEP_2_3,
        trajectory_testing.STEP_2_4,
        trajectory_testing.STEP_2_5,
    ]

    for step in steps:
      writer.enqueue_write(
          run_id="run_seq", metadata=trajectory_testing.METADATA_2, step=step
      )
    writer.flush()

    saved_steps = self._fetch_steps()
    self.assertLen(saved_steps, len(steps))
    for saved_step, step in zip(saved_steps, steps):
      self.assertEqual(saved_step["step_id"], step.step_id)
      self.assertEqual(saved_step["payload"]["message"], step.message)

  def test_enqueue_write_for_run_registered_elsewhere_preserves_stored_row(
      self,
  ) -> None:
    with self.engine.begin() as conn:
      conn.execute(
          schema.RUNS_TABLE.insert().values(
              run_id="shared_run",
              agent_name="registered_by_another_worker",
              status=schema.Status.RUNNING,
          )
      )
    writer = self._create_writer()
    metadata = trajectory_testing.make_metadata(
        trajectory_id="traj_shared",
        agent=trajectory_lib.Agent(name="late_worker", version="1.0"),
    )

    writer.enqueue_write(run_id="shared_run", metadata=metadata)
    writer.flush()

    runs = self._fetch_runs()
    self.assertLen(runs, 1)
    self.assertEqual(runs[0]["agent_name"], "registered_by_another_worker")
    self.assertEqual(runs[0]["status"], schema.Status.RUNNING)

  def test_enqueue_write_for_existing_trajectory_overwrites_metadata(
      self,
  ) -> None:
    writer = self._create_writer()
    original = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="traj_up",
        agent=trajectory_testing.METADATA_1.agent,
        status="RUNNING",
    )
    updated = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="traj_up",
        agent=trajectory_testing.METADATA_1.agent,
        status="SUCCEEDED",
    )

    writer.enqueue_write(run_id="conflict_run", metadata=original)
    writer.flush()
    writer.enqueue_write(run_id="conflict_run", metadata=updated)
    writer.flush()

    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(trajectories[0]["status"], "SUCCEEDED")

  def test_enqueue_write_for_existing_trajectory_preserves_created_at(
      self,
  ) -> None:
    writer = self._create_writer()
    metadata = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_created",
        agent=trajectory_testing.METADATA_1.agent,
        notes="first",
    )

    writer.enqueue_write(run_id="created_run", metadata=metadata)
    writer.flush()
    created_at = self._fetch_trajectories()[0]["created_at"]

    writer.enqueue_write(
        run_id="created_run",
        metadata=metadata.model_copy(update={"notes": "second"}),
    )
    writer.flush()

    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(trajectories[0]["created_at"], created_at)
    self.assertEqual(trajectories[0]["trajectory_metadata"]["notes"], "second")

  @parameterized.named_parameters(
      ("metadata_only", None),
      ("with_step", trajectory_testing.STEP_1_1),
  )
  def test_enqueue_write_without_stated_status_preserves_stored_status(
      self, step: trajectory_lib.Step | None
  ) -> None:
    writer = self._create_writer()
    writer.enqueue_write(
        run_id="preserve_run",
        metadata=trajectory_testing.CustomTrajectoryMetadata(
            trajectory_id="traj_preserve",
            agent=trajectory_testing.METADATA_1.agent,
            status="SUCCEEDED",
        ),
    )
    writer.flush()

    writer.enqueue_write(
        run_id="preserve_run",
        metadata=trajectory_lib.TrajectoryMetadata(
            trajectory_id="traj_preserve",
            agent=trajectory_testing.METADATA_1.agent,
            notes="new notes",
        ),
        step=step,
    )
    writer.flush()

    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(trajectories[0]["status"], "SUCCEEDED")
    self.assertEqual(
        trajectories[0]["trajectory_metadata"]["notes"], "new notes"
    )

  def test_enqueue_write_for_existing_step_replaces_stored_payload(
      self,
  ) -> None:
    writer = self._create_writer()
    metadata = trajectory_testing.make_metadata(trajectory_id="traj_revise")
    original = trajectory_lib.Step(
        step_id=0, source=trajectory_lib.Source.USER, message="original"
    )
    revised = trajectory_lib.Step(
        step_id=0, source=trajectory_lib.Source.USER, message="revised"
    )

    writer.enqueue_write(run_id="revise_run", metadata=metadata, step=original)
    writer.flush()
    writer.enqueue_write(run_id="revise_run", metadata=metadata, step=revised)
    writer.flush()

    steps = self._fetch_steps()
    self.assertLen(steps, 1)
    self.assertEqual(steps[0]["payload"]["message"], "revised")

  def test_enqueue_write_for_known_run_skips_repeat_run_insert(self) -> None:
    writer = self._create_writer()
    first = trajectory_testing.make_metadata(trajectory_id="traj_1")
    second = trajectory_testing.make_metadata(trajectory_id="traj_2")

    writer.enqueue_write(run_id="cached_run", metadata=first)
    writer.enqueue_write(run_id="cached_run", metadata=second)
    writer.flush()

    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    self.assertLen(self._fetch_runs(), 1)

  def test_enqueue_write_with_unchanged_metadata_skips_repeat_trajectory_upsert(
      self,
  ) -> None:
    writer = self._create_writer()
    running_metadata = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id=trajectory_testing.TRAJECTORY_ID_2,
        agent=trajectory_testing.METADATA_2.agent,
        status="RUNNING",
    )
    completed_metadata = running_metadata.model_copy(
        update={"status": "SUCCEEDED"}
    )

    writer.enqueue_write(
        run_id="run_cached_meta",
        metadata=running_metadata,
        step=trajectory_testing.STEP_2_1,
    )
    writer.enqueue_write(
        run_id="run_cached_meta",
        metadata=running_metadata,
        step=trajectory_testing.STEP_2_2,
    )
    writer.enqueue_write(
        run_id="run_cached_meta",
        metadata=completed_metadata,
        step=trajectory_testing.STEP_2_3,
    )
    writer.flush()

    # Step 1 inserts the trajectory, Step 2 skips it, and Step 3 updates it.
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 2)
    self.assertEqual(self._count_sql("INSERT INTO steps"), 3)
    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(trajectories[0]["status"], "SUCCEEDED")

  def test_enqueue_write_after_step_failure_retries_trajectory_upsert_on_next_step(
      self,
  ) -> None:
    writer = self._create_writer()
    original_upsert_step_rows = writer._upsert_step_rows
    call_count = 0

    def fail_on_first_step(*args: Any, **kwargs: Any) -> None:
      nonlocal call_count
      call_count += 1
      if call_count == 1:
        raise sa.exc.OperationalError("simulated deadlock", None, Exception())
      original_upsert_step_rows(*args, **kwargs)

    with mock.patch.object(
        writer, "_upsert_step_rows", side_effect=fail_on_first_step
    ):
      writer.enqueue_write(
          run_id="run_rollback",
          metadata=trajectory_testing.METADATA_2,
          step=trajectory_testing.STEP_2_1,
      )
      writer.enqueue_write(
          run_id="run_rollback",
          metadata=trajectory_testing.METADATA_2,
          step=trajectory_testing.STEP_2_2,
      )
      writer.flush()

    self.assertEqual(self._count_sql("INSERT INTO runs"), 2)
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 2)
    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(
        trajectories[0]["trajectory_id"], trajectory_testing.TRAJECTORY_ID_2
    )
    steps = self._fetch_steps()
    self.assertLen(steps, 1)
    self.assertEqual(steps[0]["step_id"], trajectory_testing.STEP_2_2.step_id)

  def test_enqueue_write_evicts_least_recently_used_chunk_and_retains_run_id(
      self,
  ) -> None:
    writer = self._create_writer(max_cached_trajectories=4)
    meta_1 = trajectory_testing.make_metadata(trajectory_id="traj_lru_1")
    meta_2 = trajectory_testing.make_metadata(trajectory_id="traj_lru_2")
    meta_3 = trajectory_testing.make_metadata(trajectory_id="traj_lru_3")
    meta_4 = trajectory_testing.make_metadata(trajectory_id="traj_lru_4")
    meta_5 = trajectory_testing.make_metadata(trajectory_id="traj_lru_5")

    writer.enqueue_write(run_id="run_lru", metadata=meta_1)
    writer.enqueue_write(run_id="run_lru", metadata=meta_2)
    writer.enqueue_write(run_id="run_lru", metadata=meta_3)
    writer.enqueue_write(run_id="run_lru", metadata=meta_4)
    # Touch traj_lru_1 and traj_lru_2 so traj_lru_3 and traj_lru_4 become the
    # oldest 50% LRU chunk.
    writer.enqueue_write(run_id="run_lru", metadata=meta_1)
    writer.enqueue_write(run_id="run_lru", metadata=meta_2)
    # Writing a 5th trajectory triggers 50% chunk eviction (traj_lru_3 and
    # traj_lru_4 are evicted; traj_lru_1, traj_lru_2, and traj_lru_5 remain).
    writer.enqueue_write(run_id="run_lru", metadata=meta_5)
    # Touch retained traj_lru_1 (cache hit -> no new SQL upsert) and evicted
    # traj_lru_3 (cache miss -> 1 new SQL upsert).
    writer.enqueue_write(run_id="run_lru", metadata=meta_1)
    writer.enqueue_write(run_id="run_lru", metadata=meta_3)
    writer.flush()

    self.assertEqual(
        list(writer._trajectories_by_run["run_lru"].keys()),
        ["traj_lru_2", "traj_lru_5", "traj_lru_1", "traj_lru_3"],
    )
    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    # 5 initial trajectory inserts + 1 re-upsert for evicted traj_lru_3 = 6.
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 6)

  def test_enqueue_write_with_disabled_client_cache_preserves_updated_at_when_unchanged(
      self,
  ) -> None:
    writer = self._create_writer(max_cached_trajectories=0)
    metadata = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="traj_sql_where",
        agent=trajectory_testing.METADATA_1.agent,
        status="RUNNING",
    )

    writer.enqueue_write(
        run_id="run_sql_where",
        metadata=metadata,
        step=trajectory_testing.STEP_1_1,
    )
    writer.flush()
    initial_updated_at = self._fetch_trajectories()[0]["updated_at"]

    writer.enqueue_write(
        run_id="run_sql_where",
        metadata=metadata,
        step=trajectory_testing.STEP_2_2,
    )
    writer.flush()

    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 2)
    trajectories = self._fetch_trajectories()
    self.assertLen(trajectories, 1)
    self.assertEqual(trajectories[0]["updated_at"], initial_updated_at)
    self.assertLen(self._fetch_steps(), 2)

  def test_enqueue_metrics_write_persists_payload_and_caches_run(self) -> None:
    writer = self._create_writer()
    writer.enqueue_metrics_write(
        run_id="run_m",
        trajectory_id="  traj_padded  ",
        metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 42.0}),
    )
    # Subsequent write in the same run skips re-inserting runs row.
    writer.enqueue_metrics_write(
        run_id="run_m",
        trajectory_id="traj_2",
        metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 10.0}),
    )
    writer.flush()

    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    metrics_rows = self._fetch_metrics()
    self.assertLen(metrics_rows, 2)
    self.assertEqual(metrics_rows[0]["trajectory_id"], "  traj_padded  ")
    self.assertEqual(metrics_rows[0]["payload"], {"extra": {"score": 42.0}})
    self.assertEqual(self._fetch_runs()[0]["agent_name"], "")

  def test_enqueue_metrics_write_shallow_merges_dotted_keys_and_none(
      self,
  ) -> None:
    writer = self._create_writer()
    for extra in (
        {"a": 1, "env.reward": 0.5, "nested": {"x": 1}},
        {"env.reward": 1.0, "nested": {"y": 2}, "a": None},
    ):
      writer.enqueue_metrics_write(
          run_id="run_merge",
          trajectory_id="traj_merge",
          metrics=trajectory_lib.TrajectoryMetrics(extra=extra),
      )
    writer.flush()
    merged_updated_at = self._fetch_metrics()[0]["updated_at"]

    # Unchanged merged payloads and extra=None skip no-op updates.
    for extra in (
        {"env.reward": 1.0, "nested": {"y": 2}, "a": None},
        {},
        None,
    ):
      writer.enqueue_metrics_write(
          run_id="run_merge",
          trajectory_id="traj_merge",
          metrics=trajectory_lib.TrajectoryMetrics(extra=extra),
      )
    writer.enqueue_metrics_write(
        run_id="run_merge",
        trajectory_id="traj_none_only",
        metrics=trajectory_lib.TrajectoryMetrics(extra=None),
    )
    writer.flush()

    self.assertEqual(self._count_sql("SELECT trajectory_metrics.payload"), 3)
    self.assertEqual(self._count_sql("UPDATE trajectory_metrics"), 1)
    metrics_by_id = {row["trajectory_id"]: row for row in self._fetch_metrics()}
    self.assertEqual(
        metrics_by_id["traj_merge"]["payload"],
        {"extra": {"a": None, "env.reward": 1.0, "nested": {"y": 2}}},
    )
    self.assertEqual(
        metrics_by_id["traj_merge"]["updated_at"], merged_updated_at
    )
    self.assertEqual(
        metrics_by_id["traj_none_only"]["payload"], {"extra": None}
    )

  def test_enqueue_metrics_write_followed_by_step_updates_agent_name(
      self,
  ) -> None:
    writer = self._create_writer()
    writer.enqueue_metrics_write(
        run_id="run_m",
        trajectory_id="traj_m",
        metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 10.0}),
    )
    writer.enqueue_write(
        run_id="run_m",
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.STEP_1_1,
    )
    writer.flush()

    self.assertEqual(
        self._fetch_runs()[0]["agent_name"],
        trajectory_testing.METADATA_1.agent.name,
    )

  def test_enqueue_write_with_empty_agent_name_backfills_on_later_metadata(
      self,
  ) -> None:
    writer = self._create_writer()
    empty_agent_meta = trajectory_testing.make_metadata(
        trajectory_id="traj_1",
        agent=trajectory_lib.Agent(name="", version="1.0"),
    )
    named_agent_meta = trajectory_testing.make_metadata(
        trajectory_id="traj_1",
        agent=trajectory_lib.Agent(name="backfilled_agent", version="1.0"),
    )
    writer.enqueue_write(run_id="run_empty_agent", metadata=empty_agent_meta)
    writer.enqueue_write(run_id="run_empty_agent", metadata=named_agent_meta)
    writer.enqueue_write(
        run_id="run_empty_agent",
        metadata=named_agent_meta.model_copy(update={"notes": "later"}),
    )
    writer.flush()

    self.assertEqual(self._count_sql("INSERT INTO runs"), 2)
    self.assertEqual(self._fetch_runs()[0]["agent_name"], "backfilled_agent")

  @parameterized.named_parameters(
      (
          "empty_run_id",
          "",
          "t1",
          ValueError,
          r"run_id must be a non-empty string",
      ),
      (
          "whitespace_run_id",
          "  ",
          "t1",
          ValueError,
          r"run_id must be a non-empty string",
      ),
      (
          "empty_traj_id",
          "r1",
          "",
          ValueError,
          r"trajectory_id must be a non-empty string",
      ),
      (
          "whitespace_traj_id",
          "r1",
          "  ",
          ValueError,
          r"trajectory_id must be a non-empty string",
      ),
      (
          "invalid_metrics_type",
          "r1",
          "t1",
          TypeError,
          r"Expected TrajectoryMetrics",
      ),
  )
  def test_enqueue_metrics_write_invalid_args_raise(
      self, run_id: str, traj_id: str, exc_type: type[Exception], regex: str
  ) -> None:
    writer = self._create_writer()
    metrics: Any = (
        trajectory_lib.TrajectoryMetrics()
        if exc_type is ValueError
        else {"bad": "type"}
    )
    with self.assertRaisesRegex(exc_type, regex):
      writer.enqueue_metrics_write(
          run_id=run_id, trajectory_id=traj_id, metrics=metrics
      )

  @parameterized.named_parameters(
      (
          "operational_error",
          sa.exc.OperationalError("database is locked", None, Exception()),
          True,
      ),
      (
          "pool_timeout_error",
          sa.exc.TimeoutError("QueuePool limit overflow"),
          True,
      ),
      (
          "disconnection_error",
          sa.exc.DisconnectionError("connection closed"),
          True,
      ),
      (
          "interface_error_connection_invalidated",
          sa.exc.InterfaceError(
              "connection already closed",
              None,
              Exception(),
              connection_invalidated=True,
          ),
          True,
      ),
      (
          "interface_error_not_invalidated",
          sa.exc.InterfaceError(
              "bad bind parameter",
              None,
              Exception(),
              connection_invalidated=False,
          ),
          False,
      ),
      ("timeout_error", TimeoutError("socket timed out"), True),
      (
          "integrity_error",
          sa.exc.IntegrityError("duplicate key", None, Exception()),
          False,
      ),
      (
          "data_error",
          sa.exc.DataError("invalid data", None, Exception()),
          False,
      ),
      (
          "programming_error",
          sa.exc.ProgrammingError("syntax error", None, Exception()),
          False,
      ),
      (
          "statement_error",
          sa.exc.StatementError("bad bind", None, None, ValueError("bad")),
          False,
      ),
      ("value_error", ValueError("invalid payload"), False),
  )
  def test_is_retryable_error_with_exception_returns_expected_decision(
      self, error: Exception, expected: bool
  ) -> None:
    writer = self._create_writer()

    self.assertEqual(writer._is_retryable_error(error), expected)

  def test_enqueue_write_after_operational_error_batches_multi_row_upserts(
      self,
  ) -> None:
    writer = self._create_writer(
        error_by_step_id={
            0: sa.exc.OperationalError("simulated deadlock", None, Exception())
        },
    )
    meta_1 = trajectory_testing.make_metadata(trajectory_id="traj_batch_1")
    meta_2 = trajectory_testing.make_metadata(trajectory_id="traj_batch_2")
    initial_step = trajectory_lib.Step(
        step_id=0, source=trajectory_lib.Source.AGENT, message="step 0"
    )
    with self.assertLogs(level=logging.ERROR):
      writer.enqueue_write(
          run_id="run_batch", metadata=meta_1, step=initial_step
      )
      writer.flush()
    self.assertAlmostEqual(writer.batch_wait_s, 0.05)
    self._reset_sql_tracking()

    with writer.hold_batch():
      writer.enqueue_write(
          run_id="run_batch", metadata=meta_1, step=trajectory_testing.STEP_2_1
      )
      writer.enqueue_write(
          run_id="run_batch", metadata=meta_1, step=trajectory_testing.STEP_2_2
      )
      writer.enqueue_write(
          run_id="run_batch", metadata=meta_1, step=trajectory_testing.STEP_2_3
      )
      writer.enqueue_write(
          run_id="run_batch", metadata=meta_2, step=trajectory_testing.STEP_2_4
      )
      writer.enqueue_write(
          run_id="run_batch", metadata=meta_2, step=trajectory_testing.STEP_2_5
      )
    writer.flush()

    self.assertEqual(self.transaction_begins, 1)
    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 1)
    self.assertEqual(self._count_sql("INSERT INTO steps"), 1)
    self.assertLen(self._fetch_runs(), 1)
    self.assertLen(self._fetch_trajectories(), 2)
    self.assertLen(self._fetch_steps(), 5)
    self.assertAlmostEqual(writer.batch_wait_s, 0.04)

  def test_enqueue_write_in_batch_mode_with_multiple_updates_collapses_to_latest_metadata(
      self,
  ) -> None:
    writer = self._create_writer(batch_mode=True)
    meta_v1 = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_collapse",
        agent=trajectory_testing.METADATA_1.agent,
        notes="v1 notes",
    )
    meta_v2 = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_collapse",
        agent=trajectory_testing.METADATA_1.agent,
        notes="v2 final notes",
    )

    with writer.hold_batch():
      writer.enqueue_write(
          run_id="run_collapse",
          metadata=meta_v1,
          step=trajectory_testing.STEP_2_1,
      )
      writer.enqueue_write(
          run_id="run_collapse",
          metadata=meta_v2,
          step=trajectory_testing.STEP_2_2,
      )
    writer.flush()

    self.assertEqual(self.transaction_begins, 1)
    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 1)
    self.assertEqual(self._count_sql("INSERT INTO steps"), 1)
    traj_by_id = self._fetch_trajectories_by_id()
    self.assertEqual(
        traj_by_id["traj_collapse"]["trajectory_metadata"]["notes"],
        "v2 final notes",
    )
    self.assertLen(self._fetch_steps(), 2)

  @parameterized.named_parameters(
      (
          "preserves_db_status_when_batch_omits_status",
          trajectory_testing.CustomTrajectoryMetadata(
              trajectory_id="traj_status",
              agent=trajectory_testing.METADATA_1.agent,
              status="SUCCEEDED",
          ),
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="traj_status",
              agent=trajectory_testing.METADATA_1.agent,
              notes="v1 without status",
          ),
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="traj_status",
              agent=trajectory_testing.METADATA_1.agent,
              notes="v2 without status",
          ),
          "SUCCEEDED",
          "v2 without status",
      ),
      (
          "overrides_earlier_batch_status_with_latest_stated_status",
          None,
          trajectory_testing.CustomTrajectoryMetadata(
              trajectory_id="traj_status",
              agent=trajectory_testing.METADATA_1.agent,
              status="RUNNING",
              notes="v1 running",
          ),
          trajectory_testing.CustomTrajectoryMetadata(
              trajectory_id="traj_status",
              agent=trajectory_testing.METADATA_1.agent,
              status="FAILED",
              notes="v2 failed",
          ),
          "FAILED",
          "v2 failed",
      ),
      (
          "preserves_earlier_batch_status_when_trailing_task_omits_status",
          None,
          trajectory_testing.CustomTrajectoryMetadata(
              trajectory_id="traj_status",
              agent=trajectory_testing.METADATA_1.agent,
              status="RUNNING",
              notes="v1 running",
          ),
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="traj_status",
              agent=trajectory_testing.METADATA_1.agent,
              notes="v2 without status",
          ),
          "RUNNING",
          "v2 without status",
      ),
  )
  def test_enqueue_write_in_batch_mode_with_status_transitions_resolves_expected_status(
      self,
      seeded_meta: trajectory_lib.TrajectoryMetadata | None,
      first_batch_meta: trajectory_lib.TrajectoryMetadata,
      second_batch_meta: trajectory_lib.TrajectoryMetadata,
      expected_status: str,
      expected_notes: str,
  ) -> None:
    writer = self._create_writer()
    if seeded_meta is not None:
      writer.enqueue_write(run_id="run_status", metadata=seeded_meta)
      writer.flush()
    writer._increase_batch_wait()
    self._reset_sql_tracking()

    with writer.hold_batch():
      writer.enqueue_write(
          run_id="run_status",
          metadata=first_batch_meta,
          step=trajectory_testing.STEP_2_1,
      )
      writer.enqueue_write(
          run_id="run_status",
          metadata=second_batch_meta,
          step=trajectory_testing.STEP_2_2,
      )
    writer.flush()

    self.assertEqual(self.transaction_begins, 1)
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 1)
    traj_by_id = self._fetch_trajectories_by_id()
    self.assertEqual(traj_by_id["traj_status"]["status"], expected_status)
    self.assertEqual(
        traj_by_id["traj_status"]["trajectory_metadata"]["notes"],
        expected_notes,
    )

  def test_enqueue_write_in_batch_mode_with_interleaved_trajectories_deduplicates_per_key(
      self,
  ) -> None:
    writer = self._create_writer(batch_mode=True)
    meta_a_v1 = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_a",
        agent=trajectory_testing.METADATA_1.agent,
        notes="a_v1",
    )
    meta_b_v1 = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_b",
        agent=trajectory_testing.METADATA_1.agent,
        notes="b_v1",
    )
    meta_a_v2 = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_a",
        agent=trajectory_testing.METADATA_1.agent,
        notes="a_v2",
    )

    with writer.hold_batch():
      writer.enqueue_write(
          run_id="run_interleaved",
          metadata=meta_a_v1,
          step=trajectory_testing.STEP_2_1,
      )
      writer.enqueue_write(
          run_id="run_interleaved",
          metadata=meta_b_v1,
          step=trajectory_testing.STEP_2_1,
      )
      writer.enqueue_write(
          run_id="run_interleaved",
          metadata=meta_a_v2,
          step=trajectory_testing.STEP_2_2,
      )
    writer.flush()

    self.assertEqual(self.transaction_begins, 1)
    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    self.assertEqual(self._count_sql("INSERT INTO trajectories"), 1)
    self.assertEqual(self._count_sql("INSERT INTO steps"), 1)
    traj_by_id = self._fetch_trajectories_by_id()
    self.assertEqual(list(traj_by_id.keys()), ["traj_a", "traj_b"])
    self.assertEqual(
        traj_by_id["traj_a"]["trajectory_metadata"]["notes"], "a_v2"
    )
    self.assertEqual(
        traj_by_id["traj_b"]["trajectory_metadata"]["notes"], "b_v1"
    )
    self.assertLen(self._fetch_steps(), 3)

  def test_enqueue_write_and_metrics_on_postgresql_in_batch_mode_compiles_multi_row_upserts(
      self,
  ) -> None:
    mock_engine = mock.MagicMock()
    mock_engine.dialect.name = db_engine.Dialect.POSTGRESQL
    mock_conn = mock.create_autospec(
        sa.Connection, instance=True, spec_set=True
    )
    mock_engine.begin.return_value.__enter__.return_value = mock_conn
    writer = _TestAsyncSqlWriter(engine=mock_engine, batch_mode=True)
    self.addCleanup(writer.close)

    with writer.hold_batch():
      writer.enqueue_write(
          run_id="r1",
          metadata=trajectory_testing.METADATA_1,
          step=trajectory_testing.STEP_2_1,
      )
      writer.enqueue_write(
          run_id="r1",
          metadata=trajectory_testing.METADATA_2,
          step=trajectory_testing.STEP_2_2,
      )
      writer.enqueue_metrics_write(
          run_id="r1",
          trajectory_id="t1",
          metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 1.0}),
      )
      writer.enqueue_metrics_write(
          run_id="r2",
          trajectory_id="t2",
          metrics=trajectory_lib.TrajectoryMetrics(extra=None),
      )
    writer.flush()

    pg_dialect = postgresql.dialect()
    (
        run_call,
        traj_call,
        step_call,
        metrics_null_call,
        metrics_merge_call,
    ) = mock_conn.execute.call_args_list
    run_sql = str(run_call.args[0].compile(dialect=pg_dialect))
    traj_sql = str(traj_call.args[0].compile(dialect=pg_dialect))
    step_sql = str(step_call.args[0].compile(dialect=pg_dialect))
    metrics_null_sql = str(
        metrics_null_call.args[0].compile(dialect=pg_dialect)
    )
    metrics_merge_sql = str(
        metrics_merge_call.args[0].compile(dialect=pg_dialect)
    )
    self.assertIn("INSERT INTO runs", run_sql)
    self.assertIn("ON CONFLICT (run_id) DO UPDATE SET", run_sql)
    self.assertIn("WHERE runs.agent_name =", run_sql)
    self.assertIn("INSERT INTO trajectories", traj_sql)
    self.assertIn("ON CONFLICT (run_id, trajectory_id) DO UPDATE SET", traj_sql)
    self.assertIn("IS DISTINCT FROM", traj_sql)
    self.assertIn("INSERT INTO steps", step_sql)
    self.assertIn(
        "ON CONFLICT (run_id, trajectory_id, step_id) DO UPDATE SET",
        step_sql,
    )
    self.assertIn("INSERT INTO trajectory_metrics", metrics_null_sql)
    self.assertIn(
        "ON CONFLICT (run_id, trajectory_id) DO NOTHING", metrics_null_sql
    )
    self.assertIn("INSERT INTO trajectory_metrics", metrics_merge_sql)
    self.assertIn(
        "ON CONFLICT (run_id, trajectory_id) DO UPDATE SET", metrics_merge_sql
    )
    self.assertIn("jsonb_set", metrics_merge_sql)
    self.assertIn("IS DISTINCT FROM", metrics_merge_sql)

  def test_enqueue_metrics_write_in_batch_mode_with_multiple_updates_merges_extra_fields(
      self,
  ) -> None:
    writer = self._create_writer()
    writer.enqueue_metrics_write(
        run_id="run_batch_m",
        trajectory_id="traj_existing",
        metrics=trajectory_lib.TrajectoryMetrics(
            extra={"seed": 1, "score": 0.1}
        ),
    )
    writer.enqueue_metrics_write(
        run_id="run_batch_m",
        trajectory_id="traj_keep",
        metrics=trajectory_lib.TrajectoryMetrics(extra={"preserved": True}),
    )
    writer.flush()
    keep_updated_at = self._fetch_metrics_by_id()["traj_keep"]["updated_at"]
    writer._increase_batch_wait()
    self._reset_sql_tracking()

    with writer.hold_batch():
      writer.enqueue_metrics_write(
          run_id="run_batch_m",
          trajectory_id="traj_existing",
          metrics=trajectory_lib.TrajectoryMetrics(
              extra={"score": 0.5, "dot.key": "v1"}
          ),
      )
      writer.enqueue_metrics_write(
          run_id="run_batch_m",
          trajectory_id="traj_existing",
          metrics=trajectory_lib.TrajectoryMetrics(
              extra={"dot.key": "v2", "cleared": None}
          ),
      )
      writer.enqueue_metrics_write(
          run_id="run_batch_m",
          trajectory_id="traj_keep",
          metrics=trajectory_lib.TrajectoryMetrics(extra=None),
      )
      writer.enqueue_metrics_write(
          run_id="run_batch_m",
          trajectory_id="traj_new",
          metrics=trajectory_lib.TrajectoryMetrics(extra={"fresh": 10}),
      )
    writer.flush()

    self.assertEqual(self.transaction_begins, 1)
    self.assertEqual(self._count_sql("INSERT INTO runs"), 0)
    metrics_by_id = self._fetch_metrics_by_id()
    self.assertEqual(
        metrics_by_id["traj_existing"]["payload"],
        {
            "extra": {
                "seed": 1,
                "score": 0.5,
                "dot.key": "v2",
                "cleared": None,
            }
        },
    )
    self.assertEqual(
        metrics_by_id["traj_keep"]["payload"], {"extra": {"preserved": True}}
    )
    self.assertEqual(metrics_by_id["traj_keep"]["updated_at"], keep_updated_at)
    self.assertEqual(
        metrics_by_id["traj_new"]["payload"], {"extra": {"fresh": 10}}
    )

  def test_enqueue_metrics_write_in_batch_mode_with_new_run_inserts_empty_agent_name_once(
      self,
  ) -> None:
    writer = self._create_writer()
    writer.enqueue_write(
        run_id="run_cached", metadata=trajectory_testing.METADATA_1
    )
    writer.flush()
    writer._increase_batch_wait()
    self._reset_sql_tracking()

    with writer.hold_batch():
      writer.enqueue_metrics_write(
          run_id="run_cached",
          trajectory_id="traj_cached",
          metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 1.0}),
      )
      writer.enqueue_metrics_write(
          run_id="run_metrics_only",
          trajectory_id="traj_1",
          metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 2.0}),
      )
      writer.enqueue_metrics_write(
          run_id="run_metrics_only",
          trajectory_id="traj_2",
          metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 3.0}),
      )
    writer.flush()

    self.assertEqual(self.transaction_begins, 1)
    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    runs_by_id = self._fetch_runs_by_id()
    self.assertEqual(runs_by_id["run_metrics_only"]["agent_name"], "")
    self.assertLen(self._fetch_metrics(), 3)

  def test_enqueue_write_in_batch_mode_with_empty_run_agent_backfills_first_named_agent(
      self,
  ) -> None:
    with self.engine.begin() as conn:
      conn.execute(
          schema.RUNS_TABLE.insert().values(
              run_id="run_external",
              agent_name="external_owner",
              status=schema.Status.RUNNING,
          )
      )
    writer = self._create_writer()
    writer.enqueue_metrics_write(
        run_id="run_backfill",
        trajectory_id="traj_1",
        metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 1.0}),
    )
    writer.flush()
    writer._increase_batch_wait()
    self._reset_sql_tracking()
    empty_agent_meta = trajectory_testing.make_metadata(
        trajectory_id="traj_1",
        agent=trajectory_lib.Agent(name="", version="1.0"),
    )
    named_agent_meta = trajectory_testing.make_metadata(
        trajectory_id="traj_2",
        agent=trajectory_lib.Agent(
            name="batch_backfilled_agent", version="1.0"
        ),
    )
    trailing_empty_agent_meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_2",
        agent=trajectory_lib.Agent(name="", version="1.0"),
        notes="later statusless update with empty agent",
    )
    external_meta = trajectory_testing.make_metadata(
        trajectory_id="traj_ext",
        agent=trajectory_lib.Agent(name="late_worker", version="1.0"),
    )

    with writer.hold_batch():
      writer.enqueue_write(run_id="run_backfill", metadata=empty_agent_meta)
      writer.enqueue_write(run_id="run_backfill", metadata=named_agent_meta)
      writer.enqueue_write(
          run_id="run_backfill", metadata=trailing_empty_agent_meta
      )
      writer.enqueue_write(run_id="run_external", metadata=external_meta)
    writer.flush()

    self.assertEqual(self.transaction_begins, 1)
    self.assertEqual(self._count_sql("INSERT INTO runs"), 1)
    runs_by_id = self._fetch_runs_by_id()
    self.assertEqual(
        runs_by_id["run_backfill"]["agent_name"], "batch_backfilled_agent"
    )
    self.assertEqual(runs_by_id["run_external"]["agent_name"], "external_owner")

  def test_enqueue_write_in_batch_mode_with_duplicate_step_id_persists_latest_step(
      self,
  ) -> None:
    writer = self._create_writer(batch_mode=True)
    meta = trajectory_testing.make_metadata(trajectory_id="traj_dup_step")
    step_v1 = trajectory_lib.Step(
        step_id=1, source=trajectory_lib.Source.AGENT, message="v1"
    )
    step_v2 = trajectory_lib.Step(
        step_id=1, source=trajectory_lib.Source.AGENT, message="v2"
    )

    with writer.hold_batch():
      writer.enqueue_write(run_id="run_dup", metadata=meta, step=step_v1)
      writer.enqueue_write(run_id="run_dup", metadata=meta, step=step_v2)
    writer.flush()

    self.assertEqual(self._count_sql("INSERT INTO steps"), 1)
    (persisted_step,) = self._fetch_steps()
    self.assertEqual(persisted_step["payload"]["message"], "v2")

  def test_enqueue_write_in_batch_mode_with_cached_metadata_skips_transaction(
      self,
  ) -> None:
    writer = self._create_writer()
    meta = trajectory_testing.make_metadata(trajectory_id="traj_cached")
    writer.enqueue_write(run_id="run_cached", metadata=meta)
    writer.flush()
    writer._increase_batch_wait()
    self._reset_sql_tracking()

    with writer.hold_batch():
      writer.enqueue_write(run_id="run_cached", metadata=meta)
      writer.enqueue_write(run_id="run_cached", metadata=meta)
    writer.flush()

    self.assertEmpty(self.executed_sql)
    self.assertEqual(self.transaction_begins, 0)

  def test_enqueue_write_in_batch_mode_with_missing_run_id_replays_and_persists_valid_tasks(
      self,
  ) -> None:
    writer = self._create_writer(batch_mode=True)
    missing_run_task = async_writer.WriteTask(
        run_id=None,
        metadata=trajectory_testing.METADATA_1,
        step=trajectory_testing.STEP_1_1,
    )

    with self.assertLogs(level=logging.WARNING) as captured_logs:
      with writer.hold_batch():
        writer._enqueue(missing_run_task)
        writer.enqueue_write(
            run_id="run_valid_batch",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_1,
        )
      writer.flush()

    self.assertIn("WriteTask requires run_id", "\n".join(captured_logs.output))
    (only_run,) = self._fetch_runs()
    self.assertEqual(only_run["run_id"], "run_valid_batch")
    self.assertLen(self._fetch_steps(), 1)

  def test_enqueue_write_in_batch_mode_on_bulk_operational_error_rolls_back_and_hands_off(
      self,
  ) -> None:
    writer = self._create_writer(
        bulk_transaction_error=sa.exc.OperationalError(
            "bulk deadlock", None, Exception()
        ),
        batch_mode=True,
    )
    self.assertAlmostEqual(writer.batch_wait_s, 0.05)

    with (
        mock.patch.object(
            writer, "_on_batch_failed", wraps=writer._on_batch_failed
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR) as captured_logs,
    ):
      with writer.hold_batch():
        writer.enqueue_write(
            run_id="run_contention",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_1,
        )
        writer.enqueue_write(
            run_id="run_contention",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_2,
        )
      writer.flush()

    self.assertIn(
        "failed to process a write batch", "\n".join(captured_logs.output)
    )
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertEqual(
        [t.step.step_id for t in failed_tasks if t.step is not None], [1, 2]
    )
    self.assertIsInstance(failed_exc, sa.exc.OperationalError)
    self.assertEqual(self.transaction_begins, 1)
    self.assertEmpty(self._fetch_runs())
    self.assertEmpty(self._fetch_trajectories())
    self.assertEmpty(self._fetch_steps())
    self.assertAlmostEqual(writer.batch_wait_s, 0.10)

  @parameterized.named_parameters(
      (
          "permanent_replay_error_decays_wait",
          sa.exc.IntegrityError("bulk integrity failure", None, Exception()),
          sa.exc.IntegrityError("poisoned step 2", None, Exception()),
      ),
      (
          "non_sqlalchemy_permanent_bulk_error_replays_per_task",
          TypeError("simulated bulk serialization error"),
          ValueError("poisoned step 2 value"),
      ),
  )
  def test_enqueue_write_in_batch_mode_on_permanent_bulk_error_replays_per_task(
      self,
      bulk_error: Exception,
      step_2_error: Exception,
  ) -> None:
    writer = self._create_writer(
        bulk_transaction_error=bulk_error,
        error_by_step_id={2: step_2_error},
        batch_mode=True,
    )
    self.assertAlmostEqual(writer.batch_wait_s, 0.05)

    with (
        mock.patch.object(
            writer, "_on_batch_failed", wraps=writer._on_batch_failed
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.WARNING) as captured_logs,
    ):
      with writer.hold_batch():
        writer.enqueue_write(
            run_id="run_fallback",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_1,
        )
        writer.enqueue_write(
            run_id="run_fallback",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_2,
        )
        writer.enqueue_write(
            run_id="run_fallback",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_3,
        )
      writer.flush()

    self.assertIn(
        "falling back to per-task replay", "\n".join(captured_logs.output)
    )
    (replay_exc,) = self._find_error_exceptions(captured_logs.records)
    self.assertIsNone(replay_exc.__context__)
    mock_on_batch_failed.assert_not_called()
    self.assertEqual(
        tuple(step["step_id"] for step in self._fetch_steps()),
        (1, 3),
    )
    self.assertAlmostEqual(writer.batch_wait_s, 0.04)

  def test_enqueue_write_in_batch_mode_when_replay_hits_operational_error_hands_off_tail(
      self,
  ) -> None:
    writer = self._create_writer(
        bulk_transaction_error=sa.exc.IntegrityError(
            "bulk integrity failure", None, Exception()
        ),
        error_by_step_id={
            2: sa.exc.OperationalError("step 2 lock timeout", None, Exception())
        },
        batch_mode=True,
    )
    self.assertAlmostEqual(writer.batch_wait_s, 0.05)

    with (
        mock.patch.object(
            writer, "_on_batch_failed", wraps=writer._on_batch_failed
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.WARNING) as captured_logs,
    ):
      with writer.hold_batch():
        writer.enqueue_write(
            run_id="run_fallback",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_1,
        )
        writer.enqueue_write(
            run_id="run_fallback",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_2,
        )
        writer.enqueue_write(
            run_id="run_fallback",
            metadata=trajectory_testing.METADATA_2,
            step=trajectory_testing.STEP_2_3,
        )
      writer.flush()

    self.assertIn(
        "falling back to per-task replay", "\n".join(captured_logs.output)
    )
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertEqual(
        tuple(t.step.step_id for t in failed_tasks if t.step is not None),
        (2, 3),
    )
    self.assertIsInstance(failed_exc, sa.exc.OperationalError)
    self.assertEqual(
        tuple(step["step_id"] for step in self._fetch_steps()),
        (1,),
    )
    self.assertAlmostEqual(writer.batch_wait_s, 0.10)

  def test_enqueue_write_with_nul_bytes_strips_nul_and_preserves_backslashes(
      self,
  ) -> None:
    writer = self._create_writer()
    metadata = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_nul",
        agent=trajectory_testing.METADATA_1.agent,
        notes="meta\x00clean and " + r"literal\u0000text",
    )
    step = trajectory_lib.Step(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="stdout\x00clean and " + r"literal\u0000text",
    )

    writer.enqueue_write(run_id="run_nul", metadata=metadata, step=step)
    writer.flush()

    (saved_traj,) = self._fetch_trajectories()
    self.assertEqual(
        saved_traj["trajectory_metadata"]["notes"],
        "metaclean and " + r"literal\u0000text",
    )
    (saved_step,) = self._fetch_steps()
    self.assertEqual(
        saved_step["payload"]["message"],
        "stdoutclean and " + r"literal\u0000text",
    )


class SqlTrajectoryStoreTest(trajectory_testing.TrajectoryTestCase):
  """Unit tests for SqlTrajectoryStore initialization and lifecycle behavior."""

  def setUp(self) -> None:
    super().setUp()
    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    self.db_url = f"sqlite:///{db_path}"

  def _create_store(
      self,
      run_id: str = "default_run",
  ) -> sql_store.SqlTrajectoryStore:
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=self.db_url,
        run_id=run_id,
    )
    self.addCleanup(store_inst.close)
    return store_inst

  def _create_postgres_mock_engine(
      self,
  ) -> tuple[mock.MagicMock, mock.MagicMock, mock.MagicMock]:
    """Returns a mock Postgres engine and its read and write connections."""
    mock_engine = mock.MagicMock()
    mock_engine.dialect.name = db_engine.Dialect.POSTGRESQL
    mock_read_conn = mock.MagicMock()
    mock_write_conn = mock.MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_read_conn
    mock_engine.begin.return_value.__enter__.return_value = mock_write_conn
    return mock_engine, mock_read_conn, mock_write_conn

  def _patch_create_engine(self, engine: Any) -> mock.MagicMock:
    """Patches the engine factory so the store is built on `engine`."""
    patcher = mock.patch.object(
        db_engine,
        "create_trajectory_engine",
        autospec=True,
        return_value=engine,
    )
    mock_create_engine = patcher.start()
    self.addCleanup(patcher.stop)
    return mock_create_engine

  def test_init_with_custom_batch_config_exposes_batching_property(
      self,
  ) -> None:
    custom_batch = async_writer.BatchConfig(max_items=16, max_wait_s=0.5)
    store_inst = sql_store.SqlTrajectoryStore(
        run_id="run_batch_cfg",
        db_url=self.db_url,
        batching=custom_batch,
    )
    self.addCleanup(store_inst.close)

    self.assertEqual(store_inst.batching, custom_batch)

  @parameterized.named_parameters(
      ("none", None),
      ("empty", ""),
      ("whitespace", "   "),
  )
  def test_init_with_missing_or_blank_run_id_raises_value_error(
      self, invalid_run_id: Any
  ) -> None:
    with self.assertRaisesRegex(
        ValueError, r"run_id must be a non-empty string"
    ):
      sql_store.SqlTrajectoryStore(
          db_url=self.db_url,
          run_id=invalid_run_id,
      )

  @parameterized.named_parameters(
      ("none", None),
      ("empty", ""),
      ("whitespace", "   "),
  )
  def test_init_with_missing_or_blank_db_url_raises_value_error(
      self, invalid_db_url: Any
  ) -> None:
    with self.assertRaisesRegex(
        ValueError, r"db_url must be a non-empty string"
    ):
      sql_store.SqlTrajectoryStore(
          run_id="test_run",
          db_url=invalid_db_url,
      )

  def test_init_sets_engine_and_run_id(self) -> None:
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=self.db_url,
        run_id="  my_run  ",
    )
    self.addCleanup(store_inst.close)

    self.assertEqual(store_inst.run_id, "my_run")
    self.assertEqual(str(store_inst.engine.url), self.db_url)

  def test_exclude_step_arrays_drops_arrays_from_written_steps(self) -> None:
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=self.db_url,
        run_id="filtered_run",
        exclude_step_arrays=["tokens", "scores"],
    )
    self.addCleanup(store_inst.close)
    step = trajectory_testing.CUSTOM_AGENT_STEP_1
    meta = trajectory_testing.CUSTOM_METADATA_1

    store_inst.add_step(trajectory_testing.CUSTOM_ENV_STEP_0, meta)
    store_inst.add_step(step, meta)
    store_inst.flush()

    traj = store_inst.get_trajectories([meta.trajectory_id])[meta.trajectory_id]
    written_step = traj.steps[1]
    self.assertIsNone(written_step.tokens)
    self.assertIsNone(written_step.scores)
    self.assertEqual(list(written_step.masks), [1, 1])
    self.assertIsNotNone(step.tokens)

  def test_exclude_step_arrays_round_trips_through_config(self) -> None:
    store_inst = sql_store.SqlTrajectoryStore.from_config({
        "backend": "sql",
        "db_url": self.db_url,
        "run_id": "config_run",
        "exclude_step_arrays": ["logprobs"],
    })
    self.addCleanup(store_inst.close)

    self.assertEqual(
        store_inst.to_config()["exclude_step_arrays"], ["logprobs"]
    )
    self.assertNotIn("exclude_step_arrays", self._create_store().to_config())

  def test_exclude_step_arrays_rejects_unsupported_fields_on_first_write(
      self,
  ) -> None:
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=self.db_url,
        run_id="filtered_run",
        exclude_step_arrays=["scores", "message"],
    )
    self.addCleanup(store_inst.close)

    with self.assertRaisesRegex(ValueError, r"Unsupported.*'message'"):
      store_inst.add_step(
          trajectory_testing.CUSTOM_ENV_STEP_0,
          trajectory_testing.CUSTOM_METADATA_1,
      )

  def test_exclude_step_arrays_rejects_string(self) -> None:
    with self.assertRaisesRegex(TypeError, r"not a string"):
      sql_store.SqlTrajectoryStore(
          db_url=self.db_url,
          run_id="filtered_run",
          exclude_step_arrays="logprobs",
      )

  def test_init_with_auto_init_false_does_not_create_tables(self) -> None:
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=self.db_url,
        run_id="no_init_run",
        auto_init=False,
    )
    self.addCleanup(store_inst.close)

    inspector = sa.inspect(store_inst.engine)
    self.assertEmpty(inspector.get_table_names())

  def test_from_config_with_auto_init_false_does_not_create_tables(
      self,
  ) -> None:
    store_inst = sql_store.SqlTrajectoryStore.from_config({
        "backend": "sql",
        "db_url": self.db_url,
        "run_id": "no_init_config_run",
        "auto_init": False,
    })
    assert store_inst is not None
    self.addCleanup(store_inst.close)

    inspector = sa.inspect(store_inst.engine)
    self.assertEmpty(inspector.get_table_names())
    self.assertNotIn("auto_init", store_inst.to_config())

  @parameterized.named_parameters(
      ("string", "false"),
      ("none", None),
      ("int", 0),
  )
  def test_from_config_rejects_non_bool_auto_init(
      self, bad_auto_init: Any
  ) -> None:
    with self.assertRaisesRegex(TypeError, r"'auto_init' must be a bool"):
      sql_store.SqlTrajectoryStore.from_config({
          "backend": "sql",
          "db_url": self.db_url,
          "run_id": "bad_auto_init_run",
          "auto_init": bad_auto_init,
      })

  def test_init_when_schema_init_fails_deregisters_writer_and_raises(
      self,
  ) -> None:
    live_writers_before = set(async_writer._LIVE_WRITERS)
    self.enter_context(
        mock.patch.object(
            sql_store.SqlTrajectoryStore,
            "_initialize_schema",
            autospec=True,
            side_effect=RuntimeError("schema init failed"),
        )
    )

    with self.assertRaisesRegex(RuntimeError, r"schema init failed"):
      sql_store.SqlTrajectoryStore(
          db_url=self.db_url,
          run_id="failing_run",
      )

    self.assertEqual(set(async_writer._LIVE_WRITERS), live_writers_before)

  def test_init_on_postgresql_acquires_advisory_lock_when_cold(
      self,
  ) -> None:
    mock_engine, mock_read_conn, mock_write_conn = (
        self._create_postgres_mock_engine()
    )
    self._patch_create_engine(mock_engine)
    mock_inspector = mock.MagicMock()
    mock_inspector.get_table_names.return_value = []

    with (
        mock.patch.object(
            sa, "inspect", return_value=mock_inspector
        ) as mock_inspect,
        mock.patch.object(schema.METADATA, "create_all") as mock_create_all,
    ):
      sql_store.SqlTrajectoryStore(
          db_url=_POSTGRES_URL,
          run_id="test_run",
          auto_init=True,
      ).close()

    self.assertEqual(
        mock_inspect.call_args_list,
        [mock.call(mock_read_conn), mock.call(mock_write_conn)],
    )
    mock_write_conn.execute.assert_called_once()
    executed_stmt = str(
        mock_write_conn.execute.call_args.args[0].compile(
            compile_kwargs={"literal_binds": True}
        )
    )
    self.assertIn(
        f"pg_advisory_xact_lock({sql_store._POSTGRES_SCHEMA_INIT_LOCK_ID})",
        executed_stmt,
    )
    mock_create_all.assert_called_once_with(mock_write_conn, checkfirst=True)

  def test_init_skips_ddl_when_tables_created_by_peer_while_waiting_for_lock(
      self,
  ) -> None:
    mock_engine, _, mock_write_conn = self._create_postgres_mock_engine()
    self._patch_create_engine(mock_engine)
    cold_inspector = mock.MagicMock()
    cold_inspector.get_table_names.return_value = []
    warm_inspector = mock.MagicMock()
    warm_inspector.get_table_names.return_value = list(
        schema.METADATA.tables.keys()
    )

    with (
        mock.patch.object(
            sa, "inspect", side_effect=[cold_inspector, warm_inspector]
        ),
        mock.patch.object(schema.METADATA, "create_all") as mock_create_all,
    ):
      sql_store.SqlTrajectoryStore(
          db_url=_POSTGRES_URL,
          run_id="test_run",
          auto_init=True,
      ).close()

    mock_write_conn.execute.assert_called_once()
    mock_create_all.assert_not_called()

  def test_init_when_tables_exist_skips_advisory_lock_and_ddl(
      self,
  ) -> None:
    mock_engine, _, _ = self._create_postgres_mock_engine()
    self._patch_create_engine(mock_engine)
    mock_inspector = mock.MagicMock()
    mock_inspector.get_table_names.return_value = list(
        schema.METADATA.tables.keys()
    )

    with (
        mock.patch.object(sa, "inspect", return_value=mock_inspector),
        mock.patch.object(schema.METADATA, "create_all") as mock_create_all,
    ):
      sql_store.SqlTrajectoryStore(
          db_url=_POSTGRES_URL,
          run_id="test_run",
          auto_init=True,
      ).close()

    mock_engine.begin.assert_not_called()
    mock_create_all.assert_not_called()

  def test_init_concurrent_workers_with_auto_init_true_succeeds(self) -> None:
    num_workers = 32
    barrier = threading.Barrier(num_workers)
    db_path = os.path.join(
        self.create_tempdir().full_path, "concurrent_init.db"
    )

    def _init_worker(worker_idx: int) -> None:
      barrier.wait(timeout=5.0)
      worker_store = sql_store.SqlTrajectoryStore(
          db_url=f"sqlite:///{db_path}",
          run_id=f"concurrent_run_{worker_idx}",
          auto_init=True,
      )
      try:
        worker_store.add_step(
            trajectory_testing.STEP_1_1,
            trajectory_testing.make_metadata(
                trajectory_id=f"traj_{worker_idx}"
            ),
        )
      finally:
        worker_store.close()

    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
      worker_futures = [
          executor.submit(_init_worker, idx) for idx in range(num_workers)
      ]
      for future in futures.as_completed(worker_futures):
        future.result()

    verify_engine = schema_testing.create_sqlite_file_engine(db_path)
    self.addCleanup(verify_engine.dispose)
    inspector = sa.inspect(verify_engine)
    self.assertContainsSubset(
        schema.METADATA.tables.keys(),
        set(inspector.get_table_names()),
    )
    for table in (
        schema.RUNS_TABLE,
        schema.TRAJECTORIES_TABLE,
        schema.STEPS_TABLE,
    ):
      self.assertLen(
          schema_testing.fetch_all(verify_engine, sa.select(table)),
          num_workers,
      )

  @parameterized.named_parameters(
      ("slash", "traj/001"),
      ("colons_uuid", "urn:uuid:1234-5678"),
      ("dots", "sim.attempt.001"),
  )
  def test_valid_arbitrary_trajectory_id_succeeds(self, traj_id: str) -> None:
    store_inst = self._create_store(run_id="arb_run")
    meta = trajectory_testing.make_metadata(trajectory_id=traj_id)

    store_inst.add_step(trajectory_testing.STEP_1_1, meta)
    store_inst.flush()

    trajs = store_inst.get_trajectories([traj_id])
    self.assertEqual(list(trajs.keys()), [traj_id])
    self.assertEqual(trajs[traj_id].trajectory_id, traj_id)

  def test_write_to_closed_store_raises_runtime_error(self) -> None:
    store_inst = self._create_store()
    store_inst.close()

    with self.assertRaisesRegex(RuntimeError, r"Cannot write to a closed"):
      store_inst.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )

    with self.assertRaisesRegex(RuntimeError, r"Cannot write to a closed"):
      store_inst.update_metadata(trajectory_testing.METADATA_1)

    with self.assertRaisesRegex(RuntimeError, r"Cannot write to a closed"):
      store_inst.update_metrics(
          "t1", trajectory_lib.TrajectoryMetrics(extra={"x": 1})
      )

  def test_close_drains_pending_writes(self) -> None:
    writer_store = sql_store.SqlTrajectoryStore(
        db_url=self.db_url,
        run_id="drain_run",
    )
    writer_store.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )

    writer_store.close()

    reader_store = self._create_store(run_id="drain_run")
    self.assertEqual(
        reader_store.get_trajectories([trajectory_testing.TRAJECTORY_ID_1]),
        {trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.TRAJECTORY_1},
    )

  def test_close_disposes_engine_built_from_db_url(self) -> None:
    created_engine = schema_testing.create_sqlite_memory_engine()
    mock_create_engine = self._patch_create_engine(created_engine)
    mock_dispose = self.enter_context(
        mock.patch.object(
            created_engine, "dispose", wraps=created_engine.dispose
        )
    )
    store_inst = sql_store.SqlTrajectoryStore(
        db_url="sqlite:///:memory:",
        run_id="url_owned_run",
    )
    store_inst.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )

    store_inst.close()

    self.assertIs(store_inst.engine, created_engine)
    mock_create_engine.assert_called_once_with(
        db_engine.EngineConfig(url="sqlite:///:memory:")
    )
    mock_dispose.assert_called_once()

  def test_close_called_twice_disposes_engine_once(self) -> None:
    created_engine = schema_testing.create_sqlite_memory_engine()
    self._patch_create_engine(created_engine)
    mock_dispose = self.enter_context(
        mock.patch.object(
            created_engine, "dispose", wraps=created_engine.dispose
        )
    )
    store_inst = sql_store.SqlTrajectoryStore(
        db_url="sqlite:///:memory:",
        run_id="double_close_run",
    )

    store_inst.close()
    store_inst.close()

    mock_dispose.assert_called_once()

  def test_init_schema_error_disposes_engine(self) -> None:
    created_engine = schema_testing.create_sqlite_memory_engine()
    self._patch_create_engine(created_engine)
    mock_dispose = self.enter_context(
        mock.patch.object(
            created_engine, "dispose", wraps=created_engine.dispose
        )
    )
    self.enter_context(
        mock.patch.object(
            sql_store.SqlTrajectoryStore,
            "_initialize_schema",
            side_effect=RuntimeError("DDL failure"),
        )
    )

    with self.assertRaisesRegex(RuntimeError, "DDL failure"):
      sql_store.SqlTrajectoryStore(
          db_url="sqlite:///:memory:",
          run_id="failed_init_run",
      )

    mock_dispose.assert_called_once()

  def test_to_redacted_config_with_password_in_db_url_masks_password(
      self,
  ) -> None:
    self._patch_create_engine(schema_testing.create_sqlite_memory_engine())
    db_url = "postgresql+psycopg2://user:s3cret@host/db"
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=db_url,
        run_id="redact_run",
        auto_init=False,
    )
    self.addCleanup(store_inst.close)

    redacted_config = store_inst.to_redacted_config()

    self.assertEqual(
        redacted_config,
        {
            "backend": "sql",
            "db_url": "postgresql+psycopg2://user:***@host/db",
            "run_id": "redact_run",
        },
    )
    self.assertEqual(store_inst.to_config()["db_url"], db_url)

  def test_file_based_sqlite_persistence(self) -> None:
    first_store = sql_store.SqlTrajectoryStore(
        run_id="persisted_run",
        db_url=self.db_url,
    )
    first_store.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    first_store.close()

    second_store = self._create_store(run_id="persisted_run")
    trajs = second_store.get_trajectories([trajectory_testing.TRAJECTORY_ID_1])

    self.assertEqual(
        trajs,
        {trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.TRAJECTORY_1},
    )

  def test_add_step_with_copy_step_true_isolates_step_mutation(self) -> None:
    copy_store = sql_store.SqlTrajectoryStore(
        run_id="copy_step_run",
        db_url=self.db_url,
        copy_step=True,
    )
    self.addCleanup(copy_store.close)
    step = trajectory_lib.Step(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Initial message",
        extra={"notes": "initial note"},
    )

    copy_store.add_step(step, trajectory_testing.METADATA_1)
    step.message = "Mutated message"
    assert step.extra is not None
    step.extra["notes"] = "MUTATED_AFTER_ENQUEUE"
    copy_store.flush()

    recovered = copy_store.get_trajectories(
        [trajectory_testing.TRAJECTORY_ID_1]
    )[trajectory_testing.TRAJECTORY_ID_1]
    self.assertEqual(recovered.steps[0].message, "Initial message")
    self.assertEqual(recovered.steps[0].extra, {"notes": "initial note"})

  def test_get_trajectories_metadata_rehydrates_custom_and_orders_by_creation(
      self,
  ) -> None:
    store_inst = self._create_store(run_id="meta_reader_run")
    custom_meta_2 = trajectory_testing.CUSTOM_METADATA_1.model_copy(
        update={"trajectory_id": "t_custom_2"}
    )
    store_inst.update_metadata(trajectory_testing.CUSTOM_METADATA_1)
    store_inst.update_metadata(custom_meta_2)
    store_inst.flush()

    metas = store_inst.get_trajectories_metadata()
    self.assertEqual(
        metas,
        {
            trajectory_testing.CUSTOM_METADATA_1.trajectory_id: (
                trajectory_testing.CUSTOM_METADATA_1
            ),
            "t_custom_2": custom_meta_2,
        },
    )
    self.assertEqual(
        list(metas.keys()),
        [trajectory_testing.CUSTOM_METADATA_1.trajectory_id, "t_custom_2"],
    )

  def test_get_trajectories_orders_and_rehydrates_custom_steps(
      self,
  ) -> None:
    store_inst = self._create_store(run_id="trajs_reader_run")
    custom_meta = trajectory_testing.PAIRED_CUSTOM_TRAJECTORY.get_metadata()
    # Log steps out of step_id order (step 2, then step 0, then step 1).
    store_inst.add_step(trajectory_testing.CUSTOM_ENV_STEP_2, custom_meta)
    store_inst.add_step(trajectory_testing.CUSTOM_ENV_STEP_0, custom_meta)
    store_inst.add_step(trajectory_testing.CUSTOM_AGENT_STEP_1, custom_meta)
    store_inst.flush()

    trajectory = store_inst.get_trajectories([custom_meta.trajectory_id])[
        custom_meta.trajectory_id
    ]
    self.assertTrajectoryEqual(
        trajectory, trajectory_testing.PAIRED_CUSTOM_TRAJECTORY
    )

  def test_get_trajectories_strict_false_clips_at_corrupt_step_row_in_database(
      self,
  ) -> None:
    store_inst = self._create_store(run_id="corrupt_step_sql_run")
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="sql_corrupt_traj",
        session_id="sess_sql_corrupt",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=10.0,
        extra={"lineage": "sql"},
    )
    step_1 = trajectory_testing.make_step(step_id=1, message="sql step 1")
    step_3 = trajectory_testing.make_step(step_id=3, message="sql step 3")
    store_inst.add_step(step_1, meta)
    store_inst.add_step(step_3, meta)
    store_inst.flush()
    with store_inst.engine.begin() as conn:
      conn.execute(
          sa.insert(schema.STEPS_TABLE).values(
              run_id="corrupt_step_sql_run",
              trajectory_id="sql_corrupt_traj",
              step_id=2,
              payload={"step_id": 2, "source": "invalid_source"},
              created_at=datetime.datetime.now(datetime.timezone.utc),
          )
      )

    with self.assertRaises(pydantic.ValidationError):
      store_inst.get_trajectories(["sql_corrupt_traj"], strict=True)

    traj = store_inst.get_trajectories(["sql_corrupt_traj"], strict=False)[
        "sql_corrupt_traj"
    ]
    self.assertIsInstance(traj, trajectory_testing.CustomTrajectory)
    self.assertEqual([s.step_id for s in traj.steps], [0])
    self.assertEqual([s.message for s in traj.steps], ["sql step 1"])
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)
    self.assertEqual(traj.extra, {"lineage": "sql"})
    saved_meta = store_inst.get_trajectories_metadata(["sql_corrupt_traj"])[
        "sql_corrupt_traj"
    ]
    self.assertEqual(saved_meta.status, "SUCCEEDED")
    self.assertEqual(saved_meta.total_reward, 10.0)

  def test_get_trajectories_strict_false_clips_at_corrupt_json_text_in_database(
      self,
  ) -> None:
    store_inst = self._create_store(run_id="corrupt_json_sql_run")
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="sql_corrupt_json_traj",
        session_id="sess_sql_corrupt_json",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=10.0,
    )
    step_1 = trajectory_testing.make_step(step_id=1, message="sql step 1")
    step_3 = trajectory_testing.make_step(step_id=3, message="sql step 3")
    store_inst.add_step(step_1, meta)
    store_inst.add_step(step_3, meta)
    store_inst.flush()
    with store_inst.engine.begin() as conn:
      conn.execute(
          sa.text(
              "INSERT INTO steps"
              " (run_id, trajectory_id, step_id, payload, created_at)"
              " VALUES (:run_id, :trajectory_id, :step_id, :payload,"
              " :created_at)"
          ),
          {
              "run_id": "corrupt_json_sql_run",
              "trajectory_id": "sql_corrupt_json_traj",
              "step_id": 2,
              "payload": '{"step_id": 2, "corrupt',
              "created_at": datetime.datetime.now(datetime.timezone.utc),
          },
      )

    with self.assertRaises(pydantic.ValidationError):
      store_inst.get_trajectories(["sql_corrupt_json_traj"], strict=True)

    traj = store_inst.get_trajectories(["sql_corrupt_json_traj"], strict=False)[
        "sql_corrupt_json_traj"
    ]
    self.assertEqual([s.step_id for s in traj.steps], [0])
    self.assertEqual([s.message for s in traj.steps], ["sql step 1"])
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)

  def test_add_step_and_get_trajectories_single_pass_json_round_trip(
      self,
  ) -> None:
    store_inst = self._create_store(run_id="single_pass_json_run")
    meta = trajectory_testing.make_metadata(
        trajectory_id="traj_single_pass",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
    )
    step = trajectory_lib.Step(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="stdout\x00clean and " + r"literal\u0000text",
    )
    serializer_calls: list[Any] = []
    real_serialize = db_engine._serialize_json

    def _recording_serializer(value: Any) -> str:
      serializer_calls.append(value)
      return real_serialize(value)

    expected_step_raw = db_engine.RawJson(
        step.model_dump_json(exclude_none=True)
    )
    with (
        mock.patch.object(
            store_inst._writer._engine.dialect,
            "_json_serializer",
            _recording_serializer,
        ),
        mock.patch.object(
            trajectory_lib.Step,
            "model_dump",
            autospec=True,
            wraps=trajectory_lib.Step.model_dump,
        ) as mock_step_model_dump,
    ):
      store_inst.add_step(step, meta)
      store_inst.flush()

    mock_step_model_dump.assert_not_called()
    self.assertIn(expected_step_raw, serializer_calls)
    with store_inst.engine.connect() as conn:
      raw_payload = conn.execute(
          sa.select(sa.cast(schema.STEPS_TABLE.c.payload, sa.Text)).where(
              schema.STEPS_TABLE.c.run_id == "single_pass_json_run",
              schema.STEPS_TABLE.c.trajectory_id == "traj_single_pass",
          )
      ).scalar_one()
    self.assertIsInstance(json.loads(raw_payload), dict)
    self.assertNotIn("model_name", json.loads(raw_payload))

    with (
        mock.patch.object(
            trajectory_lib.Step,
            "model_validate",
            autospec=True,
            wraps=trajectory_lib.Step.model_validate,
        ) as mock_model_validate,
        mock.patch.object(
            trajectory_lib.Step,
            "model_validate_json",
            autospec=True,
            wraps=trajectory_lib.Step.model_validate_json,
        ) as mock_model_validate_json,
    ):
      recovered = store_inst.get_trajectories(["traj_single_pass"])[
          "traj_single_pass"
      ]

    mock_model_validate.assert_not_called()
    mock_model_validate_json.assert_called_once()
    self.assertEqual(
        recovered.steps[0].message,
        "stdoutclean and " + r"literal\u0000text",
    )

  def test_add_step_and_get_trajectories_preserve_nonfinite_floats(
      self,
  ) -> None:
    store_inst = self._create_store(run_id="nonfinite_floats_run")
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="traj_nonfinite",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        total_reward=float("nan"),
        gamma=float("inf"),
        extra={
            "nonfinite_metric": float("-inf"),
            "nested": [1.5, float("nan")],
            "finite": 1.25,
        },
    )
    agent_step = trajectory_testing.CustomAgentStep(
        step_id=0,
        source=trajectory_lib.Source.AGENT,
        message="assistant reply",
        tokens=[1, 2, 3],
        scores=[-0.5, float("-inf"), float("nan")],
        metrics=trajectory_lib.Metrics(
            logprobs=[-0.1, float("inf"), float("nan")],
            extra={"metric_nan": float("nan")},
        ),
        extra={"step_inf": float("inf")},
    )
    env_step = trajectory_testing.CustomEnvStep(
        step_id=1,
        source=trajectory_lib.Source.USER,
        message="env obs",
        reward=float("nan"),
    )

    store_inst.add_step(agent_step, meta)
    store_inst.add_step(env_step, meta)
    store_inst.update_metrics(
        "traj_nonfinite",
        trajectory_lib.TrajectoryMetrics(
            extra={"loss": float("nan"), "kl": float("-inf")}
        ),
    )
    store_inst.flush()
    store_inst.update_metrics(
        "traj_nonfinite",
        trajectory_lib.TrajectoryMetrics(
            extra={"grad_norm": float("inf"), "kl": float("-inf"), "ok": 0.5}
        ),
    )
    store_inst.flush()

    # Verify stored JSON is strict RFC 8259 (no bare NaN/Infinity tokens),
    # which PostgreSQL JSONB requires.
    def _reject_non_rfc_constant(token: str) -> Any:
      raise ValueError(f"Unexpected non-RFC JSON constant: {token}")

    with store_inst.engine.connect() as conn:
      raw_steps = conn.execute(
          sa.select(sa.cast(schema.STEPS_TABLE.c.payload, sa.Text)).where(
              schema.STEPS_TABLE.c.run_id == "nonfinite_floats_run",
              schema.STEPS_TABLE.c.trajectory_id == "traj_nonfinite",
          )
      ).scalars().all()
      raw_meta = conn.execute(
          sa.select(
              sa.cast(schema.TRAJECTORIES_TABLE.c.trajectory_metadata, sa.Text)
          ).where(
              schema.TRAJECTORIES_TABLE.c.run_id == "nonfinite_floats_run",
              schema.TRAJECTORIES_TABLE.c.trajectory_id == "traj_nonfinite",
          )
      ).scalar_one()
      raw_metrics = conn.execute(
          sa.select(
              sa.cast(schema.TRAJECTORY_METRICS_TABLE.c.payload, sa.Text)
          ).where(
              schema.TRAJECTORY_METRICS_TABLE.c.run_id
              == "nonfinite_floats_run",
              schema.TRAJECTORY_METRICS_TABLE.c.trajectory_id
              == "traj_nonfinite",
          )
      ).scalar_one()

    for raw_step in raw_steps:
      json.loads(raw_step, parse_constant=_reject_non_rfc_constant)
    json.loads(raw_meta, parse_constant=_reject_non_rfc_constant)
    json.loads(raw_metrics, parse_constant=_reject_non_rfc_constant)

    recovered_metrics = store_inst.get_trajectories_metrics(["traj_nonfinite"])[
        "traj_nonfinite"
    ]
    self.assertEqual(
        recovered_metrics.extra,
        {"loss": None, "kl": None, "grad_norm": None, "ok": 0.5},
    )

    recovered = store_inst.get_trajectories(["traj_nonfinite"], strict=True)[
        "traj_nonfinite"
    ]
    self.assertIsInstance(recovered, trajectory_testing.CustomTrajectory)
    self.assertIsNotNone(recovered.total_reward)
    self.assertTrue(math.isnan(recovered.total_reward))
    self.assertEqual(recovered.gamma, float("inf"))
    self.assertEqual(
        recovered.extra,
        {"nonfinite_metric": None, "nested": [1.5, None], "finite": 1.25},
    )
    self.assertEqual(len(recovered.steps), 2)
    recovered_agent = recovered.steps[0]
    self.assertIsInstance(recovered_agent, trajectory_testing.CustomAgentStep)
    self.assertIsNotNone(recovered_agent.scores)
    self.assertEqual(recovered_agent.scores[0], -0.5)
    self.assertEqual(recovered_agent.scores[1], float("-inf"))
    self.assertTrue(math.isnan(recovered_agent.scores[2]))
    self.assertIsNotNone(recovered_agent.metrics)
    self.assertIsNotNone(recovered_agent.metrics.logprobs)
    self.assertEqual(recovered_agent.metrics.logprobs[0], -0.1)
    self.assertEqual(recovered_agent.metrics.logprobs[1], float("inf"))
    self.assertTrue(math.isnan(recovered_agent.metrics.logprobs[2]))
    self.assertEqual(recovered_agent.metrics.extra, {"metric_nan": None})
    self.assertEqual(recovered_agent.extra, {"step_inf": None})
    recovered_env = recovered.steps[1]
    self.assertIsInstance(recovered_env, trajectory_testing.CustomEnvStep)
    self.assertIsNotNone(recovered_env.reward)
    self.assertTrue(math.isnan(recovered_env.reward))

    # In-memory `to_json_dict()` must sanitize non-finite floats in `extra`
    # dicts to None (no raw Python NaN/Infinity leaked into `extra`).
    in_memory_traj = meta.create_trajectory(steps=[agent_step, env_step])
    dumped_dict = in_memory_traj.to_json_dict()
    json.dumps(dumped_dict["extra"], allow_nan=False)
    json.dumps(dumped_dict["steps"][0]["extra"], allow_nan=False)
    json.dumps(dumped_dict["steps"][0]["metrics"]["extra"], allow_nan=False)
    self.assertEqual(
        dumped_dict["extra"],
        {"nonfinite_metric": None, "nested": [1.5, None], "finite": 1.25},
    )
    self.assertEqual(dumped_dict["steps"][0]["extra"], {"step_inf": None})
    self.assertEqual(
        dumped_dict["steps"][0]["metrics"]["extra"], {"metric_nan": None}
    )

  def test_update_metadata_and_read_single_pass_json_round_trip_and_dedup(
      self,
  ) -> None:
    store_inst = self._create_store(run_id="meta_single_pass_run")
    meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_meta_single_pass",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        notes="meta\x00clean and " + r"literal\u0000text",
        status="RUNNING",
        extra={"tag": "v1"},
    )
    executed_sql: list[str] = []

    def _record_sql(
        unused_conn: Any,
        unused_cursor: Any,
        statement: str,
        *unused_args: Any,
    ) -> None:
      executed_sql.append(statement)

    sa.event.listen(store_inst.engine, "before_cursor_execute", _record_sql)
    serializer_calls: list[Any] = []
    real_serialize = db_engine._serialize_json

    def _recording_serializer(value: Any) -> str:
      serializer_calls.append(value)
      return real_serialize(value)

    with mock.patch.object(
        store_inst._writer._engine.dialect,
        "_json_serializer",
        _recording_serializer,
    ):
      store_inst.update_metadata(meta)
      store_inst.flush()
      store_inst.update_metadata(meta.model_copy(deep=True))
      store_inst.flush()

    self.assertTrue(
        any(isinstance(arg, db_engine.RawJson) for arg in serializer_calls)
    )
    cached_entry = store_inst._writer._trajectories_by_run[
        "meta_single_pass_run"
    ]["traj_meta_single_pass"]
    self.assertIsInstance(cached_entry, db_engine.RawJson)
    trajectory_inserts = [
        sql for sql in executed_sql if "INSERT INTO trajectories" in sql
    ]
    self.assertLen(trajectory_inserts, 1)

    with (
        mock.patch.object(
            trajectory_lib.TrajectoryMetadata,
            "model_validate",
            autospec=True,
            wraps=trajectory_lib.TrajectoryMetadata.model_validate,
        ) as mock_model_validate,
        mock.patch.object(
            trajectory_lib.TrajectoryMetadata,
            "model_validate_json",
            autospec=True,
            wraps=trajectory_lib.TrajectoryMetadata.model_validate_json,
        ) as mock_model_validate_json,
    ):
      filtered_meta = store_inst.get_trajectories_metadata(
          ["traj_meta_single_pass"]
      )["traj_meta_single_pass"]
      unfiltered_meta = store_inst.get_trajectories_metadata()[
          "traj_meta_single_pass"
      ]
      trajectory = store_inst.get_trajectories(["traj_meta_single_pass"])[
          "traj_meta_single_pass"
      ]

    mock_model_validate.assert_not_called()
    self.assertEqual(mock_model_validate_json.call_count, 3)
    expected_notes = "metaclean and " + r"literal\u0000text"
    self.assertEqual(filtered_meta.notes, expected_notes)
    self.assertEqual(unfiltered_meta.notes, expected_notes)
    self.assertEqual(trajectory.notes, expected_notes)
    self.assertEqual(trajectory.extra, {"tag": "v1"})

  def test_get_trajectories_metrics_single_pass_json_reads(self) -> None:
    store_inst = self._create_store(run_id="metrics_single_pass_run")
    metrics_1 = trajectory_lib.TrajectoryMetrics(
        extra={"score": 1.5, "passed": True}
    )
    metrics_2 = trajectory_lib.TrajectoryMetrics(extra={"score": 2.5})
    store_inst.update_metrics("traj_m1", metrics_1)
    store_inst.update_metrics("traj_m2", metrics_2)
    store_inst.flush()

    with (
        mock.patch.object(
            trajectory_lib.TrajectoryMetrics,
            "model_validate",
            autospec=True,
            wraps=trajectory_lib.TrajectoryMetrics.model_validate,
        ) as mock_model_validate,
        mock.patch.object(
            trajectory_lib.TrajectoryMetrics,
            "model_validate_json",
            autospec=True,
            wraps=trajectory_lib.TrajectoryMetrics.model_validate_json,
        ) as mock_model_validate_json,
    ):
      all_metrics = store_inst.get_trajectories_metrics()
      filtered_metrics = store_inst.get_trajectories_metrics(["traj_m1"])

    mock_model_validate.assert_not_called()
    self.assertEqual(mock_model_validate_json.call_count, 3)
    self.assertEqual(all_metrics, {"traj_m1": metrics_1, "traj_m2": metrics_2})
    self.assertEqual(filtered_metrics, {"traj_m1": metrics_1})

  def test_run_exists_is_false_for_unwritten_sibling_run(self) -> None:
    written = self._create_store(run_id="run_1")
    written.add_step(trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1)
    written.flush()

    self.assertTrue(written.run_exists())
    self.assertFalse(self._create_store(run_id="run_2").run_exists())

  def test_run_exists_on_uninitialized_database_raises(self) -> None:
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=self.db_url,
        run_id="no_init_run",
        auto_init=False,
    )
    self.addCleanup(store_inst.close)

    with self.assertRaisesRegex(sa.exc.SQLAlchemyError, r"no such table"):
      store_inst.run_exists()

  def test_reader_methods_isolate_trajectories_across_runs(self) -> None:
    store_run_1 = self._create_store(run_id="run_1")
    store_run_1.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    store_run_1.update_metrics(
        trajectory_testing.TRAJECTORY_ID_1,
        trajectory_lib.TrajectoryMetrics(extra={"run": 1}),
    )
    store_run_1.flush()

    run_2_step_for_traj_1 = trajectory_testing.make_step(
        step_id=2, message="run_2_only_step"
    )
    store_run_2 = self._create_store(run_id="run_2")
    store_run_2.add_step(run_2_step_for_traj_1, trajectory_testing.METADATA_1)
    store_run_2.add_step(
        trajectory_testing.STEP_2_1, trajectory_testing.METADATA_2
    )
    store_run_2.update_metrics(
        trajectory_testing.TRAJECTORY_ID_1,
        trajectory_lib.TrajectoryMetrics(extra={"run": 2}),
    )
    store_run_2.update_metrics(
        trajectory_testing.TRAJECTORY_ID_1,
        trajectory_lib.TrajectoryMetrics(extra={"extra_run_2": True}),
    )
    store_run_2.update_metrics(
        trajectory_testing.TRAJECTORY_ID_2,
        trajectory_lib.TrajectoryMetrics(extra={"only_run_2": True}),
    )
    store_run_2.flush()

    self.assertEqual(
        store_run_1.get_trajectories_metadata(),
        {trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.METADATA_1},
    )
    self.assertEqual(
        store_run_1.get_trajectories([trajectory_testing.TRAJECTORY_ID_1]),
        {trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.TRAJECTORY_1},
    )
    self.assertEqual(
        store_run_1.get_trajectories_metrics(),
        {
            trajectory_testing.TRAJECTORY_ID_1: (
                trajectory_lib.TrajectoryMetrics(extra={"run": 1})
            )
        },
    )
    self.assertEqual(
        store_run_2.get_trajectories_metrics(
            [trajectory_testing.TRAJECTORY_ID_1]
        ),
        {
            trajectory_testing.TRAJECTORY_ID_1: (
                trajectory_lib.TrajectoryMetrics(
                    extra={"run": 2, "extra_run_2": True}
                )
            )
        },
    )
    with self.assertRaisesRegex(
        trajectory_client.TrajectoryMetadataNotFoundError,
        trajectory_testing.TRAJECTORY_ID_2,
    ):
      store_run_1.get_trajectories_metadata(
          [trajectory_testing.TRAJECTORY_ID_2]
      )
    with self.assertRaisesRegex(
        trajectory_client.TrajectoryNotFoundError,
        trajectory_testing.TRAJECTORY_ID_2,
    ):
      store_run_1.get_trajectories([trajectory_testing.TRAJECTORY_ID_2])
    with self.assertRaisesRegex(
        trajectory_client.TrajectoryMetricsNotFoundError,
        trajectory_testing.TRAJECTORY_ID_2,
    ):
      store_run_1.get_trajectories_metrics([trajectory_testing.TRAJECTORY_ID_2])

  def test_init_upgrades_partial_schema_missing_trajectory_metrics(
      self,
  ) -> None:
    legacy_db_path = os.path.join(self.create_tempdir().full_path, "legacy.db")
    legacy_engine = schema_testing.create_sqlite_file_engine(legacy_db_path)
    self.addCleanup(legacy_engine.dispose)
    schema.METADATA.create_all(
        legacy_engine,
        tables=[
            schema.RUNS_TABLE,
            schema.TRAJECTORIES_TABLE,
            schema.STEPS_TABLE,
        ],
    )
    self.assertNotIn(
        "trajectory_metrics", sa.inspect(legacy_engine).get_table_names()
    )

    upgraded_store = sql_store.SqlTrajectoryStore(
        db_url=f"sqlite:///{legacy_db_path}",
        run_id="upgrade_run",
        auto_init=True,
    )
    self.addCleanup(upgraded_store.close)
    metrics = trajectory_lib.TrajectoryMetrics(extra={"upgraded": True})
    upgraded_store.update_metrics("traj_up", metrics)
    upgraded_store.flush()

    self.assertIn(
        "trajectory_metrics", sa.inspect(legacy_engine).get_table_names()
    )
    self.assertEqual(
        upgraded_store.get_trajectories_metrics(["traj_up"]),
        {"traj_up": metrics},
    )

  def test_update_metrics_on_postgresql_compiles_atomic_jsonb_merge(
      self,
  ) -> None:
    mock_engine, _, mock_write_conn = self._create_postgres_mock_engine()
    self._patch_create_engine(mock_engine)
    store_inst = sql_store.SqlTrajectoryStore(
        db_url=_POSTGRES_URL,
        run_id="pg_run",
        auto_init=False,
    )
    self.addCleanup(store_inst.close)

    store_inst.update_metrics(
        "pg_traj", trajectory_lib.TrajectoryMetrics(extra={"score": 100})
    )
    store_inst.flush()
    store_inst.update_metrics(
        "pg_traj_null", trajectory_lib.TrajectoryMetrics(extra=None)
    )
    store_inst.flush()

    _, merge_call, null_insert_call = mock_write_conn.execute.call_args_list
    pg_dialect = sql_store.postgresql.dialect()
    compiled_upsert = str(merge_call.args[0].compile(dialect=pg_dialect))
    self.assertIn("INSERT INTO trajectory_metrics", compiled_upsert)
    self.assertIn(
        "ON CONFLICT (run_id, trajectory_id) DO UPDATE SET",
        compiled_upsert,
    )
    self.assertIn("jsonb_set", compiled_upsert)
    self.assertIn(
        "jsonb_typeof((trajectory_metrics.payload ->",
        compiled_upsert,
    )
    self.assertIn("|| (excluded.payload ->", compiled_upsert)
    self.assertIn(
        "WHERE trajectory_metrics.payload IS DISTINCT FROM",
        compiled_upsert,
    )

    compiled_null_insert = str(
        null_insert_call.args[0].compile(dialect=pg_dialect)
    )
    self.assertIn("INSERT INTO trajectory_metrics", compiled_null_insert)
    self.assertIn(
        "ON CONFLICT (run_id, trajectory_id) DO NOTHING",
        compiled_null_insert,
    )

  def test_update_metrics_persists_across_instances_and_orders_by_created_at(
      self,
  ) -> None:
    base_time = datetime.datetime(
        2026, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc
    )
    store_1 = self._create_store(run_id="shared_run")
    metrics_1 = trajectory_lib.TrajectoryMetrics(extra={"loss": 0.5})
    metrics_2 = trajectory_lib.TrajectoryMetrics(extra={"loss": 0.2})
    with mock.patch.object(sql_store, "datetime") as mock_dt:
      mock_dt.timezone = datetime.timezone
      mock_dt.datetime.now.side_effect = [
          base_time,
          base_time + datetime.timedelta(seconds=1),
          base_time + datetime.timedelta(seconds=2),
      ]
      store_1.update_metrics(
          "t_2", trajectory_lib.TrajectoryMetrics(extra={"loss": 0.9})
      )
      store_1.flush()
      store_1.update_metrics("t_1", metrics_1)
      store_1.flush()
      store_1.update_metrics("t_2", metrics_2)
      store_1.flush()

    store_2 = self._create_store(run_id="shared_run")
    all_metrics = store_2.get_trajectories_metrics(None)
    self.assertEqual(list(all_metrics.keys()), ["t_2", "t_1"])
    self.assertEqual(all_metrics, {"t_2": metrics_2, "t_1": metrics_1})

  def test_update_metrics_concurrent_stores_merge_without_lock_errors(
      self,
  ) -> None:
    num_workers = 8
    barrier = threading.Barrier(num_workers)

    def _write_worker(worker_idx: int) -> None:
      barrier.wait(timeout=5.0)
      worker_store = sql_store.SqlTrajectoryStore(
          db_url=self.db_url,
          run_id="concurrent_metrics_run",
      )
      try:
        worker_store.update_metrics(
            "shared_traj",
            trajectory_lib.TrajectoryMetrics(
                extra={f"worker_{worker_idx}": worker_idx, "dot.key": 1}
            ),
        )
      finally:
        worker_store.close()

    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
      worker_futures = [
          executor.submit(_write_worker, idx) for idx in range(num_workers)
      ]
      for future in futures.as_completed(worker_futures):
        future.result()

    reader_store = self._create_store(run_id="concurrent_metrics_run")
    expected_extra = {f"worker_{idx}": idx for idx in range(num_workers)}
    expected_extra["dot.key"] = 1
    self.assertEqual(
        reader_store.get_trajectories_metrics(["shared_traj"])[
            "shared_traj"
        ].extra,
        expected_extra,
    )

  @parameterized.named_parameters(
      (
          "integrity_error_permanent",
          sa.exc.IntegrityError(
              "simulated constraint error", None, Exception()
          ),
      ),
      (
          "statement_error",
          sa.exc.StatementError("simulated statement error", None, None, None),
      ),
  )
  def test_update_metrics_recovers_after_database_error(
      self, exc: Exception
  ) -> None:
    store_inst = self._create_store(run_id="recover_metrics_run")
    with (
        mock.patch.object(
            store_inst.engine,
            "begin",
            autospec=True,
            spec_set=True,
            side_effect=exc,
        ),
        mock.patch.object(
            sql_store.logging, "exception", autospec=True, spec_set=True
        ) as mock_log,
    ):
      store_inst.update_metrics(
          "t1", trajectory_lib.TrajectoryMetrics(extra={"k1": 1})
      )
      store_inst.flush()
    # Next write succeeds and previous failure was logged
    store_inst.update_metrics(
        "t1", trajectory_lib.TrajectoryMetrics(extra={"k2": 2})
    )
    store_inst.flush()

    mock_log.assert_called_once_with(
        "%s failed to write trajectory %s (run_id=%s, trajectory_id=%s) to"
        " database.",
        "_AsyncSqlWriterWorker",
        "metrics",
        "recover_metrics_run",
        "t1",
    )
    self.assertEqual(
        store_inst.get_trajectories_metrics(["t1"])["t1"].extra,
        {"k2": 2},
    )

  def test_local_instance_metrics_verification(self) -> None:
    db_file = os.path.join(self.create_tempdir().full_path, "local_demo.db")
    db_url = f"sqlite:///{db_file}"
    run_id = "run_demo_001"
    store_inst = sql_store.SqlTrajectoryStore(db_url=db_url, run_id=run_id)

    # 1. Update metrics across multiple rollout turns with shallow merge
    store_inst.update_metrics(
        "traj_1001",
        trajectory_lib.TrajectoryMetrics(extra={"reward": 1.0, "step": 1}),
    )
    store_inst.update_metrics(
        "traj_1001",
        trajectory_lib.TrajectoryMetrics(extra={"eval.score": 98.5, "step": 2}),
    )
    store_inst.update_metrics(
        "traj_1002",
        trajectory_lib.TrajectoryMetrics(extra={"reward": 0.5}),
    )
    store_inst.flush()

    # 2. Query metrics via TrajectoryReader
    all_metrics = store_inst.get_trajectories_metrics()
    self.assertEqual(
        all_metrics["traj_1001"].extra,
        {"reward": 1.0, "step": 2, "eval.score": 98.5},
    )
    self.assertEqual(all_metrics["traj_1002"].extra, {"reward": 0.5})

    # 3. Direct relational DB inspection
    with store_inst.engine.connect() as conn:
      rows = conn.execute(
          sa.select(
              schema.TRAJECTORY_METRICS_TABLE.c.trajectory_id,
              schema.TRAJECTORY_METRICS_TABLE.c.payload,
          ).order_by(schema.TRAJECTORY_METRICS_TABLE.c.trajectory_id)
      ).fetchall()
      self.assertLen(rows, 2)
      self.assertEqual(rows[0].trajectory_id, "traj_1001")
      self.assertEqual(
          rows[0].payload["extra"],
          {"reward": 1.0, "step": 2, "eval.score": 98.5},
      )
    store_inst.close()


class SqlTrajectoryReaderContractTest(store_testing.TrajectoryReaderTestCase):
  """Contract tests for SqlTrajectoryStore's TrajectoryReader implementation."""

  def _create_reader(
      self,
      initial_data: (
          list[
              tuple[
                  trajectory_lib.TrajectoryMetadata, list[trajectory_lib.Step]
              ]
          ]
          | None
      ) = None,
  ) -> trajectory_client.TrajectoryReader:
    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    sql_s = sql_store.SqlTrajectoryStore(
        db_url=f"sqlite:///{db_path}",
        run_id="test_contract_reader_run",
    )
    self.addCleanup(sql_s.close)
    if initial_data:
      for meta, steps in initial_data:
        if not steps:
          sql_s.update_metadata(meta)
        for step in steps:
          sql_s.add_step(step, meta)
      sql_s.flush()
    return sql_s


class SqlTrajectoryWriterContractTest(store_testing.TrajectoryWriterTestCase):
  """Contract tests for SqlTrajectoryStore's TrajectoryWriter implementation."""

  def _create_reader_and_writer(
      self,
  ) -> tuple[
      trajectory_client.TrajectoryReader, trajectory_client.TrajectoryWriter
  ]:
    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    sql_s = sql_store.SqlTrajectoryStore(
        db_url=f"sqlite:///{db_path}",
        run_id="test_contract_writer_run",
    )
    self.addCleanup(sql_s.close)
    return sql_s, sql_s


class SqlTrajectoryStoreMetadataClsTest(
    store_testing.PersistentTrajectoryStoreMetadataClsTestCase
):
  """metadata_cls contract tests for SqlTrajectoryStore."""

  def setUp(self) -> None:
    super().setUp()
    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    self._db_url = f"sqlite:///{db_path}"

  def _create_store(self) -> trajectory_client.TrajectoryStore[Any]:
    sql_s = sql_store.SqlTrajectoryStore(
        db_url=self._db_url,
        run_id="metadata_cls_run",
    )
    self.addCleanup(sql_s.close)
    return sql_s


class SqlTrajectoryStoreConfigTest(store_testing.TrajectoryStoreConfigTestCase):
  """Config contract tests for SqlTrajectoryStore."""

  def _create_config(self) -> dict[str, Any]:
    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    return {
        "backend": "sql",
        "db_url": f"sqlite:///{db_path}",
        "run_id": "run_1",
    }

  def test_from_config_scopes_by_run_id(self) -> None:
    built = trajectory_client.TrajectoryStore.from_config(self._create_config())
    self.assertIsInstance(built, sql_store.SqlTrajectoryStore)
    if not isinstance(built, sql_store.SqlTrajectoryStore):
      self.fail("Expected SqlTrajectoryStore instance.")
    self.addCleanup(built.close)
    self.assertEqual(built.run_id, "run_1")

  @parameterized.named_parameters(
      ("empty_db_url", {"db_url": ""}, "db_url"),
      ("missing_run_id", {"run_id": None}, "run_id"),
  )
  def test_from_config_missing_required_field_raises(
      self, overrides: dict[str, Any], expected_regex: str
  ) -> None:
    config = {**self._create_config(), **overrides}
    with self.assertRaisesRegex(ValueError, expected_regex):
      trajectory_client.TrajectoryStore.from_config(config)

  @parameterized.named_parameters(
      ("empty_string", ""),
      ("false_bool", False),
  )
  def test_from_config_rejects_falsy_non_collection_exclusions(
      self, value: Any
  ) -> None:
    class _CustomStore(
        trajectory_client.TrajectoryStore[
            trajectory_testing.CustomTrajectoryMetadata
        ]
    ):
      pass

    config = {**self._create_config(), "exclude_step_arrays": value}
    with self.assertRaisesRegex(TypeError, r"collection of field names"):
      trajectory_client.TrajectoryStore.from_config(config)
    with self.assertRaisesRegex(TypeError, r"collection of field names"):
      _CustomStore.from_config(config)

  def test_from_config_treats_none_exclusions_as_default(self) -> None:
    built = self._build_store(
        {**self._create_config(), "exclude_step_arrays": None}
    )
    self.assertEqual(built.exclude_step_arrays, frozenset())
    self.assertNotIn("exclude_step_arrays", built.to_config())

  def test_unbound_from_config_rejects_unsupported_exclusions_on_first_write(
      self,
  ) -> None:
    built = self._build_store(
        {**self._create_config(), "exclude_step_arrays": ["scores", "message"]}
    )
    with self.assertRaisesRegex(
        ValueError,
        r"bound to CustomTrajectoryMetadata: Unsupported.*'message'",
    ):
      built.add_step(
          trajectory_testing.CUSTOM_ENV_STEP_0,
          trajectory_testing.CUSTOM_METADATA_1,
      )
    self.assertIsNone(built.bound_metadata_cls)

  def test_from_config_round_trip_reads_the_same_data(self) -> None:
    original = self._build_store(self._create_config())
    rebuilt = self._build_store(original.to_config())

    original.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    original.flush()

    self.assertEqual(
        list(rebuilt.get_trajectories_metadata().keys()),
        [trajectory_testing.METADATA_1.trajectory_id],
    )

  def test_copy_step_omitted_from_to_config(self) -> None:
    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    db_url = f"sqlite:///{db_path}"

    default_store = sql_store.SqlTrajectoryStore(
        run_id="run_default",
        db_url=db_url,
    )
    self.addCleanup(default_store.close)
    self.assertFalse(default_store.copy_step)
    self.assertNotIn("copy_step", default_store.to_config())

    copy_store = sql_store.SqlTrajectoryStore(
        run_id="run_copy",
        db_url=db_url,
        copy_step=True,
    )
    self.addCleanup(copy_store.close)
    self.assertTrue(copy_store.copy_step)
    self.assertNotIn("copy_step", copy_store.to_config())

  @parameterized.named_parameters(
      ("omitted", {}, False),
      ("explicit_false", {"copy_step": False}, False),
      ("explicit_true", {"copy_step": True}, True),
  )
  def test_from_config_parses_valid_copy_step(
      self, extra_config: dict[str, Any], expected_copy_step: bool
  ) -> None:
    config = {**self._create_config(), **extra_config}
    built_store = self._build_store(config)
    self.assertIsInstance(built_store, sql_store.SqlTrajectoryStore)
    assert isinstance(built_store, sql_store.SqlTrajectoryStore)
    self.assertEqual(built_store.copy_step, expected_copy_step)

  def test_add_step_zero_copy_handover_by_default(self) -> None:
    class _UncopyableStep(trajectory_lib.Step):
      """Step subclass that fails if deep copied."""

      EXTENSIONS_KEY: ClassVar[str] = "uncopyable_test"

      def __deepcopy__(
          self, memo: dict[int, Any] | None = None
      ) -> "_UncopyableStep":
        raise AssertionError("step should not be deep copied")

    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    db_url = f"sqlite:///{db_path}"
    default_store = sql_store.SqlTrajectoryStore(
        run_id="run_zero_copy",
        db_url=db_url,
    )
    self.addCleanup(default_store.close)
    step = _UncopyableStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="zero copy turn",
    )
    meta = trajectory_testing.METADATA_1.model_copy(deep=True)

    default_store.add_step(step, meta)
    meta.notes = "mutated_after_add_step"
    default_store.flush()

    recovered = default_store.get_trajectories([meta.trajectory_id])[
        meta.trajectory_id
    ]
    self.assertEqual(recovered.notes, trajectory_testing.METADATA_1.notes)
    self.assertEqual(recovered.steps[0].message, "zero copy turn")

    copy_store = sql_store.SqlTrajectoryStore(
        run_id="run_defensive_copy",
        db_url=db_url,
        copy_step=True,
    )
    self.addCleanup(copy_store.close)
    with self.assertRaisesRegex(
        AssertionError, "step should not be deep copied"
    ):
      copy_store.add_step(step, trajectory_testing.METADATA_1)

  def test_telemetry_records_caller_stalls_and_write_latency(self):
    telemetry = telemetry_testing.RecordingTelemetry()

    sql_s = sql_store.SqlTrajectoryStore(
        run_id="run_otel",
        db_url="sqlite:///:memory:",
        telemetry=telemetry,
    )
    self.addCleanup(sql_s.close)

    sql_s.add_step(trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1)
    sql_s.update_metadata(trajectory_testing.METADATA_1)
    sql_s.update_metrics(
        trajectory_testing.TRAJECTORY_ID_1,
        trajectory_lib.TrajectoryMetrics(extra={"score": 1.0}),
    )
    sql_s.flush()
    sql_s.get_trajectories_metadata([trajectory_testing.TRAJECTORY_ID_1])
    sql_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_1])
    sql_s.get_trajectories_metrics([trajectory_testing.TRAJECTORY_ID_1])
    sql_s.run_exists()
    sql_s.close()

    self.assertEqual(telemetry.caller_ops["enqueue"], 3)
    self.assertEqual(telemetry.caller_ops["flush"], 1)
    self.assertEqual(telemetry.caller_ops["read"], 4)
    self.assertEqual(telemetry.caller_ops["close"], 1)
    self.assertGreaterEqual(telemetry.write_count, 1)
    self.assertEqual(telemetry.tasks_written, 3)
    self.assertGreater(telemetry.bytes_written["step"], 0)
    self.assertGreater(telemetry.bytes_written["metadata"], 0)
    self.assertGreater(telemetry.bytes_written["metrics"], 0)

  def test_telemetry_lost_tasks_counts_sql_batch_operational_error_once(self):
    telemetry = telemetry_testing.RecordingTelemetry()

    engine = db_engine.create_trajectory_engine(
        db_engine.EngineConfig(url="sqlite:///:memory:")
    )
    schema.METADATA.create_all(engine)
    self.addCleanup(engine.dispose)
    writer = _TestAsyncSqlWriter(
        engine=engine,
        batch_mode=True,
        telemetry=telemetry,
    )
    self.addCleanup(writer.close)

    err = sa.exc.OperationalError("INSERT", {}, Exception("database is locked"))
    with mock.patch.object(engine, "begin", side_effect=err):
      with writer.hold_batch():
        writer.enqueue_write(
            run_id="r1",
            metadata=trajectory_testing.METADATA_1,
            step=trajectory_testing.STEP_1_1,
        )
        writer.enqueue_write(
            run_id="r1",
            metadata=trajectory_testing.METADATA_1,
            step=trajectory_testing.make_step(step_id=2),
        )
        writer.enqueue_metrics_write(
            run_id="r1",
            trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
            metrics=trajectory_lib.TrajectoryMetrics(extra={"score": 1.0}),
        )
      writer.flush()

    self.assertEqual(telemetry.lost_tasks["write_error"], 3)
    self.assertEqual(telemetry.tasks_written, 0)


class StoreEntryPointTest(absltest.TestCase):
  """Tests the public `store` entry point and SQL store generic contracts."""

  def test_store_exports_exact_symbols(self) -> None:
    expected = {"SqlTrajectoryStore"}
    self.assertCountEqual(store_module.__all__, expected)
    public_names = {
        name for name in vars(store_module) if not name.startswith("_")
    }
    self.assertEqual(public_names, expected)
    self.assertIs(
        store_module.SqlTrajectoryStore, sql_store.SqlTrajectoryStore
    )

  def test_sql_store_generic_parameters_and_protocols(self) -> None:
    self.assertEqual(
        sql_store.SqlTrajectoryStore.__parameters__,
        (sql_store.MetadataT,),
    )
    self.assertIsNotNone(
        sql_store.SqlTrajectoryStore[
            trajectory_testing.CustomTrajectoryMetadata
        ]
    )
    db_path = os.path.join(self.create_tempdir().full_path, "store.db")
    sql_s = sql_store.SqlTrajectoryStore(
        run_id="run_1",
        db_url=f"sqlite:///{db_path}",
    )
    self.addCleanup(sql_s.close)
    self.assertIsInstance(sql_s, trajectory_client.TrajectoryStore)
    self.assertIsInstance(sql_s, trajectory_client.TrajectoryReader)
    self.assertIsInstance(sql_s, trajectory_client.TrajectoryWriter)


if __name__ == "__main__":
  absltest.main()
