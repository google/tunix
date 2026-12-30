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

"""Unit tests for FileTrajectoryStore file layout and on-disk write behavior."""

from collections.abc import Callable, Iterator, Sequence
import contextlib
import enum
import importlib
import pathlib
import tempfile
import threading
import time
import types
from typing import Any, ClassVar, Final, TypeAlias, cast
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from etils.epath import backend as epath_backend
from etils.epath import gpath as epath_gpath
import pydantic
from tunix.trajectory import async_writer
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import file_store
from tunix.trajectory import store_testing
from tunix.trajectory import telemetry_testing
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing

# How long a file read in the parallel read tests waits for the reads that
# should run at the same time as it.
_CONCURRENT_READ_TIMEOUT_SECONDS: Final[float] = 10.0

# A read method of `FileTrajectoryStore`, called with the store and the IDs of
# the trajectories to read.
_ReadMethod: TypeAlias = Callable[
    [file_store.FileTrajectoryStore[Any], Sequence[str]], dict[str, Any]
]


_FILE_TYPE_NOT_FOUND: Final[int] = 0
_FILE_TYPE_FILE: Final[int] = 2


class _LocalStreamingFs:
  """Minimal pyarrow.fs stub backed by a local temporary directory."""

  def __init__(self, root: pathlib.Path) -> None:
    self._root = root
    self.raise_on_open_input: OSError | None = None
    self.raise_on_get_file_info: Exception | None = None
    self.vanish_on_open_suffix: str | None = None
    self.open_output_stream_calls: list[tuple[str, str | None]] = []
    self.open_input_stream_calls: list[tuple[str, str | None, int | None]] = []
    self.get_file_info_calls: list[str] = []

  def _resolve(self, path: str) -> pathlib.Path:
    return self._root / path.lstrip("/")

  def open_output_stream(
      self, path: str, compression: str | None = None
  ) -> Any:
    self.open_output_stream_calls.append((path, compression))
    target = self._resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.open("wb")

  def open_input_stream(
      self,
      path: str,
      compression: str | None = None,
      buffer_size: int | None = None,
  ) -> Any:
    self.open_input_stream_calls.append((path, compression, buffer_size))
    if self.vanish_on_open_suffix is not None and path.endswith(
        self.vanish_on_open_suffix
    ):
      self._resolve(path).unlink(missing_ok=True)
      raise OSError("Arrow IOError: object not found")
    if self.raise_on_open_input is not None:
      raise self.raise_on_open_input
    return self._resolve(path).open("rb")

  def get_file_info(self, path: str) -> Any:
    self.get_file_info_calls.append(path)
    if self.raise_on_get_file_info is not None:
      raise self.raise_on_get_file_info
    exists = self._resolve(path).is_file()
    file_type = _FILE_TYPE_FILE if exists else _FILE_TYPE_NOT_FOUND
    return types.SimpleNamespace(type=file_type)


class _ListingOnlyFsspecBackend(epath_backend._FileSystemSpecBackend):
  """Minimal fsspec backend delegating to a local root with optional open."""

  def __init__(self, root: pathlib.Path, *, allow_open: bool = False) -> None:
    super().__init__()
    self._root = root
    self.allow_open = allow_open
    self.open_calls: list[tuple[str, str]] = []

  def _to_local_path(self, path: Any) -> pathlib.Path:
    raw = path.as_uri() if hasattr(path, "as_uri") else str(path)
    _, sep, rest = raw.partition("://")
    if sep:
      rel = rest
    else:
      # `epath` normalizes cloud URIs to `/<mount>/<bucket>/...` when invoking
      # backend methods; drop the leading mount segment.
      _, _, rel = raw.lstrip("/").partition("/")
    return self._root / rel.strip("/")

  def exists(self, path: Any) -> bool:
    return self._to_local_path(path).exists()

  def isdir(self, path: Any) -> bool:
    return self._to_local_path(path).is_dir()

  def listdir(self, path: Any) -> list[str]:
    return sorted(p.name for p in self._to_local_path(path).iterdir())

  def open(self, path: Any, mode: str = "r", **kwargs: Any) -> Any:
    if not self.allow_open:
      raise AssertionError(
          f"Unexpected fsspec open({path!r}, {mode!r}) while streaming fs"
          " active."
      )
    local_path = self._to_local_path(path)
    self.open_calls.append((str(local_path), mode))
    if "w" in mode:
      local_path.parent.mkdir(parents=True, exist_ok=True)
    return local_path.open(mode, **kwargs)


def _make_fsspec_path_cls(
    backend: epath_backend._FileSystemSpecBackend,
    uri_example: str = "gs://test-bucket/root",
) -> type[epath.Path]:
  """Constructs an epath.Path class whose instances route to `backend`."""
  base_path_cls: Any = type(epath.Path(uri_example))

  class _FsspecPath(base_path_cls):

    @property
    def _backend(self) -> epath_backend._FileSystemSpecBackend:
      return backend

  return _FsspecPath


def _make_status_os_error(code: int) -> OSError:
  err = OSError(f"status {code}")
  setattr(err, "status", types.SimpleNamespace(code=code))
  return err


class _FakeHttpError(Exception):

  def __init__(self, code: int) -> None:
    super().__init__(f"HTTP {code}")
    self.code = code


class _FakeStatusCodeError(Exception):

  def __init__(self, status_code: int) -> None:
    super().__init__(f"HTTP {status_code}")
    self.status_code = status_code


def _make_tf_error(error_code: int) -> Exception:
  err = Exception(f"tf error_code {error_code}")
  setattr(err, "error_code", error_code)
  return err


class _FakeGrpcStatusCode(enum.Enum):
  PERMISSION_DENIED = (7, "permission_denied")
  UNAVAILABLE = (14, "unavailable")


class _FakeGrpcRpcError(Exception):

  def __init__(self, status_code: _FakeGrpcStatusCode | None) -> None:
    super().__init__("rpc failed")
    self._status_code = status_code

  def code(self) -> _FakeGrpcStatusCode | None:
    return self._status_code


class _FakeAbseilStatusCode(enum.Enum):
  PERMISSION_DENIED = 7
  RESOURCE_EXHAUSTED = 8
  UNAVAILABLE = 14


class _FakeStatusNotOkError(Exception):

  def __init__(
      self, status_code: _FakeAbseilStatusCode, *, raw_code: int
  ) -> None:
    super().__init__("status not ok")
    self.status = types.SimpleNamespace(code=lambda: status_code)
    self.canonical_code = status_code.value
    self.code = raw_code


class _FakeFileError(Exception):

  def __init__(self, msg: str, *, status: Any = None) -> None:
    super().__init__(msg)
    self.status = status


class _FakeRetryError(Exception):

  def __init__(self, cause: BaseException) -> None:
    super().__init__("retry deadline exceeded")
    self.cause = cause


class _NoneCodeTimeoutError(TimeoutError):

  def code(self) -> None:
    return None


class _AbstractCodeTimeoutError(TimeoutError):

  def code(self) -> Any:
    raise NotImplementedError


def _make_chained_error(outer: Exception, cause: BaseException) -> Exception:
  outer.__cause__ = cause
  return outer


def _make_cyclic_cause_error() -> Exception:
  first = _FakeFileError("a")
  second = _FakeFileError("b")
  setattr(first, "cause", second)
  setattr(second, "cause", first)
  return first


class FileTrajectoryReaderTest(store_testing.TrajectoryReaderTestCase):
  """Contract tests for FileTrajectoryStore's TrajectoryReader implementation."""

  # More trajectories than read threads, so that reads finish out of order.
  NUM_MANY_TRAJECTORIES = 3 * file_store._MAX_READ_WORKERS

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
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    file_s = file_store.FileTrajectoryStore(
        root_dir=tmp_dir,
        run_id="test_reader_run",
    )
    self.addCleanup(file_s.close)
    if initial_data:
      for meta, steps in initial_data:
        if not steps:
          file_s.update_metadata(meta)
        for step in steps:
          file_s.add_step(step, meta)
      file_s.flush()
    return file_s


class FileTrajectoryWriterTest(store_testing.TrajectoryWriterTestCase):
  """Contract tests for FileTrajectoryStore's TrajectoryWriter implementation."""

  def _create_reader_and_writer(
      self,
  ) -> tuple[
      trajectory_client.TrajectoryReader, trajectory_client.TrajectoryWriter
  ]:
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    file_s = file_store.FileTrajectoryStore(
        root_dir=tmp_dir,
        run_id="test_writer_run",
    )
    self.addCleanup(file_s.close)
    return file_s, file_s


class FileTrajectoryStoreTest(parameterized.TestCase):
  """Unit tests for FileTrajectoryStore property behavior and extra-file handling."""

  def setUp(self) -> None:
    super().setUp()
    self.tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    self.file_s = file_store.FileTrajectoryStore(root_dir=self.tmp_dir)
    self.addCleanup(self.file_s.close)

  def test_root_dir_without_run_id(self) -> None:
    """Verifies root_dir directly returns base directory when run_id is omitted."""
    self.assertEqual(self.file_s.root_dir, self.tmp_dir)

  def test_exclude_step_arrays_drops_arrays_from_written_steps(self) -> None:
    """Verifies excluded step arrays are not written while others are kept."""
    filtered_s = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        run_id="filtered_run",
        exclude_step_arrays=["tokens", "scores"],
    )
    self.addCleanup(filtered_s.close)
    step = trajectory_testing.CUSTOM_AGENT_STEP_1
    meta = trajectory_testing.CUSTOM_METADATA_1

    filtered_s.add_step(trajectory_testing.CUSTOM_ENV_STEP_0, meta)
    filtered_s.add_step(step, meta)
    filtered_s.flush()

    traj = filtered_s.get_trajectories([meta.trajectory_id])[meta.trajectory_id]
    written_step = traj.steps[1]
    self.assertIsNone(written_step.tokens)
    self.assertIsNone(written_step.scores)
    self.assertEqual(list(written_step.masks), [1, 1])
    # The caller's step is unchanged.
    self.assertIsNotNone(step.tokens)
    self.assertIsNotNone(step.scores)

  def test_exclude_step_arrays_round_trips_through_config(self) -> None:
    """Verifies exclude_step_arrays is restored by from_config/to_config."""
    config = {
        "backend": "file",
        "root_dir": str(self.tmp_dir),
        "run_id": "config_run",
        "exclude_step_arrays": ["logprobs", "assistant_tokens"],
    }

    restored = file_store.FileTrajectoryStore.from_config(config)
    self.addCleanup(restored.close)

    self.assertEqual(
        restored.to_config()["exclude_step_arrays"],
        ["assistant_tokens", "logprobs"],
    )

  def test_to_config_omits_exclude_step_arrays_by_default(self) -> None:
    """Verifies the default config is unchanged when no arrays are excluded."""
    default_s = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="default_run"
    )
    self.addCleanup(default_s.close)

    self.assertNotIn("exclude_step_arrays", default_s.to_config())

  def test_exclude_step_arrays_rejects_unsupported_fields_on_first_write(
      self,
  ) -> None:
    """Verifies unbound stores reject unknown field names on the first write."""
    unbound_s = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, exclude_step_arrays=["message"]
    )
    self.addCleanup(unbound_s.close)

    with self.assertRaisesRegex(ValueError, r"Unsupported.*'message'"):
      unbound_s.add_step(
          trajectory_testing.CUSTOM_ENV_STEP_0,
          trajectory_testing.CUSTOM_METADATA_1,
      )

  def test_exclude_step_arrays_rejects_string(self) -> None:
    """Verifies a bare string fails fast at construction."""
    with self.assertRaisesRegex(TypeError, r"not a string"):
      file_store.FileTrajectoryStore(
          root_dir=self.tmp_dir, exclude_step_arrays="logprobs"
      )

  def test_exclude_step_arrays_with_copy_step_drops_companion_fields(
      self,
  ) -> None:
    """Verifies companion scalars are dropped and copy_step still applies."""
    filtered_s = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        run_id="routing_run",
        copy_step=True,
        exclude_step_arrays=["routing_ids"],
    )
    self.addCleanup(filtered_s.close)
    step = trajectory_testing.CUSTOM_AGENT_STEP_1
    meta = trajectory_testing.CUSTOM_METADATA_1

    filtered_s.add_step(trajectory_testing.CUSTOM_ENV_STEP_0, meta)
    filtered_s.add_step(step, meta)
    filtered_s.flush()

    traj = filtered_s.get_trajectories([meta.trajectory_id])[meta.trajectory_id]
    written_step = traj.steps[1]
    self.assertIsNone(written_step.routing_ids)
    self.assertIsNone(written_step.routing_start)
    self.assertIsNone(written_step.routing_count)
    self.assertEqual(list(written_step.tokens), list(step.tokens))
    self.assertIsNotNone(step.routing_ids)

  def test_root_dir_with_run_id(self) -> None:
    """Verifies root_dir is scoped under root_dir / run_id when run_id is provided."""
    file_s_with_run = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        run_id="my_run_123",
    )
    self.assertEqual(file_s_with_run.root_dir, self.tmp_dir / "my_run_123")

  def test_run_exists_without_run_id_raises(self) -> None:
    """Verifies a store without a run_id has no run directory to check."""
    with self.assertRaisesRegex(ValueError, r"without a run_id"):
      self.file_s.run_exists()

  def test_run_exists_is_false_for_unwritten_sibling_run(self) -> None:
    """Verifies writing one run does not make another run under root exist."""
    written = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="run_1"
    )
    self.addCleanup(written.close)
    written.add_step(trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1)
    written.flush()
    sibling = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="run_2"
    )
    self.addCleanup(sibling.close)

    self.assertTrue(written.run_exists())
    self.assertFalse(sibling.run_exists())

  def test_run_exists_is_false_when_run_path_is_a_file(self) -> None:
    """Verifies a regular file named like the run is not reported as the run."""
    (self.tmp_dir / "not_a_run").write_text("unrelated")
    file_s = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="not_a_run"
    )
    self.addCleanup(file_s.close)

    self.assertFalse(file_s.run_exists())

  def test_skips_unrelated_directories_and_files_in_root_dir(self) -> None:
    """Verifies unrelated root files and non-trajectory directories are skipped during metadata listing."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.file_s.flush()

    # Create non-trajectory files and directories in root_dir.
    (self.file_s.root_dir / "README.md").write_text("Documentation")
    (self.file_s.root_dir / "tb_logs").mkdir()
    (self.file_s.root_dir / ".git").mkdir()

    # Verify only valid trajectory metadata is returned.
    metas = self.file_s.get_trajectories_metadata()
    self.assertEqual(
        metas,
        {trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.METADATA_1},
    )

  def test_get_trajectories_metadata_lists_in_sorted_order(self) -> None:
    """Verifies trajectories are listed in deterministic natural sorted ID order."""
    meta_10 = trajectory_testing.METADATA_1.model_copy(
        update={"trajectory_id": "traj_10_g0"}
    )
    meta_2 = trajectory_testing.METADATA_1.model_copy(
        update={"trajectory_id": "traj_2_g0"}
    )
    meta_1 = trajectory_testing.METADATA_1.model_copy(
        update={"trajectory_id": "traj_1_g0"}
    )
    self.file_s.update_metadata(meta_10)
    self.file_s.update_metadata(meta_1)
    self.file_s.update_metadata(meta_2)
    self.file_s.flush()

    metas = self.file_s.get_trajectories_metadata()
    self.assertEqual(
        list(metas.keys()),
        ["traj_1_g0", "traj_2_g0", "traj_10_g0"],
    )
    self.assertEqual(
        [m.trajectory_id for m in metas.values()],
        ["traj_1_g0", "traj_2_g0", "traj_10_g0"],
    )

  def test_natural_sort_key(self) -> None:
    """Verifies natural sort key handles non-zero-padded numeric components."""
    unsorted = ["traj_10_g0", "traj_2_g0", "traj_1_g0", "traj_100_g0"]
    self.assertEqual(
        sorted(unsorted, key=file_store._natural_sort_key),
        ["traj_1_g0", "traj_2_g0", "traj_10_g0", "traj_100_g0"],
    )

  def test_skips_files_matching_trajectory_dir_prefix(self) -> None:
    """Verifies files matching the trajectory directory prefix are skipped during metadata listing."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.file_s.flush()

    # Create a regular file whose name matches the trajectory directory prefix.
    file_name = f"{file_store._TRAJECTORY_DIR_PREFIX}_notes.txt"
    (self.file_s.root_dir / file_name).write_text("Notes file")

    metas = self.file_s.get_trajectories_metadata()
    self.assertEqual(
        metas,
        {trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.METADATA_1},
    )

  def test_skips_unrelated_files_in_trajectory_dir(self) -> None:
    """Verifies unrelated files inside a trajectory directory are skipped during trajectory loading."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.file_s.flush()

    # Simulate non-trajectory files placed inside the trajectory directory.
    traj_dir = self.file_s.get_trajectory_dir(
        trajectory_testing.TRAJECTORY_ID_1
    )
    (traj_dir / "worker_log.txt").write_text("Worker execution details")
    (traj_dir / "lock_file.tmp").write_text("LOCK")

    # Verify trajectory loading ignores unrelated files.
    traj = self.file_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_1])[
        trajectory_testing.TRAJECTORY_ID_1
    ]
    self.assertEqual(traj, trajectory_testing.TRAJECTORY_1)

  def test_missing_metadata_in_trajectory_dir_raises_error(self) -> None:
    """Verifies missing metadata.json in a trajectory directory raises error."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.file_s.flush()
    meta_path = self.file_s.get_trajectory_metadata_path(
        trajectory_testing.TRAJECTORY_ID_1
    )
    meta_path.unlink()

    with self.assertRaises(trajectory_client.TrajectoryMetadataNotFoundError):
      self.file_s.get_trajectories_metadata()

  def test_get_trajectories_metadata_reads_files_in_parallel(self) -> None:
    """Verifies the metadata files of several trajectories are read at once."""
    self.file_s.update_metadata(trajectory_testing.METADATA_1)
    self.file_s.update_metadata(trajectory_testing.METADATA_2)
    self.file_s.flush()
    # Each read waits for the other one to start, so reading the files one at a
    # time breaks the barrier.
    both_reads_started = threading.Event()
    barrier = threading.Barrier(
        2,
        action=both_reads_started.set,
        timeout=_CONCURRENT_READ_TIMEOUT_SECONDS,
    )
    path_cls = type(self.tmp_dir)
    orig_read_text = path_cls.read_text

    def read_text_once_both_reads_start(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> str:
      barrier.wait()
      return orig_read_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_text",
        autospec=True,
        side_effect=read_text_once_both_reads_start,
    ):
      metas = self.file_s.get_trajectories_metadata()

    self.assertTrue(both_reads_started.is_set())
    self.assertEqual(
        metas,
        {
            trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.METADATA_1,
            trajectory_testing.TRAJECTORY_ID_2: trajectory_testing.METADATA_2,
        },
    )

  def test_get_trajectories_reads_trajectories_in_parallel(self) -> None:
    """Verifies different trajectories are read at the same time."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    for step in trajectory_testing.TRAJECTORY_2.steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_2)
    self.file_s.flush()
    meta_paths = {
        self.file_s.get_trajectory_metadata_path(
            trajectory_testing.TRAJECTORY_ID_1
        ),
        self.file_s.get_trajectory_metadata_path(
            trajectory_testing.TRAJECTORY_ID_2
        ),
    }
    # Each metadata read waits for the other one to start, so reading the
    # trajectories one at a time breaks the barrier.
    both_metadata_reads_started = threading.Event()
    barrier = threading.Barrier(
        2,
        action=both_metadata_reads_started.set,
        timeout=_CONCURRENT_READ_TIMEOUT_SECONDS,
    )
    path_cls = type(self.tmp_dir)
    orig_read_text = path_cls.read_text

    def read_text_once_both_metadata_reads_start(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> str:
      if path_self in meta_paths:
        barrier.wait()
      return orig_read_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_text",
        autospec=True,
        side_effect=read_text_once_both_metadata_reads_start,
    ):
      trajs = self.file_s.get_trajectories([
          trajectory_testing.TRAJECTORY_ID_1,
          trajectory_testing.TRAJECTORY_ID_2,
      ])

    self.assertTrue(both_metadata_reads_started.is_set())
    self.assertEqual(
        trajs,
        {
            trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.TRAJECTORY_1,
            trajectory_testing.TRAJECTORY_ID_2: trajectory_testing.TRAJECTORY_2,
        },
    )
    self.assertEqual(
        list(trajs.keys()),
        [
            trajectory_testing.TRAJECTORY_ID_1,
            trajectory_testing.TRAJECTORY_ID_2,
        ],
    )

  def test_get_trajectories_reads_step_files_in_parallel(self) -> None:
    """Verifies the step files of a trajectory are read at the same time."""
    for step in trajectory_testing.TRAJECTORY_2.steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_2)
      self.file_s.flush()
    # Each step read waits for all of them to start, so reading the steps one at
    # a time breaks the barrier. Passing it needs a read thread for each step.
    # Only step files are read as bytes, so the metadata read does not wait.
    all_step_reads_started = threading.Event()
    barrier = threading.Barrier(
        len(trajectory_testing.TRAJECTORY_2.steps),
        action=all_step_reads_started.set,
        timeout=_CONCURRENT_READ_TIMEOUT_SECONDS,
    )
    path_cls = type(self.tmp_dir)
    orig_read_bytes = path_cls.read_bytes

    def read_bytes_once_all_step_reads_start(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> bytes:
      barrier.wait()
      return orig_read_bytes(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_bytes",
        autospec=True,
        spec_set=True,
        side_effect=read_bytes_once_all_step_reads_start,
    ):
      trajs = self.file_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_2])

    self.assertTrue(all_step_reads_started.is_set())
    self.assertEqual(
        trajs,
        {trajectory_testing.TRAJECTORY_ID_2: trajectory_testing.TRAJECTORY_2},
    )

  def test_get_trajectories_reads_every_id_of_an_iterator(self) -> None:
    """Verifies all trajectories are read for IDs given as an iterator."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    for step in trajectory_testing.TRAJECTORY_2.steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_2)
    self.file_s.flush()
    # Iterators, which can be iterated over only once, work as well as the
    # sequences that the signature asks for.
    trajectory_ids = cast(
        Sequence[str],
        iter([
            trajectory_testing.TRAJECTORY_ID_1,
            trajectory_testing.TRAJECTORY_ID_2,
        ]),
    )

    trajs = self.file_s.get_trajectories(trajectory_ids)

    self.assertEqual(
        trajs,
        {
            trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.TRAJECTORY_1,
            trajectory_testing.TRAJECTORY_ID_2: trajectory_testing.TRAJECTORY_2,
        },
    )
    self.assertEqual(
        list(trajs.keys()),
        [
            trajectory_testing.TRAJECTORY_ID_1,
            trajectory_testing.TRAJECTORY_ID_2,
        ],
    )

  def test_get_trajectories_metadata_reads_every_id_of_an_iterator(
      self,
  ) -> None:
    """Verifies metadata of all trajectories is read for IDs in an iterator."""
    self.file_s.update_metadata(trajectory_testing.METADATA_1)
    self.file_s.update_metadata(trajectory_testing.METADATA_2)
    self.file_s.flush()
    # Iterators, which can be iterated over only once, work as well as the
    # sequences that the signature asks for.
    trajectory_ids = cast(
        Sequence[str],
        iter([
            trajectory_testing.TRAJECTORY_ID_1,
            trajectory_testing.TRAJECTORY_ID_2,
        ]),
    )

    metas = self.file_s.get_trajectories_metadata(trajectory_ids)

    self.assertEqual(
        metas,
        {
            trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.METADATA_1,
            trajectory_testing.TRAJECTORY_ID_2: trajectory_testing.METADATA_2,
        },
    )
    self.assertEqual(
        list(metas.keys()),
        [
            trajectory_testing.TRAJECTORY_ID_1,
            trajectory_testing.TRAJECTORY_ID_2,
        ],
    )

  @parameterized.named_parameters(
      ("get_trajectories", file_store.FileTrajectoryStore.get_trajectories),
      (
          "get_trajectories_metadata",
          file_store.FileTrajectoryStore.get_trajectories_metadata,
      ),
  )
  def test_max_read_workers_raises_how_many_files_are_read_at_once(
      self, read_method: _ReadMethod
  ) -> None:
    """Verifies a read call can read more files at once than by default."""
    num_files = file_store._MAX_READ_WORKERS + 1
    trajectory_ids = [f"t{i}" for i in range(num_files)]
    writer = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="wide_run"
    )
    self.addCleanup(writer.close)
    for trajectory_id in trajectory_ids:
      writer.update_metadata(
          trajectory_testing.METADATA_1.model_copy(
              update={"trajectory_id": trajectory_id}
          )
      )
    writer.flush()
    reader = file_store.FileTrajectoryStore.from_config({
        "backend": "file",
        "root_dir": str(self.tmp_dir),
        "run_id": "wide_run",
        "max_read_workers": num_files,
    })
    self.addCleanup(reader.close)
    # Each metadata read waits for all of them to start, so reading fewer files
    # at once breaks the barrier.
    barrier = threading.Barrier(
        num_files, timeout=_CONCURRENT_READ_TIMEOUT_SECONDS
    )
    path_cls = type(self.tmp_dir)
    orig_read_text = path_cls.read_text

    def read_text_once_all_reads_start(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> str:
      barrier.wait()
      return orig_read_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_text",
        autospec=True,
        side_effect=read_text_once_all_reads_start,
    ):
      results = read_method(reader, trajectory_ids)

    self.assertEqual(list(results), trajectory_ids)

  @parameterized.named_parameters(
      (
          "get_trajectories",
          file_store.FileTrajectoryStore.get_trajectories,
          trajectory_client.TrajectoryNotFoundError,
      ),
      (
          "get_trajectories_metadata",
          file_store.FileTrajectoryStore.get_trajectories_metadata,
          trajectory_client.TrajectoryMetadataNotFoundError,
      ),
  )
  def test_missing_ids_raise_error_for_first_missing_id(
      self, read_method: _ReadMethod, expected_error: type[KeyError]
  ) -> None:
    """Verifies the error names the first missing ID, even if found last."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.file_s.flush()
    first_missing_meta_path = self.file_s.get_trajectory_metadata_path(
        "missing_1"
    )
    second_missing_meta_path = self.file_s.get_trajectory_metadata_path(
        "missing_2"
    )
    second_missing_checked = threading.Event()
    path_cls = type(self.tmp_dir)
    orig_read_text = path_cls.read_text

    def read_text_checking_first_missing_last(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> str:
      # Reporting whichever ID is found missing first would report missing_2.
      if path_self == first_missing_meta_path:
        second_missing_checked.wait(timeout=_CONCURRENT_READ_TIMEOUT_SECONDS)
      try:
        return orig_read_text(path_self, *args, **kwargs)
      finally:
        if path_self == second_missing_meta_path:
          second_missing_checked.set()

    with mock.patch.object(
        path_cls,
        "read_text",
        autospec=True,
        side_effect=read_text_checking_first_missing_last,
    ):
      with self.assertRaisesRegex(expected_error, "'missing_1'"):
        read_method(
            self.file_s,
            [trajectory_testing.TRAJECTORY_ID_1, "missing_1", "missing_2"],
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="unparsable_step_first",
          trajectory_ids=[trajectory_testing.TRAJECTORY_ID_2, "missing"],
          expected_error=pydantic.ValidationError,
      ),
      dict(
          testcase_name="missing_first",
          trajectory_ids=["missing", trajectory_testing.TRAJECTORY_ID_2],
          expected_error=trajectory_client.TrajectoryNotFoundError,
      ),
  )
  def test_get_trajectories_raises_error_of_first_failing_trajectory(
      self, trajectory_ids: list[str], expected_error: type[Exception]
  ) -> None:
    """Verifies the error raised is that of the first failing trajectory."""
    for step in trajectory_testing.TRAJECTORY_2.steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_2)
    self.file_s.flush()
    self.file_s.get_step_path(trajectory_testing.TRAJECTORY_ID_2, 3).write_text(
        "{"
    )

    with self.assertRaises(expected_error):
      self.file_s.get_trajectories(trajectory_ids)

  def test_get_trajectories_reports_missing_metadata_before_unparsable_step(
      self,
  ) -> None:
    """Verifies missing metadata is reported rather than an unparsable step."""
    for step in trajectory_testing.TRAJECTORY_2.steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_2)
    self.file_s.flush()
    self.file_s.get_step_path(trajectory_testing.TRAJECTORY_ID_2, 3).write_text(
        "{"
    )
    self.file_s.get_trajectory_metadata_path(
        trajectory_testing.TRAJECTORY_ID_2
    ).unlink()

    with self.assertRaises(trajectory_client.TrajectoryNotFoundError):
      self.file_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_2])

  def test_get_trajectories_with_unparsable_step_file_raises_error(
      self,
  ) -> None:
    """Verifies a step file that fails to parse fails the read."""
    for step in trajectory_testing.TRAJECTORY_2.steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_2)
    self.file_s.flush()
    self.file_s.get_step_path(trajectory_testing.TRAJECTORY_ID_2, 3).write_text(
        "{"
    )

    with self.assertRaises(pydantic.ValidationError):
      self.file_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_2])

  def test_get_trajectories_metadata_with_unparsable_file_raises_error(
      self,
  ) -> None:
    """Verifies a metadata file that fails to parse fails the read."""
    self.file_s.update_metadata(trajectory_testing.METADATA_1)
    self.file_s.update_metadata(trajectory_testing.METADATA_2)
    self.file_s.flush()
    self.file_s.get_trajectory_metadata_path(
        trajectory_testing.TRAJECTORY_ID_2
    ).write_text("{")

    with self.assertRaises(pydantic.ValidationError):
      self.file_s.get_trajectories_metadata()

  def test_get_trajectories_with_step_read_error_raises_it(self) -> None:
    """Verifies an error reading a step file fails the read with that error."""
    for step in trajectory_testing.TRAJECTORY_2.steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_2)
      self.file_s.flush()
    failing_path = self.file_s.get_step_path(
        trajectory_testing.TRAJECTORY_ID_2, 3
    )
    path_cls = type(self.tmp_dir)
    orig_read_bytes = path_cls.read_bytes

    def read_bytes_failing_for_one_step(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> bytes:
      if path_self == failing_path:
        raise OSError("disk error")
      return orig_read_bytes(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_bytes",
        autospec=True,
        spec_set=True,
        side_effect=read_bytes_failing_for_one_step,
    ):
      with self.assertRaisesRegex(OSError, "disk error"):
        self.file_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_2])
      with self.assertRaisesRegex(OSError, "disk error"):
        self.file_s.get_trajectories(
            [trajectory_testing.TRAJECTORY_ID_2], strict=False
        )

  def test_get_trajectories_strict_false_clips_at_unparsable_step_file(
      self,
  ) -> None:
    """Verifies strict=False clips at a corrupt .json step file without mutating disk."""
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="corrupt_json_traj",
        session_id="sess_corrupt_json",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=10.0,
        extra={"lineage": "v1"},
    )
    step_1 = trajectory_testing.make_step(step_id=1, message="step 1")
    step_2 = trajectory_testing.make_step(step_id=2, message="step 2")
    step_3 = trajectory_testing.make_step(step_id=3, message="step 3")
    self.file_s.add_step(step_1, meta)
    self.file_s.add_step(step_2, meta)
    self.file_s.add_step(step_3, meta)
    self.file_s.flush()
    self.file_s.get_step_path("corrupt_json_traj", 2).write_text("{")

    trajs = self.file_s.get_trajectories(["corrupt_json_traj"], strict=False)

    traj = trajs["corrupt_json_traj"]
    self.assertIsInstance(traj, trajectory_testing.CustomTrajectory)
    self.assertEqual([s.step_id for s in traj.steps], [0])
    self.assertEqual([s.message for s in traj.steps], ["step 1"])
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)
    self.assertEqual(traj.extra, {"lineage": "v1"})
    # Storage remains unmutated on disk.
    saved_meta = self.file_s.get_trajectories_metadata(["corrupt_json_traj"])[
        "corrupt_json_traj"
    ]
    self.assertEqual(saved_meta.status, "SUCCEEDED")
    self.assertEqual(saved_meta.total_reward, 10.0)

  def test_get_trajectories_strict_false_salvages_valid_prefix_from_jsonl_chunk(
      self,
  ) -> None:
    """Verifies strict=False salvages valid lines from corrupt or empty .jsonl chunks."""
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="corrupt_chunk_traj",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=5.0,
    )
    self.file_s.update_metadata(meta)
    self.file_s.flush()
    step_1 = trajectory_testing.make_step(step_id=1, message="chunk step 1")
    step_2 = trajectory_testing.make_step(step_id=2, message="chunk step 2")
    chunk_path = self.file_s.get_steps_chunk_path("corrupt_chunk_traj", 1, 3)
    chunk_path.write_text(
        "\n".join([
            step_1.to_atif_step().model_dump_json(exclude_none=True),
            step_2.to_atif_step().model_dump_json(exclude_none=True),
            "{corrupt_trailing_line",
        ])
    )

    with self.assertRaises(pydantic.ValidationError):
      self.file_s.get_trajectories(["corrupt_chunk_traj"], strict=True)

    traj = self.file_s.get_trajectories(["corrupt_chunk_traj"], strict=False)[
        "corrupt_chunk_traj"
    ]
    self.assertEqual([s.step_id for s in traj.steps], [0, 1])
    self.assertEqual(
        [s.message for s in traj.steps], ["chunk step 1", "chunk step 2"]
    )
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)

    chunk_path.write_text("   \n")
    with self.assertRaises(pydantic.ValidationError):
      self.file_s.get_trajectories(["corrupt_chunk_traj"], strict=True)
    empty_chunk_traj = self.file_s.get_trajectories(
        ["corrupt_chunk_traj"], strict=False
    )["corrupt_chunk_traj"]
    self.assertEmpty(empty_chunk_traj.steps)
    self.assertIsNone(empty_chunk_traj.status)
    self.assertIsNone(empty_chunk_traj.total_reward)

  def test_get_trajectories_strict_false_corrupt_revision_evicts_chunk_step(
      self,
  ) -> None:
    """Verifies a corrupt step_XXXXXX.json revision evicts the stale chunk step."""
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="corrupt_revision_traj",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=8.0,
    )
    self.file_s.update_metadata(meta)
    self.file_s.flush()
    steps = [
        trajectory_testing.make_step(step_id=1, message="chunk 1"),
        trajectory_testing.make_step(step_id=2, message="stale chunk 2"),
        trajectory_testing.make_step(step_id=3, message="chunk 3"),
    ]
    self.file_s.get_steps_chunk_path("corrupt_revision_traj", 1, 3).write_text(
        "\n".join(
            s.to_atif_step().model_dump_json(exclude_none=True) for s in steps
        )
    )
    self.file_s.get_step_path("corrupt_revision_traj", 2).write_text("{")

    traj = self.file_s.get_trajectories(
        ["corrupt_revision_traj"], strict=False
    )["corrupt_revision_traj"]

    self.assertEqual([s.step_id for s in traj.steps], [0])
    self.assertEqual([s.message for s in traj.steps], ["chunk 1"])
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)

  def test_get_trajectories_strict_false_missing_revision_evicts_chunk_step(
      self,
  ) -> None:
    """Verifies a revision file gone after listing evicts its chunk step."""
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="missing_revision_traj",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=8.0,
    )
    self.file_s.update_metadata(meta)
    self.file_s.flush()
    steps = [
        trajectory_testing.make_step(step_id=1, message="chunk 1"),
        trajectory_testing.make_step(step_id=2, message="stale chunk 2"),
        trajectory_testing.make_step(step_id=3, message="chunk 3"),
    ]
    self.file_s.get_steps_chunk_path("missing_revision_traj", 1, 3).write_text(
        "\n".join(s.model_dump_json(exclude_none=True) for s in steps)
    )
    revision_path = self.file_s.get_step_path("missing_revision_traj", 2)
    revision_path.write_text(steps[1].model_dump_json(exclude_none=True))
    path_cls = type(self.tmp_dir)
    orig_read_bytes = path_cls.read_bytes

    def read_bytes_missing_the_revision(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> bytes:
      # The revision file is listed, then deleted before it is read.
      if path_self == revision_path:
        raise FileNotFoundError(str(path_self))
      return orig_read_bytes(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_bytes",
        autospec=True,
        spec_set=True,
        side_effect=read_bytes_missing_the_revision,
    ):
      with self.assertRaises(FileNotFoundError):
        self.file_s.get_trajectories(["missing_revision_traj"], strict=True)
      traj = self.file_s.get_trajectories(
          ["missing_revision_traj"], strict=False
      )["missing_revision_traj"]

    self.assertEqual([s.message for s in traj.steps], ["chunk 1"])
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)

  def test_get_trajectories_strict_false_missing_last_step_file_clears_outcome(
      self,
  ) -> None:
    """Verifies a last step file gone after listing clears the outcome."""
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="missing_tail_traj",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=8.0,
    )
    for step_id in (1, 2, 3):
      self.file_s.add_step(
          trajectory_testing.make_step(
              step_id=step_id, message=f"step {step_id}"
          ),
          meta,
      )
      self.file_s.flush()
    last_step_path = self.file_s.get_step_path("missing_tail_traj", 3)
    path_cls = type(self.tmp_dir)
    orig_read_bytes = path_cls.read_bytes

    def read_bytes_missing_the_last_step(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> bytes:
      # The last step file is listed, then deleted before it is read.
      if path_self == last_step_path:
        raise FileNotFoundError(str(path_self))
      return orig_read_bytes(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_bytes",
        autospec=True,
        spec_set=True,
        side_effect=read_bytes_missing_the_last_step,
    ):
      traj = self.file_s.get_trajectories(["missing_tail_traj"], strict=False)[
          "missing_tail_traj"
      ]

    # The two remaining steps are contiguous, so only the lost-step signal
    # tells the trajectory that it is not complete.
    self.assertEqual([s.message for s in traj.steps], ["step 1", "step 2"])
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)

  def test_get_trajectories_with_step_file_torn_inside_multibyte_character(
      self,
  ) -> None:
    """Verifies a step file cut inside a UTF-8 character is a corrupt step."""
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="torn_json_traj",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=10.0,
    )
    self.file_s.add_step(
        trajectory_testing.make_step(step_id=1, message="step 1"), meta
    )
    self.file_s.flush()
    self.file_s.add_step(
        trajectory_testing.make_step(step_id=2, message="step 2"), meta
    )
    self.file_s.flush()
    self.file_s.add_step(
        trajectory_testing.make_step(step_id=3, message="caf\u00e9"), meta
    )
    self.file_s.flush()
    step_3_path = self.file_s.get_step_path("torn_json_traj", 3)
    step_3_bytes = step_3_path.read_bytes()
    # U+00E9 is the two bytes C3 A9 in UTF-8. Keeps only the first one, as a
    # write interrupted mid-character leaves the file.
    step_3_path.write_bytes(step_3_bytes[: step_3_bytes.index(b"\xc3\xa9") + 1])

    with self.assertRaises(pydantic.ValidationError):
      self.file_s.get_trajectories(["torn_json_traj"], strict=True)

    traj = self.file_s.get_trajectories(["torn_json_traj"], strict=False)[
        "torn_json_traj"
    ]
    self.assertEqual([s.message for s in traj.steps], ["step 1", "step 2"])
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)

  def test_get_trajectories_strict_false_salvages_jsonl_lines_before_torn_character(
      self,
  ) -> None:
    """Verifies strict=False keeps chunk lines before a torn UTF-8 character."""
    meta = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="torn_chunk_traj",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=5.0,
    )
    self.file_s.update_metadata(meta)
    self.file_s.flush()
    line_1, line_2, line_3 = (
        trajectory_testing.make_step(step_id=step_id, message=message)
        .model_dump_json(exclude_none=True)
        .encode()
        for step_id, message in (
            (1, "chunk step 1"),
            (2, "chunk step 2"),
            (3, "caf\u00e9"),
        )
    )
    # U+00E9 is the two bytes C3 A9 in UTF-8. Keeps only the first one on the
    # last line.
    torn_line_3 = line_3[: line_3.index(b"\xc3\xa9") + 1]
    self.file_s.get_steps_chunk_path("torn_chunk_traj", 1, 3).write_bytes(
        b"\n".join([line_1, line_2, torn_line_3])
    )

    with self.assertRaises(pydantic.ValidationError):
      self.file_s.get_trajectories(["torn_chunk_traj"], strict=True)

    traj = self.file_s.get_trajectories(["torn_chunk_traj"], strict=False)[
        "torn_chunk_traj"
    ]

    self.assertEqual(
        [s.message for s in traj.steps], ["chunk step 1", "chunk step 2"]
    )
    self.assertIsNone(traj.status)
    self.assertIsNone(traj.total_reward)

  def test_get_trajectories_reads_jsonl_step_with_unicode_line_boundaries(
      self,
  ) -> None:
    """Verifies a chunk line is not split at line boundaries inside a string."""
    self.file_s.update_metadata(trajectory_testing.METADATA_1)
    self.file_s.flush()
    # JSON leaves these three characters unescaped, and `str.splitlines()`
    # treats each of them as a line boundary.
    message = "line separator\u2028paragraph separator\u2029next line\x85end"
    self.file_s.get_steps_chunk_path(
        trajectory_testing.TRAJECTORY_ID_1, 1, 1
    ).write_text(
        trajectory_testing.make_step(
            step_id=1, message=message
        ).model_dump_json(exclude_none=True)
    )

    traj = self.file_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_1])[
        trajectory_testing.TRAJECTORY_ID_1
    ]

    self.assertEqual([s.message for s in traj.steps], [message])

  def test_get_trajectories_metadata_with_read_error_raises_it(self) -> None:
    """Verifies an error reading a metadata file fails the read with it."""
    self.file_s.update_metadata(trajectory_testing.METADATA_1)
    self.file_s.update_metadata(trajectory_testing.METADATA_2)
    self.file_s.flush()
    failing_path = self.file_s.get_trajectory_metadata_path(
        trajectory_testing.TRAJECTORY_ID_2
    )
    path_cls = type(self.tmp_dir)
    orig_read_text = path_cls.read_text

    def read_text_failing_for_one_file(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> str:
      if path_self == failing_path:
        raise OSError("disk error")
      return orig_read_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "read_text",
        autospec=True,
        side_effect=read_text_failing_for_one_file,
    ):
      with self.assertRaisesRegex(OSError, "disk error"):
        self.file_s.get_trajectories_metadata()

  def test_failed_read_waits_for_running_reads(self) -> None:
    """Verifies no read thread is left running once a read call has failed."""
    self.file_s.update_metadata(trajectory_testing.METADATA_1)
    self.file_s.flush()
    missing_meta_path = self.file_s.get_trajectory_metadata_path("missing")
    metadata_read_started = threading.Event()
    path_cls = type(self.tmp_dir)
    orig_read_text = path_cls.read_text

    def read_text_slowly(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> str:
      # Reports the missing ID while the other metadata file is being read.
      if path_self == missing_meta_path:
        metadata_read_started.wait(timeout=_CONCURRENT_READ_TIMEOUT_SECONDS)
        return orig_read_text(path_self, *args, **kwargs)
      metadata_read_started.set()
      time.sleep(0.1)
      return orig_read_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls, "read_text", autospec=True, side_effect=read_text_slowly
    ):
      with self.assertRaises(trajectory_client.TrajectoryMetadataNotFoundError):
        self.file_s.get_trajectories_metadata(
            ["missing", trajectory_testing.TRAJECTORY_ID_1]
        )

    self.assertTrue(metadata_read_started.is_set())
    self.assertEmpty([
        thread.name
        for thread in threading.enumerate()
        if thread.name.startswith(file_store._READ_THREAD_NAME_PREFIX)
    ])

  @parameterized.named_parameters(
      ("with_slash", "traj/1001"),
      ("with_dot", "traj.1001"),
      ("with_space", "traj 1001"),
      ("with_colon", "traj:1001"),
      ("empty", ""),
      ("none", None),
  )
  def test_rejects_invalid_trajectory_id(
      self, bad_trajectory_id: str | None
  ) -> None:
    """Verifies add_step, update_metadata, and helper reject invalid trajectory_ids."""
    meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id=bad_trajectory_id,
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
    )

    with self.subTest("add_step"):
      with self.assertRaises(ValueError):
        self.file_s.add_step(trajectory_testing.STEP_1_1, meta)

    with self.subTest("update_metadata"):
      with self.assertRaises(ValueError):
        self.file_s.update_metadata(meta)

    with self.subTest("_validate_trajectory_id"):
      with self.assertRaises(ValueError):
        file_store._validate_trajectory_id(bad_trajectory_id)

  def test_validate_trajectory_id_valid(self) -> None:
    """Verifies _validate_trajectory_id returns valid trajectory_ids unchanged."""
    self.assertEqual(
        file_store._validate_trajectory_id("traj-100_A1"), "traj-100_A1"
    )

  def test_add_step_and_get_trajectory_id_with_allowed_characters(self) -> None:
    """Verifies ids with hyphens/underscores are written and read back."""
    traj_id = "traj-100_A1"
    meta = trajectory_testing.METADATA_1.model_copy(
        update={"trajectory_id": traj_id}
    )
    self.file_s.add_step(trajectory_testing.STEP_1_1, meta)
    self.file_s.flush()

    recovered_traj = self.file_s.get_trajectories([traj_id])[traj_id]
    expected_traj = trajectory_testing.TRAJECTORY_1.model_copy(
        update={"trajectory_id": traj_id}
    )
    self.assertEqual(recovered_traj, expected_traj)

  def test_snapshot_on_enqueue_isolates_metadata_mutation(self) -> None:
    """Verifies metadata mutation after enqueue does not alter saved file."""
    meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_snapshot_meta",
        agent=trajectory_lib.Agent(name="agent_v1", version="1.0"),
        extra={"status": "INITIAL"},
    )
    self.file_s.add_step(trajectory_testing.STEP_1_1, meta)
    # Mutate the caller's metadata dictionary after enqueue.
    meta_extra = meta.extra
    self.assertIsNotNone(meta_extra)
    meta_extra["status"] = "MUTATED_AFTER_ENQUEUE"
    self.file_s.flush()

    meta_path = self.file_s.get_trajectory_metadata_path("traj_snapshot_meta")
    saved_meta = trajectory_lib.TrajectoryMetadata.model_validate_json(
        meta_path.read_text()
    )
    self.assertEqual(saved_meta.extra, {"status": "INITIAL"})

  def test_snapshot_on_enqueue_isolates_step_mutation(self) -> None:
    """Verifies step mutation after enqueue does not alter saved file."""
    file_s_copy = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="copy_run", copy_step=True
    )
    self.addCleanup(file_s_copy.close)
    step = trajectory_lib.Step(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Initial message",
        extra={"notes": "initial note"},
    )
    file_s_copy.add_step(step, trajectory_testing.METADATA_1)
    # Mutate the caller's step object after enqueue.
    step_extra = step.extra
    self.assertIsNotNone(step_extra)
    step_extra["notes"] = "MUTATED_AFTER_ENQUEUE"
    file_s_copy.flush()

    step_path = file_s_copy.get_step_path(
        trajectory_testing.TRAJECTORY_ID_1, step_id=1
    )
    saved_step = trajectory_lib.Step.model_validate_json(step_path.read_text())
    self.assertEqual(saved_step.extra, {"notes": "initial note"})

  @parameterized.named_parameters(
      (
          "agent_step",
          trajectory_testing.CustomAgentStep(
              step_id=0,
              source=trajectory_lib.Source.AGENT,
              message="agent turn",
              version=7,
          ),
      ),
      (
          "env_step",
          trajectory_testing.CustomEnvStep(
              step_id=0,
              source=trajectory_lib.Source.USER,
              message="env turn",
              reward=1.0,
          ),
      ),
  )
  def test_custom_step_filename_matches_projected_atif_step_id(
      self, step: trajectory_lib.Step
  ) -> None:
    """Verifies 0-indexed steps are written to their 1-indexed ATIF path."""
    self.file_s.add_step(step, trajectory_testing.METADATA_1)
    self.file_s.flush()

    traj_id = trajectory_testing.TRAJECTORY_ID_1
    atif_step_path = self.file_s.get_step_path(traj_id, step_id=1)
    self.assertTrue(atif_step_path.exists())
    self.assertFalse(self.file_s.get_step_path(traj_id, step_id=0).exists())
    saved_step = trajectory_lib.Step.model_validate_json(
        atif_step_path.read_text()
    )
    self.assertEqual(saved_step.step_id, 1)

  def test_custom_step_sequence_writes_distinct_offset_files(self) -> None:
    """Verifies a mixed step sequence maps each step_id to step_id + 1."""
    steps = [
        trajectory_testing.CustomEnvStep(
            step_id=0, source=trajectory_lib.Source.USER, message="prompt"
        ),
        trajectory_testing.CustomAgentStep(
            step_id=1, source=trajectory_lib.Source.AGENT, message="answer"
        ),
        trajectory_testing.CustomEnvStep(
            step_id=4, source=trajectory_lib.Source.USER, message="feedback"
        ),
    ]
    for step in steps:
      self.file_s.add_step(step, trajectory_testing.METADATA_1)
      self.file_s.flush()

    traj_id = trajectory_testing.TRAJECTORY_ID_1
    traj_dir = self.file_s.get_trajectory_dir(traj_id)
    self.assertCountEqual(
        [p.name for p in traj_dir.glob("step_*.json")],
        ["step_000001.json", "step_000002.json", "step_000005.json"],
    )
    for step in steps:
      saved_step = trajectory_lib.Step.model_validate_json(
          self.file_s.get_step_path(traj_id, step.step_id + 1).read_text()
      )
      self.assertEqual(saved_step.step_id, step.step_id + 1)
      self.assertEqual(saved_step.message, step.message)

  def test_writes_compact_json_files(self) -> None:
    """Verifies metadata and step files hold compact, unindented JSON."""
    step = trajectory_testing.CustomAgentStep(
        step_id=0,
        source=trajectory_lib.Source.AGENT,
        message="agent turn",
        tokens=[11, 12, 13],
        masks=[1, 1, 1],
        scores=[-0.5, -0.25, -0.125],
    )
    self.file_s.add_step(step, trajectory_testing.METADATA_1)
    self.file_s.flush()

    traj_id = trajectory_testing.TRAJECTORY_ID_1
    self.assertEqual(
        self.file_s.get_trajectory_metadata_path(traj_id).read_text(),
        trajectory_testing.METADATA_1.to_atif_metadata().model_dump_json(
            exclude_none=True
        ),
    )
    self.assertEqual(
        self.file_s.get_step_path(traj_id, step_id=1).read_text(),
        step.to_atif_step().model_dump_json(exclude_none=True),
    )

  def test_add_step_is_non_blocking(self) -> None:
    """Verifies that add_step returns immediately without waiting for disk I/O."""
    block_event = threading.Event()
    original_process_task = self.file_s._writer._process_task

    def blocking_process_task(task):
      block_event.wait()
      original_process_task(task)

    step_path = self.file_s.get_step_path(
        trajectory_testing.TRAJECTORY_ID_1,
        trajectory_testing.STEP_1_1.step_id,
    )

    with mock.patch.object(
        self.file_s._writer, "_process_task", side_effect=blocking_process_task
    ):
      # add_step should enqueue task and return immediately while worker loop
      # is blocked.
      self.file_s.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )
      self.assertFalse(step_path.exists())

      # Unblock worker thread and flush pending task.
      block_event.set()
      self.file_s.flush()
      self.assertTrue(step_path.exists())

  def test_mkdir_called_only_once_per_trajectory_across_multiple_steps(
      self,
  ) -> None:
    """Verifies mkdir is called only once per trajectory across multiple steps."""
    traj_1_dir = self.file_s.get_trajectory_dir(
        trajectory_testing.TRAJECTORY_ID_1
    )
    traj_2_dir = self.file_s.get_trajectory_dir(
        trajectory_testing.TRAJECTORY_ID_2
    )

    self.assertFalse(traj_1_dir.exists())
    self.assertFalse(traj_2_dir.exists())

    path_cls = type(self.tmp_dir)
    with mock.patch.object(
        path_cls, "mkdir", autospec=True, side_effect=path_cls.mkdir
    ) as mock_mkdir:
      # Trajectory 1, Step 1: mkdir should be called.
      self.file_s.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )
      self.file_s.flush()
      traj_1_calls = [
          c
          for c in mock_mkdir.call_args_list
          if c.args and c.args[0] == traj_1_dir
      ]
      self.assertLen(traj_1_calls, 1)

      # Trajectory 2, Step 1: mkdir should be called for new trajectory.
      self.file_s.add_step(
          trajectory_testing.STEP_2_1, trajectory_testing.METADATA_2
      )
      self.file_s.flush()
      traj_2_calls = [
          c
          for c in mock_mkdir.call_args_list
          if c.args and c.args[0] == traj_2_dir
      ]
      self.assertLen(traj_2_calls, 1)

      # Trajectory 2, Step 2: mkdir should be skipped.
      self.file_s.add_step(
          trajectory_testing.STEP_2_2, trajectory_testing.METADATA_2
      )
      self.file_s.flush()
      traj_2_calls = [
          c
          for c in mock_mkdir.call_args_list
          if c.args and c.args[0] == traj_2_dir
      ]
      self.assertLen(traj_2_calls, 1)

      # Trajectory 2, Step 3: mkdir still skipped for initialized trajectory 2.
      self.file_s.add_step(
          trajectory_testing.STEP_2_3, trajectory_testing.METADATA_2
      )
      self.file_s.flush()
      traj_2_calls = [
          c
          for c in mock_mkdir.call_args_list
          if c.args and c.args[0] == traj_2_dir
      ]
      self.assertLen(traj_2_calls, 1)

    metas = self.file_s.get_trajectories_metadata()
    self.assertEqual(
        set(metas.keys()),
        {
            trajectory_testing.TRAJECTORY_ID_1,
            trajectory_testing.TRAJECTORY_ID_2,
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="gcs_path",
          path=epath.Path("gs://bucket/dir"),
          expected=False,
      ),
      dict(
          testcase_name="s3_path",
          path=epath.Path("s3://bucket/dir"),
          expected=False,
      ),
      dict(
          testcase_name="local_absolute_path",
          path=epath.Path("/tmp/local/dir"),
          expected=True,
      ),
      dict(
          testcase_name="local_relative_path",
          path=epath.Path("relative/dir"),
          expected=True,
      ),
  )
  def test_is_local_filesystem_identifies_local_and_object_store_paths(
      self,
      path: epath.Path,
      expected: bool,
  ) -> None:
    """Verifies _is_local_filesystem returns True only for local POSIX paths."""
    self.assertEqual(file_store._is_local_filesystem(path), expected)

  def test_write_text_local_path_writes_atomically_via_temporary_file_and_replace(
      self,
  ) -> None:
    """Verifies _write_text writes to a dot-prefixed temporary file and renames."""
    dest_path = self.tmp_dir / "target.json"
    tmp_path = self.tmp_dir / ".target.json.tmp"
    path_cls = type(self.tmp_dir)

    with (
        mock.patch.object(
            path_cls,
            "write_text",
            autospec=True,
            side_effect=path_cls.write_text,
        ) as mock_write,
        mock.patch.object(
            path_cls, "replace", autospec=True, side_effect=path_cls.replace
        ) as mock_replace,
    ):
      file_store._write_text(dest_path, '{"hello": "world"}')

    self.assertEqual(dest_path.read_text(), '{"hello": "world"}')
    self.assertFalse(tmp_path.exists())
    mock_write.assert_called_once_with(tmp_path, '{"hello": "world"}')
    mock_replace.assert_called_once_with(tmp_path, dest_path)

  def test_write_text_object_store_path_writes_directly_without_replace(
      self,
  ) -> None:
    """Verifies _write_text writes directly to cloud object stores without rename."""
    gcs_path = epath.Path("gs://bucket/target.json")
    path_cls = type(gcs_path)

    with (
        mock.patch.object(
            file_store,
            "_load_streaming_fs",
            autospec=True,
            spec_set=True,
            return_value=None,
        ),
        mock.patch.object(path_cls, "write_text", autospec=True) as mock_write,
        mock.patch.object(path_cls, "replace", autospec=True) as mock_replace,
    ):
      file_store._write_text(gcs_path, '{"cloud": "atomic"}')

    mock_write.assert_called_once_with(gcs_path, '{"cloud": "atomic"}')
    mock_replace.assert_not_called()

  def test_async_file_writer_writes_all_files_atomically_on_local_filesystem(
      self,
  ) -> None:
    """Verifies metadata, step, and metrics files are written atomically via replace."""
    traj_id = trajectory_testing.TRAJECTORY_ID_1
    meta_path = self.file_s.get_trajectory_metadata_path(traj_id)
    step_path = self.file_s.get_step_path(
        traj_id, trajectory_testing.STEP_1_1.step_id
    )
    metrics_path = self.file_s.get_trajectory_metrics_path(traj_id)
    path_cls = type(self.tmp_dir)

    with mock.patch.object(
        path_cls, "replace", autospec=True, side_effect=path_cls.replace
    ) as mock_replace:
      self.file_s.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )
      self._write_metrics(traj_id, {"loss": 0.5})

    replaced_destinations = [c.args[1] for c in mock_replace.call_args_list]
    self.assertIn(meta_path, replaced_destinations)
    self.assertIn(step_path, replaced_destinations)
    self.assertIn(metrics_path, replaced_destinations)

  def test_add_step_on_gcs_path_skips_mkdir_and_writes_files(self) -> None:
    """Verifies add_step on a gs:// path skips mkdir and writes files."""
    gcs_root = epath.Path("gs://test-bucket/trajectories")
    gcs_store = file_store.FileTrajectoryStore(root_dir=gcs_root)
    self.addCleanup(gcs_store.close)
    meta_path = gcs_store.get_trajectory_metadata_path(
        trajectory_testing.TRAJECTORY_ID_1
    )
    step_path = gcs_store.get_step_path(
        trajectory_testing.TRAJECTORY_ID_1,
        trajectory_testing.STEP_1_1.step_id,
    )
    path_cls = type(gcs_root)

    with (
        mock.patch.object(
            file_store,
            "_load_streaming_fs",
            autospec=True,
            spec_set=True,
            return_value=None,
        ),
        mock.patch.object(path_cls, "mkdir", autospec=True) as mock_mkdir,
        mock.patch.object(path_cls, "write_text", autospec=True) as mock_write,
    ):
      gcs_store.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )
      gcs_store.flush()

    expected_meta_json = (
        trajectory_testing.METADATA_1.to_atif_metadata().model_dump_json(
            exclude_none=True
        )
    )
    expected_step_json = (
        trajectory_testing.STEP_1_1.to_atif_step().model_dump_json(
            exclude_none=True
        )
    )
    mock_mkdir.assert_not_called()
    self.assertEqual(
        mock_write.call_args_list,
        [
            mock.call(step_path, expected_step_json),
            mock.call(meta_path, expected_meta_json),
        ],
    )

  def test_metadata_written_on_first_step_and_skipped_when_unchanged(
      self,
  ) -> None:
    """Verifies metadata.json is written on step 1 and skipped for unchanged steps."""
    step_1 = trajectory_testing.STEP_1_1
    step_2 = trajectory_testing.STEP_2_1

    path_cls = type(self.tmp_dir)
    meta_path = self.file_s.get_trajectory_metadata_path(
        trajectory_testing.TRAJECTORY_ID_1
    )
    meta_tmp_path = meta_path.parent / ".metadata.json.tmp"
    with mock.patch.object(
        path_cls, "write_text", autospec=True, side_effect=path_cls.write_text
    ) as mock_write:
      # Step 1: metadata should be written.
      self.file_s.add_step(step_1, trajectory_testing.METADATA_1)
      self.file_s.flush()
      meta_write_calls = [
          written_path
          for (written_path, *_), _ in mock_write.call_args_list
          if written_path == meta_tmp_path
      ]
      self.assertLen(meta_write_calls, 1)

      # Step 2: unchanged metadata should not be rewritten.
      self.file_s.add_step(step_2, trajectory_testing.METADATA_1)
      self.file_s.flush()
      meta_write_calls = [
          written_path
          for (written_path, *_), _ in mock_write.call_args_list
          if written_path == meta_tmp_path
      ]
      self.assertLen(meta_write_calls, 1)

    self.assertTrue(meta_path.exists())
    saved_meta = trajectory_lib.TrajectoryMetadata.model_validate_json(
        meta_path.read_text()
    )
    self.assertEqual(saved_meta, trajectory_testing.METADATA_1)

  def test_metadata_updated_when_metadata_changes(self) -> None:
    """Verifies metadata.json is updated when metadata content changes."""
    meta_initial = trajectory_testing.METADATA_1
    meta_completed = trajectory_testing.METADATA_1.model_copy(
        update={"extra": {"status": "COMPLETED"}}
    )
    meta_failed = trajectory_testing.METADATA_1.model_copy(
        update={"extra": {"status": "FAILED"}}
    )

    path_cls = type(self.tmp_dir)
    meta_path = self.file_s.get_trajectory_metadata_path(
        trajectory_testing.TRAJECTORY_ID_1
    )
    meta_tmp_path = meta_path.parent / ".metadata.json.tmp"
    with mock.patch.object(
        path_cls, "write_text", autospec=True, side_effect=path_cls.write_text
    ) as mock_write:
      # Step 1: Initial metadata written.
      self.file_s.add_step(trajectory_testing.STEP_2_1, meta_initial)
      self.file_s.flush()
      meta_write_calls = [
          written_path
          for (written_path, *_), _ in mock_write.call_args_list
          if written_path == meta_tmp_path
      ]
      self.assertLen(meta_write_calls, 1)

      # Step 2: Unchanged metadata skipped.
      self.file_s.add_step(trajectory_testing.STEP_2_2, meta_initial)
      self.file_s.flush()
      meta_write_calls = [
          written_path
          for (written_path, *_), _ in mock_write.call_args_list
          if written_path == meta_tmp_path
      ]
      self.assertLen(meta_write_calls, 1)

      # Step 3: Metadata updated to COMPLETED -> written.
      self.file_s.add_step(trajectory_testing.STEP_2_3, meta_completed)
      self.file_s.flush()
      meta_write_calls = [
          written_path
          for (written_path, *_), _ in mock_write.call_args_list
          if written_path == meta_tmp_path
      ]
      self.assertLen(meta_write_calls, 2)

      # Step 4: Metadata unchanged with COMPLETED -> skipped.
      self.file_s.add_step(trajectory_testing.STEP_2_4, meta_completed)
      self.file_s.flush()
      meta_write_calls = [
          written_path
          for (written_path, *_), _ in mock_write.call_args_list
          if written_path == meta_tmp_path
      ]
      self.assertLen(meta_write_calls, 2)

      # Step 5: Metadata updated to FAILED -> written.
      self.file_s.add_step(trajectory_testing.STEP_2_5, meta_failed)
      self.file_s.flush()
      meta_write_calls = [
          written_path
          for (written_path, *_), _ in mock_write.call_args_list
          if written_path == meta_tmp_path
      ]
      self.assertLen(meta_write_calls, 3)

    # Verify latest metadata is reflected on disk.
    saved_meta = trajectory_lib.TrajectoryMetadata.model_validate_json(
        meta_path.read_text()
    )
    self.assertEqual(saved_meta, meta_failed)

  def test_update_metadata_creates_directory_and_only_metadata_file(
      self,
  ) -> None:
    """Verifies update_metadata creates directory and only metadata file."""
    traj_id = "traj_meta_only"
    meta = trajectory_testing.make_metadata(trajectory_id=traj_id)
    traj_dir = self.file_s.get_trajectory_dir(traj_id)
    meta_path = self.file_s.get_trajectory_metadata_path(traj_id)

    self.assertFalse(traj_dir.exists())
    self.file_s.update_metadata(meta)
    self.file_s.flush()

    self.assertTrue(traj_dir.exists())
    self.assertTrue(meta_path.exists())
    files_in_dir = list(traj_dir.iterdir())
    self.assertEqual(files_in_dir, [meta_path])

  def test_add_step_when_step_write_fails_logs_destination_path(self) -> None:
    """Verifies a failed step write is logged with its destination path."""
    traj_id = "traj_log_err"
    meta = trajectory_testing.make_metadata(trajectory_id=traj_id)
    step = trajectory_testing.make_step(step_id=3)
    step_path = self.file_s.get_step_path(traj_id, 3)
    step_tmp_path = step_path.parent / ".step_000003.json.tmp"
    path_cls = type(self.tmp_dir)
    original_write_text = path_cls.write_text

    def fail_only_on_step_write(path_self, *args, **kwargs):
      if path_self == step_tmp_path:
        raise OSError("Disk full while writing step")
      return original_write_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "write_text",
        autospec=True,
        side_effect=fail_only_on_step_write,
    ):
      with mock.patch.object(logging, "exception") as mock_log_exc:
        self.file_s.add_step(step, meta)
        self.file_s.flush()

    mock_log_exc.assert_called_once_with(
        "%s failed to write trajectory %s (trajectory_id=%s) to %s.",
        "_AsyncFileWriterWorker",
        "step 3",
        traj_id,
        step_path,
    )

  def test_update_metadata_when_write_fails_logs_metadata_path(self) -> None:
    """Verifies a failed metadata write is logged with its metadata path."""
    traj_id = "traj_meta_log_err"
    meta = trajectory_testing.make_metadata(trajectory_id=traj_id)
    meta_path = self.file_s.get_trajectory_metadata_path(traj_id)
    path_cls = type(self.tmp_dir)

    with mock.patch.object(
        path_cls,
        "write_text",
        autospec=True,
        side_effect=OSError("Disk full while writing metadata"),
    ):
      with mock.patch.object(logging, "exception") as mock_log_exc:
        self.file_s.update_metadata(meta)
        self.file_s.flush()

    mock_log_exc.assert_called_once_with(
        "%s failed to write trajectory %s (trajectory_id=%s) to %s.",
        "_AsyncFileWriterWorker",
        "metadata",
        traj_id,
        meta_path,
    )

  def test_metadata_write_retried_after_failure(self) -> None:
    """Verifies metadata write is retried after a transient disk error."""
    meta = trajectory_testing.make_metadata(trajectory_id="traj_retry")
    step_1 = trajectory_testing.make_step(step_id=1)
    step_2 = trajectory_testing.make_step(step_id=2)
    meta_path = self.file_s.get_trajectory_metadata_path("traj_retry")
    meta_tmp_path = meta_path.parent / ".metadata.json.tmp"

    fail_once = True
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text

    def write_text_with_transient_failure(path_self, *args, **kwargs):
      nonlocal fail_once
      if path_self == meta_tmp_path and fail_once:
        fail_once = False
        raise IOError("Transient disk I/O error during metadata write")
      return orig_write_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "write_text",
        autospec=True,
        side_effect=write_text_with_transient_failure,
    ):
      # Step 1: metadata write fails. Hash should not be cached.
      self.file_s.add_step(step_1, meta)
      self.file_s.flush()
      self.assertFalse(meta_path.exists())

      # Step 2: retry occurs because hash was not cached on failure.
      self.file_s.add_step(step_2, meta)
      self.file_s.flush()
      self.assertTrue(meta_path.exists())

    saved_meta = trajectory_lib.TrajectoryMetadata.model_validate_json(
        meta_path.read_text()
    )
    self.assertEqual(saved_meta, meta)

  def test_add_step_stages_temp_files_and_replaces_step_before_metadata(
      self,
  ) -> None:
    """Verifies local writes stage hidden .tmp files and replace step before metadata."""
    traj_id = trajectory_testing.TRAJECTORY_ID_1
    step = trajectory_testing.STEP_1_1
    meta = trajectory_testing.METADATA_1
    traj_dir = self.file_s.get_trajectory_dir(traj_id)
    step_path = self.file_s.get_step_path(traj_id, step.step_id)
    meta_path = self.file_s.get_trajectory_metadata_path(traj_id)
    path_cls = type(self.tmp_dir)

    with mock.patch.object(
        path_cls, "replace", autospec=True, side_effect=path_cls.replace
    ) as mock_replace:
      self.file_s.add_step(step, meta)
      self.file_s.flush()

    self.assertEqual(
        mock_replace.call_args_list,
        [
            mock.call(traj_dir / ".step_000001.json.tmp", step_path),
            mock.call(traj_dir / ".metadata.json.tmp", meta_path),
        ],
    )
    self.assertCountEqual(
        [entry.name for entry in traj_dir.iterdir()],
        ["step_000001.json", "metadata.json"],
    )

  def test_add_step_when_step_write_fails_leaves_prior_metadata_intact(
      self,
  ) -> None:
    """Verifies a failed step write leaves prior metadata and steps intact."""
    traj_id = trajectory_testing.TRAJECTORY_ID_1
    meta_running = trajectory_testing.METADATA_1.model_copy(
        update={"extra": {"status": "RUNNING"}}
    )
    meta_completed = trajectory_testing.METADATA_1.model_copy(
        update={"extra": {"status": "COMPLETED"}}
    )
    self.file_s.add_step(trajectory_testing.STEP_2_1, meta_running)
    self.file_s.flush()
    traj_dir = self.file_s.get_trajectory_dir(traj_id)
    step_2_path = self.file_s.get_step_path(
        traj_id, trajectory_testing.STEP_2_2.step_id
    )
    # Create the staging path for step 2 as a directory so writing step 2 fails
    # with IsADirectoryError while metadata.json remains writable.
    (traj_dir / ".step_000002.json.tmp").mkdir()

    self.file_s.add_step(trajectory_testing.STEP_2_2, meta_completed)
    self.file_s.flush()

    self.assertFalse(step_2_path.exists())
    recovered_traj = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(
        recovered_traj,
        meta_running.create_trajectory(steps=[trajectory_testing.STEP_2_1]),
    )

  def test_local_write_when_replace_fails_cleans_up_temp_file(self) -> None:
    """Verifies failed local atomic replacement unlinks the staged .tmp file."""
    traj_id = trajectory_testing.TRAJECTORY_ID_1
    meta_running = trajectory_testing.METADATA_1.model_copy(
        update={"extra": {"status": "RUNNING"}}
    )
    meta_completed = trajectory_testing.METADATA_1.model_copy(
        update={"extra": {"status": "COMPLETED"}}
    )
    self.file_s.update_metadata(meta_running)
    self.file_s.flush()
    traj_dir = self.file_s.get_trajectory_dir(traj_id)
    step_1_path = self.file_s.get_step_path(
        traj_id, trajectory_testing.STEP_1_1.step_id
    )
    # Create the destination step path as a directory so staging
    # .step_000001.json.tmp succeeds on disk and replace() fails with
    # IsADirectoryError.
    step_1_path.mkdir()

    self.file_s.add_step(trajectory_testing.STEP_1_1, meta_completed)
    self.file_s.flush()

    self.assertEqual(
        self.file_s.get_trajectories_metadata([traj_id]),
        {traj_id: meta_running},
    )
    self.assertCountEqual(
        [entry.name for entry in traj_dir.iterdir()],
        ["metadata.json", "step_000001.json"],
    )

  def test_store_recovery_and_persistence_across_instances(self) -> None:
    """Simulates process restart by opening existing run in new store."""
    run_id = "persistent_run_42"

    # Instance 1: write initial steps.
    store_instance_1 = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        run_id=run_id,
    )

    meta = trajectory_testing.METADATA_2
    store_instance_1.add_step(trajectory_testing.STEP_2_1, meta)
    store_instance_1.flush()

    # Instance 2: new process reading and appending to same run_id.
    store_instance_2 = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        run_id=run_id,
    )

    metas_2 = store_instance_2.get_trajectories_metadata()
    self.assertEqual(metas_2, {trajectory_testing.TRAJECTORY_ID_2: meta})

    store_instance_2.add_step(trajectory_testing.STEP_2_2, meta)
    store_instance_2.add_step(trajectory_testing.STEP_2_3, meta)
    store_instance_2.add_step(trajectory_testing.STEP_2_4, meta)
    store_instance_2.add_step(trajectory_testing.STEP_2_5, meta)
    store_instance_2.flush()

    # Instance 3: verify complete recovered state.
    store_instance_3 = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        run_id=run_id,
    )
    recovered_traj = store_instance_3.get_trajectories(
        [trajectory_testing.TRAJECTORY_ID_2]
    )[trajectory_testing.TRAJECTORY_ID_2]
    self.assertEqual(recovered_traj, trajectory_testing.TRAJECTORY_2)

  def test_close_shuts_down_writer_and_rejects_further_writes(self) -> None:
    """Verifies close() drains the background writer and seals the store."""
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.file_s.close()

    step_path = self.file_s.get_step_path(
        trajectory_testing.TRAJECTORY_ID_1, trajectory_testing.STEP_1_1.step_id
    )
    self.assertTrue(step_path.exists())
    with self.assertRaises(RuntimeError):
      self.file_s.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )

  def test_context_manager_closes_store_on_exit(self) -> None:
    """Verifies the store persists pending writes when used as a context manager."""
    with file_store.FileTrajectoryStore(root_dir=self.tmp_dir) as file_s:
      file_s.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )
      step_path = file_s.get_step_path(
          trajectory_testing.TRAJECTORY_ID_1,
          trajectory_testing.STEP_1_1.step_id,
      )

    self.assertTrue(step_path.exists())

  def test_get_trajectories_metadata_nonexistent_root_dir_returns_empty(
      self,
  ) -> None:
    """Verifies get_trajectories_metadata on a non-existent root_dir gracefully returns empty dict."""
    nonexistent_root = self.tmp_dir / "does_not_exist"
    store_instance = file_store.FileTrajectoryStore(
        root_dir=nonexistent_root,
    )
    self.assertEmpty(store_instance.get_trajectories_metadata())

  def _write_metrics(
      self,
      traj_id: str,
      extra: dict[str, Any] | None,
      target: file_store.FileTrajectoryStore[Any] | None = None,
  ) -> None:
    writer = target or self.file_s
    writer.update_metrics(
        traj_id, trajectory_lib.TrajectoryMetrics(extra=extra)
    )
    writer.flush()

  def test_update_metrics_creates_file_and_deduplicates_writes(self) -> None:
    traj_dir = self.file_s.get_trajectory_dir("t1")
    metrics_path = self.file_s.get_trajectory_metrics_path("t1")
    path_cls = type(self.tmp_dir)
    with (
        mock.patch.object(path_cls, "read_text", side_effect=FileNotFoundError),
        mock.patch.object(path_cls, "exists") as mock_exists,
    ):
      self.assertIsNone(file_store._read_text_or_none(metrics_path))
    mock_exists.assert_not_called()

    write_fn = path_cls.write_text
    with (
        mock.patch.object(
            path_cls, "mkdir", autospec=True, side_effect=path_cls.mkdir
        ) as mock_mkdir,
        mock.patch.object(
            path_cls, "write_text", autospec=True, side_effect=write_fn
        ) as mock_write,
    ):
      for extra in (None, {}, {}, {"s": 1.0}, {"s": 1.0}, None, {"s": 2.0}):
        self._write_metrics("t1", extra)

    expected = trajectory_lib.TrajectoryMetrics(extra={"s": 2.0})
    self.assertEqual(metrics_path.read_text(), expected.model_dump_json())
    mock_mkdir.assert_called_once_with(traj_dir, parents=True, exist_ok=True)
    self.assertEqual(mock_write.call_count, 4)

  def test_update_metrics_cold_start_and_lru_eviction(self) -> None:
    self._write_metrics("t1", {"a": 1, "b": 2, "n": None})
    self._write_metrics("t2", {"x": 10})
    self.file_s.close()

    reopened = file_store.FileTrajectoryStore(root_dir=self.tmp_dir)
    self.addCleanup(reopened.close)
    path_cls = type(self.tmp_dir)
    with (
        mock.patch.object(file_store, "_MAX_CACHED_METRICS", 2),
        mock.patch.object(
            path_cls, "read_text", autospec=True, side_effect=path_cls.read_text
        ) as mock_read,
        mock.patch.object(
            path_cls,
            "write_text",
            autospec=True,
            side_effect=path_cls.write_text,
        ) as mock_write,
    ):
      for tid, extra in (
          ("t2", {"x": 10}),
          ("t1", {"b": 2}),
          ("t2", {"x": 10}),
          ("t3", {"z": 1}),
          ("t2", {"x": 10}),
          ("t1", {"b": 3, "c": 4}),
      ):
        self._write_metrics(tid, extra, reopened)

    self.assertEqual(
        [c.args[0] for c in mock_read.call_args_list],
        [
            reopened.get_trajectory_metrics_path(tid)
            for tid in ("t2", "t1", "t3", "t1")
        ],
    )
    self.assertEqual(mock_write.call_count, 2)
    self.assertEqual(
        reopened.get_trajectories_metrics(["t1"])["t1"].extra,
        {"a": 1, "b": 3, "n": None, "c": 4},
    )

  @parameterized.named_parameters(
      ("disk_oserror", True, {"k2": 2}),
      ("unserializable_extra", False, {"bad": object()}),
  )
  def test_update_metrics_recovers_after_task_failure(
      self, fail_write: bool, failing_extra: dict[str, Any]
  ) -> None:
    self._write_metrics("t1", {"k1": 1})
    path_cls = type(self.tmp_dir)
    write_fx = OSError("disk full") if fail_write else path_cls.write_text
    with (
        mock.patch.object(
            path_cls, "write_text", autospec=True, side_effect=write_fx
        ),
        mock.patch.object(logging, "exception", autospec=True) as mock_log,
    ):
      self._write_metrics("t1", failing_extra)

    mock_log.assert_called_once_with(
        "%s failed to write trajectory %s (trajectory_id=%s) to %s.",
        "_AsyncFileWriterWorker",
        "metrics",
        "t1",
        self.file_s.get_trajectory_metrics_path("t1"),
    )
    self._write_metrics("t1", {"k2": 2})
    self.assertEqual(
        self.file_s.get_trajectories_metrics(["t1"])["t1"].extra,
        {"k1": 1, "k2": 2},
    )

  def test_metadata_discovery_skips_non_step_dirs(self) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_1
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self._write_metrics("metrics_only", {"v": 1})
    self._write_metrics(traj_id, {"v": 1})
    self.file_s.get_trajectory_dir("empty_dir").mkdir(parents=True)
    self.assertEqual(
        self.file_s.get_trajectories_metadata(),
        {traj_id: trajectory_testing.METADATA_1},
    )
    self.assertEqual(
        set(self.file_s.get_trajectories_metrics()), {traj_id, "metrics_only"}
    )

    self.file_s.get_trajectory_metadata_path(traj_id).unlink()
    with self.assertRaises(trajectory_client.TrajectoryMetadataNotFoundError):
      self.file_s.get_trajectories_metadata()

  @parameterized.named_parameters(
      ("status_os_resource_exhausted", _make_status_os_error(8), True),
      ("status_os_aborted", _make_status_os_error(10), True),
      ("status_os_internal", _make_status_os_error(13), True),
      ("status_os_unavailable", _make_status_os_error(14), True),
      ("status_os_deadline_exceeded", _make_status_os_error(4), True),
      ("tf_resource_exhausted", _make_tf_error(8), True),
      ("tf_aborted", _make_tf_error(10), True),
      ("tf_internal", _make_tf_error(13), True),
      ("tf_unavailable", _make_tf_error(14), True),
      ("tf_deadline_exceeded", _make_tf_error(4), True),
      ("http_408_request_timeout", _FakeHttpError(408), True),
      ("http_409_conflict", _FakeHttpError(409), True),
      ("http_429_rate_limit", _FakeHttpError(429), True),
      ("http_500_internal", _FakeHttpError(500), True),
      ("http_502_bad_gateway", _FakeHttpError(502), True),
      ("http_503_unavailable", _FakeHttpError(503), True),
      ("http_504_gateway_timeout", _FakeHttpError(504), True),
      ("http_status_code_429", _FakeStatusCodeError(429), True),
      ("timeout_error", TimeoutError("timed out"), True),
      ("connection_reset_error", ConnectionResetError("reset"), True),
      ("status_os_not_found", _make_status_os_error(5), False),
      ("status_os_permission_denied", _make_status_os_error(7), False),
      ("tf_permission_denied", _make_tf_error(7), False),
      ("http_401_unauthorized", _FakeHttpError(401), False),
      ("http_403_forbidden", _FakeHttpError(403), False),
      ("http_status_code_403", _FakeStatusCodeError(403), False),
      ("file_not_found_error", FileNotFoundError("missing path"), False),
      ("permission_error", PermissionError("access denied"), False),
      ("bare_os_error", OSError("disk full"), False),
      ("value_error", ValueError("invalid payload"), False),
      ("runtime_error", RuntimeError("to_atif not called"), False),
  )
  def test_is_retryable_error_with_exception_returns_expected_decision(
      self, error: Exception, expected: bool
  ) -> None:
    self.assertEqual(self.file_s._writer._is_retryable_error(error), expected)

  @parameterized.named_parameters(
      (
          "grpc_rpc_unavailable",
          _FakeGrpcRpcError(_FakeGrpcStatusCode.UNAVAILABLE),
          True,
      ),
      (
          "grpc_rpc_permission_denied",
          _FakeGrpcRpcError(_FakeGrpcStatusCode.PERMISSION_DENIED),
          False,
      ),
      (
          "callable_code_none_falls_through",
          _NoneCodeTimeoutError("slow"),
          True,
      ),
      (
          "callable_code_not_implemented_falls_through",
          _AbstractCodeTimeoutError("slow"),
          True,
      ),
      (
          "abseil_status_callable_code_resource_exhausted",
          _FakeFileError(
              "status not ok",
              status=types.SimpleNamespace(
                  code=lambda: _FakeAbseilStatusCode.RESOURCE_EXHAUSTED
              ),
          ),
          True,
      ),
      (
          "abseil_status_callable_code_permission_denied",
          _FakeFileError(
              "status not ok",
              status=types.SimpleNamespace(
                  code=lambda: _FakeAbseilStatusCode.PERMISSION_DENIED
              ),
          ),
          False,
      ),
      (
          "status_not_ok_prefers_canonical_code_over_posix_eacces_raw_code",
          _FakeStatusNotOkError(
              _FakeAbseilStatusCode.PERMISSION_DENIED, raw_code=13
          ),
          False,
      ),
      (
          "file_error_prefers_status_canonical_code_over_posix_eacces_raw_code",
          _FakeFileError(
              "permission denied",
              status=_FakeStatusNotOkError(
                  _FakeAbseilStatusCode.PERMISSION_DENIED, raw_code=13
              ),
          ),
          False,
      ),
      (
          "status_not_ok_custom_error_space_retryable_canonical_code",
          _FakeStatusNotOkError(
              _FakeAbseilStatusCode.UNAVAILABLE, raw_code=999
          ),
          True,
      ),
  )
  def test_is_retryable_error_normalizes_callable_accessors_and_status_enums(
      self, error: Exception, expected: bool
  ) -> None:
    self.assertEqual(self.file_s._writer._is_retryable_error(error), expected)

  @parameterized.named_parameters(
      (
          "file_error_unwraps_retryable_dunder_cause",
          _make_chained_error(
              _FakeFileError("flush failed"),
              _FakeStatusNotOkError(
                  _FakeAbseilStatusCode.RESOURCE_EXHAUSTED, raw_code=8
              ),
          ),
          True,
      ),
      (
          "file_error_unwraps_non_retryable_posix_eacces_dunder_cause",
          _make_chained_error(
              _FakeFileError("open failed"),
              _FakeStatusNotOkError(
                  _FakeAbseilStatusCode.PERMISSION_DENIED, raw_code=13
              ),
          ),
          False,
      ),
      (
          "retry_error_unwraps_retryable_cause",
          _FakeRetryError(_FakeHttpError(429)),
          True,
      ),
      (
          "retry_error_unwraps_non_retryable_cause",
          _FakeRetryError(_FakeHttpError(403)),
          False,
      ),
      (
          "outer_non_retryable_code_blocks_retryable_cause",
          _make_chained_error(_FakeHttpError(403), _FakeHttpError(503)),
          False,
      ),
      (
          "cyclic_cause_chain_terminates",
          _make_cyclic_cause_error(),
          False,
      ),
  )
  def test_is_retryable_error_unwraps_causes_only_without_outer_code(
      self, error: Exception, expected: bool
  ) -> None:
    self.assertEqual(self.file_s._writer._is_retryable_error(error), expected)

  def _configure_batch_writer(
      self, *, max_items: int, step_up: bool = True
  ) -> None:
    self.file_s.close()
    self.file_s = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        batching=async_writer.BatchConfig(max_items=max_items, max_wait_s=5.0),
    )
    self.addCleanup(self.file_s.close)
    if step_up:
      self.file_s._writer._increase_batch_wait()

  @contextlib.contextmanager
  def _hold_batch(self, *, step_up: bool = True) -> Iterator[None]:
    """Buffers writes made inside the block and flushes them as one batch."""
    writer = self.file_s._writer
    held_tasks: list[file_store._FileWriteTask] = []
    orig_enqueue = writer._enqueue

    def buffer_task(task: file_store._FileWriteTask) -> None:
      held_tasks.append(task)

    with mock.patch.object(writer, "_enqueue", side_effect=buffer_task):
      yield

    writer._batching = async_writer.BatchConfig(
        max_items=max(len(held_tasks), 1),
        max_wait_s=5.0,
    )
    if step_up and writer.batch_wait_s == 0.0:
      writer._increase_batch_wait()
    # Gate the worker's drain until all held tasks are queued so zero-wait
    # draining always collects them in a single batch without racing.
    all_enqueued = threading.Event()
    orig_drain = writer._drain_queued_tasks

    def gated_drain(*args: Any, **kwargs: Any) -> bool:
      all_enqueued.wait(timeout=_CONCURRENT_READ_TIMEOUT_SECONDS)
      return orig_drain(*args, **kwargs)

    with mock.patch.object(
        writer, "_drain_queued_tasks", side_effect=gated_drain
    ):
      try:
        for task in held_tasks:
          orig_enqueue(task)
      finally:
        all_enqueued.set()
      self.file_s.flush()

  def test_add_step_in_batch_mode_writes_jsonl_chunk_and_coalesces_metadata_and_metrics(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta_v1 = trajectory_testing.METADATA_2.model_copy(
        update={"notes": "initial"}
    )
    meta_v2 = trajectory_testing.METADATA_2.model_copy(
        update={"notes": "final"}
    )
    step_1, step_2, step_3, step_4, step_5 = (
        trajectory_testing.TRAJECTORY_2.steps
    )

    with self._hold_batch():
      self.file_s.add_step(step_1, meta_v1)
      self.file_s.add_step(step_2, meta_v1)
      self.file_s.add_step(step_3, meta_v1)
      self.file_s.add_step(step_4, meta_v1)
      self.file_s.add_step(step_5, meta_v2)
      self.file_s.update_metrics(
          traj_id, trajectory_lib.TrajectoryMetrics(extra={"k1": 1, "k2": 10})
      )
      self.file_s.update_metrics(
          traj_id, trajectory_lib.TrajectoryMetrics(extra={"k2": 20, "k3": 30})
      )

    chunk_path = self.file_s.get_steps_chunk_path(traj_id, 1, 5)
    self.assertTrue(chunk_path.exists())
    self.assertCountEqual(
        [p.name for p in self.file_s.get_trajectory_dir(traj_id).iterdir()],
        ["metadata.json", "metrics.json", "steps_000001_000005.jsonl"],
    )
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(recovered.notes, "final")
    self.assertEqual(recovered.steps, trajectory_testing.TRAJECTORY_2.steps)
    self.assertEqual(
        self.file_s.get_trajectories_metrics([traj_id])[traj_id].extra,
        {"k1": 1, "k2": 20, "k3": 30},
    )
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 0.8)

  def test_add_step_in_batch_mode_with_multiple_trajectories_writes_per_trajectory_files(
      self,
  ) -> None:
    traj_id_1 = trajectory_testing.TRAJECTORY_ID_1
    traj_id_2 = trajectory_testing.TRAJECTORY_ID_2

    with self._hold_batch():
      self.file_s.add_step(
          trajectory_testing.STEP_2_1, trajectory_testing.METADATA_2
      )
      self.file_s.add_step(
          trajectory_testing.STEP_2_2, trajectory_testing.METADATA_2
      )
      self.file_s.add_step(
          trajectory_testing.STEP_2_3, trajectory_testing.METADATA_2
      )
      self.file_s.add_step(
          trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
      )

    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id_2, 1, 3).exists())
    self.assertTrue(self.file_s.get_step_path(traj_id_1, 1).exists())
    trajs = self.file_s.get_trajectories([traj_id_1, traj_id_2])
    self.assertEqual(list(trajs.keys()), [traj_id_1, traj_id_2])
    recovered_1 = trajs[traj_id_1]
    recovered_2 = trajs[traj_id_2]
    self.assertEqual(recovered_1, trajectory_testing.TRAJECTORY_1)
    self.assertEqual(
        recovered_2.steps, trajectory_testing.TRAJECTORY_2.steps[:3]
    )

  def test_get_trajectories_with_json_and_jsonl_files_applies_single_step_revisions(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    self.file_s.add_step(
        trajectory_testing.STEP_2_1, trajectory_testing.METADATA_2
    )
    self.file_s.flush()
    chunk_path = self.file_s.get_steps_chunk_path(traj_id, 1, 5)
    chunk_lines = [
        s.to_atif_step().model_dump_json(exclude_none=True)
        for s in trajectory_testing.TRAJECTORY_2.steps
    ]
    chunk_path.write_text("\n".join(chunk_lines))
    revised_step_1 = trajectory_testing.STEP_2_1.model_copy(
        update={"message": "revised step 1"}
    )
    self.file_s.get_step_path(traj_id, 1).write_text(
        revised_step_1.to_atif_step().model_dump_json(exclude_none=True)
    )
    revised_step_3 = trajectory_testing.STEP_2_3.model_copy(
        update={"message": "revised step 3"}
    )
    self.file_s.get_step_path(traj_id, 3).write_text(
        revised_step_3.to_atif_step().model_dump_json(exclude_none=True)
    )

    recovered = self.file_s.get_trajectories([traj_id])[traj_id]

    self.assertEqual(
        [s.step_id for s in recovered.steps],
        [1, 2, 3, 4, 5],
    )
    self.assertEqual(
        [s.message for s in recovered.steps],
        [
            "revised step 1",
            trajectory_testing.STEP_2_2.message,
            "revised step 3",
            trajectory_testing.STEP_2_4.message,
            trajectory_testing.STEP_2_5.message,
        ],
    )

  def test_add_step_in_batch_mode_with_duplicate_step_id_persists_latest_step(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_1
    step_v1 = trajectory_lib.Step(
        step_id=1, source=trajectory_lib.Source.AGENT, message="v1"
    )
    step_v2 = trajectory_lib.Step(
        step_id=1, source=trajectory_lib.Source.AGENT, message="v2"
    )

    with self._hold_batch():
      self.file_s.add_step(step_v1, trajectory_testing.METADATA_1)
      self.file_s.add_step(step_v2, trajectory_testing.METADATA_1)

    step_path = self.file_s.get_step_path(traj_id, 1)
    self.assertTrue(step_path.exists())
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    (recovered_step,) = recovered.steps
    self.assertEqual(recovered_step.message, "v2")

  def test_add_step_in_batch_mode_after_unbatched_writes_updates_single_step_json(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    revised_step_1 = trajectory_testing.STEP_2_1.model_copy(
        update={"message": "step 1 v2"}
    )
    revised_step_2 = trajectory_testing.STEP_2_2.model_copy(
        update={"message": "step 2 v2"}
    )
    # Write steps 1 and 2 unbatched, then revise step 1 unbatched so the
    # highest persisted step ID stays 2 rather than regressing to 1.
    self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
    self.file_s.flush()
    self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
    self.file_s.flush()
    self.file_s.add_step(revised_step_1, meta)
    self.file_s.flush()

    with self._hold_batch():
      self.file_s.add_step(revised_step_2, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_3, meta)

    self.assertFalse(self.file_s.get_steps_chunk_path(traj_id, 2, 3).exists())
    self.assertTrue(self.file_s.get_step_path(traj_id, 2).exists())
    self.assertTrue(self.file_s.get_step_path(traj_id, 3).exists())
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(
        [step.message for step in recovered.steps],
        ["step 1 v2", "step 2 v2", trajectory_testing.STEP_2_3.message],
    )

  def test_add_step_in_batch_mode_with_sparse_revisions_preserves_chunk_steps(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    revised_step_1 = trajectory_testing.STEP_2_1.model_copy(
        update={"message": "revised 1"}
    )
    revised_step_5 = trajectory_testing.STEP_2_5.model_copy(
        update={"message": "revised 5"}
    )
    with self._hold_batch():
      self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_3, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_4, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_5, meta)

    with self._hold_batch():
      self.file_s.add_step(revised_step_1, meta)
      self.file_s.add_step(revised_step_5, meta)

    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 1, 5).exists())
    self.assertTrue(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertTrue(self.file_s.get_step_path(traj_id, 5).exists())
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(
        [step.message for step in recovered.steps],
        [
            "revised 1",
            trajectory_testing.STEP_2_2.message,
            trajectory_testing.STEP_2_3.message,
            trajectory_testing.STEP_2_4.message,
            "revised 5",
        ],
    )

  def test_add_step_in_batch_mode_with_non_contiguous_steps_writes_separate_chunks(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2

    with self._hold_batch():
      self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_3, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_4, meta)
      self.file_s.add_step(trajectory_testing.STEP_2_5, meta)
    self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
    self.file_s.flush()

    self.assertTrue(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertTrue(self.file_s.get_step_path(traj_id, 2).exists())
    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 3, 5).exists())
    self.assertFalse(self.file_s.get_steps_chunk_path(traj_id, 1, 1).exists())
    self.assertFalse(self.file_s.get_steps_chunk_path(traj_id, 1, 5).exists())
    self.assertEqual(
        self.file_s.get_trajectories([traj_id]),
        {traj_id: trajectory_testing.TRAJECTORY_2},
    )

  def test_add_step_in_batch_mode_on_chunk_write_error_logs_and_increases_wait(
      self,
  ) -> None:
    failing_chunk_path = self.file_s.get_steps_chunk_path(
        trajectory_testing.TRAJECTORY_ID_2, 1, 2
    )
    failing_chunk_tmp_path = (
        failing_chunk_path.parent / f".{failing_chunk_path.name}.tmp"
    )
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text

    def fail_on_chunk_write(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> Any:
      if path_self == failing_chunk_tmp_path:
        raise _make_status_os_error(8)
      return orig_write_text(path_self, *args, **kwargs)

    with (
        mock.patch.object(
            path_cls,
            "write_text",
            autospec=True,
            side_effect=fail_on_chunk_write,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR) as captured_logs,
    ):
      with self._hold_batch():
        self.file_s.add_step(
            trajectory_testing.STEP_2_1, trajectory_testing.METADATA_2
        )
        self.file_s.add_step(
            trajectory_testing.STEP_2_2, trajectory_testing.METADATA_2
        )
        self.file_s.add_step(
            trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
        )

    self.assertTrue(
        any(
            "failed to process a write batch" in msg
            for msg in captured_logs.output
        )
    )
    # Only failed trajectory 2's tasks are handed off; healthy trajectory 1
    # persisted cleanly and is excluded from `_on_batch_failed`.
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertEqual(
        [t.trajectory_id for t in failed_tasks],
        [
            trajectory_testing.TRAJECTORY_ID_2,
            trajectory_testing.TRAJECTORY_ID_2,
        ],
    )
    recovered_1 = self.file_s.get_trajectories(
        [trajectory_testing.TRAJECTORY_ID_1]
    )[trajectory_testing.TRAJECTORY_ID_1]
    self.assertEqual(recovered_1, trajectory_testing.TRAJECTORY_1)
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 2.0)

  def test_add_step_in_batch_mode_merges_multiple_failed_trajectories(
      self,
  ) -> None:
    meta_3 = trajectory_testing.make_metadata(trajectory_id="traj_3")
    step_3_1 = trajectory_testing.make_step(step_id=1)
    failing_dirs = frozenset({
        self.file_s.get_trajectory_dir(trajectory_testing.TRAJECTORY_ID_2),
        self.file_s.get_trajectory_dir("traj_3"),
    })
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text

    def fail_on_two_trajectories(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> Any:
      if path_self.parent in failing_dirs:
        raise _make_status_os_error(8)
      return orig_write_text(path_self, *args, **kwargs)

    with (
        mock.patch.object(
            path_cls,
            "write_text",
            autospec=True,
            side_effect=fail_on_two_trajectories,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      with self._hold_batch():
        self.file_s.add_step(
            trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
        )
        self.file_s.add_step(
            trajectory_testing.STEP_2_1, trajectory_testing.METADATA_2
        )
        self.file_s.add_step(step_3_1, meta_3)

    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertEqual(
        [t.trajectory_id for t in failed_tasks],
        [trajectory_testing.TRAJECTORY_ID_2, "traj_3"],
    )
    recovered_1 = self.file_s.get_trajectories(
        [trajectory_testing.TRAJECTORY_ID_1]
    )[trajectory_testing.TRAJECTORY_ID_1]
    self.assertEqual(recovered_1, trajectory_testing.TRAJECTORY_1)
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 2.0)

  def test_add_step_in_batch_mode_on_non_retryable_error_replays_valid_tasks(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    poisoned_step_3 = trajectory_testing.STEP_2_3.model_copy(
        update={"extra": {"unserializable": object()}}
    )

    with (
        mock.patch.object(logging, "warning") as mock_log_warn,
        mock.patch.object(logging, "exception") as mock_log_exc,
    ):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
        self.file_s.add_step(poisoned_step_3, meta)

    mock_log_warn.assert_called_once_with(
        "%s trajectory batch write failed (trajectory_id=%s) at %s;"
        " replaying trajectory tasks individually.",
        "_AsyncFileWriterWorker",
        traj_id,
        self.file_s.get_trajectory_dir(traj_id),
        exc_info=True,
    )
    mock_log_exc.assert_called_once_with(
        "%s failed to write trajectory %s (trajectory_id=%s) to %s.",
        "_AsyncFileWriterWorker",
        "step 3",
        traj_id,
        self.file_s.get_step_path(traj_id, 3),
    )
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(
        recovered.steps,
        [trajectory_testing.STEP_2_1, trajectory_testing.STEP_2_2],
    )
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 0.8)

  def test_add_step_in_batch_mode_on_post_chunk_metadata_error_hands_off_metadata_only(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    meta_path = self.file_s.get_trajectory_metadata_path(traj_id)
    meta_tmp_path = meta_path.parent / f".{meta_path.name}.tmp"
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text

    def fail_on_metadata_write(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> Any:
      if path_self == meta_tmp_path:
        raise _make_status_os_error(8)
      return orig_write_text(path_self, *args, **kwargs)

    with (
        mock.patch.object(
            path_cls,
            "write_text",
            autospec=True,
            side_effect=fail_on_metadata_write,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta)

    # Chunk file persisted cleanly before metadata failed.
    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 1, 2).exists())
    self.assertFalse(meta_path.exists())
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertLen(failed_tasks, 1)
    (handoff_task,) = failed_tasks
    self.assertIsNone(handoff_task.step)
    self.assertIsNotNone(handoff_task.metadata)
    self.assertEqual(handoff_task.trajectory_id, traj_id)
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 2.0)

    # Replaying the handed-off metadata-only task persists metadata without
    # creating duplicate individual `step_XXXXXX.json` revision files.
    self.file_s._writer._process_task(handoff_task)
    self.assertTrue(meta_path.exists())
    self.assertFalse(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertFalse(self.file_s.get_step_path(traj_id, 2).exists())

  def test_add_step_in_batch_mode_on_retryable_error_during_individual_fallback_hands_off_tail(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    poisoned_step_3 = trajectory_testing.STEP_2_3.model_copy(
        update={"extra": {"unserializable": object()}}
    )
    step_2_path = self.file_s.get_step_path(traj_id, 2)
    step_2_tmp_path = step_2_path.parent / f".{step_2_path.name}.tmp"
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text

    def fail_on_step_2_replay(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> Any:
      if path_self == step_2_tmp_path:
        raise _make_status_os_error(8)
      return orig_write_text(path_self, *args, **kwargs)

    with (
        mock.patch.object(
            path_cls,
            "write_text",
            autospec=True,
            side_effect=fail_on_step_2_replay,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.WARNING),
    ):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
        self.file_s.add_step(poisoned_step_3, meta)

    self.assertTrue(self.file_s.get_step_path(traj_id, 1).exists())
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertEqual(
        [t.step.step_id for t in failed_tasks if t.step is not None],
        [2, 3],
    )
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 2.0)

  def test_add_step_in_batch_mode_on_poisoned_metrics_preserves_healthy_sibling_metrics(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2

    with self.assertLogs(level=logging.ERROR):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
        self.file_s.update_metrics(
            traj_id, trajectory_lib.TrajectoryMetrics(extra={"healthy": 1})
        )
        self.file_s.update_metrics(
            traj_id,
            trajectory_lib.TrajectoryMetrics(
                extra={"unserializable": object()}
            ),
        )

    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 1, 2).exists())
    self.assertFalse(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertFalse(self.file_s.get_step_path(traj_id, 2).exists())
    self.assertEqual(
        self.file_s.get_trajectories_metrics([traj_id])[traj_id].extra,
        {"healthy": 1},
    )
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 0.8)

  def test_add_step_in_batch_mode_on_retryable_metrics_error_hands_off_metrics_only(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    metrics_path = self.file_s.get_trajectory_metrics_path(traj_id)
    orig_write_text = file_store._write_text

    def fail_on_metrics_write(path: epath.Path, text: str) -> None:
      if path == metrics_path:
        raise _make_status_os_error(8)
      orig_write_text(path, text)

    with (
        mock.patch.object(
            file_store,
            "_write_text",
            autospec=True,
            side_effect=fail_on_metrics_write,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
        self.file_s.update_metrics(
            traj_id, trajectory_lib.TrajectoryMetrics(extra={"a": 1})
        )
        self.file_s.update_metrics(
            traj_id, trajectory_lib.TrajectoryMetrics(extra={"b": 2})
        )

    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 1, 2).exists())
    self.assertTrue(self.file_s.get_trajectory_metadata_path(traj_id).exists())
    self.assertFalse(metrics_path.exists())
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertLen(failed_tasks, 1)
    (handoff_task,) = failed_tasks
    self.assertIsNone(handoff_task.step)
    self.assertIsNone(handoff_task.metadata)
    self.assertEqual(handoff_task.metrics.extra, {"a": 1, "b": 2})
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 2.0)

  def test_add_step_in_batch_mode_on_non_retryable_metadata_error_preserves_sibling_metadata(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta_1 = trajectory_testing.METADATA_2.model_copy(
        update={"extra": {"version": 1}}
    )
    meta_2 = trajectory_testing.METADATA_2.model_copy(
        update={"extra": {"version": 2}}
    )
    meta_3 = trajectory_testing.METADATA_2.model_copy(
        update={"extra": {"version": 3}}
    )
    orig_write_metadata = self.file_s._writer._write_metadata

    def fail_on_poisoned_metadata(
        task: file_store._FileWriteTask | None,
    ) -> None:
      if (
          task is not None
          and task.metadata is not None
          and task.metadata.extra == {"version": 3}
      ):
        raise ValueError("poisoned metadata")
      orig_write_metadata(task)

    with (
        mock.patch.object(
            self.file_s._writer,
            "_write_metadata",
            autospec=True,
            side_effect=fail_on_poisoned_metadata,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta_1)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta_2)
        self.file_s.update_metadata(meta_3)

    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 1, 2).exists())
    self.assertFalse(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertFalse(self.file_s.get_step_path(traj_id, 2).exists())
    self.assertEqual(
        self.file_s.get_trajectories_metadata([traj_id])[traj_id].extra,
        {"version": 2},
    )
    mock_on_batch_failed.assert_not_called()
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 0.8)

  def test_add_step_single_task_on_retryable_metadata_error_strips_persisted_step(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    meta_path = self.file_s.get_trajectory_metadata_path(traj_id)
    orig_write_text = file_store._write_text

    def fail_on_metadata_write(path: epath.Path, text: str) -> None:
      if path == meta_path:
        raise _make_status_os_error(8)
      orig_write_text(path, text)

    with (
        mock.patch.object(
            file_store,
            "_write_text",
            autospec=True,
            side_effect=fail_on_metadata_write,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
      self.file_s.flush()

    self.assertTrue(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertFalse(meta_path.exists())
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertLen(failed_tasks, 1)
    (handoff_task,) = failed_tasks
    self.assertIsNone(handoff_task.step)
    self.assertEqual(handoff_task.metadata, meta)

  def test_add_step_in_batch_mode_on_unexpected_and_retryable_sibling_errors_preserves_handoff(
      self,
  ) -> None:
    traj_1 = trajectory_testing.TRAJECTORY_ID_1
    traj_2 = trajectory_testing.TRAJECTORY_ID_2
    meta_1 = trajectory_testing.METADATA_1
    meta_2 = trajectory_testing.METADATA_2
    meta_3 = trajectory_testing.make_metadata(trajectory_id="traj_healthy_3")
    step_3_1 = trajectory_testing.make_step(step_id=1)
    orig_write_batch = self.file_s._writer._write_trajectory_batch

    def fail_two_trajectories(
        batch: async_writer.TrajectoryBatch[file_store._FileWriteTask],
        trajectory_tasks: Sequence[file_store._FileWriteTask],
    ) -> None:
      if batch.trajectory_id == traj_1:
        raise async_writer.RetryableBatchError(
            trajectory_tasks, source_tasks=trajectory_tasks
        ) from _make_status_os_error(8)
      if batch.trajectory_id == traj_2:
        raise RuntimeError("unexpected worker bug")
      orig_write_batch(batch, trajectory_tasks)

    with (
        mock.patch.object(
            self.file_s._writer,
            "_write_trajectory_batch",
            autospec=True,
            side_effect=fail_two_trajectories,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_1_1, meta_1)
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta_2)
        self.file_s.add_step(step_3_1, meta_3)

    self.assertTrue(self.file_s.get_step_path("traj_healthy_3", 1).exists())
    self.assertFalse(self.file_s.get_step_path(traj_1, 1).exists())
    self.assertFalse(self.file_s.get_step_path(traj_2, 1).exists())
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertEqual([t.trajectory_id for t in failed_tasks], [traj_1])
    self.assertEqual(failed_exc.status.code, 8)
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 2.0)

  def test_replay_on_retryable_metadata_error_strips_persisted_step_and_keeps_tail_tasks(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    meta_path = self.file_s.get_trajectory_metadata_path(traj_id)
    orig_write_text = file_store._write_text
    poisoned_step_3 = trajectory_testing.STEP_2_3.model_copy(
        update={"extra": {"unserializable": object()}}
    )

    def fail_metadata_after_step_1(path: epath.Path, text: str) -> None:
      if path == meta_path:
        raise _make_status_os_error(8)
      orig_write_text(path, text)

    with (
        mock.patch.object(
            file_store,
            "_write_text",
            autospec=True,
            side_effect=fail_metadata_after_step_1,
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      with self._hold_batch():
        self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta)
        self.file_s.add_step(poisoned_step_3, meta)

    self.assertTrue(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertFalse(meta_path.exists())
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertLen(failed_tasks, 3)
    self.assertIsNone(failed_tasks[0].step)
    self.assertEqual(failed_tasks[0].metadata, meta)
    self.assertEqual(
        [t.step.step_id for t in failed_tasks[1:] if t.step is not None],
        [2, 3],
    )

  def test_add_step_in_batch_mode_on_retryable_error_after_revision_excludes_committed_revision(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    self.file_s.add_step(trajectory_testing.STEP_2_1, meta)
    self.file_s.flush()

    revised_step_1 = trajectory_testing.STEP_2_1.model_copy(
        update={"message": "revised step 1"}
    )
    step_2_path = self.file_s.get_step_path(traj_id, 2)
    orig_write_text = file_store._write_text

    def fail_on_step_2(path: epath.Path, text: str) -> None:
      if path == step_2_path:
        raise _make_status_os_error(8)
      orig_write_text(path, text)

    with (
        mock.patch.object(
            file_store, "_write_text", autospec=True, side_effect=fail_on_step_2
        ),
        mock.patch.object(
            self.file_s._writer,
            "_on_batch_failed",
            wraps=self.file_s._writer._on_batch_failed,
        ) as mock_on_batch_failed,
        self.assertLogs(level=logging.ERROR),
    ):
      with self._hold_batch():
        self.file_s.add_step(revised_step_1, meta)
        self.file_s.add_step(trajectory_testing.STEP_2_2, meta)

    self.assertFalse(step_2_path.exists())
    mock_on_batch_failed.assert_called_once()
    failed_tasks, failed_exc = mock_on_batch_failed.call_args.args
    self.assertNotIsInstance(failed_exc, async_writer.RetryableBatchError)
    self.assertEqual(failed_exc.status.code, 8)
    self.assertEqual(
        [t.step.step_id for t in failed_tasks if t.step is not None],
        [2],
    )

  def test_add_step_on_rate_limit_error_transitions_to_batched_jsonl_chunking(
      self,
  ) -> None:
    self._configure_batch_writer(max_items=4, step_up=False)
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    step_1, step_2, step_3, step_4, step_5 = (
        trajectory_testing.TRAJECTORY_2.steps
    )
    meta = trajectory_testing.METADATA_2
    metrics_path = self.file_s.get_trajectory_metrics_path(traj_id)
    metrics_tmp_path = metrics_path.parent / f".{metrics_path.name}.tmp"
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text

    def fail_metrics_once(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> Any:
      if path_self == metrics_tmp_path:
        raise _make_status_os_error(8)
      return orig_write_text(path_self, *args, **kwargs)

    # Phase 1: unbatched write of step 1 writes step_000001.json.
    self.file_s.add_step(step_1, meta)
    self.file_s.flush()
    # Phase 2: rate-limit error on metrics write automatically enables batching.
    with (
        mock.patch.object(
            path_cls, "write_text", autospec=True, side_effect=fail_metrics_once
        ),
        self.assertLogs(level=logging.ERROR),
    ):
      self.file_s.update_metrics(
          traj_id, trajectory_lib.TrajectoryMetrics(extra={"k": 1})
      )
      self.file_s.flush()
    wait_after_error = self.file_s._writer.batch_wait_s
    # Phase 3: subsequent 4 steps fill max_items=4 and flush as a .jsonl chunk.
    self.file_s.add_step(step_2, meta)
    self.file_s.add_step(step_3, meta)
    self.file_s.add_step(step_4, meta)
    self.file_s.add_step(step_5, meta)
    self.file_s.flush()

    self.assertTrue(self.file_s.get_step_path(traj_id, 1).exists())
    self.assertAlmostEqual(wait_after_error, 1.0)
    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 2, 5).exists())
    self.assertAlmostEqual(self.file_s._writer.batch_wait_s, 0.8)
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(recovered, trajectory_testing.TRAJECTORY_2)

  def test_init_with_custom_batch_config_exposes_batching_property(
      self,
  ) -> None:
    custom_batch = async_writer.BatchConfig(max_items=16, max_wait_s=0.5)
    file_s = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir,
        batching=custom_batch,
    )
    self.addCleanup(file_s.close)

    self.assertEqual(file_s.batching, custom_batch)

  @parameterized.named_parameters(
      dict(testcase_name="status_os_not_found", exc=_make_status_os_error(5)),
      dict(testcase_name="tf_not_found", exc=_make_tf_error(5)),
      dict(testcase_name="http_404", exc=_FakeHttpError(404)),
  )
  def test_read_text_or_none_on_remote_not_found_skips_exists_check(
      self, exc: Exception
  ) -> None:
    missing_path = self.tmp_dir / "missing.json"
    path_cls = type(self.tmp_dir)
    with (
        mock.patch.object(
            path_cls, "read_text", autospec=True, side_effect=exc
        ),
        mock.patch.object(path_cls, "exists", autospec=True) as mock_exists,
    ):
      self.assertIsNone(file_store._read_text_or_none(missing_path))
      mock_exists.assert_not_called()

  def test_get_trajectories_metadata_on_remote_store_skips_exists_and_is_dir(
      self,
  ) -> None:
    self.file_s.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.file_s.flush()
    path_cls = type(self.tmp_dir)

    with (
        mock.patch.object(
            file_store, "_is_local_filesystem", return_value=False
        ),
        mock.patch.object(path_cls, "exists", autospec=True) as mock_exists,
        mock.patch.object(path_cls, "is_dir", autospec=True) as mock_is_dir,
    ):
      metas = self.file_s.get_trajectories_metadata()

    self.assertEqual(
        metas,
        {trajectory_testing.TRAJECTORY_ID_1: trajectory_testing.METADATA_1},
    )
    mock_exists.assert_not_called()
    mock_is_dir.assert_not_called()

  def test_get_trajectories_metadata_on_missing_remote_root_dir_returns_empty(
      self,
  ) -> None:
    path_cls = type(self.tmp_dir)

    with (
        mock.patch.object(
            file_store, "_is_local_filesystem", return_value=False
        ),
        mock.patch.object(
            path_cls,
            "iterdir",
            autospec=True,
            side_effect=_make_status_os_error(5),
        ),
        mock.patch.object(path_cls, "exists", autospec=True) as mock_exists,
    ):
      metas = self.file_s.get_trajectories_metadata()

    self.assertEqual(metas, {})
    mock_exists.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name="local_posix", is_local=True),
      dict(testcase_name="remote_object_store", is_local=False),
  )
  def test_add_step_in_batch_mode_on_reopened_store_seeds_persisted_step_ids(
      self, is_local: bool
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    step_1, step_2, step_3, step_4, step_5 = (
        trajectory_testing.TRAJECTORY_2.steps
    )
    with file_store.FileTrajectoryStore(root_dir=self.tmp_dir) as first_store:
      first_store.add_step(step_1, meta)
      first_store.add_step(step_2, meta)
      first_store.flush()
    revised_step_1 = step_1.model_copy(
        update={"message": "step 1 after restart"}
    )
    revised_step_2 = step_2.model_copy(
        update={"message": "step 2 after restart"}
    )

    with (
        mock.patch.object(
            file_store, "_is_local_filesystem", return_value=is_local
        ),
        self._hold_batch(),
    ):
      self.file_s.add_step(revised_step_1, meta)
      self.file_s.add_step(revised_step_2, meta)
      self.file_s.add_step(step_3, meta)
      self.file_s.add_step(step_4, meta)
      self.file_s.add_step(step_5, meta)

    self.assertFalse(self.file_s.get_steps_chunk_path(traj_id, 1, 5).exists())
    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 3, 5).exists())
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(
        [s.message for s in recovered.steps],
        [
            "step 1 after restart",
            "step 2 after restart",
            step_3.message,
            step_4.message,
            step_5.message,
        ],
    )

  def test_reopened_store_single_write_then_zero_wait_batch_preserves_revisions(
      self,
  ) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta = trajectory_testing.METADATA_2
    step_1, step_2, step_3, step_4, step_5 = (
        trajectory_testing.TRAJECTORY_2.steps
    )
    with file_store.FileTrajectoryStore(root_dir=self.tmp_dir) as first_store:
      for step in (step_1, step_2, step_3):
        first_store.add_step(step, meta)
        first_store.flush()
    revised_step_1 = step_1.model_copy(update={"message": "step 1 revised"})
    revised_step_2 = step_2.model_copy(update={"message": "step 2 revised"})
    revised_step_3 = step_3.model_copy(update={"message": "step 3 revised"})

    # Writing step 1 alone caches `_max_step_id_by_trajectory_id[traj_id] = 1`
    # without seeding from disk; the subsequent zero-wait multi-step batch must
    # still seed disk max step_id=3 so steps 2 and 3 overwrite their `.json`
    # files instead of writing a chunk shadowed by the pre-existing files.
    self.file_s.add_step(revised_step_1, meta)
    self.file_s.flush()
    with self._hold_batch(step_up=False):
      self.file_s.add_step(revised_step_2, meta)
      self.file_s.add_step(revised_step_3, meta)
      self.file_s.add_step(step_4, meta)
      self.file_s.add_step(step_5, meta)

    self.assertEqual(self.file_s._writer.batch_wait_s, 0.0)
    self.assertFalse(self.file_s.get_steps_chunk_path(traj_id, 2, 5).exists())
    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 4, 5).exists())
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(
        [s.message for s in recovered.steps],
        [
            "step 1 revised",
            "step 2 revised",
            "step 3 revised",
            step_4.message,
            step_5.message,
        ],
    )

  def test_zero_wait_coalesces_backlogged_steps_and_metadata(self) -> None:
    traj_id = trajectory_testing.TRAJECTORY_ID_2
    meta_v1 = trajectory_testing.METADATA_2.model_copy(
        update={"notes": "running"}
    )
    meta_v2 = trajectory_testing.METADATA_2.model_copy(
        update={"notes": "completed"}
    )
    step_1, step_2, step_3, step_4, _ = trajectory_testing.TRAJECTORY_2.steps
    first_write_started = threading.Event()
    unblock_first_write = threading.Event()
    self.addCleanup(unblock_first_write.set)
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text
    first_step_tmp = (
        self.file_s.get_trajectory_dir(traj_id) / ".step_000001.json.tmp"
    )

    def block_first_step_write(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> Any:
      if path_self == first_step_tmp and not first_write_started.is_set():
        first_write_started.set()
        unblock_first_write.wait(timeout=_CONCURRENT_READ_TIMEOUT_SECONDS)
      return orig_write_text(path_self, *args, **kwargs)

    with mock.patch.object(
        path_cls,
        "write_text",
        autospec=True,
        side_effect=block_first_step_write,
    ):
      self.file_s.add_step(step_1, meta_v1)
      self.assertTrue(
          first_write_started.wait(timeout=_CONCURRENT_READ_TIMEOUT_SECONDS)
      )
      for step, meta in (
          (step_2, meta_v1),
          (step_3, meta_v1),
          (step_4, meta_v2),
      ):
        self.file_s.add_step(step, meta)
      self.file_s.update_metadata(meta_v2)
      unblock_first_write.set()
      self.file_s.flush()

    self.assertEqual(self.file_s._writer.batch_wait_s, 0.0)
    self.assertTrue(self.file_s.get_steps_chunk_path(traj_id, 2, 4).exists())
    recovered = self.file_s.get_trajectories([traj_id])[traj_id]
    self.assertEqual(recovered.notes, "completed")
    self.assertEqual(recovered.steps, [step_1, step_2, step_3, step_4])

  def test_batch_writes_distinct_trajectories_concurrently(self) -> None:
    metas = [
        trajectory_testing.make_metadata(
            trajectory_id=f"parallel_traj_{idx}"
        ).model_copy(update={"notes": f"final_{idx}"})
        for idx in range(4)
    ]
    all_writes_started = threading.Event()
    barrier = threading.Barrier(
        len(metas),
        action=all_writes_started.set,
        timeout=_CONCURRENT_READ_TIMEOUT_SECONDS,
    )
    chunk_tmp_paths = {
        self.file_s.get_trajectory_dir(m.trajectory_id)
        / ".steps_000001_000002.jsonl.tmp"
        for m in metas
    }
    path_cls = type(self.tmp_dir)
    orig_write_text = path_cls.write_text

    def write_text_with_barrier(
        path_self: epath.Path, *args: Any, **kwargs: Any
    ) -> Any:
      if path_self in chunk_tmp_paths:
        barrier.wait()
      return orig_write_text(path_self, *args, **kwargs)

    with (
        mock.patch.object(
            path_cls,
            "write_text",
            autospec=True,
            side_effect=write_text_with_barrier,
        ),
        mock.patch.object(file_store, "_MAX_CACHED_METRICS", 2),
        self._hold_batch(step_up=False),
    ):
      for meta in metas:
        self.file_s.add_step(trajectory_testing.make_step(step_id=1), meta)
        self.file_s.add_step(trajectory_testing.make_step(step_id=2), meta)
        self.file_s.update_metrics(
            meta.trajectory_id,
            trajectory_lib.TrajectoryMetrics(
                extra={"traj": meta.trajectory_id}
            ),
        )

    self.assertTrue(all_writes_started.is_set())
    self.assertLessEqual(len(self.file_s._writer._metrics_by_trajectory_id), 2)
    traj_ids = [m.trajectory_id for m in metas]
    trajs = self.file_s.get_trajectories(traj_ids)
    metrics = self.file_s.get_trajectories_metrics(traj_ids)
    for meta in metas:
      traj = trajs[meta.trajectory_id]
      self.assertEqual([s.step_id for s in traj.steps], [1, 2])
      self.assertEqual(traj.notes, meta.notes)
      self.assertEqual(
          metrics[meta.trajectory_id].extra, {"traj": meta.trajectory_id}
      )

    with self.assertNoLogs(level=logging.WARNING):
      self.file_s.close()
    self.assertEmpty([
        thread.name
        for thread in threading.enumerate()
        if thread.name.startswith(file_store._WRITE_THREAD_NAME_PREFIX)
    ])

  def test_batch_falls_back_to_inline_writes_when_executor_rejects_submit(
      self,
  ) -> None:
    metas = [
        trajectory_testing.make_metadata(
            trajectory_id=f"shutdown_traj_{idx}"
        ).model_copy(update={"notes": f"done_{idx}"})
        for idx in range(3)
    ]
    real_executor = self.file_s._writer._get_write_executor()
    orig_submit = real_executor.submit
    submit_calls = 0

    def reject_after_first_submit(*args: Any, **kwargs: Any) -> Any:
      nonlocal submit_calls
      submit_calls += 1
      if submit_calls > 1:
        raise RuntimeError(
            "cannot schedule new futures after interpreter shutdown"
        )
      return orig_submit(*args, **kwargs)

    with (
        mock.patch.object(
            real_executor, "submit", side_effect=reject_after_first_submit
        ),
        self._hold_batch(step_up=False),
    ):
      for meta in metas:
        self.file_s.add_step(trajectory_testing.make_step(step_id=1), meta)
        self.file_s.add_step(trajectory_testing.make_step(step_id=2), meta)

    self.assertEqual(submit_calls, 2)
    self.assertEqual(self.file_s._writer.batch_wait_s, 0.0)
    trajs = self.file_s.get_trajectories([m.trajectory_id for m in metas])
    for meta in metas:
      traj = trajs[meta.trajectory_id]
      self.assertEqual([s.step_id for s in traj.steps], [1, 2])
      self.assertEqual(traj.notes, meta.notes)

  def test_telemetry_records_caller_stalls_write_latency_and_bytes(self):
    telemetry = telemetry_testing.RecordingTelemetry()

    root_dir = self.create_tempdir().full_path
    file_s = file_store.FileTrajectoryStore(
        root_dir=root_dir,
        run_id="run_otel",
        telemetry=telemetry,
    )
    self.addCleanup(file_s.close)

    step = trajectory_testing.make_step(step_id=1, message="数学 test payload")
    file_s.add_step(step, trajectory_testing.METADATA_1)
    file_s.update_metrics(
        trajectory_testing.TRAJECTORY_ID_1,
        trajectory_lib.TrajectoryMetrics(extra={"score": 1.0, "tag": "数学"}),
    )
    file_s.flush()
    file_s.get_trajectories_metadata([trajectory_testing.TRAJECTORY_ID_1])
    file_s.get_trajectories([trajectory_testing.TRAJECTORY_ID_1])
    file_s.get_trajectories_metrics([trajectory_testing.TRAJECTORY_ID_1])
    file_s.run_exists()
    file_s.close()

    self.assertEqual(telemetry.caller_ops["enqueue"], 2)
    self.assertEqual(telemetry.caller_ops["flush"], 1)
    self.assertEqual(telemetry.caller_ops["read"], 4)
    self.assertEqual(telemetry.caller_ops["close"], 1)
    self.assertGreaterEqual(telemetry.write_count, 1)
    self.assertEqual(telemetry.tasks_written, 2)
    self.assertGreater(telemetry.bytes_written["step"], 0)
    self.assertGreater(telemetry.bytes_written["metrics"], 0)

  def test_telemetry_lost_tasks_counts_retryable_and_replay_failures(self):
    telemetry = telemetry_testing.RecordingTelemetry()

    # 1. Retryable error on a 2-task trajectory batch counts both tasks as lost.
    writer = file_store._AsyncFileWriter(telemetry=telemetry)
    self.addCleanup(writer.close)
    traj_dir = epath.Path(self.create_tempdir().full_path) / "t1"
    step_tasks = [
        file_store._FileWriteTask(
            traj_dir=traj_dir,
            metadata=trajectory_testing.METADATA_1,
            step=trajectory_testing.STEP_1_1,
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir,
            metadata=trajectory_testing.METADATA_1,
            step=trajectory_testing.make_step(step_id=2),
        ),
    ]
    rate_limit_err = OSError("429 Too Many Requests")
    setattr(rate_limit_err, "code", 429)
    with mock.patch.object(
        writer, "_write_steps", autospec=True, side_effect=rate_limit_err
    ):
      writer._execute_batch(step_tasks)

    self.assertEqual(telemetry.lost_tasks["write_error"], 2)
    self.assertEqual(telemetry.tasks_written, 0)

    # 2. Partial commit (2 steps + metadata succeed, 2 queued metrics fail with
    # 429) accounts for both original metrics tasks as lost and both step tasks
    # as written despite coalesced synthetic handoff.
    partial_tasks = [
        file_store._FileWriteTask(
            traj_dir=traj_dir,
            metadata=trajectory_testing.METADATA_1,
            step=trajectory_testing.STEP_1_1,
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir,
            metadata=trajectory_testing.METADATA_1,
            step=trajectory_testing.make_step(step_id=2),
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir,
            trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
            metrics=trajectory_lib.TrajectoryMetrics(extra={"a": 1}),
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir,
            trajectory_id=trajectory_testing.TRAJECTORY_ID_1,
            metrics=trajectory_lib.TrajectoryMetrics(extra={"b": 2}),
        ),
    ]
    with mock.patch.object(
        writer, "_write_metrics", autospec=True, side_effect=rate_limit_err
    ):
      writer._execute_batch(partial_tasks)

    self.assertEqual(telemetry.lost_tasks["write_error"], 2 + 2)
    self.assertEqual(telemetry.tasks_written, 2)

    # 3. Non-retryable replay after committed chunk maps stripped metadata
    # copies back to original tasks so the poisoned task is lost once and the
    # healthy sibling is written once.
    traj_dir_2 = epath.Path(self.create_tempdir().full_path) / "t2"
    meta_ok = trajectory_testing.METADATA_2.model_copy(
        update={"extra": {"version": 1}}
    )
    meta_bad = trajectory_testing.METADATA_2.model_copy(
        update={"extra": {"version": 2}}
    )
    replay_tasks = [
        file_store._FileWriteTask(
            traj_dir=traj_dir_2,
            metadata=meta_ok,
            step=trajectory_testing.STEP_2_1,
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir_2,
            metadata=meta_bad,
            step=trajectory_testing.STEP_2_2,
        ),
    ]
    orig_write_metadata = writer._write_metadata

    def fail_on_meta_bad(task: file_store._FileWriteTask | None) -> None:
      if (
          task is not None
          and task.metadata is not None
          and task.metadata.extra == {"version": 2}
      ):
        raise ValueError("corrupt metadata")
      orig_write_metadata(task)

    with mock.patch.object(
        writer, "_write_metadata", autospec=True, side_effect=fail_on_meta_bad
    ):
      writer._execute_batch(replay_tasks)

    self.assertEqual(telemetry.lost_tasks["write_error"], 2 + 2 + 1)
    self.assertEqual(telemetry.tasks_written, 2 + 1)

    # 4. Single-task retryable metadata error after step commit maps the
    # stripped copy back to the original task (1 lost, 0 written).
    traj_dir_3 = epath.Path(self.create_tempdir().full_path) / "t3"
    meta_3 = trajectory_testing.make_metadata(trajectory_id="t3")
    single_task = file_store._FileWriteTask(
        traj_dir=traj_dir_3,
        metadata=meta_3,
        step=trajectory_testing.make_step(step_id=1),
    )
    with mock.patch.object(
        writer, "_write_metadata", autospec=True, side_effect=rate_limit_err
    ):
      writer._execute_batch([single_task])

    self.assertTrue((traj_dir_3 / "step_000001.json").exists())
    self.assertEqual(telemetry.lost_tasks["write_error"], 2 + 2 + 1 + 1)
    self.assertEqual(telemetry.tasks_written, 2 + 1)

    # 5. Retryable error during per-task replay of stripped metadata copies
    # maps tail tasks back to original ready_tasks (1 written, 1 lost).
    traj_dir_4 = epath.Path(self.create_tempdir().full_path) / "t4"
    meta_4_ok = trajectory_testing.make_metadata(trajectory_id="t4").model_copy(
        update={"extra": {"version": 1}}
    )
    meta_4_bad = trajectory_testing.make_metadata(
        trajectory_id="t4"
    ).model_copy(update={"extra": {"version": 2}})
    replay_retryable_tasks = [
        file_store._FileWriteTask(
            traj_dir=traj_dir_4,
            metadata=meta_4_ok,
            step=trajectory_testing.make_step(step_id=1),
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir_4,
            metadata=meta_4_bad,
            step=trajectory_testing.make_step(step_id=2),
        ),
    ]
    meta_bad_calls = 0

    def fail_bulk_then_429_on_replay(
        task: file_store._FileWriteTask | None,
    ) -> None:
      nonlocal meta_bad_calls
      if (
          task is not None
          and task.metadata is not None
          and task.metadata.extra == {"version": 2}
      ):
        meta_bad_calls += 1
        if meta_bad_calls == 1:
          raise ValueError("trigger individual replay")
        raise rate_limit_err
      orig_write_metadata(task)

    with mock.patch.object(
        writer,
        "_write_metadata",
        autospec=True,
        side_effect=fail_bulk_then_429_on_replay,
    ):
      writer._execute_batch(replay_retryable_tasks)

    self.assertTrue((traj_dir_4 / "steps_000001_000002.jsonl").exists())
    self.assertEqual(telemetry.lost_tasks["write_error"], 2 + 2 + 1 + 1 + 1)
    self.assertEqual(telemetry.tasks_written, 2 + 1 + 1)

    # 6. Multi-trajectory batch with healthy + coalesced-retryable + unexpected
    # error trajectories accounts for every original task without double-count.
    traj_dir_5a = epath.Path(self.create_tempdir().full_path) / "t5a"
    traj_dir_5b = epath.Path(self.create_tempdir().full_path) / "t5b"
    traj_dir_5c = epath.Path(self.create_tempdir().full_path) / "t5c"
    meta_5a = trajectory_testing.make_metadata(trajectory_id="t5a")
    meta_5c = trajectory_testing.make_metadata(trajectory_id="t5c")
    multi_tasks = [
        file_store._FileWriteTask(
            traj_dir=traj_dir_5a,
            metadata=meta_5a,
            step=trajectory_testing.make_step(step_id=1),
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir_5b,
            trajectory_id="t5b",
            metrics=trajectory_lib.TrajectoryMetrics(extra={"x": 1}),
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir_5b,
            trajectory_id="t5b",
            metrics=trajectory_lib.TrajectoryMetrics(extra={"y": 2}),
        ),
        file_store._FileWriteTask(
            traj_dir=traj_dir_5c,
            metadata=meta_5c,
            step=trajectory_testing.make_step(step_id=1),
        ),
    ]
    orig_write_batch = writer._write_trajectory_batch

    def fail_two_of_three(
        batch: async_writer.TrajectoryBatch[file_store._FileWriteTask],
        trajectory_tasks: Sequence[file_store._FileWriteTask],
    ) -> None:
      if batch.trajectory_id == "t5b":
        # Hand off 1 merged metrics task while mapping 2 original source tasks.
        raise async_writer.RetryableBatchError(
            (batch.merged_queued_metrics_task,),
            source_tasks=trajectory_tasks,
        ) from rate_limit_err
      if batch.trajectory_id == "t5c":
        raise RuntimeError("unexpected worker bug")
      orig_write_batch(batch, trajectory_tasks)

    with mock.patch.object(
        writer,
        "_write_trajectory_batch",
        autospec=True,
        side_effect=fail_two_of_three,
    ):
      writer._execute_batch(multi_tasks)

    self.assertEqual(
        telemetry.lost_tasks["write_error"], 2 + 2 + 1 + 1 + 1 + 2 + 1
    )
    self.assertEqual(telemetry.tasks_written, 2 + 1 + 1 + 1)


class FileTrajectoryStoreMetadataClsTest(
    store_testing.PersistentTrajectoryStoreMetadataClsTestCase
):
  """Contract tests for FileTrajectoryStore metadata_cls handling."""

  def setUp(self) -> None:
    super().setUp()
    self._root_dir = epath.Path(
        self.enter_context(tempfile.TemporaryDirectory())
    )

  def _create_store(self) -> trajectory_client.TrajectoryStore[Any]:
    file_s = file_store.FileTrajectoryStore(
        root_dir=self._root_dir,
        run_id="metadata_cls_run",
    )
    self.addCleanup(file_s.close)
    return file_s


class FileTrajectoryStoreConfigTest(
    store_testing.TrajectoryStoreConfigTestCase
):
  """Config contract tests for FileTrajectoryStore."""

  def _create_config(self) -> dict[str, Any]:
    return {
        "backend": "file",
        "root_dir": self.create_tempdir().full_path,
        "run_id": "run_1",
    }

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

  def test_to_config_without_run_id_raises_value_error(self) -> None:
    file_s = file_store.FileTrajectoryStore(
        root_dir=self.create_tempdir().full_path,
    )
    self.addCleanup(file_s.close)

    with self.assertRaisesRegex(ValueError, "run_id"):
      file_s.to_config()

  def test_copy_step_omitted_from_to_config(self) -> None:
    default_store = file_store.FileTrajectoryStore(
        root_dir=self.create_tempdir().full_path,
        run_id="run_default",
    )
    self.addCleanup(default_store.close)
    self.assertFalse(default_store.copy_step)
    self.assertNotIn("copy_step", default_store.to_config())

    copy_store = file_store.FileTrajectoryStore(
        root_dir=self.create_tempdir().full_path,
        run_id="run_copy",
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
    self.assertIsInstance(built_store, file_store.FileTrajectoryStore)
    assert isinstance(built_store, file_store.FileTrajectoryStore)
    self.assertEqual(built_store.copy_step, expected_copy_step)

  def test_max_read_workers_omitted_from_to_config(self) -> None:
    config = self._create_config()
    built_store = self._build_store({**config, "max_read_workers": 32})
    self.assertEqual(built_store.to_config(), config)

  def test_from_config_treats_none_max_read_workers_as_default(self) -> None:
    config = self._create_config()
    built_store = self._build_store({**config, "max_read_workers": None})
    self.assertIsInstance(built_store, file_store.FileTrajectoryStore)
    assert isinstance(built_store, file_store.FileTrajectoryStore)
    self.assertEqual(
        built_store._max_read_workers, file_store._MAX_READ_WORKERS
    )
    self.assertEqual(built_store.to_config(), config)

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -1),
  )
  def test_from_config_rejects_non_positive_max_read_workers(
      self, max_read_workers: int
  ) -> None:
    config = {**self._create_config(), "max_read_workers": max_read_workers}
    with self.assertRaisesRegex(ValueError, "max_read_workers"):
      self._build_store(config)

  @parameterized.named_parameters(
      ("bool_false", False),
      ("bool_true", True),
      ("float_fractional", 1.5),
      ("float_whole", 16.0),
      ("string", "16"),
  )
  def test_from_config_rejects_non_int_max_read_workers(
      self, max_read_workers: Any
  ) -> None:
    config = {**self._create_config(), "max_read_workers": max_read_workers}
    with self.assertRaisesRegex(TypeError, "max_read_workers"):
      self._build_store(config)

  def test_init_rejects_none_max_read_workers(self) -> None:
    with self.assertRaisesRegex(TypeError, "max_read_workers"):
      file_store.FileTrajectoryStore(
          root_dir=self.create_tempdir().full_path,
          run_id="run_invalid",
          max_read_workers=cast(Any, None),
      )

  def test_add_step_zero_copy_handover_by_default(self) -> None:
    class _UncopyableStep(trajectory_lib.Step):
      """Step subclass that fails if deep copied."""

      EXTENSIONS_KEY: ClassVar[str] = "uncopyable_test"

      def __deepcopy__(
          self, memo: dict[int, Any] | None = None
      ) -> "_UncopyableStep":
        raise AssertionError("step should not be deep copied")

    default_store = file_store.FileTrajectoryStore(
        root_dir=self.create_tempdir().full_path,
        run_id="run_zero_copy",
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

    copy_store = file_store.FileTrajectoryStore(
        root_dir=self.create_tempdir().full_path,
        run_id="run_defensive_copy",
        copy_step=True,
    )
    self.addCleanup(copy_store.close)
    with self.assertRaisesRegex(
        AssertionError, "step should not be deep copied"
    ):
      copy_store.add_step(step, trajectory_testing.METADATA_1)


class StreamingFsLoaderTest(parameterized.TestCase):
  """Unit tests for `_load_streaming_fs` and `_resolve_streaming_target`."""

  def setUp(self) -> None:
    super().setUp()
    file_store._reset_streaming_fs_cache()
    self.addCleanup(file_store._reset_streaming_fs_cache)

  def _make_fake_pafs(
      self, gcs_fs_factory: Callable[..., object]
  ) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        FileType=types.SimpleNamespace(NotFound=_FILE_TYPE_NOT_FOUND),
        GcsFileSystem=gcs_fs_factory,
    )

  def _make_fsspec_uri_path(self, uri: str) -> epath.Path:
    base_cls = _make_fsspec_path_cls(
        _ListingOnlyFsspecBackend(pathlib.Path("/unused"))
    )

    class _CustomUriPath(base_cls):

      def as_uri(self) -> str:
        return uri

    return _CustomUriPath("gs://b/x")

  def _patch_load_streaming_fs(
      self, fake_fs: object
  ) -> contextlib.AbstractContextManager[mock.MagicMock]:
    return mock.patch.object(
        file_store,
        "_load_streaming_fs",
        autospec=True,
        spec_set=True,
        return_value=(fake_fs, _FILE_TYPE_NOT_FOUND),
    )

  def test_load_streaming_fs_for_gcs_uses_bounded_retry_limit_and_caches(
      self,
  ) -> None:
    fake_fs = object()
    retry_limits: list[Any] = []

    def _make_gcs_fs(*, retry_time_limit: Any) -> object:
      retry_limits.append(retry_time_limit)
      return fake_fs

    with mock.patch.object(
        importlib,
        "import_module",
        autospec=True,
        return_value=self._make_fake_pafs(_make_gcs_fs),
    ):
      first = file_store._load_streaming_fs()
      second = file_store._load_streaming_fs()

    self.assertEqual(retry_limits, [file_store._STREAMING_FS_RETRY_TIME_LIMIT])
    self.assertEqual(first, (fake_fs, _FILE_TYPE_NOT_FOUND))
    self.assertEqual(second, first)

  def test_load_streaming_fs_when_import_fails_returns_none(self) -> None:
    with mock.patch.object(
        importlib,
        "import_module",
        autospec=True,
        side_effect=ImportError("No pyarrow"),
    ) as mock_import:
      first = file_store._load_streaming_fs()
      second = file_store._load_streaming_fs()

    self.assertIsNone(first)
    self.assertIsNone(second)
    mock_import.assert_called_once()

  def test_load_streaming_fs_when_init_fails_logs_warning_and_returns_none(
      self,
  ) -> None:
    init_calls = 0

    def _failing_gcs_fs(*, retry_time_limit: Any) -> object:
      nonlocal init_calls
      del retry_time_limit
      init_calls += 1
      raise OSError("credential lookup failed")

    with (
        mock.patch.object(
            importlib,
            "import_module",
            autospec=True,
            return_value=self._make_fake_pafs(_failing_gcs_fs),
        ),
        self.assertLogs(level="WARNING") as logs,
    ):
      first = file_store._load_streaming_fs()
      second = file_store._load_streaming_fs()

    self.assertIsNone(first)
    self.assertIsNone(second)
    self.assertEqual(init_calls, 1)
    self.assertLen(logs.output, 1)
    self.assertIn("credential lookup failed", logs.output[0])

  def test_load_streaming_fs_concurrent_cold_start_initializes_once(
      self,
  ) -> None:
    fake_fs = object()
    init_calls = 0
    num_threads = 4
    start_barrier = threading.Barrier(num_threads)

    def _slow_gcs_fs(*, retry_time_limit: Any) -> object:
      nonlocal init_calls
      del retry_time_limit
      init_calls += 1
      time.sleep(0.05)
      return fake_fs

    results: list[Any] = [None] * num_threads

    def _worker(idx: int) -> None:
      start_barrier.wait(timeout=5.0)
      results[idx] = file_store._load_streaming_fs()

    with mock.patch.object(
        importlib,
        "import_module",
        autospec=True,
        return_value=self._make_fake_pafs(_slow_gcs_fs),
    ):
      threads = [
          threading.Thread(target=_worker, args=(i,))
          for i in range(num_threads)
      ]
      for thread in threads:
        thread.start()
      for thread in threads:
        thread.join(timeout=5.0)

    self.assertEqual(init_calls, 1)
    self.assertEqual(results, [(fake_fs, _FILE_TYPE_NOT_FOUND)] * num_threads)

  def test_load_streaming_fs_hot_path_skips_lock(self) -> None:
    fake_fs = object()

    with mock.patch.object(
        importlib,
        "import_module",
        autospec=True,
        return_value=self._make_fake_pafs(lambda *, retry_time_limit: fake_fs),
    ):
      first = file_store._load_streaming_fs()
      with file_store._streaming_fs_lock:
        second = file_store._load_streaming_fs()

    self.assertEqual(first, (fake_fs, _FILE_TYPE_NOT_FOUND))
    self.assertEqual(second, first)

  def test_reset_streaming_fs_cache_replaces_held_lock_and_reinitializes(
      self,
  ) -> None:
    created: list[object] = []

    def _make_gcs_fs(*, retry_time_limit: Any) -> object:
      del retry_time_limit
      fs = object()
      created.append(fs)
      return fs

    with mock.patch.object(
        importlib,
        "import_module",
        autospec=True,
        return_value=self._make_fake_pafs(_make_gcs_fs),
    ):
      first = file_store._load_streaming_fs()
      old_lock = file_store._streaming_fs_lock
      with old_lock:
        file_store._reset_streaming_fs_cache()
        self.assertIsNot(file_store._streaming_fs_lock, old_lock)
        second = file_store._load_streaming_fs()

    self.assertLen(created, 2)
    self.assertEqual(first, (created[0], _FILE_TYPE_NOT_FOUND))
    self.assertEqual(second, (created[1], _FILE_TYPE_NOT_FOUND))

  def test_resolve_streaming_target_accepts_gcs_scheme(self) -> None:
    fake_fs = _LocalStreamingFs(pathlib.Path("/unused"))
    gcs_path = self._make_fsspec_uri_path("gcs://test-bucket/dir/step.json")

    with self._patch_load_streaming_fs(fake_fs):
      target = file_store._resolve_streaming_target(gcs_path)

    self.assertEqual(
        target,
        (fake_fs, "test-bucket/dir/step.json", _FILE_TYPE_NOT_FOUND),
    )

  def test_resolve_streaming_target_on_non_fsspec_path_returns_none(
      self,
  ) -> None:
    local_path = epath.Path(self.create_tempdir().full_path)

    self.assertIsNone(file_store._resolve_streaming_target(local_path))

  def test_resolve_streaming_target_on_non_fsspec_gcs_path_returns_none(
      self,
  ) -> None:
    class _NativeGcsPath(epath_gpath._GPath):
      _backend = epath_backend.os_backend

      def as_uri(self) -> str:
        return "gs://test-bucket/dir/step.json"

    class _NonGPath:

      def as_uri(self) -> str:
        return "gs://test-bucket/dir/step.json"

    with self._patch_load_streaming_fs(object()) as mock_load:
      self.assertIsNone(
          file_store._resolve_streaming_target(_NativeGcsPath("gs://b/x"))
      )
      self.assertIsNone(
          file_store._resolve_streaming_target(cast(epath.Path, _NonGPath()))
      )
    mock_load.assert_not_called()

  @parameterized.named_parameters(
      ("file_uri", "file:///tmp/target.json"),
      ("s3_uri", "s3://test-bucket/target.json"),
      ("abfss_uri", "abfss://container@account/dir/step.json"),
      ("empty_scheme", "://test-bucket/target.json"),
      ("empty_bucket", "gs://"),
      ("missing_scheme", "/tmp/target.json"),
  )
  def test_resolve_streaming_target_on_unsupported_uri_returns_none(
      self, uri: str
  ) -> None:
    path = self._make_fsspec_uri_path(uri)

    with self._patch_load_streaming_fs(object()) as mock_load:
      self.assertIsNone(file_store._resolve_streaming_target(path))
    mock_load.assert_not_called()


class FileTrajectoryStoreStreamingFsTest(parameterized.TestCase):
  """Tests verifying GIL-free streaming I/O routing on fsspec GCS paths."""

  def setUp(self) -> None:
    super().setUp()
    self.tmp_root = pathlib.Path(self.create_tempdir().full_path)
    self.streaming_fs = _LocalStreamingFs(self.tmp_root)
    self.load_fs_mock = self.enter_context(
        mock.patch.object(
            file_store,
            "_load_streaming_fs",
            autospec=True,
            spec_set=True,
            return_value=(self.streaming_fs, _FILE_TYPE_NOT_FOUND),
        )
    )
    self.listing_backend = _ListingOnlyFsspecBackend(self.tmp_root)
    self.gcs_path_cls = _make_fsspec_path_cls(
        self.listing_backend, uri_example="gs://test-bucket/root"
    )
    self.gcs_store = file_store.FileTrajectoryStore(
        root_dir=self.gcs_path_cls("gs://test-bucket/trajectories"),
        run_id="run_stream",
    )
    self.addCleanup(self.gcs_store.close)

  def test_run_exists_once_an_object_is_written_under_run(self) -> None:
    sibling = file_store.FileTrajectoryStore(
        root_dir=self.gcs_path_cls("gs://test-bucket/trajectories"),
        run_id="other_run",
    )
    self.addCleanup(sibling.close)
    self.assertFalse(self.gcs_store.run_exists())

    self.gcs_store.add_step(
        trajectory_testing.STEP_1_1, trajectory_testing.METADATA_1
    )
    self.gcs_store.flush()

    self.assertTrue(self.gcs_store.run_exists())
    self.assertFalse(sibling.run_exists())

  def test_run_exists_is_false_when_run_path_is_an_object(self) -> None:
    """Verifies an object named like the run is not reported as the run."""
    run_path = self.tmp_root / "test-bucket" / "trajectories" / "not_a_run"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text("unrelated")
    gcs_s = file_store.FileTrajectoryStore(
        root_dir=self.gcs_path_cls("gs://test-bucket/trajectories"),
        run_id="not_a_run",
    )
    self.addCleanup(gcs_s.close)

    self.assertFalse(gcs_s.run_exists())

  def test_run_exists_on_access_error_raises(self) -> None:
    """Verifies a denied access raises rather than reading as a missing run."""
    with (
        mock.patch.object(
            self.listing_backend,
            "exists",
            autospec=True,
            side_effect=PermissionError("Forbidden"),
        ),
        # Like `tf.io.gfile.isdir` and fsspec's `isdir`, which return False on
        # any error.
        mock.patch.object(
            self.listing_backend, "isdir", autospec=True, return_value=False
        ),
        self.assertRaises(PermissionError),
    ):
      self.gcs_store.run_exists()

  def test_add_step_and_get_trajectories_round_trip_via_streaming_fs(
      self,
  ) -> None:
    meta = trajectory_testing.METADATA_1
    traj_id = meta.trajectory_id

    self.gcs_store.add_step(trajectory_testing.STEP_1_1, meta)
    self.gcs_store.flush()
    trajectories = self.gcs_store.get_trajectories([traj_id])

    self.load_fs_mock.assert_called()
    self.assertEqual(
        self.gcs_store.get_trajectories_metadata([traj_id]), {traj_id: meta}
    )
    self.assertSequenceEqual(
        trajectories[traj_id].steps, [trajectory_testing.STEP_1_1]
    )
    self.assertNotEmpty(self.streaming_fs.open_output_stream_calls)
    for _, compression in self.streaming_fs.open_output_stream_calls:
      self.assertIsNone(compression)
    self.assertNotEmpty(self.streaming_fs.open_input_stream_calls)
    for (
        _,
        compression,
        buffer_size,
    ) in self.streaming_fs.open_input_stream_calls:
      self.assertIsNone(compression)
      self.assertEqual(buffer_size, file_store._STREAMING_FS_READ_BUFFER_BYTES)

  def test_get_trajectories_metadata_on_empty_run_returns_empty_dict(
      self,
  ) -> None:
    self.assertEqual(self.gcs_store.get_trajectories_metadata(), {})

  def test_get_trajectories_metadata_on_file_not_found_skips_probe(
      self,
  ) -> None:
    with self.assertRaises(trajectory_client.TrajectoryMetadataNotFoundError):
      self.gcs_store.get_trajectories_metadata(["missing"])
    self.assertEmpty(self.streaming_fs.get_file_info_calls)

  @parameterized.named_parameters(
      ("bare_os_error", OSError("Arrow IOError")),
      (
          "not_found_status_without_errno",
          OSError("google::cloud::Status(NOT_FOUND: object does not exist)"),
      ),
  )
  def test_get_trajectories_metadata_on_os_error_for_missing_object_raises_not_found(
      self, exc: OSError
  ) -> None:
    self.streaming_fs.raise_on_open_input = exc

    with self.assertRaises(trajectory_client.TrajectoryMetadataNotFoundError):
      self.gcs_store.get_trajectories_metadata(["missing"])
    self.assertNotEmpty(self.streaming_fs.get_file_info_calls)

  def test_get_trajectories_metadata_on_os_error_for_existing_object_reraises(
      self,
  ) -> None:
    meta_file = (
        self.tmp_root
        / "test-bucket/trajectories/run_stream/traj_t1/metadata.json"
    )
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_bytes(b"{}")
    self.streaming_fs.raise_on_open_input = OSError(
        "Arrow IOError: read failed"
    )

    with self.assertRaisesRegex(OSError, "Arrow IOError: read failed"):
      self.gcs_store.get_trajectories_metadata(["t1"])
    self.assertNotEmpty(self.streaming_fs.get_file_info_calls)

  @parameterized.named_parameters(
      ("os_error", OSError("probe timeout")),
      ("non_os_error", RuntimeError("ArrowCapacityError: throttled")),
  )
  def test_get_trajectories_metadata_when_probe_raises_preserves_original_error(
      self, probe_exc: Exception
  ) -> None:
    self.streaming_fs.raise_on_open_input = OSError("Arrow IOError: unexpected")
    self.streaming_fs.raise_on_get_file_info = probe_exc

    with self.assertRaisesRegex(OSError, "Arrow IOError: unexpected"):
      self.gcs_store.get_trajectories_metadata(["t1"])

  @parameterized.named_parameters(
      ("permission_denied", PermissionError("Permission denied")),
      ("unavailable", OSError("google::cloud::Status(UNAVAILABLE: retry)")),
      (
          "deadline_exceeded",
          OSError("google::cloud::Status(DEADLINE_EXCEEDED: timeout)"),
      ),
      ("internal", OSError("google::cloud::Status(INTERNAL: backend 500)")),
      (
          "failed_precondition",
          OSError("google::cloud::Status(FAILED_PRECONDITION: mismatch)"),
      ),
  )
  def test_get_trajectories_metadata_skips_probe_on_permission_or_transient_error(
      self, exc: OSError
  ) -> None:
    self.streaming_fs.raise_on_open_input = exc

    with self.assertRaises(type(exc)):
      self.gcs_store.get_trajectories_metadata(["t1"])
    self.assertEmpty(self.streaming_fs.get_file_info_calls)

  def test_add_step_and_get_trajectories_when_pyarrow_unavailable_fall_back_to_epath(
      self,
  ) -> None:
    self.load_fs_mock.return_value = None
    self.listing_backend.allow_open = True
    meta = trajectory_testing.METADATA_1
    traj_id = meta.trajectory_id

    self.gcs_store.add_step(trajectory_testing.STEP_1_1, meta)
    self.gcs_store.flush()
    trajectories = self.gcs_store.get_trajectories([traj_id])

    self.assertNotEmpty(self.listing_backend.open_calls)
    self.assertEmpty(self.streaming_fs.open_input_stream_calls)
    self.assertSequenceEqual(
        trajectories[traj_id].steps, [trajectory_testing.STEP_1_1]
    )

  def test_get_trajectories_non_strict_marks_incomplete_on_missing_step_os_error(
      self,
  ) -> None:
    meta = trajectory_testing.METADATA_1.model_copy(
        update={"status": "completed", "total_reward": 1.0}
    )
    traj_id = meta.trajectory_id
    step_2 = trajectory_testing.STEP_1_1.model_copy(update={"step_id": 2})
    self.gcs_store.add_step(trajectory_testing.STEP_1_1, meta)
    self.gcs_store.flush()
    self.gcs_store.add_step(step_2, meta)
    self.gcs_store.flush()
    self.streaming_fs.vanish_on_open_suffix = "step_000002.json"

    trajectories = self.gcs_store.get_trajectories([traj_id], strict=False)

    self.assertSequenceEqual(
        trajectories[traj_id].steps, [trajectory_testing.STEP_1_1]
    )
    self.assertIsNone(trajectories[traj_id].status)
    self.assertIsNone(trajectories[traj_id].total_reward)

  @parameterized.named_parameters(
      (
          "unavailable",
          OSError("google::cloud::Status(UNAVAILABLE: retry)"),
          True,
      ),
      ("aborted", OSError("google::cloud::Status(ABORTED: contention)"), True),
      (
          "deadline_exceeded",
          OSError("google::cloud::Status(DEADLINE_EXCEEDED: timeout)"),
          True,
      ),
      (
          "internal",
          OSError("google::cloud::Status(INTERNAL: backend failure)"),
          True,
      ),
      (
          "resource_exhausted_non_os_error",
          Exception("google::cloud::Status(RESOURCE_EXHAUSTED: rate limit)"),
          True,
      ),
      (
          "gcs_permission_denied",
          OSError("google::cloud::Status(PERMISSION_DENIED: forbidden)"),
          False,
      ),
      (
          "gcs_not_found",
          OSError("google::cloud::Status(NOT_FOUND: missing bucket)"),
          False,
      ),
      ("permission_denied_plain", OSError("Permission denied"), False),
      (
          "token_only_in_object_path",
          OSError("Permission denied on gs://b/traj_ABORTED_1/step.json"),
          False,
      ),
  )
  def test_is_retryable_error_recognizes_streaming_error_status_prefix(
      self, exc: Exception, expected: bool
  ) -> None:
    self.assertEqual(self.gcs_store._writer._is_retryable_error(exc), expected)

  def test_is_retryable_error_with_structured_code_ignores_msg(
      self,
  ) -> None:
    class _CodedOsError(OSError):
      code = 403

    exc = _CodedOsError("google::cloud::Status(UNAVAILABLE: misleading)")
    self.assertFalse(self.gcs_store._writer._is_retryable_error(exc))

    class _UnknownCodedOsError(OSError):
      code = 418

    unknown_exc = _UnknownCodedOsError(
        "google::cloud::Status(UNAVAILABLE: misleading)"
    )
    self.assertFalse(self.gcs_store._writer._is_retryable_error(unknown_exc))


class RealPyArrowFsTest(absltest.TestCase):
  """Smoke tests against real `pyarrow.fs` when installed (e.g. OSS CI)."""

  def setUp(self) -> None:
    super().setUp()
    file_store._reset_streaming_fs_cache()
    self.addCleanup(file_store._reset_streaming_fs_cache)

  def _import_pafs_or_skip(self) -> Any:
    try:
      return importlib.import_module("pyarrow.fs")
    except ImportError:
      self.skipTest("pyarrow is not installed.")

  def test_streaming_read_and_write_round_trip_with_real_pyarrow_local_fs(
      self,
  ) -> None:
    pafs = self._import_pafs_or_skip()
    local_fs = pafs.LocalFileSystem()
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    target_file = tmp_dir / "step_000001.json"
    missing_file = tmp_dir / "missing.json"
    target_path = epath.Path(target_file)
    missing_path = epath.Path(missing_file)
    payload = '{"step_id":1,"message":"hello"}'

    def _resolve(path: epath.Path) -> tuple[Any, str, object] | None:
      return (local_fs, str(path), pafs.FileType.NotFound)

    with mock.patch.object(
        file_store,
        "_resolve_streaming_target",
        autospec=True,
        side_effect=_resolve,
    ):
      file_store._write_text(target_path, payload)
      read_bytes = file_store._read_bytes(target_path)
      read_text = file_store._read_text_or_none(target_path)
      missing_text = file_store._read_text_or_none(missing_path)

    self.assertEqual(read_bytes, payload.encode("utf-8"))
    self.assertEqual(read_text, payload)
    self.assertIsNone(missing_text)
    self.assertEqual(
        local_fs.get_file_info(str(missing_file)).type,
        pafs.FileType.NotFound,
    )
    with self.assertRaises(FileNotFoundError):
      file_store._read_streaming_bytes(
          local_fs, str(missing_file), pafs.FileType.NotFound
      )

  def test_load_streaming_fs_constructs_real_pyarrow_gcs_filesystem(
      self,
  ) -> None:
    pafs = self._import_pafs_or_skip()
    try:
      gcs_fs_cls = pafs.GcsFileSystem
    except (AttributeError, ImportError):
      self.skipTest("pyarrow built without GcsFileSystem.")

    loaded = file_store._load_streaming_fs()

    if loaded is None:
      self.fail(
          "Expected _load_streaming_fs() to return a GcsFileSystem tuple."
      )
    fs, not_found_type = loaded
    self.assertIsInstance(fs, gcs_fs_cls)
    self.assertEqual(not_found_type, pafs.FileType.NotFound)


if __name__ == "__main__":
  absltest.main()
