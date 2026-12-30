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

"""File-based implementation for Trajectory Store."""

import collections
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent import futures
import contextlib
import dataclasses
import datetime
import functools
import http
import importlib
import itertools
import os
import re
import threading
import types
from typing import Any, ClassVar, Final, TypeVar

from absl import logging
from etils import epath
from etils.epath import backend as epath_backend
from etils.epath import gpath as epath_gpath
import pydantic
from tunix.trajectory import async_writer
from tunix.trajectory import base_store as store
from tunix.trajectory import telemetry as telemetry_lib
from tunix.trajectory import trajectory as trajectory_lib

MetadataT = TypeVar("MetadataT", bound=trajectory_lib.TrajectoryMetadata)

_METADATA_FILENAME: Final[str] = "metadata.json"
_METRICS_FILENAME: Final[str] = "metrics.json"
_TRAJECTORY_DIR_PREFIX: Final[str] = "traj_"
# Characters allowed in a trajectory_id: ASCII letters, digits, underscores, and
# hyphens. Shared between `_TRAJECTORY_ID_REGEX` and `_TRAJECTORY_DIR_REGEX` so
# that every ID written to disk is discoverable when listing trajectory
# directories.
_TRAJECTORY_ID_PATTERN: Final[str] = r"[a-zA-Z0-9_\-]+"
_TRAJECTORY_ID_REGEX: Final[re.Pattern[str]] = re.compile(
    rf"^{_TRAJECTORY_ID_PATTERN}$"
)
_TRAJECTORY_DIR_REGEX: Final[re.Pattern[str]] = re.compile(
    rf"^{_TRAJECTORY_DIR_PREFIX}({_TRAJECTORY_ID_PATTERN})$"
)
_STEP_FILENAME_TEMPLATE: Final[str] = "step_{step_id:06d}.json"
_STEP_FILENAME_REGEX: Final[re.Pattern[str]] = re.compile(r"^step_(\d+)\.json$")
_STEPS_CHUNK_FILENAME_TEMPLATE: Final[str] = (
    "steps_{first_step_id:06d}_{last_step_id:06d}.jsonl"
)
_STEPS_CHUNK_FILENAME_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^steps_(\d+)_(\d+)\.jsonl$"
)
# Canonical `grpc.StatusCode` numbers on an exception's `status.code` (e.g.
# a status-coded `OSError`) or `tf.errors.OpError.error_code` indicating
# transient throttling or outages.
_RETRYABLE_GRPC_STATUS_CODES: Final[frozenset[int]] = frozenset({
    4,  # DEADLINE_EXCEEDED.
    8,  # RESOURCE_EXHAUSTED.
    10,  # ABORTED.
    13,  # INTERNAL.
    14,  # UNAVAILABLE.
})
# Standard HTTP status codes on cloud storage exceptions indicating transient
# throttling, contention, or server errors.
_RETRYABLE_HTTP_STATUS_CODES: Final[frozenset[int]] = frozenset({
    http.HTTPStatus.REQUEST_TIMEOUT,
    http.HTTPStatus.CONFLICT,
    http.HTTPStatus.TOO_MANY_REQUESTS,
    http.HTTPStatus.INTERNAL_SERVER_ERROR,
    http.HTTPStatus.BAD_GATEWAY,
    http.HTTPStatus.SERVICE_UNAVAILABLE,
    http.HTTPStatus.GATEWAY_TIMEOUT,
})
# Combined numeric allowlist (gRPC codes 0..16 and HTTP codes 400..599 are
# disjoint, and exceptions such as `grpc.RpcError.code()` expose gRPC codes on
# `.code`).
_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = (
    _RETRYABLE_GRPC_STATUS_CODES | _RETRYABLE_HTTP_STATUS_CODES
)
# Status code prefix emitted by `pyarrow.fs.GcsFileSystem`
# (`google-cloud-cpp`), e.g. `google::cloud::Status(UNAVAILABLE: ...)`.
_GCS_STATUS_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"google::cloud::Status\(([A-Z_]+):"
)
# `google-cloud-cpp` status names indicating transient GCS throttling or outage.
_RETRYABLE_GCS_STATUS_NAMES: Final[frozenset[str]] = frozenset({
    "ABORTED",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
})
# Canonical `grpc.StatusCode.NOT_FOUND` (5) and HTTP 404 status codes raised by
# cloud storage backends (status-coded `OSError`, `tf.errors.NotFoundError`,
# `GoogleAPICallError`) when an object or prefix does not exist.
_NOT_FOUND_STATUS_CODE: Final[int] = 5
_NOT_FOUND_HTTP_STATUS_CODE: Final[int] = 404
# Default maximum number of threads that each read call uses to access files in
# parallel, which hides the per-file latency of remote filesystems such as GCS.
# Only file access runs on these threads: parsing holds the GIL, so the calling
# thread parses the files in order while later files are still being read. On a
# local disk, where file access is fast, starting the threads and handing the
# GIL between them and the calling thread make reads somewhat slower than
# reading the files one by one.
_MAX_READ_WORKERS: Final[int] = 16
# Name prefix of the threads that read files.
_READ_THREAD_NAME_PREFIX: Final[str] = "FileTrajectoryStoreReader"
# Maximum number of worker threads used to persist distinct trajectories in
# parallel within a single batch, hiding per-object RPC latency on remote object
# stores such as GCS while keeping writes strictly ordered within each
# trajectory.
_MAX_WRITE_WORKERS: Final[int] = 16
# Name prefix of the threads that write trajectory batches in parallel.
_WRITE_THREAD_NAME_PREFIX: Final[str] = "FileTrajectoryStoreWriter"
# Maximum number of trajectory metrics entries retained in the worker's LRU
# cache to avoid re-reading `metrics.json` across repeated updates.
_MAX_CACHED_METRICS: Final[int] = 1024
# Bounded retry limit for PyArrow `GcsFileSystem` (defaults to 15 minutes).
_STREAMING_FS_RETRY_TIME_LIMIT: Final[datetime.timedelta] = datetime.timedelta(
    seconds=60
)
# Read buffer size for PyArrow `open_input_stream` calls on cloud object stores.
_STREAMING_FS_READ_BUFFER_BYTES: Final[int] = 4 * 1024 * 1024
# URI schemes routed to `pyarrow.fs.GcsFileSystem` with
# `_STREAMING_FS_RETRY_TIME_LIMIT`.
_GCS_SCHEMES: Final[frozenset[str]] = frozenset({"gs", "gcs"})
# Serializes cold-start initialization of the optional PyArrow GCS client.
# Replaced in forked children via `os.register_at_fork` so a child never
# inherits a held lock or parent C++ connection pool.
_streaming_fs_lock = threading.Lock()
# 1-element tuple box so a cached `None` (pyarrow unavailable) is distinct from
# an uninitialized cache (`None`) without needing a second flag.
_streaming_fs_cache: tuple[tuple[Any, object] | None] | None = None


def _reset_streaming_fs_cache() -> None:
  """Resets the streaming GCS client cache and lock (e.g. after fork)."""
  global _streaming_fs_lock, _streaming_fs_cache
  _streaming_fs_lock = threading.Lock()
  _streaming_fs_cache = None


if hasattr(os, "register_at_fork"):  # POSIX only.
  os.register_at_fork(after_in_child=_reset_streaming_fs_cache)


def _validate_trajectory_id(trajectory_id: str | None) -> str:
  """Validates that trajectory_id is non-empty and contains supported characters.

  Args:
    trajectory_id: The trajectory identifier to validate.

  Returns:
    The validated trajectory_id string.

  Raises:
    ValueError: If trajectory_id is None, empty, or contains characters that
      cannot be encoded in a trajectory directory name.
  """
  if not trajectory_id:
    raise ValueError("TrajectoryMetadata must have a non-empty trajectory_id.")
  if not _TRAJECTORY_ID_REGEX.match(trajectory_id):
    raise ValueError(
        f"trajectory_id {trajectory_id!r} contains unsupported characters; only"
        " letters, digits, underscores, and hyphens are allowed."
    )
  return trajectory_id


def _natural_sort_key(s: str) -> list[int | str]:
  """Splits text into alternating string and integer tokens for natural order."""
  return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]


def _dump_json(model: pydantic.BaseModel) -> str:
  """Serializes a Pydantic model to compact JSON excluding None values.

  Indentation would put every element of the token, mask, and logprob arrays on
  its own line behind a newline and leading spaces, nearly doubling step files.

  Args:
    model: The Pydantic model to serialize.

  Returns:
    The compact JSON string representation of `model`.
  """
  return model.model_dump_json(exclude_none=True)


def _get_step_path(traj_dir: epath.Path, atif_step_id: int) -> epath.Path:
  """Returns the step file path for a 1-indexed ATIF step_id under traj_dir."""
  return traj_dir / _STEP_FILENAME_TEMPLATE.format(step_id=atif_step_id)


def _get_steps_chunk_path(
    traj_dir: epath.Path, first_step_id: int, last_step_id: int
) -> epath.Path:
  """Returns the JSONL chunk path for an ATIF step_id range under traj_dir."""
  return traj_dir / _STEPS_CHUNK_FILENAME_TEMPLATE.format(
      first_step_id=first_step_id,
      last_step_id=last_step_id,
  )


def _step_file_sort_key(filename: str) -> tuple[int, int, int, str] | None:
  """Returns the read-order sort key for a step or chunk file, or None.

  Orders files by starting `step_id` so earlier steps are read first. When a
  single-step `step_XXXXXX.json` revision overlaps a `steps_XXXXXX_YYYYYY.jsonl`
  chunk (`step_id >= first_step_id`), the chunk (`tier=0`) sorts before the
  single-step revision (`tier=1`) so the revision overwrites the chunk entry.
  """
  if match := _STEP_FILENAME_REGEX.match(filename):
    (step_id_str,) = match.groups()
    step_id = int(step_id_str)
    return (step_id, 1, step_id, filename)
  if match := _STEPS_CHUNK_FILENAME_REGEX.match(filename):
    first_id_str, last_id_str = match.groups()
    return (int(first_id_str), 0, int(last_id_str), filename)
  return None


def _group_contiguous_step_ids(
    step_ids: Sequence[int],
) -> Iterator[list[int]]:
  """Yields maximal runs of consecutive ascending step IDs."""
  counter = itertools.count()
  for _, group in itertools.groupby(
      step_ids, key=lambda step_id: step_id - next(counter)
  ):
    yield list(group)


def _parse_step_file(
    filename: str,
    content: bytes,
    *,
    strict: bool = True,
    trajectory_id: str | None = None,
) -> tuple[list[trajectory_lib.Step], bool]:
  """Parses a single-step .json file or a multi-step .jsonl chunk file.

  Takes the undecoded file contents so that a file cut inside a multi-byte
  UTF-8 character fails step validation, which `strict=False` tolerates, rather
  than failing to decode. Splitting bytes also breaks a chunk only at ASCII
  newlines, never at a Unicode line boundary inside a JSON string.

  Args:
    filename: Step or chunk file name.
    content: Raw file contents.
    strict: Whether to raise on corrupt JSON or invalid Step payloads.
    trajectory_id: Trajectory identifier used for warning logs when not strict.

  Returns:
    A tuple of `(parsed_steps, had_corrupt_entry)`.
  """
  if filename.endswith(".jsonl"):
    non_blank_lines = [
        line for line in content.splitlines() if line and not line.isspace()
    ]
    if non_blank_lines:
      return store.parse_raw_steps(
          non_blank_lines,
          trajectory_lib.Step.model_validate_json,
          strict=strict,
          trajectory_id=trajectory_id,
          source_desc=f"step line in {filename}",
      )
    if strict:
      return [trajectory_lib.Step.model_validate_json(content)], False
    logging.warning(
        "Skipping empty or blank step chunk file %s in trajectory %s.",
        filename,
        trajectory_id,
    )
    return [], True

  return store.parse_raw_steps(
      (content,),
      trajectory_lib.Step.model_validate_json,
      strict=strict,
      trajectory_id=trajectory_id,
      source_desc=f"step file {filename}",
  )


def _evict_overwritten_step_id(
    filename: str, step_by_id: dict[int, trajectory_lib.Step]
) -> None:
  """Removes a stale chunk step when its single-step `.json` revision fails."""
  match = _STEP_FILENAME_REGEX.match(filename)
  if match is not None:
    step_by_id.pop(int(match.group(1)), None)


def _assemble_trajectory_steps(
    traj_id: str,
    step_content_futures: collections.deque[tuple[str, futures.Future[bytes]]],
    *,
    strict: bool,
) -> tuple[list[trajectory_lib.Step], bool]:
  """Resolves parallel step-file futures into sorted steps and completeness."""
  step_by_id: dict[int, trajectory_lib.Step] = {}
  is_incomplete = False
  while step_content_futures:
    filename, step_content_future = step_content_futures.popleft()
    try:
      step_content = step_content_future.result()
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if strict or not _is_not_found_error(exc):
        raise
      is_incomplete = True
      _evict_overwritten_step_id(filename, step_by_id)
      logging.warning(
          "Skipping missing step file %s in trajectory %s.",
          filename,
          traj_id,
      )
      continue
    parsed_steps, had_corrupt = _parse_step_file(
        filename,
        step_content,
        strict=strict,
        trajectory_id=traj_id,
    )
    if had_corrupt:
      is_incomplete = True
      _evict_overwritten_step_id(filename, step_by_id)
    for step in parsed_steps:
      step_by_id[step.step_id] = step
  steps = [step_by_id[step_id] for step_id in sorted(step_by_id)]
  return steps, is_incomplete


def _is_local_filesystem(path: epath.Path) -> bool:
  """Returns whether `path` is on a local POSIX filesystem."""
  # Local POSIX paths are either relative or resolve to a `file://` URI, whereas
  # remote object stores (such as `gs://` or `s3://`) preserve their cloud URI
  # scheme in `as_uri()` even when `str(path)` normalizes to a mount path.
  return not path.is_absolute() or path.as_uri().startswith("file://")


def _extract_gcs_status_code(exc: BaseException) -> str | None:
  """Extracts the canonical `google::cloud::Status` name from `exc`."""
  match = _GCS_STATUS_CODE_PATTERN.search(str(exc))
  return match.group(1) if match is not None else None


def _normalize_status_code(raw: Any) -> int | None:
  """Resolves a status code attribute or accessor into an integer."""
  if callable(raw):
    try:
      raw = raw()
    except (TypeError, NotImplementedError):
      return None
  # Unwrap enums (`StatusCode` -> `int`, `grpc.StatusCode` -> `(int, str)`).
  value = getattr(raw, "value", raw)
  if isinstance(value, tuple) and len(value) == 2:
    code_int, _ = value
    value = code_int
  if isinstance(value, int) and not isinstance(value, bool):
    return int(value)
  return None


def _extract_status_code(exc: BaseException) -> int | None:
  """Returns the highest-precedence normalized status code on `exc`, or None."""
  status = getattr(exc, "status", None)
  for raw in (
      getattr(status, "canonical_code", None),
      getattr(exc, "canonical_code", None),
      getattr(status, "code", None),
      getattr(exc, "error_code", None),
      getattr(exc, "code", None),
      getattr(exc, "status_code", None),
  ):
    if (code := _normalize_status_code(raw)) is not None:
      return code
  return None


def _load_streaming_fs() -> tuple[Any, object] | None:
  """Loads PyArrow's C++ `GcsFileSystem` for GIL-free GCS I/O, or None."""
  global _streaming_fs_cache
  if (cached := _streaming_fs_cache) is not None:
    (loaded,) = cached
    return loaded
  with _streaming_fs_lock:
    if (cached := _streaming_fs_cache) is not None:
      (loaded,) = cached
      return loaded
    try:
      # Lazy import keeps `pyarrow` optional when another native backend runs.
      pafs = importlib.import_module("pyarrow.fs")
      fs = pafs.GcsFileSystem(retry_time_limit=_STREAMING_FS_RETRY_TIME_LIMIT)
      loaded: tuple[Any, object] | None = (fs, pafs.FileType.NotFound)
    except ImportError:
      loaded = None
    except (
        AttributeError,
        NotImplementedError,
        OSError,
        ValueError,
    ) as exc:
      logging.warning(
          "Failed to initialize streaming GCS filesystem; falling back to"
          " epath: %s",
          exc,
      )
      loaded = None
    _streaming_fs_cache = (loaded,)
    return loaded


def _resolve_streaming_target(
    path: epath.Path,
) -> tuple[Any, str, object] | None:
  """Resolves `(fs, object_path, not_found_type)` for GIL-free GCS I/O."""
  # Route `fsspec` GCS reads and writes to PyArrow's C++ `GcsFileSystem` so
  # network transfers release the GIL instead of holding it in `gcsfs`.
  # `etils.epath` has no public backend API. Check `_GPath._backend` directly so
  # native C++ GCS backends stay on `epath`.
  # pylint: disable=protected-access
  if isinstance(path, epath_gpath._GPath) and isinstance(
      path._backend, epath_backend._FileSystemSpecBackend
  ):
    # pylint: enable=protected-access
    scheme, sep, rest = path.as_uri().partition("://")
    object_path = rest.rstrip("/")
    bucket, _, _ = object_path.partition("/")
    if (
        sep
        and scheme in _GCS_SCHEMES
        and bucket
        and (loaded := _load_streaming_fs()) is not None
    ):
      fs, not_found_type = loaded
      return (fs, object_path, not_found_type)
  return None


def _read_streaming_bytes(
    fs: Any, object_path: str, not_found_type: object
) -> bytes:
  """Reads `object_path` via PyArrow's C++ GCS client to avoid GIL holds."""
  try:
    with fs.open_input_stream(
        object_path,
        compression=None,
        buffer_size=_STREAMING_FS_READ_BUFFER_BYTES,
    ) as stream:
      return stream.read()
  except OSError as exc:
    # PyArrow's GcsFileSystem can surface missing objects as a generic OSError
    # instead of FileNotFoundError. Probe get_file_info only when no
    # non-NOT_FOUND GCS status code is present, so timeouts, permission errors,
    # and 5xx outages fail fast without a second retry loop.
    gcs_status = _extract_gcs_status_code(exc)
    if (
        not _is_not_found_error(exc)
        and not isinstance(exc, PermissionError)
        and (gcs_status is None or gcs_status == "NOT_FOUND")
    ):
      try:
        file_info = fs.get_file_info(object_path)
      except Exception:  # pylint: disable=broad-exception-caught
        file_info = None
      if file_info is not None and file_info.type == not_found_type:
        raise FileNotFoundError(object_path) from exc
    raise


def _write_text(path: epath.Path, content: str) -> None:
  """Writes `content` to `path`, using atomic temp-file replacement locally."""
  if (target := _resolve_streaming_target(path)) is not None:
    fs, object_path, _ = target
    # Stream via PyArrow's C++ GCS client to release the GIL during I/O.
    with fs.open_output_stream(object_path, compression=None) as stream:
      stream.write(content.encode("utf-8"))
    return

  if not _is_local_filesystem(path):
    path.write_text(content)
    return

  # Stage the payload in a hidden sibling file on the same filesystem so
  # `replace()` performs an atomic POSIX rename and concurrent readers never
  # observe a truncated or partially written JSON file.
  tmp_path = path.parent / f".{path.name}.tmp"
  try:
    tmp_path.write_text(content)
    tmp_path.replace(path)
  except BaseException:
    try:
      tmp_path.unlink(missing_ok=True)
    except OSError:
      pass
    raise


def _is_not_found_error(exc: BaseException) -> bool:
  """Returns whether `exc` indicates a missing file, directory, or object."""
  return (
      isinstance(exc, (FileNotFoundError, NotADirectoryError))
      or getattr(getattr(exc, "status", None), "code", None)
      == _NOT_FOUND_STATUS_CODE
      or getattr(exc, "error_code", None) == _NOT_FOUND_STATUS_CODE
      or getattr(exc, "code", None) == _NOT_FOUND_HTTP_STATUS_CODE
  )


def _read_bytes(path: epath.Path) -> bytes:
  """Reads raw bytes from `path`, releasing the GIL on GCS `fsspec` paths."""
  if (target := _resolve_streaming_target(path)) is not None:
    fs, object_path, not_found_type = target
    return _read_streaming_bytes(fs, object_path, not_found_type)
  return path.read_bytes()


def _read_text_or_none(path: epath.Path) -> str | None:
  """Returns the contents of the file at `path`, or None if it is missing.

  Reads the file before checking that it exists, so that a file that exists
  costs a single round trip on remote filesystems such as GCS. Existence is
  checked only when the read fails with an ambiguous `OSError`.

  Args:
    path: The path of the file to read.
  """
  target = _resolve_streaming_target(path)
  try:
    if target is not None:
      fs, object_path, not_found_type = target
      return _read_streaming_bytes(fs, object_path, not_found_type).decode(
          "utf-8"
      )
    return path.read_text()
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if _is_not_found_error(exc):
      return None
    if isinstance(exc, OSError) and target is None and not path.exists():
      return None
    raise


def _read_max_persisted_step_id(traj_dir: epath.Path) -> int:
  """Returns the maximum ATIF step_id already present under `traj_dir`."""
  max_step_id = 0
  try:
    for entry in traj_dir.iterdir():
      if (sort_key := _step_file_sort_key(entry.name)) is not None:
        _, _, last_step_id, _ = sort_key
        max_step_id = max(max_step_id, last_step_id)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if _is_not_found_error(exc) or isinstance(exc, OSError):
      return 0
    raise
  return max_step_id


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FileWriteTask(async_writer.WriteTask):
  """File-specific write task containing filesystem destination paths."""

  traj_dir: epath.Path
  step_path: epath.Path | None = dataclasses.field(default=None, init=False)

  @property
  def meta_path(self) -> epath.Path:
    return self.traj_dir / _METADATA_FILENAME

  @property
  def metrics_path(self) -> epath.Path:
    return self.traj_dir / _METRICS_FILENAME

  def to_atif(self) -> None:
    """Projects the payload to ATIF and records the resulting step file path."""
    super().to_atif()
    if self.step is not None:
      object.__setattr__(
          self, "step_path", _get_step_path(self.traj_dir, self.step.step_id)
      )


def _resolve_target_path(task: _FileWriteTask) -> epath.Path:
  """Returns the most specific filesystem path a task was writing to.

  If `to_atif()` failed, `task.step` is still an unprojected subclass whose
  step_id may not match the on-disk id, so the trajectory directory is returned
  instead of a guessed step file path.

  Args:
    task: The write task.
  """
  if task.metrics is not None:
    return task.metrics_path
  if task.step is None:
    return task.meta_path
  if task.step_path is None:
    return task.traj_dir
  return task.step_path


def _merge_metrics(
    existing: trajectory_lib.TrajectoryMetrics | None,
    incoming: trajectory_lib.TrajectoryMetrics,
) -> trajectory_lib.TrajectoryMetrics:
  """Returns `incoming` shallow-merged onto `existing`."""
  if existing is None:
    return incoming
  if incoming.extra is None or (
      not incoming.extra and existing.extra is not None
  ):
    return existing
  return existing.model_copy(
      update={"extra": {**(existing.extra or {}), **incoming.extra}}
  )


def _is_task_unpersisted(
    task: _FileWriteTask,
    *,
    persisted_step_ids: set[int],
    metadata_persisted: bool,
) -> bool:
  """Returns True if `task` still carries step, metadata, or metrics data."""
  if task.metrics is not None:
    return True
  if task.step is not None and task.step.step_id not in persisted_step_ids:
    return True
  return not metadata_persisted and task.metadata is not None


def _unpersisted_trajectory_tasks(
    batch: async_writer.TrajectoryBatch[_FileWriteTask],
    *,
    persisted_step_ids: set[int],
    metadata_persisted: bool,
) -> tuple[_FileWriteTask, ...]:
  """Returns only the step, metadata, and metrics tasks not yet persisted."""
  remaining: list[_FileWriteTask] = [
      task
      for task in batch.step_tasks
      if task.step is None or task.step.step_id not in persisted_step_ids
  ]
  if not metadata_persisted and batch.latest_metadata_task is not None:
    meta_task = batch.latest_metadata_task
    if not any(t is meta_task for t in remaining):
      if meta_task.step is not None:
        # Strip `step` so retrying metadata never rewrites a committed step
        # as an individual revision file.
        meta_task = dataclasses.replace(meta_task, step=None)
      remaining.append(meta_task)
  if batch.merged_queued_metrics_task is not None:
    remaining.append(batch.merged_queued_metrics_task)
  return tuple(remaining)


def _unpersisted_individual_tasks(
    trajectory_tasks: Sequence[_FileWriteTask],
    *,
    persisted_step_ids: set[int],
    metadata_persisted: bool,
) -> tuple[tuple[_FileWriteTask, ...], tuple[_FileWriteTask, ...]]:
  """Filters original tasks to unpersisted replay payloads and sources."""
  remaining: list[_FileWriteTask] = []
  sources: list[_FileWriteTask] = []
  for task in trajectory_tasks:
    if not _is_task_unpersisted(
        task,
        persisted_step_ids=persisted_step_ids,
        metadata_persisted=metadata_persisted,
    ):
      continue
    if (
        task.metrics is None
        and task.step is not None
        and task.step.step_id in persisted_step_ids
    ):
      remaining.append(dataclasses.replace(task, step=None))
    else:
      remaining.append(task)
    sources.append(task)
  return tuple(remaining), tuple(sources)


class _AsyncFileWriter(async_writer.AsyncWriter[_FileWriteTask]):
  """Asynchronously writes trajectory metadata, step, and metrics files."""

  def __init__(
      self,
      batching: async_writer.BatchConfig | None = None,
      copy_step: bool = False,
      exclude_step_arrays: Collection[str] = (),
      backend: str = "file",
      telemetry: telemetry_lib.StoreTelemetry | None = None,
  ):
    """Initializes _AsyncFileWriter without starting the background worker.

    Args:
      batching: Optional BatchConfig governing how queued writes are coalesced.
      copy_step: If True, deep copies step objects before enqueuing.
      exclude_step_arrays: Step array fields dropped before queueing step writes
        (see `AsyncWriter`).
      backend: Backend label forwarded to the telemetry factory.
      telemetry: Optional explicit `StoreTelemetry` adapter.
    """
    super().__init__(
        batching=batching,
        copy_step=copy_step,
        exclude_step_arrays=exclude_step_arrays,
        backend=backend,
        telemetry=telemetry,
    )
    self._write_executor: futures.ThreadPoolExecutor | None = None
    # Protects worker caches during parallel batch writes; never held on I/O.
    self._cache_lock = threading.Lock()
    # Worker-owned caches of persisted state used to skip redundant disk writes
    # and route step revisions to single-step JSON files.
    self._max_step_id_by_trajectory_id: dict[str, int] = {}
    self._seeded_max_step_id_trajectories: set[str] = set()
    self._metadata_hash_by_trajectory_id: dict[str, int] = {}
    self._metrics_by_trajectory_id: collections.OrderedDict[
        str, trajectory_lib.TrajectoryMetrics
    ] = collections.OrderedDict()

  def enqueue_write(
      self,
      *,
      traj_dir: epath.Path,
      metadata: trajectory_lib.TrajectoryMetadata,
      step: trajectory_lib.Step | None = None,
  ) -> None:
    """Enqueues a step and/or trajectory metadata for asynchronous writing.

    This operation is non-blocking and returns on the caller thread without
    waiting for any disk I/O. The worker thread is lazily spawned on the first
    invocation if not already running.

    `metadata` is always deep copied by `WriteTask` so status/reward mutations
    across turns do not leak. `step` is handed over with zero copy by default to
    eliminate synchronous GIL contention on rollout workers. When `copy_step`
    is True, `step` is deep copied defensively.

    Args:
      traj_dir: Directory path for the trajectory.
      metadata: TrajectoryMetadata containing trajectory_id and run metadata.
      step: Optional Step object to write.

    Raises:
      RuntimeError: If the writer has already been closed.
    """
    self._enqueue(
        _FileWriteTask(
            traj_dir=traj_dir,
            metadata=metadata,
            step=step,
        )
    )

  def enqueue_metrics_write(
      self,
      *,
      traj_dir: epath.Path,
      trajectory_id: str,
      metrics: trajectory_lib.TrajectoryMetrics,
  ) -> None:
    """Enqueues trajectory metrics for asynchronous shallow-merge writing."""
    self._enqueue(
        _FileWriteTask(
            traj_dir=traj_dir, trajectory_id=trajectory_id, metrics=metrics
        )
    )

  def _is_retryable_error(self, exc: BaseException) -> bool:
    """Returns True for transient filesystem or cloud object-store errors."""
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
      seen.add(id(curr))
      if (code := _extract_status_code(curr)) is not None:
        return code in _RETRYABLE_STATUS_CODES
      if _extract_gcs_status_code(curr) in _RETRYABLE_GCS_STATUS_NAMES:
        return True
      if super()._is_retryable_error(curr):
        return True
      next_exc = getattr(curr, "cause", None)
      curr = next_exc if isinstance(next_exc, BaseException) else curr.__cause__
    return False

  def _get_write_executor(self) -> futures.ThreadPoolExecutor:
    """Lazily creates the bounded pool for parallel per-trajectory writes."""
    if self._write_executor is None:
      self._write_executor = futures.ThreadPoolExecutor(
          max_workers=_MAX_WRITE_WORKERS,
          thread_name_prefix=_WRITE_THREAD_NAME_PREFIX,
      )
    return self._write_executor

  def _on_worker_exit(self) -> None:
    """Shuts down the parallel write executor when the worker thread exits."""
    if self._write_executor is not None:
      self._write_executor.shutdown(wait=True)
      self._write_executor = None

  def _ensure_traj_dir(self, traj_id: str, traj_dir: epath.Path) -> None:
    """Creates `traj_dir` once per trajectory on local filesystems."""
    # Create directory once per trajectory on local filesystems. Remote object
    # stores use a flat object namespace where writing a file materializes the
    # prefix without a 0-byte directory marker.
    with self._cache_lock:
      has_dir = (
          traj_id in self._max_step_id_by_trajectory_id
          or traj_id in self._metadata_hash_by_trajectory_id
          or traj_id in self._metrics_by_trajectory_id
      )
    if not has_dir and _is_local_filesystem(traj_dir):
      traj_dir.mkdir(parents=True, exist_ok=True)

  def _write_steps(
      self,
      step_tasks: Sequence[_FileWriteTask],
      *,
      persisted_step_ids: set[int] | None = None,
  ) -> None:
    """Writes revised steps as `.json` and contiguous new runs as `.jsonl`."""
    if not step_tasks:
      return
    latest_step_by_id: dict[int, trajectory_lib.Step] = {}
    for task in step_tasks:
      if task.step is None or task.step_path is None:
        raise RuntimeError("to_atif() must run before _write_steps().")
      latest_step_by_id[task.step.step_id] = task.step

    traj_id = step_tasks[-1].trajectory_id
    traj_dir = step_tasks[-1].traj_dir
    with self._cache_lock:
      max_persisted_step_id = self._max_step_id_by_trajectory_id.get(traj_id, 0)
      needs_disk_seed = (
          len(latest_step_by_id) > 1
          and traj_id not in self._seeded_max_step_id_trajectories
      )
    if needs_disk_seed:
      disk_max_step_id = _read_max_persisted_step_id(traj_dir)
      max_persisted_step_id = max(max_persisted_step_id, disk_max_step_id)
      with self._cache_lock:
        self._max_step_id_by_trajectory_id[traj_id] = max_persisted_step_id
        self._seeded_max_step_id_trajectories.add(traj_id)
    new_step_ids: list[int] = []
    for step_id in sorted(latest_step_by_id):
      if step_id <= max_persisted_step_id:
        _write_text(
            _get_step_path(traj_dir, step_id),
            _dump_json(latest_step_by_id[step_id]),
        )
        if persisted_step_ids is not None:
          persisted_step_ids.add(step_id)
        continue
      new_step_ids.append(step_id)

    for run in _group_contiguous_step_ids(new_step_ids):
      if len(run) == 1:
        (step_id,) = run
        _write_text(
            _get_step_path(traj_dir, step_id),
            _dump_json(latest_step_by_id[step_id]),
        )
        last_step_id = step_id
      else:
        first_step_id, *_, last_step_id = run
        chunk_path = _get_steps_chunk_path(
            traj_dir, first_step_id, last_step_id
        )
        chunk_lines = [
            _dump_json(latest_step_by_id[step_id]) for step_id in run
        ]
        _write_text(chunk_path, "\n".join(chunk_lines))
      with self._cache_lock:
        self._max_step_id_by_trajectory_id[traj_id] = last_step_id
      if persisted_step_ids is not None:
        persisted_step_ids.update(run)

  def _write_metadata(self, task: _FileWriteTask | None) -> None:
    """Writes `metadata.json` when the serialized metadata has changed."""
    if task is None or task.metadata is None:
      return
    traj_id = task.trajectory_id
    meta_json = _dump_json(task.metadata)
    meta_hash = hash(meta_json)
    with self._cache_lock:
      prev_hash = self._metadata_hash_by_trajectory_id.get(traj_id)
    if prev_hash != meta_hash:
      _write_text(task.meta_path, meta_json)
      with self._cache_lock:
        self._metadata_hash_by_trajectory_id[traj_id] = meta_hash

  def _write_metrics(self, task: _FileWriteTask | None) -> None:
    """Shallow-merges and writes `metrics.json` when metrics have changed."""
    if task is None or task.metrics is None:
      return
    traj_id = task.trajectory_id
    with self._cache_lock:
      existing = self._metrics_by_trajectory_id.get(traj_id)
    if (
        existing is None
        and (disk_text := _read_text_or_none(task.metrics_path)) is not None
    ):
      existing = trajectory_lib.TrajectoryMetrics.model_validate_json(disk_text)
    merged = _merge_metrics(existing, task.metrics)
    if merged != existing:
      _write_text(task.metrics_path, merged.model_dump_json())
    with self._cache_lock:
      self._metrics_by_trajectory_id[traj_id] = merged
      self._metrics_by_trajectory_id.move_to_end(traj_id)
      if len(self._metrics_by_trajectory_id) > _MAX_CACHED_METRICS:
        self._metrics_by_trajectory_id.popitem(last=False)

  def _write_trajectory_batch(
      self,
      batch: async_writer.TrajectoryBatch[_FileWriteTask],
      trajectory_tasks: Sequence[_FileWriteTask],
  ) -> None:
    """Persists one trajectory's coalesced batch, raising on retryable error."""
    traj_dir = trajectory_tasks[0].traj_dir
    persisted_step_ids: set[int] = set()
    metadata_persisted = False
    try:
      self._ensure_traj_dir(batch.trajectory_id, traj_dir)
      self._write_steps(batch.step_tasks, persisted_step_ids=persisted_step_ids)
      self._write_metadata(batch.latest_metadata_task)
      metadata_persisted = True
      self._write_metrics(batch.merged_queued_metrics_task)
      return
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if self._is_retryable_error(exc):
        unpersisted_tasks = _unpersisted_trajectory_tasks(
            batch,
            persisted_step_ids=persisted_step_ids,
            metadata_persisted=metadata_persisted,
        )
        failed_source_tasks = tuple(
            task
            for task in trajectory_tasks
            if _is_task_unpersisted(
                task,
                persisted_step_ids=persisted_step_ids,
                metadata_persisted=metadata_persisted,
            )
        )
        raise async_writer.RetryableBatchError(
            unpersisted_tasks, source_tasks=failed_source_tasks
        ) from exc
      logging.warning(
          "%s trajectory batch write failed (trajectory_id=%s) at %s;"
          " replaying trajectory tasks individually.",
          self._thread_name,
          batch.trajectory_id,
          traj_dir,
          exc_info=True,
      )
    individual_tasks, source_tasks = _unpersisted_individual_tasks(
        trajectory_tasks,
        persisted_step_ids=persisted_step_ids,
        metadata_persisted=metadata_persisted,
    )
    self._process_tasks_individually(
        individual_tasks, source_tasks=source_tasks
    )

  def _execute_trajectory_batches(
      self,
      trajectory_batches: Sequence[
          async_writer.TrajectoryBatch[_FileWriteTask]
      ],
      tasks_by_id: Mapping[str, Sequence[_FileWriteTask]],
  ) -> None:
    """Persists trajectory batches serially or via the bounded write pool."""
    if len(trajectory_batches) == 1:
      (batch,) = trajectory_batches
      self._write_trajectory_batch(batch, tasks_by_id[batch.trajectory_id])
      return

    executor = self._get_write_executor()
    batch_futures: list[
        tuple[futures.Future[None], Sequence[_FileWriteTask]]
    ] = []
    remaining_batches: Sequence[
        async_writer.TrajectoryBatch[_FileWriteTask]
    ] = ()
    for idx, batch in enumerate(trajectory_batches):
      trajectory_tasks = tasks_by_id[batch.trajectory_id]
      try:
        batch_futures.append((
            executor.submit(
                self._write_trajectory_batch,
                batch,
                trajectory_tasks,
            ),
            trajectory_tasks,
        ))
      except RuntimeError:
        # During interpreter shutdown, ThreadPoolExecutor rejects new tasks
        # before atexit drains live writers; finish remaining batches inline.
        remaining_batches = trajectory_batches[idx:]
        break

    batch_calls: list[tuple[Callable[[], None], Sequence[_FileWriteTask]]] = [
        (batch_future.result, trajectory_tasks)
        for batch_future, trajectory_tasks in batch_futures
    ]
    batch_calls.extend(
        (
            functools.partial(
                self._write_trajectory_batch,
                batch,
                tasks_by_id[batch.trajectory_id],
            ),
            tasks_by_id[batch.trajectory_id],
        )
        for batch in remaining_batches
    )
    failed_tasks: list[_FileWriteTask] = []
    failed_source_tasks: list[_FileWriteTask] = []
    first_exc: BaseException | None = None
    for run_batch, trajectory_tasks in batch_calls:
      try:
        run_batch()
      except async_writer.RetryableBatchError as err:
        failed_tasks.extend(err.tasks)
        failed_source_tasks.extend(err.source_tasks)
        if first_exc is None:
          first_exc = err.__cause__ or err
      except Exception:  # pylint: disable=broad-exception-caught
        self._record_batch_write_errors(trajectory_tasks)
        logging.exception(
            "%s failed unexpectedly while writing trajectory batch"
            " (trajectory_id=%s).",
            self._thread_name,
            trajectory_tasks[0].trajectory_id,
        )

    if failed_tasks:
      raise async_writer.RetryableBatchError(
          failed_tasks, source_tasks=failed_source_tasks
      ) from first_exc

  def _process_batch(self, tasks: Sequence[_FileWriteTask]) -> None:
    """Writes coalesced step, metadata, and metrics files for task batches."""
    if len(tasks) <= 1:
      super()._process_batch(tasks)
      return

    trajectory_batches = async_writer.group_tasks_by_trajectory(tasks)
    tasks_by_id: dict[str, list[_FileWriteTask]] = collections.defaultdict(list)
    for task in tasks:
      tasks_by_id[task.trajectory_id].append(task)

    self._execute_trajectory_batches(trajectory_batches, tasks_by_id)

  def _process_task(self, task: _FileWriteTask) -> None:
    """Processes a single write task by writing metadata, step, or metrics.

    Optimizations:
      - Directory Creation: `mkdir` is executed once per trajectory on local
        (`file://`) filesystems, tracked by cached metadata and metrics state.
      - Write Deduplication: `metadata.json` and `metrics.json` are written only
        when their content changes.
      - Atomic Writes: Local files are staged via a hidden temporary file and
        swapped atomically with `replace()`. Cloud object stores write directly
        since object uploads are atomic on stream close.

    Args:
      task: Container holding destination paths and write payload.

    Raises:
      RuntimeError: If the task has a step but `to_atif()` was not called first,
        so its step file path is unknown.
      async_writer.RetryableBatchError: If a retryable error occurs after the
        step has already persisted, carrying a step-stripped copy (`step=None`)
        and `source_tasks=(task,)`.
    """
    self._ensure_traj_dir(task.trajectory_id, task.traj_dir)
    # Write step file before metadata.json so a crash or I/O error mid-write
    # never leaves metadata.json advertising a newer trajectory state (such as
    # COMPLETED) while the corresponding step file is missing on disk.
    step_persisted = False
    try:
      if task.step is not None:
        self._write_steps((task,))
        step_persisted = True
      self._write_metadata(task)
      self._write_metrics(task)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if step_persisted and self._is_retryable_error(exc):
        raise async_writer.RetryableBatchError(
            (dataclasses.replace(task, step=None),),
            source_tasks=(task,),
        ) from exc
      raise

  def _log_task_error(self, task: _FileWriteTask) -> None:
    """Logs detailed task error with trajectory and filesystem path context.

    Args:
      task: The write task that failed to process.
    """
    if task.metrics is not None:
      payload_desc = "metrics"
    elif task.step is not None:
      payload_desc = f"step {task.step.step_id}"
    else:
      payload_desc = "metadata"
    logging.exception(
        "%s failed to write trajectory %s (trajectory_id=%s) to %s.",
        self._thread_name,
        payload_desc,
        task.trajectory_id,
        _resolve_target_path(task),
    )


class FileTrajectoryStore(store.TrajectoryStore[MetadataT]):
  """File-based implementation satisfying TrajectoryReader and TrajectoryWriter.

  Architectural Separation of Responsibilities:
    `FileTrajectoryStore` acts as a lightweight frontend responsible for:
    1. Filesystem path layout, directory hierarchy, and naming conventions.
    2. Frontend input validation (trajectory ID format and presence).
    3. Synchronous trajectory, metadata, and metrics queries
       (`get_trajectories`, `get_trajectories_metadata`,
       `get_trajectories_metrics`).
    4. Forwarding step, metadata, and metrics write tasks and flush barriers to
       `_AsyncFileWriter`.

    All asynchronous queuing, background worker thread lifecycle, error
    suppression for rollout resilience, and physical disk I/O are handled
    by `_AsyncFileWriter`.

  Directory Structure:
    <root_dir>/[<run_id>/]/
        └── traj_<trajectory_id>/
            ├── metadata.json
            ├── metrics.json
            ├── step_000001.json
            ├── step_000002.json
            ├── steps_000003_000005.jsonl
            └── ...
  """

  BACKEND: ClassVar[str] = "file"

  def __init__(
      self,
      root_dir: epath.PathLike,
      run_id: str | None = None,
      batching: async_writer.BatchConfig | None = None,
      copy_step: bool = False,
      exclude_step_arrays: Collection[str] = (),
      telemetry: telemetry_lib.StoreTelemetry | None = None,
      max_read_workers: int = _MAX_READ_WORKERS,
  ) -> None:
    """Initializes FileTrajectoryStore.

    Args:
      root_dir: Base directory path for storage (supports local paths and GCS
        uris e.g., 'gs://bucket/path').
      run_id: Optional unique identifier for the RL run. If provided, paths are
        scoped under root_dir / run_id. This ID MUST stay the same when
        recovering from failures or process restarts as long as the same RL
        process is being continued.
      batching: Optional BatchConfig governing how queued step and metadata
        writes are coalesced and chunked on disk.
      copy_step: If True, deep copies step objects before writing. Defaults to
        False (zero-copy step handover) to avoid synchronous GIL contention on
        rollout workers.
      exclude_step_arrays: Heavy step array fields to drop before steps are
        queued and written, e.g. `("assistant_tokens", "logprobs")` for
        observability-only runs. Names must be declared in
        `EXCLUDABLE_ARRAY_FIELDS` by the step classes of the bound metadata type
        (checked on the first write, or at startup via a schema-bound
        `from_config`). Defaults to keeping all arrays.
      telemetry: Optional `StoreTelemetry` adapter; when None, uses the
        process-wide factory registered via `telemetry.set_telemetry_factory`.
      max_read_workers: Maximum number of files that each read call reads at
        once. A process that mostly reads, such as a command-line tool, can
        raise it to hide more of the latency of a remote filesystem.

    Raises:
      ValueError: If root_dir is empty, if run_id is given but cannot be used as
        a directory name, or if max_read_workers is not positive.
      TypeError: If exclude_step_arrays is a single string or contains
        non-string entries, or if max_read_workers is a bool or not an int.
    """
    super().__init__()
    if not root_dir or not str(root_dir).strip():
      raise ValueError("FileTrajectoryStore requires a non-empty root_dir.")
    if run_id is not None and not _TRAJECTORY_ID_REGEX.match(run_id):
      # run_id becomes a path segment under root_dir, so it is held to the
      # same character rule as the trajectory directories nested beneath it.
      # A run_id carrying a path separator would nest those directories a
      # level deeper than `get_trajectories_metadata` looks for them, which
      # fails silently as an empty store rather than as an error.
      raise ValueError(
          f"run_id {run_id!r} contains unsupported characters; only letters,"
          " digits, underscores, and hyphens are allowed."
      )
    if isinstance(max_read_workers, bool) or not isinstance(
        max_read_workers, int
    ):
      raise TypeError(
          "max_read_workers must be an int, got"
          f" {type(max_read_workers).__name__}."
      )
    if max_read_workers <= 0:
      raise ValueError(
          "max_read_workers must be a positive integer, got"
          f" {max_read_workers!r}."
      )
    self._raw_root_dir = epath.Path(root_dir)
    self._run_id = run_id
    self._max_read_workers = max_read_workers
    self._writer = _AsyncFileWriter(
        batching=batching,
        copy_step=copy_step,
        exclude_step_arrays=exclude_step_arrays,
        backend=self.BACKEND,
        telemetry=telemetry,
    )

  @property
  def batching(self) -> async_writer.BatchConfig:
    """Returns the active BatchConfig for this store."""
    return self._writer.batching

  @classmethod
  def _from_config(
      cls,
      config: Mapping[str, Any],
  ) -> "FileTrajectoryStore[MetadataT]":
    """Builds a file-backed store from `config`.

    Requires "root_dir" and "run_id", with optional boolean "copy_step"
    (defaults to False). Accepts an optional "exclude_step_arrays" list of
    step array fields to drop before writing, and an optional integer
    "max_read_workers".

    Raises:
      ValueError: If "root_dir" or "run_id" is missing or empty, or
        "max_read_workers" is not positive.
      TypeError: If "max_read_workers" is a bool or not an int.
    Returns:
      A new FileTrajectoryStore.
    """
    root_dir = config.get("root_dir")
    if not root_dir or not str(root_dir).strip():
      raise ValueError(
          "Trajectory Store backend 'file' requires a non-empty 'root_dir'."
      )
    if not config.get("run_id"):
      # Optional on __init__, required here: a configured run is shared by the
      # orchestrator and every rollout worker, and every process restart of
      # them, and run_id is what scopes their common directory. Without it
      # every run writes straight into root_dir, and since trajectory ids
      # restart from the first prompt each run, a later run silently
      # overwrites an earlier one's trajectories.
      raise ValueError(
          "Trajectory Store backend 'file' requires a non-empty 'run_id'."
          " Generate it once, wherever the run is launched, and pass the same"
          " value to every process; a per-process default would split one run"
          " across as many directory trees as there are processes."
      )
    return cls(
        root_dir=config["root_dir"],
        run_id=config["run_id"],
        copy_step=bool(config.get("copy_step", False)),
        exclude_step_arrays=(
            ()
            if (exclude := config.get("exclude_step_arrays")) is None
            else exclude
        ),
        max_read_workers=(
            _MAX_READ_WORKERS
            if (max_read_workers := config.get("max_read_workers")) is None
            else max_read_workers
        ),
    )

  def to_config(self) -> dict[str, Any]:
    """Returns the config dict that rebuilds an equivalent store.

    Tuning of one process, such as `copy_step` and `max_read_workers`, is
    omitted so `to_config()` strictly represents the shared storage location
    across processes.

    Raises:
      ValueError: If this store was constructed without a run_id.
    """
    if not self._run_id:
      raise ValueError(
          "FileTrajectoryStore without a run_id cannot export a valid"
          " distributed config."
      )
    config: dict[str, Any] = {
        "backend": self.BACKEND,
        "root_dir": str(self._raw_root_dir),
        "run_id": self._run_id,
    }
    if self._writer.exclude_step_arrays:
      config["exclude_step_arrays"] = sorted(self._writer.exclude_step_arrays)
    return config

  @property
  def exclude_step_arrays(self) -> frozenset[str]:
    """Returns the step array fields dropped before writing steps."""
    return self._writer.exclude_step_arrays

  @property
  def copy_step(self) -> bool:
    """Returns True if step objects are deep copied before writing."""
    return self._writer.copy_step

  @functools.cached_property
  def root_dir(self) -> epath.Path:
    """Returns the effective root directory path."""
    return (
        self._raw_root_dir / self._run_id
        if self._run_id
        else self._raw_root_dir
    )

  @telemetry_lib.timed_store_call("read")
  def run_exists(self) -> bool:
    """Returns True if the run's directory exists, which a write creates.

    Raises:
      ValueError: If this store was constructed without a run_id, so its
        trajectories sit directly in root_dir and it has no run directory.
    """
    if not self._run_id:
      raise ValueError(
          "FileTrajectoryStore without a run_id has no run directory to check."
      )
    # A regular file or object at the run's path, e.g. one a mistyped run ID
    # names, holds no trajectories. Object stores have no directory markers,
    # but report a path with objects under it as a directory. `exists()` comes
    # first because some backends' `is_dir()` returns False on any error, while
    # `exists()` raises errors such as denied access.
    return self.root_dir.exists() and self.root_dir.is_dir()

  def get_trajectory_dir(self, trajectory_id: str) -> epath.Path:
    """Returns the directory path for a given trajectory ID."""
    return self.root_dir / f"{_TRAJECTORY_DIR_PREFIX}{trajectory_id}"

  def get_trajectory_metadata_path(self, trajectory_id: str) -> epath.Path:
    """Returns the file path for a given trajectory ID's metadata."""
    return self.get_trajectory_dir(trajectory_id) / _METADATA_FILENAME

  def get_trajectory_metrics_path(self, trajectory_id: str) -> epath.Path:
    """Returns the file path for a given trajectory ID's metrics."""
    return self.get_trajectory_dir(trajectory_id) / _METRICS_FILENAME

  def get_step_path(self, trajectory_id: str, step_id: int) -> epath.Path:
    """Returns the file path for a given trajectory ID and ATIF step ID.

    Args:
      trajectory_id: The trajectory identifier.
      step_id: The 1-indexed ATIF step_id, as serialized on disk.

    Returns:
      The path of the step JSON file.
    """
    return _get_step_path(self.get_trajectory_dir(trajectory_id), step_id)

  def get_steps_chunk_path(
      self,
      trajectory_id: str,
      first_step_id: int,
      last_step_id: int,
  ) -> epath.Path:
    """Returns the JSONL chunk file path for a trajectory and ATIF step range.

    Args:
      trajectory_id: The trajectory identifier.
      first_step_id: First 1-indexed ATIF step_id in the chunk.
      last_step_id: Last 1-indexed ATIF step_id in the chunk.

    Returns:
      The path of the step chunk JSONL file.
    """
    return _get_steps_chunk_path(
        self.get_trajectory_dir(trajectory_id), first_step_id, last_step_id
    )

  @contextlib.contextmanager
  def _open_parallel_reads(
      self,
      trajectory_ids: Iterable[str] | None,
      get_path: Callable[[str], epath.Path],
  ) -> Iterator[Iterator[tuple[str, str | None]]]:
    """Opens parallel file reads yielding `(trajectory_id, text_or_none)`."""
    if (
        trajectory_ids is None
        and _is_local_filesystem(self.root_dir)
        and not self.root_dir.exists()
    ):
      yield iter(())
      return
    executor = futures.ThreadPoolExecutor(
        max_workers=self._max_read_workers,
        thread_name_prefix=_READ_THREAD_NAME_PREFIX,
    )
    try:
      ids_to_read: Iterable[str] = (
          self._list_trajectory_ids(executor)
          if trajectory_ids is None
          else trajectory_ids
      )
      # Iterates over `ids_to_read` only once, as reading the files one by one
      # did, so that any iterable of IDs still works, including the lazy one
      # from `_list_trajectory_ids`. Entries are popped as they are consumed so
      # each file's contents can be freed once parsed.
      pending_reads = collections.deque(
          (traj_id, executor.submit(_read_text_or_none, get_path(traj_id)))
          for traj_id in ids_to_read
      )

      def _iter_results() -> Iterator[tuple[str, str | None]]:
        while pending_reads:
          traj_id, text_future = pending_reads.popleft()
          yield traj_id, text_future.result()

      yield _iter_results()
    finally:
      # Skips the reads that have not started and waits for the running ones,
      # so that no reader thread outlives the call.
      executor.shutdown(cancel_futures=True)

  @telemetry_lib.timed_store_call("read")
  def get_trajectories_metadata(
      self,
      trajectory_ids: Sequence[str] | None = None,
      *,
      ignore_missing: bool = False,
  ) -> dict[str, MetadataT]:
    """Retrieves metadata for trajectories in the run.

    Files are read in parallel to hide the latency of remote filesystems such
    as GCS. Errors are raised for the first failing trajectory in order, as if
    the files were read one by one.

    Args:
      trajectory_ids: Optional sequence of unique trajectory identifiers. If
        specified, only metadata for these IDs is returned. If None, metadata
        for all trajectories in the run is returned.
      ignore_missing: If True, trajectory IDs with no stored metadata are
        omitted from the returned dictionary instead of raising
        TrajectoryMetadataNotFoundError.

    Returns:
      A dictionary mapping trajectory IDs to TrajectoryMetadata objects for the
      present trajectories, in the order of `trajectory_ids` if specified, or
      natural ID order if None.

    Raises:
      store.TrajectoryMetadataNotFoundError: If `ignore_missing` is False and
        any requested trajectory ID does not exist.
      RuntimeError: If the reader threads cannot be started, e.g. during
        interpreter shutdown.
    """
    metas: dict[str, MetadataT] = {}
    with self._open_parallel_reads(
        trajectory_ids, self.get_trajectory_metadata_path
    ) as reads:
      for traj_id, meta_text in reads:
        if meta_text is None:
          meta_text = self._resolve_missing_metadata(
              traj_id,
              is_discovery=trajectory_ids is None,
              ignore_missing=ignore_missing,
          )
          if meta_text is None:
            continue
        metas[traj_id] = self._parse_metadata(meta_text)
    return metas

  def _resolve_missing_metadata(
      self,
      traj_id: str,
      *,
      is_discovery: bool,
      ignore_missing: bool,
  ) -> str | None:
    """Re-checks discovered directories or raises when metadata is missing."""
    if is_discovery:
      if not _read_max_persisted_step_id(self.get_trajectory_dir(traj_id)):
        return None
      meta_text = _read_text_or_none(self.get_trajectory_metadata_path(traj_id))
      if meta_text is not None:
        return meta_text
    if ignore_missing:
      return None
    raise store.TrajectoryMetadataNotFoundError(traj_id)

  @telemetry_lib.timed_store_call("read")
  def get_trajectories_metrics(
      self, trajectory_ids: Sequence[str] | None = None
  ) -> dict[str, trajectory_lib.TrajectoryMetrics]:
    """Retrieves metrics for trajectories in the run.

    Files are read in parallel to hide the latency of remote filesystems such
    as GCS. Errors are raised for the first failing trajectory in order, as if
    the files were read one by one.

    Args:
      trajectory_ids: Optional list of unique trajectory identifiers. If
        specified, only metrics for these IDs are returned. If None, metrics for
        all trajectories in the run with recorded metrics are returned.

    Returns:
      A dictionary mapping trajectory IDs to TrajectoryMetrics objects, in the
      order of `trajectory_ids` if specified, or natural ID order if None.

    Raises:
      store.TrajectoryMetricsNotFoundError: If any explicitly requested
        trajectory ID does not have recorded metrics.
      RuntimeError: If the reader threads cannot be started, e.g. during
        interpreter shutdown.
    """
    metrics_by_id: dict[str, trajectory_lib.TrajectoryMetrics] = {}
    with self._open_parallel_reads(
        trajectory_ids, self.get_trajectory_metrics_path
    ) as reads:
      for traj_id, metrics_text in reads:
        if metrics_text is None:
          if trajectory_ids is None:
            continue
          raise store.TrajectoryMetricsNotFoundError(traj_id)
        metrics_by_id[traj_id] = (
            trajectory_lib.TrajectoryMetrics.model_validate_json(metrics_text)
        )
    return metrics_by_id

  @telemetry_lib.timed_store_call("read")
  def get_trajectories(
      self,
      trajectory_ids: Sequence[str],
      *,
      ignore_missing: bool = False,
      strict: bool = True,
  ) -> dict[str, trajectory_lib.Trajectory[Any]]:
    """Retrieves full trajectories for a sequence of trajectory IDs.

    Files are read in parallel to hide the latency of remote filesystems such
    as GCS. Errors are raised for the first failing trajectory in order, as if
    the files were read one by one.

    Args:
      trajectory_ids: Sequence of unique trajectory identifiers to load.
      ignore_missing: If True, trajectory IDs with no stored records are omitted
        from the returned dictionary instead of raising TrajectoryNotFoundError.
      strict: If False, retains the longest contiguous valid prefix [1..k] for
        any trajectory with a corrupt step, step-ID gap, or step-count mismatch
        instead of raising ValidationError, and resets completion fields
        (`status = None`, `total_reward = None`) and sets `is_incomplete` on the
        returned Trajectory while preserving lineage metadata.

    Returns:
      A dictionary mapping trajectory IDs to full Trajectory objects for the
      present trajectories, in the order of `trajectory_ids`.

    Raises:
      store.TrajectoryNotFoundError: If `ignore_missing` is False and any
        requested trajectory ID does not exist.
      pydantic.ValidationError: If `strict` is True and steps contain gaps or
        fail model validation.
      RuntimeError: If the reader threads cannot be started, e.g. during
        interpreter shutdown.
    """
    executor = futures.ThreadPoolExecutor(
        max_workers=self._max_read_workers,
        thread_name_prefix=_READ_THREAD_NAME_PREFIX,
    )
    try:
      # Iterates over `trajectory_ids` only once, as reading the files one by
      # one did, so that any iterable of IDs still works. Each entry holds an
      # ID, the future of its metadata file contents, and a future that
      # resolves to the futures of its step file contents. Entries and step
      # futures are popped as they are consumed, so that each file's contents
      # can be freed once parsed.
      pending_reads = collections.deque(
          (
              traj_id,
              executor.submit(
                  _read_text_or_none, self.get_trajectory_metadata_path(traj_id)
              ),
              executor.submit(self._submit_step_reads, traj_id, executor),
          )
          for traj_id in trajectory_ids
      )
      trajs: dict[str, trajectory_lib.Trajectory[Any]] = {}
      while pending_reads:
        traj_id, meta_text_future, step_reads_future = pending_reads.popleft()
        meta_text = meta_text_future.result()
        if meta_text is None:
          if ignore_missing:
            continue
          raise store.TrajectoryNotFoundError(traj_id)
        meta = self._parse_metadata(meta_text)
        steps, is_incomplete = _assemble_trajectory_steps(
            traj_id,
            step_reads_future.result(),
            strict=strict,
        )
        trajs[traj_id] = meta.create_trajectory(
            steps=steps,
            strict=strict,
            is_incomplete=is_incomplete,
        )
      return trajs
    finally:
      # Skips the reads that have not started and waits for the running ones,
      # so that no reader thread outlives the call.
      executor.shutdown(cancel_futures=True)

  def _list_trajectory_ids(self, executor: futures.Executor) -> Iterator[str]:
    """Returns the IDs of the trajectory directories in `root_dir`.

    Entries are filtered by name first. On remote object stores (where prefixes
    only exist when objects are written beneath them), name-matched entries are
    returned directly without per-entry `is_dir` RPCs. On local filesystems,
    `is_dir` checks are submitted in parallel before returning and yielded
    lazily in natural ID order.

    Args:
      executor: The executor to check on, in parallel, whether each entry of
        `root_dir` named like a trajectory directory is a directory on local
        filesystems. It must stay alive until the returned iterator is
        exhausted.

    Returns:
      An iterator over the trajectory IDs, sorted naturally by trajectory ID.
    """

    def _entry_sort_key(item: tuple[str, epath.Path]) -> list[int | str]:
      trajectory_id, _ = item
      return _natural_sort_key(trajectory_id)

    try:
      entries = list(self.root_dir.iterdir())
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if _is_not_found_error(exc) or (
          isinstance(exc, OSError) and not self.root_dir.exists()
      ):
        return iter(())
      raise

    matched_entries = sorted(
        (
            (trajectory_id, entry)
            for entry in entries
            if (match := _TRAJECTORY_DIR_REGEX.match(entry.name))
            for (trajectory_id,) in (match.groups(),)
        ),
        key=_entry_sort_key,
    )
    if not _is_local_filesystem(self.root_dir):
      return (trajectory_id for trajectory_id, _ in matched_entries)
    candidates = [
        (trajectory_id, executor.submit(entry.is_dir))
        for trajectory_id, entry in matched_entries
    ]
    return (
        trajectory_id
        for trajectory_id, is_dir_future in candidates
        if is_dir_future.result()
    )

  def _parse_metadata(self, meta_text: str) -> MetadataT:
    """Parses the contents of a metadata file as `metadata_cls`."""
    base_meta = trajectory_lib.TrajectoryMetadata.model_validate_json(meta_text)
    return self._rehydrate_metadata(base_meta)

  def _submit_step_reads(
      self, trajectory_id: str, executor: futures.Executor
  ) -> collections.deque[tuple[str, futures.Future[bytes]]]:
    """Lists a trajectory's step files and submits their reads to `executor`.

    Returns without waiting for the reads, so that no task on `executor` waits
    for another one.

    Args:
      trajectory_id: The trajectory identifier.
      executor: The executor to read the step files on.

    Returns:
      Pairs of `(filename, content_future)` ordered by step range so chunked
      `.jsonl` files are applied before single-step `.json` revisions.
    """
    matched_entries: list[tuple[tuple[int, int, int, str], epath.Path]] = []
    try:
      entries = list(self.get_trajectory_dir(trajectory_id).iterdir())
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if _is_not_found_error(exc):
        return collections.deque()
      raise
    for entry in entries:
      sort_key = _step_file_sort_key(entry.name)
      if sort_key is not None:
        matched_entries.append((sort_key, entry))
    matched_entries.sort()
    return collections.deque(
        (entry.name, executor.submit(_read_bytes, entry))
        for _, entry in matched_entries
    )

  def add_step(
      self,
      step: trajectory_lib.Step,
      metadata: MetadataT,
  ) -> None:
    """Asynchronously logs a turn step and its trajectory metadata.

    Performs synchronous frontend validation of the trajectory ID on the
    calling thread so invalid IDs fail fast with actionable errors, then
    delegates asynchronous queuing and non-blocking background I/O to the
    `_AsyncFileWriter`.

    `metadata` is always snapshotted at call time. By default
    (`copy_step=False`), ownership of `step` transfers to the background writer,
    so callers must not mutate `step` or its nested containers after calling
    `add_step()`. Pass `copy_step=True` if the caller mutates `step` afterwards.

    Args:
      step: Step object to log.
      metadata: TrajectoryMetadata containing trajectory_id and run metadata.

    Raises:
      TypeError: If metadata is not a TrajectoryMetadata instance or its type
        conflicts with the store's bound metadata type.
      ValueError: If metadata.trajectory_id is empty, None, or contains
        characters that cannot be encoded in a trajectory directory name, or
        if `exclude_step_arrays` names fields that the bound metadata type's
        step classes cannot exclude.
    """
    self.update_metadata(metadata, step=step)

  @telemetry_lib.timed_store_call("enqueue")
  def update_metadata(
      self,
      metadata: MetadataT,
      step: trajectory_lib.Step | None = None,
  ) -> None:
    """Updates or creates trajectory metadata asynchronously.

    Performs synchronous frontend validation of the trajectory ID on the
    calling thread so invalid IDs fail fast with actionable errors, then
    delegates asynchronous queuing and non-blocking background I/O to the
    `_AsyncFileWriter`.

    `metadata` is always snapshotted at call time. When `step` is provided and
    `copy_step=False` (the default), ownership of `step` transfers to the
    background writer and callers must not mutate `step` afterwards.

    Args:
      metadata: TrajectoryMetadata containing trajectory_id and run metadata.
      step: Optional Step object to write alongside metadata.

    Raises:
      TypeError: If metadata is not a TrajectoryMetadata instance or its type
        conflicts with the store's bound metadata type.
      ValueError: If metadata.trajectory_id is empty, None, or contains
        characters that cannot be encoded in a trajectory directory name, or
        if `exclude_step_arrays` names fields that the bound metadata type's
        step classes cannot exclude.
    """
    self._validate_and_bind_metadata(metadata)
    traj_id = _validate_trajectory_id(metadata.trajectory_id)
    self._writer.enqueue_write(
        traj_dir=self.get_trajectory_dir(traj_id),
        metadata=metadata,
        step=step,
    )

  @telemetry_lib.timed_store_call("enqueue")
  def update_metrics(
      self,
      trajectory_id: str,
      metrics: trajectory_lib.TrajectoryMetrics,
  ) -> None:
    """Updates or creates trajectory metrics asynchronously.

    Top-level keys in `metrics.extra` are shallow-merged onto any existing
    `extra` dictionary persisted for `trajectory_id` (assuming single-writer
    ownership per trajectory at a time). `metrics` is snapshotted on the calling
    thread before enqueueing.

    Args:
      trajectory_id: Unique identifier for the trajectory.
      metrics: TrajectoryMetrics containing trajectory-level metrics to record.

    Raises:
      TypeError: If metrics is not a TrajectoryMetrics instance.
      ValueError: If trajectory_id is empty, None, or contains characters that
        cannot be encoded in a trajectory directory name.
      RuntimeError: If the store has already been closed.
    """
    if not isinstance(metrics, trajectory_lib.TrajectoryMetrics):
      raise TypeError(
          f"Expected TrajectoryMetrics instance, got {type(metrics).__name__}."
      )
    traj_id = _validate_trajectory_id(trajectory_id)
    self._writer.enqueue_metrics_write(
        traj_dir=self.get_trajectory_dir(traj_id),
        trajectory_id=traj_id,
        metrics=metrics,
    )

  def flush(self) -> None:
    """Flushes any pending or asynchronous writes to persistent storage.

    Users do not need to call `flush()` in normal usage; it is primarily for
    testing.

    Delegates directly to `_AsyncFileWriter.flush()` to provide strict barrier
    synchronization. The barrier does not apply to a closed store, for which
    this is a no-op.
    """
    self._writer.flush()

  def close(self) -> None:
    """Flushes pending writes and shuts down the background writer thread.

    Calling `close()` is optional: the underlying `_AsyncFileWriter` also drains
    itself at interpreter exit. It is worth calling explicitly for a store that
    becomes garbage well before the process ends, so its worker thread is
    released promptly. Closing is idempotent, but the store must not be written
    to afterwards; reads remain available.

    The writer is given a bounded window to drain (see `AsyncWriter.close`); any
    writes still queued when that window expires are discarded and the affected
    trajectory IDs are logged.
    """
    self._writer.close()

  def __enter__(self) -> "FileTrajectoryStore[MetadataT]":
    """Returns this store, for use as a context manager."""
    return self

  def __exit__(
      self,
      exc_type: type[BaseException] | None,
      exc_value: BaseException | None,
      traceback: types.TracebackType | None,
  ) -> None:
    """Closes the store on exiting the context manager."""
    self.close()
