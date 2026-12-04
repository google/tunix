# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Chunked immutable JSONL OpenTelemetry exporters via ``etils.epath``."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import itertools
import logging
import math
import os
import re
import threading
import time
import uuid

from etils import epath
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export

_logger = logging.getLogger(__name__)
_UNSAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_TemporalityMap = dict[type, sdk_metrics_export.AggregationTemporality]


def _clean(value: str, fallback: str) -> str:
  return _UNSAFE_RE.sub("_", value.strip()).strip("._-") or fallback


def _is_local_filesystem(path: epath.Path) -> bool:
  """Returns whether ``path`` targets a local POSIX filesystem."""
  return not path.is_absolute() or path.as_uri().startswith("file://")


def _chunk_target(
    export_dir: epath.PathLike,
    prefix: str,
    role: str,
    worker_id: str,
) -> tuple[epath.Path, str]:
  """Validates ``export_dir`` and builds ``<prefix>_<role>_<id>_<ts>_<uid>``."""
  raw = os.fspath(export_dir).strip()
  if not raw:
    raise ValueError("export_dir must be a non-empty path or URI.")
  ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
  wid = _clean(worker_id, f"pid{os.getpid()}")
  uid = uuid.uuid4().hex[:8]
  return epath.Path(raw), f"{prefix}_{_clean(role, 'process')}_{wid}_{ts}_{uid}"


def _write_chunk(
    export_dir: epath.Path, stem: str, seq: int, lines: Sequence[str]
) -> bool:
  """Writes one immutable JSONL chunk to object storage or local disk."""
  path = export_dir / f"{stem}_{seq:06d}.jsonl"
  content = "\n".join(lines) + "\n"
  tmp_path: epath.Path | None = None
  try:
    if not _is_local_filesystem(export_dir):
      path.write_text(content)
    else:
      export_dir.mkdir(parents=True, exist_ok=True)
      tmp_path = export_dir / f".{path.name}.tmp"
      tmp_path.write_text(content)
      tmp_path.replace(path)
    return True
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if tmp_path is not None:
      with contextlib.suppress(OSError):
        tmp_path.unlink(missing_ok=True)
    _logger.warning("[otel] Failed to write JSONL chunk %s: %s", path, exc)
    return False


class ChunkedJsonlLogExporter(sdk_logs_export.LogRecordExporter):
  """Writes each exported log batch as one immutable JSONL chunk."""

  def __init__(
      self,
      export_dir: epath.PathLike,
      *,
      role: str = "process",
      worker_id: str = "",
  ) -> None:
    self._dir, self._stem = _chunk_target(export_dir, "events", role, worker_id)
    self._seq = itertools.count()

  def export(
      self, batch: Sequence[sdk_logs.ReadableLogRecord]
  ) -> sdk_logs_export.LogRecordExportResult:
    if not batch:
      return sdk_logs_export.LogRecordExportResult.SUCCESS
    lines = [r.to_json(indent=None) for r in batch]
    if _write_chunk(self._dir, self._stem, next(self._seq), lines):
      return sdk_logs_export.LogRecordExportResult.SUCCESS
    return sdk_logs_export.LogRecordExportResult.FAILURE

  def force_flush(self, timeout_millis: int = 30_000) -> bool:
    del timeout_millis
    return True

  def shutdown(self) -> None:
    pass


class ChunkedJsonlMetricExporter(sdk_metrics_export.MetricExporter):
  """Buffers metric snapshots and writes rotated immutable JSONL chunks."""

  def __init__(
      self,
      export_dir: epath.PathLike,
      *,
      role: str = "process",
      worker_id: str = "",
      preferred_temporality: _TemporalityMap | None = None,
      flush_interval_s: float = 0.0,
  ) -> None:
    super().__init__(preferred_temporality=preferred_temporality)
    if (
        isinstance(flush_interval_s, bool)
        or not isinstance(flush_interval_s, (int, float))
        or not math.isfinite(flush_interval_s)
        or flush_interval_s < 0.0
    ):
      raise ValueError(
          f"flush_interval_s must be finite and >= 0, got {flush_interval_s!r}."
      )
    self._dir, self._stem = _chunk_target(
        export_dir, "metrics", role, worker_id
    )
    self._flush_interval_s = float(flush_interval_s)
    self._seq = itertools.count()
    self._lock = threading.Lock()
    self._buffer: list[str] = []
    self._last_flush = time.monotonic()

  def _flush(self) -> bool:
    with self._lock:
      if not self._buffer:
        return True
      lines = list(self._buffer)
      self._buffer.clear()
      self._last_flush = time.monotonic()
      seq = next(self._seq)
    return _write_chunk(self._dir, self._stem, seq, lines)

  def export(
      self,
      metrics_data: sdk_metrics_export.MetricsData,
      timeout_millis: float = 10_000,
      **kwargs: object,
  ) -> sdk_metrics_export.MetricExportResult:
    del timeout_millis, kwargs
    if not any(
        any(sm.metrics for sm in rm.scope_metrics)
        for rm in metrics_data.resource_metrics
    ):
      return sdk_metrics_export.MetricExportResult.SUCCESS
    line = metrics_data.to_json(indent=None)
    with self._lock:
      self._buffer.append(line)
      if (
          self._flush_interval_s > 0.0
          and time.monotonic() - self._last_flush < self._flush_interval_s
      ):
        return sdk_metrics_export.MetricExportResult.SUCCESS
      lines = list(self._buffer)
      self._buffer.clear()
      self._last_flush = time.monotonic()
      seq = next(self._seq)
    if _write_chunk(self._dir, self._stem, seq, lines):
      return sdk_metrics_export.MetricExportResult.SUCCESS
    return sdk_metrics_export.MetricExportResult.FAILURE

  def force_flush(self, timeout_millis: float = 10_000) -> bool:
    del timeout_millis
    return self._flush()

  def shutdown(self, timeout_millis: float = 30_000, **kwargs: object) -> None:
    del timeout_millis, kwargs
    self._flush()
