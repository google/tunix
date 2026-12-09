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

"""Base OpenTelemetry structured event-log emitter shared across dist_rl roles.

Keeps telemetry event emission decoupled from `common.lineage` (which owns the
picklable causal provenance DAG) and from OpenTelemetry metrics modules. Reads
`LineageContext` strictly read-only for `tracking_id`, `task_name`, and
`parent_tracking_ids` correlation without mutating `LineageContext.events`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import importlib
import logging
import math
import numbers
import threading
import time
from typing import Any, TYPE_CHECKING

from tunix.dist_rl.common import lineage

_logger = logging.getLogger(__name__)

try:
  # pylint: disable=g-import-not-at-top
  from opentelemetry import _logs as otel_logs
  # pylint: enable=g-import-not-at-top
except ImportError:  # pragma: no cover
  otel_logs = None

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top,g-importing-member
  from opentelemetry._logs import Logger, LoggerProvider
  # pylint: enable=g-import-not-at-top,g-importing-member


def _collect_noop_logger_types() -> tuple[type[Any], ...]:
  """Collects OTel NoOp/Proxy logger classes across API versions."""
  if otel_logs is None:
    return ()
  types: list[type[Any]] = []
  modules: list[Any] = [otel_logs, getattr(otel_logs, "_internal", None)]
  for mod_name in (
      "opentelemetry.logs",
      "opentelemetry.logs._internal",
      "opentelemetry._logs._internal",
  ):
    try:
      modules.append(importlib.import_module(mod_name))
    except ImportError:
      pass
  for mod in modules:
    for name in ("NoOpLogger", "ProxyLogger"):
      cls = getattr(mod, name, None)
      if isinstance(cls, type) and cls not in types:
        types.append(cls)
  return tuple(types)


_NOOP_LOGGERS: tuple[type[Any], ...] = _collect_noop_logger_types()

EVENT_NAME_PREFIX = "tunix.event"
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_MAX_TIMESTAMP_S = (_UINT64_MAX // 1_000_000_000) + 1
_EMIT_ERROR_WARN_INTERVAL_S = 60.0
_emit_error_lock = threading.Lock()
_last_emit_error_s = -math.inf


def _sanitize_scalar(value: Any) -> bool | int | float | str | None:
  """Converts a scalar attribute value into an OTLP-safe primitive."""
  if isinstance(value, bool) or (
      type(value).__module__ == "numpy"
      and type(value).__name__ in ("bool", "bool_")
  ):
    return bool(value)
  if isinstance(value, numbers.Integral):
    ival = int(value)
    return ival if _INT64_MIN <= ival <= _INT64_MAX else None
  if isinstance(value, numbers.Real):
    fval = float(value)
    return fval if math.isfinite(fval) else None
  if isinstance(value, str):
    return str(value)
  return None


def sanitize_attr(value: Any) -> Any:
  """Returns an OTel attribute primitive or homogeneous tuple, or `None`."""
  scalar = _sanitize_scalar(value)
  if scalar is not None:
    return scalar
  if isinstance(value, (list, tuple)):
    items = [s for item in value if (s := _sanitize_scalar(item)) is not None]
    if len(items) == len(value) and len({type(item) for item in items}) <= 1:
      return tuple(items)
  return None


def resolve_timestamp(timestamp_s: Any) -> tuple[int, float]:
  """Returns an unsigned 64-bit OTLP nanosecond timestamp and finite seconds."""
  if not isinstance(timestamp_s, bool) and isinstance(
      timestamp_s, numbers.Real
  ):
    raw: Any = timestamp_s
    if 0 <= raw <= _MAX_TIMESTAMP_S:
      ts = float(raw)
      ns = max(0, int(ts * 1_000_000_000))
      if ns <= _UINT64_MAX:
        return ns, 0.0 if ts == 0.0 else ts
  fallback_ns = max(0, time.time_ns())
  return fallback_ns, fallback_ns / 1_000_000_000


def _log_emit_error_throttled(event_name: str) -> None:
  """Logs an OTel emission error at most once per warning interval."""
  global _last_emit_error_s
  now = time.monotonic()
  with _emit_error_lock:
    if now - _last_emit_error_s < _EMIT_ERROR_WARN_INTERVAL_S:
      return
    _last_emit_error_s = now
  _logger.warning(
      "Failed to emit OTel event log %s.", event_name, exc_info=True
  )


def _validate_parent_tracking_ids(parent_tracking_ids: Sequence[str]) -> None:
  """Rejects bare `str`/`bytes` passed where a sequence of IDs is expected."""
  if isinstance(parent_tracking_ids, (str, bytes)):
    raise TypeError(
        "parent_tracking_ids must be a sequence of tracking IDs, not"
        f" {type(parent_tracking_ids).__name__}."
    )


def emit_log_record(
    logger: Logger,
    *,
    event_name: str,
    component: str,
    operation: str,
    tracking_id: str = "",
    parent_tracking_ids: Sequence[str] = (),
    task_name: str = "",
    default_attributes: Mapping[str, Any] | None = None,
    attributes: Mapping[str, Any] | None = None,
    timestamp_s: float | None = None,
) -> None:
  """Builds and emits one structured OpenTelemetry `LogRecord`."""
  _validate_parent_tracking_ids(parent_tracking_ids)
  if otel_logs is None:
    return
  # Store `event.name` in `attributes` alongside `LogRecord(event_name=...)`
  # because the collector's `googlecloud` exporter maps `LogRecord.attributes`
  # into Cloud Logging `labels`. Keep `timestamp_s` in `body` so Cloud Logging
  # `jsonPayload` retains the float epoch timestamp alongside `timestamp`.
  otel_attrs: dict[str, Any] = {
      "event.name": event_name,
      "tunix.tracking_id": tracking_id,
      "tunix.task_name": task_name,
      "tunix.parent_tracking_ids": tuple(parent_tracking_ids),
      "tunix.component": component,
      "tunix.operation": operation,
  }
  for mapping in (attributes, default_attributes):
    if not mapping:
      continue
    for key, raw_value in mapping.items():
      sanitized = sanitize_attr(raw_value)
      if sanitized is not None:
        otel_attrs.setdefault(f"tunix.{key}", sanitized)
  now_ns, body_ts = resolve_timestamp(timestamp_s)
  try:
    logger.emit(
        otel_logs.LogRecord(
            timestamp=now_ns,
            observed_timestamp=now_ns,
            severity_number=otel_logs.SeverityNumber.INFO,
            severity_text="INFO",
            event_name=event_name,
            body={"timestamp_s": body_ts},
            attributes=otel_attrs,
        )
    )
  except Exception:  # pylint: disable=broad-exception-caught
    _log_emit_error_throttled(event_name)


class OtelEventLogger:
  """Base structured OpenTelemetry `LogRecord` emitter shared across roles."""

  def __init__(
      self,
      scope: str,
      *,
      logger_provider: LoggerProvider | None = None,
      default_attributes: Mapping[str, Any] | None = None,
  ):
    self._scope = scope
    self._explicit_provider = logger_provider
    self._default_attributes: dict[str, Any] = {
        key: sanitized
        for key, raw_value in (default_attributes or {}).items()
        if (sanitized := sanitize_attr(raw_value)) is not None
    }
    self._logger_lock = threading.Lock()
    self._cached: tuple[LoggerProvider | None, Logger | None] = (None, None)

  def _get_logger(self) -> Logger | None:
    """Returns an active OTel `Logger`, or `None` when export is disabled."""
    if otel_logs is None:
      return None
    provider = (
        self._explicit_provider
        if self._explicit_provider is not None
        else otel_logs.get_logger_provider()
    )
    if provider is None:
      return None
    cached_provider, cached_logger = self._cached
    if provider is not cached_provider:
      with self._logger_lock:
        cached_provider, cached_logger = self._cached
        if provider is not cached_provider:
          cached_logger = provider.get_logger(self._scope)
          self._cached = (provider, cached_logger)
    # Guard against `NoOpLogger`/`ProxyLogger` before calling `.enabled()`
    # because `opentelemetry-api <= 1.44.0` does not define `Logger.enabled()`.
    if cached_logger is None or isinstance(cached_logger, _NOOP_LOGGERS):
      return None
    enabled_fn = getattr(cached_logger, "enabled", None)
    if callable(enabled_fn) and not enabled_fn():
      return None
    return cached_logger

  @property
  def enabled(self) -> bool:
    """Whether an active OTel `LoggerProvider` is configured."""
    return self._get_logger() is not None

  def emit(
      self,
      component: str,
      operation: str,
      *,
      lineage_ctx: lineage.LineageContext | None = None,
      tracking_id: str = "",
      parent_tracking_ids: Sequence[str] = (),
      task_name: str = "",
      attributes: Mapping[str, Any] | None = None,
      timestamp_s: float | None = None,
  ) -> None:
    """Emits one structured `tunix.event.<component>.<operation>` LogRecord."""
    _validate_parent_tracking_ids(parent_tracking_ids)
    logger = self._get_logger()
    if logger is None:
      return
    if lineage_ctx is not None:
      if not tracking_id:
        tracking_id = lineage_ctx.tracking_id
      if not parent_tracking_ids:
        parent_tracking_ids = lineage_ctx.parent_tracking_ids
      if not task_name:
        task_name = lineage_ctx.task_name
    emit_log_record(
        logger,
        event_name=f"{EVENT_NAME_PREFIX}.{component}.{operation}",
        component=component,
        operation=operation,
        tracking_id=tracking_id,
        parent_tracking_ids=parent_tracking_ids,
        task_name=task_name,
        default_attributes=self._default_attributes,
        attributes=attributes,
        timestamp_s=timestamp_s,
    )

  @contextlib.contextmanager
  def span(
      self,
      component: str,
      operation: str,
      *,
      lineage_ctx: lineage.LineageContext | None = None,
      tracking_id: str = "",
      parent_tracking_ids: Sequence[str] = (),
      task_name: str = "",
      attributes: Mapping[str, Any] | None = None,
      done_attributes: Mapping[str, Any] | None = None,
  ) -> Iterator[None]:
    """Emits paired `<operation>_start` and `<operation>_done` event logs.

    Skips timing and attribute allocations when export is disabled. On exit,
    attaches monotonic `duration_s` (rounded to 6 decimals) and `ok` (`True` on
    normal completion, `False` on exception). On normal exit only, merges any
    caller-populated `done_attributes` last so callers can add post-operation
    fields or override `ok` without masking raised exceptions.
    """
    _validate_parent_tracking_ids(parent_tracking_ids)
    if not self.enabled:
      yield
      return
    base_attrs = dict(attributes) if attributes else {}
    self.emit(
        component,
        f"{operation}_start",
        lineage_ctx=lineage_ctx,
        tracking_id=tracking_id,
        parent_tracking_ids=parent_tracking_ids,
        task_name=task_name,
        attributes=base_attrs,
    )
    t0 = time.perf_counter()
    ok = False
    try:
      yield
      ok = True
    finally:
      final_attrs: dict[str, Any] = {
          **base_attrs,
          "duration_s": round(time.perf_counter() - t0, 6),
          "ok": ok,
      }
      if ok and done_attributes:
        final_attrs.update(done_attributes)
      self.emit(
          component,
          f"{operation}_done",
          lineage_ctx=lineage_ctx,
          tracking_id=tracking_id,
          parent_tracking_ids=parent_tracking_ids,
          task_name=task_name,
          attributes=final_attrs,
      )
