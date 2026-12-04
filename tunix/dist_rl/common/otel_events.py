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

from collections.abc import Mapping, Sequence
import math
import numbers
import threading
import time
from typing import Any, TYPE_CHECKING

from tunix.dist_rl.common import lineage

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

EVENT_NAME_PREFIX = "tunix.event"
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_MAX_TIMESTAMP_S = (_UINT64_MAX // 1_000_000_000) + 1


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


_sanitize_attr = sanitize_attr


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


_NOOP_PROVIDER_NAMES = frozenset({"NoOpLoggerProvider", "ProxyLoggerProvider"})
_NOOP_LOGGER_NAMES = frozenset({"NoOpLogger", "ProxyLogger"})


def _is_noop_provider(provider: Any) -> bool:
  """Returns True when `provider` is unset or an SDK no-op/proxy placeholder."""
  if provider is None:
    return True
  for attr_name in _NOOP_PROVIDER_NAMES:
    cls = getattr(otel_logs, attr_name, None)
    if cls is not None and isinstance(provider, cls):
      return True
  return type(provider).__name__ in _NOOP_PROVIDER_NAMES


def _is_noop_logger(logger: Any) -> bool:
  """Returns True when `logger` is an SDK no-op/proxy placeholder."""
  if logger is None:
    return True
  for attr_name in _NOOP_LOGGER_NAMES:
    cls = getattr(otel_logs, attr_name, None)
    if cls is not None and isinstance(logger, cls):
      return True
  return type(logger).__name__ in _NOOP_LOGGER_NAMES


class OtelEventLogger:
  """Base structured OpenTelemetry `LogRecord` emitter shared across roles."""

  def __init__(
      self,
      scope: str,
      *,
      logger_provider: LoggerProvider | None = None,
  ):
    self._scope = scope
    self._explicit_provider = logger_provider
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
    if _is_noop_provider(provider):
      return None
    cached_provider, cached_logger = self._cached
    if provider is cached_provider:
      return cached_logger
    with self._logger_lock:
      cached_provider, cached_logger = self._cached
      if provider is not cached_provider:
        resolved = provider.get_logger(self._scope)
        cached_logger = None if _is_noop_logger(resolved) else resolved
        self._cached = (provider, cached_logger)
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
    logger = self._get_logger()
    if logger is None or otel_logs is None:
      return
    if lineage_ctx is not None:
      if not tracking_id:
        tracking_id = lineage_ctx.tracking_id
      if not parent_tracking_ids:
        parent_tracking_ids = lineage_ctx.parent_tracking_ids
      if not task_name:
        task_name = lineage_ctx.task_name
    event_name = f"{EVENT_NAME_PREFIX}.{component}.{operation}"
    otel_attrs: dict[str, Any] = {
        "event.name": event_name,
        "tunix.tracking_id": tracking_id,
        "tunix.task_name": task_name,
        "tunix.parent_tracking_ids": tuple(parent_tracking_ids),
        "tunix.component": component,
        "tunix.operation": operation,
    }
    if attributes:
      for key, raw_value in attributes.items():
        sanitized = _sanitize_attr(raw_value)
        if sanitized is not None:
          otel_attrs.setdefault(f"tunix.{key}", sanitized)
    now_ns, body_ts = resolve_timestamp(timestamp_s)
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
