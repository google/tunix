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

"""OpenTelemetry structured LogRecord sink for ``tunix.dist_rl.common.lineage``."""

from __future__ import annotations

import functools
from typing import Any

from opentelemetry import _logs as otel_logs
from tunix.dist_rl.common import lineage
from tunix.dist_rl.common import otel_events

LINEAGE_LOGGER_NAME = "tunix.lineage"
_sanitize_attr = otel_events.sanitize_attr
_resolve_timestamp = otel_events.resolve_timestamp


def _emit(
    logger: otel_logs.Logger,
    ctx: lineage.LineageContext,
    event: lineage.LineageEvent,
) -> None:
  """Emits one structured OpenTelemetry LogRecord on ``logger``."""
  event_name = f"{LINEAGE_LOGGER_NAME}.{event.component}.{event.operation}"
  # Store `event.name` in `attributes` alongside `LogRecord(event_name=...)`
  # because the collector's `googlecloud` exporter maps `LogRecord.attributes`
  # into Cloud Logging `labels`. Keep `timestamp_s` in `body` so Cloud Logging
  # `jsonPayload` retains the float epoch timestamp alongside `timestamp`.
  otel_attrs: dict[str, Any] = {
      "event.name": event_name,
      "tunix.tracking_id": ctx.tracking_id,
      "tunix.task_name": ctx.task_name,
      "tunix.parent_tracking_ids": tuple(ctx.parent_tracking_ids),
      "tunix.component": event.component,
      "tunix.operation": event.operation,
  }
  for key, raw_value in event.attributes.items():
    sanitized = _sanitize_attr(raw_value)
    if sanitized is not None:
      otel_attrs.setdefault(f"tunix.{key}", sanitized)
  timestamp_ns, body_timestamp_s = _resolve_timestamp(event.timestamp_s)
  logger.emit(
      otel_logs.LogRecord(
          timestamp=timestamp_ns,
          observed_timestamp=timestamp_ns,
          severity_number=otel_logs.SeverityNumber.INFO,
          severity_text="INFO",
          body={"timestamp_s": body_timestamp_s},
          attributes=otel_attrs,
          event_name=event_name,
      )
  )


def install(
    logger_provider: otel_logs.LoggerProvider,
) -> lineage.LineageEventSink | None:
  """Binds a ``tunix.lineage`` logger once and registers the lineage sink."""
  logger = logger_provider.get_logger(LINEAGE_LOGGER_NAME)
  return lineage.set_event_sink(functools.partial(_emit, logger))
