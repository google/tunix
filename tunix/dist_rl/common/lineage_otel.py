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

from opentelemetry import _logs as otel_logs
from tunix.dist_rl.common import lineage
from tunix.dist_rl.common import otel_events

LINEAGE_LOGGER_NAME = "tunix.lineage"


def _emit(
    logger: otel_logs.Logger,
    ctx: lineage.LineageContext,
    event: lineage.LineageEvent,
) -> None:
  """Emits one structured OpenTelemetry LogRecord on ``logger``."""
  otel_events.emit_log_record(
      logger,
      event_name=f"{LINEAGE_LOGGER_NAME}.{event.component}.{event.operation}",
      component=event.component,
      operation=event.operation,
      tracking_id=ctx.tracking_id,
      parent_tracking_ids=ctx.parent_tracking_ids,
      task_name=ctx.task_name,
      attributes=event.attributes,
      timestamp_s=event.timestamp_s,
  )


def install(
    logger_provider: otel_logs.LoggerProvider,
) -> lineage.LineageEventSink | None:
  """Binds a ``tunix.lineage`` logger once and registers the lineage sink."""
  logger = logger_provider.get_logger(LINEAGE_LOGGER_NAME)
  return lineage.set_event_sink(functools.partial(_emit, logger))
