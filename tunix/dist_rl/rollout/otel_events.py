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

"""OpenTelemetry structured event-log emitter for rollout episodes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

from tunix.dist_rl.common import lineage
from tunix.dist_rl.common import otel_events

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top,g-importing-member
  from opentelemetry._logs import LoggerProvider
  # pylint: enable=g-import-not-at-top,g-importing-member


class RolloutEventLogger(otel_events.OtelEventLogger):
  """Structured OTel event-log emitter for rollout episodes."""

  def __init__(
      self,
      worker_id: str = "",
      *,
      logger_provider: LoggerProvider | None = None,
  ):
    super().__init__(
        "tunix.rollout",
        logger_provider=logger_provider,
        default_attributes={"worker_id": worker_id} if worker_id else None,
    )

  def record_episode_event(
      self,
      lineage_ctx: lineage.LineageContext | None,
      operation: str,
      attributes: Mapping[str, Any] | None = None,
  ) -> None:
    """Emits one episode-scoped rollout event (`start`, `sample_*`, `env_*`)."""
    if lineage_ctx is None:
      return
    self.emit(
        "worker.rollout.episode",
        operation,
        lineage_ctx=lineage_ctx,
        attributes=attributes,
    )
