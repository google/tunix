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

"""OpenTelemetry observable gauge for Orchestrator-managed cluster chip capacity.

Kept free of JAX/Flax imports so it lives under `orchestrator_no_jax_deps_test`.
"""

from __future__ import annotations

from collections.abc import Iterable
import threading
from typing import Any, TYPE_CHECKING
import weakref

from tunix.dist_rl.common import otel_registry
from tunix.dist_rl.orchestrator import worker_registry

if TYPE_CHECKING:
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

try:
  from opentelemetry import metrics as otel_api  # pylint: disable=g-import-not-at-top
except ImportError:
  otel_api = None

_METER_NAME = "tunix.cluster"


class ClusterOtelMetrics:
  """Exports live `tunix.cluster.allocated_chips` readings from `WorkerRegistry`.

  Mirrors `RolloutWorkerOtelMetrics`'s per-`MeterProvider` weak registry because
  OpenTelemetry's SDK deduplicates `create_observable_gauge` per provider and
  silently drops callbacks registered by subsequent calls. Calling `close()`
  detaches this cluster immediately on `ClusterOrchestrator.shutdown()`.

  Assumes at most one live `ClusterOrchestrator` per `MeterProvider`; two
  concurrently live instances on the same provider emit colliding `(role,
  status)` observations.
  """

  _gauge_lock = threading.Lock()
  _instances_by_provider: weakref.WeakKeyDictionary[
      Any, weakref.WeakSet[ClusterOtelMetrics]
  ] = weakref.WeakKeyDictionary()

  def __init__(
      self,
      registry: worker_registry.WorkerRegistry,
      *,
      meter_provider: otel_api_types.MeterProvider | None = None,
  ) -> None:
    self._registry = registry
    self._provider: otel_api_types.MeterProvider | None = None
    if otel_api is None:
      return
    provider = (
        meter_provider
        if meter_provider is not None
        else otel_api.get_meter_provider()
    )
    self._provider = provider
    meter = provider.get_meter(_METER_NAME)
    self._register_allocated_chips_gauge(provider, meter, self)

  @classmethod
  def _register_allocated_chips_gauge(
      cls,
      provider: otel_api_types.MeterProvider,
      meter: otel_api_types.Meter,
      instance: ClusterOtelMetrics,
  ) -> None:
    """Registers `instance` for `tunix.cluster.allocated_chips` on `provider`."""
    with cls._gauge_lock:
      existing = cls._instances_by_provider.get(provider)
      if existing is not None:
        existing.add(instance)
        return
      live_instances: weakref.WeakSet[ClusterOtelMetrics] = weakref.WeakSet(
          [instance]
      )
      cls._instances_by_provider[provider] = live_instances

    def _observe_allocated_chips(
        options: otel_api_types.CallbackOptions,
    ) -> Iterable[otel_api_types.Observation]:
      del options
      api = otel_api
      if api is None:  # Narrows module-global Optional for Pyrefly.
        return
      with cls._gauge_lock:
        live = list(live_instances)
      for inst in live:
        for (role, status), chips in inst._registry.chip_counts().items():  # pylint: disable=protected-access
          yield api.Observation(
              chips,
              attributes={"role": role, "status": status},
          )

    spec = otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC
    meter.create_observable_gauge(
        spec.name,
        callbacks=[_observe_allocated_chips],
        unit=spec.unit,
        description=spec.description,
    )

  def close(self) -> None:
    """Detaches this cluster from future `tunix.cluster.allocated_chips` polls."""
    provider = self._provider
    self._provider = None
    if provider is None:
      return
    with self._gauge_lock:
      instances = self._instances_by_provider.get(provider)
      if instances is not None:
        instances.discard(self)
