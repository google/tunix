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

"""OpenTelemetry metrics helpers and instruments for the Orchestrator.

Kept free of JAX/Flax imports so it stays under `orchestrator_no_jax_deps_test`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import functools
import threading
from typing import Generic, TYPE_CHECKING, TypeVar
import weakref

from tunix.dist_rl.common import otel_registry

if TYPE_CHECKING:
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

try:
  from opentelemetry import metrics as otel_api  # pylint: disable=g-import-not-at-top
except ImportError:
  otel_api = None

_METER_NAME = "tunix.fault_tolerance"
_CLUSTER_METER_NAME = "tunix.cluster"
_T = TypeVar("_T")


class _ProviderRegistry(Generic[_T]):
  """Per-`MeterProvider` weak emitter registry for OTel observable callbacks."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._by_provider: weakref.WeakKeyDictionary[
        otel_api_types.MeterProvider, weakref.WeakSet[_T]
    ] = weakref.WeakKeyDictionary()

  def register(
      self, provider: otel_api_types.MeterProvider, instance: _T
  ) -> tuple[bool, weakref.WeakSet[_T]]:
    """Registers `instance` and returns `(is_first_for_provider, live_set)`."""
    with self._lock:
      existing = self._by_provider.get(provider)
      if existing is not None:
        existing.add(instance)
        return False, existing
      live: weakref.WeakSet[_T] = weakref.WeakSet([instance])
      self._by_provider[provider] = live
      return True, live

  def discard(
      self, provider: otel_api_types.MeterProvider, instance: _T
  ) -> None:
    with self._lock:
      instances = self._by_provider.get(provider)
      if instances is not None:
        instances.discard(instance)

  def snapshot(self, live: weakref.WeakSet[_T]) -> list[_T]:
    with self._lock:
      return list(live)

FT_FLEET_KEYS: tuple[tuple[str, str], ...] = (
    ("registered", "ft/fleet/rollout_registered"),
    ("pending_weight_sync", "ft/fleet/rollout_pending_weight_sync"),
    ("active", "ft/fleet/rollout_active"),
)
FT_ACTIVE_RATIO_KEY = "ft/fleet/rollout_active_ratio"
FT_DEGRADED_KEYS: tuple[tuple[str, str], ...] = (
    ("active_ratio", "ft/fleet/degraded_sec/active_ratio"),
    ("staging_slots", "ft/fleet/degraded_sec/staging_slots"),
)
FT_EVENT_KEYS: tuple[tuple[str, str], ...] = (
    ("task_retry", "ft/rollout/task_retries_total"),
    ("session_eviction", "ft/evictions_total/task_session"),
    ("rejoin_promoted", "ft/rejoin/promoted_total"),
    ("bring_up_failure", "ft/rejoin/bring_up_failures_total"),
    ("task_unrecovered", "ft/rollout/task_unrecovered_total"),
    ("evicted_release_skip", "ft/rollout/evicted_release_skips_total"),
    ("stale_response", "ft/rollout/stale_responses_total"),
)

_INSTRUMENT_BINDINGS: tuple[
    tuple[
        otel_registry.InstrumentSpec,
        tuple[tuple[str, Mapping[str, str] | None], ...],
    ],
    ...,
] = (
    (
        otel_registry.FT_FLEET_WORKERS_SPEC,
        tuple((key, {"status": label}) for label, key in FT_FLEET_KEYS),
    ),
    (
        otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC,
        ((FT_ACTIVE_RATIO_KEY, None),),
    ),
    (
        otel_registry.FT_FLEET_DEGRADED_SEC_SPEC,
        tuple((key, {"reason": label}) for label, key in FT_DEGRADED_KEYS),
    ),
    (
        otel_registry.FT_EVENTS_SPEC,
        tuple((key, {"event": label}) for label, key in FT_EVENT_KEYS),
    ),
)


def _observe_metrics(
    live_instances: weakref.WeakSet[FaultToleranceOtelMetrics],
    entries: tuple[tuple[str, Mapping[str, str] | None], ...],
    observation_cls: type[otel_api_types.Observation],
    options: otel_api_types.CallbackOptions,
) -> Iterable[otel_api_types.Observation]:
  """Emits observations for all live instances matching `entries`."""
  del options
  for snapshot in FaultToleranceOtelMetrics._live_snapshots(live_instances):  # pylint: disable=protected-access
    for key, attrs in entries:
      yield observation_cls(float(snapshot[key]), attributes=attrs)


class FaultToleranceOtelMetrics:
  """Exports live fault-tolerance fleet gauges and event counters via OTel.

  Uses a per-`MeterProvider` weak registry (mirroring
  `worker/otel_metrics.py`) because OpenTelemetry's SDK deduplicates observable
  instruments by name per provider and ignores later callback registrations.
  Construct after `otel_setup.setup_metrics()` so the registry keys on the SDK
  `MeterProvider` rather than the pre-setup proxy. Each instrument's observable
  callback invokes `metrics_fn()` independently on each `collect()` cycle
  (matching `RolloutWorkerOtelMetrics`); a state transition occurring in the
  microseconds between callbacks can therefore appear across adjacent
  instruments on a single scrape point and self-corrects on the next tick
  (`FaultToleranceManager.metrics()` already reads its backing components under
  separate locks). Observations carry no per-instance label and assume at most
  one live `ClusterOrchestrator` per `MeterProvider` (matching production's
  single orchestrator per process). Calling `close()` detaches this instance
  immediately during `ClusterOrchestrator.shutdown()`.
  """

  _registry: _ProviderRegistry[FaultToleranceOtelMetrics] = _ProviderRegistry()

  def __init__(
      self,
      metrics_fn: Callable[[], Mapping[str, float]],
      *,
      meter_provider: otel_api_types.MeterProvider | None = None,
  ) -> None:
    self._metrics_fn = metrics_fn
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
    self._register_instruments(provider, meter, self, otel_api.Observation)

  @classmethod
  def _live_snapshots(
      cls, live_instances: weakref.WeakSet[FaultToleranceOtelMetrics]
  ) -> list[Mapping[str, float]]:
    return [
        inst._metrics_fn() for inst in cls._registry.snapshot(live_instances)  # pylint: disable=protected-access
    ]

  @classmethod
  def _register_instruments(
      cls,
      provider: otel_api_types.MeterProvider,
      meter: otel_api_types.Meter,
      instance: FaultToleranceOtelMetrics,
      observation_cls: type[otel_api_types.Observation],
  ) -> None:
    """Registers `instance` for all fault-tolerance observables on `provider`."""
    is_first, live_instances = cls._registry.register(provider, instance)
    if not is_first:
      return

    for spec, entries in _INSTRUMENT_BINDINGS:
      callback = functools.partial(
          _observe_metrics, live_instances, entries, observation_cls
      )
      factory = (
          meter.create_observable_counter
          if spec.kind == "counter"
          else meter.create_observable_gauge
      )
      factory(
          spec.name,
          callbacks=[callback],
          unit=spec.unit,
          description=spec.description,
      )

  def close(self) -> None:
    """Detaches this emitter from future OpenTelemetry scrapes."""
    provider = self._provider
    self._provider = None
    if provider is not None:
      self._registry.discard(provider, self)


def _observe_cluster_chips(
    live_instances: weakref.WeakSet[ClusterOtelMetrics],
    observation_cls: type[otel_api_types.Observation],
    options: otel_api_types.CallbackOptions,
) -> Iterable[otel_api_types.Observation]:
  """Emits `tunix.cluster.allocated_chips` observations for live clusters."""
  del options
  for counts in ClusterOtelMetrics._live_chip_counts(live_instances):  # pylint: disable=protected-access
    for (role, status), chips in counts.items():
      yield observation_cls(chips, attributes={"role": role, "status": status})


class ClusterOtelMetrics:
  """Exports live `tunix.cluster.allocated_chips` readings via OpenTelemetry.

  Uses the same per-`MeterProvider` weak registry as
  `FaultToleranceOtelMetrics` because OpenTelemetry's SDK deduplicates
  observable instruments by name per provider and ignores later callback
  registrations. Construct after `otel_setup.setup_metrics()` so the registry
  keys on the SDK `MeterProvider` rather than the pre-setup proxy. Assumes at
  most one live `ClusterOrchestrator` per `MeterProvider`; calling `close()`
  detaches this instance immediately during `ClusterOrchestrator.shutdown()`.
  """

  _registry: _ProviderRegistry[ClusterOtelMetrics] = _ProviderRegistry()

  def __init__(
      self,
      chip_counts_fn: Callable[[], Mapping[tuple[str, str], int]],
      *,
      meter_provider: otel_api_types.MeterProvider | None = None,
  ) -> None:
    self._chip_counts_fn = chip_counts_fn
    self._provider: otel_api_types.MeterProvider | None = None
    if otel_api is None:
      return
    provider = (
        meter_provider
        if meter_provider is not None
        else otel_api.get_meter_provider()
    )
    self._provider = provider
    meter = provider.get_meter(_CLUSTER_METER_NAME)
    self._register_instruments(provider, meter, self, otel_api.Observation)

  @classmethod
  def _live_chip_counts(
      cls, live_instances: weakref.WeakSet[ClusterOtelMetrics]
  ) -> list[Mapping[tuple[str, str], int]]:
    return [
        inst._chip_counts_fn()  # pylint: disable=protected-access
        for inst in cls._registry.snapshot(live_instances)
    ]

  @classmethod
  def _register_instruments(
      cls,
      provider: otel_api_types.MeterProvider,
      meter: otel_api_types.Meter,
      instance: ClusterOtelMetrics,
      observation_cls: type[otel_api_types.Observation],
  ) -> None:
    """Registers `instance` for `tunix.cluster.allocated_chips` on `provider`."""
    is_first, live_instances = cls._registry.register(provider, instance)
    if not is_first:
      return
    spec = otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC
    callback = functools.partial(
        _observe_cluster_chips, live_instances, observation_cls
    )
    meter.create_observable_gauge(
        spec.name,
        callbacks=[callback],
        unit=spec.unit,
        description=spec.description,
    )

  def close(self) -> None:
    """Detaches this emitter from future `tunix.cluster.allocated_chips` polls."""
    provider = self._provider
    self._provider = None
    if provider is not None:
      self._registry.discard(provider, self)
