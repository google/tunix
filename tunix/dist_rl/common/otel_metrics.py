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

"""Zero-JAX OpenTelemetry metrics helpers and role emitters for dist_rl."""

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

_InstanceT = TypeVar("_InstanceT")

_FT_METER_NAME = "tunix.fault_tolerance"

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

_FT_INSTRUMENT_BINDINGS: tuple[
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


class ProviderObservableRegistry(Generic[_InstanceT]):
  """Per-`MeterProvider` weak registry for deduplicated OTel observables.

  OpenTelemetry's SDK deduplicates observable instruments by name per
  `MeterProvider` and silently ignores callbacks registered by subsequent calls.
  Each emitter class holds one registry instance so callbacks are registered
  once per provider without pinning providers or shut-down emitters in memory.
  """

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._by_provider: weakref.WeakKeyDictionary[
        otel_api_types.MeterProvider, weakref.WeakSet[_InstanceT]
    ] = weakref.WeakKeyDictionary()

  def register(
      self,
      provider: otel_api_types.MeterProvider,
      instance: _InstanceT,
  ) -> weakref.WeakSet[_InstanceT] | None:
    """Registers `instance` on `provider`; returns the WeakSet on first call."""
    with self._lock:
      existing = self._by_provider.get(provider)
      if existing is not None:
        existing.add(instance)
        return None
      live_instances: weakref.WeakSet[_InstanceT] = weakref.WeakSet([instance])
      self._by_provider[provider] = live_instances
      return live_instances

  def snapshot(
      self, live_instances: weakref.WeakSet[_InstanceT]
  ) -> list[_InstanceT]:
    """Returns a thread-safe point-in-time list of live registered instances."""
    with self._lock:
      return list(live_instances)

  def discard(
      self,
      provider: otel_api_types.MeterProvider | None,
      instance: _InstanceT,
  ) -> None:
    """Detaches `instance` from `provider` immediately on shutdown."""
    if provider is None:
      return
    with self._lock:
      instances = self._by_provider.get(provider)
      if instances is not None:
        instances.discard(instance)

  def register_specs(
      self,
      provider: otel_api_types.MeterProvider | None,
      meter: otel_api_types.Meter | None,
      instance: _InstanceT,
      spec_emitters: Iterable[
          tuple[
              otel_registry.InstrumentSpec,
              Callable[
                  [_InstanceT, type[otel_api_types.Observation]],
                  Iterable[otel_api_types.Observation],
              ],
          ]
      ],
  ) -> None:
    """Registers `instance` and wires observable specs once per `provider`."""
    if provider is None or meter is None or otel_api is None:
      return
    live_instances = self.register(provider, instance)
    if live_instances is None:
      return
    observation_cls = otel_api.Observation
    for spec, emit_fn in spec_emitters:
      create_observable(
          meter,
          spec,
          functools.partial(
              _observe_instances,
              self,
              live_instances,
              emit_fn,
              observation_cls,
          ),
      )


def _observe_instances(
    registry: ProviderObservableRegistry[_InstanceT],
    live_instances: weakref.WeakSet[_InstanceT],
    emit_fn: Callable[
        [_InstanceT, type[otel_api_types.Observation]],
        Iterable[otel_api_types.Observation],
    ],
    observation_cls: type[otel_api_types.Observation],
    options: otel_api_types.CallbackOptions,
) -> Iterable[otel_api_types.Observation]:
  """Invokes `emit_fn` across every live instance registered on a provider."""
  del options
  for inst in registry.snapshot(live_instances):
    yield from emit_fn(inst, observation_cls)


def create_observable(
    meter: otel_api_types.Meter,
    spec: otel_registry.InstrumentSpec,
    callback: Callable[
        [otel_api_types.CallbackOptions],
        Iterable[otel_api_types.Observation],
    ],
) -> None:
  """Registers an observable gauge or counter from `spec` on `meter`."""
  if spec.kind == "gauge":
    meter.create_observable_gauge(
        spec.name,
        callbacks=[callback],
        unit=spec.unit,
        description=spec.description,
    )
  elif spec.kind == "counter":
    meter.create_observable_counter(
        spec.name,
        callbacks=[callback],
        unit=spec.unit,
        description=spec.description,
    )
  else:
    raise ValueError(
        "create_observable only supports gauge or counter specs, got"
        f" {spec.kind!r} for {spec.name!r}."
    )


def _observe_ft_metrics(
    registry: ProviderObservableRegistry[FaultToleranceOtelMetrics],
    live_instances: weakref.WeakSet[FaultToleranceOtelMetrics],
    entries: tuple[tuple[str, Mapping[str, str] | None], ...],
    observation_cls: type[otel_api_types.Observation],
    options: otel_api_types.CallbackOptions,
) -> Iterable[otel_api_types.Observation]:
  """Emits fault-tolerance observations for live instances matching `entries`."""
  del options
  for inst in registry.snapshot(live_instances):
    snapshot = inst._metrics_fn()  # pylint: disable=protected-access
    for key, attrs in entries:
      yield observation_cls(float(snapshot[key]), attributes=attrs)


class FaultToleranceOtelMetrics:
  """Exports live fault-tolerance fleet gauges and event counters via OTel.

  Construct after `otel_setup.setup_metrics()` so the per-`MeterProvider` weak
  registry keys on the SDK `MeterProvider` rather than the pre-setup proxy.
  Each instrument's observable callback invokes `metrics_fn()` independently on
  each `collect()` cycle (matching `RolloutWorkerOtelMetrics`); a state
  transition occurring in the microseconds between callbacks can therefore
  appear across adjacent instruments on a single scrape point and self-corrects
  on the next tick (`FaultToleranceManager.metrics()` already reads its backing
  components under separate locks). Observations carry no per-instance label
  and assume at most one live `ClusterOrchestrator` per `MeterProvider`
  (matching production's single orchestrator per process). Calling `close()`
  detaches this instance immediately during `ClusterOrchestrator.shutdown()`.
  """

  _REGISTRY: ProviderObservableRegistry[FaultToleranceOtelMetrics] = (
      ProviderObservableRegistry()
  )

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
    live_instances = self._REGISTRY.register(provider, self)
    if live_instances is None:
      return
    meter = provider.get_meter(_FT_METER_NAME)
    observation_cls = otel_api.Observation
    for spec, entries in _FT_INSTRUMENT_BINDINGS:
      callback = functools.partial(
          _observe_ft_metrics,
          self._REGISTRY,
          live_instances,
          entries,
          observation_cls,
      )
      create_observable(meter, spec, callback)

  def close(self) -> None:
    """Detaches this emitter from future OpenTelemetry scrapes."""
    self._REGISTRY.discard(self._provider, self)
