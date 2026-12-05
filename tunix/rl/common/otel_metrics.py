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

"""Zero-JAX OpenTelemetry metrics helpers and role emitters for RL."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
import contextlib
import dataclasses
import functools
import logging
import math
import numbers
import threading
import time
from typing import Generic, TYPE_CHECKING, TypeVar
import weakref

from tunix.rl.common import otel_registry
from tunix.trajectory import telemetry as trajectory_telemetry

if TYPE_CHECKING:
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

try:
  from opentelemetry import metrics as otel_api  # pylint: disable=g-import-not-at-top
except ImportError:
  otel_api = None

_InstanceT = TypeVar("_InstanceT")

_CLUSTER_METER_NAME = "tunix.cluster"
_SECONDS_PER_HOUR = 3600.0
_TRACKED_CHIP_STATUSES: tuple[str, ...] = ("pending_weight_sync", "active")
_CHIP_ROLE_ALIASES: Mapping[str, str] = {
    "actor": "trainer",
    "inference": "reference",
}

# `(roles, status_value, allocated_chips)` reading for one registered worker.
WorkerChipReading = tuple[Collection[str], str, int | None]

_FT_METER_NAME = "tunix.fault_tolerance"
_WEIGHT_SYNC_METER_NAME = "tunix.weight_sync"
_WEIGHT_SYNC_VALID_MODES: frozenset[str] = frozenset(
    otel_registry.WEIGHT_SYNC_MODES
)
_WEIGHT_SYNC_VALID_PHASES: frozenset[str] = frozenset(
    otel_registry.WEIGHT_SYNC_PHASES
)
_WEIGHT_SYNC_VALID_ROUND_MODES: frozenset[str] = frozenset(
    otel_registry.WEIGHT_SYNC_ROUND_MODES
)
_WEIGHT_SYNC_VALID_BREAKDOWN_STAGES: frozenset[str] = frozenset(
    otel_registry.WEIGHT_SYNC_BREAKDOWN_STAGES
)
_ORCHESTRATOR_METER_NAME = "tunix.orchestrator"

ORCHESTRATOR_MODE_ATTRIBUTE = "mode"
_VALID_ORCHESTRATOR_MODES: frozenset[str] = frozenset(
    otel_registry.ORCHESTRATOR_MODES
)
_VALID_ORCHESTRATOR_PHASES: frozenset[str] = frozenset(
    otel_registry.ORCHESTRATOR_PHASES
)
_VALID_ORCHESTRATOR_QUEUES: frozenset[str] = frozenset(
    otel_registry.ORCHESTRATOR_QUEUES
)
_TRAJ_STORE_METER_NAME = "tunix.traj_store"
_VALID_TRAJ_STORE_BACKENDS: frozenset[str] = frozenset(
    otel_registry.TRAJ_STORE_BACKENDS
)

FT_FLEET_KEYS: tuple[tuple[str, str], ...] = (
    ("registered", "ft/fleet/rollout_registered"),
    ("pending_weight_sync", "ft/fleet/rollout_pending_weight_sync"),
    ("active", "ft/fleet/rollout_active"),
)
FT_ACTIVE_RATIO_KEY = "ft/fleet/rollout_active_ratio"
FT_DEGRADED_KEYS: tuple[tuple[str, str], ...] = (
    ("active_ratio", "ft/fleet/degraded_sec/active_ratio"),
    ("min_workers", "ft/fleet/degraded_sec/min_workers"),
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

  def _register(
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

  def _snapshot(
      self, live_instances: weakref.WeakSet[_InstanceT]
  ) -> list[_InstanceT]:
    """Returns a thread-safe point-in-time list of live registered instances."""
    with self._lock:
      return list(live_instances)

  def _observe_instances(
      self,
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
    for inst in self._snapshot(live_instances):
      yield from emit_fn(inst, observation_cls)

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
    live_instances = self._register(provider, instance)
    if live_instances is None:
      return
    observation_cls = otel_api.Observation
    for spec, emit_fn in spec_emitters:
      _create_observable(
          meter,
          spec,
          functools.partial(
              self._observe_instances,
              live_instances,
              emit_fn,
              observation_cls,
          ),
      )

  def register_aggregate_spec(
      self,
      provider: otel_api_types.MeterProvider | None,
      meter: otel_api_types.Meter | None,
      instance: _InstanceT,
      spec: otel_registry.InstrumentSpec,
      emit_fn: Callable[
          [list[_InstanceT], type[otel_api_types.Observation]],
          Iterable[otel_api_types.Observation],
      ],
  ) -> None:
    """Registers `instance` and wires one provider-wide aggregated observable."""
    if provider is None or meter is None or otel_api is None:
      return
    live_instances = self._register(provider, instance)
    if live_instances is None:
      return
    observation_cls = otel_api.Observation

    def _observe(
        options: otel_api_types.CallbackOptions,
    ) -> Iterable[otel_api_types.Observation]:
      del options
      if instances := self._snapshot(live_instances):
        yield from emit_fn(instances, observation_cls)

    _create_observable(meter, spec, _observe)


def _resolve_meter(
    meter_name: str,
    meter_provider: otel_api_types.MeterProvider | None,
) -> tuple[otel_api_types.MeterProvider | None, otel_api_types.Meter | None]:
  """Resolves `(provider, meter)` for `meter_name`, or `(None, None)`."""
  if otel_api is None:
    return None, None
  provider = (
      meter_provider
      if meter_provider is not None
      else otel_api.get_meter_provider()
  )
  return provider, provider.get_meter(meter_name)


def _is_active_meter(meter: otel_api_types.Meter | None) -> bool:
  """Returns True when `meter` is backed by a real (non-NoOp, bound) Meter."""
  if meter is None or otel_api is None:
    return False
  noop_cls = getattr(otel_api, "NoOpMeter", None)
  if isinstance(noop_cls, type) and isinstance(meter, noop_cls):
    return False
  # Unbound `_ProxyMeter` holds `_real_meter = None` until a real SDK
  # `MeterProvider` is installed via `set_meter_provider()`.
  proxy_cls = getattr(getattr(otel_api, "_internal", None), "_ProxyMeter", None)
  if (isinstance(proxy_cls, type) and isinstance(meter, proxy_cls)) or type(
      meter
  ).__name__ == "_ProxyMeter":
    return _is_active_meter(getattr(meter, "_real_meter", None))
  return True


def _create_counter(
    meter: otel_api_types.Meter,
    spec: otel_registry.InstrumentSpec,
) -> otel_api_types.Counter:
  """Creates a synchronous counter on `meter` from `spec`."""
  if spec.kind != "counter":
    raise ValueError(
        "_create_counter requires a counter spec, got"
        f" {spec.kind!r} for {spec.name!r}."
    )
  return meter.create_counter(
      spec.name, unit=spec.unit, description=spec.description
  )


def _create_histogram(
    meter: otel_api_types.Meter,
    spec: otel_registry.InstrumentSpec,
) -> otel_api_types.Histogram:
  """Creates a synchronous histogram on `meter` from `spec`."""
  if spec.kind != "histogram":
    raise ValueError(
        "_create_histogram requires a histogram spec, got"
        f" {spec.kind!r} for {spec.name!r}."
    )
  return meter.create_histogram(
      spec.name, unit=spec.unit, description=spec.description
  )


def _create_observable(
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
        "_create_observable only supports gauge or counter specs, got"
        f" {spec.kind!r} for {spec.name!r}."
    )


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
    provider, meter = _resolve_meter(_FT_METER_NAME, meter_provider)
    self._provider = provider
    if provider is None or meter is None:
      return
    emit_fn = FaultToleranceOtelMetrics._emit_entries
    emitters = (
        (spec, functools.partial(emit_fn, entries=entries))
        for spec, entries in _FT_INSTRUMENT_BINDINGS
    )
    self._REGISTRY.register_specs(provider, meter, self, emitters)

  def _emit_entries(
      self,
      observation_cls: type[otel_api_types.Observation],
      *,
      entries: tuple[tuple[str, Mapping[str, str] | None], ...],
  ) -> Iterable[otel_api_types.Observation]:
    snapshot = self._metrics_fn()
    for key, attrs in entries:
      yield observation_cls(float(snapshot[key]), attributes=attrs)

  def close(self) -> None:
    """Detaches this emitter from future OpenTelemetry scrapes."""
    self._REGISTRY.discard(self._provider, self)


def _aggregate_worker_chips(
    workers: Iterable[WorkerChipReading],
    observed_roles: set[str],
) -> dict[tuple[str, str], int]:
  """Sums post-bring-up worker chips by `(role, status)` and tracks roles."""
  totals: dict[tuple[str, str], int] = {}
  for raw_roles, status, chips in workers:
    if chips is None or status not in _TRACKED_CHIP_STATUSES:
      continue
    roles = {
        _CHIP_ROLE_ALIASES.get(r, r) for r in raw_roles if r != "weight_sync"
    }
    if not roles:
      continue
    observed_roles.update(roles)
    totals[("all", status)] = totals.get(("all", status), 0) + chips
    for role in roles:
      totals[(role, status)] = totals.get((role, status), 0) + chips

  counts: dict[tuple[str, str], int] = {}
  for role in (*sorted(observed_roles), "all"):
    for status in _TRACKED_CHIP_STATUSES:
      counts[(role, status)] = totals.get((role, status), 0)
  return counts


class ClusterOtelMetrics:
  """Exports live `tunix.cluster.allocated_chips` readings via OpenTelemetry.

  Construct after `otel_setup.setup_metrics()` so the per-`MeterProvider` weak
  registry keys on the SDK `MeterProvider` rather than the pre-setup proxy.
  Assumes at most one live `ClusterOrchestrator` per `MeterProvider`; calling
  `close()` detaches this instance immediately during
  `ClusterOrchestrator.shutdown()`.
  """

  _REGISTRY: ProviderObservableRegistry[ClusterOtelMetrics] = (
      ProviderObservableRegistry()
  )

  def __init__(
      self,
      worker_chips_fn: Callable[[], Iterable[WorkerChipReading]],
      *,
      meter_provider: otel_api_types.MeterProvider | None = None,
  ) -> None:
    self._worker_chips_fn = worker_chips_fn
    self._observed_roles_lock = threading.Lock()
    self._observed_roles: set[str] = set()
    provider, meter = _resolve_meter(_CLUSTER_METER_NAME, meter_provider)
    self._provider = provider
    if provider is None or meter is None:
      return
    self._REGISTRY.register_specs(
        provider,
        meter,
        self,
        (
            (
                otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC,
                ClusterOtelMetrics._emit_chip_counts,
            ),
        ),
    )

  def _emit_chip_counts(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    workers = self._worker_chips_fn()
    with self._observed_roles_lock:
      counts = _aggregate_worker_chips(workers, self._observed_roles)
    for (role, status), chips in counts.items():
      yield observation_cls(chips, attributes={"role": role, "status": status})

  def close(self) -> None:
    """Detaches this emitter from future `tunix.cluster.allocated_chips` polls."""
    self._REGISTRY.discard(self._provider, self)


@dataclasses.dataclass(frozen=True, slots=True)
class ChipTelemetrySnapshot:
  """Atomic snapshot of live cluster chip counts and cumulative chip-seconds.

  Attributes:
    counts: Pool-deduplicated post-bring-up chip counts keyed by `(role,
      status)`.
    chip_seconds: Cumulative active physical chip-seconds keyed by canonical
      compute role plus `"all"`.
    timestamp_s: Monotonic clock timestamp at which `chip_seconds` was flushed.
  """

  counts: Mapping[tuple[str, str], int]
  chip_seconds: Mapping[str, float]
  timestamp_s: float


class ClusterChipTracker:
  """Tracks piecewise-constant active cluster chip-seconds across mutations.

  Integrates active physical chip-seconds whenever the worker set changes
  (`on_change()`) or is read (`snapshot()`), reusing `_aggregate_worker_chips`
  so OTel gauges and step-averaged scalars share identical role aliasing,
  fused-worker deduplication, and status filtering.
  """

  def __init__(
      self,
      worker_chips_fn: Callable[[], Iterable[WorkerChipReading]],
      *,
      clock: Callable[[], float] = time.monotonic,
  ) -> None:
    self._worker_chips_fn = worker_chips_fn
    self._clock = clock
    self._lock = threading.Lock()
    self._observed_roles: set[str] = set()
    self._chip_seconds: dict[str, float] = {"all": 0.0}
    # Holds the prior interval's counts for piecewise-constant integration so
    # `WorkerRegistry` can invoke `on_change()` outside its lock (maintaining a
    # single deadlock-free lock order: `ClusterChipTracker -> WorkerRegistry`).
    # `snapshot()` always queries fresh live counts under `self._lock`.
    workers = self._worker_chips_fn()
    self._last_ts: float = self._clock()
    self._last_counts: dict[tuple[str, str], int] = _aggregate_worker_chips(
        workers, self._observed_roles
    )
    for role in self._observed_roles:
      self._chip_seconds.setdefault(role, 0.0)

  def _sync_locked(self) -> tuple[dict[tuple[str, str], int], float]:
    """Flushes elapsed chip-seconds using prior counts, then refreshes counts."""
    workers = self._worker_chips_fn()
    now = self._clock()
    dt = now - self._last_ts
    if dt > 0.0:
      for role in (*self._observed_roles, "all"):
        self._chip_seconds[role] += (
            self._last_counts.get((role, "active"), 0) * dt
        )
      self._last_ts = now
    counts = _aggregate_worker_chips(workers, self._observed_roles)
    for role in self._observed_roles:
      self._chip_seconds.setdefault(role, 0.0)
    self._last_counts = counts
    return counts, self._last_ts

  def on_change(self) -> None:
    """Flushes elapsed active chip-seconds and refreshes cached chip counts."""
    with self._lock:
      self._sync_locked()

  def snapshot(self) -> ChipTelemetrySnapshot:
    """Atomically flushes and returns live counts and cumulative chip-seconds."""
    with self._lock:
      counts, now = self._sync_locked()
      return ChipTelemetrySnapshot(
          counts=dict(counts),
          chip_seconds=dict(self._chip_seconds),
          timestamp_s=now,
      )

  def step_metrics(
      self,
      *,
      start_snapshot: ChipTelemetrySnapshot,
  ) -> dict[str, float]:
    """Returns live, step-averaged, and step chip-hour metrics (`cluster/chips/*`)."""
    end_snapshot = self.snapshot()
    dt = end_snapshot.timestamp_s - start_snapshot.timestamp_s
    if dt <= 0.0:
      raise ValueError(
          "step_metrics requires end_snapshot.timestamp_s >"
          " start_snapshot.timestamp_s (got"
          f" start={start_snapshot.timestamp_s},"
          f" end={end_snapshot.timestamp_s})."
      )
    counts = end_snapshot.counts
    delta_all = (
        end_snapshot.chip_seconds["all"] - start_snapshot.chip_seconds["all"]
    )
    metrics: dict[str, float] = {
        "cluster/chips/active_total": float(counts[("all", "active")]),
        "cluster/chips/pending_weight_sync/rollout": float(
            counts.get(("rollout", "pending_weight_sync"), 0)
        ),
        "cluster/chips/step_avg_total": delta_all / dt,
        "cluster/chips/step_chip_hours_total": delta_all / _SECONDS_PER_HOUR,
    }
    observed_roles = sorted(
        role
        for role, status in counts
        if role != "all" and status == "active"
    )
    for role in observed_roles:
      delta_role = (
          end_snapshot.chip_seconds.get(role, 0.0)
          - start_snapshot.chip_seconds.get(role, 0.0)
      )
      metrics[f"cluster/chips/active/{role}"] = float(counts[(role, "active")])
      metrics[f"cluster/chips/step_avg/{role}"] = delta_role / dt
      metrics[f"cluster/chips/step_chip_hours/{role}"] = (
          delta_role / _SECONDS_PER_HOUR
      )
    return metrics


def _validate_breakdown_entry(
    subphase: otel_registry.WeightSyncBreakdownStage, duration_sec: float
) -> float:
  """Validates one weight-sync breakdown subphase and duration in seconds."""
  if subphase not in _WEIGHT_SYNC_VALID_BREAKDOWN_STAGES:
    raise ValueError(
        f"Invalid weight sync breakdown subphase {subphase!r}; expected one of"
        f" {otel_registry.WEIGHT_SYNC_BREAKDOWN_STAGES}."
    )
  is_numpy_bool = (
      type(duration_sec).__module__ == "numpy"
      and type(duration_sec).__name__ in ("bool", "bool_")
  )
  if (
      isinstance(duration_sec, bool)
      or is_numpy_bool
      or not isinstance(duration_sec, numbers.Real)
  ):
    raise TypeError(
        f"duration_sec for {subphase!r} must be a non-negative finite number,"
        f" got {duration_sec!r}."
    )
  try:
    fval = float(duration_sec)
  except OverflowError as e:
    raise ValueError(
        f"duration_sec for {subphase!r} must be a non-negative finite number,"
        f" got {duration_sec!r}."
    ) from e
  if not math.isfinite(fval) or fval < 0.0:
    raise ValueError(
        f"duration_sec for {subphase!r} must be a non-negative finite number,"
        f" got {duration_sec!r}."
    )
  return 0.0 if fval == 0.0 else fval


class WeightSyncOtelMetrics:
  """Records coordinator-level weight-sync phase durations and payload bytes.

  Stamps bounded `mode` and `auto_h2d` attributes on every point so dashboards
  distinguish streaming (`auto_h2d="true"`, where `transfer` overlaps H2H with
  pipelined H2D) from deferred H2D (`auto_h2d="false"`, where `transfer` is
  background H2H into destination host DRAM while rollout keeps serving).
  """

  def __init__(
      self,
      *,
      mode: str,
      auto_h2d: bool,
      meter_provider: otel_api_types.MeterProvider | None = None,
      clock: Callable[[], float] = time.perf_counter,
  ) -> None:
    if not isinstance(mode, str) or mode not in _WEIGHT_SYNC_VALID_MODES:
      raise ValueError(
          f"Invalid weight sync mode {mode!r}; expected one of"
          f" {otel_registry.WEIGHT_SYNC_MODES}."
      )
    if not isinstance(auto_h2d, bool):
      raise TypeError(f"auto_h2d must be a bool, got {auto_h2d!r}.")
    self._clock = clock
    self._base_attrs: dict[str, str] = {
        "mode": mode,
        "auto_h2d": "true" if auto_h2d else "false",
    }
    self._phase_sec: otel_api_types.Histogram | None = None
    self._bytes_total: otel_api_types.Counter | None = None
    self._breakdown_sec: otel_api_types.Histogram | None = None
    _, meter = _resolve_meter(_WEIGHT_SYNC_METER_NAME, meter_provider)
    if meter is not None:
      self._phase_sec = _create_histogram(
          meter, otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC
      )
      self._bytes_total = _create_counter(
          meter, otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC
      )
      self._breakdown_sec = _create_histogram(
          meter, otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC
      )

  @contextlib.contextmanager
  def track_phase(self, phase: otel_registry.WeightSyncPhase) -> Iterator[None]:
    """Times one coordinator phase and records its duration even on failure."""
    if phase not in _WEIGHT_SYNC_VALID_PHASES:
      raise ValueError(
          f"Invalid weight sync phase {phase!r}; expected one of"
          f" {otel_registry.WEIGHT_SYNC_PHASES}."
      )
    if self._phase_sec is None:
      yield
      return
    try:
      t0: float | None = self._clock()
    except Exception:  # pylint: disable=broad-except
      # Telemetry must never disrupt a live weight-sync round or alter
      # coordinator exception handling (for example masking TimeoutError).
      logging.warning(
          "Failed to read clock before weight-sync OTel phase %r.",
          phase,
          exc_info=True,
      )
      t0 = None
    try:
      yield
    finally:
      if t0 is not None:
        try:
          self._phase_sec.record(
              float(self._clock() - t0),
              attributes={**self._base_attrs, "phase": phase},
          )
        except Exception:  # pylint: disable=broad-except
          logging.warning(
              "Failed to record weight-sync OTel phase %r.",
              phase,
              exc_info=True,
          )

  def record_bytes(self, num_bytes: int) -> None:
    """Adds `num_bytes` of delivered logical weight payload to `bytes_total`."""
    if isinstance(num_bytes, bool) or not isinstance(num_bytes, int):
      raise TypeError(
          f"num_bytes must be a non-negative int, got {num_bytes!r}."
      )
    if num_bytes < 0:
      raise ValueError(f"num_bytes must be non-negative, got {num_bytes}.")
    if num_bytes == 0 or self._bytes_total is None:
      return
    try:
      self._bytes_total.add(num_bytes, attributes=self._base_attrs)
    except Exception:  # pylint: disable=broad-except
      # Telemetry must never abort a live weight-sync round or strand quiesced
      # destinations.
      logging.warning(
          "Failed to record weight-sync OTel bytes (%d).",
          num_bytes,
          exc_info=True,
      )

  def record_breakdown(
      self,
      *,
      round_mode: otel_registry.WeightSyncRoundMode,
      subphases_sec: Mapping[otel_registry.WeightSyncBreakdownStage, float],
  ) -> None:
    """Records worker-reported sub-phase latencies (seconds) for one round."""
    if round_mode not in _WEIGHT_SYNC_VALID_ROUND_MODES:
      raise ValueError(
          f"Invalid weight sync round_mode {round_mode!r}; expected one of"
          f" {otel_registry.WEIGHT_SYNC_ROUND_MODES}."
      )
    validated = [
        (subphase, _validate_breakdown_entry(subphase, duration_sec))
        for subphase, duration_sec in subphases_sec.items()
    ]
    if self._breakdown_sec is None or not validated:
      return
    for subphase, fval in validated:
      try:
        self._breakdown_sec.record(
            fval,
            attributes={
                **self._base_attrs,
                "round_mode": round_mode,
                "subphase": subphase,
            },
        )
      except Exception:  # pylint: disable=broad-except
        # Telemetry must never abort a live weight-sync round.
        logging.warning(
            "Failed to record weight-sync OTel breakdown %r.",
            subphase,
            exc_info=True,
        )


class OrchestratorOtelMetrics:
  """Streaming zero-JAX OpenTelemetry instruments for the RL Orchestrator.

  Construct after `otel_setup.setup_metrics()` so the per-`MeterProvider` weak
  registry keys on the SDK `MeterProvider` rather than the pre-setup proxy.
  Accepts only primitive scalars and live-reader callbacks so this module stays
  free of JAX, NumPy, and `orchestrator` imports. Calling `close()` detaches
  observable callbacks immediately when a `StandardRLProgram` closes.
  """

  _REGISTRY: ProviderObservableRegistry[OrchestratorOtelMetrics] = (
      ProviderObservableRegistry()
  )

  def __init__(
      self,
      *,
      mode: str,
      step_fn: Callable[[], int],
      queue_depths_fn: Callable[
          [], Mapping[otel_registry.OrchestratorQueue, int]
      ],
      meter_provider: otel_api_types.MeterProvider | None = None,
  ) -> None:
    if not isinstance(mode, str) or mode not in _VALID_ORCHESTRATOR_MODES:
      raise ValueError(
          f"Invalid orchestrator mode {mode!r}; expected one of"
          f" {otel_registry.ORCHESTRATOR_MODES}."
      )
    self._mode_attrs: Mapping[str, str] = {ORCHESTRATOR_MODE_ATTRIBUTE: mode}
    self._queue_depths_fn = queue_depths_fn
    self._step_fn = step_fn
    provider, meter = _resolve_meter(_ORCHESTRATOR_METER_NAME, meter_provider)
    self._provider = provider
    self._meter = meter
    self._phase_time_counter: otel_api_types.Counter | None = None
    self._step_duration_hist: otel_api_types.Histogram | None = None
    if provider is None or meter is None:
      return
    self._REGISTRY.register_specs(
        provider,
        meter,
        self,
        (
            (
                otel_registry.ORCHESTRATOR_QUEUE_GROUPS_SPEC,
                OrchestratorOtelMetrics._emit_queue_groups,
            ),
            (
                otel_registry.ORCHESTRATOR_STEP_SPEC,
                OrchestratorOtelMetrics._emit_step,
            ),
        ),
    )
    self._phase_time_counter = _create_counter(
        meter, otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC
    )
    self._step_duration_hist = _create_histogram(
        meter, otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC
    )

  def _emit_queue_groups(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits live orchestrator queue group depths for an open program."""
    depths = self._queue_depths_fn()
    if depths.keys() != _VALID_ORCHESTRATOR_QUEUES:
      raise ValueError(
          "Expected orchestrator queue keys"
          f" {otel_registry.ORCHESTRATOR_QUEUES}, got {tuple(depths)}."
      )
    for queue_name in otel_registry.ORCHESTRATOR_QUEUES:
      yield observation_cls(
          int(depths[queue_name]),
          attributes={**self._mode_attrs, "queue": queue_name},
      )

  def _emit_step(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits live completed global training step for an open program."""
    yield observation_cls(int(self._step_fn()), attributes=self._mode_attrs)

  @property
  def enabled(self) -> bool:
    """Returns True when backed by an active (non-NoOp, bound) OTel Meter."""
    return _is_active_meter(self._meter)

  def close(self) -> None:
    """Detaches observable callbacks so closed programs can be collected."""
    self._REGISTRY.discard(self._provider, self)

  def record_phase_time(
      self, phase: otel_registry.OrchestratorPhase, duration_sec: float
  ) -> None:
    """Adds elapsed seconds for one completed orchestrator sub-phase."""
    if phase not in _VALID_ORCHESTRATOR_PHASES:
      raise ValueError(
          f"Unknown orchestrator phase {phase!r}; expected one of"
          f" {otel_registry.ORCHESTRATOR_PHASES}."
      )
    fval = float(duration_sec)
    if not math.isfinite(fval) or fval <= 0.0:
      return
    if self._phase_time_counter is not None:
      self._phase_time_counter.add(
          fval, attributes={**self._mode_attrs, "phase": phase}
      )

  def record_step_duration(self, duration_sec: float) -> None:
    """Records one end-to-end global training step duration."""
    fval = float(duration_sec)
    if not math.isfinite(fval):
      return
    if self._step_duration_hist is not None:
      self._step_duration_hist.record(
          max(0.0, fval), attributes=self._mode_attrs
      )


class TrajectoryStoreOtelMetrics:
  """Exports TrajectoryStore stalls, write latency, queue, drops, and bytes.

  Construct after `otel_setup.setup_metrics()` so the per-`MeterProvider` weak
  registry keys on the SDK `MeterProvider` rather than the pre-setup proxy.
  When OTel is unconfigured, every method is an O(1) no-op.
  `tunix.traj_store.queue_depth` sums live writer queue depths per backend on
  each scrape so multiple writers in one process never collide.
  """

  _QUEUE_REGISTRY: ProviderObservableRegistry[TrajectoryStoreOtelMetrics] = (
      ProviderObservableRegistry()
  )

  def __init__(
      self,
      backend: otel_registry.TrajStoreBackend,
      queue_depth_fn: Callable[[], int],
      *,
      meter_provider: otel_api_types.MeterProvider | None = None,
  ) -> None:
    if backend not in _VALID_TRAJ_STORE_BACKENDS:
      raise ValueError(
          f"Unknown traj_store backend {backend!r}; expected one of"
          f" {otel_registry.TRAJ_STORE_BACKENDS}."
      )
    self._backend = backend
    self._queue_depth_fn = queue_depth_fn
    self._provider: otel_api_types.MeterProvider | None = None
    self._caller_stall: otel_api_types.Histogram | None = None
    self._write_sec: otel_api_types.Histogram | None = None
    self._lost_tasks: otel_api_types.Counter | None = None
    self._tasks_written: otel_api_types.Counter | None = None
    self._bytes_written: otel_api_types.Counter | None = None
    provider, meter = _resolve_meter(_TRAJ_STORE_METER_NAME, meter_provider)
    if provider is None or meter is None or not _is_active_meter(meter):
      return
    self._provider = provider
    self._caller_stall = _create_histogram(
        meter, otel_registry.TRAJ_STORE_CALLER_STALL_SEC_SPEC
    )
    self._write_sec = _create_histogram(
        meter, otel_registry.TRAJ_STORE_WRITE_SEC_SPEC
    )
    self._lost_tasks = _create_counter(
        meter, otel_registry.TRAJ_STORE_LOST_TASKS_TOTAL_SPEC
    )
    self._tasks_written = _create_counter(
        meter, otel_registry.TRAJ_STORE_TASKS_WRITTEN_TOTAL_SPEC
    )
    self._bytes_written = _create_counter(
        meter, otel_registry.TRAJ_STORE_BYTES_WRITTEN_TOTAL_SPEC
    )
    for reason in otel_registry.TRAJ_STORE_LOST_REASONS:
      self._lost_tasks.add(0, attributes={"backend": backend, "reason": reason})
    self._tasks_written.add(0, attributes={"backend": backend})
    self._QUEUE_REGISTRY.register_aggregate_spec(
        provider,
        meter,
        self,
        otel_registry.TRAJ_STORE_QUEUE_DEPTH_SPEC,
        self._emit_queue_depths,
    )

  @staticmethod
  def _emit_queue_depths(
      instances: list[TrajectoryStoreOtelMetrics],
      observation_cls: type[otel_api_types.Observation],
  ) -> Iterable[otel_api_types.Observation]:
    """Sums queued task counts per backend across all live writers."""
    totals: dict[otel_registry.TrajStoreBackend, int] = {}
    for inst in instances:
      # pylint: disable=protected-access
      totals[inst._backend] = (
          totals.get(inst._backend, 0) + inst._queue_depth_fn()
      )
      # pylint: enable=protected-access
    for backend, depth in totals.items():
      yield observation_cls(depth, attributes={"backend": backend})

  @contextlib.contextmanager
  def track_caller_stall(self, op: str) -> Iterator[None]:
    """Times a caller-thread store operation and records `caller_stall_sec`."""
    if self._caller_stall is None:
      yield
      return
    start_s = time.perf_counter()
    try:
      yield
    finally:
      self._caller_stall.record(
          time.perf_counter() - start_s,
          attributes={"backend": self._backend, "op": op},
      )

  @contextlib.contextmanager
  def track_write(self) -> Iterator[None]:
    """Times a background batch write and records `write_sec`."""
    if self._write_sec is None:
      yield
      return
    start_s = time.perf_counter()
    try:
      yield
    finally:
      self._write_sec.record(
          time.perf_counter() - start_s, attributes={"backend": self._backend}
      )

  def record_lost_tasks(self, reason: str, count: int = 1) -> None:
    """Increments dropped/failed write task count for `reason`."""
    if self._lost_tasks is not None and count > 0:
      self._lost_tasks.add(
          count, attributes={"backend": self._backend, "reason": reason}
      )

  def record_tasks_written(self, count: int = 1) -> None:
    """Increments successfully persisted write task count."""
    if self._tasks_written is not None and count > 0:
      self._tasks_written.add(count, attributes={"backend": self._backend})

  def record_bytes_written(self, record_type: str, num_bytes: int) -> None:
    """Adds serialized payload bytes written for `record_type`."""
    if self._bytes_written is not None and num_bytes > 0:
      self._bytes_written.add(
          num_bytes,
          attributes={"backend": self._backend, "record_type": record_type},
      )

  def close(self) -> None:
    """Detaches this emitter from future `queue_depth` scrapes."""
    self._QUEUE_REGISTRY.discard(self._provider, self)


def register_trajectory_store_telemetry(
    meter_provider: otel_api_types.MeterProvider | None = None,
) -> None:
  """Registers `TrajectoryStoreOtelMetrics` as the `trajectory` factory."""

  def _factory(
      backend: str,
      queue_depth_fn: Callable[[], int],
  ) -> trajectory_telemetry.StoreTelemetry:
    if backend not in _VALID_TRAJ_STORE_BACKENDS:
      return trajectory_telemetry.NOOP_TELEMETRY
    return TrajectoryStoreOtelMetrics(
        backend,  # type: ignore[arg-type]
        queue_depth_fn,
        meter_provider=meter_provider,
    )

  trajectory_telemetry.set_telemetry_factory(_factory)
