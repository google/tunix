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

from collections.abc import Callable, Iterable, Iterator, Mapping
import contextlib
import functools
import logging
import math
import threading
import time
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
_WEIGHT_SYNC_METER_NAME = "tunix.weight_sync"
_WEIGHT_SYNC_VALID_MODES: frozenset[str] = frozenset(
    otel_registry.WEIGHT_SYNC_MODES
)
_WEIGHT_SYNC_VALID_PHASES: frozenset[str] = frozenset(
    otel_registry.WEIGHT_SYNC_PHASES
)
_ORCHESTRATOR_METER_NAME = "tunix.orchestrator"

ORCHESTRATOR_MODE_ATTRIBUTE = "tunix.training.mode"

_VALID_TOKEN_FATES: frozenset[str] = frozenset(otel_registry.TOKEN_FATES)
_VALID_ROLLOUT_DURATION_SEGMENTS: frozenset[str] = frozenset(
    otel_registry.ROLLOUT_DURATION_SEGMENTS
)
_VALID_ORCHESTRATOR_PHASES: frozenset[str] = frozenset(
    otel_registry.ORCHESTRATOR_PHASES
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
    self._provider: otel_api_types.MeterProvider | None = None
    if otel_api is None:
      return
    provider = (
        meter_provider
        if meter_provider is not None
        else otel_api.get_meter_provider()
    )
    self._provider = provider
    emit_fn = FaultToleranceOtelMetrics._emit_entries
    emitters = (
        (spec, functools.partial(emit_fn, entries=entries))
        for spec, entries in _FT_INSTRUMENT_BINDINGS
    )
    self._REGISTRY.register_specs(
        provider, provider.get_meter(_FT_METER_NAME), self, emitters
    )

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
    if otel_api is not None:
      provider = (
          meter_provider
          if meter_provider is not None
          else otel_api.get_meter_provider()
      )
      meter = provider.get_meter(_WEIGHT_SYNC_METER_NAME)
      phase_spec = otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC
      self._phase_sec = meter.create_histogram(
          phase_spec.name,
          unit=phase_spec.unit,
          description=phase_spec.description,
      )
      bytes_spec = otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC
      self._bytes_total = meter.create_counter(
          bytes_spec.name,
          unit=bytes_spec.unit,
          description=bytes_spec.description,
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


class OrchestratorOtelMetrics:
  """Streaming zero-JAX OpenTelemetry instruments for the dist_rl Orchestrator.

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
      queue_depths_fn: Callable[[], Mapping[str, int]] | None = None,
      dispatch_blocked_current_fn: Callable[[], float] | None = None,
      dispatch_blocked_total_fn: Callable[[], float] | None = None,
      step_fn: Callable[[], int] | None = None,
      meter_provider: otel_api_types.MeterProvider | None = None,
  ) -> None:
    self._mode_attrs: Mapping[str, str] = {ORCHESTRATOR_MODE_ATTRIBUTE: mode}
    self._queue_depths_fn = queue_depths_fn
    self._dispatch_blocked_current_fn = dispatch_blocked_current_fn
    self._dispatch_blocked_total_fn = dispatch_blocked_total_fn
    self._step_fn = step_fn
    self._provider: otel_api_types.MeterProvider | None = None
    self._meter: otel_api_types.Meter | None = None
    self._token_fate_counter: otel_api_types.Counter | None = None
    self._phase_time_counter: otel_api_types.Counter | None = None
    self._step_duration_hist: otel_api_types.Histogram | None = None
    self._rollout_duration_hist: otel_api_types.Histogram | None = None

    if otel_api is None:
      return
    provider = (
        meter_provider
        if meter_provider is not None
        else otel_api.get_meter_provider()
    )
    self._provider = provider
    meter = provider.get_meter(_ORCHESTRATOR_METER_NAME)
    self._meter = meter
    emit_float = OrchestratorOtelMetrics._emit_nonnegative_float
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
                otel_registry.ORCHESTRATOR_DISPATCH_BLOCKED_CURRENT_SPEC,
                functools.partial(
                    emit_float, reader_attr="_dispatch_blocked_current_fn"
                ),
            ),
            (
                otel_registry.ORCHESTRATOR_DISPATCH_BLOCKED_TOTAL_SPEC,
                functools.partial(
                    emit_float, reader_attr="_dispatch_blocked_total_fn"
                ),
            ),
            (
                otel_registry.ORCHESTRATOR_STEP_SPEC,
                OrchestratorOtelMetrics._emit_step,
            ),
        ),
    )

    fate_spec = otel_registry.ORCHESTRATOR_TOKEN_FATE_SPEC
    self._token_fate_counter = meter.create_counter(
        fate_spec.name,
        unit=fate_spec.unit,
        description=fate_spec.description,
    )
    phase_spec = otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC
    self._phase_time_counter = meter.create_counter(
        phase_spec.name,
        unit=phase_spec.unit,
        description=phase_spec.description,
    )
    step_dur_spec = otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC
    self._step_duration_hist = meter.create_histogram(
        step_dur_spec.name,
        unit=step_dur_spec.unit,
        description=step_dur_spec.description,
    )
    rollout_dur_spec = otel_registry.ORCHESTRATOR_ROLLOUT_DURATION_SPEC
    self._rollout_duration_hist = meter.create_histogram(
        rollout_dur_spec.name,
        unit=rollout_dur_spec.unit,
        description=rollout_dur_spec.description,
    )

    # Trigger: multi-turn step 0 can run for 20+ minutes before its first
    # scored group, and healthy runs keep `invalid == 0` / `filtered == 0`.
    # Seeding `add(0)` establishes a `t=0` baseline for Cloud Monitoring
    # `ALIGN_RATE` normalization on every bounded token-fate series immediately.
    for fate in otel_registry.TOKEN_FATES:
      self._token_fate_counter.add(
          0, attributes={**self._mode_attrs, "fate": fate}
      )

  def _emit_queue_groups(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits live orchestrator queue group depths for an open program."""
    if self._queue_depths_fn is None:
      return
    for queue_name, depth in self._queue_depths_fn().items():
      yield observation_cls(
          int(depth), attributes={**self._mode_attrs, "queue": queue_name}
      )

  def _emit_nonnegative_float(
      self,
      observation_cls: type[otel_api_types.Observation],
      *,
      reader_attr: str,
  ) -> Iterable[otel_api_types.Observation]:
    """Emits a non-negative finite float reading from a live callback attr."""
    # Look up by attribute name because one callback is registered per provider
    # across all live instances; capturing the bound callable would pin the
    # first instance's reader for every subsequent instance.
    fn = getattr(self, reader_attr)
    if fn is None:
      return
    val = float(fn())
    if math.isfinite(val):
      yield observation_cls(max(0.0, val), attributes=self._mode_attrs)

  def _emit_step(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits live completed global training step for an open program."""
    if self._step_fn is not None:
      yield observation_cls(int(self._step_fn()), attributes=self._mode_attrs)

  @property
  def enabled(self) -> bool:
    """Returns True when OpenTelemetry API instruments were initialized."""
    return self._meter is not None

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

  def record_token_fates(
      self, fate_counts: Mapping[otel_registry.TokenFate, int]
  ) -> None:
    """Streams token fate counts to `tunix.goodput.tokens.total`."""
    for fate, count in fate_counts.items():
      if fate not in _VALID_TOKEN_FATES:
        raise ValueError(
            f"Unknown token fate {fate!r}; expected one of"
            f" {otel_registry.TOKEN_FATES}."
        )
      if count < 0:
        raise ValueError(
            f"Token count for fate {fate!r} must be >= 0, got {count}."
        )
      if count > 0 and self._token_fate_counter is not None:
        self._token_fate_counter.add(
            int(count), attributes={**self._mode_attrs, "fate": fate}
        )

  def record_rollout_durations(
      self,
      segments: Iterable[tuple[otel_registry.RolloutDurationSegment, float]],
  ) -> None:
    """Streams `(segment, duration_sec)` samples to `rollout.duration`."""
    for segment, duration_sec in segments:
      if segment not in _VALID_ROLLOUT_DURATION_SEGMENTS:
        raise ValueError(
            f"Unknown rollout duration segment {segment!r}; expected one of"
            f" {otel_registry.ROLLOUT_DURATION_SEGMENTS}."
        )
      fval = float(duration_sec)
      if not math.isfinite(fval):
        continue
      if self._rollout_duration_hist is not None:
        self._rollout_duration_hist.record(
            max(0.0, fval),
            attributes={**self._mode_attrs, "segment": segment},
        )
