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

"""OpenTelemetry metrics helpers and role instruments for dist_rl workers.

`WorkerMeter` is the role-agnostic part every worker uses the same way: the
optional `opentelemetry` import, the choice of `MeterProvider`, and stamping
`worker_id` on every data point. `TrainerWorkerOtelMetrics` and
`RolloutWorkerOtelMetrics` build on `WorkerMeter` to encapsulate each role's
instruments, boundary validators, and recording state so `trainer_worker.py`
and `rollout_worker.py` stay focused on worker lifecycle and RPC dispatch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
import contextlib
import dataclasses
import functools
import logging
import math
import os
import threading
import time
from typing import Any, Literal, Protocol, TYPE_CHECKING
import weakref

import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import lineage
from tunix.dist_rl.common import otel_registry
from tunix.dist_rl.worker import device_idle_tracker
from tunix.rl.agentic.agents import agent_types

if TYPE_CHECKING:
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

try:
  from opentelemetry import metrics as otel_api  # pylint: disable=g-import-not-at-top
except ImportError:
  otel_api = None

# Metadata keys stamped by `BatchAssembler` onto `RLTrainerPayload.metadata`
# (and forwarded into `TrainRequest.metadata` by `DistributedRLEngine`) for
# `TrainerWorker` OpenTelemetry metrics.
VALID_TOKENS_METADATA_KEY = "valid_tokens"
CAPACITY_TOKENS_METADATA_KEY = "capacity_tokens"
MB_READY_TIME_S_METADATA_KEY = "mb_ready_time_s"

# Clock seams for deterministic unit tests without patching global `time` hooks.
now_s: Callable[[], float] = time.time
perf_counter_s: Callable[[], float] = time.perf_counter


class BoundInstrument:
  """A counter or histogram that stamps `worker_id` on every data point.

  Does nothing when `opentelemetry` is not installed, so role code records
  unconditionally instead of checking an enabled flag at every call site.
  """

  def __init__(self, emit: Callable[..., None] | None, worker_id: str):
    self._emit = emit
    self._worker_id = worker_id

  def record(self, value: int | float, **attributes: str) -> None:
    """Records `value` with `worker_id` plus the given attributes."""
    if self._emit is not None:
      self._emit(value, attributes={"worker_id": self._worker_id, **attributes})

  # Counters read better as `add`; the behavior is identical.
  add = record


class WorkerMeter:
  """Per-worker source of OpenTelemetry instruments, shared by all roles.

  Attributes:
    worker_id: Worker identifier stamped on every data point.
    provider: The resolved `MeterProvider`, or None when `opentelemetry` is not
      installed.
    meter: The underlying `Meter` for instruments that this class does not wrap
      (such as observable gauges), or None when `opentelemetry` is not
      installed.
  """

  def __init__(
      self,
      scope: str,
      worker_id: str,
      meter_provider: otel_api_types.MeterProvider | None = None,
  ):
    """Initializes the meter.

    Args:
      scope: Instrumentation scope name, for example `"tunix.trainer"`.
      worker_id: Worker identifier stamped on every data point.
      meter_provider: Optional `MeterProvider` override for testing; defaults to
        the global `MeterProvider` when None.
    """
    self.worker_id = worker_id
    self.provider: otel_api_types.MeterProvider | None = None
    self.meter: otel_api_types.Meter | None = None
    if otel_api is not None:
      self.provider = meter_provider or otel_api.get_meter_provider()
      self.meter = self.provider.get_meter(scope)

  @property
  def enabled(self) -> bool:
    """Whether instruments from this meter record anything."""
    return self.meter is not None

  def histogram(
      self, name: str, *, unit: str, description: str
  ) -> BoundInstrument:
    """Creates a histogram bound to this worker."""
    if self.meter is None:
      return BoundInstrument(None, self.worker_id)
    histogram = self.meter.create_histogram(
        name, unit=unit, description=description
    )
    return BoundInstrument(histogram.record, self.worker_id)

  def counter(
      self, name: str, *, unit: str, description: str
  ) -> BoundInstrument:
    """Creates a counter bound to this worker."""
    if self.meter is None:
      return BoundInstrument(None, self.worker_id)
    counter = self.meter.create_counter(
        name, unit=unit, description=description
    )
    return BoundInstrument(counter.add, self.worker_id)

  def from_spec(self, spec: otel_registry.InstrumentSpec) -> BoundInstrument:
    """Creates a bound counter or histogram directly from `spec`."""
    if spec.kind == "histogram":
      return self.histogram(
          spec.name, unit=spec.unit, description=spec.description
      )
    if spec.kind == "counter":
      return self.counter(
          spec.name, unit=spec.unit, description=spec.description
      )
    raise ValueError(
        "WorkerMeter.from_spec only builds counters/histograms, got"
        f" {spec.kind!r} for {spec.name!r}."
    )


def extract_payload_tokens(
    payload: datatypes.TrainerPayload,
) -> tuple[int, int] | None:
  """Extracts `(valid_tokens, padded_tokens)` stamped by `BatchAssembler`.

  Only `BatchAssembler`-stamped `RLTrainerPayload` batches carry precomputed
  token counts in `payload.metadata` so `TrainerWorker.fwd_bwd` runs in `O(1)`
  without scanning `[B, T]` masks; `SFTTrainerPayload` and unstamped legacy
  `RLTrainerPayload` batches return `None`.

  Args:
    payload: The trainer microbatch payload passed to `TrainerWorker.fwd_bwd`.

  Returns:
    `(valid_tokens, padded_tokens)` when both `VALID_TOKENS_METADATA_KEY` and
    `CAPACITY_TOKENS_METADATA_KEY` are present on `RLTrainerPayload.metadata`,
    or `None` when the payload is not an `RLTrainerPayload` or carries neither
    key.

  Raises:
    TypeError: If `payload.metadata` is not a `Mapping` or either token count is
      not an integer (`int` or `np.integer`, excluding `bool`).
    ValueError: If only one of the two keys is set, or if
      `not (0 <= valid_tokens <= capacity_tokens)`.
  """
  if not isinstance(payload, datatypes.RLTrainerPayload):
    return None
  if not isinstance(payload.metadata, Mapping):
    raise TypeError(
        "RLTrainerPayload.metadata must be a Mapping, got"
        f" {type(payload.metadata).__name__}."
    )
  raw_valid = payload.metadata.get(VALID_TOKENS_METADATA_KEY)
  raw_capacity = payload.metadata.get(CAPACITY_TOKENS_METADATA_KEY)
  if raw_valid is None and raw_capacity is None:
    return None
  if raw_valid is None or raw_capacity is None:
    raise ValueError(
        "payload.metadata must set both"
        f" {VALID_TOKENS_METADATA_KEY!r} and"
        f" {CAPACITY_TOKENS_METADATA_KEY!r} together, got"
        f" valid_tokens={raw_valid!r}, capacity_tokens={raw_capacity!r}."
    )
  if (
      isinstance(raw_valid, bool)
      or isinstance(raw_capacity, bool)
      or not isinstance(raw_valid, (int, np.integer))
      or not isinstance(raw_capacity, (int, np.integer))
  ):
    raise TypeError(
        f"{VALID_TOKENS_METADATA_KEY!r} and {CAPACITY_TOKENS_METADATA_KEY!r} in"
        " payload.metadata must be integers, got"
        f" valid_tokens={raw_valid!r}, capacity_tokens={raw_capacity!r}."
    )
  valid_tokens = int(raw_valid)
  capacity_tokens = int(raw_capacity)
  if not (0 <= valid_tokens <= capacity_tokens):
    raise ValueError(
        "Expected 0 <= valid_tokens <= capacity_tokens in payload.metadata,"
        f" got valid_tokens={valid_tokens},"
        f" capacity_tokens={capacity_tokens}."
    )
  return valid_tokens, capacity_tokens - valid_tokens


def extract_mb_ready_time_s(
    req_metadata: Mapping[str, Any] | None,
) -> float | None:
  """Validates and extracts `mb_ready_time_s` from `TrainRequest.metadata`.

  Args:
    req_metadata: Optional metadata mapping on `TrainRequest`.

  Returns:
    The validated non-negative finite `mb_ready_time_s` timestamp in seconds, or
    `None` if `req_metadata` is empty or does not contain
    `MB_READY_TIME_S_METADATA_KEY`.

  Raises:
    TypeError: If `mb_ready_time_s` is a boolean or not a real number (`int`,
      `float`, `np.integer`, or `np.floating`).
    ValueError: If `mb_ready_time_s` is `NaN`, infinite, or negative.
  """
  if not req_metadata:
    return None
  raw_ready_s = req_metadata.get(MB_READY_TIME_S_METADATA_KEY)
  if raw_ready_s is None:
    return None
  if isinstance(raw_ready_s, bool) or not isinstance(
      raw_ready_s, (int, float, np.integer, np.floating)
  ):
    raise TypeError(
        f"{MB_READY_TIME_S_METADATA_KEY!r} in request.metadata must be a real"
        f" number, got {raw_ready_s!r}."
    )
  mb_ready_s = float(raw_ready_s)
  if not math.isfinite(mb_ready_s) or mb_ready_s < 0.0:
    raise ValueError(
        f"{MB_READY_TIME_S_METADATA_KEY!r} in request.metadata must be a"
        f" non-negative finite number, got {raw_ready_s!r}."
    )
  return mb_ready_s


class TrainerWorkerOtelMetrics:
  """Encapsulates OpenTelemetry instruments and recording for TrainerWorker.

  Note on async JAX dispatch (TODO(b/579110728)): `fwd_bwd` records host-side
  dispatch duration so microbatch pipelining is not blocked by host
  synchronization, whereas `update` (`phase="optimizer_step"`, which includes
  `trainer.get_metrics()`), `prepare_weight_sync` (`direction="send"`), and
  `per_token_logps` synchronize the device on the host. Because
  `last_free_time_s` is anchored when each device-occupying RPC returns on the
  host, `tunix.trainer.starvation.duration{kind="trainer_idle"}` between back-to
  -back `fwd_bwd` microbatches measures host-side inter-RPC idle time and can
  overstate device idle time by up to the queued device execution duration.
  """

  def __init__(
      self,
      worker_id: str,
      meter_provider: otel_api_types.MeterProvider | None = None,
      idle_clock: Callable[[], float] = time.monotonic,
  ):
    self.last_free_time_s: float | None = None
    self._idle_tracker = device_idle_tracker.DeviceIdleTracker(clock=idle_clock)
    self._meter = WorkerMeter("tunix.trainer", worker_id, meter_provider)
    self._step_duration = self._meter.from_spec(
        otel_registry.TRAINER_STEP_DURATION_SPEC
    )
    self._tokens_processed = self._meter.from_spec(
        otel_registry.TRAINER_TOKENS_PROCESSED_SPEC
    )
    self._weight_sync_duration = self._meter.from_spec(
        otel_registry.TRAINER_WEIGHT_SYNC_DURATION_SPEC
    )
    self._starvation_duration = self._meter.from_spec(
        otel_registry.TRAINER_STARVATION_DURATION_SPEC
    )

  def idle_clock_now(self) -> float:
    """Returns the current reading of the device idle tracker's clock."""
    return self._idle_tracker.now()

  def record_fwd_bwd(
      self,
      t_enter: float,
      wait_until_done: Callable[[], object] | None,
  ) -> None:
    """Records a dispatched `fwd_bwd` computation or marks the device busy."""
    if wait_until_done is not None:
      self._idle_tracker.record(t_enter, wait_until_done)
    else:
      self._idle_tracker.mark_busy_until_now()

  def flush_data_waits(self) -> tuple[float, ...]:
    """Returns and clears per-microbatch device idle times in dispatch order."""
    return self._idle_tracker.flush()

  def reset_idle(self) -> None:
    """Clears recorded device idle times and marks the device busy until now."""
    self._idle_tracker.reset()

  def close(self, *, wait: bool) -> None:
    """Stops the device idle tracker's background observer thread."""
    self._idle_tracker.close(wait=wait)

  def record_starvation(self, mb_ready_s: float | None) -> None:
    """Records `trainer_idle` and `data_fetch_delay` before a microbatch."""
    if not self._meter.enabled or self.last_free_time_s is None:
      return
    now_wall_s = now_s()
    idle_s = max(0.0, now_wall_s - self.last_free_time_s)
    self._starvation_duration.record(float(idle_s), kind="trainer_idle")
    if mb_ready_s is not None:
      fetch_delay_s = max(
          0.0, now_wall_s - max(self.last_free_time_s, mb_ready_s)
      )
      self._starvation_duration.record(
          float(fetch_delay_s), kind="data_fetch_delay"
      )

  @contextlib.contextmanager
  def track_rpc(
      self,
      *,
      phase: str | None = None,
      weight_sync_direction: str | None = None,
      token_counts: tuple[int, int] | None = None,
      arm: bool = False,
      refresh_free_time: bool = True,
  ) -> Iterator[None]:
    """Times a worker RPC, updates `last_free_time_s`, and records metrics on success.

    Args:
      phase: `step.duration` phase to record the RPC under, if any.
      weight_sync_direction: `weight_sync.duration` direction to record the RPC
        under, if any.
      token_counts: `(valid, padded)` tokens to add to `tokens.processed`.
      arm: Whether this RPC starts the busy anchor when it is still unset.
      refresh_free_time: Whether the RPC occupied the trainer. False for an RPC
        that can land while the trainer is idle, so the idle time before it is
        not lost.
    """
    # Trigger: only `fwd_bwd` passes `arm=True`; `compile`,
    # `restore_checkpoint`, and weight-sync RPCs leave `arm=False`. Before the
    # first training microbatch arrives, startup `compile()` and initial weight
    # sync run followed by the first rollout generation wait. Keeping
    # `last_free_time_s` as `None` until the first `fwd_bwd` completes prevents
    # cold-start setup and initial rollout wait from polluting steady-state
    # `trainer_idle`, while refreshing the busy anchor on every device-occupying
    # RPC thereafter.
    timed = phase is not None or weight_sync_direction is not None
    t0 = perf_counter_s() if timed else 0.0
    try:
      yield
      elapsed_s = (perf_counter_s() - t0) if timed else 0.0
    finally:
      if refresh_free_time and (arm or self.last_free_time_s is not None):
        self.last_free_time_s = now_s()
      if refresh_free_time and not arm:
        self._idle_tracker.mark_busy_until_now()
    if phase is not None:
      self._step_duration.record(float(elapsed_s), phase=phase)
    if weight_sync_direction is not None:
      self._weight_sync_duration.record(
          float(elapsed_s), direction=weight_sync_direction
      )
    if token_counts is not None:
      valid_tokens, padded_tokens = token_counts
      self._tokens_processed.add(valid_tokens, token_type="valid")
      self._tokens_processed.add(padded_tokens, token_type="padded")


_ERROR_STATUS_NAMES: frozenset[str] = frozenset(
    s.name for s in agent_types.INVALID_TRAJECTORY_STATUSES
)


def _require_mapping(
    traj: Mapping[str, Any], key: str
) -> Mapping[str, Any] | None:
  """Returns `traj[key]` when present and a `Mapping`, or raises `TypeError`."""
  val = traj.get(key)
  if val is None:
    return None
  if not isinstance(val, Mapping):
    raise TypeError(f"Expected Mapping for traj[{key!r}], got {type(val)!r}.")
  return val


def validate_trajectory_dict(traj: Any) -> tuple[Mapping[str, Any], str]:
  """Validates `TrajectoryItem.traj` mapping, status name, and timing dicts."""
  if not isinstance(traj, Mapping):
    raise TypeError(
        f"Expected Mapping for TrajectoryItem.traj, got {type(traj)!r}."
    )
  raw_status = traj["status"]
  if not isinstance(raw_status, str):
    raise TypeError(
        "Expected canonical str TrajectoryStatus name for traj['status'], got"
        f" {type(raw_status)!r}."
    )
  status = datatypes.TrajectoryStatus[raw_status].name
  _require_mapping(traj, "env_time")
  _require_mapping(traj, "reward_time")
  return traj, status


class _PrometheusSampleLike(Protocol):
  """Structural view of a `prometheus_client` `Sample`."""

  @property
  def name(self) -> str:
    ...

  @property
  def value(self) -> float:
    ...


class _PrometheusMetricFamilyLike(Protocol):
  """Structural view of a `prometheus_client` `Metric` family."""

  @property
  def name(self) -> str:
    ...

  @property
  def samples(self) -> Iterable[_PrometheusSampleLike]:
    ...


@dataclasses.dataclass(frozen=True, kw_only=True)
class VllmStatsSnapshot:
  """Point-in-time vLLM scheduler load and cumulative engine counters."""

  requests_running: int
  requests_waiting: int
  kv_cache_usage_ratio: float
  decode_tokens_total: int
  preemptions_total: int


class _MonotonicOffset:
  """Keeps a Prometheus counter monotonically non-decreasing across restarts."""

  def __init__(self) -> None:
    self._offset = 0
    self._last_raw = 0

  def update(self, raw: int) -> int:
    if raw < self._last_raw:
      self._offset += self._last_raw
    self._last_raw = raw
    return self._offset + raw


_VLLM_PROM_RUNNING_FAMILY = "vllm:num_requests_running"
_VLLM_PROM_WAITING_FAMILY = "vllm:num_requests_waiting"
_VLLM_PROM_KV_CACHE_FAMILY = "vllm:kv_cache_usage_perc"
_VLLM_PROM_GEN_TOKENS_FAMILY = "vllm:generation_tokens"
_VLLM_PROM_GEN_TOKENS_SAMPLE = "vllm:generation_tokens_total"
_VLLM_PROM_PREEMPTIONS_FAMILY = "vllm:num_preemptions"
_VLLM_PROM_PREEMPTIONS_SAMPLE = "vllm:num_preemptions_total"
_VLLM_PROM_FAMILIES = frozenset({
    _VLLM_PROM_RUNNING_FAMILY,
    _VLLM_PROM_WAITING_FAMILY,
    _VLLM_PROM_KV_CACHE_FAMILY,
    _VLLM_PROM_GEN_TOKENS_FAMILY,
    _VLLM_PROM_PREEMPTIONS_FAMILY,
})
_LOGGER = logging.getLogger(__name__)
_WARNED_MISSING_MULTIPROC_DIRS: set[str] = set()


def _default_prometheus_collect() -> Iterable[_PrometheusMetricFamilyLike]:
  """Collects metrics from the process (or multiprocess) Prometheus registry."""
  try:
    import prometheus_client  # pylint: disable=g-import-not-at-top
    from prometheus_client import multiprocess  # pylint: disable=g-import-not-at-top
  except ImportError:
    return ()
  multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
  if multiproc_dir:
    if not os.path.isdir(multiproc_dir):
      if multiproc_dir not in _WARNED_MISSING_MULTIPROC_DIRS:
        _WARNED_MISSING_MULTIPROC_DIRS.add(multiproc_dir)
        _LOGGER.warning(
            "PROMETHEUS_MULTIPROC_DIR=%r is not an existing directory; vLLM"
            " OTel metrics will stay Absent.",
            multiproc_dir,
        )
      return ()
    registry = prometheus_client.CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=multiproc_dir)
    return registry.collect()
  return prometheus_client.REGISTRY.collect()


def _aggregate_prometheus_samples(
    samples: Iterable[_PrometheusSampleLike],
    *,
    sample_name: str,
    agg: Literal["sum", "max"],
    max_value: float | None = None,
) -> float | None:
  """Aggregates finite non-negative samples matching `sample_name`, or None."""
  values: list[float] = []
  for sample in samples:
    if sample.name != sample_name:
      continue
    val = float(sample.value)
    if not math.isfinite(val) or val < 0.0:
      return None
    if max_value is not None and val > max_value:
      return None
    values.append(val)
  if not values:
    return None
  return sum(values) if agg == "sum" else max(values)


class VllmPrometheusStatsReader:
  """Reads vLLM V1 Prometheus metrics and preserves monotonic counters.

  vLLM V1 `StatLoggerManager` registers `PrometheusStatLogger` whenever
  `disable_log_stats=False`, populating `vllm:num_requests_running`,
  `vllm:num_requests_waiting` (including skipped waiting requests),
  `vllm:kv_cache_usage_perc`, `vllm:generation_tokens_total`, and
  `vllm:num_preemptions_total` across DP ranks. Reading those public Prometheus
  families avoids a shadow stats state machine in `tunix/generate/` while
  returning `None` (Absent) when vLLM is inactive, non-vLLM, or opted out via
  `disable_log_stats=True`.
  """

  def __init__(
      self,
      *,
      collect_fn: Callable[
          [], Iterable[_PrometheusMetricFamilyLike]
      ] = _default_prometheus_collect,
  ) -> None:
    self._collect_fn = collect_fn
    self._lock = threading.Lock()
    # Preserved across `unregister_vllm_metrics()` engine restarts so OTel
    # ObservableCounters stay monotonically non-decreasing.
    self._decode_tokens = _MonotonicOffset()
    self._preemptions = _MonotonicOffset()

  def __call__(self) -> VllmStatsSnapshot | None:
    with self._lock:
      by_name = {
          family.name: family.samples
          for family in self._collect_fn()
          if family.name in _VLLM_PROM_FAMILIES
      }
      if len(by_name) != len(_VLLM_PROM_FAMILIES):
        return None
      running = _aggregate_prometheus_samples(
          by_name[_VLLM_PROM_RUNNING_FAMILY],
          sample_name=_VLLM_PROM_RUNNING_FAMILY,
          agg="sum",
      )
      waiting = _aggregate_prometheus_samples(
          by_name[_VLLM_PROM_WAITING_FAMILY],
          sample_name=_VLLM_PROM_WAITING_FAMILY,
          agg="sum",
      )
      kv_ratio = _aggregate_prometheus_samples(
          by_name[_VLLM_PROM_KV_CACHE_FAMILY],
          sample_name=_VLLM_PROM_KV_CACHE_FAMILY,
          agg="max",
          max_value=1.0,
      )
      raw_tokens = _aggregate_prometheus_samples(
          by_name[_VLLM_PROM_GEN_TOKENS_FAMILY],
          sample_name=_VLLM_PROM_GEN_TOKENS_SAMPLE,
          agg="sum",
      )
      raw_preemptions = _aggregate_prometheus_samples(
          by_name[_VLLM_PROM_PREEMPTIONS_FAMILY],
          sample_name=_VLLM_PROM_PREEMPTIONS_SAMPLE,
          agg="sum",
      )
      if (
          running is None
          or waiting is None
          or kv_ratio is None
          or raw_tokens is None
          or raw_preemptions is None
      ):
        return None
      total_tokens = self._decode_tokens.update(int(raw_tokens))
      total_preemptions = self._preemptions.update(int(raw_preemptions))
    return VllmStatsSnapshot(
        requests_running=int(running),
        requests_waiting=int(waiting),
        kv_cache_usage_ratio=kv_ratio,
        decode_tokens_total=total_tokens,
        preemptions_total=total_preemptions,
    )


def _observe_rollout_workers(
    lock: threading.Lock,
    instances: weakref.WeakSet[RolloutWorkerOtelMetrics],
    emit_fn: Callable[
        [type[otel_api_types.Observation], RolloutWorkerOtelMetrics],
        Iterable[otel_api_types.Observation],
    ],
    options: otel_api_types.CallbackOptions,
) -> Iterable[otel_api_types.Observation]:
  """Iterates live `RolloutWorkerOtelMetrics` registered on a MeterProvider."""
  del options
  api = otel_api
  if api is None:  # Narrows module-global Optional for Pyrefly.
    return
  observation_cls = api.Observation
  with lock:
    live = list(instances)
  for inst in live:
    yield from emit_fn(observation_cls, inst)


def _emit_inflight_phases(
    observation_cls: type[otel_api_types.Observation],
    inst: RolloutWorkerOtelMetrics,
) -> Iterable[otel_api_types.Observation]:
  """Emits all canonical `requests_inflight` phases (including idle 0s)."""
  worker_id = inst._worker_id  # pylint: disable=protected-access
  counts = inst._inflight_fn()  # pylint: disable=protected-access
  for phase in otel_registry.ROLLOUT_INFLIGHT_PHASES:
    yield observation_cls(
        counts[phase],
        attributes={"worker_id": worker_id, "phase": phase},
    )


def _emit_vllm_requests(
    observation_cls: type[otel_api_types.Observation],
    inst: RolloutWorkerOtelMetrics,
) -> Iterable[otel_api_types.Observation]:
  """Emits running/waiting vLLM request counts when vLLM stats are active."""
  snap = inst._vllm_stats_fn()  # pylint: disable=protected-access
  if snap is None:
    return
  worker_id = inst._worker_id  # pylint: disable=protected-access
  counts = {
      "running": snap.requests_running,
      "waiting": snap.requests_waiting,
  }
  for state in otel_registry.VLLM_REQUEST_STATES:
    yield observation_cls(
        counts[state],
        attributes={"worker_id": worker_id, "state": state},
    )


def _emit_vllm_scalar(
    extract: Callable[[VllmStatsSnapshot], int | float],
    observation_cls: type[otel_api_types.Observation],
    inst: RolloutWorkerOtelMetrics,
) -> Iterable[otel_api_types.Observation]:
  """Emits one scalar `VllmStatsSnapshot` field when vLLM stats are active."""
  snap = inst._vllm_stats_fn()  # pylint: disable=protected-access
  if snap is not None:
    yield observation_cls(
        extract(snap),
        attributes={"worker_id": inst._worker_id},  # pylint: disable=protected-access
    )


class RolloutWorkerOtelMetrics:
  """Encapsulates OpenTelemetry instruments and recording for RolloutWorker."""

  # OpenTelemetry's SDK deduplicates observable instruments per MeterProvider by
  # returning the first instrument and silently dropping callbacks registered by
  # subsequent calls. While production pods run one worker per process,
  # multi-worker CPU harnesses share a single MeterProvider; keeping a weak
  # per-provider instance set lets one callback observe all live workers without
  # pinning providers or stopped workers in memory.
  _inflight_lock = threading.Lock()
  _inflight_by_provider: weakref.WeakKeyDictionary[
      Any, weakref.WeakSet[RolloutWorkerOtelMetrics]
  ] = weakref.WeakKeyDictionary()

  def __init__(
      self,
      worker_id: str,
      inflight_phase_counts_fn: Callable[
          [], Mapping[otel_registry.RolloutInflightPhase, int]
      ],
      meter_provider: otel_api_types.MeterProvider | None = None,
      vllm_stats_snapshot_fn: (
          Callable[[], VllmStatsSnapshot | None] | None
      ) = None,
  ):
    self._worker_id = worker_id
    self._inflight_fn = inflight_phase_counts_fn
    self._vllm_stats_fn = (
        vllm_stats_snapshot_fn
        if vllm_stats_snapshot_fn is not None
        else VllmPrometheusStatsReader()
    )
    self._sync_pause_start_s: float | None = None
    self._meter = WorkerMeter("tunix.worker", worker_id, meter_provider)
    # Per-trajectory recording short-circuits on this flag so a worker without
    # `opentelemetry` skips building attributes on the rollout hot path.
    self._enabled = self._meter.enabled
    self._traj_completed = self._meter.from_spec(
        otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC
    )
    self._turns_total = self._meter.from_spec(
        otel_registry.ROLLOUT_TURNS_TOTAL_SPEC
    )
    self._prompt_tokens = self._meter.from_spec(
        otel_registry.ROLLOUT_PROMPT_TOKENS_SPEC
    )
    self._completion_tokens = self._meter.from_spec(
        otel_registry.ROLLOUT_COMPLETION_TOKENS_SPEC
    )
    self._execution_sec = self._meter.from_spec(
        otel_registry.ROLLOUT_EXECUTION_SEC_SPEC
    )
    self._sampler_time_s = self._meter.from_spec(
        otel_registry.ROLLOUT_SAMPLER_TIME_SPEC
    )
    self._env_time_sec = self._meter.from_spec(
        otel_registry.ROLLOUT_ENV_TIME_SPEC
    )
    self._reward_time_sec = self._meter.from_spec(
        otel_registry.ROLLOUT_REWARD_TIME_SPEC
    )
    self._weight_sync_duration = self._meter.from_spec(
        otel_registry.ROLLOUT_WEIGHT_SYNC_SPEC
    )
    if self._meter.provider is not None and self._meter.meter is not None:
      self.register_inflight_gauge(
          self._meter.provider, self._meter.meter, self
      )

  @classmethod
  def register_inflight_gauge(
      cls,
      provider: otel_api_types.MeterProvider,
      meter: otel_api_types.Meter,
      instance: RolloutWorkerOtelMetrics,
  ) -> None:
    """Registers `instance` for rollout observable instruments on `provider`."""
    with cls._inflight_lock:
      instances = cls._inflight_by_provider.get(provider)
      if instances is not None:
        instances.add(instance)
        return
      instances = weakref.WeakSet([instance])
      cls._inflight_by_provider[provider] = instances

    creators = {
        "gauge": meter.create_observable_gauge,
        "counter": meter.create_observable_counter,
    }
    for spec, emit_fn in (
        (otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC, _emit_inflight_phases),
        (otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC, _emit_vllm_requests),
        (
            otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC,
            functools.partial(
                _emit_vllm_scalar, lambda s: s.kv_cache_usage_ratio
            ),
        ),
        (
            otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC,
            functools.partial(
                _emit_vllm_scalar, lambda s: s.decode_tokens_total
            ),
        ),
        (
            otel_registry.ROLLOUT_VLLM_PREEMPTIONS_TOTAL_SPEC,
            functools.partial(_emit_vllm_scalar, lambda s: s.preemptions_total),
        ),
    ):
      callback = functools.partial(
          _observe_rollout_workers, cls._inflight_lock, instances, emit_fn
      )
      creators[spec.kind](
          spec.name,
          callbacks=[callback],
          unit=spec.unit,
          description=spec.description,
      )

  def unregister_inflight(self) -> None:
    """Detaches this worker from rollout observable instruments on `stop()`."""
    if self._meter.provider is None:
      return
    with self._inflight_lock:
      instances = self._inflight_by_provider.get(self._meter.provider)
      if instances is not None:
        instances.discard(self)

  @staticmethod
  def resolve_task_name(metadata: Mapping[str, Any] | None) -> str:
    """Resolves semantic task_name from LineageContext."""
    lineage_ctx = lineage.extract_lineage(metadata)
    return lineage_ctx.task_name if lineage_ctx is not None else ""

  def record_trajectory_error(self, metadata: Mapping[str, Any] | None) -> None:
    """Records trajectory completion counter for a failed episode."""
    if not self._enabled:
      return
    self._traj_completed.add(
        1,
        task_name=self.resolve_task_name(metadata),
        status="ERROR",
        clipped="false",
        has_error="true",
    )

  def record_trajectory_item(self, item: datatypes.TrajectoryItem) -> None:
    """Records OpenTelemetry instruments from a completed TrajectoryItem."""
    if not self._enabled:
      return
    traj, resolved_status = validate_trajectory_dict(item.traj)
    metadata = item.metadata
    task_name = self.resolve_task_name(metadata)
    clipped_str = "true" if bool(metadata.get("clipped")) else "false"
    has_error_str = (
        "true" if resolved_status in _ERROR_STATUS_NAMES else "false"
    )

    self._traj_completed.add(
        1,
        task_name=task_name,
        status=resolved_status,
        clipped=clipped_str,
        has_error=has_error_str,
    )
    self.record_turns(traj, task_name=task_name)
    self.record_tokens(
        traj,
        task_name=task_name,
        status=resolved_status,
        clipped_str=clipped_str,
    )
    self.record_latencies(traj, task_name=task_name, status=resolved_status)

  def record_turns(self, traj: Mapping[str, Any], *, task_name: str) -> None:
    """Records assistant turn count counter from a trajectory."""
    if (turn_lens := traj.get("assistant_turn_lengths")) is not None:
      self._turns_total.add(len(turn_lens), task_name=task_name)

  def record_tokens(
      self,
      traj: Mapping[str, Any],
      *,
      task_name: str,
      status: str,
      clipped_str: str,
  ) -> None:
    """Records prompt and completion token histograms from a trajectory."""
    # Prefer `prompt_length` (matching
    # `payload_builder._extract_tokens_and_masks` and
    # `converter.compute_final_metrics`): `collector.py` stores placeholder
    # `prompt_tokens=[0]` with `prompt_length=0` when the sampler echoes no
    # prompt, while `TrajectoryCollectEngine._reset()` seeds `prompt_tokens=[]`
    # when tokenization never ran.
    prompt_len: int | None = None
    if (raw_prompt_len := traj.get("prompt_length")) is not None:
      prompt_len = int(raw_prompt_len)
    elif (raw_prompt_tokens := traj.get("prompt_tokens")) is not None and len(
        raw_prompt_tokens
    ) > 0:
      prompt_len = len(raw_prompt_tokens)
    if prompt_len is not None:
      self._prompt_tokens.record(prompt_len, task_name=task_name, status=status)

    if (turn_lens := traj.get("assistant_turn_lengths")) is not None:
      self._completion_tokens.record(
          int(sum(turn_lens)),
          task_name=task_name,
          status=status,
          clipped=clipped_str,
      )

  def _record_env_time(
      self,
      env_time: Mapping[str, Any],
      task_name: str,
  ) -> None:
    """Records `reset`, `step`, and non-zero `close` env latency points."""
    if not env_time:
      return
    self._env_time_sec.record(
        float(env_time["reset_latency"]), task_name=task_name, op="reset"
    )
    for step_val in env_time["step_latency"]:
      self._env_time_sec.record(float(step_val), task_name=task_name, op="step")
    # `TrajectoryCollectEngine._close()` seeds `close_latency=0.0` and leaves it
    # at `0.0` only when `env.close()` times out after 150s; every normal close
    # runs via `_run_with_timing` with `perf_counter` delta > 0.0.
    close_s = float(env_time["close_latency"])
    if close_s > 0.0:
      self._env_time_sec.record(close_s, task_name=task_name, op="close")

  def record_latencies(
      self,
      traj: Mapping[str, Any],
      *,
      task_name: str,
      status: str,
  ) -> None:
    """Records episode, sampler, environment, and reward latency histograms."""
    if (exec_s := traj.get("execution_time_s")) is not None:
      self._execution_sec.record(
          float(exec_s), task_name=task_name, status=status
      )
    if (sampler_s := traj.get("sampler_time_s")) is not None:
      self._sampler_time_s.record(float(sampler_s), task_name=task_name)
    if (env_time := _require_mapping(traj, "env_time")) is not None:
      self._record_env_time(env_time, task_name)
    # `TrajectoryCollectEngine._reset()` seeds `reward_latency=0.0` even when
    # `env.final_reward_fn is None` or `masked_out=True`; every executed
    # `final_reward_fn` (e.g. Harbor/SWE verification) runs via
    # `_run_with_timing` with `perf_counter` delta > 0.0.
    reward_time = _require_mapping(traj, "reward_time")
    if reward_time and (reward_s := float(reward_time["reward_latency"])) > 0.0:
      self._reward_time_sec.record(reward_s, task_name=task_name)

  def record_pre_weight_sync_start(self) -> float:
    """Marks the start of a weight-sync pause window and returns the timestamp."""
    t0 = perf_counter_s()
    if self._sync_pause_start_s is None:
      self._sync_pause_start_s = t0
    return t0

  def record_weight_sync_phase(self, phase: str, start_s: float) -> None:
    """Records duration of a weight-sync phase (`pre` or `h2d`)."""
    self._weight_sync_duration.record(
        float(perf_counter_s() - start_s), phase=phase
    )

  def record_post_weight_sync(self, start_s: float) -> None:
    """Records `post` and `total_paused` weight-sync durations."""
    end_s = perf_counter_s()
    self._weight_sync_duration.record(float(end_s - start_s), phase="post")
    if self._sync_pause_start_s is not None:
      self._weight_sync_duration.record(
          float(end_s - self._sync_pause_start_s), phase="total_paused"
      )
    self._sync_pause_start_s = None

  def record_abort_weight_sync(self) -> None:
    """Records `aborted_paused` weight-sync duration if a pause window was open."""
    end_s = perf_counter_s()
    if self._sync_pause_start_s is not None:
      self._weight_sync_duration.record(
          float(end_s - self._sync_pause_start_s), phase="aborted_paused"
      )
    self._sync_pause_start_s = None
