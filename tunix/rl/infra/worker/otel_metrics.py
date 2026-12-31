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

"""OpenTelemetry metrics helpers and role instruments for RL workers.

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
import math
import threading
import time
from typing import Any, Generic, Literal, TYPE_CHECKING, TypeVar

import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_metrics as common_otel_metrics
from tunix.rl.common import otel_registry
from tunix.rl.infra.worker import device_idle_tracker

if TYPE_CHECKING:
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  import prometheus_client  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from prometheus_client import samples as prom_samples  # pylint: disable=g-bad-import-order,g-import-not-at-top

try:
  from opentelemetry import metrics as otel_api  # pylint: disable=g-import-not-at-top
except ImportError:
  otel_api = None

# Clock seam for deterministic unit tests without patching global `time` hooks.
perf_counter_s: Callable[[], float] = time.perf_counter


def _noop_set_wait(
    wait_until_done: Callable[[], object],
    /,
    *,
    on_start: Callable[[float], None] | None = None,
    on_done: Callable[[device_idle_tracker.DeviceWindow], None] | None = None,
) -> None:
  """No-op readiness setter for RPCs that leave device idle state untouched."""
  del wait_until_done, on_start, on_done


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
    `(valid_tokens, padded_tokens)` when both
    `datatypes.VALID_TOKENS_METADATA_KEY` and
    `datatypes.CAPACITY_TOKENS_METADATA_KEY` are present on
    `RLTrainerPayload.metadata`, or `None` when the payload is not an
    `RLTrainerPayload` or carries neither key.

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
  raw_valid = payload.metadata.get(datatypes.VALID_TOKENS_METADATA_KEY)
  raw_capacity = payload.metadata.get(datatypes.CAPACITY_TOKENS_METADATA_KEY)
  if raw_valid is None and raw_capacity is None:
    return None
  if raw_valid is None or raw_capacity is None:
    raise ValueError(
        "payload.metadata must set both"
        f" {datatypes.VALID_TOKENS_METADATA_KEY!r} and"
        f" {datatypes.CAPACITY_TOKENS_METADATA_KEY!r} together, got"
        f" valid_tokens={raw_valid!r}, capacity_tokens={raw_capacity!r}."
    )
  if (
      isinstance(raw_valid, bool)
      or isinstance(raw_capacity, bool)
      or not isinstance(raw_valid, (int, np.integer))
      or not isinstance(raw_capacity, (int, np.integer))
  ):
    raise TypeError(
        f"{datatypes.VALID_TOKENS_METADATA_KEY!r} and"
        f" {datatypes.CAPACITY_TOKENS_METADATA_KEY!r} in payload.metadata must"
        f" be integers, got valid_tokens={raw_valid!r},"
        f" capacity_tokens={raw_capacity!r}."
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


_IDLE_WARMUP_PHASE, _IDLE_STEADY_PHASE = otel_registry.TRAINER_IDLE_PHASES


class TrainerWorkerOtelMetrics:
  """Encapsulates OpenTelemetry instruments and recording for TrainerWorker.

  Note on async JAX dispatch: `fwd_bwd` records host-side dispatch duration so
  microbatch pipelining is not blocked by host synchronization, while the
  `DeviceIdleTracker` observer thread asynchronously records per-microbatch
  `DeviceWindow` duration under `phase="fwd_bwd_device"` (measured from
  `max(RPC entry, previous device completion)` to readiness, so it also covers
  host dispatch, tracing/compile, and H2D work when the device was idle at RPC
  entry). `update` (`phase="optimizer_step"`, which includes
  `trainer.get_metrics()`), `prepare_weight_sync` (`direction="send"`), and
  `per_token_logps` synchronize the device on the host. Monotonic device idle
  time between computations is tracked via `DeviceIdleTracker` and exported
  live as `tunix.trainer.idle_current_sec` and `tunix.trainer.idle_total_sec`
  split by `phase` (`"warmup"` before the first completed `update()` after cold
  start or checkpoint restore, `"steady"` thereafter).
  """

  _idle_registry: common_otel_metrics.ProviderObservableRegistry[
      TrainerWorkerOtelMetrics
  ] = common_otel_metrics.ProviderObservableRegistry()

  def __init__(
      self,
      worker_id: str,
      meter_provider: otel_api_types.MeterProvider | None = None,
      idle_clock: Callable[[], float] = time.monotonic,
  ):
    self._worker_id = worker_id
    self._idle_tracker = device_idle_tracker.DeviceIdleTracker(
        clock=idle_clock, armed=False, initial_phase=_IDLE_WARMUP_PHASE
    )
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
    self._idle_registry.register_specs(
        self._meter.provider,
        self._meter.meter,
        self,
        (
            (
                otel_registry.TRAINER_IDLE_CURRENT_SPEC,
                TrainerWorkerOtelMetrics._emit_idle_current,
            ),
            (
                otel_registry.TRAINER_IDLE_TOTAL_SPEC,
                TrainerWorkerOtelMetrics._emit_idle_total,
            ),
        ),
    )

  def _emit_idle_current(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits live trainer idle duration for the active phase once armed."""
    snap = self._idle_tracker.idle_snapshot()
    if not snap.armed:
      return
    # Emit only the active phase so `warmup` stops cleanly once the first
    # `update()` transitions the worker to `steady`, avoiding overlapping
    # zero/frozen `warmup` lines alongside `steady` for the rest of the run.
    yield observation_cls(
        snap.current_sec,
        attributes={"worker_id": self._worker_id, "phase": snap.phase},
    )

  def _emit_idle_total(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits monotonic cumulative trainer idle seconds for the active phase."""
    snap = self._idle_tracker.idle_snapshot()
    if not snap.armed:
      return
    yield observation_cls(
        snap.total_sec,
        attributes={"worker_id": self._worker_id, "phase": snap.phase},
    )

  def complete_step_and_flush_waits(self) -> tuple[float, ...]:
    """Flushes microbatch idle waits and switches idle phase to steady."""
    return self._idle_tracker.flush(next_phase=_IDLE_STEADY_PHASE)

  def reset_idle(self, *, enter_warmup: bool = False) -> None:
    """Banks open idle, arms the tracker, and clears step waits.

    Args:
      enter_warmup: When True and the tracker is not already in `warmup` (e.g.,
        a restarted orchestrator restoring a checkpoint on a live trainer),
        switches back to `warmup` while keeping per-phase totals monotonic.
    """
    self._idle_tracker.reset(
        next_phase=_IDLE_WARMUP_PHASE if enter_warmup else None
    )

  @property
  def idle_tracker(self) -> device_idle_tracker.DeviceIdleTracker:
    """Returns the shared `DeviceIdleTracker` owned by this worker."""
    return self._idle_tracker

  def close(self, *, wait: bool) -> None:
    """Unregisters observables and stops the idle tracker observer thread."""
    self._idle_registry.discard(self._meter.provider, self)
    self._idle_tracker.close(wait=wait)

  def _wrap_device_wait_setter(
      self,
      set_wait: device_idle_tracker.WaitSetter,
      device_phase: str,
  ) -> device_idle_tracker.WaitSetter:
    """Wraps `set_wait` to record async device duration on `step.duration`."""

    def _record_device_wait(
        wait_until_done: Callable[[], object],
        /,
        *,
        on_start: Callable[[float], None] | None = None,
        on_done: (
            Callable[[device_idle_tracker.DeviceWindow], None] | None
        ) = None,
    ) -> None:
      def _chained_on_done(window: device_idle_tracker.DeviceWindow) -> None:
        try:
          if window.ok and window.device_tracked:
            self._step_duration.record(
                float(window.duration_s), phase=device_phase
            )
        finally:
          if on_done is not None:
            on_done(window)

      set_wait(wait_until_done, on_start=on_start, on_done=_chained_on_done)

    return _record_device_wait

  @contextlib.contextmanager
  def track_rpc(
      self,
      *,
      phase: str | None = None,
      weight_sync_direction: str | None = None,
      token_counts: tuple[int, int] | None = None,
      refresh_free_time: bool = True,
  ) -> Iterator[device_idle_tracker.WaitSetter]:
    """Times an RPC, records metrics on success, and tracks device busyness.

    Args:
      phase: `step.duration` phase to record the RPC under, if any.
      weight_sync_direction: `weight_sync.duration` direction to record the RPC
        under, if any.
      token_counts: `(valid, padded)` tokens to add to `tokens.processed`.
      refresh_free_time: Whether this RPC occupies the trainer device. False for
        RPCs that can run while the trainer is idle (such as
        `release_weight_sync`) so open idle time continues uninterrupted.

    Yields:
      A setter `set_wait_until_done(fn)` for async device readiness handoff
      (used by `fwd_bwd` when returning a `DeviceReadinessToken`).
    """
    scope = (
        self._idle_tracker.busy_scope()
        if refresh_free_time
        else contextlib.nullcontext(_noop_set_wait)
    )
    timed = phase is not None or weight_sync_direction is not None
    t0 = perf_counter_s() if timed else 0.0
    with scope as set_wait:
      if phase == "fwd_bwd" and refresh_free_time:
        yield self._wrap_device_wait_setter(set_wait, f"{phase}_device")
      else:
        yield set_wait
      elapsed_s = (perf_counter_s() - t0) if timed else 0.0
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


_LabelT = TypeVar("_LabelT", bound=str)
_NumT = TypeVar("_NumT", int, float)

_VLLM_PROM_RUNNING_SAMPLE = "vllm:num_requests_running"
_VLLM_PROM_WAITING_SAMPLE = "vllm:num_requests_waiting"
_VLLM_PROM_KV_CACHE_SAMPLE = "vllm:kv_cache_usage_perc"
_VLLM_PROM_GEN_TOKENS_SAMPLE = "vllm:generation_tokens_total"
_VLLM_PROM_PREEMPTIONS_SAMPLE = "vllm:num_preemptions_total"
_VLLM_PROM_PROMPT_BY_SOURCE_SAMPLE = "vllm:prompt_tokens_by_source_total"
_VLLM_PROM_PROMPT_CACHED_SAMPLE = "vllm:prompt_tokens_cached_total"
_VLLM_PROM_FLOPS_PER_GPU_SAMPLE = "vllm:estimated_flops_per_gpu_total"
_VLLM_PROM_READ_BYTES_PER_GPU_SAMPLE = "vllm:estimated_read_bytes_per_gpu_total"
_VLLM_PROM_WRITE_BYTES_PER_GPU_SAMPLE = (
    "vllm:estimated_write_bytes_per_gpu_total"
)
_VLLM_PROM_TTFT_SUM_SAMPLE = "vllm:time_to_first_token_seconds_sum"
_VLLM_PROM_TTFT_COUNT_SAMPLE = "vllm:time_to_first_token_seconds_count"
_VLLM_PROM_ITL_SUM_SAMPLE = "vllm:inter_token_latency_seconds_sum"
_VLLM_PROM_ITL_COUNT_SAMPLE = "vllm:inter_token_latency_seconds_count"


class _MonotonicOffset(Generic[_NumT]):
  """Keeps a Prometheus counter monotonically non-decreasing across restarts."""

  def __init__(self, zero: _NumT) -> None:
    self._offset: _NumT = zero
    self._last_raw: _NumT = zero

  def update(self, raw: _NumT) -> _NumT:
    if raw < self._last_raw:
      self._offset = self._offset + self._last_raw
    self._last_raw = raw
    return self._offset + raw


class _HistogramTotals:
  """Keeps paired histogram `(sum, count)` monotonic across restarts.

  Uses `raw_count < _last_count` as the sole restart signal and tracks a
  high-water mark for `sum` otherwise, so a backward wall-clock step on TTFT
  (which can decrement `vllm:time_to_first_token_seconds_sum` while
  incrementing `_count`) never triggers a spurious restart jump.
  """

  def __init__(self) -> None:
    self._sum_offset = 0.0
    self._sum_hwm = 0.0
    self._count_offset = 0
    self._last_count = 0

  def update(self, raw_sum: float, raw_count: int) -> tuple[float, int]:
    if raw_count < self._last_count:
      self._sum_offset += self._sum_hwm
      self._count_offset += self._last_count
      self._sum_hwm = raw_sum
    else:
      self._sum_hwm = max(self._sum_hwm, raw_sum)
    self._last_count = raw_count
    return self._sum_offset + self._sum_hwm, self._count_offset + raw_count


def _default_prometheus_registry() -> (
    prometheus_client.CollectorRegistry | None
):
  """Returns the process-global `prometheus_client.REGISTRY`, or None."""
  try:
    import prometheus_client as prom_client  # pylint: disable=g-import-not-at-top
  except ImportError:
    return None
  return prom_client.REGISTRY


def _aggregate_prometheus_samples(
    samples: Iterable[prom_samples.Sample],
    *,
    sample_name: str,
    agg: Literal["sum", "max", "mean"],
    max_value: float | None = None,
    label_match: tuple[str, str] | None = None,
) -> float | None:
  """Aggregates finite non-negative samples matching `sample_name`, or None."""
  values: list[float] = []
  for sample in samples:
    if sample.name != sample_name:
      continue
    if (
        label_match is not None
        and sample.labels.get(label_match[0]) != label_match[1]
    ):
      continue
    val = float(sample.value)
    if not math.isfinite(val) or val < 0.0:
      return None
    if max_value is not None and val > max_value:
      return None
    values.append(val)
  if not values:
    return None
  if agg == "sum":
    return sum(values)
  if agg == "mean":
    return sum(values) / len(values)
  return max(values)


class VllmPrometheusStatsReader:
  """Reads individual vLLM V1 Prometheus metrics via `restricted_registry`.

  Each `read_*` method scrapes only its own 1-2 Prometheus sample names, keeps
  monotonic counter offsets across `unregister_vllm_metrics()` engine restarts,
  and degrades independently to `None` (Absent) when `prometheus_client` or
  that specific vLLM metric family is unavailable or invalid.

  When `registry` is omitted, this reader scrapes the process-global
  `prometheus_client.REGISTRY`, assuming one vLLM `LLM` instance (any number of
  DP engines) per rollout worker process. In-process multi-worker harnesses
  should give all but one worker a reader on an empty `CollectorRegistry`;
  otherwise each worker re-reports the same global series.
  """

  def __init__(
      self,
      *,
      registry: prometheus_client.CollectorRegistry | None = None,
  ) -> None:
    self._registry = registry
    self._counter_lock = threading.Lock()
    self._decode_tokens: _MonotonicOffset[int] = _MonotonicOffset(0)
    self._preemptions: _MonotonicOffset[int] = _MonotonicOffset(0)
    self._prefill_computed: _MonotonicOffset[int] = _MonotonicOffset(0)
    self._prefill_cached: _MonotonicOffset[int] = _MonotonicOffset(0)
    # Float offsets prevent OTLP int64 overflow (>9.22e18 FLOPs in ~12h on TPU).
    self._flops_per_chip: _MonotonicOffset[float] = _MonotonicOffset(0.0)
    self._read_bytes_per_chip: _MonotonicOffset[float] = _MonotonicOffset(0.0)
    self._write_bytes_per_chip: _MonotonicOffset[float] = _MonotonicOffset(0.0)
    self._ttft = _HistogramTotals()
    self._itl = _HistogramTotals()

  def _collect_samples(
      self, sample_names: tuple[str, ...]
  ) -> tuple[prom_samples.Sample, ...]:
    """Collects only samples matching `sample_names` via restricted lookup."""
    registry = self._registry
    if registry is None:
      registry = _default_prometheus_registry()
      if registry is None:
        return ()
    samples: list[prom_samples.Sample] = []
    for family in registry.restricted_registry(sample_names).collect():
      samples.extend(family.samples)
    return tuple(samples)

  def _read_monotonic_counter(
      self,
      offset: _MonotonicOffset[int],
      sample_name: str,
  ) -> int | None:
    """Reads one counter sample under `_counter_lock` preserving monotonicity."""
    with self._counter_lock:
      samples = self._collect_samples((sample_name,))
      raw = _aggregate_prometheus_samples(
          samples, sample_name=sample_name, agg="sum"
      )
      if raw is None:
        return None
      return offset.update(int(raw))

  def _read_histogram_totals(
      self,
      totals: _HistogramTotals,
      sum_sample_name: str,
      count_sample_name: str,
  ) -> tuple[float, int] | None:
    """Reads paired histogram `(sum, count)` under `_counter_lock`, or None."""
    with self._counter_lock:
      samples = self._collect_samples((sum_sample_name, count_sample_name))
      raw_sum = _aggregate_prometheus_samples(
          samples, sample_name=sum_sample_name, agg="sum"
      )
      raw_count = _aggregate_prometheus_samples(
          samples, sample_name=count_sample_name, agg="sum"
      )
      if raw_sum is None or raw_count is None:
        return None
      return totals.update(raw_sum, int(raw_count))

  def read_requests(
      self,
  ) -> dict[otel_registry.VllmRequestState, int] | None:
    """Returns DP-summed running and waiting vLLM request counts, or None."""
    samples = self._collect_samples(
        (_VLLM_PROM_RUNNING_SAMPLE, _VLLM_PROM_WAITING_SAMPLE)
    )
    running = _aggregate_prometheus_samples(
        samples, sample_name=_VLLM_PROM_RUNNING_SAMPLE, agg="sum"
    )
    waiting = _aggregate_prometheus_samples(
        samples, sample_name=_VLLM_PROM_WAITING_SAMPLE, agg="sum"
    )
    if running is None or waiting is None:
      return None
    return {"running": int(running), "waiting": int(waiting)}

  def read_kv_cache_usage_ratio(self) -> float | None:
    """Returns max KV cache usage ratio in `[0.0, 1.0]` across DP ranks."""
    samples = self._collect_samples((_VLLM_PROM_KV_CACHE_SAMPLE,))
    return _aggregate_prometheus_samples(
        samples,
        sample_name=_VLLM_PROM_KV_CACHE_SAMPLE,
        agg="max",
        max_value=1.0,
    )

  def read_decode_tokens_total(self) -> int | None:
    """Returns monotonic DP-summed cumulative decode tokens, or None."""
    return self._read_monotonic_counter(
        self._decode_tokens, _VLLM_PROM_GEN_TOKENS_SAMPLE
    )

  def read_preemptions_total(self) -> int | None:
    """Returns monotonic DP-summed cumulative KV-cache preemptions, or None."""
    return self._read_monotonic_counter(
        self._preemptions, _VLLM_PROM_PREEMPTIONS_SAMPLE
    )

  def read_ttft_totals(self) -> tuple[float, int] | None:
    """Returns monotonic DP-summed TTFT `(sum_sec, count)`, or None."""
    return self._read_histogram_totals(
        self._ttft, _VLLM_PROM_TTFT_SUM_SAMPLE, _VLLM_PROM_TTFT_COUNT_SAMPLE
    )

  def read_itl_totals(self) -> tuple[float, int] | None:
    """Returns monotonic DP-summed ITL `(sum_sec, count)`, or None."""
    return self._read_histogram_totals(
        self._itl, _VLLM_PROM_ITL_SUM_SAMPLE, _VLLM_PROM_ITL_COUNT_SAMPLE
    )

  def read_prefill_tokens(
      self,
  ) -> dict[otel_registry.VllmPrefillTokenSource, int] | None:
    """Returns monotonic DP-summed computed and cached prefill tokens, or None."""
    # Read `prompt_tokens_by_source{source="local_compute"}` and
    # `prompt_tokens_cached` independently rather than subtracting
    # `prompt_tokens - prompt_tokens_cached`: concurrent OTel scrapes between
    # the two Prometheus `.inc()` calls could otherwise observe a transient
    # drop in the difference and falsely trigger `_MonotonicOffset`.
    with self._counter_lock:
      samples = self._collect_samples((
          _VLLM_PROM_PROMPT_BY_SOURCE_SAMPLE,
          _VLLM_PROM_PROMPT_CACHED_SAMPLE,
      ))
      raw_computed = _aggregate_prometheus_samples(
          samples,
          sample_name=_VLLM_PROM_PROMPT_BY_SOURCE_SAMPLE,
          agg="sum",
          label_match=("source", "local_compute"),
      )
      raw_cached = _aggregate_prometheus_samples(
          samples,
          sample_name=_VLLM_PROM_PROMPT_CACHED_SAMPLE,
          agg="sum",
      )
      if raw_computed is None or raw_cached is None:
        return None
      return {
          "computed": self._prefill_computed.update(int(raw_computed)),
          "cached": self._prefill_cached.update(int(raw_cached)),
      }

  def read_flops_per_chip_total(self) -> float | None:
    """Returns monotonic engine-averaged cumulative FLOPs per chip, or None."""
    # vLLM `PerfMetricsProm` unconditionally registers `0.0` counters even when
    # `enable_mfu_metrics=False`; stay Absent until at least one non-zero step
    # is observed so disabled runs do not emit misleading flat 0.0 series.
    with self._counter_lock:
      samples = self._collect_samples((_VLLM_PROM_FLOPS_PER_GPU_SAMPLE,))
      raw = _aggregate_prometheus_samples(
          samples, sample_name=_VLLM_PROM_FLOPS_PER_GPU_SAMPLE, agg="mean"
      )
      if raw is None:
        return None
      total = self._flops_per_chip.update(raw)
      return total if total > 0.0 else None

  def read_memory_bytes_per_chip(
      self,
  ) -> dict[otel_registry.VllmMemoryDirection, float] | None:
    """Returns monotonic engine-averaged HBM read/write bytes/chip, or None."""
    # Same Absent-until-non-zero gate as FLOPs; either non-zero direction
    # activates both so read and write series stay paired.
    with self._counter_lock:
      samples = self._collect_samples((
          _VLLM_PROM_READ_BYTES_PER_GPU_SAMPLE,
          _VLLM_PROM_WRITE_BYTES_PER_GPU_SAMPLE,
      ))
      raw_read = _aggregate_prometheus_samples(
          samples, sample_name=_VLLM_PROM_READ_BYTES_PER_GPU_SAMPLE, agg="mean"
      )
      raw_write = _aggregate_prometheus_samples(
          samples, sample_name=_VLLM_PROM_WRITE_BYTES_PER_GPU_SAMPLE, agg="mean"
      )
      if raw_read is None or raw_write is None:
        return None
      read = self._read_bytes_per_chip.update(raw_read)
      write = self._write_bytes_per_chip.update(raw_write)
      if read == 0.0 and write == 0.0:
        return None
      return {"read": read, "write": write}


class RolloutWorkerOtelMetrics:
  """Encapsulates OpenTelemetry instruments and recording for RolloutWorker."""

  _inflight_registry: common_otel_metrics.ProviderObservableRegistry[
      RolloutWorkerOtelMetrics
  ] = common_otel_metrics.ProviderObservableRegistry()

  def __init__(
      self,
      worker_id: str,
      inflight_phase_counts_fn: Callable[
          [], Mapping[otel_registry.RolloutInflightPhase, int]
      ],
      meter_provider: otel_api_types.MeterProvider | None = None,
      vllm_stats_reader: VllmPrometheusStatsReader | None = None,
  ):
    """Initializes rollout worker OTel instruments.

    Args:
      worker_id: Worker identifier stamped on every data point.
      inflight_phase_counts_fn: Callback returning current in-flight counts by
        canonical phase.
      meter_provider: Optional `MeterProvider` override; defaults to the global
        `MeterProvider` when None.
      vllm_stats_reader: Optional `VllmPrometheusStatsReader` override. When
        None, defaults to `VllmPrometheusStatsReader()` scraping the
        process-global `prometheus_client.REGISTRY` (assumes one vLLM `LLM`
        instance with any number of DP engines per process; in-process
        multi-worker harnesses should give all but one worker a reader on an
        empty `CollectorRegistry` so workers do not re-report the same global
        series).
    """
    self._worker_id = worker_id
    self._inflight_fn = inflight_phase_counts_fn
    self._vllm_stats_reader = (
        vllm_stats_reader
        if vllm_stats_reader is not None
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
    self._inflight_registry.register_specs(
        self._meter.provider,
        self._meter.meter,
        self,
        (
            (
                otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC,
                RolloutWorkerOtelMetrics._emit_inflight_phases,
            ),
            (
                otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_requests,
            ),
            (
                otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_kv_cache_usage,
            ),
            (
                otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_decode_tokens,
            ),
            (
                otel_registry.ROLLOUT_PREFILL_TOKENS_TOTAL_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_prefill_tokens,
            ),
            (
                otel_registry.ROLLOUT_VLLM_PREEMPTIONS_TOTAL_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_preemptions,
            ),
            (
                otel_registry.ROLLOUT_VLLM_FLOPS_PER_CHIP_TOTAL_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_flops_per_chip,
            ),
            (
                otel_registry.ROLLOUT_VLLM_MEMORY_BYTES_PER_CHIP_TOTAL_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_memory_bytes_per_chip,
            ),
            (
                otel_registry.ROLLOUT_VLLM_TTFT_SUM_SEC_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_ttft_sum_sec,
            ),
            (
                otel_registry.ROLLOUT_VLLM_TTFT_COUNT_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_ttft_count,
            ),
            (
                otel_registry.ROLLOUT_VLLM_ITL_SUM_SEC_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_itl_sum_sec,
            ),
            (
                otel_registry.ROLLOUT_VLLM_ITL_COUNT_SPEC,
                RolloutWorkerOtelMetrics._emit_vllm_itl_count,
            ),
        ),
    )

  def _emit_labeled(
      self,
      observation_cls: type[otel_api_types.Observation],
      label_key: str,
      labels: tuple[_LabelT, ...],
      counts: Mapping[_LabelT, int | float] | None,
  ) -> Iterable[otel_api_types.Observation]:
    """Emits one series per canonical label when `counts` is available."""
    if counts is None:
      return
    for label in labels:
      yield observation_cls(
          counts[label],
          attributes={"worker_id": self._worker_id, label_key: label},
      )

  def _emit_scalar(
      self,
      observation_cls: type[otel_api_types.Observation],
      value: int | float | None,
  ) -> Iterable[otel_api_types.Observation]:
    """Emits one scalar observation when `value` is available."""
    if value is not None:
      yield observation_cls(value, attributes={"worker_id": self._worker_id})

  def _emit_inflight_phases(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits all canonical `requests_inflight` phases (including idle 0s)."""
    return self._emit_labeled(
        observation_cls,
        "phase",
        otel_registry.ROLLOUT_INFLIGHT_PHASES,
        self._inflight_fn(),
    )

  def _emit_vllm_requests(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits running/waiting vLLM request counts when vLLM stats are active."""
    return self._emit_labeled(
        observation_cls,
        "state",
        otel_registry.VLLM_REQUEST_STATES,
        self._vllm_stats_reader.read_requests(),
    )

  def _emit_vllm_kv_cache_usage(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits vLLM KV cache usage ratio when vLLM stats are active."""
    return self._emit_scalar(
        observation_cls, self._vllm_stats_reader.read_kv_cache_usage_ratio()
    )

  def _emit_vllm_decode_tokens(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative vLLM decode tokens when vLLM stats are active."""
    return self._emit_scalar(
        observation_cls, self._vllm_stats_reader.read_decode_tokens_total()
    )

  def _emit_vllm_prefill_tokens(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits computed/cached vLLM prefill tokens when prompt stats are active."""
    return self._emit_labeled(
        observation_cls,
        "source",
        otel_registry.VLLM_PREFILL_TOKEN_SOURCES,
        self._vllm_stats_reader.read_prefill_tokens(),
    )

  def _emit_vllm_preemptions(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative vLLM preemptions when vLLM stats are active."""
    return self._emit_scalar(
        observation_cls, self._vllm_stats_reader.read_preemptions_total()
    )

  def _emit_vllm_flops_per_chip(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative per-chip vLLM FLOPs when perf stats are active."""
    return self._emit_scalar(
        observation_cls, self._vllm_stats_reader.read_flops_per_chip_total()
    )

  def _emit_vllm_memory_bytes_per_chip(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative per-chip vLLM HBM read/write bytes when active."""
    return self._emit_labeled(
        observation_cls,
        "direction",
        otel_registry.VLLM_MEMORY_DIRECTIONS,
        self._vllm_stats_reader.read_memory_bytes_per_chip(),
    )

  def _emit_vllm_ttft_sum_sec(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative vLLM TTFT latency seconds when vLLM stats are active."""
    totals = self._vllm_stats_reader.read_ttft_totals()
    return self._emit_scalar(
        observation_cls, None if totals is None else totals[0]
    )

  def _emit_vllm_ttft_count(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative vLLM TTFT observation count when stats are active."""
    totals = self._vllm_stats_reader.read_ttft_totals()
    return self._emit_scalar(
        observation_cls, None if totals is None else totals[1]
    )

  def _emit_vllm_itl_sum_sec(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative vLLM inter-token latency seconds when active."""
    totals = self._vllm_stats_reader.read_itl_totals()
    return self._emit_scalar(
        observation_cls, None if totals is None else totals[0]
    )

  def _emit_vllm_itl_count(
      self, observation_cls: type[otel_api_types.Observation]
  ) -> Iterable[otel_api_types.Observation]:
    """Emits cumulative vLLM inter-token latency count when active."""
    totals = self._vllm_stats_reader.read_itl_totals()
    return self._emit_scalar(
        observation_cls, None if totals is None else totals[1]
    )

  def unregister_inflight(self) -> None:
    """Detaches this worker from rollout observable instruments on `stop()`."""
    self._inflight_registry.discard(self._meter.provider, self)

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
    # `converter.compute_final_metrics`): `episode_runner.py` stores placeholder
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
