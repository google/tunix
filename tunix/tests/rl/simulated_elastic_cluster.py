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

"""CPU simulated failure and elasticity test harness for Tunix distributed RL.

Wraps `FakeClusterHarness` with:
  - Per-instance `(worker_id, instance_id)` OpenTelemetry `MeterProvider` and
    `InMemoryMetricReader` isolation (plus dedicated orchestrator and trainer
    readers) so counter resets, post-stop unregistration, and stale-series
    windows match separate Kubernetes pods.
  - Real per-worker `prometheus_client.CollectorRegistry` backing
    `VllmPrometheusStatsReader` so tests exercise monotonic counter offsets
    across engine restarts and invalid/NaN KV filtering.
  - `ControlledMockEnvironment` with synchronous gates (`reset_gate`,
    `step_gate`, `close_gate`) and a trajectory-keyed `ExternalSandboxLedger`
    supporting hard-kill tombstones.
  - Explicit `scale_out` and `scale_in(mode="sigterm"|"hard_kill")` lifecycle
    actions, fail-loud metric assertions, and global invariant verification.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
import contextlib
import dataclasses
import math
import threading
import time
from typing import Any, Literal
import uuid

from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_metrics_export
import prometheus_client
from tunix.rl import rl_program
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.common import registry as tunix_registry
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import otel_metrics as worker_otel_metrics
from tunix.rl.infra.worker import rollout_worker as rollout_worker_lib
from tunix.rl.infra.worker import task_session
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fault_injection
from tunix.tests.rl import otel_testing
from tunix.tests.rl import test_utils


WorkerInstanceKey = tuple[str, str]
ScaleInMode = Literal["sigterm", "hard_kill"]
_MetricPoint = tuple[float, int | None, dict[str, Any]]


@dataclasses.dataclass(frozen=True)
class SandboxLease:
  """One external sandbox lease acquired by a rollout episode."""

  token: int
  worker_id: str
  instance_id: str
  sandbox_key: str


class ExternalSandboxLedger:
  """Trajectory-keyed external sandbox lease ledger with hard-kill tombstones.

  Each environment `reset()` acquires a fresh monotonic `lease_token` for its
  `sandbox_key`. On graceful shutdown (`sigterm`), `env.close()` releases only
  its own `lease_token` and never revokes a newer retry lease for the same
  `sandbox_key`. On `hard_kill`, the worker instance is tombstoned *before* its
  in-process server stops so any `finally: env.close()` that still executes
  records a leaked sandbox and releases nothing.
  """

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._next_token = 1
    self._leases_by_token: dict[int, SandboxLease] = {}
    self._active_by_key: dict[str, SandboxLease] = {}
    self._closed_tokens: set[int] = set()
    self._leaked_tokens: set[int] = set()
    self._tombstoned_instances: set[WorkerInstanceKey] = set()

  def acquire(
      self, *, worker_id: str, instance_id: str, sandbox_key: str
  ) -> int:
    """Acquires a fresh lease token for `sandbox_key`.

    Args:
      worker_id: Logical worker identifier.
      instance_id: Unique worker process instance identifier.
      sandbox_key: Logical trajectory sandbox key.

    Returns:
      Monotonic integer lease token owned by `(worker_id, instance_id)`.

    Raises:
      RuntimeError: If `(worker_id, instance_id)` was already tombstoned.
    """
    with self._lock:
      if (worker_id, instance_id) in self._tombstoned_instances:
        raise RuntimeError(
            f"Tombstoned worker instance {(worker_id, instance_id)!r} cannot"
            f" acquire sandbox {sandbox_key!r}."
        )
      token = self._next_token
      self._next_token += 1
      lease = SandboxLease(
          token=token,
          worker_id=worker_id,
          instance_id=instance_id,
          sandbox_key=sandbox_key,
      )
      self._leases_by_token[token] = lease
      self._active_by_key[sandbox_key] = lease
      return token

  def tombstone_instance(self, worker_id: str, instance_id: str) -> None:
    """Marks `(worker_id, instance_id)` dead so in-process cleanup leaks."""
    key = (worker_id, instance_id)
    with self._lock:
      self._tombstoned_instances.add(key)
      for token, lease in self._leases_by_token.items():
        if (
            lease.worker_id == worker_id
            and lease.instance_id == instance_id
            and token not in self._closed_tokens
        ):
          self._leaked_tokens.add(token)

  def release(self, token: int) -> bool:
    """Releases `token` unless its owning worker instance is tombstoned.

    Args:
      token: Lease token returned by `acquire()`.

    Returns:
      True when released cleanly, False when recorded as a hard-kill leak.
    """
    with self._lock:
      lease = self._leases_by_token[token]
      if (lease.worker_id, lease.instance_id) in self._tombstoned_instances:
        self._leaked_tokens.add(token)
        return False
      self._closed_tokens.add(token)
      current = self._active_by_key.get(lease.sandbox_key)
      if current is not None and current.token == token:
        del self._active_by_key[lease.sandbox_key]
      return True

  def active_lease(self, sandbox_key: str) -> SandboxLease | None:
    """Returns the currently active lease for `sandbox_key`, if any."""
    with self._lock:
      return self._active_by_key.get(sandbox_key)

  def open_leases_for(
      self, worker_id: str, instance_id: str
  ) -> list[SandboxLease]:
    """Returns all leases acquired by `(worker_id, instance_id)` not closed."""
    with self._lock:
      return [
          lease
          for token, lease in self._leases_by_token.items()
          if lease.worker_id == worker_id
          and lease.instance_id == instance_id
          and token not in self._closed_tokens
      ]

  def leaked_leases(self) -> list[SandboxLease]:
    """Returns all leases leaked by tombstoned (`hard_kill`) worker instances."""
    with self._lock:
      return [
          self._leases_by_token[token] for token in sorted(self._leaked_tokens)
      ]

  def closed_count_for(self, worker_id: str, instance_id: str) -> int:
    """Returns how many leases `(worker_id, instance_id)` closed cleanly."""
    with self._lock:
      return sum(
          1
          for token in self._closed_tokens
          if self._leases_by_token[token].worker_id == worker_id
          and self._leases_by_token[token].instance_id == instance_id
      )


class ControlledEnvController:
  """Shared synchronization gates and sandbox ledger for mock environments."""

  def __init__(
      self,
      *,
      reset_gate: fault_injection.FaultGate | None = None,
      reset_gate_limit: int | None = None,
      reset_gate_workers: set[str] | None = None,
      step_gate: fault_injection.FaultGate | None = None,
      close_gate: fault_injection.FaultGate | None = None,
      close_gate_workers: set[str] | None = None,
      max_steps: int | None = None,
      ledger: ExternalSandboxLedger | None = None,
  ) -> None:
    self.reset_gate = reset_gate
    self.reset_gate_limit = reset_gate_limit
    self.reset_gate_workers = (
        set(reset_gate_workers) if reset_gate_workers is not None else None
    )
    self.step_gate = step_gate
    self.close_gate = close_gate
    self.close_gate_workers = (
        set(close_gate_workers) if close_gate_workers is not None else None
    )
    self.max_steps = max_steps
    self.ledger = ledger if ledger is not None else ExternalSandboxLedger()
    self._lock = threading.Lock()
    self._reset_gated_count = 0

  def should_gate_reset(self, worker_id: str) -> bool:
    """Returns True if this `reset()` call should wait on `reset_gate`."""
    if self.reset_gate is None:
      return False
    if (
        self.reset_gate_workers is not None
        and worker_id not in self.reset_gate_workers
    ):
      return False
    with self._lock:
      if (
          self.reset_gate_limit is not None
          and self._reset_gated_count >= self.reset_gate_limit
      ):
        return False
      self._reset_gated_count += 1
      return True

  def should_gate_close(self, worker_id: str) -> bool:
    """Returns True if this `close()` call should wait on `close_gate`."""
    if self.close_gate is None:
      return False
    if (
        self.close_gate_workers is not None
        and worker_id not in self.close_gate_workers
    ):
      return False
    return True

  def release_all_gates(self) -> None:
    """Releases every configured environment gate."""
    for gate in (self.reset_gate, self.step_gate, self.close_gate):
      if gate is not None:
        gate.release()


class ControlledMockEnvironment(test_utils.MockEnvironment):
  """MockEnvironment with synchronous gates and external-sandbox lease tracking."""

  def __init__(
      self,
      *,
      controller: ControlledEnvController,
      worker_id: str,
      instance_id_fn: Callable[[], str],
      prompt_id: str = "unknown_prompt",
      group_index: int = 0,
      **kwargs: Any,
  ) -> None:
    if controller.max_steps is not None and "max_steps" not in kwargs:
      kwargs["max_steps"] = controller.max_steps
    super().__init__(delay_seconds=0.0, **kwargs)
    self._controller = controller
    self._worker_id = worker_id
    self._instance_id = instance_id_fn()
    self._sandbox_key = f"{prompt_id}:g{group_index}"
    self._lock = threading.Lock()
    self._closed = False
    self._lease_token: int | None = None

  def reset(
      self,
      seed: int | None = None,
      options: dict[str, Any] | None = None,
  ) -> tuple[Any, dict[str, Any]]:
    with self._lock:
      if self._closed:
        raise RuntimeError(
            f"ControlledMockEnvironment for {self._sandbox_key!r} is already"
            " closed."
        )
      if self._lease_token is None:
        self._lease_token = self._controller.ledger.acquire(
            worker_id=self._worker_id,
            instance_id=self._instance_id,
            sandbox_key=self._sandbox_key,
        )
    if self._controller.should_gate_reset(self._worker_id):
      assert self._controller.reset_gate is not None
      self._controller.reset_gate.wait_sync()
    return super().reset(seed=seed, options=options)

  def step(self, action: Any) -> tuple[Any, float, bool, dict[str, Any]]:
    if self._controller.step_gate is not None:
      self._controller.step_gate.wait_sync()
    return super().step(action)

  def close(self) -> None:
    if self._controller.should_gate_close(self._worker_id):
      assert self._controller.close_gate is not None
      self._controller.close_gate.wait_sync()
    with self._lock:
      self._closed = True
      token = self._lease_token
      self._lease_token = None
    if token is not None:
      self._controller.ledger.release(token)


class VllmPrometheusController:
  """Real per-worker `prometheus_client.CollectorRegistry` driving vLLM OTel."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self.registry = prometheus_client.CollectorRegistry()
    self.reader = worker_otel_metrics.VllmPrometheusStatsReader(
        registry=self.registry
    )
    self._running: prometheus_client.Gauge | None = None
    self._waiting: prometheus_client.Gauge | None = None
    self._kv: prometheus_client.Gauge | None = None
    self._gen_tokens: prometheus_client.Counter | None = None
    self._gen_tokens_value: float = 0.0

  def set_stats(
      self,
      *,
      running: float | None = None,
      waiting: float | None = None,
      kv_usage: float | None = None,
      decode_tokens: float | None = None,
  ) -> None:
    """Publishes real `vllm:*` Prometheus samples into this worker's registry."""
    with self._lock:
      if running is not None:
        if self._running is None:
          self._running = prometheus_client.Gauge(
              "vllm:num_requests_running", "running", registry=self.registry
          )
        self._running.set(float(running))
      if waiting is not None:
        if self._waiting is None:
          self._waiting = prometheus_client.Gauge(
              "vllm:num_requests_waiting", "waiting", registry=self.registry
          )
        self._waiting.set(float(waiting))
      if kv_usage is not None:
        if self._kv is None:
          self._kv = prometheus_client.Gauge(
              "vllm:kv_cache_usage_perc", "kv", registry=self.registry
          )
        self._kv.set(float(kv_usage))
      if decode_tokens is not None:
        target = float(decode_tokens)
        if not math.isfinite(target) or target < 0.0:
          raise ValueError(
              f"decode_tokens must be finite and >= 0, got {decode_tokens!r}."
          )
        if self._gen_tokens is None:
          self._gen_tokens = prometheus_client.Counter(
              "vllm:generation_tokens_total",
              "generation tokens",
              registry=self.registry,
          )
          self._gen_tokens_value = 0.0
        if target < self._gen_tokens_value:
          raise ValueError(
              f"decode_tokens ({target}) < current ({self._gen_tokens_value});"
              " call reset_decode_tokens() to simulate a vLLM engine restart."
          )
        delta = target - self._gen_tokens_value
        if delta > 0.0:
          self._gen_tokens.inc(delta)
          self._gen_tokens_value = target

  def reset_decode_tokens(self, initial_value: float = 0.0) -> None:
    """Simulates a vLLM engine restart resetting `generation_tokens_total`."""
    initial = float(initial_value)
    if not math.isfinite(initial) or initial < 0.0:
      raise ValueError(
          f"initial_value must be finite and >= 0, got {initial_value!r}."
      )
    with self._lock:
      if self._gen_tokens is not None:
        self.registry.unregister(self._gen_tokens)
      self._gen_tokens = prometheus_client.Counter(
          "vllm:generation_tokens_total",
          "generation tokens",
          registry=self.registry,
      )
      self._gen_tokens_value = 0.0
      if initial > 0.0:
        self._gen_tokens.inc(initial)
        self._gen_tokens_value = initial


def _match_points(
    points: Mapping[str, list[_MetricPoint]],
    metric_name: str,
    attrs: Mapping[str, Any],
) -> list[_MetricPoint]:
  """Returns all data points for `metric_name` matching every `(k, v)`."""
  candidates = points.get(metric_name, [])
  return [
      pt
      for pt in candidates
      if all(pt[2].get(k) == v for k, v in attrs.items())
  ]


class ElasticMetricSnapshot:
  """Fail-loud OTel metric snapshot across orchestrator, trainer, and workers.

  Every lookup helper raises `KeyError` when the requested series is absent
  (never substituting a fabricated `0.0`) so tests distinguish absent series
  from zero values.
  """

  def __init__(self, points: Mapping[str, list[_MetricPoint]]) -> None:
    self._points: dict[str, list[_MetricPoint]] = {
        name: list(pts) for name, pts in points.items()
    }

  def points(self, metric_name: str, **attrs: Any) -> list[_MetricPoint]:
    """Returns all matching points for `metric_name` (may be empty)."""
    return _match_points(self._points, metric_name, attrs)

  def single_value(self, metric_name: str, **attrs: Any) -> float:
    """Returns the unique numeric value for `(metric_name, attrs)` or raises."""
    matched = _match_points(self._points, metric_name, attrs)
    if not matched:
      raise KeyError(
          f"Metric series absent: {metric_name!r} with attrs={attrs!r}."
      )
    if len(matched) != 1:
      raise AssertionError(
          f"Expected 1 series for {metric_name!r} with attrs={attrs!r}, got"
          f" {len(matched)}: {matched!r}."
      )
    return float(matched[0][0])

  def sum_values(self, metric_name: str, **attrs: Any) -> float:
    """Sums all matching numeric points, raising `KeyError` if none exist."""
    matched = _match_points(self._points, metric_name, attrs)
    if not matched:
      raise KeyError(
          f"Metric series absent: {metric_name!r} with attrs={attrs!r}."
      )
    return float(sum(float(pt[0]) for pt in matched))

  def histogram_count(self, metric_name: str, **attrs: Any) -> int:
    """Returns the sample count of a unique histogram series or raises."""
    matched = _match_points(self._points, metric_name, attrs)
    if not matched:
      raise KeyError(
          f"Histogram series absent: {metric_name!r} with attrs={attrs!r}."
      )
    if len(matched) != 1:
      raise AssertionError(
          f"Expected 1 histogram for {metric_name!r} with attrs={attrs!r}, got"
          f" {len(matched)}."
      )
    count = matched[0][1]
    if count is None:
      raise TypeError(f"Metric {metric_name!r} is not a histogram.")
    return int(count)

  def assert_absent(self, metric_name: str, **attrs: Any) -> None:
    """Asserts that no data point matches `(metric_name, attrs)`."""
    matched = _match_points(self._points, metric_name, attrs)
    if matched:
      raise AssertionError(
          f"Expected metric {metric_name!r} with attrs={attrs!r} to be absent,"
          f" but found {matched!r}."
      )

  def fleet_workers(self, status: str) -> float:
    return self.single_value(
        otel_registry.FT_FLEET_WORKERS_SPEC.name, status=status
    )

  def ft_event(self, event: str) -> float:
    return self.single_value(otel_registry.FT_EVENTS_SPEC.name, event=event)

  def degraded_sec(self, reason: str) -> float:
    return self.single_value(
        otel_registry.FT_FLEET_DEGRADED_SEC_SPEC.name, reason=reason
    )

  def trainer_idle_current(
      self, *, phase: str, worker_id: str = "trainer_0"
  ) -> float:
    return self.single_value(
        otel_registry.TRAINER_IDLE_CURRENT_SPEC.name,
        worker_id=worker_id,
        phase=phase,
    )

  def trainer_idle_total(
      self, *, phase: str, worker_id: str = "trainer_0"
  ) -> float:
    return self.single_value(
        otel_registry.TRAINER_IDLE_TOTAL_SPEC.name,
        worker_id=worker_id,
        phase=phase,
    )

  def inflight(self, worker_id: str, *, phase: str) -> float:
    return self.single_value(
        otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name,
        worker_id=worker_id,
        phase=phase,
    )

  def vllm_requests(self, worker_id: str, *, state: str) -> float:
    return self.single_value(
        otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC.name,
        worker_id=worker_id,
        state=state,
    )

  def kv_cache_usage_ratio(self, worker_id: str) -> float:
    return self.single_value(
        otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name,
        worker_id=worker_id,
    )

  def decode_tokens(self, worker_id: str) -> float:
    return self.single_value(
        otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name,
        worker_id=worker_id,
    )

  def trajectories_completed(self, worker_id: str) -> float:
    return self.sum_values(
        otel_registry.ROLLOUT_TRAJ_COMPLETED_SPEC.name,
        worker_id=worker_id,
    )

  def training_step(self, mode: str = "train") -> float:
    return self.single_value(
        otel_registry.ORCHESTRATOR_STEP_SPEC.name, mode=mode
    )

  def step_duration_count(self, mode: str = "train") -> int:
    return self.histogram_count(
        otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name, mode=mode
    )

  def phase_time_count(self, phase: str, mode: str = "train") -> int:
    return self.histogram_count(
        otel_registry.ORCHESTRATOR_PHASE_TIME_SPEC.name,
        phase=phase,
        mode=mode,
    )


@dataclasses.dataclass(frozen=True)
class ScaleInResult:
  """Outcome metadata returned by `SimulatedElasticCluster.scale_in`."""

  worker_id: str
  instance_id: str
  mode: ScaleInMode
  pre_stop_snapshot: ElasticMetricSnapshot
  post_stop_snapshot: ElasticMetricSnapshot | None


@dataclasses.dataclass
class _WorkerTelemetrySlot:
  """Per-instance OTel provider, reader, sampler, and Prometheus controller."""

  key: WorkerInstanceKey
  provider: sdk_metrics.MeterProvider
  reader: sdk_metrics_export.InMemoryMetricReader
  vllm_controller: VllmPrometheusController
  sampler: test_utils.MockBaseSamplerImpl


@dataclasses.dataclass(frozen=True)
class _FrozenStaleSnapshot:
  """Frozen metric points kept alive to emulate Prometheus staleness lag."""

  key: WorkerInstanceKey
  expires_at_s: float
  points: dict[str, list[_MetricPoint]]


def _collect_reader_points(
    reader: sdk_metrics_export.InMemoryMetricReader,
) -> dict[str, list[_MetricPoint]]:
  """Reads all points from one `InMemoryMetricReader` into a plain dict."""
  return {
      name: list(pts)
      for name, pts in otel_testing.collect_metrics(reader).items()
  }


def _merge_point_dicts(
    dicts: Sequence[Mapping[str, list[_MetricPoint]]],
) -> dict[str, list[_MetricPoint]]:
  merged: dict[str, list[_MetricPoint]] = {}
  for src in dicts:
    for name, pts in src.items():
      merged.setdefault(name, []).extend(pts)
  return merged


def _snapshot_thread_ids() -> set[int]:
  return {t.ident for t in threading.enumerate() if t.ident is not None}


def pin_first_sample(
    sampler: test_utils.MockBaseSamplerImpl,
    gate: fault_injection.FaultGate,
) -> None:
  """Pins the first episode that enters `sampler.sample()` on `gate`."""
  armed = [True]
  orig_sample = sampler.sample

  async def _gated_sample(sampling_requests):
    if armed[0]:
      armed[0] = False
      await gate.wait_async()
    return await orig_sample(sampling_requests)

  sampler.sample = _gated_sample  # type: ignore[method-assign]


def gate_sampler_by_prompt(
    sampler: test_utils.MockBaseSamplerImpl,
    *,
    tag_gates: Sequence[tuple[str, fault_injection.FaultGate]] = (),
    ungated_tags: Collection[str] = (),
    default_gate: fault_injection.FaultGate | None = None,
) -> None:
  """Gates `sampler.sample()` requests matching `tag_gates` or non-exempt tags."""
  orig_sample = sampler.sample

  async def _gated_sample(sampling_requests):
    reqs = (
        [sampling_requests]
        if isinstance(sampling_requests, sampler_lib.SamplingRequest)
        else list(sampling_requests)
    )
    for tag, gate in tag_gates:
      if any(tag in r.request_id for r in reqs):
        await gate.wait_async()
        break
    else:
      if default_gate is not None and not all(
          any(tag in r.request_id for tag in ungated_tags) for r in reqs
      ):
        await default_gate.wait_async()
    return await orig_sample(sampling_requests)

  sampler.sample = _gated_sample  # type: ignore[method-assign]


def build_routed_prompts(
    *,
    count: int,
    num_generations: int = 2,
    num_workers: int | None = None,
    target_index: int | None = None,
    predicate: Callable[[str], bool] | None = None,
    prefix: str = "p",
) -> list[dict[str, Any]]:
  """Builds `count` prompts matching `predicate` or routing to `target_index`."""
  if predicate is None:
    if num_workers is None or target_index is None:
      raise ValueError(
          "Provide either `predicate` or both `num_workers` and `target_index`."
      )
    predicate = lambda pid: all(
        task_session.stable_route_hash(datatypes.format_traj_id(pid, g))
        % num_workers
        == target_index
        for g in range(num_generations)
    )

  prompts: list[dict[str, Any]] = []
  idx = 0
  while len(prompts) < count:
    pid = f"{prefix}_{idx}"
    idx += 1
    if predicate(pid):
      prompts.append({
          "prompt": f"Prompt {pid}",
          "prompt_id": pid,
          "metadata": {"env_config": {"prompt_id": pid}},
      })
  return prompts


class SimulatedElasticCluster(fake_cluster.FakeClusterHarness):
  """Real-gRPC CPU simulation harness with per-instance OTel and elastic ops."""

  def __init__(
      self,
      *,
      num_rollout_workers: int = 2,
      weight_sync_mode: str | None = None,
      weight_sync_handler: weight_sync.WeightSyncHandler | None = None,
      weight_sync_timeouts: weight_sync_coordinator.PhaseTimeouts | None = None,
      rpc_timeout_s: float = 10.0,
      poll_retry_budget_s: float = 0.2,
      fault_tolerance_config: datatypes.FaultToleranceConfig | None = None,
      partial_rollout: bool = False,
      drain_timeout_s: float = 0.3,
      max_concurrency: int = 8,
      compile_error_workers: set[str] | None = None,
      min_turns: int = 0,
      env_max_steps: int | None = None,
      env_reset_gate: fault_injection.FaultGate | None = None,
      env_reset_gate_limit: int | None = None,
      env_reset_gate_workers: set[str] | None = None,
      env_step_gate: fault_injection.FaultGate | None = None,
      env_close_gate: fault_injection.FaultGate | None = None,
      env_close_gate_workers: set[str] | None = None,
      trainer_idle_clock: Callable[[], float] | None = None,
      trainer_fwd_bwd_gate: fault_injection.FaultGate | None = None,
      clock_fn: Callable[[], float] = time.monotonic,
  ) -> None:
    self._baseline_thread_ids = _snapshot_thread_ids()
    self._clock_fn = clock_fn
    self._trainer_idle_clock = trainer_idle_clock
    self._trainer_fwd_bwd_gate = trainer_fwd_bwd_gate
    self._env_controller = ControlledEnvController(
        reset_gate=env_reset_gate,
        reset_gate_limit=env_reset_gate_limit,
        reset_gate_workers=env_reset_gate_workers,
        step_gate=env_step_gate,
        close_gate=env_close_gate,
        close_gate_workers=env_close_gate_workers,
        max_steps=env_max_steps,
    )
    self._env_registry_name = f"controlled_mock_env_{uuid.uuid4().hex[:12]}"
    tunix_registry.ENV_REGISTRY.register(self._env_registry_name)(
        ControlledMockEnvironment
    )

    self._state_lock = threading.Lock()
    self._orch_reader = sdk_metrics_export.InMemoryMetricReader()
    self._orch_provider = sdk_metrics.MeterProvider(
        metric_readers=[self._orch_reader]
    )
    self._trainer_reader = sdk_metrics_export.InMemoryMetricReader()
    self._trainer_provider = sdk_metrics.MeterProvider(
        metric_readers=[self._trainer_reader]
    )
    # SSOT live worker map keyed by logical `worker_id` (each slot carries its
    # unique `(worker_id, instance_id)` key).
    self._active_worker_slots: dict[str, _WorkerTelemetrySlot] = {}
    self._all_providers: list[sdk_metrics.MeterProvider] = [
        self._orch_provider,
        self._trainer_provider,
    ]
    self._all_servers: list[fault_injection.RunningWorkerServer] = []
    self._all_samplers: list[test_utils.MockBaseSamplerImpl] = []
    self._frozen_stale: list[_FrozenStaleSnapshot] = []
    self._gracefully_stopped_instances: list[WorkerInstanceKey] = []
    self._next_rollout_ordinal = num_rollout_workers
    self._closed = False

    if fault_tolerance_config is None:
      fault_tolerance_config = datatypes.FaultToleranceConfig(
          enabled=True,
          min_active_rollout_workers=1,
          min_active_rollout_grace_s=0.5,
          max_task_retries=1,
          poll_retry_budget_s=poll_retry_budget_s,
      )

    super().__init__(
        num_rollout_workers=num_rollout_workers,
        weight_sync_mode=weight_sync_mode,
        weight_sync_handler=weight_sync_handler,
        weight_sync_timeouts=weight_sync_timeouts,
        rpc_timeout_s=rpc_timeout_s,
        poll_retry_budget_s=poll_retry_budget_s,
        fault_tolerance_config=fault_tolerance_config,
        partial_rollout=partial_rollout,
        drain_timeout_s=drain_timeout_s,
        max_concurrency=max_concurrency,
        compile_error_workers=compile_error_workers,
        min_turns=min_turns,
        otel_meter_provider=self._orch_provider,
    )

  @property
  def sandbox_ledger(self) -> ExternalSandboxLedger:
    return self._env_controller.ledger

  @property
  def env_controller(self) -> ControlledEnvController:
    return self._env_controller

  def _fake_trainer_kwargs(self) -> dict[str, Any]:
    return {"fwd_bwd_gate": self._trainer_fwd_bwd_gate}

  def _trainer_worker_kwargs(self) -> dict[str, Any]:
    return {
        "otel_meter_provider": self._trainer_provider,
        "idle_clock": self._trainer_idle_clock,
    }

  def _on_server_started(
      self, running_server: fault_injection.RunningWorkerServer
  ) -> None:
    self._all_servers.append(running_server)

  def _build_rollout_worker(
      self,
      wid: str,
      sampler: test_utils.MockBaseSamplerImpl,
      config: rollout_worker_lib.RolloutConfig,
  ) -> rollout_worker_lib.RolloutWorker:
    self._all_samplers.append(sampler)

    worker_reader = sdk_metrics_export.InMemoryMetricReader()
    worker_provider = sdk_metrics.MeterProvider(metric_readers=[worker_reader])
    self._all_providers.append(worker_provider)
    vllm_controller = VllmPrometheusController()

    worker_ref: list[rollout_worker_lib.RolloutWorker] = []
    worker = rollout_worker_lib.RolloutWorker(
        worker_id=wid,
        sampler=sampler,
        env_name=self._env_registry_name,
        agent_name="mock_agent",
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=config,
        env_config={
            "controller": self._env_controller,
            "worker_id": wid,
            "instance_id_fn": lambda: worker_ref[0].instance_id,
        },
        max_concurrency=self.max_concurrency,
        otel_meter_provider=worker_provider,
        vllm_stats_reader=vllm_controller.reader,
    )
    worker_ref.append(worker)

    slot = _WorkerTelemetrySlot(
        key=(wid, worker.instance_id),
        provider=worker_provider,
        reader=worker_reader,
        vllm_controller=vllm_controller,
        sampler=sampler,
    )
    with self._state_lock:
      self._active_worker_slots[wid] = slot
    return worker

  def build_prompts(self, num_prompts: int = 2) -> list[dict[str, Any]]:
    """Builds prompts with `env_config.prompt_id` for sandbox lease tracking."""
    return [
        {
            "prompt": f"Prompt {i}",
            "prompt_id": f"prompt_{i}",
            "metadata": {"env_config": {"prompt_id": f"prompt_{i}"}},
        }
        for i in range(num_prompts)
    ]

  def scale_out(
      self,
      worker_id: str | None = None,
      *,
      override: bool = False,
      re_register: bool = True,
  ) -> str:
    """Adds a fresh rollout worker instance with its own `MeterProvider`."""
    with self._state_lock:
      if worker_id is None:
        while (
            f"rollout_{self._next_rollout_ordinal}" in self._active_worker_slots
            or f"rollout_{self._next_rollout_ordinal}" in self.servers
        ):
          self._next_rollout_ordinal += 1
        worker_id = f"rollout_{self._next_rollout_ordinal}"
        self._next_rollout_ordinal += 1
      elif worker_id in self._active_worker_slots:
        raise ValueError(
            f"Rollout worker {worker_id!r} is already active; call scale_in()"
            " or restart_worker() before reusing its worker_id."
        )
    self._create_and_register_rollout_worker(
        worker_id,
        port=0,
        override=override,
        re_register=re_register,
    )
    return worker_id

  def restart_worker(
      self,
      worker_id: str,
      *,
      same_port: bool = False,
      override: bool = True,
      re_register: bool = True,
  ) -> int:
    """Restarts a worker while detaching any prior rollout telemetry slot."""
    if worker_id == "trainer_0":
      with contextlib.suppress(Exception):
        self.trainer_worker.stop()
    else:
      with self._state_lock:
        self._active_worker_slots.pop(worker_id, None)
      if worker_id in self.rollout_workers:
        with contextlib.suppress(Exception):
          self.rollout_workers[worker_id].stop()
    return super().restart_worker(
        worker_id,
        same_port=same_port,
        override=override,
        re_register=re_register,
    )

  def scale_in(
      self,
      worker_id: str,
      *,
      mode: ScaleInMode = "sigterm",
      grace: float = 0.2,
      stale_ttl_s: float = 0.0,
  ) -> ScaleInResult:
    """Removes a rollout worker via emulated SIGTERM or tombstoned hard-kill.

    `mode="sigterm"` emulates `node_utils.serve_worker`'s shutdown order on the
    worker's own event loop (`stop_serving(grace=grace)`, then
    `RolloutWorker.stop()`, then loop stop) without importing JAX/transformers
    (`node_utils.py` itself is verified by `node_utils_test`).
    `mode="hard_kill"` tombstones the instance in `ExternalSandboxLedger` and
    detaches its live OTel reader before stopping its server so any in-process
    `finally: env.close()` records a leak rather than releasing leases.

    Args:
      worker_id: Logical rollout worker identifier to remove.
      mode: Shutdown mode (`"sigterm"` or `"hard_kill"`).
      grace: Soft RPC stop grace window in seconds for `"sigterm"` mode.
      stale_ttl_s: Optional duration to freeze the pre-stop snapshot to
        emulate Prometheus stale-series lag.

    Returns:
      `ScaleInResult` capturing the worker instance ID and pre-/post-stop OTel
      snapshots.

    Raises:
      ValueError: If `mode` is unsupported.
      KeyError: If `worker_id` is unknown or already stopped.
    """
    if mode not in ("sigterm", "hard_kill"):
      raise ValueError(f"Unsupported scale_in mode {mode!r}.")
    with self._state_lock:
      if worker_id not in self._active_worker_slots:
        raise KeyError(
            f"Unknown or already-stopped rollout worker {worker_id!r}"
        )
      slot = self._active_worker_slots[worker_id]
      worker = self.rollout_workers[worker_id]
      server = self.servers[worker_id]
    key = slot.key

    pre_stop_points = _collect_reader_points(slot.reader)
    pre_stop_snapshot = ElasticMetricSnapshot(pre_stop_points)

    if stale_ttl_s > 0.0:
      with self._state_lock:
        self._frozen_stale.append(
            _FrozenStaleSnapshot(
                key=key,
                expires_at_s=self._clock_fn() + stale_ttl_s,
                points=pre_stop_points,
            )
        )

    post_stop_snapshot: ElasticMetricSnapshot | None = None
    if mode == "hard_kill":
      self.sandbox_ledger.tombstone_instance(worker_id, key[1])
      with self._state_lock:
        self._active_worker_slots.pop(worker_id, None)
      server.stop(grace=0.0)
    else:
      # Emulate `node_utils.serve_worker` order on the worker's own loop:
      # stop_serving(grace) -> RolloutWorker.stop() -> capture post-stop
      # metrics directly on this instance's reader before detaching it.
      post_stop_box: list[dict[str, list[_MetricPoint]]] = []

      def _after_stop_serving() -> None:
        worker.stop()
        post_stop_box.append(_collect_reader_points(slot.reader))

      server.stop(grace=grace, on_after_stop_serving=_after_stop_serving)
      if post_stop_box:
        post_stop_snapshot = ElasticMetricSnapshot(post_stop_box[0])
      else:
        worker.stop()
        post_stop_snapshot = ElasticMetricSnapshot(
            _collect_reader_points(slot.reader)
        )
      with self._state_lock:
        self._active_worker_slots.pop(worker_id, None)
        self._gracefully_stopped_instances.append(key)

    return ScaleInResult(
        worker_id=worker_id,
        instance_id=key[1],
        mode=mode,
        pre_stop_snapshot=pre_stop_snapshot,
        post_stop_snapshot=post_stop_snapshot,
    )

  def set_vllm_prometheus_stats(
      self,
      worker_id: str,
      *,
      running: float | None = None,
      waiting: float | None = None,
      kv_usage: float | None = None,
      decode_tokens: float | None = None,
  ) -> None:
    """Sets simulated vLLM Prometheus samples on `worker_id`'s live registry."""
    with self._state_lock:
      slot = self._active_worker_slots[worker_id]
    slot.vllm_controller.set_stats(
        running=running,
        waiting=waiting,
        kv_usage=kv_usage,
        decode_tokens=decode_tokens,
    )

  def reset_vllm_decode_tokens(
      self, worker_id: str, initial_value: float = 0.0
  ) -> None:
    """Simulates a vLLM engine restart resetting `generation_tokens_total`."""
    with self._state_lock:
      slot = self._active_worker_slots[worker_id]
    slot.vllm_controller.reset_decode_tokens(initial_value=initial_value)

  def read_worker_metrics(self, worker_id: str) -> ElasticMetricSnapshot:
    """Reads metrics strictly from `worker_id`'s current live instance."""
    with self._state_lock:
      slot = self._active_worker_slots[worker_id]
    return ElasticMetricSnapshot(_collect_reader_points(slot.reader))

  def read_metrics(
      self, *, now_s: float | None = None, include_stale: bool = True
  ) -> ElasticMetricSnapshot:
    """Collects and merges orchestrator, trainer, active, and stale readers."""
    now = self._clock_fn() if now_s is None else now_s
    with self._state_lock:
      active_slots = list(self._active_worker_slots.values())
      if include_stale:
        if now_s is None:
          self._frozen_stale = [
              entry for entry in self._frozen_stale if entry.expires_at_s > now
          ]
          stale_entries = list(self._frozen_stale)
        else:
          stale_entries = [
              entry for entry in self._frozen_stale if entry.expires_at_s > now
          ]
      else:
        stale_entries = []

    sources = [
        _collect_reader_points(self._orch_reader),
        _collect_reader_points(self._trainer_reader),
    ]
    for slot in active_slots:
      sources.append(_collect_reader_points(slot.reader))
    for entry in stale_entries:
      sources.append(entry.points)
    return ElasticMetricSnapshot(_merge_point_dicts(sources))

  def wait_until_metric(
      self,
      predicate: Callable[[ElasticMetricSnapshot], bool],
      *,
      timeout: float = 10.0,
      poll_interval: float = 0.02,
      include_stale: bool = True,
      message: str | None = None,
  ) -> ElasticMetricSnapshot:
    """Polls `read_metrics()` until `predicate(snap)` returns True."""
    deadline = time.monotonic() + timeout
    last_error: str | None = None
    while True:
      snap = self.read_metrics(include_stale=include_stale)
      try:
        if predicate(snap):
          return snap
        last_error = None
      except KeyError as exc:
        last_error = str(exc)
      if time.monotonic() >= deadline:
        detail = f" (last KeyError: {last_error})" if last_error else ""
        raise AssertionError(
            (message or f"Timed out after {timeout}s waiting for metric.")
            + detail
        )
      time.sleep(poll_interval)

  def _assert_expected_steps(self, expected_steps: int | None) -> None:
    if expected_steps is None:
      return
    if self.fake_trainer.step_count != expected_steps:
      raise AssertionError(
          f"Expected trainer step_count={expected_steps}, got"
          f" {self.fake_trainer.step_count}."
      )

  def _assert_dispatch_window(
      self,
      program: rl_program.StandardRLProgram | None,
      expected_steps: int | None,
  ) -> None:
    if program is None or program.dispatch_window is None:
      return
    dw = program.dispatch_window
    overlap = dw.committed_prompt_ids & dw.skipped_prompt_ids
    if overlap:
      raise AssertionError(
          f"Prompts appear in both committed and skipped sets: {overlap!r}."
      )
    if expected_steps is None or not dw.out_of_order_resume:
      return
    expected_committed = expected_steps * dw.full_batch_size
    if len(dw.committed_prompt_ids) != expected_committed:
      raise AssertionError(
          f"Expected {expected_committed} committed prompts, got"
          f" {len(dw.committed_prompt_ids)}."
      )

  def _assert_active_count(self, expected_active: int | None) -> None:
    if expected_active is None:
      return
    active = self.read_metrics(include_stale=False).fleet_workers("active")
    if active != float(expected_active):
      raise AssertionError(
          f"Expected active rollout workers={expected_active}, got {active}."
      )

  def _assert_policy_versions(
      self, expected_policy_version: int | None
  ) -> None:
    if expected_policy_version is None:
      return
    with self._state_lock:
      active_slots = dict(self._active_worker_slots)
    for info, _ in self.orchestrator.registry.targets(
        role=datatypes.Role.ROLLOUT,
        statuses=(worker_registry.AdmissionStatus.ACTIVE,),
    ):
      wid = info.worker_id
      slot = active_slots.get(wid)
      if slot is None or slot.key[1] != info.instance_id:
        raise AssertionError(
            f"Active registry entry {(wid, info.instance_id)!r} does not"
            f" match live telemetry slot {slot.key if slot else None!r}."
        )
      actual_version = slot.sampler.current_policy_version
      if actual_version != expected_policy_version:
        raise AssertionError(
            f"Active worker {wid!r} at policy_version={actual_version},"
            f" expected {expected_policy_version}."
        )

  def _assert_graceful_env_cleanup(self) -> None:
    with self._state_lock:
      graceful_instances = list(self._gracefully_stopped_instances)
    for wid, instance_id in graceful_instances:
      leaked = self.sandbox_ledger.open_leases_for(wid, instance_id)
      if leaked:
        raise AssertionError(
            f"Gracefully stopped worker {(wid, instance_id)!r} left unclosed"
            f" sandboxes: {leaked!r}."
        )

  def assert_global_invariants(
      self,
      *,
      program: rl_program.StandardRLProgram | None = None,
      expected_steps: int | None = None,
      expected_active: int | None = None,
      expected_policy_version: int | None = None,
      check_graceful_env_cleanup: bool = True,
  ) -> None:
    """Checks scoped global invariants on the live cluster before `close()`."""
    self._assert_expected_steps(expected_steps)
    self._assert_dispatch_window(program, expected_steps)
    self._assert_active_count(expected_active)
    self._assert_policy_versions(expected_policy_version)
    if check_graceful_env_cleanup:
      self._assert_graceful_env_cleanup()

  def wait_for_threads_clean(self, *, timeout: float = 5.0) -> None:
    """Polls until no cluster worker threads or new non-daemon threads remain."""
    deadline = time.monotonic() + timeout
    while True:
      leaked = [
          t.name
          for t in threading.enumerate()
          if t.ident is not None
          and t.ident not in self._baseline_thread_ids
          and (
              not t.daemon
              or t.name.startswith("worker-server-")
              or t.name.startswith("late-rollout-")
          )
      ]
      if not leaked:
        return
      if time.monotonic() >= deadline:
        raise AssertionError(
            f"Leaked threads remained after close(): {leaked!r}."
        )
      time.sleep(0.02)

  def close(self) -> None:
    """Releases all gates, shuts down orchestrator/servers/providers cleanly."""
    if self._closed:
      return
    self._closed = True
    # Release every gate first so no worker/trainer/executor thread hangs exit.
    self._env_controller.release_all_gates()
    if self._trainer_fwd_bwd_gate is not None:
      self._trainer_fwd_bwd_gate.release()
    if hasattr(self, "fake_trainer") and isinstance(
        self.fake_trainer.fwd_bwd_gate, fault_injection.FaultGate
    ):
      self.fake_trainer.fwd_bwd_gate.release()
    for sampler in self._all_samplers:
      if sampler.sample_gate is not None and isinstance(
          sampler.sample_gate, fault_injection.FaultGate
      ):
        sampler.sample_gate.release()
    try:
      super().close()
    finally:
      for server in self._all_servers:
        with contextlib.suppress(Exception):
          server.stop(grace=0.1)
      tunix_registry.ENV_REGISTRY._registry.pop(  # pylint: disable=protected-access
          self._env_registry_name, None
      )
      for provider in self._all_providers:
        with contextlib.suppress(Exception):
          provider.shutdown()
