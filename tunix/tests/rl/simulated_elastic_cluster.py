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
  - Dict-backed per-worker fake Prometheus registry driving
    `VllmPrometheusStatsReader` across engine restarts and invalid KV filters.
  - `ControlledMockEnvironment` with synchronous gates (`reset_gate`,
    `close_gate`) and a trajectory-keyed `ExternalSandboxLedger` supporting
    hard-kill tombstones.
  - Explicit `scale_out` and `scale_in(mode="sigterm"|"hard_kill")` lifecycle
    actions, metric polling, and global invariant verification.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
import contextlib
import dataclasses
import math
import re
import threading
import time
from typing import Any, Literal
import uuid

from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl import rl_program
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.common import registry as tunix_registry
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import otel_metrics as worker_otel_metrics
from tunix.rl.infra.worker import rollout_worker as rollout_worker_lib
from tunix.rl.rollout import sampler as sampler_lib
from tunix.tests.rl import fake_cluster
from tunix.tests.rl import fault_injection
from tunix.tests.rl import otel_testing
from tunix.tests.rl import test_utils


WorkerInstanceKey = tuple[str, str]
ScaleInMode = Literal["sigterm", "hard_kill"]
MetricPoints = dict[str, list[otel_testing.MetricPoint]]


@dataclasses.dataclass(frozen=True)
class SandboxLease:
  """One external sandbox lease acquired by a rollout episode."""

  token: int
  worker_id: str
  instance_id: str
  sandbox_key: str


class ExternalSandboxLedger:
  """Trajectory-keyed external sandbox lease ledger with hard-kill tombstones."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._next_token = 1
    self._leases_by_token: dict[int, SandboxLease] = {}
    self._active_by_key: dict[str, SandboxLease] = {}
    self._closed_tokens: set[int] = set()
    self._tombstoned_instances: set[WorkerInstanceKey] = set()

  def acquire(
      self, *, worker_id: str, instance_id: str, sandbox_key: str
  ) -> int:
    """Acquires a fresh monotonic lease token for `sandbox_key`."""
    with self._lock:
      if (worker_id, instance_id) in self._tombstoned_instances:
        raise RuntimeError(
            f"Tombstoned worker instance {(worker_id, instance_id)!r} cannot"
            f" acquire sandbox {sandbox_key!r}."
        )
      token = self._next_token
      self._next_token += 1
      lease = SandboxLease(token, worker_id, instance_id, sandbox_key)
      self._leases_by_token[token] = lease
      self._active_by_key[sandbox_key] = lease
      return token

  def tombstone_instance(self, worker_id: str, instance_id: str) -> None:
    """Marks `(worker_id, instance_id)` dead so in-process cleanup leaks."""
    with self._lock:
      self._tombstoned_instances.add((worker_id, instance_id))

  def release(self, token: int) -> bool:
    """Releases `token` unless its owning worker instance is tombstoned."""
    with self._lock:
      if token in self._closed_tokens:
        return True
      lease = self._leases_by_token[token]
      if (lease.worker_id, lease.instance_id) in self._tombstoned_instances:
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
    """Returns all leases leaked by tombstoned (`hard_kill`) instances."""
    with self._lock:
      return [
          lease
          for token, lease in self._leases_by_token.items()
          if token not in self._closed_tokens
          and (lease.worker_id, lease.instance_id)
          in self._tombstoned_instances
      ]

  def closed_count_for(self, worker_id: str, instance_id: str) -> int:
    """Returns how many leases `(worker_id, instance_id)` closed cleanly."""
    with self._lock:
      return sum(
          1
          for t in self._closed_tokens
          if self._leases_by_token[t].worker_id == worker_id
          and self._leases_by_token[t].instance_id == instance_id
      )


class ControlledEnvController:
  """Shared synchronization gates and sandbox ledger for mock environments."""

  def __init__(
      self,
      *,
      reset_gate: fault_injection.FaultGate | None = None,
      reset_gate_limit: int | None = None,
      close_gate: fault_injection.FaultGate | None = None,
      close_gate_workers: set[str] | None = None,
      ledger: ExternalSandboxLedger | None = None,
  ) -> None:
    self.reset_gate = reset_gate
    self.reset_gate_limit = reset_gate_limit
    self.close_gate = close_gate
    self.close_gate_workers = (
        set(close_gate_workers) if close_gate_workers is not None else None
    )
    self.ledger = ledger if ledger is not None else ExternalSandboxLedger()
    self._lock = threading.Lock()
    self._reset_gated_count = 0

  def acquire_reset_gate(self) -> fault_injection.FaultGate | None:
    """Returns and counts `reset_gate` when `reset()` should wait."""
    with self._lock:
      gate = self.reset_gate
      if gate is None:
        return None
      if (
          self.reset_gate_limit is not None
          and self._reset_gated_count >= self.reset_gate_limit
      ):
        return None
      self._reset_gated_count += 1
      return gate

  def get_close_gate(self, worker_id: str) -> fault_injection.FaultGate | None:
    """Returns `close_gate` when `worker_id` should block on `close()`."""
    with self._lock:
      gate = self.close_gate
      if gate is None or (
          self.close_gate_workers is not None
          and worker_id not in self.close_gate_workers
      ):
        return None
      return gate

  def release_all_gates(self) -> None:
    """Releases configured reset and close gates."""
    with self._lock:
      gates = (self.reset_gate, self.close_gate)
    for gate in gates:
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
    reset_gate = self._controller.acquire_reset_gate()
    if reset_gate is not None:
      reset_gate.wait_sync()
    return super().reset(seed=seed, options=options)

  def close(self) -> None:
    close_gate = self._controller.get_close_gate(self._worker_id)
    if close_gate is not None:
      close_gate.wait_sync()
    with self._lock:
      self._closed = True
      token = self._lease_token
      self._lease_token = None
    if token is not None:
      self._controller.ledger.release(token)


@dataclasses.dataclass(frozen=True)
class _PromSample:
  name: str
  labels: dict[str, str]
  value: float


@dataclasses.dataclass(frozen=True)
class _PromFamily:
  samples: list[_PromSample]


class _FakeVllmRegistry:
  """Minimal dict-backed Prometheus registry satisfying `VllmPrometheusStatsReader`."""

  def __init__(self, samples: dict[str, float] | None = None) -> None:
    self._lock = threading.Lock()
    self._samples: dict[str, float] = dict(samples or {})

  def set(self, name: str, value: float) -> None:
    with self._lock:
      self._samples[name] = float(value)

  def restricted_registry(self, names: Sequence[str]) -> _FakeVllmRegistry:
    with self._lock:
      return _FakeVllmRegistry(
          {n: self._samples[n] for n in names if n in self._samples}
      )

  def collect(self) -> list[_PromFamily]:
    with self._lock:
      return [
          _PromFamily([_PromSample(name=n, labels={}, value=v)])
          for n, v in self._samples.items()
      ]


class VllmStatsController:
  """Per-worker fake vLLM Prometheus registry driving `VllmPrometheusStatsReader`."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._registry = _FakeVllmRegistry()
    self.reader = worker_otel_metrics.VllmPrometheusStatsReader(
        registry=self._registry  # type: ignore[arg-type]
    )
    self._gen_tokens_value: float | None = None

  def _validate_non_negative(self, value: float, label: str) -> float:
    target = float(value)
    if not math.isfinite(target) or target < 0.0:
      raise ValueError(f"{label} must be finite and >= 0, got {value!r}.")
    return target

  def set_stats(
      self,
      *,
      running: float | None = None,
      waiting: float | None = None,
      kv_usage: float | None = None,
      decode_tokens: float | None = None,
  ) -> None:
    """Publishes `vllm:*` samples into this worker's registry."""
    with self._lock:
      for name, val in (
          ("vllm:num_requests_running", running),
          ("vllm:num_requests_waiting", waiting),
          ("vllm:kv_cache_usage_perc", kv_usage),
      ):
        if val is not None:
          self._registry.set(name, float(val))
      if decode_tokens is not None:
        target = self._validate_non_negative(decode_tokens, "decode_tokens")
        if (
            self._gen_tokens_value is not None
            and target < self._gen_tokens_value
        ):
          raise ValueError(
              f"decode_tokens ({target}) < current ({self._gen_tokens_value});"
              " call reset_decode_tokens() to simulate a vLLM engine restart."
          )
        self._gen_tokens_value = target
        self._registry.set("vllm:generation_tokens_total", target)

  def reset_decode_tokens(self, initial_value: float = 0.0) -> None:
    """Simulates a vLLM engine restart resetting `generation_tokens_total`."""
    initial = self._validate_non_negative(initial_value, "initial_value")
    with self._lock:
      self._gen_tokens_value = initial
      self._registry.set("vllm:generation_tokens_total", initial)


@dataclasses.dataclass(frozen=True)
class ScaleInResult:
  """Outcome metadata returned by `SimulatedElasticCluster.scale_in`."""

  worker_id: str
  instance_id: str
  mode: ScaleInMode
  pre_stop_snapshot: MetricPoints
  post_stop_snapshot: MetricPoints | None


@dataclasses.dataclass
class _WorkerTelemetrySlot:
  key: WorkerInstanceKey
  reader: sdk_metrics_export.InMemoryMetricReader
  vllm_controller: VllmStatsController
  sampler: test_utils.MockBaseSamplerImpl


@dataclasses.dataclass(frozen=True)
class _FrozenStaleSnapshot:
  expires_at_s: float
  points: MetricPoints


class _FirstSampleGate:
  """Callable `SampleGate` blocking only the first `sample()` call."""

  def __init__(self, gate: fault_injection.FaultGate) -> None:
    self.gates = (gate,)
    self._gate = gate
    self._lock = threading.Lock()
    self._armed = True

  def __call__(
      self, reqs: Sequence[sampler_lib.SamplingRequest]
  ) -> fault_injection.FaultGate | None:
    del reqs
    with self._lock:
      if not self._armed:
        return None
      self._armed = False
      return self._gate


class _TagGateSelector:
  """Callable `SampleGate` routing requests to gates by `request_id` boundary tags."""

  def __init__(
      self,
      tag_gates: Sequence[tuple[str, fault_injection.FaultGate]],
      ungated_tags: Collection[str],
      default_gate: fault_injection.FaultGate | None,
  ) -> None:
    def _compile_tag(tag: str) -> re.Pattern[str]:
      if not tag:
        return re.compile(r"(?!)")
      prefix = r"(?<![A-Za-z0-9])" if tag[0].isalnum() else ""
      suffix = r"(?![A-Za-z0-9])" if tag[-1].isalnum() else ""
      return re.compile(f"{prefix}{re.escape(tag)}{suffix}")

    self._tag_patterns = tuple(
        (_compile_tag(tag), gate) for tag, gate in tag_gates
    )
    self._ungated_patterns = tuple(_compile_tag(tag) for tag in ungated_tags)
    self._default_gate = default_gate
    gates = [gate for _, gate in tag_gates]
    if default_gate is not None:
      gates.append(default_gate)
    self.gates = tuple(gates)

  def __call__(
      self, reqs: Sequence[sampler_lib.SamplingRequest]
  ) -> fault_injection.FaultGate | None:
    for pattern, gate in self._tag_patterns:
      if any(pattern.search(r.request_id) for r in reqs):
        return gate
    if self._default_gate is not None and not all(
        any(p.search(r.request_id) for p in self._ungated_patterns)
        for r in reqs
    ):
      return self._default_gate
    return None


def pin_first_sample(
    sampler: test_utils.MockBaseSamplerImpl,
    gate: fault_injection.FaultGate,
) -> None:
  """Pins the first call entering `sampler.sample()` on `gate`."""
  sampler.sample_gate = _FirstSampleGate(gate)


def gate_sampler_by_prompt(
    sampler: test_utils.MockBaseSamplerImpl,
    *,
    tag_gates: Sequence[tuple[str, fault_injection.FaultGate]] = (),
    ungated_tags: Collection[str] = (),
    default_gate: fault_injection.FaultGate | None = None,
) -> None:
  """Routes `sampler.sample()` calls matching `tag_gates` or non-exempt tags."""
  sampler.sample_gate = _TagGateSelector(tag_gates, ungated_tags, default_gate)


class SimulatedElasticCluster(fake_cluster.FakeClusterHarness):
  """Real-gRPC CPU simulation harness with per-instance OTel and elastic ops."""

  def __init__(
      self,
      *,
      num_rollout_workers: int = 2,
      rpc_timeout_s: float = 10.0,
      poll_retry_budget_s: float = 0.2,
      fault_tolerance_config: datatypes.FaultToleranceConfig | None = None,
      drain_timeout_s: float = 0.3,
      env_reset_gate: fault_injection.FaultGate | None = None,
      env_reset_gate_limit: int | None = None,
      env_close_gate: fault_injection.FaultGate | None = None,
      env_close_gate_workers: set[str] | None = None,
      trainer_idle_clock: Callable[[], float] | None = None,
      trainer_fwd_bwd_gate: fault_injection.FaultGate | None = None,
      clock_fn: Callable[[], float] = time.monotonic,
      **harness_kwargs: Any,
  ) -> None:
    self._baseline_thread_ids = {
        t.ident for t in threading.enumerate() if t.ident is not None
    }
    self._clock_fn = clock_fn
    self._trainer_idle_clock = trainer_idle_clock
    self._trainer_fwd_bwd_gate = trainer_fwd_bwd_gate
    self._env_controller = ControlledEnvController(
        reset_gate=env_reset_gate,
        reset_gate_limit=env_reset_gate_limit,
        close_gate=env_close_gate,
        close_gate_workers=env_close_gate_workers,
    )
    if fault_tolerance_config is None:
      fault_tolerance_config = datatypes.FaultToleranceConfig(
          enabled=True,
          min_active_rollout_workers=1,
          min_active_rollout_grace_s=0.5,
          max_task_retries=1,
          poll_retry_budget_s=poll_retry_budget_s,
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
    self._active_worker_slots: dict[str, _WorkerTelemetrySlot] = {}
    self._all_providers: list[sdk_metrics.MeterProvider] = [
        self._orch_provider,
        self._trainer_provider,
    ]
    self._all_samplers: list[test_utils.MockBaseSamplerImpl] = []
    self._frozen_stale: list[_FrozenStaleSnapshot] = []
    self._gracefully_stopped_instances: list[WorkerInstanceKey] = []
    self._next_rollout_ordinal = num_rollout_workers
    self._closed = False

    try:
      super().__init__(
          num_rollout_workers=num_rollout_workers,
          rpc_timeout_s=rpc_timeout_s,
          poll_retry_budget_s=poll_retry_budget_s,
          fault_tolerance_config=fault_tolerance_config,
          drain_timeout_s=drain_timeout_s,
          otel_meter_provider=self._orch_provider,
          **harness_kwargs,
      )
    except BaseException:
      with self._state_lock:
        already_closed = self._closed
        self._closed = True
      if not already_closed:
        self._cleanup_resources()
      raise

  @property
  def sandbox_ledger(self) -> ExternalSandboxLedger:
    return self._env_controller.ledger

  def _fake_trainer_kwargs(self) -> dict[str, Any]:
    return {"fwd_bwd_gate": self._trainer_fwd_bwd_gate}

  def _trainer_worker_kwargs(self) -> dict[str, Any]:
    return {
        "otel_meter_provider": self._trainer_provider,
        "idle_clock": self._trainer_idle_clock,
    }

  def _build_rollout_worker(
      self,
      wid: str,
      sampler: test_utils.MockBaseSamplerImpl,
      config: rollout_worker_lib.RolloutConfig,
  ) -> rollout_worker_lib.RolloutWorker:
    worker_reader = sdk_metrics_export.InMemoryMetricReader()
    worker_provider = sdk_metrics.MeterProvider(metric_readers=[worker_reader])
    with self._state_lock:
      self._all_samplers.append(sampler)
      self._all_providers.append(worker_provider)
    vllm_controller = VllmStatsController()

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

    with self._state_lock:
      self._active_worker_slots[wid] = _WorkerTelemetrySlot(
          key=(wid, worker.instance_id),
          reader=worker_reader,
          vllm_controller=vllm_controller,
          sampler=sampler,
      )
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
      if worker_id == "trainer_0":
        raise ValueError(
            "Cannot scale_out('trainer_0'); use restart_worker('trainer_0')"
            " instead."
        )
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
        worker_id, port=0, override=override, re_register=re_register
    )
    return worker_id

  def _stop_server_and_worker(
      self,
      server: fault_injection.RunningWorkerServer | None,
      worker: Any,
      *,
      grace: float = 0.0,
      suppress_errors: bool = True,
      on_after_stop: Callable[[], None] | None = None,
  ) -> None:
    """Stops `server` first, invoking `worker.stop()` on its server loop."""
    if worker is None:
      if server is not None:
        server.stop(grace=grace)
      return

    stopped = [False]

    def _stop_worker() -> None:
      stopped[0] = True
      if suppress_errors:
        with contextlib.suppress(Exception):
          worker.stop()
      else:
        worker.stop()
      if on_after_stop is not None:
        on_after_stop()

    try:
      if server is not None:
        server.stop(grace=grace, on_after_stop_serving=_stop_worker)
    finally:
      if not stopped[0]:
        _stop_worker()

  def restart_worker(
      self,
      worker_id: str,
      *,
      same_port: bool = False,
      override: bool = True,
      re_register: bool = True,
  ) -> int:
    """Restarts a worker while detaching any prior telemetry slot."""
    old_server = self.servers.get(worker_id)
    if worker_id == "trainer_0":
      self._stop_server_and_worker(old_server, self.trainer_worker)
      new_reader = sdk_metrics_export.InMemoryMetricReader()
      new_provider = sdk_metrics.MeterProvider(metric_readers=[new_reader])
      with self._state_lock:
        self._trainer_reader = new_reader
        self._trainer_provider = new_provider
        self._all_providers.append(new_provider)
    else:
      with self._state_lock:
        old_slot = self._active_worker_slots.get(worker_id)
      try:
        self._stop_server_and_worker(
            old_server, self.rollout_workers.get(worker_id)
        )
      finally:
        with self._state_lock:
          if (
              old_slot is not None
              and self._active_worker_slots.get(worker_id) is old_slot
          ):
            del self._active_worker_slots[worker_id]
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
    """Removes a rollout worker via emulated SIGTERM or tombstoned hard-kill."""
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
    pre_stop_points = dict(otel_testing.collect_metrics(slot.reader))

    def _detach_slot(*, graceful: bool) -> None:
      with self._state_lock:
        if self._active_worker_slots.get(worker_id) is not slot:
          return
        del self._active_worker_slots[worker_id]
        if graceful:
          self._gracefully_stopped_instances.append(key)
        if stale_ttl_s > 0.0:
          self._frozen_stale.append(
              _FrozenStaleSnapshot(
                  expires_at_s=self._clock_fn() + stale_ttl_s,
                  points=pre_stop_points,
              )
          )

    post_stop_snapshot: MetricPoints | None = None
    if mode == "hard_kill":
      self.sandbox_ledger.tombstone_instance(worker_id, key[1])
      _detach_slot(graceful=False)
      server.stop(grace=0.0)
    else:
      post_stop_box: list[MetricPoints] = []
      graceful = False
      try:
        self._stop_server_and_worker(
            server,
            worker,
            grace=grace,
            suppress_errors=False,
            on_after_stop=lambda: post_stop_box.append(
                dict(otel_testing.collect_metrics(slot.reader))
            ),
        )
        post_stop_snapshot = post_stop_box[0]
        graceful = True
      finally:
        _detach_slot(graceful=graceful)

    return ScaleInResult(
        worker_id=worker_id,
        instance_id=key[1],
        mode=mode,
        pre_stop_snapshot=pre_stop_points,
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

  def read_worker_metrics(self, worker_id: str) -> MetricPoints:
    """Reads metrics strictly from `worker_id`'s current live instance."""
    with self._state_lock:
      slot = self._active_worker_slots[worker_id]
    return dict(otel_testing.collect_metrics(slot.reader))

  def read_metrics(
      self, *, now_s: float | None = None, include_stale: bool = True
  ) -> MetricPoints:
    """Collects and merges orchestrator, trainer, active, and stale readers."""
    now = self._clock_fn() if now_s is None else now_s
    with self._state_lock:
      trainer_reader = self._trainer_reader
      active_slots = list(self._active_worker_slots.values())
      if include_stale:
        stale_entries = [
            entry for entry in self._frozen_stale if entry.expires_at_s > now
        ]
        if now_s is None:
          self._frozen_stale = stale_entries
      else:
        stale_entries = []

    merged: MetricPoints = {}
    for reader in [self._orch_reader, trainer_reader] + [
        slot.reader for slot in active_slots
    ]:
      for name, pts in otel_testing.collect_metrics(reader).items():
        merged.setdefault(name, []).extend(pts)
    for entry in stale_entries:
      for name, pts in entry.points.items():
        merged.setdefault(name, []).extend(pts)
    return merged

  def wait_until_metric(
      self,
      predicate: Callable[[MetricPoints], bool],
      *,
      timeout: float = 10.0,
      poll_interval: float = 0.02,
      include_stale: bool = True,
      message: str | None = None,
  ) -> MetricPoints:
    """Polls `read_metrics()` until `predicate(points)` returns True."""
    deadline = time.monotonic() + timeout
    last_error: str | None = None
    while True:
      points = self.read_metrics(include_stale=include_stale)
      try:
        if predicate(points):
          return points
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
    if (
        expected_steps is not None
        and self.fake_trainer.step_count != expected_steps
    ):
      raise AssertionError(
          f"Expected trainer step_count={expected_steps}, got"
          f" {self.fake_trainer.step_count}."
      )
    if program is not None and program.dispatch_window is not None:
      dw = program.dispatch_window
      overlap = dw.committed_prompt_ids & dw.skipped_prompt_ids
      if overlap:
        raise AssertionError(
            f"Prompts in both committed and skipped sets: {overlap!r}."
        )
      if expected_steps is not None and dw.out_of_order_resume:
        expected_committed = expected_steps * dw.full_batch_size
        if len(dw.committed_prompt_ids) != expected_committed:
          raise AssertionError(
              f"Expected {expected_committed} committed prompts, got"
              f" {len(dw.committed_prompt_ids)}."
          )
    if expected_active is not None:
      active = otel_testing.single_value(
          self.read_metrics(include_stale=False),
          otel_registry.FT_FLEET_WORKERS_SPEC.name,
          status="active",
      )
      if active != float(expected_active):
        raise AssertionError(
            f"Expected active rollout workers={expected_active}, got {active}."
        )
    if expected_policy_version is not None:
      with self._state_lock:
        active_slots = dict(self._active_worker_slots)
      for info, _ in self.orchestrator.registry.targets(
          role=datatypes.Role.ROLLOUT,
          statuses=(worker_registry.AdmissionStatus.ACTIVE,),
      ):
        slot = active_slots.get(info.worker_id)
        if slot is None or slot.key[1] != info.instance_id:
          raise AssertionError(
              f"Active registry entry {(info.worker_id, info.instance_id)!r}"
              " mismatches live slot."
          )
        actual_version = slot.sampler.current_policy_version
        if actual_version != expected_policy_version:
          raise AssertionError(
              f"Active worker {info.worker_id!r} at"
              f" policy_version={actual_version}, expected"
              f" {expected_policy_version}."
          )
    if check_graceful_env_cleanup:
      with self._state_lock:
        graceful_instances = list(self._gracefully_stopped_instances)
      for wid, instance_id in graceful_instances:
        leaked = self.sandbox_ledger.open_leases_for(wid, instance_id)
        if leaked:
          raise AssertionError(
              f"Gracefully stopped worker {(wid, instance_id)!r} left"
              f" unclosed sandboxes: {leaked!r}."
          )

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

  def _cleanup_resources(self) -> None:
    with self._state_lock:
      providers = list(self._all_providers)
    tunix_registry.ENV_REGISTRY._registry.pop(  # pylint: disable=protected-access
        self._env_registry_name, None
    )
    for provider in providers:
      with contextlib.suppress(Exception):
        provider.shutdown()

  def close(self) -> None:
    """Releases all gates, shuts down orchestrator/servers/providers cleanly."""
    with self._state_lock:
      if self._closed:
        return
      self._closed = True
      samplers = list(self._all_samplers)
    self._env_controller.release_all_gates()
    trainer_gate = (
        self.fake_trainer.fwd_bwd_gate
        if hasattr(self, "fake_trainer")
        else self._trainer_fwd_bwd_gate
    )
    if isinstance(trainer_gate, fault_injection.FaultGate):
      trainer_gate.release()
    for sampler in samplers:
      sample_gate = sampler.sample_gate
      if isinstance(sample_gate, fault_injection.FaultGate):
        sample_gate.release()
      for gate in getattr(sample_gate, "gates", ()):
        gate.release()
    try:
      super().close()
    finally:
      self._cleanup_resources()
