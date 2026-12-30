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

"""Test-only single-machine real-gRPC cluster harness for Tunix Orchestrator."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import contextlib
import dataclasses
import pickle
import threading
from typing import Any, Self, TYPE_CHECKING

from tunix.rl import rl_program
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import orchestrator
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import rollout_worker as rollout_worker_lib
from tunix.rl.infra.worker import trainer_worker as trainer_worker_lib
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests.rl import fault_injection
from tunix.tests.rl import test_utils
from tunix.trajectory import base_store

if TYPE_CHECKING:
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top


class RecordingFaultHandler(weight_sync.WeightSyncHandler):
  """Recording WeightSyncHandler supporting fault injection and call inspection."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self.registered_work_units: list[weight_sync.WorkUnitMetadata] = []
    self.transfers: list[
        tuple[
            list[weight_sync.WorkUnitId],
            list[weight_sync.WorkUnitId],
            str,
        ]
    ] = []
    self.transfer_gate: fault_injection.FaultGate | None = None
    self.fail_on_transfer: Exception | None = None

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    """Transport mode reported for coordinator telemetry."""
    return weight_sync.WeightSyncMode.IN_MEMORY

  def register_work_unit(self, metadata: weight_sync.WorkUnitMetadata) -> None:
    """Registers a single work unit as called by WeightSyncCoordinator."""
    with self._lock:
      self.registered_work_units.append(metadata)

  def transfer(
      self,
      src_units: Sequence[weight_sync.WorkUnitId],
      dst_units: Sequence[weight_sync.WorkUnitId],
      req_id: str | None = None,
      generation: int | None = None,
      timeout_s: float | None = None,
  ) -> weight_sync.TransferResult:
    """Moves weights and records the transfer call under lock."""
    del generation
    with self._lock:
      self.transfers.append((list(src_units), list(dst_units), req_id or ""))

    if self.transfer_gate is not None:
      self.transfer_gate.wait_sync(
          timeout=timeout_s if timeout_s is not None else 30.0
      )

    if self.fail_on_transfer is not None:
      raise self.fail_on_transfer

    return weight_sync.TransferResult(req_id=req_id or "", success=True)


class _DaemonFuture(concurrent.futures.Future[Any]):
  """A Future executed on a dedicated daemon thread so hung tasks don't block teardown."""

  def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    super().__init__()
    self._thread = threading.Thread(
        target=self._worker,
        args=(fn, args, kwargs),
        daemon=True,
        name="orchestrator-daemon-runner",
    )
    self._thread.start()

  def _worker(
      self,
      fn: Callable[..., Any],
      args: tuple[Any, ...],
      kwargs: dict[str, Any],
  ) -> None:
    try:
      res = fn(*args, **kwargs)
      self.set_result(res)
    except BaseException as e:
      self.set_exception(e)


_VALID_CHIP_SERVICE_TYPES = frozenset({"trainer", "rollout"})


class FakeClusterHarness:
  """Single-machine distributed cluster testbed with real gRPC servers."""

  def __init__(
      self,
      *,
      num_rollout_workers: int = 2,
      weight_sync_mode: str | None = None,
      weight_sync_handler: weight_sync.WeightSyncHandler | None = None,
      weight_sync_timeouts: weight_sync_coordinator.PhaseTimeouts | None = None,
      rpc_timeout_s: float = 30.0,
      poll_retry_budget_s: float = 30.0,
      fault_tolerance_config: datatypes.FaultToleranceConfig | None = None,
      enable_bulk_transport: bool = False,
      partial_rollout: bool = False,
      drain_timeout_s: float = 5.0,
      max_concurrency: int = 8,
      compile_error_workers: set[str] | None = None,
      routed_experts_shape_spec: tuple[int, int] | None = None,
      return_routed_experts: bool = False,
      min_turns: int = 0,
      routed_experts_encode_mode: datatypes.RoutedExpertsEncodeMode = "auto",
      routed_experts_num_experts: int | None = None,
      rollout_max_prompt_length: int = 32,
      response_tokens_per_turn: int | None = None,
      otel_meter_provider: otel_api_types.MeterProvider | None = None,
      allocated_chips_by_role: Mapping[str, int] | None = None,
      trajectory_store: base_store.TrajectoryStore[Any] | None = None,
      run_id: str | None = None,
      env_name: str = "mock_env",
      env_config: dict[str, Any] | None = None,
  ) -> None:
    self.num_rollout_workers = num_rollout_workers
    self.weight_sync_mode = weight_sync_mode
    if (
        weight_sync_handler is None
        and weight_sync_mode != weight_sync.WeightSyncMode.NONE.value
    ):
      weight_sync_handler = weight_sync_coordinator.NullHandler()
    self.weight_sync_handler = weight_sync_handler
    self.weight_sync_timeouts = weight_sync_timeouts
    self.rpc_timeout_s = rpc_timeout_s
    self.poll_retry_budget_s = poll_retry_budget_s
    if fault_tolerance_config is None:
      self.fault_tolerance_config = datatypes.FaultToleranceConfig(
          poll_retry_budget_s=self.poll_retry_budget_s
      )
    elif fault_tolerance_config.poll_retry_budget_s is None:
      self.fault_tolerance_config = dataclasses.replace(
          fault_tolerance_config,
          poll_retry_budget_s=self.poll_retry_budget_s,
      )
    else:
      self.fault_tolerance_config = fault_tolerance_config
      self.poll_retry_budget_s = fault_tolerance_config.poll_retry_budget_s
    self.enable_bulk_transport = enable_bulk_transport
    self.partial_rollout = partial_rollout
    self.drain_timeout_s = drain_timeout_s
    self.max_concurrency = max_concurrency
    self.compile_error_workers = compile_error_workers or set()
    self.routed_experts_shape_spec = routed_experts_shape_spec
    self.return_routed_experts = return_routed_experts
    self.min_turns = min_turns
    self.rollout_temperature = 1.0
    self.routed_experts_encode_mode: datatypes.RoutedExpertsEncodeMode = (
        routed_experts_encode_mode
    )
    self.routed_experts_num_experts = routed_experts_num_experts
    self.rollout_max_prompt_length = rollout_max_prompt_length
    self.response_tokens_per_turn = response_tokens_per_turn
    self._otel_meter_provider = otel_meter_provider
    chips_map = dict(allocated_chips_by_role or {})
    unknown_roles = chips_map.keys() - _VALID_CHIP_SERVICE_TYPES
    if unknown_roles:
      raise ValueError(
          "allocated_chips_by_role keys must be in"
          f" {sorted(_VALID_CHIP_SERVICE_TYPES)}, got {sorted(unknown_roles)}."
      )
    self.allocated_chips_by_role: dict[str, int] = {
        role: datatypes.validate_allocated_chips(chips)
        for role, chips in chips_map.items()
    }
    self.trajectory_store = trajectory_store
    self.run_id = run_id
    self.env_name = env_name
    self.env_config = dict(env_config or {})

    self.injector = fault_injection.FaultInjector()
    self._extra_orchestrators: list[orchestrator.ClusterOrchestrator] = []
    self.orchestrator = self._build_orchestrator()

    self.servers: dict[str, fault_injection.RunningWorkerServer] = {}
    self.rollout_workers: dict[str, rollout_worker_lib.RolloutWorker] = {}
    self.samplers: dict[str, test_utils.MockBaseSamplerImpl] = {}

    try:
      # Bring up 1 TrainerWorker
      self._create_and_register_trainer_worker("trainer_0", override=False)

      # Bring up num_rollout_workers RolloutWorkers
      for i in range(num_rollout_workers):
        wid = f"rollout_{i}"
        self._create_and_register_rollout_worker(wid, override=False)
    except BaseException:
      self.close()
      raise

  def _build_orchestrator(self) -> orchestrator.ClusterOrchestrator:
    """Constructs a `ClusterOrchestrator` using this harness's config."""
    return orchestrator.ClusterOrchestrator(
        weight_sync_mode=self.weight_sync_mode,
        weight_sync_handler=self.weight_sync_handler,
        weight_sync_timeouts=self.weight_sync_timeouts,
        fault_tolerance_config=self.fault_tolerance_config,
        otel_meter_provider=self._otel_meter_provider,
        trajectory_store=self.trajectory_store,
        run_id=self.run_id,
    )

  def _register_worker_handle(
      self,
      registry: orchestrator.worker_registry.WorkerRegistry,
      worker_id: str,
      instance_id: str,
      service_type: str,
      port: int,
  ) -> datatypes.WorkerInfo:
    """Registers a worker handle with canonical role, chips, and instance fencing."""
    role = (
        datatypes.Role.ACTOR
        if service_type == "trainer"
        else datatypes.Role.ROLLOUT
    )
    resources: dict[str, Any] = {"address": f"localhost:{port}"}
    allocated_chips = self.allocated_chips_by_role.get(service_type)
    if allocated_chips is not None:
      resources[datatypes.ALLOCATED_CHIPS_METADATA_KEY] = allocated_chips
    return registry.register_handle(
        worker_id=worker_id,
        roles=[role],
        handle=remote_execution.ActorHandle.from_address(
            f"grpc://localhost:{port}",
            rpc_timeout_s=self.rpc_timeout_s,
            expected_instance_id=instance_id or None,
        ),
        instance_id=instance_id,
        resources=resources,
        override=True,
    )

  def spawn_orchestrator(
      self, *, replace: bool = False
  ) -> orchestrator.ClusterOrchestrator:
    """Spawns a new orchestrator bound to all existing worker servers.

    Tracks all spawned orchestrators so `close()` shuts every instance down
    cleanly without leaking threads or gRPC channels.

    Args:
      replace: When True, swaps `self.orchestrator` to the newly spawned
        orchestrator while retaining the prior one for teardown in `close()`.

    Returns:
      The newly created `ClusterOrchestrator` with all live workers registered.
    """
    new_orch = self._build_orchestrator()
    for wid, running_server in self.servers.items():
      if wid == "trainer_0":
        svc = "trainer"
        inst = self.trainer_worker.instance_id
      else:
        svc = "rollout"
        inst = self.rollout_workers[wid].instance_id
      self._register_worker_handle(
          new_orch.registry, wid, inst, svc, running_server.bound_port
      )
    if replace:
      self._extra_orchestrators.append(self.orchestrator)
      self.orchestrator = new_orch
    else:
      self._extra_orchestrators.append(new_orch)
    return new_orch

  def _fake_trainer_kwargs(self) -> dict[str, Any]:
    """Returns optional keyword arguments for `FakeTrainer`."""
    return {}

  def _trainer_worker_kwargs(self) -> dict[str, Any]:
    """Returns optional keyword arguments for `TrainerWorker`."""
    return {}

  def _build_rollout_worker(
      self,
      wid: str,
      sampler: test_utils.MockBaseSamplerImpl,
      config: rollout_worker_lib.RolloutConfig,
  ) -> rollout_worker_lib.RolloutWorker:
    """Constructs a `RolloutWorker` for `wid`."""
    return rollout_worker_lib.RolloutWorker(
        worker_id=wid,
        sampler=sampler,
        env_name=self.env_name,
        agent_name="mock_agent",
        env_config=self.env_config,
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=config,
        max_concurrency=self.max_concurrency,
        trajectory_store=self.trajectory_store,
    )

  def _start_and_register_worker_server(
      self,
      wid: str,
      worker: (
          trainer_worker_lib.TrainerWorker | rollout_worker_lib.RolloutWorker
      ),
      service_type: str,
      port: int,
      *,
      override: bool,
      re_register: bool,
  ) -> int:
    """Starts the fault-injecting gRPC server for `worker` and registers it."""
    server = fault_injection.FaultInjectingServer(
        worker,
        worker_id=wid,
        injector=self.injector,
        enable_bulk_transport=self.enable_bulk_transport,
    )
    running_server = fault_injection.RunningWorkerServer(server, port=port)
    bound_port = running_server.start()
    self.servers[wid] = running_server
    if re_register:
      self.register_worker_from_discovery(
          wid,
          worker.instance_id,
          service_type,
          bound_port,
          override=override,
      )
    return bound_port

  def _create_and_register_trainer_worker(
      self,
      wid: str = "trainer_0",
      port: int = 0,
      *,
      override: bool = False,
      re_register: bool = True,
  ) -> int:
    self.fake_trainer = test_utils.FakeTrainer(
        trainer_id=wid,
        compile_error=(
            RuntimeError(f"Simulated compile failure for {wid}")
            if wid in self.compile_error_workers
            else None
        ),
        routed_experts_shape_spec=self.routed_experts_shape_spec,
        num_experts=self.routed_experts_num_experts or 64,
        **self._fake_trainer_kwargs(),
    )
    self.trainer_worker = trainer_worker_lib.TrainerWorker(
        lambda: self.fake_trainer,
        worker_id=wid,
        **self._trainer_worker_kwargs(),
    )
    return self._start_and_register_worker_server(
        wid,
        self.trainer_worker,
        "trainer",
        port,
        override=override,
        re_register=re_register,
    )

  def _create_and_register_rollout_worker(
      self,
      wid: str,
      port: int = 0,
      *,
      override: bool = False,
      re_register: bool = True,
  ) -> int:
    config = rollout_worker_lib.RolloutConfig(
        temperature=self.rollout_temperature,
        return_logprobs=True,
        partial_rollout=self.partial_rollout,
        drain_timeout_s=self.drain_timeout_s,
        max_prompt_length=self.rollout_max_prompt_length,
        return_routed_experts=self.return_routed_experts,
        routed_experts_encode_mode=self.routed_experts_encode_mode,
        routed_experts_num_experts=self.routed_experts_num_experts,
    )
    sampler = test_utils.MockBaseSamplerImpl(
        sampler_name=wid,
        default_delay=0.0,
        server_id=wid,
        routed_experts_shape_spec=self.routed_experts_shape_spec,
        num_experts=self.routed_experts_num_experts or 64,
        response_tokens_per_turn=(
            self.response_tokens_per_turn
            if self.response_tokens_per_turn is not None
            else 2
        ),
        min_turns=self.min_turns,
        config=config,
    )
    self.samplers[wid] = sampler
    worker = self._build_rollout_worker(wid, sampler, config)
    self.rollout_workers[wid] = worker
    return self._start_and_register_worker_server(
        wid,
        worker,
        "rollout",
        port,
        override=override,
        re_register=re_register,
    )

  def register_worker_from_discovery(
      self,
      worker_id: str,
      instance_id: str,
      service_type: str,
      port: int,
      override: bool = False,
  ) -> datatypes.WorkerInfo:
    """Encodes discovery metadata and registers worker with WorkerRegistry."""
    allocated_chips = self.allocated_chips_by_role.get(service_type)
    payload: dict[str, Any] = {
        "service_type": service_type,
        "service_port": port,
        "worker_id": worker_id,
        "instance_id": instance_id,
    }
    if allocated_chips is not None:
      payload[datatypes.ALLOCATED_CHIPS_METADATA_KEY] = allocated_chips
    metadata = pickle.dumps(payload)
    if override:
      return self._register_worker_handle(
          self.orchestrator.registry,
          worker_id,
          instance_id,
          service_type,
          port,
      )
    return self.orchestrator.registry.register_from_hostname(
        "localhost",
        port,
        metadata,
        rpc_timeout_s=self.rpc_timeout_s,
    )

  def stop_worker_server(self, worker_id: str, grace: float = 0.0) -> None:
    """Stops the background RunningWorkerServer for a worker."""
    server = self.servers.get(worker_id)
    if server is not None:
      server.stop(grace=grace)

  def restart_worker(
      self,
      worker_id: str,
      *,
      same_port: bool = False,
      override: bool = True,
      re_register: bool = True,
  ) -> int:
    """Restarts a worker with fresh instance and server, optionally re-registering."""
    old_server = self.servers[worker_id]
    old_port = old_server.bound_port
    old_server.stop(grace=0.0)
    target_port = old_port if same_port else 0

    if worker_id == "trainer_0":
      return self._create_and_register_trainer_worker(
          worker_id,
          port=target_port,
          override=override,
          re_register=re_register,
      )
    else:
      return self._create_and_register_rollout_worker(
          worker_id,
          port=target_port,
          override=override,
          re_register=re_register,
      )

  def build_prompts(self, num_prompts: int = 2) -> list[dict[str, Any]]:
    """Builds synthetic prompt payloads for testing."""
    return [
        {
            "prompt": f"Prompt {i}",
            "prompt_id": f"prompt_{i}",
        }
        for i in range(num_prompts)
    ]

  def build_program(
      self,
      *,
      num_prompts: int = 2,
      max_steps: int = 1,
      num_generations: int = 2,
      mini_batch_size: int = 2,
      batch_size: int | None = None,
      max_staleness: int = 0,
      sync_weights: bool = True,
      precompile_trainer: bool = False,
      assembler_type: str = "padded",
      group_order: (
          rl_program.GroupOrder | str
      ) = rl_program.GroupOrder.TRAJECTORY_COMPLETION,
      prompts: Sequence[dict[str, Any]] | None = None,
      reward_fns: Sequence[Callable[..., Any]] | None = None,
      on_step_begin: Callable[[int], None] | None = None,
      on_step_end: Callable[[int, Any], None] | None = None,
  ) -> rl_program.StandardRLProgram:
    """Builds a StandardRLProgram wired to GRPO and batch assemblers."""
    algo_cfg = algorithm_config.GRPOConfig(
        num_generations=num_generations,
        epsilon=0.2,
        beta=0.0,
        routed_experts_encode_mode=self.routed_experts_encode_mode,
        routed_experts_num_experts=self.routed_experts_num_experts,
    )
    max_packed_len = max(64, self.rollout_max_prompt_length + 32)
    batch_cfg = batch_assembly.BatchConfig(
        mini_batch_size=mini_batch_size,
        train_micro_batch_size=1,
        max_seq_tokens_per_device=max_packed_len,
        max_prompt_length=self.rollout_max_prompt_length,
        max_response_length=32,
    )
    effective_batch_size = (
        batch_size if batch_size is not None else mini_batch_size
    )
    if assembler_type == "packed":
      assembler: batch_assembly.BatchAssembler = (
          batch_assembly.SequencePackedBatchAssembler(
              batch_size=effective_batch_size,
              num_generations=num_generations,
              mini_batch_size=mini_batch_size,
              max_packed_len=max_packed_len,
              pad_id=0,
          )
      )
    else:
      assembler = batch_assembly.PaddedBatchAssembler(
          batch_size=effective_batch_size,
          max_prompt_length=self.rollout_max_prompt_length,
          max_response_length=32,
          pad_id=0,
          num_generations=num_generations,
          mini_batch_size=mini_batch_size,
      )

    if reward_fns is None:
      reward_fns = [
          lambda prompts, completions, group_index, **kwargs: [
              1.0 if g % 2 == 0 else -1.0 for g in group_index
          ]
      ]

    dataset = (
        prompts
        if prompts is not None
        else self.build_prompts(num_prompts=num_prompts)
    )
    return rl_program.StandardRLProgram(
        algo_config=algo_cfg,
        dataset=dataset,
        max_steps=max_steps,
        reward_fns=reward_fns,
        assembler=assembler,
        batch_config=batch_cfg,
        rollout_temperature=self.rollout_temperature,
        rollout_returns_routed_experts=self.return_routed_experts,
        max_staleness=max_staleness,
        sync_weights=sync_weights,
        precompile_trainer=precompile_trainer,
        trajectory_store=self.trajectory_store,
        group_order=group_order,
        on_step_begin=on_step_begin,
        on_step_end=on_step_end,
        otel_meter_provider=self._otel_meter_provider,
    )

  def start_program(
      self, program: rl_program.StandardRLProgram, *, bring_up: bool = True
  ) -> concurrent.futures.Future[None]:
    """Starts orchestrator program execution in a background daemon thread."""
    return _DaemonFuture(self.orchestrator.run, program, bring_up=bring_up)

  def close(self) -> None:
    """Strict teardown releasing gates, closing orchestrator, and stopping servers."""
    # Step 1: Release all gates so no worker or orchestrator is blocked on FaultGate
    self.injector.release_all_gates()
    if (
        isinstance(self.weight_sync_handler, RecordingFaultHandler)
        and self.weight_sync_handler.transfer_gate is not None
    ):
      self.weight_sync_handler.transfer_gate.release()

    # Step 2: Shutdown orchestrator(s) & registries
    for orch in (self.orchestrator, *self._extra_orchestrators):
      with contextlib.suppress(Exception):
        orch.shutdown()
      with contextlib.suppress(Exception):
        orch.registry.close()

    # Step 3: Stop all running worker servers
    for server in self.servers.values():
      with contextlib.suppress(Exception):
        server.stop(grace=0.1)

  def __enter__(self) -> Self:
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    self.close()
