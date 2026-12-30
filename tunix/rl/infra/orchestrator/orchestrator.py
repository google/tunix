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

"""Cluster Infrastructure Coordinator (orchestrator.py) following Orchestrator V2.

Supervises WorkerRegistry, LifecycleDriver, HealthMonitor, and StartupValidator.
Provides supervised RL program execution (`run`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import signal
import threading
import types
from typing import Any, TYPE_CHECKING

from absl import logging
from tunix.rl import rl_program
from tunix.rl.common import datatypes
from tunix.rl.common import otel_metrics
from tunix.rl.common import timeouts
from tunix.rl.infra.orchestrator import distributed_rl_engine
from tunix.rl.infra.orchestrator import fault_tolerance_manager as fault_tolerance_manager_lib
from tunix.rl.infra.orchestrator import health_monitor
from tunix.rl.infra.orchestrator import lifecycle
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import trajectory_store as trajectory_store_lib

if TYPE_CHECKING:
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top


def _safe_store_config(
    store: trajectory_client.TrajectoryStore[Any],
    *,
    redacted: bool = False,
) -> dict[str, Any] | None:
  """Returns store config (redacted or raw), or None if unserializable."""
  try:
    return store.to_redacted_config() if redacted else store.to_config()
  except (ValueError, NotImplementedError):
    return None


def _resolve_trajectory_store_and_run_id(
    trajectory_store: trajectory_client.TrajectoryStore[Any] | None,
    trajectory_store_config: Mapping[str, Any] | None,
    run_id: str | None,
) -> tuple[trajectory_client.TrajectoryStore[Any] | None, str]:
  """Validates store DI vs config and resolves the single canonical `run_id`."""
  if trajectory_store is not None and trajectory_store_config is not None:
    raise ValueError(
        "Pass either trajectory_store or trajectory_store_config, not both."
    )
  raw_store_run_id: Any = None
  if trajectory_store_config is not None:
    raw_store_run_id = trajectory_store_config.get("run_id")
  elif trajectory_store is not None:
    cfg = _safe_store_config(trajectory_store)
    if cfg is not None:
      raw_store_run_id = cfg.get("run_id")
    else:
      raw_store_run_id = getattr(
          trajectory_store,
          "run_id",
          getattr(trajectory_store, "_run_id", None),
      )
  configured_run_id: str | None = None
  if isinstance(raw_store_run_id, str) and raw_store_run_id:
    configured_run_id = raw_store_run_id
  if (
      run_id is not None
      and configured_run_id is not None
      and run_id != configured_run_id
  ):
    raise ValueError(
        f"Conflicting run_id={run_id!r} and store run_id={configured_run_id!r}."
    )
  resolved_run_id = (
      run_id if run_id is not None else (configured_run_id or "default")
  )
  if trajectory_store is not None:
    resolved_store = trajectory_store
  else:
    resolved_store = trajectory_store_lib.TunixTrajectoryStore.from_config(
        trajectory_store_config
    )
  return resolved_store, resolved_run_id


class ClusterOrchestrator:
  """Supervises cluster hardware, health monitoring, and program execution."""

  def __init__(
      self,
      config: Any = None,
      registry: worker_registry.WorkerRegistry | None = None,
      lifecycle_driver: lifecycle.LifecycleDriver | None = None,
      monitor: health_monitor.HealthMonitor | None = None,
      weight_sync_mode: str | weight_sync.WeightSyncMode | None = None,
      trajectory_store_config: Mapping[str, Any] | None = None,
      weight_sync_timeouts: weight_sync_coordinator.PhaseTimeouts | None = None,
      fault_tolerance_config: datatypes.FaultToleranceConfig | None = None,
      weight_sync_handler: weight_sync.WeightSyncHandler | None = None,
      weight_sync_auto_h2d: bool = True,
      weight_sync_delta_full_round_interval: int | None = None,
      weight_sync_align_trainer_sharding: bool = False,
      weight_sync_replicate_max_bytes: int | None = None,
      otel_meter_provider: otel_api_types.MeterProvider | None = None,
      trajectory_store: trajectory_client.TrajectoryStore[Any] | None = None,
      run_id: str | None = None,
      max_total_attempts: int | None = None,
  ):
    """Initializes ClusterOrchestrator.

    Args:
      config: Orchestrator configuration.
      registry: Worker registry to use; one is created if omitted.
      lifecycle_driver: Lifecycle driver to use; one is created if omitted.
      monitor: Health monitor to use; one is created if omitted.
      weight_sync_mode: Weight sync mode, if any.
      trajectory_store_config: Trajectory Store configuration for this process,
        or None to run without a store. See
        `client.TrajectoryStore.from_config`. Pass the same config to every
        process in the run: for the file backend it is the shared root_dir and
        run_id that will make the workers' writes visible to this process's
        reads once read/write wiring is connected.
      weight_sync_timeouts: Per-phase deadlines forwarded to
        `WeightSyncCoordinator`, or None to use `PhaseTimeouts()` defaults.
      fault_tolerance_config: Fault-tolerance configuration for the
        `FaultToleranceManager`, or None to use `FaultToleranceConfig()`
        defaults.
      weight_sync_handler: Optional explicit WeightSyncHandler instance for DI.
      weight_sync_auto_h2d: Whether Raiden destinations pipeline incoming
        transfers directly to device HBM (True, default) or buffer in host
        staging DRAM so H2H transfer overlaps with rollout generation before
        `pre_weight_sync` (`WeightSyncCoordinator`'s `auto_h2d=False` mode).
      weight_sync_delta_full_round_interval: None (default) leaves delta weight
        sync off. Otherwise a positive integer forwarded to
        `WeightSyncCoordinator` as `delta_full_round_interval`.
      weight_sync_align_trainer_sharding: Whether to align trainer converted
        weight shardings to rollout mesh shapes over trainer ICI before round 0.
      weight_sync_replicate_max_bytes: Optional global tensor byte threshold
        override below which trainer ICI alignment leaves unused trainer mesh
        axes replicated. When None (default), defers to the trainer backend's
        default threshold.
      otel_meter_provider: Optional OpenTelemetry `MeterProvider` override for
        testing; forwarded to `ClusterOtelMetrics` and `WeightSyncCoordinator`,
        defaulting to the global `MeterProvider` when None.
      trajectory_store: Optional explicit `TrajectoryStore` instance for DI;
        when None, built from `trajectory_store_config`.
      run_id: Run identifier used for run-level `orch_epoch` allocation.
      max_total_attempts: Optional cross-restart attempt cap per trajectory.
    """
    if weight_sync_delta_full_round_interval is not None and (
        isinstance(weight_sync_delta_full_round_interval, bool)
        or not isinstance(weight_sync_delta_full_round_interval, int)
        or weight_sync_delta_full_round_interval < 1
    ):
      raise ValueError(
          "weight_sync_delta_full_round_interval must be a positive int or"
          f" None, got {weight_sync_delta_full_round_interval!r}."
      )
    if not isinstance(weight_sync_align_trainer_sharding, bool):
      raise TypeError(
          "weight_sync_align_trainer_sharding must be a bool, got"
          f" {type(weight_sync_align_trainer_sharding).__name__}."
      )
    validated_replicate_max_bytes = (
        weight_sync_coordinator.validate_align_replicate_max_bytes(
            weight_sync_replicate_max_bytes,
            name="weight_sync_replicate_max_bytes",
        )
    )
    if weight_sync_mode is None:
      normalized_weight_sync_mode: str | None = None
    elif isinstance(weight_sync_mode, weight_sync.WeightSyncMode):
      normalized_weight_sync_mode = weight_sync_mode.value.lower()
    elif isinstance(weight_sync_mode, str):
      normalized_weight_sync_mode = weight_sync_mode.lower()
    else:
      raise TypeError(
          "weight_sync_mode must be a str, WeightSyncMode, or None, got"
          f" {type(weight_sync_mode).__name__}."
      )
    self.config = config
    self.registry = (
        registry if registry is not None else worker_registry.WorkerRegistry()
    )
    self.lifecycle_driver = lifecycle_driver or lifecycle.LifecycleDriver(
        self.registry,
        verify_fn=self._verify_rollout_workers,
    )
    self.fault_tolerance_manager = (
        fault_tolerance_manager_lib.FaultToleranceManager(
            self.registry,
            config=fault_tolerance_config,
            lifecycle_driver=self.lifecycle_driver,
        )
    )
    self.monitor = monitor or health_monitor.HealthMonitor(self.registry)
    self.engine: distributed_rl_engine.DistributedRLEngine | None = None
    self._precompiled_trainers: set[remote_execution.ActorHandle] = set()
    self._weight_sync_mode = normalized_weight_sync_mode
    self._weight_sync_timeouts = weight_sync_timeouts
    self._weight_sync_handler = weight_sync_handler
    self._weight_sync_auto_h2d = weight_sync_auto_h2d
    self._weight_sync_delta_full_round_interval = (
        weight_sync_delta_full_round_interval
    )
    self._weight_sync_align_trainer_sharding = (
        weight_sync_align_trainer_sharding
    )
    self._weight_sync_replicate_max_bytes = validated_replicate_max_bytes
    self._otel_meter_provider = otel_meter_provider
    # The sole construction site for this process's Trajectory Store: one
    # ClusterOrchestrator exists per orchestrator process, so building it
    # here — once, in __init__ — is the whole guard. Its lifetime is meant
    # to span the process, not any one run() call, so it is public
    # (`self.trajectory_store`, not `_trajectory_store`) for a caller to
    # thread into whatever RLProgram it constructs; see StandardRLProgram's
    # `trajectory_store` argument.
    # TODO(sizhi): Wire active trajectory reads/writes between
    # orchestrator/program and rollout workers in follow-up CLs.
    self.trajectory_store, self._run_id = _resolve_trajectory_store_and_run_id(
        trajectory_store, trajectory_store_config, run_id
    )
    self._max_total_attempts = max_total_attempts
    if self.trajectory_store is not None:
      redacted_cfg = _safe_store_config(self.trajectory_store, redacted=True)
      # Logged so a config mismatch between this process and its workers is one
      # grep away.
      logging.info(
          "[trajectory-store] orchestrator built %s",
          redacted_cfg
          if redacted_cfg is not None
          else f"<unserializable {type(self.trajectory_store).__name__}>",
      )
    # Register OTel observable gauges last so an earlier __init__ failure
    # (for example, invalid trajectory_store_config) never leaks a callback
    # onto the global MeterProvider.
    self._cluster_otel_metrics = self._init_otel_metrics()

  def _init_otel_metrics(self) -> otel_metrics.ClusterOtelMetrics:
    """Registers cluster-level OTel observable gauges."""

    def _live_ft_metrics() -> Mapping[str, float]:
      # Invoked from OTel's `PeriodicExportingMetricReader` daemon thread
      # concurrently with the orchestrator asyncio event loop.
      # `FaultToleranceManager` and `LifecycleDriver` guard multi-writer
      # counters with locks; `TaskSession` counters and
      # `DistributedRLEngine._evicted_release_skips_total` have a single
      # asyncio-thread writer and rely on atomic `int` attribute reads under
      # CPython's GIL.
      if self.engine is not None:
        return self.engine.fault_tolerance_metrics()
      return {
          **self.fault_tolerance_manager.metrics(),
          "ft/rollout/evicted_release_skips_total": 0.0,
      }

    def _live_worker_chips() -> list[otel_metrics.WorkerChipReading]:
      return [
          (
              info.roles,
              status.value,
              info.resources.get(datatypes.ALLOCATED_CHIPS_METADATA_KEY),
          )
          for info, _, status in self.registry.targets_with_status(
              statuses=None
          )
      ]

    return otel_metrics.ClusterOtelMetrics(
        ft_metrics_fn=_live_ft_metrics,
        worker_chips_fn=_live_worker_chips,
        meter_provider=self._otel_meter_provider,
    )

  @property
  def _weight_sync_enabled(self) -> bool:
    return self._weight_sync_handler is not None or (
        self._weight_sync_mode not in (None, "none")
    )

  @property
  def health_monitor(self) -> health_monitor.HealthMonitor:
    """Convenience alias for self.monitor."""
    return self.monitor

  def __enter__(self) -> "ClusterOrchestrator":
    """Interactive context manager bring-up.

    Calls `bring_up_workers()` without `trainer_setup`. For AOT trainer
    precompilation, pass `trainer_setup=program.trainer_setup()` to
    `bring_up_workers()` or call `run(program, bring_up=True)` directly.
    """
    self.bring_up_workers()
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    if exc_type is not None:
      try:
        self.shutdown(abort=True)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception(
            "Best-effort shutdown(abort=True) also failed after primary error."
        )
    else:
      self.shutdown()

  def bring_up_workers(
      self,
      dummy_data: Any = None,
      *,
      trainer_setup: rl_engine_interface.TrainerSetup | None = None,
  ) -> None:
    """Brings up registered workers and enables late rollout registration.

    Rollout workers that register afterwards are brought up in the background
    and staged in `PENDING_WEIGHT_SYNC` until the next weight sync (or promoted
    directly to `ACTIVE` when weight sync is disabled).

    Args:
      dummy_data: Default dummy data passed to worker `compile` RPCs.
      trainer_setup: Optional actor trainer loss configuration and dummy
        precompile layout. When provided, actor workers are configured after
        `initialize()` and rollout verification, before `compile`, and compiled
        with `trainer_setup.compile_dummy` (overriding `dummy_data` for
        `Role.ACTOR`, including explicit `None`).
    """
    logging.info(
        "Bringing up %d registered worker(s)...",
        len(self.registry),
    )
    configured_trainers: dict[
        remote_execution.ActorHandle, rl_engine_interface.TrainerSetup
    ] = {}
    precompiled_handles: set[remote_execution.ActorHandle] = set()
    if trainer_setup is not None:

      def _pre_compile(
          targets: Sequence[lifecycle.WorkerTarget],
      ) -> dict[str, Any]:
        per_worker_dummy: dict[str, Any] = {}
        for info, handle in targets:
          if datatypes.Role.ACTOR.value not in info.roles:
            continue
          distributed_rl_engine.configure_trainer_handle(handle, trainer_setup)
          configured_trainers[handle] = trainer_setup
          if trainer_setup.compile_dummy is not None:
            precompiled_handles.add(handle)
          per_worker_dummy[info.worker_id] = trainer_setup.compile_dummy
        return per_worker_dummy

      self.lifecycle_driver.bring_up(dummy_data, pre_compile_fn=_pre_compile)
    else:
      self.lifecycle_driver.bring_up(dummy_data)
    self._precompiled_trainers.update(precompiled_handles)
    self.lifecycle_driver.enable_late_registration(
        require_weight_sync=self._weight_sync_enabled
    )
    if self.engine is None:
      self.engine = self._create_engine(configured_trainers=configured_trainers)
    elif configured_trainers:
      self.engine.record_configured_trainers(configured_trainers)
    logging.info("All workers brought up successfully.")

  def _verify_rollout_workers(
      self, infos: Sequence[datatypes.WorkerInfo]
  ) -> None:
    """Verifies rollout workers' trajectory store and weight sync timeout configs."""
    rollout_infos = [
        info for info in infos if datatypes.Role.ROLLOUT.value in info.roles
    ]
    self._verify_rollout_trajectory_store_configs(rollout_infos)
    self._verify_rollout_weight_sync_timeouts(rollout_infos)

  def _verify_rollout_trajectory_store_configs(
      self, infos: Sequence[datatypes.WorkerInfo]
  ) -> None:
    """Verifies that rollout workers match the orchestrator's TrajectoryStore config."""
    expected_config = (
        _safe_store_config(self.trajectory_store)
        if self.trajectory_store is not None
        else None
    )
    for info in infos:
      worker_config = info.resources.get("trajectory_store_config")
      if worker_config != expected_config:
        raise ValueError(
            f"Rollout worker {info.worker_id!r} trajectory_store_config "
            f"{worker_config!r} does not match orchestrator "
            f"trajectory_store_config {expected_config!r}."
        )

  def _verify_rollout_weight_sync_timeouts(
      self, infos: Sequence[datatypes.WorkerInfo]
  ) -> None:
    """Verifies that Coordinator `PhaseTimeouts.pre` covers each rollout worker's soft drain window."""
    if not self._weight_sync_enabled:
      return
    timeouts_cfg = (
        self._weight_sync_timeouts or weight_sync_coordinator.PhaseTimeouts()
    )
    for info in infos:
      for key in ("partial_rollout", "drain_timeout_s"):
        if key not in info.resources:
          raise ValueError(
              f"Rollout worker {info.worker_id!r} is missing required resource"
              f" key {key!r} in info.resources (present keys:"
              f" {sorted(info.resources)!r})."
          )
      if info.resources["partial_rollout"]:
        continue
      drain_timeout_s = info.resources["drain_timeout_s"]
      required_pre_s = timeouts.pre_weight_sync_timeout_for(drain_timeout_s)
      if required_pre_s > timeouts_cfg.pre:
        raise ValueError(
            f"Rollout worker {info.worker_id!r} has"
            f" drain_timeout_s={drain_timeout_s} (partial_rollout=False),"
            f" which requires PhaseTimeouts.pre >= {required_pre_s}s, but"
            f" orchestrator weight_sync_timeouts.pre is {timeouts_cfg.pre}s."
        )

  def shutdown(self, *, abort: bool = False) -> None:
    """Stops all workers and closes handles and health monitoring resources.

    Args:
      abort: Whether this is an abnormal teardown (an unrecoverable error or
        preemption). If True, every worker receives `stop(abort=True)`; see
        `Worker.stop`.
    """
    logging.info("Shutting down all workers (abort=%s)...", abort)
    with contextlib.ExitStack() as stack:
      # Registered in reverse order of execution (LIFO) so that every stage
      # runs even if a preceding stage raises an exception.
      stack.callback(self._precompiled_trainers.clear)
      if self.trajectory_store is not None:
        stack.callback(self.trajectory_store.close)
      stack.callback(self.registry.close)
      if abort:
        stack.callback(self.lifecycle_driver.shutdown, abort=True)
      else:
        stack.callback(self.lifecycle_driver.shutdown)
      stack.callback(self.monitor.close)
      stack.callback(self._cluster_otel_metrics.close)
    logging.info("Shutdown complete.")

  def _create_engine(
      self,
      *,
      configured_trainers: (
          Mapping[
              remote_execution.ActorHandle, rl_engine_interface.TrainerSetup
          ]
          | None
      ) = None,
  ) -> distributed_rl_engine.DistributedRLEngine:
    """Constructs a DistributedRLEngine from the registered role groups."""
    coordinator = None
    if self._weight_sync_enabled:
      handler = (
          self._weight_sync_handler
          if self._weight_sync_handler is not None
          else weight_sync_coordinator.create_default_handler(
              mode=self._weight_sync_mode
          )
      )
      coordinator = weight_sync_coordinator.WeightSyncCoordinator(
          registry=self.registry,
          handler=handler,
          controller_id="auto-coordinator",
          timeouts=self._weight_sync_timeouts,
          auto_h2d=self._weight_sync_auto_h2d,
          delta_full_round_interval=(
              self._weight_sync_delta_full_round_interval
          ),
          align_trainer_sharding_to_rollout=(
              self._weight_sync_align_trainer_sharding
          ),
          align_trainer_replicate_max_bytes=(
              self._weight_sync_replicate_max_bytes
          ),
          on_destination_failed=(
              self.fault_tolerance_manager.on_weight_sync_destination_failed
          ),
          meter_provider=self._otel_meter_provider,
      )

    return distributed_rl_engine.DistributedRLEngine(
        registry=self.registry,
        weight_sync_coordinator=coordinator,
        fault_tolerance_manager=self.fault_tolerance_manager,
        configured_trainers=configured_trainers,
        trajectory_store=self.trajectory_store,
        run_id=self._run_id,
        max_total_attempts=self._max_total_attempts,
    )

  def run(
      self,
      program: rl_program.RLProgram,
      bring_up: bool = True,
      dummy_data: Any = None,
      **kwargs: Any,
  ) -> None:
    """Runs an RL program to completion under supervision.

    Args:
      program: The RL program instance to execute.
      bring_up: Whether to bring up registered workers before execution.
      dummy_data: Optional initialization data passed to worker compilation.
      **kwargs: Additional keyword arguments forwarded to program.run.
    """
    setup = program.trainer_setup() if bring_up else None
    if bring_up:
      self.bring_up_workers(
          dummy_data=dummy_data,
          trainer_setup=setup,
      )

    self.monitor.poll(statuses=(worker_registry.AdmissionStatus.ACTIVE,))
    unprecompiled_actors = [
        h
        for h in self.registry.handles(datatypes.Role.ACTOR)
        if h not in self._precompiled_trainers
    ]
    if unprecompiled_actors:
      if not bring_up:
        setup = program.trainer_setup()
      if setup is not None and setup.compile_dummy is not None:
        logging.warning(
            "Program %s requested trainer precompilation, but %d active"
            " actor worker(s) were brought up without a compile dummy;"
            " trainer kernels will compile lazily on the first step. Pass"
            " trainer_setup=program.trainer_setup() to bring_up_workers()"
            " or call cluster.run(program, bring_up=True) without"
            " pre-entering ClusterOrchestrator.",
            type(program).__name__,
            len(unprecompiled_actors),
        )
    logging.info("Executing program %s...", type(program).__name__)
    if self.engine is None:
      self.engine = self._create_engine()

    program.run(
        engine=self.engine,
        **kwargs,
    )
    logging.info("Program %s finished.", type(program).__name__)


def _raise_system_exit_on_signal(
    signum: int, frame: types.FrameType | None
) -> None:
  """Signal handler that raises `SystemExit(128 + signum)`."""
  del frame
  raise SystemExit(128 + signum)


@contextlib.contextmanager
def sigterm_raises_system_exit() -> Iterator[None]:
  """Makes SIGTERM raise `SystemExit` within the scope on the main thread.

  Elsewhere this is a no-op, since Python only lets the main thread install
  signal handlers.

  Yields:
    None.
  """
  if threading.current_thread() is not threading.main_thread():
    yield
    return
  prev_handler = signal.signal(signal.SIGTERM, _raise_system_exit_on_signal)
  try:
    yield
  finally:
    try:
      # `None` means the previous handler was installed outside Python (e.g. by
      # native code) and cannot be restored; fall back to the default.
      signal.signal(
          signal.SIGTERM,
          signal.SIG_DFL if prev_handler is None else prev_handler,
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("Failed to restore the previous SIGTERM handler.")


def _teardown_cluster(
    cluster: ClusterOrchestrator, *, stop_workers: bool, abort: bool
) -> None:
  """Shuts `cluster` down, or only closes its local resources."""
  if stop_workers and abort:
    cluster.shutdown(abort=True)
  elif stop_workers:
    cluster.shutdown()
  else:
    with contextlib.ExitStack() as stack:
      if cluster.trajectory_store is not None:
        stack.callback(cluster.trajectory_store.close)
      stack.callback(cluster.monitor.close)
      stack.callback(cluster._cluster_otel_metrics.close)  # pylint: disable=protected-access


@contextlib.contextmanager
def managed_cluster_teardown(
    cluster: ClusterOrchestrator, *, stop_workers_on_exit: bool = True
) -> Iterator[None]:
  """Guards cluster startup and execution, aborting workers on error or SIGTERM.

  On a clean exit, calls `cluster.shutdown()`. If the body raises, including the
  `SystemExit` raised for SIGTERM, calls `cluster.shutdown(abort=True)` on a
  best-effort basis and re-raises the original exception.

  When entered on the main thread, SIGTERM raises `SystemExit(128 + SIGTERM)`
  for the duration of the scope. Delivery is cooperative: Python runs the
  handler on the main thread between bytecodes, so teardown starts only once the
  main thread's current blocking call returns (for example, after in-flight
  bring-up RPCs finish).

  Args:
    cluster: `ClusterOrchestrator` instance managing registered workers.
    stop_workers_on_exit: Whether to call `cluster.shutdown(...)` when exiting
      the scope. When False, local monitor and trajectory store resources are
      still closed.

  Yields:
    None.
  """
  try:
    with sigterm_raises_system_exit():
      yield
  except BaseException:
    try:
      _teardown_cluster(cluster, stop_workers=stop_workers_on_exit, abort=True)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception(
          "Best-effort cluster teardown also failed after the primary error."
      )
    raise
  _teardown_cluster(cluster, stop_workers=stop_workers_on_exit, abort=False)
