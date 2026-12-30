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

"""Unit tests for ClusterOrchestrator."""

import asyncio
import signal
import tempfile
import threading
import time
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from opentelemetry import metrics as otel_api
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk.metrics import export as sdk_export
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry
from tunix.rl.infra.orchestrator import distributed_rl_engine
from tunix.rl.infra.orchestrator import fault_tolerance_manager
from tunix.rl.infra.orchestrator import health_monitor
from tunix.rl.infra.orchestrator import orchestrator
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import abstract_worker
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import task_session
from tunix.rl import rl_program
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests.rl import otel_testing
from tunix.tests.rl import worker_registry_testing
from tunix.trajectory import file_store
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing


class ClusterOrchestratorTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_registry = mock.MagicMock()
    self.mock_registry.worker_ids.return_value = []
    self.mock_registry.infos.return_value = []
    self.mock_registry.targets.return_value = []
    self.mock_lifecycle = mock.MagicMock()
    self.mock_monitor = mock.MagicMock()
    self.orch = orchestrator.ClusterOrchestrator(
        registry=self.mock_registry,
        lifecycle_driver=self.mock_lifecycle,
        monitor=self.mock_monitor,
    )

  def test_empty_registry_is_preserved_in_init(self):
    empty_registry = worker_registry.WorkerRegistry()
    orch = orchestrator.ClusterOrchestrator(registry=empty_registry)
    self.assertIs(orch.registry, empty_registry)

  def test_context_manager_clean_exit_shuts_down_without_abort(self):
    with self.orch:
      pass

    self.mock_lifecycle.shutdown.assert_called_once_with()

  def test_bring_up_and_shutdown(self):
    self.orch.bring_up_workers("dummy_warmup_data")
    self.mock_lifecycle.enable_late_registration.assert_called_once_with(
        require_weight_sync=False
    )
    self.mock_lifecycle.bring_up.assert_called_once_with("dummy_warmup_data")

    self.orch.shutdown()
    self.mock_monitor.close.assert_called_once()
    self.mock_lifecycle.shutdown.assert_called_once_with()
    self.mock_registry.close.assert_called_once()

    self.mock_lifecycle.shutdown.reset_mock()
    self.orch.shutdown(abort=True)
    self.mock_lifecycle.shutdown.assert_called_once_with(abort=True)

    # Context-manager failure exit forwards abort=True and preserves primary
    # error.
    self.mock_lifecycle.shutdown.reset_mock()
    self.mock_lifecycle.shutdown.side_effect = RuntimeError("teardown failed")
    with self.assertRaisesRegex(RuntimeError, "primary boom"):
      with self.orch:
        raise RuntimeError("primary boom")
    self.mock_lifecycle.shutdown.assert_called_once_with(abort=True)
    self.mock_lifecycle.shutdown.side_effect = None

    mock_lifecycle_ws = mock.MagicMock()
    orch_ws = orchestrator.ClusterOrchestrator(
        registry=self.mock_registry,
        lifecycle_driver=mock_lifecycle_ws,
        monitor=self.mock_monitor,
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    orch_ws.bring_up_workers("dummy_warmup_data")
    mock_lifecycle_ws.enable_late_registration.assert_called_once_with(
        require_weight_sync=True
    )

  def test_create_engine(self):
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_critic = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_ref = mock.MagicMock(spec=remote_execution.ActorHandle)

    registry = worker_registry.WorkerRegistry()
    orch = orchestrator.ClusterOrchestrator(registry=registry)
    rollout_info = orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )
    actor_info = orch.registry.register_handle(
        "actor-0", [datatypes.Role.ACTOR], mock_actor
    )
    critic_info = orch.registry.register_handle(
        "critic-0", [datatypes.Role.CRITIC], mock_critic
    )
    ref_info = orch.registry.register_handle(
        "reference-0", [datatypes.Role.REFERENCE], mock_ref
    )
    for wid in orch.registry.worker_ids():
      worker_registry_testing.set_status(
          orch.registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )

    engine = orch._create_engine()
    self.assertEqual(
        orch.registry.handles(datatypes.Role.ROLLOUT), [mock_rollout]
    )
    self.assertIs(
        engine._role_handle(datatypes.Role.ACTOR),
        mock_actor,
    )
    self.assertIs(
        engine._role_handle(datatypes.Role.CRITIC),
        mock_critic,
    )
    self.assertIs(engine._role_handle(datatypes.Role.REFERENCE), mock_ref)
    self.assertSequenceEqual(
        orch.registry.infos(),
        [actor_info, critic_info, ref_info, rollout_info],
    )

  def test_create_engine_with_weight_sync_handle_registrations(self):
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)

    registry = worker_registry.WorkerRegistry()
    orch = orchestrator.ClusterOrchestrator(
        registry=registry,
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )
    orch.registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
    for wid in orch.registry.worker_ids():
      worker_registry_testing.set_status(
          orch.registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )

    engine = orch._create_engine()
    self.assertIsNotNone(engine._weight_sync_coordinator)

    self.assertIn("actor-0", orch.registry.worker_ids())
    self.assertIn("rollout-0", orch.registry.worker_ids())
    self.assertEqual(orch.registry.handles(datatypes.Role.ACTOR), [mock_actor])
    self.assertEqual(
        orch.registry.handles(datatypes.Role.ROLLOUT), [mock_rollout]
    )

  def test_bring_up_and_shutdown_remote_worker_handles(self):
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.return_value = datatypes.Response()
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_actor.submit.return_value = datatypes.Response()

    registry = worker_registry.WorkerRegistry()
    orch = orchestrator.ClusterOrchestrator(
        registry=registry,
        monitor=self.mock_monitor,
    )
    orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )
    orch.registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)

    orch.bring_up_workers(dummy_data="dummy")
    mock_rollout.submit.assert_has_calls([
        mock.call("initialize"),
        mock.call("compile", "dummy"),
        mock.call("start"),
    ])
    mock_actor.submit.assert_has_calls([
        mock.call("initialize"),
        mock.call("compile", "dummy"),
        mock.call("start"),
    ])

    orch.shutdown()
    self.mock_monitor.close.assert_called_once()
    mock_rollout.submit.assert_any_call("stop")
    mock_actor.submit.assert_any_call("stop")
    mock_rollout.sync_close.assert_called_once()
    mock_actor.sync_close.assert_called_once()

  def test_create_engine_wraps_local_workers_as_in_process_handles(self):
    class LocalWorker(abstract_worker.Worker):

      def info(self):
        return datatypes.WorkerInfo(
            worker_id="rollout-0", roles=frozenset({datatypes.Role.ROLLOUT})
        )

      def initialize(self):
        return datatypes.Response()

      def compile(self, dummy_data=None):
        del dummy_data
        return datatypes.Response()

      def start(self):
        return datatypes.Response()

      def stop(self, *, abort: bool = False):
        del abort
        return datatypes.Response()

      def heartbeat(self):
        return datatypes.HealthReport(state=datatypes.WorkerState.READY)

      def generate(self, requests):
        del requests
        return []

    registry = worker_registry.WorkerRegistry()
    registry.register(LocalWorker())
    worker_registry_testing.set_status(
        registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )

    orch = orchestrator.ClusterOrchestrator(registry=registry)
    engine = orch._create_engine()
    self.assertIsInstance(
        engine._rollout_handles()[0], remote_execution.InProcessActorHandle
    )

  def test_create_engine_forwards_fault_tolerance_config(self):
    ft_config = datatypes.FaultToleranceConfig(
        enabled=True, max_task_retries=2, poll_retry_budget_s=45.0
    )
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        fault_tolerance_config=ft_config,
    )
    engine = orch._create_engine()
    self.assertIs(engine._fault_tolerance_manager, orch.fault_tolerance_manager)
    self.assertIs(
        orch.fault_tolerance_manager._lifecycle_driver, orch.lifecycle_driver
    )
    self.assertEqual(engine._fault_tolerance_manager.config, ft_config)
    self.assertEqual(engine._rollout_session._max_task_retries, 2)
    self.assertEqual(engine._rollout_session._poll_retry_budget_s, 45.0)
    self.assertEqual(
        engine._rollout_session._on_worker_unreachable,
        orch.fault_tolerance_manager.on_worker_unreachable,
    )

  def test_create_engine_disabled_fault_tolerance_zeroes_task_retries(self):
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=False, max_task_retries=5, poll_retry_budget_s=45.0
        ),
    )
    engine = orch._create_engine()
    self.assertEqual(engine._rollout_session._max_task_retries, 0)
    self.assertIsNone(engine._rollout_session._on_worker_unreachable)
    self.assertEqual(engine._rollout_session._poll_retry_budget_s, 45.0)

  def test_create_engine_forwards_weight_sync_auto_h2d(self):
    default_orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    self.addCleanup(default_orch.monitor.close)
    default_coord = default_orch._create_engine()._weight_sync_coordinator
    self.assertIsNotNone(default_coord)
    self.assertTrue(default_coord.auto_h2d)

    deferred_orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
        weight_sync_auto_h2d=False,
    )
    self.addCleanup(deferred_orch.monitor.close)
    deferred_coord = deferred_orch._create_engine()._weight_sync_coordinator
    self.assertIsNotNone(deferred_coord)
    self.assertFalse(deferred_coord.auto_h2d)

  def test_create_engine_forwards_weight_sync_delta_and_sharding_alignment(
      self,
  ):
    default_orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    self.addCleanup(default_orch.monitor.close)
    default_engine = default_orch._create_engine()
    default_coord = default_engine._weight_sync_coordinator
    self.assertIsNotNone(default_coord)
    self.assertIsNone(default_coord._delta_policy)
    self.assertFalse(default_coord.align_trainer_sharding_to_rollout)
    self.assertIsNone(default_coord.align_trainer_replicate_max_bytes)

    delta_orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
        weight_sync_delta_full_round_interval=8,
        weight_sync_align_trainer_sharding=True,
        weight_sync_replicate_max_bytes=4 * 1024 * 1024,
    )
    self.addCleanup(delta_orch.monitor.close)
    delta_engine = delta_orch._create_engine()
    delta_coord = delta_engine._weight_sync_coordinator
    self.assertIsNotNone(delta_coord)
    delta_policy = delta_coord._delta_policy
    self.assertIsNotNone(delta_policy)
    self.assertEqual(delta_policy._full_round_interval, 8)
    self.assertTrue(delta_coord.align_trainer_sharding_to_rollout)
    self.assertEqual(
        delta_coord.align_trainer_replicate_max_bytes, 4 * 1024 * 1024
    )

    zero_bytes_orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
        weight_sync_replicate_max_bytes=0,
    )
    self.addCleanup(zero_bytes_orch.monitor.close)
    zero_coord = zero_bytes_orch._create_engine()._weight_sync_coordinator
    self.assertIsNotNone(zero_coord)
    self.assertEqual(zero_coord.align_trainer_replicate_max_bytes, 0)

    for bad_interval in (0, -2, True, False, 1.5):
      with self.subTest(bad_interval=bad_interval):
        with self.assertRaisesRegex(
            ValueError,
            "weight_sync_delta_full_round_interval must be a positive int",
        ):
          orchestrator.ClusterOrchestrator(
              registry=worker_registry.WorkerRegistry(),
              monitor=mock.MagicMock(),
              weight_sync_delta_full_round_interval=bad_interval,
          )
    bad_align: Any = "true"
    with self.assertRaisesRegex(
        TypeError, "weight_sync_align_trainer_sharding must be a bool"
    ):
      orchestrator.ClusterOrchestrator(
          registry=worker_registry.WorkerRegistry(),
          monitor=mock.MagicMock(),
          weight_sync_align_trainer_sharding=bad_align,
      )
    for bad_bytes in (True, -1, 2.5):
      with self.subTest(bad_bytes=bad_bytes):
        with self.assertRaisesRegex(
            ValueError,
            "weight_sync_replicate_max_bytes must be a non-negative int",
        ):
          orchestrator.ClusterOrchestrator(
              registry=worker_registry.WorkerRegistry(),
              monitor=mock.MagicMock(),
              weight_sync_replicate_max_bytes=bad_bytes,
          )

  def test_weight_sync_mode_normalization(self):
    for raw_mode, expected in (
        (weight_sync_coordinator.weight_sync.WeightSyncMode.RAIDEN, "raiden"),
        ("RAIDEN", "raiden"),
        (None, None),
    ):
      orch = orchestrator.ClusterOrchestrator(
          registry=worker_registry.WorkerRegistry(),
          monitor=mock.MagicMock(),
          weight_sync_mode=raw_mode,
      )
      self.assertEqual(orch._weight_sync_mode, expected)
    bad_mode: Any = 123
    with self.assertRaisesRegex(TypeError, "weight_sync_mode must be a str"):
      orchestrator.ClusterOrchestrator(
          registry=worker_registry.WorkerRegistry(),
          monitor=mock.MagicMock(),
          weight_sync_mode=bad_mode,
      )

  def test_run_with_bring_up(self):
    mock_program = mock.MagicMock(spec=rl_program.RLProgram)
    mock_program.trainer_setup.return_value = None
    mock_engine = mock.MagicMock()

    with mock.patch.object(
        self.orch, "_create_engine", return_value=mock_engine
    ):
      self.orch.run(
          program=mock_program,
          train_dataset=["batch1", "batch2"],
          max_steps=10,
          bring_up=True,
          dummy_data="dummy_init",
      )

    self.mock_lifecycle.bring_up.assert_called_once_with("dummy_init")
    self.mock_monitor.poll.assert_called_once_with(
        statuses=(worker_registry.AdmissionStatus.ACTIVE,)
    )
    mock_program.run.assert_called_once_with(
        engine=mock_engine,
        train_dataset=["batch1", "batch2"],
        max_steps=10,
    )

  def test_run_without_bring_up(self):
    mock_program = mock.MagicMock(spec=rl_program.RLProgram)
    mock_engine = mock.MagicMock()
    self.orch.engine = mock_engine

    self.orch.run(
        program=mock_program,
        bring_up=False,
    )

    self.mock_lifecycle.bring_up.assert_not_called()
    self.mock_monitor.poll.assert_called_once_with(
        statuses=(worker_registry.AdmissionStatus.ACTIVE,)
    )
    mock_program.run.assert_called_once_with(
        engine=mock_engine,
    )

  def test_run_skips_non_active_late_rollout_workers_in_health_poll(self):
    registry = worker_registry.WorkerRegistry()
    actor_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    actor_handle.submit.side_effect = lambda method, *a, **kw: (
        datatypes.HealthReport(state=datatypes.WorkerState.READY)
        if method == "heartbeat"
        else datatypes.Response()
    )
    pending_sync_handle = mock.MagicMock(spec=remote_execution.ActorHandle)

    def _pending_submit(method, *unused_args, **unused_kwargs):
      if method == "heartbeat":
        raise RuntimeError("unexpected heartbeat on PENDING_WEIGHT_SYNC worker")
      return datatypes.Response()

    pending_sync_handle.submit.side_effect = _pending_submit
    late_closed = threading.Event()
    self.addCleanup(late_closed.set)
    late_rollout_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    late_rollout_handle.sync_close.side_effect = late_closed.set

    def _late_submit(method, *unused_args, **unused_kwargs):
      if method == "initialize":
        late_closed.wait(timeout=5.0)
      raise RuntimeError(f"unexpected {method} on REGISTERED newcomer")

    late_rollout_handle.submit.side_effect = _late_submit
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], actor_handle)
    orch = orchestrator.ClusterOrchestrator(
        registry=registry, weight_sync_mode="none"
    )
    self.addCleanup(orch.shutdown)
    orch.bring_up_workers()
    registry.register_handle(
        "rollout-pending", [datatypes.Role.ROLLOUT], pending_sync_handle
    )
    worker_registry_testing.set_status(
        registry,
        "rollout-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    registry.register_handle(
        "rollout-late", [datatypes.Role.ROLLOUT], late_rollout_handle
    )
    mock_program = mock.MagicMock(spec=rl_program.RLProgram)

    orch.run(program=mock_program, bring_up=False)

    self.assertIn(mock.call("heartbeat"), actor_handle.submit.call_args_list)
    self.assertNotIn(
        mock.call("heartbeat"), pending_sync_handle.submit.call_args_list
    )
    self.assertNotIn(
        mock.call("heartbeat"), late_rollout_handle.submit.call_args_list
    )
    mock_program.run.assert_called_once()


def _trajectory_store_orchestrator(
    **kwargs,
) -> orchestrator.ClusterOrchestrator:
  mock_registry = mock.MagicMock()
  mock_registry.worker_ids.return_value = []
  mock_registry.infos.return_value = []
  mock_registry.targets.return_value = []
  return orchestrator.ClusterOrchestrator(
      registry=mock_registry,
      lifecycle_driver=mock.MagicMock(),
      monitor=mock.MagicMock(),
      **kwargs,
  )


class ClusterOrchestratorTrajectoryStoreTest(absltest.TestCase):

  def test_no_config_means_no_store(self):
    orch = _trajectory_store_orchestrator()
    self.assertIsNone(orch.trajectory_store)
    orch.shutdown()

  def test_enabled_file_backend_builds_store_once(self):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    orch = _trajectory_store_orchestrator(
        trajectory_store_config={
            "backend": "file",
            "root_dir": str(tmp_dir),
            "run_id": "cluster_run",
        }
    )
    self.assertIsInstance(orch.trajectory_store, file_store.FileTrajectoryStore)
    self.assertIs(
        orch.trajectory_store.bound_metadata_cls,
        trajectory_types.TunixTrajectoryMetadata,
    )
    orch.shutdown()

  def test_shutdown_closes_the_store(self):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    orch = _trajectory_store_orchestrator(
        trajectory_store_config={
            "backend": "file",
            "root_dir": str(tmp_dir),
            "run_id": "cluster_run",
        }
    )
    store = orch.trajectory_store
    orch.shutdown()
    with self.assertRaises(RuntimeError):
      store.add_step(
          trajectory_types_testing.TUNIX_ENV_STEP_0,
          trajectory_types_testing.TUNIX_METADATA_1,
      )

  def test_shutdown_closes_the_store_even_when_a_prior_step_raises(self):
    orch = _trajectory_store_orchestrator()
    orch.trajectory_store = mock.MagicMock()
    orch.monitor.close = mock.MagicMock(
        side_effect=RuntimeError("monitor close failed")
    )
    with self.assertRaises(RuntimeError):
      orch.shutdown()
    orch.lifecycle_driver.shutdown.assert_called_once()
    orch.registry.close.assert_called_once()
    orch.trajectory_store.close.assert_called_once()

  def test_shutdown_without_a_store_does_not_raise(self):
    orch = _trajectory_store_orchestrator()
    orch.shutdown()

  def test_bring_up_workers_verifies_matching_remote_rollout_store_config(self):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    cfg = {
        "backend": "file",
        "root_dir": str(tmp_dir),
        "run_id": "shared_run",
    }
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        trajectory_store_config=cfg,
    )
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.side_effect = [
        datatypes.Response(metadata={"trajectory_store_config": cfg}),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )
    orch.bring_up_workers()
    orch.shutdown()

  def test_bring_up_workers_raises_on_remote_rollout_store_config_mismatch(
      self,
  ):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    orch_cfg = {
        "backend": "file",
        "root_dir": str(tmp_dir),
        "run_id": "orch_run",
    }
    worker_cfg = {
        "backend": "file",
        "root_dir": str(tmp_dir),
        "run_id": "worker_run",
    }
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        trajectory_store_config=orch_cfg,
    )
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.side_effect = [
        datatypes.Response(metadata={"trajectory_store_config": worker_cfg}),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )
    with self.assertRaisesRegex(
        ValueError,
        "Rollout worker 'rollout-0' trajectory_store_config .* does not match",
    ):
      orch.bring_up_workers()
    self.assertEqual(
        mock_rollout.submit.call_args_list, [mock.call("initialize")]
    )
    orch.shutdown()

  def test_bring_up_workers_raises_when_rollout_enables_store_but_orchestrator_disables(
      self,
  ):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    worker_cfg = {
        "backend": "file",
        "root_dir": str(tmp_dir),
        "run_id": "worker_run",
    }
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        trajectory_store_config=None,
    )
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.side_effect = [
        datatypes.Response(metadata={"trajectory_store_config": worker_cfg}),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )
    with self.assertRaisesRegex(
        ValueError,
        "Rollout worker 'rollout-0' trajectory_store_config .* does not match",
    ):
      orch.bring_up_workers()
    self.assertEqual(
        mock_rollout.submit.call_args_list, [mock.call("initialize")]
    )
    orch.shutdown()

  def test_bring_up_workers_raises_when_pre_timeout_shorter_than_drain(self):
    # Rollout worker drain_timeout_s=1860s with default PhaseTimeouts
    # (pre=900s) and partial_rollout=False raises ValueError.
    orch_mismatch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.side_effect = [
        datatypes.Response(
            metadata={"drain_timeout_s": 1860.0, "partial_rollout": False}
        ),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    orch_mismatch.registry.register_handle(
        "rollout-slow", [datatypes.Role.ROLLOUT], mock_rollout
    )
    with self.assertRaisesRegex(
        ValueError,
        "Rollout worker 'rollout-slow' has drain_timeout_s=1860.0"
        " \\(partial_rollout=False\\), which requires PhaseTimeouts.pre >="
        " 2100.0s, but orchestrator weight_sync_timeouts.pre is 900.0s",
    ):
      orch_mismatch.bring_up_workers()
    self.assertEqual(
        mock_rollout.submit.call_args_list, [mock.call("initialize")]
    )
    orch_mismatch.shutdown()

  def test_bring_up_workers_accepts_aligned_weight_sync_timeouts(self):
    # Rollout worker drain_timeout_s=1860s with aligned
    # PhaseTimeouts.for_drain_timeout(1860.0) succeeds and forwards timeouts
    # to WeightSyncCoordinator.
    aligned_timeouts = weight_sync_coordinator.PhaseTimeouts.for_drain_timeout(
        1860.0
    )
    orch_aligned = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
        weight_sync_timeouts=aligned_timeouts,
    )
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.side_effect = [
        datatypes.Response(
            metadata={"drain_timeout_s": 1860.0, "partial_rollout": False}
        ),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    orch_aligned.registry.register_handle(
        "rollout-aligned", [datatypes.Role.ROLLOUT], mock_rollout
    )
    orch_aligned.bring_up_workers()
    assert orch_aligned.engine is not None
    assert orch_aligned.engine._weight_sync_coordinator is not None  # pylint: disable=protected-access
    self.assertEqual(
        orch_aligned.engine._weight_sync_coordinator._timeouts,  # pylint: disable=protected-access
        aligned_timeouts,
    )
    self.assertEqual(
        orch_aligned.engine._weight_sync_coordinator._on_destination_failed,  # pylint: disable=protected-access
        orch_aligned.fault_tolerance_manager.on_weight_sync_destination_failed,
    )
    orch_aligned.shutdown()

  def test_bring_up_workers_skips_drain_check_for_partial_rollout(self):
    # Rollout worker drain_timeout_s=1860s with partial_rollout=True does not
    # drain in pre_weight_sync, so default PhaseTimeouts (pre=900s) is accepted.
    orch_partial = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.side_effect = [
        datatypes.Response(
            metadata={"drain_timeout_s": 1860.0, "partial_rollout": True}
        ),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    orch_partial.registry.register_handle(
        "rollout-partial", [datatypes.Role.ROLLOUT], mock_rollout
    )
    orch_partial.bring_up_workers()
    orch_partial.shutdown()

  def test_bring_up_workers_raises_when_rollout_missing_timeout_metadata(self):
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.return_value = datatypes.Response()
    orch.registry.register_handle(
        "rollout-incomplete",
        [datatypes.Role.ROLLOUT],
        mock_rollout,
        resources={"secret_key": "secret_password"},
    )
    with self.assertRaises(ValueError) as ctx:
      orch.bring_up_workers()
    self.assertEqual(
        mock_rollout.submit.call_args_list, [mock.call("initialize")]
    )
    self.assertIn(
        "Rollout worker 'rollout-incomplete' is missing required resource key",
        str(ctx.exception),
    )
    self.assertIn("secret_key", str(ctx.exception))
    self.assertNotIn("secret_password", str(ctx.exception))
    orch.shutdown()

  def test_bring_up_workers_with_standard_program_configures_and_precompiles(
      self,
  ):
    for precompile_trainer in (True, False):
      with self.subTest(precompile_trainer=precompile_trainer):
        registry = worker_registry.WorkerRegistry()
        mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
        mock_actor.submit.return_value = datatypes.Response()
        mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
        mock_rollout.submit.return_value = datatypes.Response()
        registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
        registry.register_handle(
            "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
        )

        orch = orchestrator.ClusterOrchestrator(
            registry=registry,
            monitor=mock.MagicMock(),
            weight_sync_mode="none",
        )
        self.addCleanup(orch.shutdown)
        program = rl_program.StandardRLProgram(
            algo_config=algorithm_config.GRPOConfig(
                beta=0.0, reward_mode="env"
            ),
            rollout_temperature=1.0,
            rollout_returns_routed_experts=False,
            precompile_trainer=precompile_trainer,
            sync_weights=False,
        )

        orch.bring_up_workers(
            dummy_data=None,
            trainer_setup=program.trainer_setup(),
        )

        actor_calls = mock_actor.submit.call_args_list
        methods = [c.args[0] for c in actor_calls]
        self.assertEqual(
            methods, ["initialize", "configure", "compile", "start"]
        )
        compile_arg = actor_calls[2].args[1]
        if precompile_trainer:
          self.assertIsInstance(compile_arg, datatypes.RLTrainerPayload)
        else:
          self.assertIsNone(compile_arg)
        mock_rollout.submit.assert_any_call("compile", None)

        # Calling configure_worker afterwards with identical setup skips RPC.
        assert orch.engine is not None
        orch.engine.configure_worker(
            role=datatypes.Role.ACTOR,
            algo_config=program.algo_config,
            assembler=program.assembler,
            pad_id=program.pad_id,
            eos_id=program.eos_id,
        )
        self.assertEqual(
            [c.args[0] for c in mock_actor.submit.call_args_list].count(
                "configure"
            ),
            1,
        )

  def test_bring_up_workers_with_explicit_trainer_setup(self):
    actor_cfg = algorithm_config.GRPOConfig(beta=0.0, reward_mode="env")
    actor_cfg.temperature = 1.0
    actor_dummy = mock.MagicMock(spec=datatypes.RLTrainerPayload)

    registry = worker_registry.WorkerRegistry()
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_actor.submit.return_value = datatypes.Response()
    mock_critic = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_critic.submit.return_value = datatypes.Response()
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.return_value = datatypes.Response()
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
    registry.register_handle("critic-0", [datatypes.Role.CRITIC], mock_critic)
    registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )

    orch = orchestrator.ClusterOrchestrator(
        registry=registry,
        monitor=mock.MagicMock(),
        weight_sync_mode="none",
    )
    self.addCleanup(orch.shutdown)

    orch.bring_up_workers(
        dummy_data=None,
        trainer_setup=rl_engine_interface.TrainerSetup(
            algo_config=actor_cfg,
            pad_id=0,
            eos_id=1,
            compile_dummy=actor_dummy,
        ),
    )

    self.assertEqual(
        [c.args[0] for c in mock_actor.submit.call_args_list],
        ["initialize", "configure", "compile", "start"],
    )
    self.assertIs(mock_actor.submit.call_args_list[2].args[1], actor_dummy)
    self.assertEqual(
        [c.args[0] for c in mock_critic.submit.call_args_list],
        ["initialize", "compile", "start"],
    )
    mock_critic.submit.assert_any_call("compile", None)
    self.assertEqual(
        [c.args[0] for c in mock_rollout.submit.call_args_list],
        ["initialize", "compile", "start"],
    )
    mock_rollout.submit.assert_any_call("compile", None)

    assert orch.engine is not None
    mock_assembler = mock.MagicMock()
    mock_assembler.pad_id = 0
    orch.engine.configure_worker(
        role=datatypes.Role.ACTOR,
        algo_config=actor_cfg,
        assembler=mock_assembler,
        pad_id=0,
        eos_id=1,
    )
    self.assertEqual(
        [c.args[0] for c in mock_actor.submit.call_args_list].count(
            "configure"
        ),
        1,
    )

  def test_run_with_bring_up_forwards_trainer_setup(self):
    registry = worker_registry.WorkerRegistry()
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_actor.submit.return_value = datatypes.Response()
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.return_value = datatypes.Response()
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
    registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )

    orch = orchestrator.ClusterOrchestrator(
        registry=registry,
        monitor=mock.MagicMock(),
        weight_sync_mode="none",
    )
    self.addCleanup(orch.shutdown)
    program = rl_program.StandardRLProgram(
        algo_config=algorithm_config.GRPOConfig(beta=0.0, reward_mode="env"),
        rollout_temperature=1.0,
        rollout_returns_routed_experts=False,
        precompile_trainer=True,
        sync_weights=False,
    )
    with mock.patch.object(program, "run"):
      orch.run(program, bring_up=True)

    actor_calls = mock_actor.submit.call_args_list
    self.assertEqual(
        [c.args[0] for c in actor_calls],
        ["initialize", "configure", "compile", "start"],
    )
    self.assertIsInstance(actor_calls[2].args[1], datatypes.RLTrainerPayload)

  def test_bring_up_workers_trainer_setup_overrides_dummy_data(self):
    actor_cfg = algorithm_config.GRPOConfig(beta=0.0, reward_mode="env")
    actor_cfg.temperature = 1.0
    actor_dummy = mock.MagicMock(spec=datatypes.RLTrainerPayload)

    for compile_dummy in (actor_dummy, None):
      with self.subTest(compile_dummy=compile_dummy):
        registry = worker_registry.WorkerRegistry()
        mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
        mock_actor.submit.return_value = datatypes.Response()
        mock_critic = mock.MagicMock(spec=remote_execution.ActorHandle)
        mock_critic.submit.return_value = datatypes.Response()
        mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
        mock_rollout.submit.return_value = datatypes.Response()
        registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
        registry.register_handle(
            "critic-0", [datatypes.Role.CRITIC], mock_critic
        )
        registry.register_handle(
            "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
        )

        orch = orchestrator.ClusterOrchestrator(
            registry=registry,
            monitor=mock.MagicMock(),
            weight_sync_mode="none",
        )
        self.addCleanup(orch.shutdown)
        orch.bring_up_workers(
            dummy_data="cluster_dummy",
            trainer_setup=rl_engine_interface.TrainerSetup(
                algo_config=actor_cfg,
                compile_dummy=compile_dummy,
            ),
        )
        mock_actor.submit.assert_any_call("compile", compile_dummy)
        mock_critic.submit.assert_any_call("compile", "cluster_dummy")
        mock_rollout.submit.assert_any_call("compile", "cluster_dummy")

  def test_repeated_bring_up_preserves_engine_and_configured_trainers(self):
    registry = worker_registry.WorkerRegistry()
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_actor.submit.return_value = datatypes.Response()
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.return_value = datatypes.Response()
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
    registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )

    orch = orchestrator.ClusterOrchestrator(
        registry=registry,
        monitor=mock.MagicMock(),
        weight_sync_mode="none",
    )
    self.addCleanup(orch.shutdown)
    program = rl_program.StandardRLProgram(
        algo_config=algorithm_config.GRPOConfig(beta=0.0, reward_mode="env"),
        rollout_temperature=1.0,
        rollout_returns_routed_experts=False,
        precompile_trainer=True,
        sync_weights=False,
    )
    orch.bring_up_workers(trainer_setup=program.trainer_setup())
    first_engine = orch.engine
    self.assertIsNotNone(first_engine)

    def _run_side_effect(*, engine, **kwargs):
      del kwargs
      engine.configure_worker(
          role=datatypes.Role.ACTOR,
          algo_config=program.algo_config,
          assembler=program.assembler,
          pad_id=program.pad_id,
          eos_id=program.eos_id,
      )

    with mock.patch.object(program, "run", side_effect=_run_side_effect):
      orch.run(program, bring_up=True)

    self.assertIs(orch.engine, first_engine)
    self.assertEqual(
        [c.args[0] for c in mock_actor.submit.call_args_list].count(
            "configure"
        ),
        1,
    )

  def test_bring_up_workers_skips_actor_configure_when_rollout_verify_fails(
      self,
  ):
    actor_cfg = algorithm_config.GRPOConfig(beta=0.0, reward_mode="env")
    actor_cfg.temperature = 1.0
    registry = worker_registry.WorkerRegistry()
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_actor.submit.return_value = datatypes.Response()
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.return_value = datatypes.Response()
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
    registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )

    orch = orchestrator.ClusterOrchestrator(
        registry=registry,
        monitor=mock.MagicMock(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    self.addCleanup(orch.shutdown)
    with self.assertRaisesRegex(ValueError, "missing required resource key"):
      orch.bring_up_workers(
          trainer_setup=rl_engine_interface.TrainerSetup(
              algo_config=actor_cfg
          )
      )
    self.assertEqual(
        [c.args[0] for c in mock_actor.submit.call_args_list],
        ["initialize"],
    )

  def test_run_warns_when_precompile_requested_after_plain_bring_up(self):
    for use_context_manager, bring_up in (
        (True, True),
        (False, False),
    ):
      with self.subTest(
          use_context_manager=use_context_manager, bring_up=bring_up
      ):
        registry = worker_registry.WorkerRegistry()
        mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
        mock_actor.submit.return_value = datatypes.Response()
        mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
        mock_rollout.submit.return_value = datatypes.Response()
        registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
        registry.register_handle(
            "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
        )

        orch = orchestrator.ClusterOrchestrator(
            registry=registry,
            monitor=mock.MagicMock(),
            weight_sync_mode="none",
        )
        program = rl_program.StandardRLProgram(
            algo_config=algorithm_config.GRPOConfig(
                beta=0.0, reward_mode="env"
            ),
            rollout_temperature=1.0,
            rollout_returns_routed_experts=False,
            precompile_trainer=True,
            sync_weights=False,
        )
        with mock.patch.object(program, "run"):
          if use_context_manager:
            with orch:
              with self.assertLogs(level="WARNING") as logs:
                orch.run(program, bring_up=bring_up)
          else:
            self.addCleanup(orch.shutdown)
            orch.bring_up_workers()
            with self.assertLogs(level="WARNING") as logs:
              orch.run(program, bring_up=bring_up)

        self.assertTrue(
            any(
                "requested trainer precompilation" in msg
                for msg in logs.output
            ),
            logs.output,
        )

  def test_bring_up_workers_filters_non_rollout_workers_in_verify(self):
    tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))
    cfg = {
        "backend": "file",
        "root_dir": str(tmp_dir),
        "run_id": "shared_run",
    }
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
        trajectory_store_config=cfg,
    )
    mock_trainer = mock.MagicMock(spec=remote_execution.ActorHandle)
    # Trainer returns empty metadata (no trajectory_store_config or
    # drain_timeout_s), which must be ignored by rollout verification.
    mock_trainer.submit.return_value = datatypes.Response()
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout.submit.side_effect = [
        datatypes.Response(
            metadata={
                "trajectory_store_config": cfg,
                "drain_timeout_s": 120.0,
                "partial_rollout": False,
            }
        ),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    orch.registry.register_handle(
        "actor-0", [datatypes.Role.ACTOR], mock_trainer
    )
    orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )

    orch.bring_up_workers(dummy_data="dummy")
    mock_trainer.submit.assert_has_calls([
        mock.call("initialize"),
        mock.call("compile", "dummy"),
        mock.call("start"),
    ])
    mock_rollout.submit.assert_has_calls([
        mock.call("initialize"),
        mock.call("compile", "dummy"),
        mock.call("start"),
    ])
    orch.shutdown()

  def test_bring_up_workers_skips_timeout_check_when_weight_sync_mode_none(
      self,
  ):
    for mode in (None, "none"):
      orch = orchestrator.ClusterOrchestrator(
          registry=worker_registry.WorkerRegistry(),
          monitor=mock.MagicMock(),
          weight_sync_mode=mode,
      )
      mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
      mock_rollout.submit.side_effect = [
          datatypes.Response(
              metadata={"drain_timeout_s": 1860.0, "partial_rollout": False}
          ),
          datatypes.Response(),
          datatypes.Response(),
          datatypes.Response(),
      ]
      orch.registry.register_handle(
          "rollout-nosync", [datatypes.Role.ROLLOUT], mock_rollout
      )
      orch.bring_up_workers()
      orch.shutdown()

  def test_rollout_worker_registering_during_bring_up_is_brought_up_late(self):
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.MagicMock(),
        weight_sync_handler=weight_sync_coordinator.NullHandler(),
    )
    self.addCleanup(orch.lifecycle_driver.shutdown)
    mock_rollout_0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout_1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout_1.submit.side_effect = [
        datatypes.Response(
            metadata={"drain_timeout_s": 120.0, "partial_rollout": False}
        ),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]

    def _r0_submit(method_name, *args, **kwargs):
      del args, kwargs
      if method_name == "initialize":
        orch.registry.register_handle(
            "rollout-1", [datatypes.Role.ROLLOUT], mock_rollout_1
        )
        return datatypes.Response(
            metadata={"drain_timeout_s": 120.0, "partial_rollout": False}
        )
      return datatypes.Response()

    mock_rollout_0.submit.side_effect = _r0_submit
    orch.registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout_0
    )

    orch.bring_up_workers(dummy_data="warmup_batch")
    orch.registry.wait_for_workers(
        {datatypes.Role.ROLLOUT: 1},
        statuses=(worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,),
        timeout=5.0,
    )

    self.assertEqual(
        orch.registry.status("rollout-0"),
        worker_registry.AdmissionStatus.ACTIVE,
    )
    self.assertEqual(
        orch.registry.status("rollout-1"),
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    orch.shutdown()

  def test_late_rollout_bring_up_failure_surfaces_in_fault_tolerance_metrics(
      self,
  ):
    orch = orchestrator.ClusterOrchestrator(
        registry=worker_registry.WorkerRegistry(),
        monitor=mock.create_autospec(
            health_monitor.HealthMonitor, instance=True
        ),
    )
    self.addCleanup(orch.shutdown)
    h_ok = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_ok.submit.return_value = datatypes.Response()
    orch.registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h_ok)
    orch.bring_up_workers()
    self.assertIsNotNone(orch.engine)
    self.assertEqual(
        orch.engine.fault_tolerance_metrics()[
            "ft/rejoin/bring_up_failures_total"
        ],
        0.0,
    )

    h_bad = mock.MagicMock(spec=remote_execution.ActorHandle)
    closed = threading.Event()
    h_bad.sync_close.side_effect = closed.set
    h_bad.submit.side_effect = [
        datatypes.Response(),
        RuntimeError("compile exploded"),
    ]
    orch.registry.register_handle(
        "rollout-bad", [datatypes.Role.ROLLOUT], h_bad
    )
    self.assertTrue(closed.wait(timeout=5.0))
    deadline = time.monotonic() + 5.0
    while (
        orch.engine.fault_tolerance_metrics()[
            "ft/rejoin/bring_up_failures_total"
        ]
        < 1.0
        and time.monotonic() < deadline
    ):
      time.sleep(0.005)
    self.assertNotIn("rollout-bad", orch.registry)
    self.assertEqual(
        orch.engine.fault_tolerance_metrics()[
            "ft/rejoin/bring_up_failures_total"
        ],
        1.0,
    )


def _mock_cluster() -> mock.MagicMock:
  """Returns a `ClusterOrchestrator` mock with local resources attached."""
  cluster = mock.MagicMock(spec=orchestrator.ClusterOrchestrator)
  # Instance attributes are not part of the class spec, so set them explicitly.
  cluster.monitor = mock.MagicMock()
  cluster.trajectory_store = mock.MagicMock()
  cluster._cluster_otel_metrics = mock.create_autospec(  # pylint: disable=protected-access
      otel_metrics.ClusterOtelMetrics, instance=True
  )
  return cluster


class ManagedClusterTeardownTest(absltest.TestCase):

  def test_clean_exit_shuts_down_without_abort(self):
    cluster = _mock_cluster()

    with orchestrator.managed_cluster_teardown(cluster):
      pass

    cluster.shutdown.assert_called_once_with()

  def test_error_aborts_workers_and_keeps_primary_error(self):
    cluster = _mock_cluster()
    cluster.shutdown.side_effect = RuntimeError("dead worker stop RPC failed")

    with self.assertRaisesRegex(TimeoutError, "wait_for_workers timed out"):
      with orchestrator.managed_cluster_teardown(cluster):
        raise TimeoutError("wait_for_workers timed out")

    cluster.shutdown.assert_called_once_with(abort=True)

  def test_keep_workers_clean_exit_only_closes_local_resources(self):
    cluster = _mock_cluster()
    order: list[str] = []
    cluster._cluster_otel_metrics.close.side_effect = (  # pylint: disable=protected-access
        lambda: order.append("cluster_otel")
    )
    cluster.monitor.close.side_effect = lambda: order.append("monitor")
    cluster.trajectory_store.close.side_effect = lambda: order.append(
        "trajectory_store"
    )

    with orchestrator.managed_cluster_teardown(
        cluster, stop_workers_on_exit=False
    ):
      pass

    cluster.shutdown.assert_not_called()
    self.assertEqual(order, ["cluster_otel", "monitor", "trajectory_store"])

  def test_keep_workers_error_closes_local_resources_and_keeps_error(self):
    cluster = _mock_cluster()
    cluster.monitor.close.side_effect = RuntimeError("monitor close failed")

    with self.assertRaisesRegex(ValueError, "training failed"):
      with orchestrator.managed_cluster_teardown(
          cluster, stop_workers_on_exit=False
      ):
        raise ValueError("training failed")

    cluster.shutdown.assert_not_called()
    cluster.monitor.close.assert_called_once_with()
    cluster.trajectory_store.close.assert_called_once_with()
    cluster._cluster_otel_metrics.close.assert_called_once_with()  # pylint: disable=protected-access

  def test_keep_workers_without_trajectory_store_only_closes_monitor(self):
    cluster = _mock_cluster()
    cluster.trajectory_store = None

    with orchestrator.managed_cluster_teardown(
        cluster, stop_workers_on_exit=False
    ):
      pass

    cluster.shutdown.assert_not_called()
    cluster.monitor.close.assert_called_once_with()
    cluster._cluster_otel_metrics.close.assert_called_once_with()  # pylint: disable=protected-access

  def test_sigterm_raises_system_exit_aborts_and_restores_handler(self):
    cluster = _mock_cluster()
    original_handler = signal.getsignal(signal.SIGTERM)
    self.addCleanup(
        signal.signal,
        signal.SIGTERM,
        signal.SIG_DFL if original_handler is None else original_handler,
    )

    # A known previous handler, so the test proves it is restored rather than
    # relying on whatever handler the test process started with.
    def _sentinel_handler(signum, frame):
      del signum, frame

    signal.signal(signal.SIGTERM, _sentinel_handler)

    with self.assertRaises(SystemExit) as cm:
      with orchestrator.managed_cluster_teardown(cluster):
        signal.raise_signal(signal.SIGTERM)

    self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
    self.assertIs(signal.getsignal(signal.SIGTERM), _sentinel_handler)
    cluster.shutdown.assert_called_once_with(abort=True)

  def test_unknown_previous_sigterm_handler_is_restored_as_default(self):
    cluster = _mock_cluster()

    # `signal.signal` returns None when the previous handler was installed
    # outside Python, and passing None back to it raises `TypeError`.
    with mock.patch.object(signal, "signal", return_value=None) as mock_signal:
      with orchestrator.managed_cluster_teardown(cluster):
        pass

    self.assertEqual(
        mock_signal.call_args_list[-1],
        mock.call(signal.SIGTERM, signal.SIG_DFL),
    )
    cluster.shutdown.assert_called_once_with()

  def test_sigterm_restore_failure_does_not_skip_teardown(self):
    cluster = _mock_cluster()

    with mock.patch.object(
        signal,
        "signal",
        side_effect=[signal.SIG_DFL, ValueError("restore failed")],
    ):
      with self.assertLogs(level="ERROR") as logs:
        with orchestrator.managed_cluster_teardown(cluster):
          pass

    cluster.shutdown.assert_called_once_with()
    self.assertIn(
        "Failed to restore the previous SIGTERM handler",
        "\n".join(logs.output),
    )

  def test_non_main_thread_does_not_install_sigterm_handler(self):
    cluster = _mock_cluster()
    errors = []

    def _run() -> None:
      try:
        with orchestrator.managed_cluster_teardown(cluster):
          pass
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    with mock.patch.object(signal, "signal") as mock_signal:
      thread = threading.Thread(target=_run)
      thread.start()
      thread.join(timeout=10.0)

    self.assertFalse(thread.is_alive())
    self.assertEmpty(errors)
    mock_signal.assert_not_called()
    cluster.shutdown.assert_called_once_with()


def _register_rollout_for_otel(
    registry: worker_registry.WorkerRegistry,
    worker_id: str,
    status: worker_registry.AdmissionStatus | None = None,
) -> None:
  registry.register_handle(
      worker_id,
      [datatypes.Role.ROLLOUT],
      mock.MagicMock(spec=remote_execution.ActorHandle),
  )
  if status is not None:
    worker_registry_testing.set_status(registry, worker_id, status)


class ClusterOrchestratorFaultToleranceOtelTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_emitter_matches_registry_and_engine_keys_one_to_one(self):
    registry = worker_registry.WorkerRegistry()
    engine = distributed_rl_engine.DistributedRLEngine(registry=registry)
    self.addCleanup(lambda: asyncio.run(engine.close()))
    emitter = otel_metrics.ClusterOtelMetrics(
        ft_metrics_fn=engine.fault_tolerance_metrics,
        meter_provider=self.provider,
    )
    self.addCleanup(emitter.close)

    kinds, _ = otel_testing.collect_metric_kinds_and_points(self.reader)
    expected_specs = {
        spec.name: spec.kind
        for spec in otel_registry.specs_by_role()["fault_tolerance"]
    }
    self.assertEqual(kinds, expected_specs)

    mapped_keys = (
        {key for _, key in otel_metrics.FT_FLEET_KEYS}
        | {otel_metrics.FT_ACTIVE_RATIO_KEY}
        | {key for _, key in otel_metrics.FT_DEGRADED_KEYS}
        | {key for _, key in otel_metrics.FT_EVENT_KEYS}
    )
    self.assertEqual(set(engine.fault_tolerance_metrics()), mapped_keys)
    self.assertEqual(
        {label for label, _ in otel_metrics.FT_FLEET_KEYS},
        {status.value for status in worker_registry.AdmissionStatus},
    )

  def test_emits_live_fleet_degraded_and_event_metrics_until_closed(self):
    registry = worker_registry.WorkerRegistry()
    _register_rollout_for_otel(
        registry, "active-0", worker_registry.AdmissionStatus.ACTIVE
    )
    _register_rollout_for_otel(
        registry, "active-1", worker_registry.AdmissionStatus.ACTIVE
    )
    _register_rollout_for_otel(
        registry,
        "pending-0",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    _register_rollout_for_otel(registry, "reg-0")

    now = [100.0]
    mock_session = mock.MagicMock(
        spec=task_session.TaskSession,
        task_retries_total=3,
        task_unrecovered_total=1,
        stale_responses_total=4,
    )
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=60.0,
        ),
    )
    ftm.set_staging_slot_floor(lambda targets: len(targets) * 10, 20)
    emitter = otel_metrics.ClusterOtelMetrics(
        ft_metrics_fn=lambda: {
            **ftm.metrics(rollout_session=mock_session),
            "ft/rollout/evicted_release_skips_total": 2.0,
        },
        meter_provider=self.provider,
    )
    self.addCleanup(emitter.close)

    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()
      _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
      self.assertEqual(
          otel_testing.points_by_attr(
              points, otel_registry.FT_FLEET_WORKERS_SPEC, "status"
          ),
          {"registered": 1.0, "pending_weight_sync": 1.0, "active": 2.0},
      )
      self.assertEqual(
          points[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 1.0)]
      )
      self.assertEqual(
          otel_testing.points_by_attr(
              points, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
          ),
          {"min_workers": 0.0, "staging_slots": 0.0},
      )
      events = otel_testing.points_by_attr(
          points, otel_registry.FT_EVENTS_SPEC, "event"
      )
      self.assertEqual(events["task_retry"], 3.0)
      self.assertEqual(events["task_unrecovered"], 1.0)
      self.assertEqual(events["stale_response"], 4.0)
      self.assertEqual(events["evicted_release_skip"], 2.0)

      # Dropping active-1 breaches min_workers (1 < 2) and slots (10 < 20).
      registry.unregister("active-1")
      ftm.check_rollout_capacity()
      now[0] = 117.5
      _, degraded = otel_testing.collect_metric_kinds_and_points(self.reader)
      self.assertEqual(
          degraded[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 0.5)]
      )
      self.assertEqual(
          otel_testing.points_by_attr(
              degraded, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
          ),
          {"min_workers": 17.5, "staging_slots": 17.5},
      )

      # Promoting pending-0 restores capacity and resets all degraded timers.
      worker_registry_testing.set_status(
          registry, "pending-0", worker_registry.AdmissionStatus.ACTIVE
      )
      ftm.check_rollout_capacity()
      _, recovered = otel_testing.collect_metric_kinds_and_points(self.reader)
      self.assertEqual(
          otel_testing.points_by_attr(
              recovered, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
          ),
          {"min_workers": 0.0, "staging_slots": 0.0},
      )

    emitter.close()
    emitter.close()  # Idempotent.
    self.assertEmpty(
        otel_testing.collect_metric_kinds_and_points(self.reader)[1]
    )

  @parameterized.named_parameters(
      dict(testcase_name="shutdown_stops_workers", stop_workers=True),
      dict(testcase_name="local_teardown_only", stop_workers=False),
  )
  def test_cluster_orchestrator_emits_pre_and_post_engine_and_detaches(
      self, stop_workers: bool
  ):
    registry = worker_registry.WorkerRegistry()
    _register_rollout_for_otel(registry, "r0")

    with mock.patch.object(
        otel_api, "get_meter_provider", return_value=self.provider
    ):
      cluster = orchestrator.ClusterOrchestrator(registry=registry)
      self.addCleanup(cluster.shutdown)

    _, pre_points = otel_testing.collect_metric_kinds_and_points(self.reader)
    self.assertEqual(
        otel_testing.points_by_attr(
            pre_points, otel_registry.FT_FLEET_WORKERS_SPEC, "status"
        ),
        {"registered": 1.0, "pending_weight_sync": 0.0, "active": 0.0},
    )
    self.assertEqual(
        pre_points[otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC.name], [({}, 1.0)]
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            pre_points, otel_registry.FT_FLEET_DEGRADED_SEC_SPEC, "reason"
        ),
        {"min_workers": 0.0, "staging_slots": 0.0},
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            pre_points, otel_registry.FT_EVENTS_SPEC, "event"
        ),
        {label: 0.0 for label, _ in otel_metrics.FT_EVENT_KEYS},
    )

    observed_during_run: dict[object, float] = {}

    def _run_program(engine, **kwargs):
      del kwargs
      self.assertIs(cluster.engine, engine)
      with mock.patch.object(
          engine,
          "fault_tolerance_metrics",
          return_value=otel_testing.full_ft_snapshot(
              **{"ft/rollout/evicted_release_skips_total": 5.0}
          ),
      ):
        _, post_points = otel_testing.collect_metric_kinds_and_points(
            self.reader
        )
        observed_during_run.update(
            otel_testing.points_by_attr(
                post_points, otel_registry.FT_EVENTS_SPEC, "event"
            )
        )

    program = mock.MagicMock(spec=rl_program.RLProgram)
    program.trainer_setup.return_value = None
    program.run.side_effect = _run_program
    cluster.run(program, bring_up=False)
    self.assertIsNotNone(cluster.engine)
    engine = cluster.engine
    self.addCleanup(lambda: asyncio.run(engine.close()))
    self.assertEqual(observed_during_run["evicted_release_skip"], 5.0)

    orchestrator._teardown_cluster(  # pylint: disable=protected-access
        cluster, stop_workers=stop_workers, abort=False
    )
    self.assertEmpty(
        otel_testing.collect_metric_kinds_and_points(self.reader)[1]
    )

  def test_cluster_orchestrator_init_failure_does_not_register_emitter(self):
    registry = worker_registry.WorkerRegistry()
    with (
        mock.patch.object(
            otel_api, "get_meter_provider", return_value=self.provider
        ),
        mock.patch.object(
            orchestrator.trajectory_store_lib.TunixTrajectoryStore,
            "from_config",
            side_effect=RuntimeError("bad trajectory store config"),
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, "bad trajectory store config"):
        orchestrator.ClusterOrchestrator(registry=registry)

    self.assertEmpty(
        otel_testing.collect_metric_kinds_and_points(self.reader)[1]
    )

  def test_orchestrator_attaches_cluster_gauge_and_detaches_on_shutdown(self):
    with mock.patch.object(
        otel_api, "get_meter_provider", return_value=self.provider
    ):
      orch = orchestrator.ClusterOrchestrator()
    self.addCleanup(orch.shutdown)

    handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    handle.submit.return_value = datatypes.Response()
    orch.registry.register_handle(
        "rollout-0",
        [datatypes.Role.ROLLOUT],
        handle,
        resources={datatypes.ALLOCATED_CHIPS_METADATA_KEY: 4},
    )
    worker_registry_testing.set_status(
        orch.registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )

    _, points = otel_testing.collect_metric_kinds_and_points(self.reader)
    by_pair = {
        (a["role"], a["status"]): v
        for a, v in points[otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name]
    }
    self.assertEqual(by_pair[("rollout", "active")], 4.0)
    self.assertEqual(by_pair[("rollout", "pending_weight_sync")], 0.0)
    self.assertEqual(by_pair[("all", "active")], 4.0)

    self.assertEqual(orch.registry.unregister_handle(handle), "rollout-0")
    _, points_after_evict = otel_testing.collect_metric_kinds_and_points(
        self.reader
    )
    by_pair_after_evict = {
        (a["role"], a["status"]): v
        for a, v in points_after_evict[
            otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name
        ]
    }
    self.assertEqual(by_pair_after_evict[("rollout", "active")], 0.0)
    self.assertEqual(
        by_pair_after_evict[("rollout", "pending_weight_sync")], 0.0
    )
    self.assertEqual(by_pair_after_evict[("all", "active")], 0.0)

    orch.shutdown()
    self.assertNotIn(
        otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name,
        otel_testing.collect_metric_kinds_and_points(self.reader)[1],
    )

  def test_orchestrator_shutdown_detaches_otel_gauges_before_teardown(self):
    with mock.patch.object(
        otel_api, "get_meter_provider", return_value=self.provider
    ):
      orch = orchestrator.ClusterOrchestrator()
    order: list[str] = []
    with (
        mock.patch.object(
            orch._cluster_otel_metrics,  # pylint: disable=protected-access
            "close",
            side_effect=lambda: order.append("cluster_otel"),
        ),
        mock.patch.object(
            orch.monitor, "close", side_effect=lambda: order.append("monitor")
        ),
        mock.patch.object(
            orch.lifecycle_driver,
            "shutdown",
            side_effect=lambda: order.append("lifecycle"),
        ),
        mock.patch.object(
            orch.registry,
            "close",
            side_effect=lambda: order.append("registry"),
        ),
    ):
      orch.shutdown()

    self.assertEqual(
        order, ["cluster_otel", "monitor", "lifecycle", "registry"]
    )

  def test_cluster_orchestrator_forwards_explicit_otel_meter_provider(self):
    registry = worker_registry.WorkerRegistry()

    def _make_handle(worker_id: str) -> mock.MagicMock:
      handle = mock.MagicMock(spec=remote_execution.ActorHandle)
      handle.submit.return_value = datatypes.Response()

      async def _asubmit(method: str, *args, **kwargs):
        del args, kwargs
        if method in ("prepare_weight_sync", "get_weight_sync_metadata"):
          return [
              weight_sync_coordinator.weight_sync.WorkUnitMetadata(
                  unit=weight_sync_coordinator.weight_sync.WorkUnitId(
                      job_name=worker_id
                  )
              )
          ]
        return datatypes.Response()

      handle.asubmit.side_effect = _asubmit
      return handle

    actor_handle = _make_handle("actor-0")
    rollout_handle = _make_handle("rollout-0")
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], actor_handle)
    registry.register_handle(
        "rollout-0",
        [datatypes.Role.ROLLOUT],
        rollout_handle,
        resources={datatypes.ALLOCATED_CHIPS_METADATA_KEY: 4},
    )
    worker_registry_testing.set_status(
        registry, "actor-0", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )

    isolated_reader = sdk_export.InMemoryMetricReader()
    isolated_provider = sdk_metrics.MeterProvider(
        metric_readers=[isolated_reader]
    )
    self.addCleanup(isolated_provider.shutdown)

    # Patch the global provider to `self.provider` so this test verifies that
    # explicit `otel_meter_provider` routes FT, cluster, and weight-sync
    # telemetry strictly to `isolated_provider` without leaking to the global
    # provider.
    with mock.patch.object(
        otel_api, "get_meter_provider", return_value=self.provider
    ):
      cluster = orchestrator.ClusterOrchestrator(
          registry=registry,
          weight_sync_handler=weight_sync_coordinator.NullHandler(),
          otel_meter_provider=isolated_provider,
      )
      self.addCleanup(cluster.shutdown)
      engine = cluster._create_engine()  # pylint: disable=protected-access
      self.addCleanup(lambda: asyncio.run(engine.close()))
      asyncio.run(engine.sync_weights(policy_version=1))

    _, isolated_points = otel_testing.collect_metric_kinds_and_points(
        isolated_reader
    )
    self.assertEqual(
        otel_testing.points_by_attr(
            isolated_points, otel_registry.FT_FLEET_WORKERS_SPEC, "status"
        ),
        {"registered": 0.0, "pending_weight_sync": 0.0, "active": 1.0},
    )
    by_pair = {
        (a["role"], a["status"]): v
        for a, v in isolated_points[
            otel_registry.CLUSTER_ALLOCATED_CHIPS_SPEC.name
        ]
    }
    self.assertEqual(by_pair[("rollout", "active")], 4.0)
    collected = otel_testing.collect_metrics(isolated_reader)
    phase_points = collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name]
    self.assertEqual(
        {attrs["phase"] for _, _, attrs in phase_points},
        set(otel_registry.WEIGHT_SYNC_PHASES),
    )
    self.assertEmpty(otel_testing.collect_metrics(self.reader))

  def test_resolve_trajectory_store_and_run_id_validation_and_fallbacks(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      # Injected FileTrajectoryStore without run_id raises on to_config() /
      # to_redacted_config(); full ClusterOrchestrator construction and worker
      # verification with explicit run_id still succeed cleanly.
      no_run_store = file_store.FileTrajectoryStore(
          epath.Path(tmpdir) / "no_run"
      )
      orch = _trajectory_store_orchestrator(
          trajectory_store=no_run_store, run_id="explicit_run"
      )
      self.addCleanup(orch.shutdown)
      self.assertIs(orch.trajectory_store, no_run_store)
      self.assertEqual(orch._run_id, "explicit_run")  # pylint: disable=protected-access
      orch._verify_rollout_trajectory_store_configs([])  # pylint: disable=protected-access
      with self.assertRaisesRegex(ValueError, "does not match"):
        orch._verify_rollout_trajectory_store_configs([  # pylint: disable=protected-access
            datatypes.WorkerInfo(
                worker_id="rollout-0",
                roles=[datatypes.Role.ROLLOUT.value],
                resources={
                    "trajectory_store_config": {
                        "backend": "file",
                        "root_dir": tmpdir,
                        "run_id": "other",
                    }
                },
            )
        ])

      # Injected store with configured run_id: None inherits it; conflicting
      # explicit run_id raises ValueError.
      scoped_store = file_store.FileTrajectoryStore(
          epath.Path(tmpdir) / "scoped",
          run_id="store_run",
      )
      _, inherited = orchestrator._resolve_trajectory_store_and_run_id(  # pylint: disable=protected-access
          scoped_store, None, None
      )
      self.assertEqual(inherited, "store_run")
      with self.assertRaisesRegex(ValueError, "Conflicting run_id"):
        orchestrator._resolve_trajectory_store_and_run_id(  # pylint: disable=protected-access
            scoped_store, None, "other_run"
        )

      # Conflicting trajectory_store_config['run_id'] raises ValueError.
      with self.assertRaisesRegex(ValueError, "Conflicting run_id"):
        orchestrator._resolve_trajectory_store_and_run_id(  # pylint: disable=protected-access
            None,
            {"backend": "file", "root_dir": tmpdir, "run_id": "cfg_run"},
            "other_run",
        )


if __name__ == "__main__":
  absltest.main()
