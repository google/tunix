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

"""Unit tests for concurrent heartbeat polling and executor lifecycle."""

import concurrent.futures
import threading
from unittest import mock
from absl.testing import absltest
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import fault_tolerance_manager
from tunix.rl.infra.orchestrator import health_monitor
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import mock_worker
from tunix.rl.infra.worker import remote_execution
from tunix.tests.rl import worker_registry_testing

WorkerState = datatypes.WorkerState


class HealthMonitorTest(absltest.TestCase):

  def _registry(self, worker) -> worker_registry.WorkerRegistry:
    registry = worker_registry.WorkerRegistry()
    registry.register(worker)
    return registry

  def test_poll_returns_current_reports(self):
    worker = mock_worker.MockWorker("w0", roles={"trainer"})
    worker._state = WorkerState.READY
    monitor = health_monitor.HealthMonitor(self._registry(worker))
    self.addCleanup(monitor.close)
    reports = monitor.poll()
    self.assertEqual(reports["w0"].state, WorkerState.READY)

  def test_poll_skips_unregistered_worker(self):
    registry = worker_registry.WorkerRegistry()
    monitor = health_monitor.HealthMonitor(registry)
    self.addCleanup(monitor.close)
    missing_target = (
        datatypes.WorkerInfo(
            worker_id="missing", roles=frozenset({datatypes.Role.ROLLOUT})
        ),
        mock.MagicMock(spec=remote_execution.ActorHandle),
    )
    with mock.patch.object(
        registry, "targets", autospec=True, return_value=[missing_target]
    ):
      with self.assertLogs(level="WARNING") as logs:
        reports = monitor.poll()
      self.assertEmpty(reports)
      self.assertIn(
          "unregistered or re-registered concurrently", logs.output[0]
      )
    missing_target[1].submit.assert_not_called()

  def test_poll_skips_displaced_handle_on_concurrent_re_registration(self):
    registry = worker_registry.WorkerRegistry()
    monitor = health_monitor.HealthMonitor(registry)
    self.addCleanup(monitor.close)
    old_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    old_handle.submit.side_effect = RuntimeError("closed displaced handle")
    new_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    info = registry.register_handle(
        "w0", [datatypes.Role.ROLLOUT], new_handle, override=True
    )
    with mock.patch.object(
        registry, "targets", autospec=True, return_value=[(info, old_handle)]
    ):
      with self.assertLogs(level="WARNING") as logs:
        reports = monitor.poll()
    self.assertEmpty(reports)
    self.assertIn("unregistered or re-registered concurrently", logs.output[0])
    old_handle.submit.assert_not_called()

  def test_poll_skips_handle_displaced_or_unregistered_during_heartbeat(self):
    registry = worker_registry.WorkerRegistry()
    monitor = health_monitor.HealthMonitor(registry)
    self.addCleanup(monitor.close)

    old_displaced = mock.MagicMock(spec=remote_execution.ActorHandle)
    replacement = mock.MagicMock(spec=remote_execution.ActorHandle)

    def _displace_during_submit(_):
      registry.register_handle(
          "w-rejoined", [datatypes.Role.ROLLOUT], replacement, override=True
      )
      raise RuntimeError("displaced handle closed mid-RPC")

    old_displaced.submit.side_effect = _displace_during_submit
    registry.register_handle(
        "w-rejoined", [datatypes.Role.ROLLOUT], old_displaced
    )

    unregistered = mock.MagicMock(spec=remote_execution.ActorHandle)

    def _unregister_during_submit(_):
      registry.unregister_handle(unregistered)
      raise RuntimeError("unregistered handle closed mid-RPC")

    unregistered.submit.side_effect = _unregister_during_submit
    registry.register_handle(
        "w-evicted", [datatypes.Role.ROLLOUT], unregistered
    )

    healthy = mock.MagicMock(spec=remote_execution.ActorHandle)
    healthy.submit.return_value = datatypes.HealthReport(
        state=WorkerState.READY
    )
    registry.register_handle("w-healthy", [datatypes.Role.ACTOR], healthy)

    with self.assertLogs(level="WARNING") as logs:
      reports = monitor.poll()

    self.assertEqual(
        {wid: r.state for wid, r in reports.items()},
        {"w-healthy": WorkerState.READY},
    )
    self.assertLen(logs.output, 2)
    old_displaced.submit.assert_called_once_with("heartbeat")
    unregistered.submit.assert_called_once_with("heartbeat")
    replacement.submit.assert_not_called()

  def test_poll_filters_by_admission_status(self):
    registry = worker_registry.WorkerRegistry()
    h_active = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_active.submit.return_value = datatypes.HealthReport(
        state=WorkerState.READY
    )
    h_pending = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_pending.submit.return_value = datatypes.HealthReport(
        state=WorkerState.READY
    )
    h_registered = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_registered.submit.side_effect = RuntimeError("still initializing")
    registry.register_handle("w-active", [datatypes.Role.ACTOR], h_active)
    registry.register_handle("w-pending", [datatypes.Role.ROLLOUT], h_pending)
    registry.register_handle(
        "w-registered", [datatypes.Role.ROLLOUT], h_registered
    )
    worker_registry_testing.set_status(
        registry, "w-active", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry,
        "w-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )

    with health_monitor.HealthMonitor(registry) as monitor:
      reports = monitor.poll(
          statuses=(
              worker_registry.AdmissionStatus.ACTIVE,
              worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
          )
      )

    self.assertEqual(
        {wid: r.state for wid, r in reports.items()},
        {"w-active": WorkerState.READY, "w-pending": WorkerState.READY},
    )
    h_active.submit.assert_called_once_with("heartbeat")
    h_pending.submit.assert_called_once_with("heartbeat")
    h_registered.submit.assert_not_called()

  def test_close_shuts_down_owned_executor(self):
    registry = worker_registry.WorkerRegistry()
    monitor = health_monitor.HealthMonitor(registry)
    monitor.close()
    with self.assertRaisesRegex(
        RuntimeError, "cannot schedule new futures after shutdown"
    ):
      monitor._executor.submit(lambda: None)

  def test_injected_executor_not_shut_down_by_close(self):
    registry = worker_registry.WorkerRegistry()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
      monitor = health_monitor.HealthMonitor(registry, executor=executor)
      monitor.close()
      future = executor.submit(lambda: 42)
      self.assertEqual(future.result(), 42)

  def test_context_manager_closes_monitor(self):
    registry = worker_registry.WorkerRegistry()
    with health_monitor.HealthMonitor(registry) as monitor:
      pass
    with self.assertRaisesRegex(
        RuntimeError, "cannot schedule new futures after shutdown"
    ):
      monitor._executor.submit(lambda: None)

  def test_poll_cancels_remaining_futures_on_exception(self):
    worker0 = mock_worker.MockWorker("w0", roles={"trainer"})
    worker1 = mock_worker.MockWorker("w1", roles={"trainer"})
    registry = worker_registry.WorkerRegistry()
    registry.register(worker0)
    registry.register(worker1)
    monitor = health_monitor.HealthMonitor(registry, max_workers=1)
    self.addCleanup(monitor.close)
    with mock.patch.object(
        worker0, "heartbeat", side_effect=RuntimeError("heartbeat failed")
    ):
      with mock.patch.object(
          worker1,
          "heartbeat",
          return_value=datatypes.HealthReport(state=WorkerState.READY),
      ) as mock_hb1:
        with self.assertRaisesRegex(RuntimeError, "heartbeat failed"):
          monitor.poll()
        self.assertEqual(mock_hb1.call_count, 0)
    self.assertEqual(
        monitor._executor.submit(lambda: "clean").result(), "clean"
    )

  def test_default_max_workers_polls_above_32_concurrently(self):
    fleet_size = 40
    barrier = threading.Barrier(fleet_size, timeout=5.0)
    registry = worker_registry.WorkerRegistry()

    def _heartbeat(method_name):
      del method_name
      barrier.wait()
      return datatypes.HealthReport(state=WorkerState.READY)

    for i in range(fleet_size):
      handle = mock.MagicMock(spec=remote_execution.ActorHandle)
      handle.submit.side_effect = _heartbeat
      registry.register_handle(f"w{i}", [datatypes.Role.ROLLOUT], handle)

    with health_monitor.HealthMonitor(registry) as monitor:
      reports = monitor.poll()

    self.assertLen(reports, fleet_size)

  def test_invalid_max_workers_raises(self):
    registry = worker_registry.WorkerRegistry()
    for bad_value in (0, -1):
      with self.assertRaisesRegex(ValueError, "max_workers must be >= 1"):
        health_monitor.HealthMonitor(registry, max_workers=bad_value)
    for bad_type in (True, "4", 1.5):
      with self.assertRaisesRegex(TypeError, "max_workers must be an int"):
        health_monitor.HealthMonitor(
            registry, max_workers=bad_type  # pytype: disable=wrong-arg-types
        )

  def _register_ready_workers(
      self, registry: worker_registry.WorkerRegistry, count: int
  ) -> None:
    for i in range(count):
      handle = mock.MagicMock(spec=remote_execution.ActorHandle)
      handle.submit.return_value = datatypes.HealthReport(
          state=WorkerState.READY
      )
      registry.register_handle(f"w{i}", [datatypes.Role.ROLLOUT], handle)

  def test_poll_warns_when_fleet_exceeds_max_workers(self):
    registry = worker_registry.WorkerRegistry()
    self._register_ready_workers(registry, 3)
    interval_s = health_monitor._OVER_CAP_WARNING_INTERVAL_S

    with mock.patch.object(
        health_monitor.time, "monotonic", autospec=True
    ) as monotonic:
      with health_monitor.HealthMonitor(registry, max_workers=2) as monitor:
        monotonic.return_value = 1000.0
        with self.assertLogs(level="WARNING") as logs:
          reports = monitor.poll()
        # Rate-limited: a poll inside the interval does not warn again.
        monotonic.return_value = 1000.0 + interval_s - 1.0
        with self.assertNoLogs(level="WARNING"):
          monitor.poll()
        # Once the interval has passed, the next poll warns again.
        monotonic.return_value = 1000.0 + interval_s
        with self.assertLogs(level="WARNING") as rearmed_logs:
          monitor.poll()

    self.assertLen(reports, 3)
    self.assertIn("3 workers exceed max_workers=2", logs.output[0])
    self.assertIn("in 2 waves", logs.output[0])
    self.assertIn("3 workers exceed max_workers=2", rearmed_logs.output[0])

  def test_poll_does_not_warn_when_fleet_equals_max_workers(self):
    registry = worker_registry.WorkerRegistry()
    self._register_ready_workers(registry, 2)

    with health_monitor.HealthMonitor(registry, max_workers=2) as monitor:
      with self.assertNoLogs(level="WARNING"):
        reports = monitor.poll()

    self.assertLen(reports, 2)

  def test_poll_does_not_warn_with_injected_executor(self):
    registry = worker_registry.WorkerRegistry()
    self._register_ready_workers(registry, 3)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
      monitor = health_monitor.HealthMonitor(
          registry, max_workers=2, executor=executor
      )
      with self.assertNoLogs(level="WARNING"):
        reports = monitor.poll()

    self.assertLen(reports, 3)

  def test_poll_with_ft_callback_absorbs_blip_resets_and_evicts_past_budget(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    ready = datatypes.HealthReport(state=WorkerState.READY)
    actor_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    actor_h.submit.return_value = ready
    r0_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    r1_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    r1_h.submit.return_value = ready
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], actor_h)
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], r0_h)
    registry.register_handle("rollout-1", [datatypes.Role.ROLLOUT], r1_h)

    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True, poll_retry_budget_s=10.0
        ),
    )
    caller_tid = threading.get_ident()
    callback_tids: list[int] = []

    def _on_result(handle, exc):
      callback_tids.append(threading.get_ident())
      return ftm.on_heartbeat_result(handle, exc)

    now = [0.0]
    with (
        mock.patch.object(
            fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
        ),
        health_monitor.HealthMonitor(
            registry, on_heartbeat_result=_on_result
        ) as monitor,
    ):
      r0_h.submit.side_effect = ConnectionError("blip")
      self.assertCountEqual(monitor.poll(), ["actor-0", "rollout-1"])
      self.assertIn("rollout-0", registry)

      now[0] = 5.0
      r0_h.submit.side_effect = None
      r0_h.submit.return_value = ready
      self.assertCountEqual(
          monitor.poll(), ["actor-0", "rollout-0", "rollout-1"]
      )

      now[0] = 10.0
      r0_h.submit.side_effect = ConnectionError("dead")
      self.assertCountEqual(monitor.poll(), ["actor-0", "rollout-1"])
      self.assertIn("rollout-0", registry)

      now[0] = 20.0
      self.assertCountEqual(monitor.poll(), ["actor-0", "rollout-1"])
      self.assertNotIn("rollout-0", registry)
      r0_h.sync_close.assert_called_once_with()
      self.assertIn("rollout-1", registry)
      self.assertIn("actor-0", registry)

    self.assertTrue(callback_tids)
    self.assertEqual(set(callback_tids), {caller_tid})

  def test_poll_with_ft_callback_raises_on_actor_and_fused_failure(self):
    for wid, roles in (
        ("actor-0", [datatypes.Role.ACTOR]),
        ("fused-0", [datatypes.Role.ACTOR, datatypes.Role.ROLLOUT]),
    ):
      with self.subTest(wid=wid):
        registry = worker_registry.WorkerRegistry()
        handle = mock.MagicMock(spec=remote_execution.ActorHandle)
        handle.submit.side_effect = RuntimeError(f"{wid} boom")
        registry.register_handle(wid, roles, handle)
        ftm = fault_tolerance_manager.FaultToleranceManager(
            registry,
            config=datatypes.FaultToleranceConfig(
                enabled=True, poll_retry_budget_s=0.0
            ),
        )
        with health_monitor.HealthMonitor(
            registry, on_heartbeat_result=ftm.on_heartbeat_result
        ) as monitor:
          with self.assertRaisesRegex(RuntimeError, f"{wid} boom"):
            monitor.poll()
        self.assertIn(wid, registry)

  def test_poll_default_raises_on_rollout_and_base_exception_bypasses_callback(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    handle.submit.side_effect = RuntimeError("rollout failed")
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], handle)
    with health_monitor.HealthMonitor(registry) as default_monitor:
      with self.assertRaisesRegex(RuntimeError, "rollout failed"):
        default_monitor.poll()

    on_result = mock.MagicMock(return_value=True)
    handle.submit.side_effect = KeyboardInterrupt()
    with health_monitor.HealthMonitor(
        registry, on_heartbeat_result=on_result
    ) as monitor:
      with self.assertRaises(KeyboardInterrupt):
        monitor.poll()
    on_result.assert_not_called()

  def test_poll_displaced_handle_does_not_invoke_result_callback(self):
    registry = worker_registry.WorkerRegistry()
    old_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    new_h = mock.MagicMock(spec=remote_execution.ActorHandle)

    def _displace(_):
      registry.register_handle(
          "rollout-0", [datatypes.Role.ROLLOUT], new_h, override=True
      )
      raise RuntimeError("closed")

    old_h.submit.side_effect = _displace
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], old_h)
    on_result = mock.MagicMock(return_value=True)
    with health_monitor.HealthMonitor(
        registry, on_heartbeat_result=on_result
    ) as monitor:
      self.assertEmpty(monitor.poll())
    on_result.assert_not_called()


if __name__ == "__main__":
  absltest.main()
