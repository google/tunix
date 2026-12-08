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

from unittest import mock

from absl.testing import absltest
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.orchestrator import fault_tolerance_manager
from tunix.dist_rl.orchestrator import lifecycle
from tunix.dist_rl.orchestrator import worker_registry
from tunix.dist_rl.weight_sync import weight_sync_coordinator
from tunix.dist_rl.worker import remote_execution
from tunix.dist_rl.worker import task_session
from tunix.tests.rl import worker_registry_testing


class FaultToleranceManagerTest(absltest.TestCase):

  def test_default_and_custom_config(self):
    registry = worker_registry.WorkerRegistry()
    default_ftm = fault_tolerance_manager.FaultToleranceManager(registry)
    self.assertEqual(default_ftm.config, datatypes.FaultToleranceConfig())
    self.assertTrue(default_ftm.config.enabled)
    self.assertEqual(default_ftm.config.min_active_rollout_ratio, 0.5)

    custom_cfg = datatypes.FaultToleranceConfig(
        enabled=False, max_task_retries=3
    )
    custom_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry, config=custom_cfg
    )
    self.assertEqual(custom_ftm.config, custom_cfg)
    self.assertFalse(custom_ftm.config.enabled)

  def test_task_session_fault_tolerance_config_derivation(self):
    registry = worker_registry.WorkerRegistry()
    disabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=False, max_task_retries=4
        ),
    )
    self.assertEqual(
        disabled_ftm.task_session_fault_tolerance_config(),
        task_session.TaskSessionFaultToleranceConfig(
            max_task_retries=0,
            on_worker_unreachable=None,
        ),
    )

    enabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(enabled=True, max_task_retries=4),
    )
    self.assertEqual(
        enabled_ftm.task_session_fault_tolerance_config(),
        task_session.TaskSessionFaultToleranceConfig(
            max_task_retries=4,
            on_worker_unreachable=enabled_ftm.on_worker_unreachable,
        ),
    )

  def test_weight_sync_fault_tolerance_config_derivation(self):
    registry = worker_registry.WorkerRegistry()
    disabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=False, max_weight_sync_retries=3
        ),
    )
    self.assertEqual(
        disabled_ftm.weight_sync_fault_tolerance_config(),
        weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            on_destination_failed=(
                disabled_ftm.on_weight_sync_destination_failed
            ),
            max_retries=3,
            evictable_statuses=frozenset(
                {worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC}
            ),
        ),
    )

    enabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True, max_weight_sync_retries=3
        ),
    )
    self.assertEqual(
        enabled_ftm.weight_sync_fault_tolerance_config(),
        weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            on_destination_failed=enabled_ftm.on_weight_sync_destination_failed,
            max_retries=3,
            evictable_statuses=None,
        ),
    )

  def test_on_worker_unreachable_evicts_registered_handle(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h0)
    registry.register_handle("rollout-1", [datatypes.Role.ROLLOUT], h1)
    ftm = fault_tolerance_manager.FaultToleranceManager(registry)
    self.assertEqual(ftm.metrics()["ft/evictions_total/task_session"], 0.0)

    ftm.on_worker_unreachable(h0, ConnectionError("peer reset connection"))

    self.assertNotIn("rollout-0", registry)
    h0.sync_close.assert_called_once()
    # Calling a second time on an already evicted handle is a safe no-op.
    ftm.on_worker_unreachable(h0, ConnectionError("duplicate"))
    h0.sync_close.assert_called_once()
    self.assertEqual(ftm.metrics()["ft/evictions_total/task_session"], 1.0)

    ftm.on_weight_sync_destination_failed(h1, RuntimeError("bind failed"))
    self.assertNotIn("rollout-1", registry)
    h1.sync_close.assert_called_once()
    ftm.on_weight_sync_destination_failed(h1, RuntimeError("duplicate"))
    h1.sync_close.assert_called_once()
    self.assertEqual(ftm.metrics()["ft/evictions_total/task_session"], 1.0)

  def test_weight_sync_eviction_arms_capacity_grace_timer(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h0)
    registry.register_handle("rollout-1", [datatypes.Role.ROLLOUT], h1)
    worker_registry_testing.set_status(
        registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry, "rollout-1", worker_registry.AdmissionStatus.ACTIVE
    )
    now = [100.0]
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm = fault_tolerance_manager.FaultToleranceManager(
          registry,
          config=datatypes.FaultToleranceConfig(
              enabled=True,
              min_active_rollout_ratio=0.75,
              min_active_rollout_grace_s=10.0,
          ),
      )
      ftm.check_rollout_capacity()
      ftm.on_weight_sync_destination_failed(h1, ConnectionError("gone"))
      now[0] = 110.0
      with self.assertRaises(fault_tolerance_manager.RolloutCapacityError):
        ftm.check_rollout_capacity()

  def test_metrics_aggregates_fleet_gauges_and_counters(self):
    registry = worker_registry.WorkerRegistry()
    for idx in range(3):
      h_active = mock.MagicMock(spec=remote_execution.ActorHandle)
      registry.register_handle(
          f"active-{idx}", [datatypes.Role.ROLLOUT], h_active
      )
      worker_registry_testing.set_status(
          registry, f"active-{idx}", worker_registry.AdmissionStatus.ACTIVE
      )
    for idx in range(2):
      h_pending = mock.MagicMock(spec=remote_execution.ActorHandle)
      registry.register_handle(
          f"pending-{idx}", [datatypes.Role.ROLLOUT], h_pending
      )
      worker_registry_testing.set_status(
          registry,
          f"pending-{idx}",
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
    registry.register_handle(
        "registered-0",
        [datatypes.Role.ROLLOUT],
        mock.MagicMock(spec=remote_execution.ActorHandle),
    )
    h_evict = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("evict-0", [datatypes.Role.ROLLOUT], h_evict)

    mock_lifecycle = mock.MagicMock(
        spec=lifecycle.LifecycleDriver,
        bring_up_failures_total=4,
    )
    mock_session = mock.MagicMock(
        spec=task_session.TaskSession,
        task_retries_total=5,
        task_unrecovered_total=6,
        stale_responses_total=7,
    )
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        lifecycle_driver=mock_lifecycle,
    )
    ftm.on_worker_unreachable(h_evict, ConnectionError("evicted"))
    ftm.record_rejoin_promoted()
    ftm.record_rejoin_promoted()

    self.assertEqual(
        ftm.metrics(rollout_session=mock_session),
        {
            "ft/fleet/rollout_registered": 1.0,
            "ft/fleet/rollout_pending_weight_sync": 2.0,
            "ft/fleet/rollout_active": 3.0,
            "ft/fleet/rollout_active_ratio": 1.0,
            "ft/fleet/degraded_sec/active_ratio": 0.0,
            "ft/fleet/degraded_sec/min_workers": 0.0,
            "ft/fleet/degraded_sec/staging_slots": 0.0,
            "ft/evictions_total/task_session": 1.0,
            "ft/rollout/task_retries_total": 5.0,
            "ft/rollout/task_unrecovered_total": 6.0,
            "ft/rollout/stale_responses_total": 7.0,
            "ft/rejoin/promoted_total": 2.0,
            "ft/rejoin/bring_up_failures_total": 4.0,
        },
    )

    minimal_ftm = fault_tolerance_manager.FaultToleranceManager(
        worker_registry.WorkerRegistry()
    )
    self.assertEqual(
        minimal_ftm.metrics(),
        {
            "ft/fleet/rollout_registered": 0.0,
            "ft/fleet/rollout_pending_weight_sync": 0.0,
            "ft/fleet/rollout_active": 0.0,
            "ft/fleet/rollout_active_ratio": 1.0,
            "ft/fleet/degraded_sec/active_ratio": 0.0,
            "ft/fleet/degraded_sec/min_workers": 0.0,
            "ft/fleet/degraded_sec/staging_slots": 0.0,
            "ft/evictions_total/task_session": 0.0,
            "ft/rollout/task_retries_total": 0.0,
            "ft/rollout/task_unrecovered_total": 0.0,
            "ft/rollout/stale_responses_total": 0.0,
            "ft/rejoin/promoted_total": 0.0,
            "ft/rejoin/bring_up_failures_total": 0.0,
        },
    )

  def test_check_rollout_capacity_not_armed_before_first_active_worker(self):
    registry = worker_registry.WorkerRegistry()
    registry.register_handle(
        "reg-0",
        [datatypes.Role.ROLLOUT],
        mock.MagicMock(spec=remote_execution.ActorHandle),
    )
    registry.register_handle(
        "pending-0",
        [datatypes.Role.ROLLOUT],
        mock.MagicMock(spec=remote_execution.ActorHandle),
    )
    worker_registry_testing.set_status(
        registry,
        "pending-0",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=1.0,
            min_active_rollout_grace_s=0.0,
        ),
    )
    ftm.check_rollout_capacity()
    self.assertEqual(ftm.metrics()["ft/fleet/rollout_active_ratio"], 1.0)

  def test_check_rollout_capacity_strictly_below_boundary_and_grace_window(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    for idx in range(4):
      registry.register_handle(
          f"r-{idx}",
          [datatypes.Role.ROLLOUT],
          mock.MagicMock(spec=remote_execution.ActorHandle),
      )
      worker_registry_testing.set_status(
          registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
      )
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=0.5,
            min_active_rollout_grace_s=10.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()

      # Exact boundary (2/4 == 0.5) is not strictly below threshold; timer stays
      # disarmed even after 100s.
      registry.unregister("r-0")
      registry.unregister("r-1")
      now[0] = 100.0
      ftm.check_rollout_capacity()
      self.assertEqual(ftm.metrics()["ft/fleet/rollout_active_ratio"], 0.5)

      # Dropping strictly below (1/4 == 0.25 < 0.5) starts the grace timer at
      # t=100.0, holds through t=109.9, and raises at t=110.0 with peak=4
      # intact.
      registry.unregister("r-2")
      ftm.check_rollout_capacity()
      self.assertEqual(ftm.metrics()["ft/fleet/rollout_active_ratio"], 0.25)
      self.assertEqual(ftm.metrics()["ft/fleet/degraded_sec/active_ratio"], 0.0)
      now[0] = 109.9
      self.assertAlmostEqual(
          ftm.metrics()["ft/fleet/degraded_sec/active_ratio"], 9.9
      )
      ftm.check_rollout_capacity()
      now[0] = 110.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"for 10\.0s \(grace 10\.0s\): 1/4 active \(0\.250 < 0\.500\)",
      ):
        ftm.check_rollout_capacity()

  def test_check_rollout_capacity_recovery_resets_timer_and_late_join_raises_peak(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    for idx in range(2):
      registry.register_handle(
          f"r-{idx}",
          [datatypes.Role.ROLLOUT],
          mock.MagicMock(spec=remote_execution.ActorHandle),
      )
      worker_registry_testing.set_status(
          registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
      )
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=0.75,
            min_active_rollout_grace_s=10.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()

      # Drop to 1/2 (0.5 < 0.75) for 9s, then recover to 2/2 before grace
      # expires.
      registry.unregister("r-1")
      ftm.check_rollout_capacity()
      now[0] = 9.0
      ftm.check_rollout_capacity()

      registry.register_handle(
          "r-1",
          [datatypes.Role.ROLLOUT],
          mock.MagicMock(spec=remote_execution.ActorHandle),
      )
      worker_registry_testing.set_status(
          registry, "r-1", worker_registry.AdmissionStatus.ACTIVE
      )
      now[0] = 9.5
      ftm.check_rollout_capacity()

      # Promote 2 late joiners so peak rises to 4 (4/4).
      for idx in (2, 3):
        registry.register_handle(
            f"r-{idx}",
            [datatypes.Role.ROLLOUT],
            mock.MagicMock(spec=remote_execution.ActorHandle),
        )
        worker_registry_testing.set_status(
            registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
        )
      now[0] = 10.0
      ftm.check_rollout_capacity()

      # Evicting 2 workers drops to 2/4 (0.5 < 0.75 against new peak=4) and must
      # start a fresh 10s grace window at t=10.0 rather than reusing t=0.0.
      registry.unregister("r-2")
      registry.unregister("r-3")
      ftm.check_rollout_capacity()
      now[0] = 19.9
      ftm.check_rollout_capacity()
      now[0] = 20.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"for 10\.0s \(grace 10\.0s\): 2/4 active \(0\.500 < 0\.750\)",
      ):
        ftm.check_rollout_capacity()

  def test_check_rollout_capacity_ignored_when_disabled_and_metrics_is_pure(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    for idx in range(4):
      registry.register_handle(
          f"r-{idx}",
          [datatypes.Role.ROLLOUT],
          mock.MagicMock(spec=remote_execution.ActorHandle),
      )
      worker_registry_testing.set_status(
          registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
      )
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=False,
            min_active_rollout_ratio=1.0,
            min_active_rollout_grace_s=0.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", return_value=0.0
    ) as mock_monotonic:
      # metrics() is a pure read: reports 1.0 without mutating peak or calling
      # _monotonic.
      self.assertEqual(ftm.metrics()["ft/fleet/rollout_active_ratio"], 1.0)
      self.assertEqual(ftm._peak_active_rollout_workers, 0)
      mock_monotonic.assert_not_called()

      ftm.check_rollout_capacity()
      registry.unregister("r-0")
      registry.unregister("r-1")
      ftm.check_rollout_capacity()
      mock_monotonic.assert_not_called()
      self.assertEqual(ftm.metrics()["ft/fleet/rollout_active_ratio"], 0.5)

  def test_on_worker_unreachable_arms_capacity_grace_timer_without_raising(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    handles = [
        mock.create_autospec(remote_execution.ActorHandle, instance=True)
        for _ in range(2)
    ]
    for idx, handle in enumerate(handles):
      registry.register_handle(f"r-{idx}", [datatypes.Role.ROLLOUT], handle)
      worker_registry_testing.set_status(
          registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
      )
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=1.0,
            min_active_rollout_grace_s=10.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()

      # Eviction at t=2.0 starts the grace timer immediately; advancing to
      # t=12.0 without intermediate check_rollout_capacity() calls must raise
      # on the first check.
      now[0] = 2.0
      ftm.on_worker_unreachable(handles[1], RuntimeError("lost"))
      self.assertEqual(ftm.metrics()["ft/evictions_total/task_session"], 1.0)
      now[0] = 12.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"for 10\.0s \(grace 10\.0s\): 1/2 active \(0\.500 < 1\.000\)",
      ):
        ftm.check_rollout_capacity()

    # Even with zero grace, on_worker_unreachable must not raise inside
    # TaskSession's callback.
    zero_grace_registry = worker_registry.WorkerRegistry()
    zero_grace_handles = [
        mock.create_autospec(remote_execution.ActorHandle, instance=True)
        for _ in range(2)
    ]
    for idx, handle in enumerate(zero_grace_handles):
      zero_grace_registry.register_handle(
          f"r-{idx}", [datatypes.Role.ROLLOUT], handle
      )
      worker_registry_testing.set_status(
          zero_grace_registry,
          f"r-{idx}",
          worker_registry.AdmissionStatus.ACTIVE,
      )
    zero_grace_ftm = fault_tolerance_manager.FaultToleranceManager(
        zero_grace_registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=1.0,
            min_active_rollout_grace_s=0.0,
        ),
    )
    zero_grace_ftm.check_rollout_capacity()
    zero_grace_ftm.on_worker_unreachable(
        zero_grace_handles[1], RuntimeError("lost")
    )
    self.assertEqual(
        zero_grace_ftm.metrics()["ft/evictions_total/task_session"], 1.0
    )
    with self.assertRaises(fault_tolerance_manager.RolloutCapacityError):
      zero_grace_ftm.check_rollout_capacity()

  def test_staging_slot_floor_arms_on_eviction_and_recovers(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.create_autospec(remote_execution.ActorHandle, instance=True)
    h1 = mock.create_autospec(remote_execution.ActorHandle, instance=True)
    for idx, h in enumerate((h0, h1)):
      registry.register_handle(
          f"r-{idx}",
          [datatypes.Role.ROLLOUT],
          h,
          resources={"slots": 4},
      )
      worker_registry_testing.set_status(
          registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
      )
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=0.5,
            min_active_rollout_grace_s=10.0,
        ),
    )
    ftm.set_staging_slot_floor(
        lambda targets: sum(
            int(info.resources["slots"]) for info, _ in targets
        ),
        required_slots=6,
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()  # 8 >= 6 slots, 2/2 active

      # Evicting r-1 at t=5.0 keeps ratio 1/2 == 0.5 (>= 0.5), yet drops slots
      # to 4 < 6: `on_worker_unreachable` must arm the staging grace timer at
      # t=5.0 immediately without raising inside the callback.
      now[0] = 5.0
      ftm.on_worker_unreachable(h1, ConnectionError("peer died"))
      now[0] = 14.9
      snap = ftm.metrics()
      self.assertEqual(snap["ft/fleet/degraded_sec/active_ratio"], 0.0)
      self.assertAlmostEqual(snap["ft/fleet/degraded_sec/staging_slots"], 9.9)
      ftm.check_rollout_capacity()
      now[0] = 15.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"staging slots remained below required bound for 10\.0s"
          r" \(grace 10\.0s\): 4 < 6 across 1 worker\(s\)",
      ):
        ftm.check_rollout_capacity()

      # Recovery resets the timer; clearing the floor disables checks.
      h1_rejoined = mock.create_autospec(
          remote_execution.ActorHandle, instance=True
      )
      registry.register_handle(
          "r-1",
          [datatypes.Role.ROLLOUT],
          h1_rejoined,
          resources={"slots": 4},
      )
      worker_registry_testing.set_status(
          registry, "r-1", worker_registry.AdmissionStatus.ACTIVE
      )
      now[0] = 20.0
      ftm.check_rollout_capacity()
      self.assertEqual(
          ftm.metrics()["ft/fleet/degraded_sec/staging_slots"], 0.0
      )
      registry.unregister("r-1")
      now[0] = 30.0
      ftm.check_rollout_capacity()  # re-armed at t=30.0, not expired
      ftm.set_staging_slot_floor(None, 0)
      now[0] = 100.0
      ftm.check_rollout_capacity()

    # Under enabled=False, shortfall fails immediately without grace.
    no_ft_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(enabled=False),
    )
    no_ft_ftm.set_staging_slot_floor(
        lambda targets: sum(
            int(info.resources["slots"]) for info, _ in targets
        ),
        required_slots=6,
    )
    with self.assertRaisesRegex(
        fault_tolerance_manager.RolloutCapacityError,
        "only 4 staging slots across 1 worker",
    ):
      no_ft_ftm.check_rollout_capacity()

    # Sampling errors (ValueError / RuntimeError) propagate unchanged.
    no_ft_ftm.set_staging_slot_floor(
        mock.Mock(side_effect=ValueError("missing staging metadata")),
        required_slots=6,
    )
    with self.assertRaisesRegex(ValueError, "missing staging metadata"):
      no_ft_ftm.check_rollout_capacity()

  def test_metrics_reports_armed_degraded_sec_until_capacity_check_clears_it(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    for idx in range(4):
      registry.register_handle(
          f"r-{idx}",
          [datatypes.Role.ROLLOUT],
          mock.MagicMock(spec=remote_execution.ActorHandle),
      )
      worker_registry_testing.set_status(
          registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
      )
    now = [10.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=0.75,
            min_active_rollout_grace_s=60.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ) as mock_monotonic:
      ftm.check_rollout_capacity()
      # Drop 4 -> 1 (0.25 < 0.75) and arm `_below_min_active_since` at t=10.0.
      for idx in (1, 2, 3):
        registry.unregister(f"r-{idx}")
      ftm.check_rollout_capacity()

      # Direct promotion back to 3/4 (0.75) without `check_rollout_capacity()`
      # leaves the enforcement timer armed, so `degraded_sec/active_ratio`
      # reports the true armed countdown until `check_rollout_capacity()` clears
      # it.
      for idx in (1, 2):
        registry.register_handle(
            f"r-{idx}",
            [datatypes.Role.ROLLOUT],
            mock.MagicMock(spec=remote_execution.ActorHandle),
        )
        worker_registry_testing.set_status(
            registry, f"r-{idx}", worker_registry.AdmissionStatus.ACTIVE
        )
      now[0] = 30.0
      before_check = ftm.metrics()
      self.assertEqual(before_check["ft/fleet/rollout_active_ratio"], 0.75)
      self.assertAlmostEqual(
          before_check["ft/fleet/degraded_sec/active_ratio"], 20.0
      )

      ftm.check_rollout_capacity()
      mock_monotonic.reset_mock()
      now[0] = 99.0
      after_check = ftm.metrics()
      self.assertEqual(after_check["ft/fleet/rollout_active_ratio"], 0.75)
      self.assertEqual(after_check["ft/fleet/degraded_sec/active_ratio"], 0.0)
      mock_monotonic.assert_not_called()

  def _register_rollout(
      self,
      registry: worker_registry.WorkerRegistry,
      worker_id: str,
      status: worker_registry.AdmissionStatus = (
          worker_registry.AdmissionStatus.ACTIVE
      ),
  ) -> remote_execution.ActorHandle:
    handle = mock.create_autospec(remote_execution.ActorHandle, instance=True)
    registry.register_handle(worker_id, [datatypes.Role.ROLLOUT], handle)
    worker_registry_testing.set_status(registry, worker_id, status)
    return handle

  def test_min_workers_floor_not_armed_before_first_active_worker(self):
    registry = worker_registry.WorkerRegistry()
    self._register_rollout(
        registry,
        "pending-0",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=None,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=0.0,
        ),
    )
    ftm.check_rollout_capacity()
    self.assertEqual(ftm.metrics()["ft/fleet/degraded_sec/min_workers"], 0.0)

    # Once the first worker becomes ACTIVE (peak 0 -> 1 < 2), the count floor
    # arms immediately and aborts once grace (0.0s) elapses.
    worker_registry_testing.set_status(
        registry, "pending-0", worker_registry.AdmissionStatus.ACTIVE
    )
    with self.assertRaisesRegex(
        fault_tolerance_manager.RolloutCapacityError,
        r"\(grace 0\.0s\): 1 < 2 active",
    ):
      ftm.check_rollout_capacity()

  def test_min_workers_floor_elastic_scale_in_preserves_peak_and_enforces_floor(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    for idx in range(2):
      self._register_rollout(registry, f"r-{idx}")
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=None,
            min_active_rollout_workers=1,
            min_active_rollout_grace_s=10.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ) as mock_monotonic:
      ftm.check_rollout_capacity()
      self.assertEqual(ftm.peak_active_rollout_workers, 2)

      # Scale out 2 -> 4 raises peak to 4.
      for idx in (2, 3):
        self._register_rollout(registry, f"r-{idx}")
      ftm.check_rollout_capacity()
      self.assertEqual(ftm.peak_active_rollout_workers, 4)

      # Planned scale-in 4 -> 1 (ratio 0.25 < 0.5) keeps peak at 4 and stays
      # healthy because active == min_active_rollout_workers (1 >= 1).
      for idx in (1, 2, 3):
        registry.unregister(f"r-{idx}")
      now[0] = 100.0
      ftm.check_rollout_capacity()
      self.assertEqual(ftm.peak_active_rollout_workers, 4)
      snap = ftm.metrics()
      self.assertEqual(snap["ft/fleet/rollout_active_ratio"], 0.25)
      self.assertEqual(snap["ft/fleet/degraded_sec/active_ratio"], 0.0)
      self.assertEqual(snap["ft/fleet/degraded_sec/min_workers"], 0.0)
      mock_monotonic.assert_not_called()

      # Dropping strictly below floor (0 < 1) arms degraded_sec/min_workers at
      # t=100.0, holds through t=109.9, and raises at t=110.0.
      registry.unregister("r-0")
      ftm.check_rollout_capacity()
      self.assertEqual(ftm.metrics()["ft/fleet/degraded_sec/min_workers"], 0.0)
      now[0] = 109.9
      self.assertAlmostEqual(
          ftm.metrics()["ft/fleet/degraded_sec/min_workers"], 9.9
      )
      ftm.check_rollout_capacity()
      now[0] = 110.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"below minimum count for 10\.0s \(grace 10\.0s\): 0 < 1 active",
      ):
        ftm.check_rollout_capacity()

      # Recovery to 1 active worker resets the min_workers grace timer.
      self._register_rollout(registry, "r-0")
      now[0] = 120.0
      ftm.check_rollout_capacity()
      mock_monotonic.reset_mock()
      self.assertEqual(ftm.metrics()["ft/fleet/degraded_sec/min_workers"], 0.0)
      mock_monotonic.assert_not_called()

  def test_min_workers_floor_arms_on_eviction_without_raising(self):
    registry = worker_registry.WorkerRegistry()
    handles = [self._register_rollout(registry, f"r-{idx}") for idx in range(2)]
    now = [5.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=None,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=10.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()
      now[0] = 7.0
      # Eviction arms the min_workers timer immediately without raising.
      ftm.on_worker_unreachable(handles[1], ConnectionError("lost"))
      now[0] = 12.0
      self.assertAlmostEqual(
          ftm.metrics()["ft/fleet/degraded_sec/min_workers"], 5.0
      )
      now[0] = 17.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"below minimum count for 10\.0s \(grace 10\.0s\): 1 < 2 active",
      ):
        ftm.check_rollout_capacity()

  def test_min_workers_floor_ignored_when_disabled(self):
    registry = worker_registry.WorkerRegistry()
    self._register_rollout(registry, "r-0")
    disabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=False,
            min_active_rollout_ratio=None,
            min_active_rollout_workers=4,
            min_active_rollout_grace_s=0.0,
        ),
    )
    disabled_ftm.check_rollout_capacity()
    self.assertEqual(
        disabled_ftm.metrics()["ft/fleet/degraded_sec/min_workers"], 0.0
    )

  def test_min_workers_and_staging_floors_track_independently(self):
    registry = worker_registry.WorkerRegistry()
    for idx in range(3):
      self._register_rollout(registry, f"r-{idx}")
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_ratio=None,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=10.0,
        ),
    )
    ftm.set_staging_slot_floor(lambda targets: len(targets) * 10, 30)
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()

      # Drop 3 -> 2: breaches staging_slots (20 < 30) at t=0, meets
      # min_workers (2 >= 2).
      registry.unregister("r-2")
      ftm.check_rollout_capacity()
      now[0] = 4.0
      snap = ftm.metrics()
      self.assertEqual(snap["ft/fleet/degraded_sec/min_workers"], 0.0)
      self.assertAlmostEqual(snap["ft/fleet/degraded_sec/staging_slots"], 4.0)

      # Drop 2 -> 1 at t=4.0: min_workers timer starts at t=4.0 while
      # staging_slots stays anchored at t=0.0.
      registry.unregister("r-1")
      ftm.check_rollout_capacity()
      now[0] = 15.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"below minimum count for 11\.0s \(grace 10\.0s\): 1 < 2 active",
      ):
        ftm.check_rollout_capacity()
      snap = ftm.metrics()
      self.assertAlmostEqual(snap["ft/fleet/degraded_sec/min_workers"], 11.0)
      self.assertAlmostEqual(snap["ft/fleet/degraded_sec/staging_slots"], 15.0)

      # Recover 1 -> 2 at t=16.0: clears min_workers while staging_slots
      # remains expired.
      self._register_rollout(registry, "r-1")
      now[0] = 16.0
      with self.assertRaisesRegex(
          fault_tolerance_manager.RolloutCapacityError,
          r"staging slots remained below required bound for 16\.0s",
      ):
        ftm.check_rollout_capacity()
      snap = ftm.metrics()
      self.assertEqual(snap["ft/fleet/degraded_sec/min_workers"], 0.0)
      self.assertAlmostEqual(snap["ft/fleet/degraded_sec/staging_slots"], 16.0)


if __name__ == "__main__":
  absltest.main()
