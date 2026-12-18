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

import gc
import threading
from unittest import mock

from absl.testing import absltest
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import fault_tolerance_manager
from tunix.rl.infra.orchestrator import lifecycle
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import task_session
from tunix.tests.rl import worker_registry_testing


class FaultToleranceManagerTest(absltest.TestCase):

  def test_default_and_custom_config(self):
    registry = worker_registry.WorkerRegistry()
    default_ftm = fault_tolerance_manager.FaultToleranceManager(registry)
    self.assertEqual(default_ftm.config, datatypes.FaultToleranceConfig())
    self.assertTrue(default_ftm.config.enabled)
    self.assertIsNone(default_ftm.config.min_active_rollout_workers)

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

  def test_on_worker_unreachable_evicts_registered_handle(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h0)
    ftm = fault_tolerance_manager.FaultToleranceManager(registry)
    self.assertEqual(ftm.metrics()["ft/evictions_total/task_session"], 0.0)

    ftm.on_worker_unreachable(h0, ConnectionError("peer reset connection"))

    self.assertNotIn("rollout-0", registry)
    h0.sync_close.assert_called_once()
    # Calling a second time on an already evicted handle is a safe no-op.
    ftm.on_worker_unreachable(h0, ConnectionError("duplicate"))
    h0.sync_close.assert_called_once()
    self.assertEqual(ftm.metrics()["ft/evictions_total/task_session"], 1.0)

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

  def test_check_rollout_capacity_ignored_when_disabled_and_metrics_is_pure(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    for idx in range(4):
      self._register_rollout(registry, f"r-{idx}")
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=False,
            min_active_rollout_workers=4,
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
      self.assertEqual(ftm.metrics()["ft/fleet/degraded_sec/min_workers"], 0.0)

  def test_on_worker_unreachable_zero_grace_does_not_raise_in_callback(self):
    registry = worker_registry.WorkerRegistry()
    handles = [self._register_rollout(registry, f"r-{idx}") for idx in range(2)]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=2,
            min_active_rollout_grace_s=0.0,
        ),
    )
    ftm.check_rollout_capacity()
    ftm.on_worker_unreachable(handles[1], RuntimeError("lost"))
    self.assertEqual(ftm.metrics()["ft/evictions_total/task_session"], 1.0)
    with self.assertRaises(fault_tolerance_manager.RolloutCapacityError):
      ftm.check_rollout_capacity()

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
            min_active_rollout_workers=1,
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

      # Evicting r-1 at t=5.0 keeps active == 1 (>= min_active_rollout_workers),
      # yet drops slots to 4 < 6: `on_worker_unreachable` must arm the staging
      # grace timer at t=5.0 immediately without raising inside the callback.
      now[0] = 5.0
      ftm.on_worker_unreachable(h1, ConnectionError("peer died"))
      now[0] = 14.9
      snap = ftm.metrics()
      self.assertEqual(snap["ft/fleet/degraded_sec/min_workers"], 0.0)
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
            min_active_rollout_workers=3,
            min_active_rollout_grace_s=60.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ) as mock_monotonic:
      ftm.check_rollout_capacity()
      # Drop 4 -> 1 (1 < 3) and arm `_below_min_workers_since` at t=10.0.
      for idx in (1, 2, 3):
        registry.unregister(f"r-{idx}")
      ftm.check_rollout_capacity()

      # Direct promotion back to 3/4 (>= 3) without `check_rollout_capacity()`
      # leaves the enforcement timer armed, so `degraded_sec/min_workers`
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
          before_check["ft/fleet/degraded_sec/min_workers"], 20.0
      )

      ftm.check_rollout_capacity()
      mock_monotonic.reset_mock()
      now[0] = 99.0
      after_check = ftm.metrics()
      self.assertEqual(after_check["ft/fleet/rollout_active_ratio"], 0.75)
      self.assertEqual(after_check["ft/fleet/degraded_sec/min_workers"], 0.0)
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

  def test_on_weight_sync_destination_failed_eviction_policy_and_aba(self):
    registry = worker_registry.WorkerRegistry()
    active_h = self._register_rollout(registry, "r-active")
    registered_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle(
        "r-registered", [datatypes.Role.ROLLOUT], registered_h
    )
    pending_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r-pending", [datatypes.Role.ROLLOUT], pending_h)
    worker_registry_testing.set_status(
        registry,
        "r-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )

    disabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(enabled=False),
    )
    # Disabled FT refuses to evict ACTIVE, but still evicts PENDING_WEIGHT_SYNC.
    self.assertFalse(
        disabled_ftm.on_weight_sync_destination_failed(active_h, "boom")
    )
    self.assertIn("r-active", registry.worker_ids())
    active_h.sync_close.assert_not_called()
    self.assertEqual(disabled_ftm.weight_sync_evictions_total, 0)
    self.assertTrue(
        disabled_ftm.on_weight_sync_destination_failed(pending_h, "bad join")
    )
    self.assertNotIn("r-pending", registry.worker_ids())
    self.assertEqual(disabled_ftm.weight_sync_evictions_total, 1)
    # Already-absent handle returns True even when disabled (no extra count).
    self.assertTrue(
        disabled_ftm.on_weight_sync_destination_failed(pending_h, "retry")
    )
    self.assertEqual(disabled_ftm.weight_sync_evictions_total, 1)

    now = [0.0]
    enabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=1,
            min_active_rollout_grace_s=10.0,
        ),
    )
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      enabled_ftm.check_rollout_capacity()
      # REGISTERED handle is never eligible for eviction even when enabled=True.
      self.assertFalse(
          enabled_ftm.on_weight_sync_destination_failed(
              registered_h, "not promoted"
          )
      )
      self.assertIn("r-registered", registry.worker_ids())
      registered_h.sync_close.assert_not_called()
      self.assertEqual(enabled_ftm.weight_sync_evictions_total, 0)

      # Non-rollout handle (e.g. ACTOR) is neither evicted nor treated absent.
      actor_h = mock.MagicMock(spec=remote_execution.ActorHandle)
      registry.register_handle("a-0", [datatypes.Role.ACTOR], actor_h)
      worker_registry_testing.set_status(
          registry, "a-0", worker_registry.AdmissionStatus.ACTIVE
      )
      self.assertFalse(
          enabled_ftm.on_weight_sync_destination_failed(actor_h, "wrong role")
      )
      self.assertIn("a-0", registry.worker_ids())
      actor_h.sync_close.assert_not_called()
      self.assertEqual(enabled_ftm.weight_sync_evictions_total, 0)

      # True ABA test: register h1 under "r-aba", override with h2 under the
      # same worker_id, then fail h1 -> returns True without evicting h2.
      aba_h1 = self._register_rollout(registry, "r-aba")
      aba_h2 = mock.MagicMock(spec=remote_execution.ActorHandle)
      registry.register_handle(
          "r-aba", [datatypes.Role.ROLLOUT], aba_h2, override=True
      )
      worker_registry_testing.set_status(
          registry, "r-aba", worker_registry.AdmissionStatus.ACTIVE
      )
      self.assertTrue(
          enabled_ftm.on_weight_sync_destination_failed(aba_h1, "stale handle")
      )
      self.assertIs(registry.handle("r-aba"), aba_h2)
      self.assertEqual(enabled_ftm.weight_sync_evictions_total, 0)

      # Non-transport / local validation error (allow_active=False) refuses
      # ACTIVE eviction even when enabled=True, but still evicts PENDING.
      pending2_h = mock.MagicMock(spec=remote_execution.ActorHandle)
      registry.register_handle(
          "r-pending-2", [datatypes.Role.ROLLOUT], pending2_h
      )
      worker_registry_testing.set_status(
          registry,
          "r-pending-2",
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
      self.assertFalse(
          enabled_ftm.on_weight_sync_destination_failed(
              active_h, "manifest mismatch", allow_active=False
          )
      )
      self.assertIn("r-active", registry.worker_ids())
      active_h.sync_close.assert_not_called()
      self.assertEqual(enabled_ftm.weight_sync_evictions_total, 0)
      self.assertTrue(
          enabled_ftm.on_weight_sync_destination_failed(
              pending2_h, "manifest mismatch", allow_active=False
          )
      )
      self.assertNotIn("r-pending-2", registry.worker_ids())
      self.assertEqual(enabled_ftm.weight_sync_evictions_total, 1)

      # Evict both ACTIVE workers to drop below min_active_rollout_workers.
      now[0] = 5.0
      self.assertTrue(
          enabled_ftm.on_weight_sync_destination_failed(aba_h2, "crashed")
      )
      self.assertTrue(
          enabled_ftm.on_weight_sync_destination_failed(active_h, "crashed")
      )
      self.assertNotIn("r-active", registry.worker_ids())
      self.assertNotIn("r-aba", registry.worker_ids())
      self.assertEqual(enabled_ftm.weight_sync_evictions_total, 3)
      # Eviction arms the min_workers grace timer immediately.
      now[0] = 15.0
      with self.assertRaises(fault_tolerance_manager.RolloutCapacityError):
        enabled_ftm.check_rollout_capacity()

  def test_on_heartbeat_result_disabled_non_rollout_and_absent(self):
    registry = worker_registry.WorkerRegistry()
    rollout_h = self._register_rollout(registry, "r-0")
    actor_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    ref_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    fused_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("a-0", [datatypes.Role.ACTOR], actor_h)
    registry.register_handle("ref-0", [datatypes.Role.REFERENCE], ref_h)
    registry.register_handle(
        "fused-0", [datatypes.Role.ACTOR, datatypes.Role.ROLLOUT], fused_h
    )
    exc = ConnectionError("heartbeat lost")

    disabled_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=False, poll_retry_budget_s=0.0
        ),
    )
    self.assertFalse(disabled_ftm.on_heartbeat_result(rollout_h, exc))
    self.assertTrue(disabled_ftm.on_heartbeat_result(rollout_h, None))
    self.assertIn("r-0", registry)
    rollout_h.sync_close.assert_not_called()

    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True, poll_retry_budget_s=0.0
        ),
    )
    for wid, handle in (
        ("a-0", actor_h),
        ("ref-0", ref_h),
        ("fused-0", fused_h),
    ):
      self.assertFalse(ftm.on_heartbeat_result(handle, exc))
      self.assertIn(wid, registry)
      handle.sync_close.assert_not_called()

    absent_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    self.assertTrue(ftm.on_heartbeat_result(absent_h, exc))
    self.assertEmpty(ftm._heartbeat_failed_since)

  def test_on_heartbeat_result_budget_recovery_eviction_and_capacity_floor(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    rollout_h = self._register_rollout(registry, "r-0")
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            poll_retry_budget_s=10.0,
            min_active_rollout_workers=1,
            min_active_rollout_grace_s=5.0,
        ),
    )
    exc = TimeoutError("heartbeat timeout")
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      ftm.check_rollout_capacity()
      self.assertTrue(ftm.on_heartbeat_result(rollout_h, exc))
      now[0] = 9.9
      self.assertTrue(ftm.on_heartbeat_result(rollout_h, exc))
      self.assertIn("r-0", registry)
      rollout_h.sync_close.assert_not_called()

      # A healthy heartbeat resets the consecutive failure timer.
      self.assertTrue(ftm.on_heartbeat_result(rollout_h, None))
      self.assertEmpty(ftm._heartbeat_failed_since)
      now[0] = 10.0
      self.assertTrue(ftm.on_heartbeat_result(rollout_h, exc))
      now[0] = 19.9
      self.assertTrue(ftm.on_heartbeat_result(rollout_h, exc))
      self.assertIn("r-0", registry)

      # Reaching effective_poll_retry_budget_s evicts the rollout worker.
      now[0] = 20.0
      self.assertTrue(ftm.on_heartbeat_result(rollout_h, exc))
      self.assertNotIn("r-0", registry)
      rollout_h.sync_close.assert_called_once_with()
      self.assertEmpty(ftm._heartbeat_failed_since)

      # Eviction arms the capacity grace timer immediately.
      now[0] = 24.9
      ftm.check_rollout_capacity()
      now[0] = 25.0
      with self.assertRaises(fault_tolerance_manager.RolloutCapacityError):
        ftm.check_rollout_capacity()

  def test_on_heartbeat_result_default_and_zero_budget(self):
    registry = worker_registry.WorkerRegistry()
    h_default = self._register_rollout(registry, "r-default")
    now = [0.0]
    default_ftm = fault_tolerance_manager.FaultToleranceManager(registry)
    exc = ConnectionError("down")
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      self.assertTrue(default_ftm.on_heartbeat_result(h_default, exc))
      now[0] = 59.9
      self.assertTrue(default_ftm.on_heartbeat_result(h_default, exc))
      self.assertIn("r-default", registry)
      now[0] = 60.0
      self.assertTrue(default_ftm.on_heartbeat_result(h_default, exc))
      self.assertNotIn("r-default", registry)
      h_default.sync_close.assert_called_once_with()

    h_zero = self._register_rollout(registry, "r-zero")
    zero_ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(poll_retry_budget_s=0.0),
    )
    self.assertTrue(zero_ftm.on_heartbeat_result(h_zero, exc))
    self.assertNotIn("r-zero", registry)
    h_zero.sync_close.assert_called_once_with()
    self.assertEmpty(zero_ftm._heartbeat_failed_since)

  def test_on_heartbeat_result_aba_safe_and_prunes_stale_entries(self):
    registry = worker_registry.WorkerRegistry()
    now = [0.0]
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(poll_retry_budget_s=10.0),
    )
    exc = ConnectionError("down")
    with mock.patch.object(
        fault_tolerance_manager, "_monotonic", side_effect=lambda: now[0]
    ):
      h1 = self._register_rollout(registry, "r-aba")
      self.assertTrue(ftm.on_heartbeat_result(h1, exc))
      h2 = mock.MagicMock(spec=remote_execution.ActorHandle)
      registry.register_handle(
          "r-aba", [datatypes.Role.ROLLOUT], h2, override=True
      )
      now[0] = 100.0
      self.assertTrue(ftm.on_heartbeat_result(h1, exc))
      self.assertIs(registry.handle("r-aba"), h2)
      h2.sync_close.assert_not_called()
      self.assertNotIn(h1, ftm._heartbeat_failed_since)

      h_ts = self._register_rollout(registry, "r-ts")
      self.assertTrue(ftm.on_heartbeat_result(h_ts, exc))
      ftm.on_worker_unreachable(h_ts, exc)
      self.assertNotIn(h_ts, ftm._heartbeat_failed_since)

      h_ws = self._register_rollout(registry, "r-ws")
      self.assertTrue(ftm.on_heartbeat_result(h_ws, exc))
      self.assertTrue(ftm.on_weight_sync_destination_failed(h_ws, "boom"))
      self.assertNotIn(h_ws, ftm._heartbeat_failed_since)

      # A concurrent failure arriving before unregister_handle removes the
      # entry is pruned again once unregister_handle returns.
      h_race = self._register_rollout(registry, "r-race")
      self.assertTrue(ftm.on_heartbeat_result(h_race, exc))
      orig_unregister = registry.unregister_handle

      def _reinsert_then_unregister(handle, **kwargs):
        with ftm._lock:
          ftm._heartbeat_failed_since[handle] = now[0]
        return orig_unregister(handle, **kwargs)

      now[0] = 110.0
      with mock.patch.object(
          registry, "unregister_handle", side_effect=_reinsert_then_unregister
      ):
        self.assertTrue(ftm.on_heartbeat_result(h_race, exc))
      self.assertNotIn("r-race", registry)
      self.assertNotIn(h_race, ftm._heartbeat_failed_since)

      h_ext = self._register_rollout(registry, "r-ext")
      self.assertTrue(ftm.on_heartbeat_result(h_ext, exc))
      registry.unregister("r-ext")
      del h_ext
      gc.collect()
      self.assertEmpty(ftm._heartbeat_failed_since)

  def test_update_rollout_capacity_state_serializes_concurrent_calls(self):
    registry = worker_registry.WorkerRegistry()
    self._register_rollout(registry, "r-0")
    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(
            enabled=True,
            min_active_rollout_workers=1,
            min_active_rollout_grace_s=10.0,
        ),
    )
    entered = threading.Event()
    release = threading.Event()
    second_done = threading.Event()
    overlap = []

    def _slots_fn(targets):
      if not entered.is_set():
        entered.set()
        release.wait(timeout=5.0)
      else:
        overlap.append(not release.is_set())
      return len(targets)

    ftm.set_staging_slot_floor(_slots_fn, required_slots=1)
    t1 = threading.Thread(target=ftm.check_rollout_capacity)
    t1.start()
    self.assertTrue(entered.wait(timeout=5.0))
    # `metrics()` must not block on `_capacity_lock` while `slots_fn` runs.
    self.assertEqual(ftm.metrics()["ft/fleet/rollout_active"], 1.0)
    t2 = threading.Thread(
        target=lambda: (ftm.check_rollout_capacity(), second_done.set())
    )
    t2.start()
    self.assertFalse(second_done.wait(timeout=0.05))
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    self.assertFalse(t1.is_alive())
    self.assertFalse(t2.is_alive())
    self.assertEqual(overlap, [False])


if __name__ == "__main__":
  absltest.main()
