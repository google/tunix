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

"""Tests for the WorkerRegistry."""

import dataclasses
import pickle
import threading
import time
from unittest import mock

from absl.testing import absltest
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.distributed.runtime.discovery import discovery
from tunix.dist_rl.orchestrator import worker_registry
from tunix.dist_rl.testing import worker_registry_testing
from tunix.dist_rl.worker import mock_worker
from tunix.dist_rl.worker import remote_execution


class WorkerRegistryTest(absltest.TestCase):

  def _activate_all(self, registry: worker_registry.WorkerRegistry) -> None:
    for wid in registry.worker_ids():
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )

  def test_register_and_handles_by_role(self):
    registry = worker_registry.WorkerRegistry()
    rollout = mock_worker.MockWorker(worker_id="r0", roles={"rollout"})
    trainer0 = mock_worker.MockWorker(worker_id="t0", roles={"trainer"})
    trainer1 = mock_worker.MockWorker(worker_id="t1", roles={"trainer"})
    registry.register(rollout)
    registry.register(trainer0)
    registry.register(trainer1)

    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.REGISTERED
    )
    self.assertEmpty(registry.handles("rollout"))
    self._activate_all(registry)

    self.assertEqual(registry.roles(), {"rollout", "trainer"})
    self.assertEqual(registry.handles("rollout"), [registry.handle("r0")])
    self.assertEqual(
        registry.handles("trainer"),
        [registry.handle("t0"), registry.handle("t1")],
    )

    self.assertIsInstance(
        registry.handle("r0"), remote_execution.InProcessActorHandle
    )
    self.assertIs(registry.handle("r0").server.bound_instance, rollout)
    self.assertLen(registry, 3)
    self.assertIn("t0", registry)

  def test_fused_worker_joins_every_role(self):
    registry = worker_registry.WorkerRegistry()
    fused = mock_worker.MockWorker("f0", {"trainer", "inference"})
    registry.register(fused)
    self._activate_all(registry)

    self.assertEqual(registry.handles("trainer"), [registry.handle("f0")])
    self.assertEqual(registry.handles("inference"), [registry.handle("f0")])

  def test_duplicate_worker_id_raises(self):
    registry = worker_registry.WorkerRegistry()
    registry.register(
        mock_worker.MockWorker(worker_id="dup", roles={"trainer"})
    )
    with self.assertRaises(ValueError):
      registry.register(
          mock_worker.MockWorker(worker_id="dup", roles={"rollout"})
      )

  def test_worker_without_roles_raises(self):
    registry = worker_registry.WorkerRegistry()
    with self.assertRaises(ValueError):
      registry.register(mock_worker.MockWorker("no-roles", set()))

  def test_unknown_role_returns_empty_handles(self):
    registry = worker_registry.WorkerRegistry()
    registry.register(mock_worker.MockWorker(worker_id="t0", roles={"trainer"}))
    self._activate_all(registry)
    self.assertEmpty(registry.handles("inference"))

  def test_unregister_removes_from_registry_and_closes_handle(self):
    registry = worker_registry.WorkerRegistry()
    remote_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("t0", ["trainer"], remote_handle)
    registry.unregister("t0")
    remote_handle.sync_close.assert_called_once()
    self.assertNotIn("t0", registry)
    self.assertEmpty(registry.handles("trainer"))
    self.assertNotIn("trainer", registry.roles())
    with self.assertRaises(KeyError):
      registry.unregister("t0")
    with self.assertRaises(KeyError):
      registry.handle("t0")
    with self.assertRaises(KeyError):
      registry.info("t0")

  def test_unregister_retains_role_if_members_remain(self):
    registry = worker_registry.WorkerRegistry()
    registry.register(mock_worker.MockWorker(worker_id="t0", roles={"trainer"}))
    t1 = mock_worker.MockWorker(worker_id="t1", roles={"trainer"})
    registry.register(t1)
    self._activate_all(registry)
    registry.unregister("t0")
    self.assertIn("trainer", registry.roles())
    self.assertEqual(registry.handles("trainer"), [registry.handle("t1")])

  def test_registry_retrieval_methods(self):
    registry = worker_registry.WorkerRegistry()
    r0 = mock_worker.MockWorker(worker_id="r0", roles={"rollout"})
    t0 = mock_worker.MockWorker(worker_id="t0", roles={"trainer"})
    registry.register(t0)
    registry.register(r0)

    self.assertEqual(registry.info("r0").worker_id, "r0")
    self.assertEqual(registry.worker_ids(), ["r0", "t0"])
    self.assertEqual(registry.infos(), [r0.info(), t0.info()])
    self.assertEqual(registry.infos("rollout"), [r0.info()])
    self.assertEqual(registry.infos("trainer"), [t0.info()])
    self.assertEmpty(registry.infos("inference"))

  def test_register_override_cleans_up_empty_roles(self):
    registry = worker_registry.WorkerRegistry()
    t0 = mock_worker.MockWorker(worker_id="t0", roles={"trainer"})
    t1 = mock_worker.MockWorker(worker_id="t1", roles={"trainer"})
    registry.register(t0)
    registry.register(t1)

    # Override t0 with a new worker that no longer has the "trainer" role
    t0_new = mock_worker.MockWorker(worker_id="t0", roles={"rollout"})
    registry.register(t0_new, override=True)

    # The new t0_new should be removed from the "trainer" role
    self.assertEqual(registry.infos("trainer"), [t1.info()])
    self.assertIn("trainer", registry.roles())

    # Then override t1 to rollout as well to empty the role
    t1_new = mock_worker.MockWorker(worker_id="t1", roles={"rollout"})
    registry.register(t1_new, override=True)
    self.assertNotIn("trainer", registry.roles())

    # The worker should just be "rollout" now
    self.assertEqual(registry.roles(), {"rollout"})
    self.assertEqual(
        registry.infos("rollout"), [t0_new.info(), t1_new.info()]
    )

  def test_register_handle_and_handles_by_role(self):
    registry = worker_registry.WorkerRegistry()
    local_worker = mock_worker.MockWorker(worker_id="r-local", roles={"rollout"})
    remote_handle = mock.MagicMock(spec=remote_execution.ActorHandle)

    registry.register(local_worker)
    info = registry.register_handle(
        "r-remote",
        [datatypes.Role.ROLLOUT],
        remote_handle,
        resources={"tpu": 4},
    )
    self._activate_all(registry)

    self.assertEqual(info.resources, {"remote": True, "tpu": 4})
    self.assertIs(registry.handle("r-remote"), remote_handle)
    self.assertIsInstance(
        registry.handle("r-local"), remote_execution.InProcessActorHandle
    )
    self.assertEqual(
        registry.handles(datatypes.Role.ROLLOUT),
        [registry.handle("r-local"), remote_handle],
    )

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_register_from_hostname(self, mock_from_address):
    registry = worker_registry.WorkerRegistry()
    for port, (service_type, role) in enumerate(
        [
            ("trainer", datatypes.Role.ACTOR),
            ("rollout", datatypes.Role.ROLLOUT),
            ("inference", datatypes.Role.REFERENCE),
        ],
        start=5000,
    ):
      handle = mock.MagicMock(spec=remote_execution.ActorHandle)
      mock_from_address.return_value = handle
      wid = f"{service_type}-0"
      meta = pickle.dumps({
          "service_type": service_type,
          "service_port": port,
          "worker_id": wid,
      })
      registry.register_from_hostname("host", 0, meta, rpc_timeout_s=120.0)
      mock_from_address.assert_called_with(
          f"grpc://host:{port}", rpc_timeout_s=120.0
      )
      self.assertEqual(
          registry.status(wid), worker_registry.AdmissionStatus.REGISTERED
      )
      self.assertEmpty(registry.handles(role))
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )
      self.assertEqual(registry.handles(role), [handle])

    # Re-registering on the same address via register_from_hostname overrides by
    # default without probing, closing the displaced handle and staging the new
    # handle in REGISTERED.
    old_rollout_handle = registry.handle("rollout-0")
    new_rollout_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_from_address.return_value = new_rollout_handle
    rollout_meta = pickle.dumps({
        "service_type": "rollout",
        "service_port": 5001,
        "worker_id": "rollout-0",
    })
    registry.register_from_hostname("host", 0, rollout_meta)
    old_rollout_handle.sync_close.assert_called_once()
    self.assertIs(registry.handle("rollout-0"), new_rollout_handle)
    self.assertEqual(
        registry.status("rollout-0"), worker_registry.AdmissionStatus.REGISTERED
    )
    self.assertEmpty(registry.handles(datatypes.Role.ROLLOUT))

    info_by_id = {i.worker_id: i for i in registry.infos()}
    self.assertEqual(
        info_by_id["trainer-0"],
        datatypes.WorkerInfo(
            worker_id="trainer-0",
            roles=frozenset({"actor"}),
            resources={"remote": True, "address": "host:5000"},
        ),
    )

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_register_from_hostname_collision_rejects_live_rollout_and_replaces_dead(
      self, mock_from_address
  ):
    registry = worker_registry.WorkerRegistry()
    old_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    live_probe_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    live_probe_handle.submit.return_value = datatypes.HealthReport(
        state=datatypes.WorkerState.READY
    )
    rejected_new_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    dead_probe_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    dead_probe_handle.submit.side_effect = ConnectionError("connection refused")
    accepted_new_handle = mock.MagicMock(spec=remote_execution.ActorHandle)

    meta_a = pickle.dumps({
        "service_type": "rollout",
        "service_port": 5001,
        "worker_id": "rollout-0",
    })
    meta_b = pickle.dumps({
        "service_type": "rollout",
        "service_port": 6001,
        "worker_id": "rollout-0",
    })

    mock_from_address.side_effect = [
        old_handle,
        rejected_new_handle,
        live_probe_handle,
        accepted_new_handle,
        dead_probe_handle,
    ]
    registry.register_from_hostname("hostA", 0, meta_a)
    worker_registry_testing.set_status(
        registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )

    # 1. Existing worker at hostA:5001 is still alive -> reject hostB:6001.
    with self.assertRaisesRegex(
        ValueError,
        "existing worker at hostA:5001 is still alive when hostB:6001"
        " attempted to register",
    ):
      registry.register_from_hostname("hostB", 0, meta_b)
    live_probe_handle.submit.assert_called_once_with("heartbeat")
    live_probe_handle.sync_close.assert_called_once()
    rejected_new_handle.sync_close.assert_called_once()
    old_handle.sync_close.assert_not_called()
    self.assertIs(registry.handle("rollout-0"), old_handle)
    self.assertEqual(
        registry.status("rollout-0"), worker_registry.AdmissionStatus.ACTIVE
    )

    # 2. Existing worker at hostA:5001 is dead -> replace with hostB:6001.
    registry.register_from_hostname("hostB", 0, meta_b)
    dead_probe_handle.submit.assert_called_once_with("heartbeat")
    dead_probe_handle.sync_close.assert_called_once()
    old_handle.sync_close.assert_called_once()
    accepted_new_handle.sync_close.assert_not_called()
    self.assertIs(registry.handle("rollout-0"), accepted_new_handle)
    self.assertEqual(
        registry.status("rollout-0"), worker_registry.AdmissionStatus.REGISTERED
    )
    self.assertEqual(
        registry.info("rollout-0").resources["address"], "hostB:6001"
    )

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_register_from_hostname_pre_and_post_bring_up_and_concurrent_eviction(
      self, mock_from_address
  ):
    registry = worker_registry.WorkerRegistry()
    trainer_h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    trainer_h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    trainer_h2 = mock.MagicMock(spec=remote_execution.ActorHandle)
    trainer_probe = mock.MagicMock(spec=remote_execution.ActorHandle)
    trainer_h3 = mock.MagicMock(spec=remote_execution.ActorHandle)
    trainer_h4 = mock.MagicMock(spec=remote_execution.ActorHandle)
    rollout_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    trainer_probe.submit.side_effect = ConnectionError("dead peer")
    mock_from_address.side_effect = [
        trainer_h0,
        trainer_h1,
        trainer_h2,
        trainer_probe,
        trainer_h3,
        trainer_h4,
        rollout_h,
    ]
    trainer_meta = pickle.dumps({
        "service_type": "trainer",
        "service_port": 5000,
        "worker_id": "trainer-0",
    })
    trainer_meta_b = pickle.dumps({
        "service_type": "trainer",
        "service_port": 6000,
        "worker_id": "trainer-0",
    })
    registry.register_from_hostname("hostA", 0, trainer_meta)
    # Pre-bring_up (AdmissionStatus.REGISTERED): same-address re-registration
    # is allowed for any role and replaces the prior handle.
    registry.register_from_hostname("hostA", 0, trainer_meta)
    trainer_h0.sync_close.assert_called_once()
    trainer_h1.sync_close.assert_not_called()
    self.assertIs(registry.handle("trainer-0"), trainer_h1)
    self.assertEqual(
        registry.status("trainer-0"),
        worker_registry.AdmissionStatus.REGISTERED,
    )

    # Pre-bring_up (AdmissionStatus.REGISTERED): different-address
    # re-registration replaces the existing entry if the liveness probe fails.
    registry.register_from_hostname("hostB", 0, trainer_meta_b)
    trainer_probe.submit.assert_called_once_with("heartbeat")
    trainer_probe.sync_close.assert_called_once()
    trainer_h1.sync_close.assert_called_once()
    trainer_h2.sync_close.assert_not_called()
    self.assertIs(registry.handle("trainer-0"), trainer_h2)
    self.assertEqual(
        registry.info("trainer-0").resources["address"], "hostB:6000"
    )

    # Once promoted to PENDING_WEIGHT_SYNC or ACTIVE, non-rollout
    # re-registration is rejected.
    worker_registry_testing.set_status(
        registry,
        "trainer-0",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    with self.assertRaisesRegex(
        ValueError,
        r"duplicate worker_id 'trainer-0' for role 'actor' \(existing roles"
        r" \['actor'\], status 'pending_weight_sync'\); only pre-bring_up"
        r" \(REGISTERED\) workers or rollout workers support re-registration",
    ):
      registry.register_from_hostname("hostB", 0, trainer_meta_b)
    trainer_h3.sync_close.assert_called_once()
    trainer_h2.sync_close.assert_not_called()

    worker_registry_testing.set_status(
        registry, "trainer-0", worker_registry.AdmissionStatus.ACTIVE
    )
    with self.assertRaisesRegex(
        ValueError,
        r"duplicate worker_id 'trainer-0' for role 'actor' \(existing roles"
        r" \['actor'\], status 'active'\); only pre-bring_up \(REGISTERED\)"
        r" workers or rollout workers support re-registration",
    ):
      registry.register_from_hostname("hostB", 0, trainer_meta_b)
    trainer_h4.sync_close.assert_called_once()
    trainer_h2.sync_close.assert_not_called()
    self.assertIs(registry.handle("trainer-0"), trainer_h2)

    # A rollout worker colliding with a non-rollout worker_id is also rejected.
    rollout_meta = pickle.dumps({
        "service_type": "rollout",
        "service_port": 5000,
        "worker_id": "trainer-0",
    })
    with self.assertRaisesRegex(
        ValueError,
        r"duplicate worker_id 'trainer-0' for role 'rollout' \(existing roles"
        r" \['actor'\]",
    ):
      registry.register_from_hostname("hostA", 0, rollout_meta)
    rollout_h.sync_close.assert_called_once()
    trainer_h2.sync_close.assert_not_called()
    self.assertIs(registry.handle("trainer-0"), trainer_h2)

    # Concurrent eviction of old rollout handle while liveness probe is running
    # outside the lock inserts the new handle cleanly without double-closing
    # old_handle.
    old_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    new_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    probe_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)

    # `_is_remote_worker_alive` catches `Exception`, which would swallow
    # assertions inside the probe, so record observations and assert below.
    evicted_during_probe: list[datatypes.WorkerInfo | None] = []

    def _evict_during_probe(method_name):
      del method_name
      evicted_during_probe.append(registry.unregister_handle(old_rollout))
      raise ConnectionError("evicted while probing")

    probe_rollout.submit.side_effect = _evict_during_probe
    mock_from_address.side_effect = [old_rollout, new_rollout, probe_rollout]
    meta_race_a = pickle.dumps({
        "service_type": "rollout",
        "service_port": 5001,
        "worker_id": "rollout-race",
    })
    meta_race_b = pickle.dumps({
        "service_type": "rollout",
        "service_port": 6001,
        "worker_id": "rollout-race",
    })
    registry.register_from_hostname("hostA", 0, meta_race_a)
    registry.register_from_hostname("hostB", 0, meta_race_b)
    probe_rollout.submit.assert_called_once_with("heartbeat")
    self.assertEqual(
        [e.worker_id if e is not None else None for e in evicted_during_probe],
        ["rollout-race"],
    )
    old_rollout.sync_close.assert_called_once()
    probe_rollout.sync_close.assert_called_once()
    new_rollout.sync_close.assert_not_called()
    self.assertIs(registry.handle("rollout-race"), new_rollout)

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_register_from_hostname_rejects_concurrent_promotion_to_active_during_probe(
      self, mock_from_address
  ):
    registry = worker_registry.WorkerRegistry()
    h_a = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_b = mock.MagicMock(spec=remote_execution.ActorHandle)
    probe = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_from_address.side_effect = [h_a, h_b, probe]

    def _promote_during_probe(method_name):
      del method_name
      # bring_up promotes trainer-0 to ACTIVE with the same handle while
      # hostB's liveness probe is running outside the lock.
      registry.set_status(
          "trainer-0",
          worker_registry.AdmissionStatus.ACTIVE,
          expected_handle=h_a,
          expected_status=worker_registry.AdmissionStatus.REGISTERED,
      )
      raise TimeoutError("probe timed out after promotion")

    probe.submit.side_effect = _promote_during_probe
    meta_a = pickle.dumps({
        "service_type": "trainer",
        "service_port": 5001,
        "worker_id": "trainer-0",
    })
    meta_b = pickle.dumps({
        "service_type": "trainer",
        "service_port": 6001,
        "worker_id": "trainer-0",
    })
    registry.register_from_hostname("hostA", 0, meta_a)
    with self.assertRaisesRegex(
        ValueError,
        r"re-registered concurrently or promoted to 'active'",
    ):
      registry.register_from_hostname("hostB", 0, meta_b)

    probe.sync_close.assert_called_once()
    h_b.sync_close.assert_called_once()
    h_a.sync_close.assert_not_called()
    self.assertIs(registry.handle("trainer-0"), h_a)
    self.assertEqual(
        registry.status("trainer-0"), worker_registry.AdmissionStatus.ACTIVE
    )

  def test_register_from_hostname_unknown_service_type(self):
    registry = worker_registry.WorkerRegistry()
    meta = pickle.dumps({
        "service_type": "unknown",
        "service_port": 5000,
        "worker_id": "bad-0",
    })
    with self.assertRaisesRegex(RuntimeError, "unknown service type unknown"):
      registry.register_from_hostname("host", 0, meta)

  def test_wait_for_workers_already_available(self):
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_rollout = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry = worker_registry.WorkerRegistry()
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)
    registry.register_handle(
        "rollout-0", [datatypes.Role.ROLLOUT], mock_rollout
    )

    registry.wait_for_workers(
        {
            datatypes.Role.ACTOR: 1,
            datatypes.Role.ROLLOUT: 1,
            datatypes.Role.REFERENCE: 0,
        },
        timeout=1.0,
    )

  def test_wait_for_workers_delayed_registration(self):
    mock_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry = worker_registry.WorkerRegistry()

    def register_later():
      time.sleep(0.05)
      registry.register_handle("actor-0", [datatypes.Role.ACTOR], mock_actor)

    t = threading.Thread(target=register_later)
    t.start()
    try:
      registry.wait_for_workers(
          {datatypes.Role.ACTOR: 1},
          timeout=2.0,
      )
    finally:
      t.join()

    self.assertIn("actor-0", registry)
    self.assertEqual(
        registry.status("actor-0"), worker_registry.AdmissionStatus.REGISTERED
    )

  def test_wait_for_workers_timeout(self):
    registry = worker_registry.WorkerRegistry()
    with self.assertRaises(TimeoutError):
      registry.wait_for_workers(
          {datatypes.Role.ACTOR: 1},
          timeout=0.05,
      )

  def test_close_closes_all_handles_and_clears_state(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("w0", [datatypes.Role.ACTOR], h0)
    registry.register_handle("w1", [datatypes.Role.ROLLOUT], h1)

    registry.close()

    h0.sync_close.assert_called_once()
    h1.sync_close.assert_called_once()
    self.assertEmpty(registry)
    self.assertEmpty(registry.roles())

  def test_unregister_handle_removes_matching_worker_and_closes_handle(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("w0", [datatypes.Role.ROLLOUT], h0)

    evicted = registry.unregister_handle(h0)
    self.assertEqual(evicted.worker_id if evicted is not None else None, "w0")
    self.assertNotIn("w0", registry)
    h0.sync_close.assert_called_once()

    # Unregistering an unknown or already removed handle is a safe no-op.
    self.assertIsNone(registry.unregister_handle(h0))
    self.assertIsNone(registry.unregister_handle(h1))
    h1.sync_close.assert_not_called()

  def test_register_override_closes_displaced_handle(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("w0", [datatypes.Role.ROLLOUT], h0)
    registry.register_handle("w0", [datatypes.Role.ROLLOUT], h1, override=True)

    h0.sync_close.assert_called_once()
    h1.sync_close.assert_not_called()
    self.assertIs(registry.handle("w0"), h1)

  def test_update_resources_and_expected_handle_guard(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("w0", [datatypes.Role.ROLLOUT], h0)

    self.assertTrue(
        registry.update_resources(
            "w0", {"drain_timeout_s": 300.0}, expected_handle=h0
        )
    )
    self.assertEqual(registry.info("w0").resources["drain_timeout_s"], 300.0)

    self.assertFalse(
        registry.update_resources(
            "w0", {"drain_timeout_s": 600.0}, expected_handle=h1
        )
    )
    self.assertEqual(registry.info("w0").resources["drain_timeout_s"], 300.0)
    self.assertFalse(
        registry.update_resources(
            "missing", {"drain_timeout_s": 100.0}, expected_handle=h0
        )
    )

    # Guarded update_resources after worker is unregistered returns False
    # without raising.
    registry.unregister("w0")
    self.assertFalse(
        registry.update_resources(
            "w0", {"drain_timeout_s": 900.0}, expected_handle=h0
        )
    )

  def test_reregistered_worker_stays_unroutable_until_promoted_to_active(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("w0", [datatypes.Role.ROLLOUT], h0)
    worker_registry_testing.set_status(
        registry, "w0", worker_registry.AdmissionStatus.ACTIVE
    )
    self.assertEqual(registry.handles(datatypes.Role.ROLLOUT), [h0])

    evicted = registry.unregister_handle(h0)
    self.assertEqual(evicted.worker_id if evicted is not None else None, "w0")
    self.assertEmpty(registry.handles(datatypes.Role.ROLLOUT))

    # A restarted worker re-registering under the same id enters REGISTERED and
    # is invisible to data-plane handles() until promoted to ACTIVE.
    restarted = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("w0", [datatypes.Role.ROLLOUT], restarted)
    self.assertEqual(
        registry.status("w0"), worker_registry.AdmissionStatus.REGISTERED
    )
    self.assertEmpty(registry.handles(datatypes.Role.ROLLOUT))

    worker_registry_testing.set_status(
        registry, "w0", worker_registry.AdmissionStatus.ACTIVE
    )
    self.assertEqual(registry.handles(datatypes.Role.ROLLOUT), [restarted])

  def test_status_filtering_and_promotion_lifecycle(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    r0_info = registry.register_handle("r0", [datatypes.Role.ROLLOUT], h0)
    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.REGISTERED
    )
    worker_registry_testing.set_status(
        registry, "r0", worker_registry.AdmissionStatus.ACTIVE
    )

    r1_info = registry.register_handle(
        "r1",
        [datatypes.Role.ROLLOUT],
        h1,
    )
    self.assertEqual(
        registry.status("r1"), worker_registry.AdmissionStatus.REGISTERED
    )
    self.assertEqual(
        registry.targets(
            statuses=(worker_registry.AdmissionStatus.REGISTERED,)
        ),
        [(r1_info, h1)],
    )
    self.assertEqual(
        registry.targets(statuses=(worker_registry.AdmissionStatus.ACTIVE,)),
        [(r0_info, h0)],
    )
    self.assertEqual(
        registry.targets_with_status(datatypes.Role.ROLLOUT, statuses=None),
        [
            (r0_info, h0, worker_registry.AdmissionStatus.ACTIVE),
            (r1_info, h1, worker_registry.AdmissionStatus.REGISTERED),
        ],
    )
    self.assertEqual(
        registry.targets_with_status(
            datatypes.Role.ROLLOUT,
            statuses=(worker_registry.AdmissionStatus.ACTIVE,),
        ),
        [(r0_info, h0, worker_registry.AdmissionStatus.ACTIVE)],
    )

    # Default handles() only returns ACTIVE workers; infos() and worker_ids()
    # return all registered workers.
    self.assertEqual(registry.handles(datatypes.Role.ROLLOUT), [h0])
    self.assertEqual(
        [i.worker_id for i in registry.infos(datatypes.Role.ROLLOUT)],
        ["r0", "r1"],
    )
    self.assertEqual(registry.worker_ids(), ["r0", "r1"])

    # Transition REGISTERED -> PENDING_WEIGHT_SYNC.
    self.assertTrue(
        registry.set_status(
            "r1",
            worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            expected_handle=h1,
            expected_status=worker_registry.AdmissionStatus.REGISTERED,
        )
    )
    self.assertEqual(
        registry.status("r1"),
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    self.assertEqual(
        registry.handles(
            datatypes.Role.ROLLOUT,
            statuses=(
                worker_registry.AdmissionStatus.ACTIVE,
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
        [h0, h1],
    )

    # expected_status mismatch returns False and does not mutate status.
    self.assertFalse(
        registry.set_status(
            "r1",
            worker_registry.AdmissionStatus.ACTIVE,
            expected_handle=h1,
            expected_status=worker_registry.AdmissionStatus.REGISTERED,
        )
    )
    self.assertEqual(
        registry.status("r1"),
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )

    # Promote PENDING_WEIGHT_SYNC -> ACTIVE.
    self.assertTrue(
        registry.set_status(
            "r1",
            worker_registry.AdmissionStatus.ACTIVE,
            expected_handle=h1,
            expected_status=worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
        )
    )
    self.assertEqual(
        registry.status("r1"), worker_registry.AdmissionStatus.ACTIVE
    )
    self.assertEqual(registry.handles(datatypes.Role.ROLLOUT), [h0, h1])

  def test_expected_handle_guards_and_override_closes_displaced_handle(self):
    registry = worker_registry.WorkerRegistry()
    h_old = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_new = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], h_old)

    registry.register_handle(
        "r0",
        [datatypes.Role.ROLLOUT],
        h_new,
        override=True,
    )
    h_old.sync_close.assert_called_once()
    self.assertIs(registry.handle("r0"), h_new)

    # A stale handle must not mutate or evict the new worker.
    self.assertFalse(
        registry.set_status(
            "r0",
            worker_registry.AdmissionStatus.ACTIVE,
            expected_handle=h_old,
            expected_status=worker_registry.AdmissionStatus.REGISTERED,
        )
    )
    self.assertIsNone(registry.unregister_handle(h_old))
    self.assertIn("r0", registry)
    h_new.sync_close.assert_not_called()

    # The current handle succeeds.
    evicted = registry.unregister_handle(h_new)
    self.assertEqual(evicted.worker_id if evicted is not None else None, "r0")
    self.assertNotIn("r0", registry)
    h_new.sync_close.assert_called_once()

  def test_wait_for_registered_blocks_until_new_registration_or_close(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    info0 = registry.register_handle("r0", [datatypes.Role.ROLLOUT], h0)
    self.assertEqual(registry.wait_for_registered(exclude=()), [(info0, h0)])

    def _register_soon():
      time.sleep(0.05)
      registry.register_handle("r1", [datatypes.Role.ROLLOUT], h1)

    t = threading.Thread(target=_register_soon)
    t.start()
    try:
      registered = registry.wait_for_registered(exclude={h0})
    finally:
      t.join()
    self.assertEqual([h for _, h in registered], [h0, h1])

    registry.close_registration()
    self.assertEmpty(registry.wait_for_registered(exclude={h0, h1}))

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_close_registration_and_close_reject_new_registrations(
      self, mock_from_address
  ):
    remote_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_from_address.return_value = remote_handle
    registry = worker_registry.WorkerRegistry()
    registry.close_registration()

    h = mock.MagicMock(spec=remote_execution.ActorHandle)
    with self.assertRaisesRegex(
        discovery.RegistrationUnavailableError, "registration is closed"
    ):
      registry.register_handle("r0", [datatypes.Role.ROLLOUT], h, override=True)
    meta = pickle.dumps({
        "service_type": "rollout",
        "service_port": 5000,
        "worker_id": "r0",
    })
    with self.assertRaisesRegex(
        discovery.RegistrationUnavailableError, "registration is closed"
    ):
      registry.register_from_hostname("host", 0, meta)
    remote_handle.sync_close.assert_called_once()

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_register_from_hostname_rejects_concurrent_reregistration_during_probe(
      self, mock_from_address
  ):
    registry = worker_registry.WorkerRegistry()
    h_a = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_b = mock.MagicMock(spec=remote_execution.ActorHandle)
    probe = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_c = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_from_address.side_effect = [h_a, h_b, probe, h_c]

    def _meta(port: int) -> bytes:
      return pickle.dumps({
          "service_type": "rollout",
          "service_port": port,
          "worker_id": "rollout-0",
      })

    def _reregister_during_probe(method_name):
      del method_name
      # The worker at hostA restarts in place while hostB's probe runs.
      registry.register_from_hostname("hostA", 0, _meta(5001))
      raise ConnectionError("probe failed")

    probe.submit.side_effect = _reregister_during_probe
    registry.register_from_hostname("hostA", 0, _meta(5001))

    with self.assertRaisesRegex(ValueError, "re-registered concurrently"):
      registry.register_from_hostname("hostB", 0, _meta(6001))

    h_b.sync_close.assert_called_once()
    h_a.sync_close.assert_called_once()
    h_c.sync_close.assert_not_called()
    self.assertIs(registry.handle("rollout-0"), h_c)

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_register_from_hostname_fails_before_probe_when_closed_or_no_address(
      self, mock_from_address
  ):
    registry = worker_registry.WorkerRegistry()
    existing = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], existing)
    new_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_from_address.return_value = new_handle
    meta = pickle.dumps({
        "service_type": "rollout",
        "service_port": 6001,
        "worker_id": "rollout-0",
    })

    # An existing rollout worker without an address cannot be probed.
    with self.assertRaisesRegex(ValueError, "has no address to probe"):
      registry.register_from_hostname("hostB", 0, meta)
    self.assertIs(registry.handle("rollout-0"), existing)
    existing.sync_close.assert_not_called()
    new_handle.sync_close.assert_called_once()

    # A closed registry rejects registration without creating a probe handle.
    registry.close_registration()
    mock_from_address.reset_mock()  # Also resets `new_handle`'s call counts.
    with self.assertRaisesRegex(
        discovery.RegistrationUnavailableError, "registration is closed"
    ):
      registry.register_from_hostname("hostB", 0, meta)
    mock_from_address.assert_called_once()  # Only the new worker's handle.
    new_handle.sync_close.assert_called_once()

  def test_wait_for_workers_counts_only_requested_statuses(self):
    registry = worker_registry.WorkerRegistry()
    h0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], h0)
    with self.assertRaises(TimeoutError):
      registry.wait_for_workers(
          {datatypes.Role.ROLLOUT: 1},
          statuses=(worker_registry.AdmissionStatus.ACTIVE,),
          timeout=0.05,
      )
    worker_registry_testing.set_status(
        registry, "r0", worker_registry.AdmissionStatus.ACTIVE
    )
    registry.wait_for_workers(
        {datatypes.Role.ROLLOUT: 1},
        statuses=(worker_registry.AdmissionStatus.ACTIVE,),
        timeout=1.0,
    )

  def test_register_local_worker_rejected_after_close(self):
    registry = worker_registry.WorkerRegistry()
    registry.close()
    with self.assertRaisesRegex(
        discovery.RegistrationUnavailableError, "registration is closed"
    ):
      registry.register(mock_worker.MockWorker("t0", roles={"trainer"}))
    self.assertEmpty(registry)

  @mock.patch.object(
      remote_execution.ActorHandle, "from_address", autospec=True
  )
  def test_register_from_hostname_duplicate_instance_id_is_noop_across_roles(
      self, mock_from_address
  ):
    registry = worker_registry.WorkerRegistry()
    h_rollout_1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_rollout_dup = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_rollout_2 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_trainer_1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_trainer_dup = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_from_address.side_effect = [
        h_rollout_1,
        h_rollout_dup,
        h_rollout_2,
        h_trainer_1,
        h_trainer_dup,
    ]

    meta_r_a = pickle.dumps({
        "service_type": "rollout",
        "service_port": 5001,
        "worker_id": "rollout-0",
        "instance_id": "inst-a",
    })
    info_1 = registry.register_from_hostname("host", 0, meta_r_a)
    self.assertEqual(info_1.instance_id, "inst-a")
    worker_registry_testing.set_status(
        registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )

    # Same `(address, instance_id)` retry after promotion is an idempotent no-op
    # that closes only the unused duplicate handle and keeps ACTIVE status.
    info_dup = registry.register_from_hostname("host", 0, meta_r_a)
    self.assertEqual(info_dup, info_1)
    self.assertIs(registry.handle("rollout-0"), h_rollout_1)
    self.assertEqual(
        registry.status("rollout-0"), worker_registry.AdmissionStatus.ACTIVE
    )
    h_rollout_1.sync_close.assert_not_called()
    h_rollout_dup.sync_close.assert_called_once()

    # Different `instance_id` on the same address is an in-place restart:
    # displaces `h_rollout_1` and stages `h_rollout_2` in REGISTERED.
    meta_r_b = pickle.dumps({
        "service_type": "rollout",
        "service_port": 5001,
        "worker_id": "rollout-0",
        "instance_id": "inst-b",
    })
    info_2 = registry.register_from_hostname("host", 0, meta_r_b)
    self.assertEqual(info_2.instance_id, "inst-b")
    h_rollout_1.sync_close.assert_called_once()
    self.assertIs(registry.handle("rollout-0"), h_rollout_2)
    self.assertEqual(
        registry.status("rollout-0"),
        worker_registry.AdmissionStatus.REGISTERED,
    )

    # Also covers non-rollout roles (e.g. ACTIVE trainer retrying discovery).
    meta_t = pickle.dumps({
        "service_type": "trainer",
        "service_port": 5000,
        "worker_id": "trainer-0",
        "instance_id": "trainer-inst-1",
    })
    registry.register_from_hostname("host", 0, meta_t)
    worker_registry_testing.set_status(
        registry, "trainer-0", worker_registry.AdmissionStatus.ACTIVE
    )
    registry.register_from_hostname("host", 0, meta_t)
    self.assertIs(registry.handle("trainer-0"), h_trainer_1)
    h_trainer_1.sync_close.assert_not_called()
    h_trainer_dup.sync_close.assert_called_once()

  def _tpu_info(
      self, num_chips: int, pool_id: str, family: str = "v6e"
  ) -> datatypes.AcceleratorInfo:
    return datatypes.AcceleratorInfo(
        accelerator_kind="tpu",
        family=family,
        num_chips=num_chips,
        num_devices=num_chips,
        devices_per_chip=1,
        pool_id=pool_id,
    )

  def test_register_rejects_prepopulated_accelerator_info(self):
    registry = worker_registry.WorkerRegistry()
    bad_worker = mock_worker.MockWorker("w0", {"rollout"})
    bad_worker._info = dataclasses.replace(  # pylint: disable=protected-access
        bad_worker.info(),
        accelerator_info=self._tpu_info(4, "worker:w0"),
    )
    with self.assertRaisesRegex(ValueError, "set_accelerator_info"):
      registry.register(bad_worker)

  def test_set_accelerator_info_stale_handle_is_noop(self):
    registry = worker_registry.WorkerRegistry()
    h_live = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_stale = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("w0", [datatypes.Role.ACTOR], h_live)
    self.assertTrue(
        registry.set_accelerator_info(
            "w0", self._tpu_info(8, "worker:w0"), expected_handle=h_live
        )
    )
    self.assertFalse(
        registry.set_accelerator_info(
            "w0", self._tpu_info(4, "worker:w0"), expected_handle=h_stale
        )
    )
    self.assertEqual(
        registry.info("w0").accelerator_info, self._tpu_info(8, "worker:w0")
    )

  def test_chip_counts_deduplicate_fused_multi_role_worker(self):
    registry = worker_registry.WorkerRegistry()
    h_fused = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle(
        "fused-0", [datatypes.Role.ACTOR, datatypes.Role.REFERENCE], h_fused
    )
    registry.set_accelerator_info(
        "fused-0", self._tpu_info(8, "worker:fused-0"), expected_handle=h_fused
    )
    worker_registry_testing.set_status(
        registry, "fused-0", worker_registry.AdmissionStatus.ACTIVE
    )
    counts = registry.chip_counts()
    self.assertEqual(counts[("trainer", "active")], 8)
    self.assertEqual(counts[("reference", "active")], 8)
    self.assertEqual(counts[("all", "active")], 8)

  def test_chip_counts_colocated_pool_active_beats_pending(self):
    registry = worker_registry.WorkerRegistry()
    # Register PENDING workers first (including a same-role pair sharing a pool
    # plus a separate disaggregated pool) so neither first-writer-wins nor
    # last-writer-wins nor missing pool_id isolation can pass.
    h_col_r_pend = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_col_r_act = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_col_t = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_other = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle(
        "col-rollout-pend", [datatypes.Role.ROLLOUT], h_col_r_pend
    )
    registry.register_handle(
        "col-rollout-act", [datatypes.Role.ROLLOUT], h_col_r_act
    )
    registry.register_handle("col-trainer", [datatypes.Role.ACTOR], h_col_t)
    registry.register_handle("other-rollout", [datatypes.Role.ROLLOUT], h_other)
    shared_pool = "colocated:host0:0,1,2,3"
    registry.set_accelerator_info(
        "col-rollout-pend",
        self._tpu_info(4, shared_pool),
        expected_handle=h_col_r_pend,
    )
    registry.set_accelerator_info(
        "col-rollout-act",
        self._tpu_info(4, shared_pool),
        expected_handle=h_col_r_act,
    )
    registry.set_accelerator_info(
        "col-trainer", self._tpu_info(4, shared_pool), expected_handle=h_col_t
    )
    registry.set_accelerator_info(
        "other-rollout",
        self._tpu_info(8, "worker:other-rollout"),
        expected_handle=h_other,
    )
    worker_registry_testing.set_status(
        registry,
        "col-rollout-pend",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    worker_registry_testing.set_status(
        registry, "col-rollout-act", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry,
        "col-trainer",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    worker_registry_testing.set_status(
        registry, "other-rollout", worker_registry.AdmissionStatus.ACTIVE
    )
    counts = registry.chip_counts()
    self.assertEqual(counts[("trainer", "active")], 0)
    self.assertEqual(counts[("trainer", "pending_weight_sync")], 4)
    self.assertEqual(counts[("rollout", "active")], 12)
    self.assertEqual(counts[("rollout", "pending_weight_sync")], 0)
    self.assertEqual(counts[("all", "active")], 12)
    self.assertEqual(counts[("all", "pending_weight_sync")], 0)

  def test_set_accelerator_info_rejects_shared_pool_mismatch_and_invalid_roles(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    shared_pool = "colocated:host0:0,1,2,3"
    h_ok = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_bad = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_sep = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_noncompute = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("col-ok", [datatypes.Role.ACTOR], h_ok)
    registry.register_handle("col-bad", [datatypes.Role.REFERENCE], h_bad)
    registry.register_handle("other-pool", [datatypes.Role.ROLLOUT], h_sep)
    registry.register_handle("weight-only", ["weight_sync"], h_noncompute)
    registry.set_accelerator_info(
        "col-ok", self._tpu_info(4, shared_pool), expected_handle=h_ok
    )
    worker_registry_testing.set_status(
        registry, "col-ok", worker_registry.AdmissionStatus.ACTIVE
    )
    # Different pool_id with different hardware is allowed (tests pool_id filter).
    self.assertTrue(
        registry.set_accelerator_info(
            "other-pool",
            self._tpu_info(8, "worker:other-pool", family="v5e"),
            expected_handle=h_sep,
        )
    )
    before_counts = registry.chip_counts()
    mismatches = (
        ("num_chips", self._tpu_info(8, shared_pool)),
        ("family", self._tpu_info(4, shared_pool, family="v5e")),
        (
            "accelerator_kind",
            datatypes.AcceleratorInfo(
                accelerator_kind="gpu",
                family="h100",
                num_chips=4,
                num_devices=4,
                devices_per_chip=1,
                pool_id=shared_pool,
            ),
        ),
    )
    for label, bad_info in mismatches:
      with self.subTest(mismatch=label):
        with self.assertRaisesRegex(ValueError, "AcceleratorInfo mismatch"):
          registry.set_accelerator_info(
              "col-bad", bad_info, expected_handle=h_bad
          )
        self.assertIsNone(registry.info("col-bad").accelerator_info)
        self.assertEqual(registry.chip_counts(), before_counts)

    with self.assertRaisesRegex(ValueError, "compute role"):
      registry.set_accelerator_info(
          "weight-only",
          self._tpu_info(4, "worker:weight-only"),
          expected_handle=h_noncompute,
      )

  def test_cpu_zero_chip_promotion_does_not_log_noop_transition(self):
    registry = worker_registry.WorkerRegistry()
    h_cpu = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("cpu-rollout", [datatypes.Role.ROLLOUT], h_cpu)
    registry.set_accelerator_info(
        "cpu-rollout",
        datatypes.AcceleratorInfo.cpu("worker:cpu-rollout", num_devices=2),
        expected_handle=h_cpu,
    )
    with self.assertNoLogs(level="INFO"):
      worker_registry_testing.set_status(
          registry, "cpu-rollout", worker_registry.AdmissionStatus.ACTIVE
      )

  def test_register_override_displacement_logs_chip_drop(self):
    registry = worker_registry.WorkerRegistry()
    h_old = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_new = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], h_old)
    registry.set_accelerator_info(
        "r0", self._tpu_info(16, "worker:r0"), expected_handle=h_old
    )
    worker_registry_testing.set_status(
        registry, "r0", worker_registry.AdmissionStatus.ACTIVE
    )
    with self.assertLogs(level="INFO") as logs:
      registry.register_handle(
          "r0", [datatypes.Role.ROLLOUT], h_new, override=True
      )
    self.assertTrue(
        any(
            "[cluster-chips] event=displace worker=r0" in line
            and "active_total=16->0 (-16)" in line
            for line in logs.output
        )
    )
    self.assertEqual(registry.chip_counts()[("rollout", "active")], 0)

  def test_unregister_handle_drops_counts_to_zero_and_returns_worker_info(self):
    registry = worker_registry.WorkerRegistry()
    h_r0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], h_r0)
    registry.set_accelerator_info(
        "r0", self._tpu_info(16, "worker:r0"), expected_handle=h_r0
    )
    with self.assertLogs(level="INFO") as active_logs:
      worker_registry_testing.set_status(
          registry, "r0", worker_registry.AdmissionStatus.ACTIVE
      )
    self.assertTrue(
        any(
            "[cluster-chips]" in line and "active_total=0->16" in line
            for line in active_logs.output
        )
    )
    with self.assertLogs(level="INFO") as evict_logs:
      evicted = registry.unregister_handle(h_r0)
    self.assertEqual(
        (
            evicted.worker_id if evicted is not None else None,
            evicted.accelerator_info if evicted is not None else None,
        ),
        ("r0", self._tpu_info(16, "worker:r0")),
    )
    self.assertEqual(registry.chip_counts()[("rollout", "active")], 0)
    self.assertEqual(registry.chip_counts()[("all", "active")], 0)
    self.assertTrue(
        any(
            "[cluster-chips] event=evict worker=r0" in line
            and "active_total=16->0 (-16)" in line
            for line in evict_logs.output
        )
    )

  def test_chip_telemetry_snapshot_integrates_mid_step_surge(self):
    now = [100.0]
    registry = worker_registry.WorkerRegistry(clock=lambda: now[0])
    h_r0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_r1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], h_r0)
    registry.register_handle("r1", [datatypes.Role.ROLLOUT], h_r1)
    registry.set_accelerator_info(
        "r0", self._tpu_info(16, "worker:r0"), expected_handle=h_r0
    )
    registry.set_accelerator_info(
        "r1", self._tpu_info(48, "worker:r1"), expected_handle=h_r1
    )
    worker_registry_testing.set_status(
        registry, "r0", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry, "r1", worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC
    )

    start_snap = registry.chip_telemetry_snapshot()
    # 90 seconds at 16 active chips, then promote r1 (+48 -> 64) for 10 seconds.
    now[0] = 190.0
    registry.set_status(
        "r1",
        worker_registry.AdmissionStatus.ACTIVE,
        expected_handle=h_r1,
        expected_status=worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    now[0] = 200.0
    end_snap = registry.chip_telemetry_snapshot()
    dt = end_snap.timestamp_s - start_snap.timestamp_s
    self.assertAlmostEqual(dt, 100.0)
    self.assertAlmostEqual(
        (end_snap.chip_seconds["rollout"] - start_snap.chip_seconds["rollout"])
        / dt,
        20.8,
    )
    self.assertAlmostEqual(
        (end_snap.chip_seconds["all"] - start_snap.chip_seconds["all"]) / dt,
        20.8,
    )
    self.assertEqual(end_snap.counts[("all", "active")], 64)

  def test_chip_telemetry_snapshot_flushes_before_all_mutations(self):
    now = [0.0]
    registry = worker_registry.WorkerRegistry(clock=lambda: now[0])
    h_r0 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_r1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], h_r0)
    registry.register_handle("r1", [datatypes.Role.ROLLOUT], h_r1)
    registry.set_accelerator_info(
        "r0", self._tpu_info(4, "worker:r0"), expected_handle=h_r0
    )
    registry.set_accelerator_info(
        "r1", self._tpu_info(8, "worker:r1"), expected_handle=h_r1
    )
    worker_registry_testing.set_status(
        registry, "r0", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry, "r1", worker_registry.AdmissionStatus.ACTIVE
    )

    # 1. Crash-restart displacement (override=True): 12*10 + 8*10 = 200.
    now[0] = 10.0
    h_r0_new = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle(
        "r0", [datatypes.Role.ROLLOUT], h_r0_new, override=True
    )
    now[0] = 20.0
    snap1 = registry.chip_telemetry_snapshot()
    self.assertAlmostEqual(snap1.chip_seconds["rollout"], 200.0)
    self.assertAlmostEqual(snap1.chip_seconds["all"], 200.0)

    # 2. set_accelerator_info on active worker: +8*10 + 12*10 = 400.
    h_r2 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r2", [datatypes.Role.ROLLOUT], h_r2)
    worker_registry_testing.set_status(
        registry, "r2", worker_registry.AdmissionStatus.ACTIVE
    )
    now[0] = 30.0
    registry.set_accelerator_info(
        "r2", self._tpu_info(4, "worker:r2"), expected_handle=h_r2
    )
    now[0] = 40.0
    snap2 = registry.chip_telemetry_snapshot()
    self.assertAlmostEqual(snap2.chip_seconds["rollout"], 400.0)

    # 3. unregister(): +12*10 + 8*10 = 600.
    now[0] = 50.0
    registry.unregister("r2")
    now[0] = 60.0
    snap3 = registry.chip_telemetry_snapshot()
    self.assertAlmostEqual(snap3.chip_seconds["rollout"], 600.0)

    # 4. unregister_handle() eviction: +12*10 + 8*10 = 800.
    h_r3 = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r3", [datatypes.Role.ROLLOUT], h_r3)
    registry.set_accelerator_info(
        "r3", self._tpu_info(4, "worker:r3"), expected_handle=h_r3
    )
    worker_registry_testing.set_status(
        registry, "r3", worker_registry.AdmissionStatus.ACTIVE
    )
    now[0] = 70.0
    self.assertIsNotNone(registry.unregister_handle(h_r3))
    now[0] = 80.0
    snap4 = registry.chip_telemetry_snapshot()
    self.assertAlmostEqual(snap4.chip_seconds["rollout"], 800.0)

    # 5. close(): +8*10 + 0*10 = 880.
    now[0] = 90.0
    registry.close()
    now[0] = 100.0
    snap5 = registry.chip_telemetry_snapshot()
    self.assertAlmostEqual(snap5.chip_seconds["rollout"], 880.0)
    self.assertAlmostEqual(snap5.chip_seconds["all"], 880.0)

  def test_chip_telemetry_snapshot_deduplicates_colocated_pool_chip_seconds(
      self,
  ):
    now = [10.0]
    registry = worker_registry.WorkerRegistry(clock=lambda: now[0])
    shared_pool = "colocated:host0:0,1,2,3"
    h_t = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_r = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("trainer-0", [datatypes.Role.ACTOR], h_t)
    registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h_r)
    registry.set_accelerator_info(
        "trainer-0", self._tpu_info(4, shared_pool), expected_handle=h_t
    )
    registry.set_accelerator_info(
        "rollout-0", self._tpu_info(4, shared_pool), expected_handle=h_r
    )
    worker_registry_testing.set_status(
        registry, "trainer-0", worker_registry.AdmissionStatus.ACTIVE
    )
    worker_registry_testing.set_status(
        registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
    )

    start_snap = registry.chip_telemetry_snapshot()
    now[0] = 20.0
    end_snap = registry.chip_telemetry_snapshot()
    self.assertAlmostEqual(
        end_snap.chip_seconds["trainer"] - start_snap.chip_seconds["trainer"],
        40.0,
    )
    self.assertAlmostEqual(
        end_snap.chip_seconds["rollout"] - start_snap.chip_seconds["rollout"],
        40.0,
    )
    self.assertAlmostEqual(
        end_snap.chip_seconds["all"] - start_snap.chip_seconds["all"],
        40.0,
    )


if __name__ == "__main__":
  absltest.main()
