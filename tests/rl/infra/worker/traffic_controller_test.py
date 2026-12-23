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

"""Tests for traffic_controller."""

import asyncio
import threading
import unittest
from unittest import mock

from absl.testing import absltest
from tunix.rl.common import datatypes
from tunix.rl.infra.worker import traffic_controller

WorkerState = datatypes.WorkerState


class TrafficControllerTest(unittest.IsolatedAsyncioTestCase):

  async def asyncSetUp(self):
    self.controller = traffic_controller.TrafficController()

  def test_constructible_outside_event_loop_and_validates_state(self):
    ctrl = traffic_controller.TrafficController(
        initial_state=WorkerState.PENDING
    )
    self.assertEqual(ctrl.state, WorkerState.PENDING)
    self.assertFalse(ctrl.is_admission_open())
    self.assertFalse(ctrl.reopen())
    self.assertEqual(ctrl.state, WorkerState.PENDING)

    with self.assertRaisesRegex(
        RuntimeError, "Invalid transition from PENDING to READY"
    ):
      ctrl.state = WorkerState.READY
    for state in (
        WorkerState.PENDING,
        WorkerState.INITIALIZING,
        WorkerState.ERROR,
    ):
      c = traffic_controller.TrafficController(initial_state=state)
      with self.assertRaisesRegex(
          traffic_controller.AdmissionClosedError,
          f"not ready \\(state={state.name}\\)",
      ) as ctx:
        c.check_admission_open()
      self.assertNotIsInstance(
          ctx.exception, traffic_controller.WorkerDrainingError
      )
      with self.assertRaises(traffic_controller.AdmissionClosedError):
        asyncio.run(c.wait_for_admission())
    ctrl.state = WorkerState.INITIALIZING
    ctrl.state = WorkerState.READY
    self.assertTrue(ctrl.is_admission_open())

  def test_error_hierarchy(self):
    closed = traffic_controller.AdmissionClosedError("stopped")
    draining = traffic_controller.WorkerDrainingError("draining")
    self.assertIsInstance(closed, RuntimeError)
    self.assertNotIsInstance(closed, traffic_controller.WorkerDrainingError)
    self.assertIsInstance(draining, traffic_controller.AdmissionClosedError)

  async def test_transition_to_syncing_and_reopen(self):
    self.controller.transition_to_syncing()
    self.assertEqual(self.controller.state, WorkerState.SYNCING)
    self.assertFalse(self.controller.is_admission_open())
    # Idempotent while already SYNCING and not drain-requested.
    self.controller.transition_to_syncing()
    self.assertTrue(self.controller.reopen())
    self.assertEqual(self.controller.state, WorkerState.READY)
    self.assertTrue(self.controller.is_admission_open())
    # Idempotent reopen while already READY.
    self.assertTrue(self.controller.reopen())

  async def test_request_drain_and_stop_error_separation(self):
    self.assertTrue(self.controller.request_drain())
    self.assertTrue(self.controller.request_drain())  # Idempotent.
    self.assertEqual(self.controller.state, WorkerState.DRAINING)
    self.assertTrue(self.controller.is_drain_requested)
    self.assertFalse(self.controller.is_admission_open())
    self.assertFalse(self.controller.reopen())
    self.assertEqual(self.controller.state, WorkerState.DRAINING)

    with self.assertRaisesRegex(
        traffic_controller.WorkerDrainingError, "draining"
    ):
      self.controller.check_admission_open()
    with self.assertRaisesRegex(
        traffic_controller.WorkerDrainingError,
        "Invalid transition from DRAINING to SYNCING",
    ):
      self.controller.transition_to_syncing()
    with self.assertRaisesRegex(
        traffic_controller.WorkerDrainingError,
        "Invalid transition from DRAINING to SYNCING",
    ):
      self.controller.transition_to_syncing(allow_active_sync=True)

    self.controller.stop()
    self.assertEqual(self.controller.state, WorkerState.STOPPED)
    self.assertFalse(self.controller.reopen())
    with self.assertRaisesRegex(
        RuntimeError, "Invalid transition from STOPPED to DRAINING"
    ):
      self.controller.request_drain()

    # Planned drain() followed by stop() still surfaces WorkerDrainingError so
    # late RPCs during shutdown stay graceful.
    with self.assertRaisesRegex(
        traffic_controller.WorkerDrainingError, "draining"
    ):
      self.controller.check_admission_open()
    with self.assertRaisesRegex(
        traffic_controller.WorkerDrainingError,
        r"Invalid transition from STOPPED to SYNCING \(drain requested\)",
    ):
      self.controller.transition_to_syncing()

    # Abrupt stop() without prior drain raises plain AdmissionClosedError, NOT
    # WorkerDrainingError.
    abrupt = traffic_controller.TrafficController()
    abrupt.stop()
    with self.assertRaisesRegex(
        traffic_controller.AdmissionClosedError, "stopped"
    ) as ctx:
      abrupt.check_admission_open()
    self.assertNotIsInstance(
        ctx.exception, traffic_controller.WorkerDrainingError
    )
    with self.assertRaisesRegex(
        traffic_controller.AdmissionClosedError,
        "Invalid transition from STOPPED to SYNCING",
    ) as ctx:
      abrupt.transition_to_syncing()
    self.assertNotIsInstance(
        ctx.exception, traffic_controller.WorkerDrainingError
    )

  async def test_drain_during_syncing_latches_and_reopens_to_draining(self):
    self.controller.transition_to_syncing()
    waiter = asyncio.create_task(self.controller.wait_for_admission())
    sync_exit = asyncio.create_task(
        self.controller.wait_for_sync_exit(timeout_s=5.0)
    )
    await asyncio.sleep(0)
    self.assertFalse(waiter.done())
    self.assertFalse(sync_exit.done())

    # Draining during SYNCING latches without leaving SYNCING.
    self.assertFalse(self.controller.request_drain())
    self.assertEqual(self.controller.state, WorkerState.SYNCING)
    self.assertTrue(self.controller.is_drain_requested)
    self.assertFalse(await self.controller.wait_for_sync_exit(timeout_s=0.0))
    self.assertFalse(await self.controller.wait_for_sync_exit(timeout_s=0.01))
    with self.assertRaisesRegex(
        traffic_controller.WorkerDrainingError,
        r"SYNCING \(drain requested\)",
    ):
      self.controller.transition_to_syncing()
    # Active-round H2D remains allowed while SYNCING.
    self.controller.transition_to_syncing(allow_active_sync=True)

    # reopen() transitions atomically SYNCING -> DRAINING and wakes waiters.
    self.assertFalse(self.controller.reopen())
    self.assertEqual(self.controller.state, WorkerState.DRAINING)
    self.assertTrue(await asyncio.wait_for(sync_exit, timeout=1.0))
    with self.assertRaisesRegex(
        traffic_controller.WorkerDrainingError, "draining"
    ):
      await asyncio.wait_for(waiter, timeout=1.0)

  async def test_stop_during_syncing_wakes_admission_and_sync_exit(self):
    self.controller.transition_to_syncing()
    waiter = asyncio.create_task(self.controller.wait_for_admission())
    sync_exit = asyncio.create_task(
        self.controller.wait_for_sync_exit(timeout_s=5.0)
    )
    await asyncio.sleep(0)
    self.assertFalse(waiter.done())
    self.assertFalse(sync_exit.done())

    self.controller.stop()
    self.assertTrue(await asyncio.wait_for(sync_exit, timeout=1.0))
    with self.assertRaisesRegex(
        traffic_controller.AdmissionClosedError, "stopped"
    ) as ctx:
      await asyncio.wait_for(waiter, timeout=1.0)
    self.assertNotIsInstance(
        ctx.exception, traffic_controller.WorkerDrainingError
    )

  def test_stop_and_wait_across_sequential_event_loops(self):
    ctrl = traffic_controller.TrafficController()
    asyncio.run(ctrl.wait_for_admission())
    ctrl.transition_to_syncing()
    self.assertFalse(asyncio.run(ctrl.wait_for_sync_exit(timeout_s=0.001)))
    self.assertIsNotNone(ctrl._sync_gate_loop)  # pylint: disable=protected-access
    ctrl.stop()
    self.assertIsNone(ctrl._sync_gate_loop)  # pylint: disable=protected-access
    self.assertEqual(ctrl.state, WorkerState.STOPPED)
    self.assertTrue(asyncio.run(ctrl.wait_for_sync_exit(timeout_s=0.0)))

  async def test_concurrent_second_running_loop_raises(self):
    self.controller.transition_to_syncing()
    waiter = asyncio.create_task(self.controller.wait_for_admission())
    await asyncio.sleep(0)
    errors: list[BaseException] = []

    def _other_loop():
      try:
        asyncio.run(self.controller.wait_for_sync_exit(timeout_s=0.1))
      except BaseException as exc:  # pylint: disable=broad-except
        errors.append(exc)

    thread = threading.Thread(target=_other_loop, daemon=True)
    thread.start()
    thread.join(timeout=2.0)
    self.assertEqual(len(errors), 1)
    self.assertIsInstance(errors[0], RuntimeError)
    self.assertIn("running event loop", str(errors[0]))
    self.controller.reopen()
    await asyncio.wait_for(waiter, timeout=1.0)

  async def test_state_setter_respects_drain_latch_and_syncing_to_draining(
      self,
  ):
    self.controller.transition_to_syncing()
    self.assertFalse(self.controller.request_drain())
    with self.assertRaisesRegex(
        RuntimeError,
        r"Invalid transition from SYNCING to READY \(drain requested\)",
    ):
      self.controller.state = WorkerState.READY
    self.assertEqual(self.controller.state, WorkerState.SYNCING)
    # Direct SYNCING -> DRAINING transition is allowed and opens the sync gate.
    self.controller.state = WorkerState.DRAINING
    self.assertEqual(self.controller.state, WorkerState.DRAINING)
    self.assertTrue(await self.controller.wait_for_sync_exit(timeout_s=0.0))

  async def test_cross_thread_sync_gate_reconciles_stale_callbacks(self):
    # Bind the sync gate to the running loop, then reopen to READY.
    self.controller.transition_to_syncing()
    self.assertFalse(await self.controller.wait_for_sync_exit(timeout_s=0.001))
    self.assertTrue(self.controller.reopen())
    loop = asyncio.get_running_loop()

    # Defer off-loop call_soon_threadsafe callbacks to deterministically pin
    # both the early-wait race and the stale-callback overwrite race.
    deferred = []
    with mock.patch.object(
        loop,
        "call_soon_threadsafe",
        side_effect=lambda fn, *args: deferred.append((fn, args)),
    ):
      worker = threading.Thread(
          target=self.controller.transition_to_syncing, daemon=True
      )
      worker.start()
      worker.join(timeout=2.0)

    self.assertEqual(len(deferred), 1)
    # Before the queued callback runs, both wait_for_sync_exit and
    # wait_for_admission must still observe SYNCING (never slip past stale set).
    self.assertFalse(await self.controller.wait_for_sync_exit(timeout_s=0.0))
    waiter = asyncio.create_task(self.controller.wait_for_admission())
    await asyncio.sleep(0)
    self.assertFalse(waiter.done())

    # On-loop reopen() opens the gate synchronously; replaying the stale
    # off-loop callback afterwards must NOT re-close the gate.
    self.assertTrue(self.controller.reopen())
    await asyncio.wait_for(waiter, timeout=1.0)
    for fn, args in deferred:
      fn(*args)
    self.assertTrue(self.controller._sync_gate_open.is_set())  # pylint: disable=protected-access
    await asyncio.wait_for(self.controller.wait_for_admission(), timeout=1.0)

  def test_ready_wait_skips_loop_bind_and_stopped_unclosed_loop_rebinds(self):
    ctrl = traffic_controller.TrafficController()
    loop1 = asyncio.new_event_loop()
    loop2 = asyncio.new_event_loop()
    try:
      loop1.run_until_complete(ctrl.wait_for_admission())
      self.assertIsNone(ctrl._sync_gate_loop)  # pylint: disable=protected-access
      ctrl.transition_to_syncing()
      self.assertFalse(
          loop1.run_until_complete(ctrl.wait_for_sync_exit(timeout_s=0.001))
      )
      self.assertIs(ctrl._sync_gate_loop, loop1)  # pylint: disable=protected-access
      # loop1 is stopped (not closed); a second loop may rebind cleanly.
      self.assertFalse(
          loop2.run_until_complete(ctrl.wait_for_sync_exit(timeout_s=0.001))
      )
      self.assertIs(ctrl._sync_gate_loop, loop2)  # pylint: disable=protected-access
    finally:
      loop1.close()
      loop2.close()

  async def test_wait_for_admission_reblocks_on_back_to_back_syncing(self):
    self.controller.transition_to_syncing()
    waiter = asyncio.create_task(self.controller.wait_for_admission())
    await asyncio.sleep(0)
    self.assertFalse(waiter.done())

    # Round 1 reopens (scheduling waiter wakeup) and round 2 starts before
    # waiter resumes: waiter must stay blocked until round 2 reopens.
    self.assertTrue(self.controller.reopen())
    self.controller.transition_to_syncing()
    await asyncio.sleep(0)
    self.assertFalse(waiter.done())

    self.assertTrue(self.controller.reopen())
    await asyncio.wait_for(waiter, timeout=1.0)


if __name__ == "__main__":
  absltest.main()
