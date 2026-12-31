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

"""Tests for the LifecycleDriver."""

import asyncio
from collections.abc import Callable
import concurrent.futures
import pickle
import threading
import time
from unittest import mock

from absl.testing import absltest
import portpicker
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import lifecycle
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import mock_worker
from tunix.rl.infra.worker import remote_execution
from tunix.tests.rl import worker_registry_testing

WorkerState = datatypes.WorkerState


_DUMMY_DATA = {"max_prompt_length": 4, "max_response_tokens": 8}


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 5.0) -> bool:
  """Polls `predicate` until it holds or `timeout_s` elapses."""
  deadline = time.monotonic() + timeout_s
  while not predicate():
    if time.monotonic() > deadline:
      return False
    time.sleep(0.01)
  return True


class LifecycleDriverTest(absltest.TestCase):

  def test_bring_up_transitions_mocks_to_ready(self):
    registry = worker_registry.WorkerRegistry()
    rollout = mock_worker.MockWorker(worker_id="r0", roles={"rollout"})
    trainer = mock_worker.MockWorker(worker_id="t0", roles={"trainer"})
    registry.register(rollout)
    registry.register(trainer)

    lifecycle.LifecycleDriver(registry).bring_up(_DUMMY_DATA)

    self.assertEqual(rollout.state, WorkerState.READY)
    self.assertEqual(trainer.state, WorkerState.READY)
    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.ACTIVE
    )
    self.assertEqual(
        registry.status("t0"), worker_registry.AdmissionStatus.ACTIVE
    )

  def test_shutdown_transitions_mocks_to_stopped(self):
    registry = worker_registry.WorkerRegistry()
    trainer = mock_worker.MockWorker(worker_id="t0", roles={"trainer"})
    registry.register(trainer)
    driver = lifecycle.LifecycleDriver(registry)
    driver.bring_up(_DUMMY_DATA)

    driver.shutdown()

    self.assertEqual(trainer.state, WorkerState.STOPPED)
    self.assertFalse(trainer.last_stop_abort)

  def test_shutdown_abort_forwards_abort_to_workers(self):
    registry = worker_registry.WorkerRegistry()
    trainer = mock_worker.MockWorker(worker_id="t0", roles={"trainer"})
    remote_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    remote_handle.submit.return_value = datatypes.Response()
    registry.register(trainer)
    registry.register_handle(
        "r-remote", [datatypes.Role.ROLLOUT], remote_handle
    )
    driver = lifecycle.LifecycleDriver(registry)
    driver.bring_up(_DUMMY_DATA)
    remote_handle.submit.reset_mock()

    driver.shutdown(abort=True)

    self.assertEqual(trainer.state, WorkerState.STOPPED)
    self.assertTrue(trainer.last_stop_abort)
    remote_handle.submit.assert_called_once_with("stop", abort=True)

  def test_shutdown_over_loopback_grpc_drains_and_latches_abort_flag(self):
    for abort_flag in (False, True):
      with self.subTest(abort=abort_flag):
        port = portpicker.pick_unused_port()
        worker = mock_worker.MockWorker(worker_id="t-grpc", roles={"trainer"})
        server_ready = threading.Event()
        result_box: dict[str, object] = {}

        def _serve_node(
            worker: mock_worker.MockWorker,
            port: int,
            server_ready: threading.Event,
            result_box: dict[str, object],
        ) -> None:
          async def _server_main() -> bool:
            stop_event = asyncio.Event()
            loop = asyncio.get_running_loop()
            abort_requested = False

            def _request_shutdown(abort: bool = False) -> None:
              nonlocal abort_requested
              if abort:
                abort_requested = True
              stop_event.set()

            def _on_worker_stop(abort: bool = False) -> None:
              loop.call_soon_threadsafe(_request_shutdown, abort)

            worker.set_on_stop(_on_worker_stop)
            server = remote_execution.GrpcRemoteExecutionServer(worker)
            await server.start_serving_async(port)
            server_ready.set()
            try:
              await stop_event.wait()
            finally:
              worker.set_on_stop(None)
              await asyncio.sleep(0)
              await server.stop_serving(grace=5.0)
              worker.stop()
            return abort_requested

          try:
            result_box["abort_requested"] = asyncio.run(_server_main())
          except BaseException as exc:  # pylint: disable=broad-exception-caught
            result_box["error"] = exc

        server_thread = threading.Thread(
            target=_serve_node,
            args=(worker, port, server_ready, result_box),
            daemon=True,
        )
        server_thread.start()
        self.assertTrue(server_ready.wait(timeout=10.0))

        registry = worker_registry.WorkerRegistry()
        handle = remote_execution.GrpcRemoteActorHandle(
            target_address=f"grpc://localhost:{port}",
            rpc_timeout_s=10.0,
        )
        try:
          registry.register_handle("t-grpc", [datatypes.Role.ACTOR], handle)
          driver = lifecycle.LifecycleDriver(registry)
          driver.bring_up(_DUMMY_DATA)
          driver.shutdown(abort=abort_flag)
        finally:
          handle.sync_close()

        server_thread.join(timeout=10.0)
        self.assertFalse(server_thread.is_alive())
        self.assertNotIn("error", result_box)
        self.assertEqual(result_box.get("abort_requested"), abort_flag)
        self.assertEqual(worker.state, WorkerState.STOPPED)

  def test_bring_up_runs_phase_by_phase(self):
    registry = worker_registry.WorkerRegistry()
    log: list[str] = []
    registry.register(mock_worker.MockWorker("a", roles={"trainer"}, log=log))
    registry.register(mock_worker.MockWorker("b", roles={"trainer"}, log=log))

    lifecycle.LifecycleDriver(registry).bring_up(_DUMMY_DATA)

    # All initializes precede all compiles, which precede all starts.
    phases = [entry.split(":")[1] for entry in log]
    self.assertEqual(
        phases,
        ["initialize", "initialize", "compile", "compile", "start", "start"],
    )

  def test_shutdown_skips_unregistered_worker(self):
    registry = worker_registry.WorkerRegistry()
    driver = lifecycle.LifecycleDriver(registry)
    missing_target = (
        datatypes.WorkerInfo(
            worker_id="missing", roles=frozenset({datatypes.Role.ROLLOUT})
        ),
        mock.MagicMock(spec=remote_execution.ActorHandle),
    )
    with mock.patch.object(
        registry,
        "targets",
        autospec=True,
        side_effect=lambda *args, **kwargs: (
            [missing_target] if kwargs.get("statuses") is None else []
        ),
    ):
      with self.assertLogs(level="WARNING") as logs:
        driver.shutdown()  # Should not raise LifecycleError
      self.assertIn("unregistered concurrently", logs.output[0])
    missing_target[1].submit.assert_not_called()

  def test_shutdown_is_best_effort_and_aggregates_failures(self):
    registry = worker_registry.WorkerRegistry()
    log: list[str] = []
    registry.register(mock_worker.MockWorker("a", roles={"trainer"}, log=log))
    registry.register(
        mock_worker.MockWorker("b", roles={"trainer"}, log=log, fail_stop=True)
    )
    registry.register(mock_worker.MockWorker("c", roles={"trainer"}, log=log))
    driver = lifecycle.LifecycleDriver(registry)
    driver.bring_up(_DUMMY_DATA)
    log.clear()

    with self.assertRaises(lifecycle.LifecycleError) as ctx:
      driver.shutdown()

    # Every worker was asked to stop even though "b" raised.
    self.assertEqual(sorted(log), ["a:stop", "b:stop", "c:stop"])
    self.assertEqual([wid for wid, _ in ctx.exception.failures], ["b"])

  def test_bring_up_awaits_async_start_coroutine(self):
    class _AsyncStartWorker(mock_worker.MockWorker):

      def __init__(self, worker_id: str):
        super().__init__(worker_id=worker_id, roles={"rollout"})
        self.async_started = False

      async def start(self) -> datatypes.Response:
        self.async_started = True
        return super().start()

    registry = worker_registry.WorkerRegistry()
    worker = _AsyncStartWorker("r_async")
    registry.register(worker)

    lifecycle.LifecycleDriver(registry).bring_up(_DUMMY_DATA)

    self.assertTrue(worker.async_started)
    self.assertEqual(worker.state, WorkerState.READY)

  def test_bring_up_runs_verify_fn_after_init_and_before_compile(self):
    registry = worker_registry.WorkerRegistry()
    log: list[str] = []

    class _MetadataWorker(mock_worker.MockWorker):

      def initialize(self) -> datatypes.Response:
        resp = super().initialize()
        return datatypes.Response(
            metadata={
                **resp.metadata,
                "drain_timeout_s": 180.0,
                "custom_key": "custom_val",
                "state": "INITIALIZING",
            }
        )

    worker = _MetadataWorker("r0", roles={"rollout"}, log=log)
    registry.register(worker)

    def _verify_fail(infos):
      self.assertLen(infos, 1)
      self.assertEqual(infos[0].resources["drain_timeout_s"], 180.0)
      self.assertNotIn("custom_key", infos[0].resources)
      self.assertNotIn("state", infos[0].resources)
      log.append("r0:verify")
      raise ValueError("verification failed before compile")

    driver = lifecycle.LifecycleDriver(registry, verify_fn=_verify_fail)
    with self.assertRaisesRegex(ValueError, "verification failed"):
      driver.bring_up(_DUMMY_DATA)

    self.assertEqual(log, ["r0:initialize", "r0:verify"])
    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.REGISTERED
    )

    # Success path ordering: initialize -> verify -> compile -> start.
    log.clear()
    driver_ok = lifecycle.LifecycleDriver(
        registry, verify_fn=lambda infos: log.append("r0:verify")
    )
    driver_ok.bring_up(_DUMMY_DATA)
    self.assertEqual(
        log, ["r0:initialize", "r0:verify", "r0:compile", "r0:start"]
    )
    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.ACTIVE
    )

  def test_bring_up_skips_verify_compile_start_when_initialize_fails(self):
    registry = worker_registry.WorkerRegistry()
    bad_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    bad_handle.submit.side_effect = RuntimeError("init failed")
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], bad_handle)
    verify_mock = mock.MagicMock()

    driver = lifecycle.LifecycleDriver(registry, verify_fn=verify_mock)
    with self.assertRaisesRegex(RuntimeError, "init failed"):
      driver.bring_up(_DUMMY_DATA)

    verify_mock.assert_not_called()
    self.assertEqual(
        bad_handle.submit.call_args_list, [mock.call("initialize")]
    )
    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.REGISTERED
    )

  def test_shutdown_stops_initial_workers_when_bring_up_fails_partway(self):
    registry = worker_registry.WorkerRegistry()
    log: list[str] = []
    started = mock_worker.MockWorker("r0", roles={"rollout"}, log=log)

    class _FailStartWorker(mock_worker.MockWorker):

      def start(self) -> datatypes.Response:
        log.append(f"{self.info().worker_id}:start_fail")
        raise RuntimeError("start boom")

    failed = _FailStartWorker("r1", roles={"rollout"}, log=log)
    registry.register(started)
    registry.register(failed)

    driver = lifecycle.LifecycleDriver(registry)
    with self.assertRaisesRegex(RuntimeError, "start boom"):
      driver.bring_up(_DUMMY_DATA)

    # Initial workers remain REGISTERED because bring_up failed before
    # enable_late_registration() ran; shutdown() must still stop them all.
    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.REGISTERED
    )
    self.assertEqual(
        registry.status("r1"), worker_registry.AdmissionStatus.REGISTERED
    )
    log.clear()

    driver.shutdown()

    self.assertEqual(sorted(log), ["r0:stop", "r1:stop"])
    self.assertEqual(started.state, WorkerState.STOPPED)
    self.assertEqual(failed.state, WorkerState.STOPPED)

  def test_bring_up_does_not_touch_reregistered_new_handle(self):
    for old_metadata in ({"drain_timeout_s": 999.0}, {}):
      registry = worker_registry.WorkerRegistry()
      old_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
      new_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
      verify_mock = mock.MagicMock()

      registry.register_handle("r0", [datatypes.Role.ROLLOUT], old_handle)

      def _make_init_then_reregister(reg, nh, meta):
        def _side_effect(method, *unused_args):
          if method == "initialize":
            reg.register_handle(
                "r0", [datatypes.Role.ROLLOUT], nh, override=True
            )
          return datatypes.Response(metadata=meta)

        return _side_effect

      old_handle.submit.side_effect = _make_init_then_reregister(
          registry, new_handle, old_metadata
      )

      driver = lifecycle.LifecycleDriver(registry, verify_fn=verify_mock)
      with self.assertRaisesRegex(RuntimeError, "re-registered"):
        driver.bring_up(_DUMMY_DATA)

      self.assertEqual(
          old_handle.submit.call_args_list, [mock.call("initialize")]
      )
      verify_mock.assert_not_called()
      new_handle.submit.assert_not_called()
      self.assertNotIn("drain_timeout_s", registry.info("r0").resources)
      self.assertEqual(
          registry.status("r0"), worker_registry.AdmissionStatus.REGISTERED
      )

  def test_late_rollout_worker_bring_up_transitions_to_pending_weight_sync(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    driver = lifecycle.LifecycleDriver(registry)
    driver.enable_late_registration()
    self.addCleanup(registry.close)

    h_late = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_late.submit.side_effect = [
        datatypes.Response(
            metadata={"drain_timeout_s": 120.0, "untracked_key": 1}
        ),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]
    registry.register_handle("rollout-late", [datatypes.Role.ROLLOUT], h_late)
    registry.wait_for_workers(
        {datatypes.Role.ROLLOUT: 1},
        statuses=(worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,),
        timeout=5.0,
    )

    self.assertEqual(
        registry.status("rollout-late"),
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    self.assertEqual(
        registry.info("rollout-late").resources["drain_timeout_s"], 120.0
    )
    self.assertNotIn("untracked_key", registry.info("rollout-late").resources)
    self.assertEqual(
        [c.args for c in h_late.submit.call_args_list],
        [("initialize",), ("compile", None), ("start",)],
    )
    driver.shutdown()
    with self.assertRaisesRegex(RuntimeError, "registration is closed"):
      registry.register_handle(
          "rollout-after-shutdown", [datatypes.Role.ROLLOUT], h_late
      )

  @mock.patch.object(remote_execution.ActorHandle, "from_address")
  def test_enable_late_registration_unregisters_non_rollout_roles(
      self, mock_from_address
  ):
    remote_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    mock_from_address.return_value = remote_handle
    registry = worker_registry.WorkerRegistry()
    driver = lifecycle.LifecycleDriver(registry)
    driver.enable_late_registration()
    self.addCleanup(registry.close)

    h_actor = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("actor-late", [datatypes.Role.ACTOR], h_actor)
    registry.register(
        mock_worker.MockWorker(worker_id="trainer-late", roles={"trainer"})
    )
    meta = pickle.dumps({
        "service_type": "trainer",
        "service_port": 5000,
        "worker_id": "trainer-remote-late",
    })
    registry.register_from_hostname("host", 0, meta)
    self.assertTrue(
        _wait_until(
            lambda: not registry.targets(
                statuses=(worker_registry.AdmissionStatus.REGISTERED,)
            )
        )
    )

    self.assertNotIn("actor-late", registry)
    self.assertNotIn("trainer-late", registry)
    self.assertNotIn("trainer-remote-late", registry)
    h_actor.sync_close.assert_called_once()
    remote_handle.sync_close.assert_called_once()
    driver.shutdown()

  def test_late_rollout_worker_reregister_before_bring_up_brings_up_new_handle_once(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    driver = lifecycle.LifecycleDriver(registry)
    driver.enable_late_registration()
    self.addCleanup(registry.close)

    old_init_started = threading.Event()
    old_init_release = threading.Event()
    self.addCleanup(old_init_release.set)
    old_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    new_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    new_handle.submit.side_effect = [
        datatypes.Response(metadata={"drain_timeout_s": 240.0}),
        datatypes.Response(),
        datatypes.Response(),
        datatypes.Response(),
    ]

    def _old_submit(method_name, *args, **kwargs):
      del args, kwargs
      if method_name == "initialize":
        old_init_started.set()
        old_init_release.wait(timeout=5.0)
        return datatypes.Response(metadata={"drain_timeout_s": 120.0})
      return datatypes.Response()

    old_handle.submit.side_effect = _old_submit

    registry.register_handle("r-rejoin", [datatypes.Role.ROLLOUT], old_handle)
    self.assertTrue(old_init_started.wait(timeout=5.0))

    # Same worker_id re-registers while old_handle is still in bring-up.
    registry.register_handle(
        "r-rejoin", [datatypes.Role.ROLLOUT], new_handle, override=True
    )
    old_init_release.set()
    registry.wait_for_workers(
        {datatypes.Role.ROLLOUT: 1},
        statuses=(worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,),
        timeout=5.0,
    )

    self.assertIs(registry.handle("r-rejoin"), new_handle)
    self.assertEqual(
        registry.status("r-rejoin"),
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    self.assertEqual(
        registry.info("r-rejoin").resources["drain_timeout_s"], 240.0
    )
    # new_handle was brought up exactly once (never touched by old_handle's
    # bring-up task).
    self.assertEqual(
        [c.args for c in new_handle.submit.call_args_list],
        [("initialize",), ("compile", None), ("start",)],
    )
    self.assertEqual(driver.bring_up_failures_total, 0)
    driver.shutdown()

  def test_late_rollout_worker_bring_up_failure_unregisters_worker(self):
    registry = worker_registry.WorkerRegistry()
    self.addCleanup(registry.close)
    driver = lifecycle.LifecycleDriver(registry)
    self.addCleanup(driver.shutdown)
    driver.enable_late_registration()

    h_bad = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_bad.submit.side_effect = [
        datatypes.Response(),
        RuntimeError("compile exploded"),
    ]
    registry.register_handle("rollout-bad", [datatypes.Role.ROLLOUT], h_bad)
    self.assertTrue(
        _wait_until(
            lambda: driver.bring_up_failures_total == 1
            and "rollout-bad" not in registry
        )
    )

    self.assertNotIn("rollout-bad", registry)
    h_bad.sync_close.assert_called_once()
    self.assertEqual(driver.bring_up_failures_total, 1)
    driver.shutdown()

  def test_shutdown_unregisters_registered_workers_and_is_idempotent(self):
    registry = worker_registry.WorkerRegistry()
    h_init = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_active = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_active.submit.return_value = datatypes.Response()
    registry.register_handle("r-active", [datatypes.Role.ROLLOUT], h_active)
    worker_registry_testing.set_status(
        registry, "r-active", worker_registry.AdmissionStatus.ACTIVE
    )

    driver = lifecycle.LifecycleDriver(registry)
    driver.enable_late_registration()
    self.addCleanup(registry.close)

    init_started = threading.Event()
    init_closed = threading.Event()
    h_init.sync_close.side_effect = init_closed.set

    def _blocking_init(method_name, *args, **kwargs):
      del method_name, args, kwargs
      init_started.set()
      init_closed.wait(timeout=5.0)
      raise RuntimeError("channel closed during initialize")

    h_init.submit.side_effect = _blocking_init
    registry.register_handle("r-init", [datatypes.Role.ROLLOUT], h_init)
    self.assertTrue(init_started.wait(timeout=5.0))
    self.assertEqual(
        registry.status("r-init"), worker_registry.AdmissionStatus.REGISTERED
    )

    driver.shutdown()

    self.assertNotIn("r-init", registry)
    h_init.sync_close.assert_called_once()
    self.assertIn("r-active", registry)
    h_active.submit.assert_called_once_with("stop")
    self.assertEqual(driver.bring_up_failures_total, 0)

    # Repeated shutdown is safe.
    driver.shutdown()

  def test_late_rollout_worker_direct_active_promotion_when_weight_sync_not_required(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    driver = lifecycle.LifecycleDriver(registry)
    driver.enable_late_registration(require_weight_sync=False)
    self.addCleanup(registry.close)

    h_late = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_late.submit.return_value = datatypes.Response()
    registry.register_handle("rollout-late", [datatypes.Role.ROLLOUT], h_late)
    registry.wait_for_workers(
        {datatypes.Role.ROLLOUT: 1},
        statuses=(worker_registry.AdmissionStatus.ACTIVE,),
        timeout=5.0,
    )

    self.assertEqual(
        registry.status("rollout-late"),
        worker_registry.AdmissionStatus.ACTIVE,
    )
    self.assertEqual(registry.handles(datatypes.Role.ROLLOUT), [h_late])
    driver.shutdown()

  def test_late_rollout_worker_bring_up_does_not_head_of_line_block_on_slow_worker(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    driver = lifecycle.LifecycleDriver(registry, max_workers=4)
    driver.enable_late_registration()
    self.addCleanup(registry.close)

    slow_init_started = threading.Event()
    slow_init_release = threading.Event()
    self.addCleanup(slow_init_release.set)
    h_slow = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_fast = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_fast.submit.return_value = datatypes.Response()

    def _slow_submit(method_name, *args, **kwargs):
      del args, kwargs
      if method_name == "initialize":
        slow_init_started.set()
        slow_init_release.wait(timeout=5.0)
      return datatypes.Response()

    h_slow.submit.side_effect = _slow_submit
    registry.register_handle("w-slow", [datatypes.Role.ROLLOUT], h_slow)
    self.assertTrue(slow_init_started.wait(timeout=5.0))

    # Register w-fast while w-slow is blocked in initialize.
    registry.register_handle("w-fast", [datatypes.Role.ROLLOUT], h_fast)
    registry.wait_for_workers(
        {datatypes.Role.ROLLOUT: 1},
        statuses=(worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,),
        timeout=5.0,
    )
    self.assertEqual(
        registry.status("w-fast"),
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    self.assertEqual(
        registry.status("w-slow"),
        worker_registry.AdmissionStatus.REGISTERED,
    )

    slow_init_release.set()
    registry.wait_for_workers(
        {datatypes.Role.ROLLOUT: 2},
        statuses=(worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,),
        timeout=5.0,
    )
    self.assertEqual(
        registry.status("w-slow"),
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    driver.shutdown()

  def test_shutdown_closes_blocked_and_queued_late_handles_with_max_workers_one(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    h_active = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_active.submit.return_value = datatypes.Response()
    registry.register_handle("r-active", [datatypes.Role.ROLLOUT], h_active)
    worker_registry_testing.set_status(
        registry, "r-active", worker_registry.AdmissionStatus.ACTIVE
    )

    driver = lifecycle.LifecycleDriver(registry, max_workers=1)
    driver.enable_late_registration()
    self.addCleanup(registry.close)
    submit_spy = self.enter_context(
        mock.patch.object(
            driver._late_executor, "submit", wraps=driver._late_executor.submit
        )
    )

    init_started = threading.Event()
    init_closed = threading.Event()
    h_blocked = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_blocked.sync_close.side_effect = init_closed.set

    def _blocking_init(method_name, *args, **kwargs):
      del method_name, args, kwargs
      init_started.set()
      init_closed.wait(timeout=5.0)
      raise RuntimeError("channel closed during initialize")

    h_blocked.submit.side_effect = _blocking_init
    h_queued_1 = mock.MagicMock(spec=remote_execution.ActorHandle)
    h_queued_2 = mock.MagicMock(spec=remote_execution.ActorHandle)

    registry.register_handle("r-init-0", [datatypes.Role.ROLLOUT], h_blocked)
    self.assertTrue(init_started.wait(timeout=5.0))

    # Queue 2 additional late rollout workers behind the blocked worker.
    registry.register_handle("r-queued-1", [datatypes.Role.ROLLOUT], h_queued_1)
    registry.register_handle("r-queued-2", [datatypes.Role.ROLLOUT], h_queued_2)
    deadline = time.monotonic() + 5.0
    while submit_spy.call_count < 3 and time.monotonic() < deadline:
      time.sleep(0.01)
    self.assertEqual(submit_spy.call_count, 3)

    driver.shutdown()

    self.assertNotIn("r-init-0", registry)
    self.assertNotIn("r-queued-1", registry)
    self.assertNotIn("r-queued-2", registry)
    h_blocked.sync_close.assert_called_once()
    h_queued_1.sync_close.assert_called_once()
    h_queued_2.sync_close.assert_called_once()
    h_queued_1.submit.assert_not_called()
    h_queued_2.submit.assert_not_called()
    self.assertIn("r-active", registry)
    h_active.submit.assert_called_once_with("stop")
    self.assertEqual(driver.bring_up_failures_total, 0)

  def test_bring_up_raises_when_worker_is_displaced_during_compile(self):
    registry = worker_registry.WorkerRegistry()
    old_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    new_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], old_handle)

    def _submit(method_name, *args, **kwargs):
      del args, kwargs
      if method_name == "compile":
        registry.register_handle(
            "r0", [datatypes.Role.ROLLOUT], new_handle, override=True
        )
      return datatypes.Response()

    old_handle.submit.side_effect = _submit

    with self.assertRaisesRegex(RuntimeError, "re-registered"):
      lifecycle.LifecycleDriver(registry).bring_up(_DUMMY_DATA)

    self.assertEqual(
        [c.args[0] for c in old_handle.submit.call_args_list],
        ["initialize", "compile", "start"],
    )
    new_handle.submit.assert_not_called()
    self.assertIs(registry.handle("r0"), new_handle)
    self.assertEqual(
        registry.status("r0"), worker_registry.AdmissionStatus.REGISTERED
    )

  def test_enable_late_registration_is_noop_when_closed_and_idempotent(self):
    registry = worker_registry.WorkerRegistry()
    driver = lifecycle.LifecycleDriver(registry)
    self.addCleanup(driver.shutdown)
    driver.enable_late_registration()
    reconciler = driver._reconciler_thread
    self.assertIsNotNone(reconciler)
    driver.enable_late_registration()
    self.assertIs(driver._reconciler_thread, reconciler)

    closed_registry = worker_registry.WorkerRegistry()
    closed_registry.close_registration()
    closed_driver = lifecycle.LifecycleDriver(closed_registry)
    closed_driver.enable_late_registration()
    self.assertIsNone(closed_driver._reconciler_thread)
    self.assertIsNone(closed_driver._late_executor)

  def test_bring_up_propagates_routed_experts_staging_metadata_into_resources(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    remote_handle = mock.MagicMock(spec=remote_execution.ActorHandle)

    def _submit(method_name, *args, **kwargs):
      del args, kwargs
      if method_name == "initialize":
        return datatypes.Response(
            metadata={
                "routed_experts_shape": (61, 8),
                "staging_max_bytes": 16 * 1024 * 1024,
            }
        )
      return datatypes.Response()

    remote_handle.submit.side_effect = _submit
    registry.register_handle("r-moe", [datatypes.Role.ROLLOUT], remote_handle)
    lifecycle.LifecycleDriver(registry).bring_up(_DUMMY_DATA)

    info = registry.info("r-moe")
    self.assertEqual(info.resources["routed_experts_shape"], (61, 8))
    self.assertEqual(info.resources["staging_max_bytes"], 16 * 1024 * 1024)

  def test_bring_up_runs_pre_compile_fn_after_verify_and_overrides_dummy_data(
      self,
  ):
    for actor_dummy in ("actor-dummy", None):
      with self.subTest(actor_dummy=actor_dummy):
        registry = worker_registry.WorkerRegistry()
        events: list[str] = []

        def _make_handle(wid: str) -> mock.MagicMock:
          handle = mock.MagicMock(spec=remote_execution.ActorHandle)

          def _submit(method_name, *args, **kwargs):
            del args, kwargs
            events.append(f"{wid}:{method_name}")
            return datatypes.Response()

          handle.submit.side_effect = _submit
          return handle

        actor_handle = _make_handle("actor-0")
        rollout_handle = _make_handle("rollout-0")
        registry.register_handle("actor-0", [datatypes.Role.ACTOR], actor_handle)
        registry.register_handle(
            "rollout-0", [datatypes.Role.ROLLOUT], rollout_handle
        )

        def _verify(infos):
          del infos
          events.append("verify")

        def _pre_compile(targets):
          events.append("pre_compile")
          return {
              info.worker_id: actor_dummy
              for info, _ in targets
              if datatypes.Role.ACTOR.value in info.roles
          }

        lifecycle.LifecycleDriver(registry, verify_fn=_verify).bring_up(
            "default-dummy", pre_compile_fn=_pre_compile
        )

        verify_idx = events.index("verify")
        pre_compile_idx = events.index("pre_compile")
        init_indices = [
            i for i, e in enumerate(events) if e.endswith(":initialize")
        ]
        compile_indices = [
            i for i, e in enumerate(events) if e.endswith(":compile")
        ]
        start_indices = [
            i for i, e in enumerate(events) if e.endswith(":start")
        ]
        self.assertLess(max(init_indices), verify_idx)
        self.assertLess(verify_idx, pre_compile_idx)
        self.assertLess(pre_compile_idx, min(compile_indices))
        self.assertLess(max(compile_indices), min(start_indices))
        actor_handle.submit.assert_any_call("compile", actor_dummy)
        rollout_handle.submit.assert_any_call("compile", "default-dummy")

    registry = worker_registry.WorkerRegistry()
    r_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    r_handle.submit.return_value = datatypes.Response()
    registry.register_handle("r0", [datatypes.Role.ROLLOUT], r_handle)
    lifecycle.LifecycleDriver(registry).bring_up(
        "default-dummy", pre_compile_fn=lambda targets: None
    )
    r_handle.submit.assert_any_call("compile", "default-dummy")

  def test_bring_up_skips_pre_compile_fn_when_verify_fn_raises(self):
    registry = worker_registry.WorkerRegistry()
    actor_handle = mock.MagicMock(spec=remote_execution.ActorHandle)
    actor_handle.submit.return_value = datatypes.Response()
    registry.register_handle("actor-0", [datatypes.Role.ACTOR], actor_handle)
    pre_compile_fn = mock.MagicMock()

    def _failing_verify(infos):
      del infos
      raise ValueError("verify failed")

    with self.assertRaisesRegex(ValueError, "verify failed"):
      lifecycle.LifecycleDriver(
          registry, verify_fn=_failing_verify
      ).bring_up("default-dummy", pre_compile_fn=pre_compile_fn)

    pre_compile_fn.assert_not_called()
    self.assertEqual(
        [c.args[0] for c in actor_handle.submit.call_args_list],
        ["initialize"],
    )

  def test_default_max_workers_fans_out_above_32_in_single_wave(self):
    fleet_size = 40
    start_barrier = threading.Barrier(fleet_size, timeout=5.0)
    stop_barrier = threading.Barrier(fleet_size, timeout=5.0)

    class _BarrierWorker(mock_worker.MockWorker):

      def start(self) -> datatypes.Response:
        start_barrier.wait()
        return super().start()

      def stop(self) -> datatypes.Response:
        stop_barrier.wait()
        return super().stop()

    registry = worker_registry.WorkerRegistry()
    for i in range(fleet_size):
      registry.register(_BarrierWorker(f"r{i}", roles={"rollout"}))

    driver = lifecycle.LifecycleDriver(registry)
    driver.bring_up(_DUMMY_DATA)
    self.assertLen(
        registry.targets(statuses=(worker_registry.AdmissionStatus.ACTIVE,)),
        fleet_size,
    )
    driver.shutdown()

  def test_invalid_max_workers_raises(self):
    registry = worker_registry.WorkerRegistry()
    for bad_value in (0, -1):
      with self.assertRaisesRegex(ValueError, "max_workers must be >= 1"):
        lifecycle.LifecycleDriver(registry, max_workers=bad_value)
    for bad_type in (True, "4", 1.5):
      with self.assertRaisesRegex(TypeError, "max_workers must be an int"):
        lifecycle.LifecycleDriver(
            registry, max_workers=bad_type  # pytype: disable=wrong-arg-types
        )

  def test_warns_when_fleet_exceeds_max_workers(self):
    registry = worker_registry.WorkerRegistry()
    for i in range(3):
      registry.register(mock_worker.MockWorker(f"r{i}", roles={"rollout"}))
    driver = lifecycle.LifecycleDriver(registry, max_workers=2)

    with self.assertLogs(level="WARNING") as bring_up_logs:
      driver.bring_up(_DUMMY_DATA)
    self.assertIn(
        "bring-up: 3 workers exceed max_workers=2", bring_up_logs.output[0]
    )
    self.assertIn("in 2 waves", bring_up_logs.output[0])

    with self.assertLogs(level="WARNING") as shutdown_logs:
      driver.shutdown()
    self.assertIn(
        "shutdown: 3 workers exceed max_workers=2", shutdown_logs.output[0]
    )
    self.assertIn("in 2 waves", shutdown_logs.output[0])

  def test_does_not_warn_when_fleet_fits_max_workers(self):
    registry = worker_registry.WorkerRegistry()
    for i in range(2):
      registry.register(mock_worker.MockWorker(f"r{i}", roles={"rollout"}))
    driver = lifecycle.LifecycleDriver(registry, max_workers=2)

    with self.assertNoLogs(level="WARNING"):
      driver.bring_up(_DUMMY_DATA)
      driver.shutdown()

  def test_shutdown_ignores_unreachable_draining_worker(self):
    registry = worker_registry.WorkerRegistry()
    survivor = mock_worker.MockWorker("t0", roles={"trainer"})
    registry.register(survivor)
    driver = lifecycle.LifecycleDriver(registry)
    driver.bring_up(_DUMMY_DATA)

    # 1. Transport error on an exited DRAINING worker is ignored cleanly.
    draining_h = mock.MagicMock(spec=remote_execution.ActorHandle)
    draining_h.is_closed = False
    draining_h.submit.side_effect = ConnectionError("pod exited")
    registry.register_handle(
        "r-drain",
        [datatypes.Role.ROLLOUT],
        draining_h,
        instance_id="inst-drain",
    )
    registry.set_status(
        "r-drain",
        worker_registry.AdmissionStatus.ACTIVE,
        expected_handle=draining_h,
        expected_status=worker_registry.AdmissionStatus.REGISTERED,
    )
    self.assertTrue(registry.mark_draining("r-drain", "inst-drain"))
    driver.shutdown()
    self.assertEqual(survivor.state, datatypes.WorkerState.STOPPED)

    # 2. Concurrent ACTIVE -> DRAINING or unregister during `stop` (including
    # concurrent.futures.CancelledError on a closed handle) is treated as
    # stopped cleanly without raising LifecycleError.
    for case in ("concurrent_drain", "concurrent_unregister"):
      with self.subTest(case=case):
        reg = worker_registry.WorkerRegistry()
        h = mock.MagicMock(spec=remote_execution.ActorHandle)
        h.is_closed = False

        def _sync_close(handle=h):
          handle.is_closed = True

        h.sync_close.side_effect = _sync_close
        reg.register_handle(
            "r0", [datatypes.Role.ROLLOUT], h, instance_id="inst-0"
        )
        reg.set_status(
            "r0",
            worker_registry.AdmissionStatus.ACTIVE,
            expected_handle=h,
            expected_status=worker_registry.AdmissionStatus.REGISTERED,
        )

        def _stop_side_effect(*_args, _case=case, _reg=reg, **_kwargs):
          if _case == "concurrent_drain":
            self.assertTrue(_reg.mark_draining("r0", "inst-0"))
            raise ConnectionError("pod exited mid-stop")
          _reg.unregister("r0")
          raise concurrent.futures.CancelledError()

        h.submit.side_effect = _stop_side_effect
        with self.assertLogs(level="INFO") as logs:
          lifecycle.LifecycleDriver(reg).shutdown()
        h.submit.assert_called_once_with("stop")
        self.assertTrue(
            any("already unreachable during shutdown" in m for m in logs.output)
        )

    # 3. Non-transport error on DRAINING, or transport error on ACTIVE, still
    # raises LifecycleError("shutdown").
    for label, mark_draining, stop_err in (
        ("draining_app_error", True, RuntimeError("stop bug")),
        ("active_transport_error", False, ConnectionError("crash")),
    ):
      with self.subTest(case=label):
        reg = worker_registry.WorkerRegistry()
        h = mock.MagicMock(spec=remote_execution.ActorHandle)
        h.is_closed = False
        h.submit.side_effect = stop_err
        reg.register_handle(
            "r0",
            [datatypes.Role.ROLLOUT],
            h,
            instance_id="inst-0",
        )
        reg.set_status(
            "r0",
            worker_registry.AdmissionStatus.ACTIVE,
            expected_handle=h,
            expected_status=worker_registry.AdmissionStatus.REGISTERED,
        )
        if mark_draining:
          self.assertTrue(reg.mark_draining("r0", "inst-0"))
        with self.assertRaises(lifecycle.LifecycleError) as ctx:
          lifecycle.LifecycleDriver(reg).shutdown()
        self.assertEqual([wid for wid, _ in ctx.exception.failures], ["r0"])


if __name__ == "__main__":
  absltest.main()
