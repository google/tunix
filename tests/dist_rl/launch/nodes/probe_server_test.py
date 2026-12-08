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

"""Unit tests for the launch-layer HTTP readiness/liveness probe server."""

import concurrent.futures
from http import client as http_client
import socket
import threading
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.launch.nodes import probe_server
from tunix.dist_rl.orchestrator import worker_registry
from tunix.dist_rl.testing import worker_registry_testing
from tunix.dist_rl.worker import remote_execution


def _http_request(
    port: int, path: str, *, method: str = "GET", host: str = "127.0.0.1"
) -> tuple[int, str]:
  """Issues a raw HTTP request to <host>:<port> and returns (status, body)."""
  conn = http_client.HTTPConnection(host, port, timeout=5.0)
  try:
    conn.request(method, path)
    resp = conn.getresponse()
    body = resp.read().decode("utf-8")
    return resp.status, body
  finally:
    conn.close()


class ProbeServerTest(parameterized.TestCase):

  def _make_handle(self) -> mock.MagicMock:
    return mock.MagicMock(spec=remote_execution.ActorHandle)

  def test_readyz_reflects_active_status_across_all_roles(self):
    registry = worker_registry.WorkerRegistry()
    rollout_handle = self._make_handle()
    actor_handle = self._make_handle()
    ref_handle = self._make_handle()
    fused_handle = self._make_handle()

    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      # Unknown worker -> 503.
      self.assertEqual(_http_request(server.port, "/readyz/rollout-0")[0], 503)

      # REGISTERED rollout -> 503.
      registry.register_handle(
          "rollout-0", [datatypes.Role.ROLLOUT], rollout_handle
      )
      self.assertEqual(_http_request(server.port, "/readyz/rollout-0")[0], 503)

      # PENDING_WEIGHT_SYNC rollout -> 503.
      worker_registry_testing.set_status(
          registry,
          "rollout-0",
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
      self.assertEqual(_http_request(server.port, "/readyz/rollout-0")[0], 503)

      # ACTIVE rollout -> 200.
      worker_registry_testing.set_status(
          registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
      )
      status, body = _http_request(server.port, "/readyz/rollout-0")
      self.assertEqual(status, 200)
      self.assertEqual(body, "ok\n")

      # ACTIVE non-rollout roles (ACTOR, REFERENCE, fused) -> 200.
      registry.register_handle("actor-0", [datatypes.Role.ACTOR], actor_handle)
      self.assertEqual(_http_request(server.port, "/readyz/actor-0")[0], 503)
      worker_registry_testing.set_status(
          registry, "actor-0", worker_registry.AdmissionStatus.ACTIVE
      )
      self.assertEqual(_http_request(server.port, "/readyz/actor-0")[0], 200)

      registry.register_handle("ref-0", [datatypes.Role.REFERENCE], ref_handle)
      worker_registry_testing.set_status(
          registry, "ref-0", worker_registry.AdmissionStatus.ACTIVE
      )
      self.assertEqual(_http_request(server.port, "/readyz/ref-0")[0], 200)

      registry.register_handle(
          "fused-0",
          [datatypes.Role.ACTOR, datatypes.Role.ROLLOUT],
          fused_handle,
      )
      worker_registry_testing.set_status(
          registry, "fused-0", worker_registry.AdmissionStatus.ACTIVE
      )
      self.assertEqual(_http_request(server.port, "/readyz/fused-0")[0], 200)

      # Evicted worker -> 503.
      registry.unregister("rollout-0")
      self.assertEqual(_http_request(server.port, "/readyz/rollout-0")[0], 503)

      # Probes are strictly read-only and never issue worker RPCs.
      rollout_handle.submit.assert_not_called()
      actor_handle.submit.assert_not_called()
      ref_handle.submit.assert_not_called()
      fused_handle.submit.assert_not_called()

  def test_livez_tracks_eviction_and_clears_on_reregistration(self):
    registry = worker_registry.WorkerRegistry()
    h1 = self._make_handle()
    h2 = self._make_handle()
    h3 = self._make_handle()

    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      # Never-seen worker -> 200 (safe during startup before registration).
      status, body = _http_request(server.port, "/livez/rollout-0")
      self.assertEqual(status, 200)
      self.assertEqual(body, "ok\n")

      # Registered (any AdmissionStatus) -> 200.
      registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h1)
      self.assertEqual(_http_request(server.port, "/livez/rollout-0")[0], 200)

      worker_registry_testing.set_status(
          registry,
          "rollout-0",
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
      self.assertEqual(_http_request(server.port, "/livez/rollout-0")[0], 200)

      worker_registry_testing.set_status(
          registry, "rollout-0", worker_registry.AdmissionStatus.ACTIVE
      )
      self.assertEqual(_http_request(server.port, "/livez/rollout-0")[0], 200)

      # Evicted via unregister_handle -> 503.
      self.assertEqual(registry.unregister_handle(h1), "rollout-0")
      status, body = _http_request(server.port, "/livez/rollout-0")
      self.assertEqual(status, 503)
      self.assertEqual(body, "evicted\n")

      # Re-registration clears evicted marker immediately (even in REGISTERED).
      registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h2)
      self.assertEqual(_http_request(server.port, "/livez/rollout-0")[0], 200)
      self.assertEqual(_http_request(server.port, "/readyz/rollout-0")[0], 503)

      # Evicted via unregister(worker_id) -> 503.
      registry.unregister("rollout-0")
      self.assertEqual(_http_request(server.port, "/livez/rollout-0")[0], 503)

      # Second re-registration clears it again.
      registry.register_handle("rollout-0", [datatypes.Role.ROLLOUT], h3)
      self.assertEqual(_http_request(server.port, "/livez/rollout-0")[0], 200)

  def test_url_unquoting_and_query_string_handling(self):
    registry = worker_registry.WorkerRegistry()
    registry.register_handle(
        "rollout:worker 0", [datatypes.Role.ROLLOUT], self._make_handle()
    )
    worker_registry_testing.set_status(
        registry, "rollout:worker 0", worker_registry.AdmissionStatus.ACTIVE
    )

    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      self.assertEqual(
          _http_request(server.port, "/readyz/rollout%3Aworker%200")[0], 200
      )
      self.assertEqual(
          _http_request(server.port, "/readyz/rollout%3Aworker%200?probe=1")[0],
          200,
      )
      self.assertEqual(
          _http_request(server.port, "/livez/rollout%3Aworker%200?x=y")[0], 200
      )
      # Unregistering proves `/livez` actually unquotes and strips query params.
      registry.unregister("rollout:worker 0")
      self.assertEqual(
          _http_request(server.port, "/livez/rollout%3Aworker%200?x=y")[0], 503
      )

  @parameterized.named_parameters(
      ("root", "/"),
      ("healthz", "/healthz"),
      ("bare_readyz", "/readyz"),
      ("bare_livez", "/livez"),
      ("empty_readyz", "/readyz/"),
      ("empty_livez", "/livez/"),
      ("extra_segment_readyz", "/readyz/rollout-0/extra"),
      ("extra_segment_livez", "/livez/rollout-0/extra"),
      ("unknown_route", "/metrics"),
  )
  def test_unknown_path_returns_404(self, path: str):
    registry = worker_registry.WorkerRegistry()
    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      self.assertEqual(_http_request(server.port, path)[0], 404)

  def test_unregistered_arbitrary_id_fails_open_on_livez(self):
    registry = worker_registry.WorkerRegistry()
    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      self.assertEqual(_http_request(server.port, "/livez/..%2Fweird")[0], 200)
      self.assertEqual(_http_request(server.port, "/readyz/..%2Fweird")[0], 503)

  def test_non_get_method_is_rejected(self):
    registry = worker_registry.WorkerRegistry()
    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      self.assertEqual(
          _http_request(server.port, "/readyz/rollout-0", method="POST")[0],
          501,
      )

  def test_close_is_idempotent_and_stops_listening(self):
    registry = worker_registry.WorkerRegistry()
    server = probe_server.ProbeServer(registry, host="127.0.0.1", port=0)
    self.addCleanup(server.close)
    port = server.port
    self.assertEqual(_http_request(port, "/livez/rollout-0")[0], 200)

    server.close()
    server.close()

    with self.assertRaises(OSError):
      _http_request(port, "/livez/rollout-0")

  def test_ipv6_loopback_bind_serves_probes(self):
    if not socket.has_ipv6:
      self.skipTest("IPv6 not supported in this environment.")
    # Probe raw IPv6 loopback first so ProbeServer is called unguarded below.
    try:
      with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("::1", 0))
    except OSError as exc:
      self.skipTest(f"IPv6 loopback unavailable: {exc}")

    registry = worker_registry.WorkerRegistry()
    registry.register_handle(
        "rollout-v6", [datatypes.Role.ROLLOUT], self._make_handle()
    )
    worker_registry_testing.set_status(
        registry, "rollout-v6", worker_registry.AdmissionStatus.ACTIVE
    )
    with probe_server.ProbeServer(registry, host="::1", port=0) as server:
      self.assertEqual(
          _http_request(server.port, "/readyz/rollout-v6", host="::1")[0], 200
      )

  def test_idle_client_socket_times_out_cleanly(self):
    default_timeout = probe_server._ProbeRequestHandler.timeout  # pylint: disable=protected-access
    self.assertIsNotNone(default_timeout)
    self.assertGreater(default_timeout, 0)

    registry = worker_registry.WorkerRegistry()
    with (
        mock.patch.object(
            probe_server._ProbeRequestHandler, "timeout", 0.05  # pylint: disable=protected-access
        ),
        probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server,
    ):
      with socket.create_connection(
          ("127.0.0.1", server.port), timeout=2.0
      ) as sock:
        sock.settimeout(2.0)
        self.assertEqual(sock.recv(16), b"")

  def test_handle_error_logs_disconnects_at_debug_and_unexpected_at_exception(
      self,
  ):
    registry = worker_registry.WorkerRegistry()
    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      httpd = server._httpd  # pylint: disable=protected-access
      with (
          mock.patch.object(logging, "debug", autospec=True) as mock_debug,
          mock.patch.object(
              logging, "exception", autospec=True
          ) as mock_exception,
      ):
        for exc_cls in (BrokenPipeError, ConnectionResetError):
          try:
            raise exc_cls("peer closed")
          except OSError:
            httpd.handle_error(None, ("127.0.0.1", 12345))
        self.assertEqual(mock_debug.call_count, 2)
        mock_exception.assert_not_called()

        mock_debug.reset_mock()
        try:
          raise RuntimeError("unexpected")
        except RuntimeError:
          httpd.handle_error(None, ("127.0.0.1", 12345))
        mock_debug.assert_not_called()
        mock_exception.assert_called_once()

  @parameterized.named_parameters(
      ("negative", -1, ValueError),
      ("too_large", 65536, ValueError),
      ("bool_true", True, TypeError),
      ("bool_false", False, TypeError),
      ("string", "8080", TypeError),
  )
  def test_invalid_port_raises(self, bad_port, expected_exc):
    registry = worker_registry.WorkerRegistry()
    with self.assertRaises(expected_exc):
      probe_server.ProbeServer(registry, host="127.0.0.1", port=bad_port)

  def test_concurrent_probes_and_registry_mutations_are_thread_safe(self):
    registry = worker_registry.WorkerRegistry()
    barrier = threading.Barrier(5, timeout=10.0)
    stop = threading.Event()
    errors: list[BaseException] = []

    def _mutator():
      try:
        barrier.wait()
        i = 0
        while not stop.is_set():
          wid = f"rollout-{i % 4}"
          h = self._make_handle()
          registry.register_handle(
              wid, [datatypes.Role.ROLLOUT], h, override=True
          )
          worker_registry_testing.set_status(
              registry, wid, worker_registry.AdmissionStatus.ACTIVE
          )
          registry.unregister_handle(h)
          i += 1
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    def _prober(port: int, idx: int) -> int:
      barrier.wait()
      wid = f"rollout-{idx % 4}"
      count = 0
      for _ in range(10):
        for prefix in ("/readyz/", "/livez/"):
          status, _ = _http_request(port, f"{prefix}{wid}")
          if status not in (200, 503):
            raise AssertionError(
                f"Unexpected status {status} for {prefix}{wid}"
            )
          count += 1
      return count

    with probe_server.ProbeServer(registry, host="127.0.0.1", port=0) as server:
      mutator_thread = threading.Thread(target=_mutator)
      mutator_thread.start()
      try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
          futures = [pool.submit(_prober, server.port, idx) for idx in range(4)]
          total_probes = sum(fut.result(timeout=10.0) for fut in futures)
      finally:
        stop.set()
        mutator_thread.join(timeout=10.0)

    self.assertFalse(mutator_thread.is_alive())
    self.assertEqual(total_probes, 80)
    self.assertEmpty(errors)


if __name__ == "__main__":
  absltest.main()
