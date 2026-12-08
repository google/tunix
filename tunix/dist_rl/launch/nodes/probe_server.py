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

"""Read-only HTTP readiness and liveness probe server for Kubernetes workers.

Serves O(1) in-memory lookups against `WorkerRegistry` using only the Python
standard library (zero external HTTP or JAX dependencies). Probes never invoke
`HealthMonitor.poll()` or issue worker RPCs.

Endpoints (role-agnostic; works for Rollout, Trainer/Actor, Inference, etc.):
  * `GET /readyz/<worker_id>`: 200 iff `worker_id` is currently registered with
    `AdmissionStatus.ACTIVE`; 503 otherwise.
  * `GET /livez/<worker_id>`: 503 if `worker_id` was evicted/unregistered and
    has not re-registered; 200 otherwise.

Kubernetes Pod Probe Contract:
  Worker Pod `livenessProbe` manifests querying `/livez/<worker_id>` MUST:
  1. Pair with `initialDelaySeconds` or a `startupProbe` covering model load,
     registration, and initial bring-up.
  2. Treat ONLY HTTP 503 as unhealthy, and fail-open (exit 0) on every other
     outcome (HTTP 200, any non-503 status, connection refused, or timeout), so
     an Orchestrator restart never triggers a cluster-wide Pod restart storm.
"""

import http
from http import server as http_server
import socket
import sys
import threading
from typing import Any
from urllib import parse as urllib_parse

from absl import logging
from tunix.dist_rl.orchestrator import worker_registry

_REQUEST_TIMEOUT_S = 5.0


def _parse_probe_path(raw_path: str) -> tuple[str, str] | None:
  """Parses `/readyz/<worker_id>` or `/livez/<worker_id>`, or returns None."""
  path = urllib_parse.urlsplit(raw_path).path
  endpoint, _, raw_id = path.removeprefix("/").partition("/")
  if endpoint not in ("readyz", "livez") or not raw_id or "/" in raw_id:
    return None
  return endpoint, urllib_parse.unquote(raw_id)


def _resolve_address_family(host: str, port: int) -> socket.AddressFamily:
  """Resolves `AF_INET` or `AF_INET6` for `host`."""
  if not host:
    return socket.AF_INET
  infos = socket.getaddrinfo(
      host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
  )
  return socket.AddressFamily(infos[0][0])


class _ProbeHTTPServer(http_server.ThreadingHTTPServer):
  """ThreadingHTTPServer bound to a `WorkerRegistry` for read-only probes."""

  request_queue_size = 128

  def __init__(
      self,
      server_address: tuple[str, int],
      registry: worker_registry.WorkerRegistry,
  ):
    self.registry = registry
    self.address_family = _resolve_address_family(*server_address)
    super().__init__(server_address, _ProbeRequestHandler)

  def server_bind(self) -> None:
    if self.address_family == socket.AF_INET6 and self.server_address[0] in (
        "",
        "::",
    ):
      try:
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
      except OSError:
        pass
    super().server_bind()

  def handle_error(self, request: Any, client_address: tuple[Any, ...]) -> None:
    del request
    exc = sys.exc_info()[1]
    if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
      logging.debug(
          "ProbeServer client %s disconnected: %s", client_address, exc
      )
      return
    logging.exception(
        "ProbeServer error handling request from %s.", client_address
    )


class _ProbeRequestHandler(http_server.BaseHTTPRequestHandler):
  """Read-only HTTP handler serving `/readyz/<worker_id>` and `/livez/<worker_id>`."""

  server: _ProbeHTTPServer
  timeout = _REQUEST_TIMEOUT_S

  def do_GET(self) -> None:  # pylint: disable=invalid-name
    """Handles read-only GET requests for `/readyz/<id>` and `/livez/<id>`."""
    parsed = _parse_probe_path(self.path)
    if parsed is None:
      self._send(http.HTTPStatus.NOT_FOUND, b"not found\n")
      return
    endpoint, worker_id = parsed
    if endpoint == "readyz":
      ready = self.server.registry.is_active(worker_id)
      self._send(
          http.HTTPStatus.OK if ready else http.HTTPStatus.SERVICE_UNAVAILABLE,
          b"ok\n" if ready else b"not ready\n",
      )
      return
    evicted = self.server.registry.is_evicted(worker_id)
    self._send(
        http.HTTPStatus.SERVICE_UNAVAILABLE if evicted else http.HTTPStatus.OK,
        b"evicted\n" if evicted else b"ok\n",
    )

  def _send(self, status: http.HTTPStatus, body: bytes) -> None:
    self.send_response(status)
    self.send_header("Content-Type", "text/plain; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(body)

  def log_message(self, format: str, *args: Any) -> None:  # pylint: disable=redefined-builtin
    logging.debug("ProbeServer %s - " + format, self.address_string(), *args)


class ProbeServer:
  """Thin read-only HTTP server exposing per-worker readiness/liveness probes."""

  def __init__(
      self,
      registry: worker_registry.WorkerRegistry,
      *,
      host: str = "0.0.0.0",
      port: int = 0,
  ):
    if isinstance(port, bool) or not isinstance(port, int):
      raise TypeError(f"probe port must be an int, got {type(port).__name__}.")
    if not (0 <= port <= 65535):
      raise ValueError(f"probe port must be in [0, 65535], got {port}.")
    self._httpd = _ProbeHTTPServer((host, port), registry)
    self._close_lock = threading.Lock()
    self._closed = False
    self._thread = threading.Thread(
        target=self._httpd.serve_forever,
        name="orchestrator-probe-server",
        daemon=True,
    )
    try:
      self._thread.start()
    except BaseException:
      self._httpd.server_close()
      raise
    logging.info(
        "Orchestrator probe server listening on %s:%d.",
        self._httpd.server_address[0],
        self.port,
    )

  @property
  def port(self) -> int:
    """Returns the bound TCP port."""
    return int(self._httpd.server_address[1])

  def close(self) -> None:
    """Stops the HTTP server and closes its listening socket (idempotent)."""
    with self._close_lock:
      if self._closed:
        return
      try:
        self._httpd.shutdown()
      finally:
        self._httpd.server_close()
      self._thread.join()
      self._closed = True

  def __enter__(self) -> "ProbeServer":
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    self.close()
