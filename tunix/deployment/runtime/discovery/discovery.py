# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""gRPC-based peer discovery server and client helper functions."""

import argparse
from concurrent import futures
import dataclasses
import logging
import time
from typing import Any, Callable, Final, Self
import uuid

import grpc
from tunix.deployment.runtime import context as context_lib
from tunix.deployment.runtime.discovery import discovery_service_pb2 as pb2
from tunix.deployment.runtime.discovery import discovery_service_pb2_grpc as pb2_grpc

_REGISTER_RPC_TIMEOUT_S: Final[float] = 10.0
_PROBE_RPC_TIMEOUT_S: Final[float] = 5.0
_RETRYABLE_REGISTER_CODES: Final[frozenset[grpc.StatusCode]] = frozenset({
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
})
_TRANSIENT_PROBE_CODES: Final[frozenset[grpc.StatusCode]] = frozenset({
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.UNIMPLEMENTED,
})


@dataclasses.dataclass(frozen=True)
class DiscoverySession:
  """Endpoint address and incarnation identifier of a discovery server."""

  address: str
  session_id: str


@dataclasses.dataclass(frozen=True)
class SessionState:
  """Session and worker-eviction state returned by a `GetSession` probe."""

  session_id: str
  worker_evicted: bool = False


class RegistrationUnavailableError(RuntimeError):
  """The discovery server cannot accept a registration right now.

  A registration callback raises it when the failure is transient, e.g. while
  the server is shutting down and a restarted server will take its place. The
  server returns `UNAVAILABLE` for it, so `register` retries instead of
  failing the worker for good.
  """


class DiscoveryServer:
  """Lightweight gRPC server for registering distributed worker nodes."""

  def __init__(self) -> None:
    """Initializes an unstarted discovery server instance."""
    self._server: grpc.Server | None = None
    self._session_id: str = ""

  @property
  def session_id(self) -> str:
    """Unique incarnation id for the running server, or "" when stopped."""
    return self._session_id

  def is_started(self) -> bool:
    """Returns True if the discovery server is running."""
    return self._server is not None

  def start(
      self,
      port: int,
      callback: Callable[[str, int, bytes], None],
      *,
      is_worker_evicted: Callable[[str], bool] | None = None,
  ) -> None:
    """Starts the discovery gRPC server on the given port.

    Args:
      port: Network port on which the gRPC discovery server listens.
      callback: Function invoked when a peer node registers via RPC.
      is_worker_evicted: Optional read-only predicate `instance_id -> bool`
        returning True only when that worker incarnation has been explicitly
        evicted or unregistered.

    Raises:
      ValueError: If `port` is zero or invalid.
      RuntimeError: If the server has already been started.
    """
    if not port:
      raise ValueError("port must be non-zero. did you set --discovery_port ?")
    if self._server is not None:
      raise RuntimeError("server already started")

    session_id = uuid.uuid4().hex
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))

    # define and register handler
    class _handler(pb2_grpc.DiscoveryServiceServicer):
      """gRPC servicer for a single DiscoveryServer incarnation."""

      def Register(
          self, request: pb2.RegisterRequest, context: grpc.ServicerContext
      ):
        try:
          callback(request.hostname, request.port, request.metadata)
        except RegistrationUnavailableError as e:
          context.abort(grpc.StatusCode.UNAVAILABLE, str(e))
        return pb2.RegisterResponse(session_id=session_id)

      def GetSession(
          self, request: pb2.GetSessionRequest, context: grpc.ServicerContext
      ):
        del context
        worker_evicted = (
            is_worker_evicted(request.instance_id)
            if is_worker_evicted is not None and request.instance_id
            else False
        )
        return pb2.GetSessionResponse(
            session_id=session_id,
            worker_evicted=worker_evicted,
        )

    pb2_grpc.add_DiscoveryServiceServicer_to_server(_handler(), server)

    # start server
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    self._server = server
    self._session_id = session_id

  def stop(self, timeout: float | None = None) -> None:
    """Stops the discovery gRPC server and waits for termination.

    Args:
      timeout: Grace period in seconds to wait for active RPCs to terminate.
    """
    if self._server:
      self._server.stop(timeout)
      self._server.wait_for_termination(timeout)
      self._server = None
      self._session_id = ""


def register(
    server_address: str,
    hostname: str,
    port: int,
    metadata: bytes,
    address_resolver: Callable[[], str] | None = None,
    *,
    rpc_timeout_s: float = _REGISTER_RPC_TIMEOUT_S,
) -> DiscoverySession:
  """Registers a node with the remote discovery server using exponential backoff.

  Retries while the server returns `UNAVAILABLE` or `DEADLINE_EXCEEDED`: it is
  not up yet, it moved, or it cannot accept registrations right now
  (`RegistrationUnavailableError`).

  Args:
    server_address: Host and port of the target discovery server (e.g.
      'host:port').
    hostname: Hostname or address of the registering node.
    port: Port of the registering node.
    metadata: Custom serialized metadata bytes to pass to the server.
    address_resolver: Returns the server's current address, for servers that can
      move (e.g. a restarted server behind a service name that resolves to its
      current host). Called before each retry; when its address differs from the
      current one, the next attempt goes to the new address, starting over from
      the initial backoff. If it raises, the current address is kept.
    rpc_timeout_s: Per-attempt gRPC deadline in seconds.

  Returns:
    The `DiscoverySession` identifying the server incarnation that accepted the
    registration.

  Raises:
    ValueError: If `server_address` is empty.
    RuntimeError: If registration fails with a non-retryable gRPC error.
  """
  if not server_address:
    raise ValueError(
        "server_address must be non-empty. did you set --discovery_addrs ?"
    )

  request = pb2.RegisterRequest(hostname=hostname, port=port, metadata=metadata)
  channel = grpc.insecure_channel(server_address)
  stub = pb2_grpc.DiscoveryServiceStub(channel)
  try:
    delay = 1
    count = 0
    while True:
      try:
        response = stub.Register(request, timeout=rpc_timeout_s)
        return DiscoverySession(
            address=server_address, session_id=response.session_id
        )
      except grpc.RpcError as e:
        if e.code() not in _RETRYABLE_REGISTER_CODES:  # pyrefly: ignore[missing-attribute]
          raise RuntimeError(
              f"discovery register failed: {e.code()} - {e.details()}"  # pyrefly: ignore[missing-attribute]
          ) from e
      time.sleep(delay)
      count += 1
      if count >= 60:
        delay = min(delay * 2, 300)
        count = 0
      if address_resolver is None:
        continue
      try:
        new_address = address_resolver()
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Could not re-resolve the discovery server address; retrying %s:"
            " %s",
            server_address,
            e,
        )
        continue
      if new_address and new_address != server_address:
        logging.info(
            "Discovery server moved from %s to %s; registering there.",
            server_address,
            new_address,
        )
        channel.close()
        server_address = new_address
        channel = grpc.insecure_channel(server_address)
        stub = pb2_grpc.DiscoveryServiceStub(channel)
        # The new server may still be starting; don't make it wait out the
        # backoff accumulated against the old one.
        delay = 1
        count = 0
  finally:
    channel.close()


def get_session(
    server_address: str,
    *,
    instance_id: str = "",
    rpc_timeout_s: float = _PROBE_RPC_TIMEOUT_S,
) -> SessionState | None:
  """Returns live discovery session and eviction state, or None if unavailable.

  Opens a fresh channel per call so DNS-backed addresses re-resolve after a
  server restart.

  Args:
    server_address: Target `host:port` of the discovery server.
    instance_id: Optional per-process worker incarnation identifier to check for
      explicit eviction.
    rpc_timeout_s: Per-probe gRPC deadline in seconds.

  Returns:
    A `SessionState` when the server returns a non-empty `session_id`, or `None`
    on transient gRPC errors, an older server without `GetSession`, or an empty
    session id.
  """
  if not server_address:
    return None
  with grpc.insecure_channel(server_address) as channel:
    stub = pb2_grpc.DiscoveryServiceStub(channel)
    try:
      response = stub.GetSession(
          pb2.GetSessionRequest(instance_id=instance_id),
          timeout=rpc_timeout_s,
      )
    except grpc.RpcError as e:
      code = e.code()  # pyrefly: ignore[missing-attribute]
      if code in _TRANSIENT_PROBE_CODES:
        logging.debug(
            "Discovery session probe to %s returned %s.", server_address, code
        )
      else:
        logging.warning(
            "Discovery session probe to %s failed with %s: %s",
            server_address,
            code,
            e.details(),  # pyrefly: ignore[missing-attribute]
        )
      return None
  if not response.session_id:
    return None
  return SessionState(
      session_id=response.session_id,
      worker_evicted=response.worker_evicted,
  )


class GrpcDiscoveryContext(context_lib.DiscoveryContext):
  """Shared gRPC discovery-server hosting and session tracking for platforms."""

  def __init__(self, args: argparse.Namespace) -> None:
    """Initializes the discovery context with parsed CLI arguments."""
    self._args = args
    self._server = DiscoveryServer()
    self._session: DiscoverySession | None = None
    self._address_resolver: Callable[[], str] | None = None

  def __enter__(self) -> Self:
    """Enters the discovery context manager scope."""
    return self

  def __exit__(
      self,
      exc_type: Any | None,
      exc: Any | None,
      tb: Any | None,
  ) -> None:
    """Stops the discovery server if started."""
    if self._server.is_started():
      self._server.stop()
      logging.info("discovery server stopped")

  def on_register(
      self,
      callback: Callable[[str, int, bytes], None],
      *,
      is_worker_evicted: Callable[[str], bool] | None = None,
  ) -> None:
    """Starts the discovery server on the configured port."""
    self._server.start(
        self._args.discovery_port,
        callback,
        is_worker_evicted=is_worker_evicted,
    )
    logging.info(
        "discovery server started on port %s", self._args.discovery_port
    )

  def _register_with_server(
      self,
      server_address: str,
      hostname: str,
      metadata: bytes,
      *,
      address_resolver: Callable[[], str] | None = None,
  ) -> None:
    """Registers with `server_address` and records the accepted session."""
    self._address_resolver = address_resolver
    logging.info("register to discovery server at %s", server_address)
    self._session = register(
        server_address,
        hostname,
        self._args.discovery_port,
        metadata,
        address_resolver=address_resolver,
    )
    logging.info("registered to discovery server at %s", self._session.address)

  def probe_session(
      self, *, instance_id: str = ""
  ) -> context_lib.SessionProbeStatus:
    """Probes the discovery server for a session change or worker eviction."""
    if self._session is None or not self._session.session_id:
      return context_lib.SessionProbeStatus.OK
    target_address = self._session.address
    if self._address_resolver is not None:
      try:
        resolved = self._address_resolver()
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.debug(
            "Transient discovery address resolution error while probing %s: %s",
            target_address,
            e,
        )
        return context_lib.SessionProbeStatus.OK
      if not resolved:
        return context_lib.SessionProbeStatus.OK
      target_address = resolved
    state = get_session(target_address, instance_id=instance_id)
    if state is None:
      return context_lib.SessionProbeStatus.OK
    if state.session_id != self._session.session_id:
      return context_lib.SessionProbeStatus.SESSION_CHANGED
    if state.worker_evicted:
      return context_lib.SessionProbeStatus.WORKER_EVICTED
    return context_lib.SessionProbeStatus.OK
