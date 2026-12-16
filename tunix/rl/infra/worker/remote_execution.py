# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Universal Actor Model abstraction layer (`RemoteExecutionServer`, `ActorHandle`).

Eliminates RPC boilerplate (`rpc_generate`, `rpc_sync_weights`, etc.) across
worker types by serializing arbitrary method invocations (`submit`, `asubmit`)
over a universal execution protocol (`ExecutionRequest`).

Security Notes / Trust Boundaries:
  This module uses `cloudpickle` to serialize and deserialize dynamic execution
  requests and responses (`ExecutionRequest`, `ExecutionResponse`). Because
  `cloudpickle.loads()` executes arbitrary Python code via `__reduce__` gadgets
  during unpickling, this protocol must NEVER be exposed to unauthenticated or
  untrusted network traffic.
  For production deployment across trust boundaries (e.g. multi-tenant Borg jobs
  or external networks), ensure payloads are authenticated and encrypted via
  ALTS / mTLS channels (`secure_channel` / `secure_server_credentials`) or
  signed via shared HMAC-SHA256 signatures before unpickling.
  Where dynamic function shipping is not required, use a custom
  `pickle.Unpickler` (`find_class`) to whitelist only trusted domain data types
  (`int`, `str`, `dict`, `list`, `numpy.ndarray`, `data_types.*`).
"""

import abc
import asyncio
import concurrent.futures
import contextlib
import contextvars
import functools
import hashlib
import inspect
import math
import pickle
import signal
import threading
import time
import traceback as traceback_lib
from typing import (
    Any,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
)
import uuid
import weakref

from absl import logging
import cloudpickle
from tunix.rl.infra.worker import network

try:
  import grpc as _grpc_lib
  import grpc.aio as _grpc_aio_lib

  _GRPC_AVAILABLE = True
except ImportError:
  _grpc_lib = None
  _grpc_aio_lib = None
  _GRPC_AVAILABLE = False


RPC_TIMEOUT_S = network.RPC_TIMEOUT_S
LONG_POLL_TIMEOUT_S = network.LONG_POLL_TIMEOUT_S
is_bulk_lz4_enabled = network.is_bulk_lz4_enabled
set_bulk_lz4_enabled = network.set_bulk_lz4_enabled

_BULK_CAPABILITY_METADATA = (("x-tunix-bulk", "1"),)
_POLL_ACK_METADATA_KEY = "x-tunix-poll-ack"
_EXPECTED_INSTANCE_ID_METADATA_KEY = "x-tunix-expected-instance-id"
_INSTANCE_MISMATCH_ERROR_PREFIX = "TUNIX_INSTANCE_MISMATCH:"
# Must be >= FaultToleranceConfig's default poll_retry_budget_s (60.0s) so an
# in-place retry racing a completed response is treated as an idempotent no-op.
DEFAULT_COMPLETED_REQUEST_TTL_S: float = 60.0
OFFLOAD_TO_THREAD_ATTR = "_tunix_offload_to_thread"
_F = TypeVar("_F", bound=Callable[..., Any])
_monotonic: Callable[[], float] = time.monotonic


def offload_to_thread(fn: _F) -> _F:
  """Marks a sync worker method to run on `GrpcRemoteExecutionServer`'s executor thread."""
  if inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn):
    raise TypeError("offload_to_thread only applies to synchronous methods.")
  setattr(fn, OFFLOAD_TO_THREAD_ATTR, True)
  return fn


def should_offload_to_thread(method: Callable[..., Any]) -> bool:
  """Returns True if `method` opted in to worker-thread offloading."""
  target = method.func if isinstance(method, functools.partial) else method
  return bool(getattr(target, OFFLOAD_TO_THREAD_ATTR, False))


class TransientTransportError(ConnectionError):
  """Raised when a remote transport operation fails with a retryable status."""


class InstanceMismatchError(ConnectionError):
  """Raised when a worker's `instance_id` does not match `expected_instance_id`."""


class ClosedActorError(RuntimeError):
  """Raised when an operation is attempted on a closed ActorHandle."""


class RemoteCallError(RuntimeError):
  """Raised when a remote worker method raises an application exception."""


def _method_not_found_message(method_name: str) -> str:
  return f"Method '{method_name}' not found on bound instance."


def is_missing_method_error(exc: BaseException, method_name: str) -> bool:
  """Returns whether `exc` reports that the bound instance lacks `method_name`.

  Missing-method responses never carry a remote traceback, whereas errors
  raised inside an existing method always append `Remote traceback:`, so the
  whole message is matched exactly.

  Args:
    exc: Exception raised by `ActorHandle.submit` or `ActorHandle.asubmit`.
    method_name: Worker RPC name that was invoked.
  """
  return isinstance(exc, RemoteCallError) and str(exc) == (
      "RemoteExecutionError [AttributeError]:"
      f" {_method_not_found_message(method_name)}"
  )


def is_transport_error(
    exc: BaseException,
    *,
    handle: Optional["ActorHandle"] = None,
) -> bool:
  """Returns whether `exc` indicates a transport or closed-handle fault.

  Args:
    exc: Exception caught while invoking a remote worker RPC.
    handle: Optional `ActorHandle` used for the call. Required to classify
      `asyncio.CancelledError` (when the current task is not itself being
      cancelled) and `grpc.aio.UsageError` as closed-handle faults via
      `handle.is_closed`.

  Returns:
    `True` if `exc` represents a retryable transport error or an operation
    aborted because `handle` was closed; `False` for caller cancellation,
    application `RemoteCallError`s, and open-handle API errors.
  """
  if isinstance(exc, asyncio.CancelledError):
    cur_task = asyncio.current_task()
    if cur_task is not None and cur_task.cancelling() > 0:
      return False
    return handle is not None and handle.is_closed
  if _grpc_aio_lib is not None and isinstance(exc, _grpc_aio_lib.UsageError):
    return handle is not None and handle.is_closed
  if isinstance(
      exc,
      (
          TransientTransportError,
          ClosedActorError,
          ConnectionError,
          TimeoutError,
      ),
  ):
    return True
  return GrpcRemoteActorHandle._is_retryable_transport_error(exc, None)  # pylint: disable=protected-access


def is_timeout_error(exc: BaseException) -> bool:
  """Returns whether `exc` is a local timeout or gRPC `DEADLINE_EXCEEDED`."""
  return isinstance(exc, TimeoutError) or (
      _grpc_lib is not None
      and _grpc_aio_lib is not None
      and isinstance(exc, _grpc_aio_lib.AioRpcError)
      and exc.code() == _grpc_lib.StatusCode.DEADLINE_EXCEEDED
  )


def _running_loop() -> Optional["asyncio.AbstractEventLoop"]:
  """Returns the currently running event loop, or None if there is none."""
  try:
    return asyncio.get_running_loop()
  except RuntimeError:
    return None


def _get_metadata_value(context: Any, key: str) -> Optional[str]:
  """Returns the first string metadata value for `key` on `context`, or None."""
  inv_meta = context.invocation_metadata() if context is not None else None
  for k, val in inv_meta or ():
    if k == key and isinstance(val, str):
      return val
  return None


def _client_supports_bulk(context: Any) -> bool:
  """Returns True if the gRPC caller advertised bulk transport support."""
  return _get_metadata_value(context, "x-tunix-bulk") == "1"


def _request_payload_digest(
    request: "ExecutionRequest", *, allow_unpicklable: bool = False
) -> Optional[bytes]:
  """Returns a SHA-256 digest of `(method_name, args, kwargs)`."""
  hasher = hashlib.sha256()
  buffers: list[pickle.PickleBuffer] = []
  try:
    header = cloudpickle.dumps(
        (request.method_name, request.args, request.kwargs),
        protocol=5,
        buffer_callback=buffers.append,
    )
  except (TypeError, pickle.PickleError):
    if allow_unpicklable:
      return None
    raise
  hasher.update(len(header).to_bytes(8, "little"))
  hasher.update(header)
  try:
    for buf in buffers:
      try:
        raw = buf.raw()
      except BufferError:
        with memoryview(buf) as view:
          data = view.tobytes()
        hasher.update(len(data).to_bytes(8, "little"))
        hasher.update(data)
      else:
        try:
          hasher.update(raw.nbytes.to_bytes(8, "little"))
          hasher.update(raw)
        finally:
          raw.release()
  finally:
    for buf in buffers:
      buf.release()
  return hasher.digest()


class ExecutionRequest:
  """Universal execution request payload wrapping request_id, method name, args, and kwargs."""

  def __init__(
      self,
      request_id: Optional[str] = None,
      method_name: Optional[str] = None,
      args: Optional[Sequence[Any]] = None,
      kwargs: Optional[Dict[str, Any]] = None,
  ):
    self.request_id = request_id
    self.method_name = method_name or "__call__"
    self.args: Tuple[Any, ...] = tuple(args or ())
    self.kwargs: Dict[str, Any] = dict(kwargs or {})
    if "request_id" in self.kwargs:
      raise ValueError(
          "'request_id' is a reserved framework parameter for remote execution "
          "and cannot be passed in method kwargs."
      )

  def _as_tuple(self) -> Tuple[Any, ...]:
    return (self.request_id, self.method_name, self.args, self.kwargs)

  def serialize_chunks(
      self,
      chunk_size: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
  ) -> Iterator[bytes]:
    """Serializes request into Pickle Protocol 5 out-of-band buffer chunks."""
    return network._iter_serialized_chunks(  # pylint: disable=protected-access
        self._as_tuple(), chunk_size=chunk_size
    )

  def serialize_async_chunks(
      self,
      chunk_size: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
  ) -> AsyncIterator[bytes]:
    """Serializes request into an async stream of Pickle Protocol 5 chunks."""
    # pylint: disable=protected-access
    total_bytes, manifest, views, raw_buffers, spec_iter = (
        network._prepare_serialized_chunk_specs(
            self._as_tuple(), chunk_size=chunk_size
        )
    )
    return network._iter_async_from_chunk_specs(
        manifest,
        views,
        raw_buffers,
        spec_iter,
        offload=total_bytes >= network._ASYNC_OFFLOAD_THRESHOLD_BYTES,
    )
    # pylint: enable=protected-access

  @classmethod
  def deserialize_chunks(cls, chunks: Iterable[bytes]) -> "ExecutionRequest":
    """Deserializes an ExecutionRequest from a synchronous stream of chunks."""
    # SECURITY WARNING: cloudpickle.loads executes arbitrary code via __reduce__
    # during deserialization. In production across untrusted boundaries, verify
    # ALTS/mTLS transport identity or cryptographic HMAC signatures before
    # calling deserialize_chunks(). Where dynamic function shipping is not
    # needed, use `pickle.Unpickler` (`find_class`) to whitelist only trusted
    # domain data types (`int`, `str`, `dict`, `list`, `data_types.*`).
    return cls(*network._deserialize_from_chunks(chunks))  # pylint: disable=protected-access

  @classmethod
  async def deserialize_async_chunks(
      cls,
      chunks: AsyncIterable[bytes],
      *,
      bulk_server: Optional[network._BulkTransferServer] = None,  # pylint: disable=protected-access
  ) -> "ExecutionRequest":
    """Deserializes an ExecutionRequest from an async stream of chunks.

    Note: When out-of-band bulk TCP transport is used, small out-of-band arrays
    (`< _BULK_PACK_MAX_BYTES = 4 MiB`) are returned as 64-byte-aligned zero-copy
    views sharing a single underlying packed buffer. Callers retaining only a
    small subset of arrays long-term should call `np.copy()` on them to allow
    the shared buffer to be garbage-collected early.
    """
    unpacked = await network._deserialize_from_async_chunks(  # pylint: disable=protected-access
        chunks, bulk_server=bulk_server
    )
    return cls(*unpacked)


class ExecutionResponse:
  """Universal execution response wrapping a result or a structured error."""

  def __init__(
      self,
      result: Any = None,
      error_message: Optional[str] = None,
      error_type: Optional[str] = None,
      traceback: Optional[str] = None,
      retryable: bool = False,
      request_id: Optional[str] = None,
      ack_id: Optional[int] = None,
  ):
    self.result = result
    self.error_message = error_message
    self.error_type = error_type
    self.traceback = traceback
    self.retryable = retryable
    self.request_id = request_id
    self.ack_id = ack_id

  def _as_tuple(self) -> Tuple[Any, ...]:
    return (
        self.result,
        self.error_message,
        self.error_type,
        self.traceback,
        self.retryable,
        self.request_id,
        self.ack_id,
    )

  def _record_serialization_error(self, e: Exception) -> None:
    err_msg = (
        f"failed to serialize result of type {type(self.result).__name__}: {e}"
    )
    self.result = None
    self.error_message = err_msg
    self.error_type = "ExecutionResponseSerializationError"
    self.traceback = traceback_lib.format_exc()
    self.retryable = False

  def _prepare_chunk_specs(
      self,
      chunk_size: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
  ) -> Tuple[
      int,
      bytes,
      List[memoryview],  # pylint: disable=g-bare-generic
      List[pickle.PickleBuffer],
      Iterator[network._ChunkSpec],  # pylint: disable=protected-access
  ]:
    """Prepares serialized views and chunk specs, recording errors on failure."""
    # pylint: disable=protected-access
    try:
      return network._prepare_serialized_chunk_specs(
          self._as_tuple(), chunk_size=chunk_size
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._record_serialization_error(e)
      return network._prepare_serialized_chunk_specs(
          self._as_tuple(), chunk_size=chunk_size
      )
    # pylint: enable=protected-access

  def serialize_chunks(
      self,
      chunk_size: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
  ) -> Iterator[bytes]:
    """Serializes response into Pickle Protocol 5 out-of-band buffer chunks."""
    # pylint: disable=protected-access
    try:
      _, chunk_iter = network._iter_serialized_chunks_with_size(
          self._as_tuple(), chunk_size=chunk_size
      )
      return chunk_iter
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._record_serialization_error(e)
      _, chunk_iter = network._iter_serialized_chunks_with_size(
          self._as_tuple(), chunk_size=chunk_size
      )
      return chunk_iter
    # pylint: enable=protected-access

  def serialize_async_chunks(
      self,
      chunk_size: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
      *,
      bulk_server: Optional[network._BulkTransferServer] = None,  # pylint: disable=protected-access
  ) -> AsyncIterator[bytes]:
    """Serializes response into an async stream of Pickle Protocol 5 chunks."""
    # pylint: disable=protected-access
    total_bytes, manifest, views, raw_buffers, spec_iter = (
        self._prepare_chunk_specs(chunk_size=chunk_size)
    )
    if (
        bulk_server is not None
        and bulk_server.port > 0
        and network._can_use_bulk_transfer(total_bytes, views)
    ):
      return network._stream_bulk_pull_chunks(views, raw_buffers, bulk_server)
    return network._iter_async_from_chunk_specs(
        manifest,
        views,
        raw_buffers,
        spec_iter,
        offload=total_bytes >= network._ASYNC_OFFLOAD_THRESHOLD_BYTES,
    )
    # pylint: enable=protected-access

  @classmethod
  def deserialize_chunks(cls, chunks: Iterable[bytes]) -> "ExecutionResponse":
    """Deserializes an ExecutionResponse from a synchronous stream of chunks."""
    # SECURITY WARNING: cloudpickle.loads executes arbitrary code during
    # unpickling. Ensure payload authenticity over trusted channels before
    # deserialization, or use custom `pickle.Unpickler` (`find_class`) to
    # whitelist only trusted domain data types.
    return cls(*network._deserialize_from_chunks(chunks))  # pylint: disable=protected-access

  @classmethod
  async def deserialize_async_chunks(
      cls,
      chunks: AsyncIterable[bytes],
      *,
      allow_empty: bool = False,
      bulk_hosts: Sequence[str] = ("localhost",),
      seen_bulk_targets: Optional[Set[Tuple[str, int]]] = None,
  ) -> Optional["ExecutionResponse"]:
    """Deserializes an ExecutionResponse from an async stream of chunks.

    Note: When out-of-band bulk TCP transport is used, small out-of-band arrays
    (`< _BULK_PACK_MAX_BYTES = 4 MiB`) are returned as 64-byte-aligned zero-copy
    views sharing a single underlying packed buffer. Callers retaining only a
    small subset of arrays long-term should call `np.copy()` on them to allow
    the shared buffer to be garbage-collected early.
    """
    unpacked = await network._deserialize_from_async_chunks(  # pylint: disable=protected-access
        chunks,
        allow_empty=allow_empty,
        bulk_hosts=bulk_hosts,
        seen_bulk_targets=seen_bulk_targets,
    )
    return None if unpacked is None else cls(*unpacked)

  def unwrap(self) -> Any:
    """Returns the result, or raises RemoteCallError if the call failed."""
    if self.error_message is not None:
      message = (
          f"RemoteExecutionError [{self.error_type}]: {self.error_message}"
      )
      if self.traceback:
        message = f"{message}\nRemote traceback:\n{self.traceback}"
      raise RemoteCallError(message)
    return self.result


class RemoteExecutionServer(abc.ABC):
  """Daemon that binds a target domain object and executes method calls dynamically."""

  _RUN_SYNC_METHODS_OFF_LOOP: bool = False

  def __init__(
      self,
      instance: Optional[Any] = None,
      *,
      completed_request_ttl_s: float = DEFAULT_COMPLETED_REQUEST_TTL_S,
  ):
    if (
        isinstance(completed_request_ttl_s, bool)
        or not isinstance(completed_request_ttl_s, (int, float))
        or not math.isfinite(completed_request_ttl_s)
        or completed_request_ttl_s < 0.0
    ):
      raise ValueError(
          "completed_request_ttl_s must be a finite float >= 0.0, got"
          f" {completed_request_ttl_s!r}."
      )
    self._instance: Optional[Any] = instance
    self._server_instance_id: str = uuid.uuid4().hex
    self._response_queue: Optional[asyncio.Queue[ExecutionResponse]] = None
    self._request_counter: int = 0
    self._completed_request_ttl_s: float = float(completed_request_ttl_s)
    # Request IDs accepted by `dispatch_task` whose response has not yet been
    # delivered to a poller, mapped to `(task, payload_digest)`; a duplicate
    # dispatch with the same payload (a client retry after a lost ACK) is
    # acknowledged without executing it again.
    self._in_flight_requests: Dict[
        str, Tuple[asyncio.Task[None], Optional[bytes]]
    ] = {}
    # Insertion-ordered TTL cache of recently completed request IDs mapped to
    # `(expires_at, payload_digest)` so late same-payload retries are no-ops
    # while cross-payload request_id reuse fails loudly.
    self._completed_requests: Dict[str, Tuple[float, Optional[bytes]]] = {}
    self._background_tasks: set[asyncio.Task[Any]] = set()
    self._sync_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
    self._sync_executor_lock = threading.Lock()
    self._stopped: bool = False
    self._before_execute: Optional[Callable[[ExecutionRequest], None]] = None

  def set_before_execute(
      self, callback: Optional[Callable[[ExecutionRequest], None]]
  ) -> None:
    """Registers an observer hook invoked before RPC method dispatch.

    For async execution (`execute_request`, including gRPC `Execute` and
    `DispatchTask`), the hook runs synchronously on the server's event loop
    before thread-pool offloading or worker locks. For synchronous execution
    (`execute_sync_request`, e.g. `InProcessActorHandle.submit`), it runs on
    the caller's thread right before invoking the method. Exceptions raised by
    the hook are logged and swallowed so an observer failure never drops the
    RPC. Pass `None` to unregister.

    Args:
      callback: Observer called with the resolved `ExecutionRequest`, or `None`.
    """
    self._before_execute = callback

  def _notify_before_execute(self, request: ExecutionRequest) -> None:
    """Invokes the registered pre-dispatch hook, logging and swallowing errors."""
    callback = self._before_execute
    if callback is None:
      return
    try:
      callback(request)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception(
          "[RemoteExecutionServer] before_execute hook failed for method %r.",
          request.method_name,
      )

  @property
  def instance_id(self) -> str:
    """Returns the bound worker's `instance_id`, or this server's ID."""
    bound_id = getattr(self._instance, "instance_id", "")
    return (
        bound_id
        if isinstance(bound_id, str) and bound_id
        else self._server_instance_id
    )

  def _check_expected_instance_id(
      self, expected_instance_id: Optional[str]
  ) -> None:
    if expected_instance_id and expected_instance_id != self.instance_id:
      raise InstanceMismatchError(
          f"Worker instance_id mismatch: expected {expected_instance_id!r},"
          f" got {self.instance_id!r}."
      )

  def _prune_completed_requests(self, now: float) -> None:
    while self._completed_requests:
      oldest_id, (expires_at, _) = next(iter(self._completed_requests.items()))
      if expires_at > now:
        break
      del self._completed_requests[oldest_id]

  def _record_completed_request(
      self, req_id: str, digest: Optional[bytes]
  ) -> None:
    if self._completed_request_ttl_s <= 0.0:
      return
    now = _monotonic()
    self._prune_completed_requests(now)
    self._completed_requests.pop(req_id, None)
    self._completed_requests[req_id] = (
        now + self._completed_request_ttl_s,
        digest,
    )

  def _get_sync_executor(self) -> concurrent.futures.ThreadPoolExecutor:
    with self._sync_executor_lock:
      if self._stopped:
        raise RuntimeError(f"{type(self).__name__} is stopped.")
      if self._sync_executor is None:
        self._sync_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="remote-exec-sync"
        )
      return self._sync_executor

  def _shutdown_sync_executor(
      self, *, wait: bool = False, cancel_futures: bool = False
  ) -> None:
    with self._sync_executor_lock:
      executor = self._sync_executor
      self._sync_executor = None
    if executor is not None:
      executor.shutdown(wait=wait, cancel_futures=cancel_futures)

  async def _drain_sync_executor_async(
      self, *, cancel_futures: bool = True
  ) -> None:
    """Cancels queued sync work and waits off-loop for the active call."""
    with self._sync_executor_lock:
      executor = self._sync_executor
      self._sync_executor = None
    if executor is not None:
      loop = asyncio.get_running_loop()
      await loop.run_in_executor(
          None,
          functools.partial(
              executor.shutdown, wait=True, cancel_futures=cancel_futures
          ),
      )

  def _get_response_queue(self) -> asyncio.Queue[ExecutionResponse]:
    if self._response_queue is None:
      self._response_queue = asyncio.Queue()
    return self._response_queue

  async def dispatch_task(
      self,
      request: ExecutionRequest,
      *,
      expected_instance_id: Optional[str] = None,
      _payload_digest: Optional[bytes] = None,
  ) -> str:
    """Dispatches task execution asynchronously on server and returns task ACK ID."""
    self._check_expected_instance_id(expected_instance_id)
    if not request.request_id:
      self._request_counter += 1
      request.request_id = f"task_{self._request_counter}"
    req_id = request.request_id
    digest = (
        _payload_digest
        if _payload_digest is not None
        else _request_payload_digest(request, allow_unpicklable=True)
    )
    entry = self._in_flight_requests.get(req_id)
    from_completed = False
    if entry is None and self._completed_requests:
      self._prune_completed_requests(_monotonic())
      entry = self._completed_requests.get(req_id)
      from_completed = entry is not None
    if entry is not None:
      if entry[1] != digest:
        logging.error(
            "[RemoteExecutionServer] Rejecting request_id=%r reuse with a"
            " different payload.",
            req_id,
        )
        raise ValueError(
            f"request_id={req_id!r} was already dispatched with a different"
            " payload; use a unique request_id per attempt."
        )
      in_flight_msg = (
          "[RemoteExecutionServer] Deduplicating dispatch for in-flight"
          " request_id=%s"
      )
      completed_msg = (
          "[RemoteExecutionServer] Ignoring duplicate dispatch for already"
          " completed request_id=%s (within TTL; no response will be"
          " re-queued)."
      )
      logging.log(
          logging.WARNING if from_completed else logging.DEBUG,
          completed_msg if from_completed else in_flight_msg,
          req_id,
      )
      return req_id
    task = asyncio.create_task(self._run_and_enqueue(request))
    self._in_flight_requests[req_id] = (task, digest)
    self._background_tasks.add(task)
    task.add_done_callback(self._background_tasks.discard)
    task.add_done_callback(
        functools.partial(self._release_unanswered_request, req_id)
    )
    return req_id

  def _release_unanswered_request(
      self, req_id: str, task: asyncio.Task[None]
  ) -> None:
    """Forgets `req_id` if its task ended without enqueuing a response."""
    entry = self._in_flight_requests.get(req_id)
    if task.cancelled():
      if entry is not None and entry[0] is task:
        self._in_flight_requests.pop(req_id, None)
      return
    exc = task.exception()
    if exc is not None:
      if entry is not None and entry[0] is task:
        self._in_flight_requests.pop(req_id, None)
      logging.error(
          "[RemoteExecutionServer] Task %s failed without a response: %r",
          req_id,
          exc,
      )

  async def _run_and_enqueue(self, request: ExecutionRequest) -> None:
    logging.debug(
        "[RemoteExecutionServer] Starting task %s method=%s",
        request.request_id,
        request.method_name,
    )
    response = await self.execute_request(request)
    if response.error_message:
      logging.debug(
          "[RemoteExecutionServer] Task %s failed: %s\n%s",
          request.request_id,
          response.error_message,
          response.traceback,
      )
    else:
      logging.debug(
          "[RemoteExecutionServer] Task %s finished successfully",
          request.request_id,
      )
    await self._get_response_queue().put(response)

  async def _dequeue_response(
      self, timeout_s: float = LONG_POLL_TIMEOUT_S
  ) -> Optional[ExecutionResponse]:
    """Dequeues the next completed response, or returns `None` on timeout."""
    try:
      if timeout_s == 0.0:
        return self._get_response_queue().get_nowait()
      return await asyncio.wait_for(
          self._get_response_queue().get(), timeout=timeout_s
      )
    except (asyncio.TimeoutError, asyncio.QueueEmpty):
      return None

  async def poll_response(
      self,
      timeout_s: float = LONG_POLL_TIMEOUT_S,
      *,
      expected_instance_id: Optional[str] = None,
  ) -> Optional[ExecutionResponse]:
    """Long-polls server-side response queue for completed task results."""
    self._check_expected_instance_id(expected_instance_id)
    response = await self._dequeue_response(timeout_s=timeout_s)
    if response is not None and response.request_id:
      entry = self._in_flight_requests.pop(response.request_id, None)
      self._record_completed_request(
          response.request_id, entry[1] if entry is not None else None
      )
    return response

  def register_instance(self, instance: Any) -> None:
    """Binds a local Python object (e.g., RolloutWorkerService, TrainerWorker) to the server."""
    self._instance = instance

  @property
  def bound_instance(self) -> Optional[Any]:
    """Returns the bound domain instance."""
    return self._instance

  @abc.abstractmethod
  def start_serving(self, port: int) -> None:
    """Starts network event loop listening on the specified port."""
    pass

  def execute_sync_request(
      self, request: ExecutionRequest
  ) -> ExecutionResponse:
    """Dynamically resolves and executes synchronous method on the bound instance."""
    if self._instance is None:
      return ExecutionResponse(
          error_message="RemoteExecutionServer has no registered instance.",
          error_type="InstanceNotBoundError",
          request_id=request.request_id,
      )

    target_name = request.method_name or "__call__"
    method = getattr(self._instance, target_name, None)
    if method is None or not callable(method):
      return ExecutionResponse(
          error_message=_method_not_found_message(target_name),
          error_type="AttributeError",
          request_id=request.request_id,
      )

    if inspect.iscoroutinefunction(method):
      return ExecutionResponse(
          error_message=(
              f"Method '{target_name}' is a coroutine function; use asubmit()."
          ),
          error_type="RuntimeError",
          request_id=request.request_id,
      )

    self._notify_before_execute(request)

    try:
      result = method(*request.args, **request.kwargs)
      return ExecutionResponse(result=result, request_id=request.request_id)
    except Exception as e:  # pylint: disable=broad-exception-caught
      return ExecutionResponse(
          error_message=str(e),
          error_type=type(e).__name__,
          traceback=traceback_lib.format_exc(),
          request_id=request.request_id,
      )

  async def _invoke_method(
      self,
      method: Callable[..., Any],
      args: Tuple[Any, ...],
      kwargs: Dict[str, Any],
  ) -> Any:
    """Invokes `method(*args, **kwargs)` and awaits any returned awaitable."""
    if inspect.iscoroutinefunction(method):
      result = await method(*args, **kwargs)
    elif self._RUN_SYNC_METHODS_OFF_LOOP and should_offload_to_thread(method):
      ctx = contextvars.copy_context()
      loop = asyncio.get_running_loop()
      result = await loop.run_in_executor(
          self._get_sync_executor(),
          functools.partial(ctx.run, method, *args, **kwargs),
      )
    else:
      result = method(*args, **kwargs)
    if inspect.isawaitable(result):
      return await result
    return result

  async def execute_request(
      self, request: ExecutionRequest
  ) -> ExecutionResponse:
    """Dynamically resolves and executes method on the bound instance."""
    if self._instance is None:
      return ExecutionResponse(
          error_message="RemoteExecutionServer has no registered instance.",
          error_type="InstanceNotBoundError",
          request_id=request.request_id,
      )

    target_name = request.method_name or "__call__"
    method = getattr(self._instance, target_name, None)
    if method is None or not callable(method):
      return ExecutionResponse(
          error_message=_method_not_found_message(target_name),
          error_type="AttributeError",
          request_id=request.request_id,
      )

    self._notify_before_execute(request)

    try:
      result = await self._invoke_method(method, request.args, request.kwargs)
      return ExecutionResponse(result=result, request_id=request.request_id)
    except Exception as e:  # pylint: disable=broad-exception-caught
      return ExecutionResponse(
          error_message=str(e),
          error_type=type(e).__name__,
          traceback=traceback_lib.format_exc(),
          request_id=request.request_id,
      )


class InProcessRemoteExecutionServer(RemoteExecutionServer):
  """In-process execution engine for single-process testing and v0 dev."""

  def start_serving(self, port: int) -> None:
    pass


class GrpcRemoteExecutionServer(RemoteExecutionServer):
  """gRPC RemoteExecutionServer speaking over physical TCP sockets.

  Synchronous (`def`) methods decorated with `@offload_to_thread` on the bound
  instance execute off the `asyncio` event loop on a single-worker thread pool
  (`_sync_executor`, `max_workers=1`) so blocking compute or I/O never stalls
  incoming gRPC streams or heartbeats, while undecorated lightweight synchronous
  probes (`heartbeat`, `info`, `get_worker_id`) stay inline on the event loop.
  Note that offloaded synchronous methods lose their execution atomicity
  relative to concurrent `async def` coroutines running on the event loop;
  workers sharing mutable state between offloaded sync and async methods should
  synchronize access or marshal loop-affined operations onto the event loop.
  """

  _RUN_SYNC_METHODS_OFF_LOOP: bool = True

  def __init__(
      self,
      instance: Optional[Any] = None,
      *,
      stream_chunk_bytes: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
      max_message_bytes: int = network._MAX_MESSAGE_BYTES,  # pylint: disable=protected-access
      enable_bulk_transport: bool = True,
      bulk_port: int = 0,
      bulk_hosts: Optional[Sequence[str]] = None,
      completed_request_ttl_s: float = DEFAULT_COMPLETED_REQUEST_TTL_S,
  ):
    """Initializes the gRPC remote execution server.

    Args:
      instance: Optional bound worker object exposing methods to execute.
      stream_chunk_bytes: Slice size per frame on fallback gRPC streaming calls.
      max_message_bytes: Maximum allowed size of a single gRPC message frame.
      enable_bulk_transport: Whether to start an out-of-band zero-copy bulk TCP
        server for payloads >= 512 KiB.
      bulk_port: TCP port for the bulk transfer server (`0` selects an OS
        ephemeral port).
      bulk_hosts: Optional sequence of bare hostnames or IPv4/IPv6 literals on
        this machine to advertise via `GetBulkPort` for multi-NIC TCP striping.
        All entries must route to this server instance. Cannot be specified when
        `enable_bulk_transport=False`.
      completed_request_ttl_s: TTL in seconds for caching completed request IDs
        so late same-payload retries are idempotent no-ops (`0.0` disables).
    """
    if not enable_bulk_transport and bulk_hosts is not None:
      raise ValueError(
          "bulk_hosts cannot be specified when enable_bulk_transport=False."
      )
    # pylint: disable=protected-access
    network._validate_stream_config(stream_chunk_bytes, max_message_bytes)
    self._bulk_hosts: Tuple[str, ...] = network._validate_bulk_hosts(
        bulk_hosts, allow_empty=bulk_hosts is None
    )
    # pylint: enable=protected-access
    super().__init__(instance, completed_request_ttl_s=completed_request_ttl_s)
    self._server: Optional[Any] = None
    self._serve_loop: Optional[Any] = None
    self._bulk_server: Optional[network._BulkTransferServer] = None  # pylint: disable=protected-access
    self._stream_chunk_bytes = stream_chunk_bytes
    self._max_message_bytes = max_message_bytes
    self._enable_bulk_transport = enable_bulk_transport
    self._configured_bulk_port = bulk_port
    # Sent responses kept until the active poll client acknowledges `ack_id`.
    self._unacked_responses: Dict[
        int, Tuple[ExecutionResponse, Optional[asyncio.Task[None]]]
    ] = {}
    self._poll_client_id: str = ""
    self._next_ack_id: int = 0

  def _release_in_flight(
      self,
      response: ExecutionResponse,
      orig_task: Optional[asyncio.Task[None]],
  ) -> None:
    """Releases an in-flight request ID and records it in the TTL cache."""
    if orig_task is None or not response.request_id:
      return
    entry = self._in_flight_requests.get(response.request_id)
    if entry is not None and entry[0] is orig_task:
      self._in_flight_requests.pop(response.request_id, None)
      self._record_completed_request(response.request_id, entry[1])

  def _pop_unacked(self, ack_id: int) -> None:
    popped = self._unacked_responses.pop(ack_id, None)
    if popped is not None:
      self._release_in_flight(*popped)

  def _clear_unacked(self) -> None:
    for response, orig_task in self._unacked_responses.values():
      self._release_in_flight(response, orig_task)
    self._unacked_responses.clear()

  def _ack_from_context(self, context: Any) -> None:
    """Drops an acknowledged poll response carried in RPC metadata."""
    if not self._unacked_responses:
      return
    val = _get_metadata_value(context, _POLL_ACK_METADATA_KEY)
    if val is not None:
      client_id, sep, ack_str = val.partition(":")
      if sep and client_id == self._poll_client_id:
        self._pop_unacked(int(ack_str))

  async def _handle_get_bulk_port(
      self, request_bytes: bytes, context: Any
  ) -> bytes:
    """Returns the TCP port and optional `bulk_hosts` of the bulk server."""
    del request_bytes, context
    bulk_port = (
        self._bulk_server.port
        if (self._enable_bulk_transport and self._bulk_server is not None)
        else 0
    )
    return network._encode_bulk_port_response(bulk_port, self._bulk_hosts)  # pylint: disable=protected-access

  async def _abort_rpc(
      self, context: Any, status_name: str, message: str, exc: Exception
  ) -> NoReturn:
    if context is not None and _grpc_lib is not None:
      await context.abort(getattr(_grpc_lib.StatusCode, status_name), message)
    raise exc

  async def _handle_execute(
      self, request_iterator: AsyncIterator[bytes], context: Any
  ) -> AsyncIterator[bytes]:
    """Handles bidirectional chunked streaming execution requests."""
    self._ack_from_context(context)
    try:
      request = await ExecutionRequest.deserialize_async_chunks(
          request_iterator, bulk_server=self._bulk_server
      )
      response = await self.execute_request(request)
      del request
    except network._BulkTransportError as exc:  # pylint: disable=protected-access
      await self._abort_rpc(context, "FAILED_PRECONDITION", str(exc), exc)
    except Exception as e:  # pylint: disable=broad-exception-caught
      response = ExecutionResponse(
          error_message=str(e),
          error_type=type(e).__name__,
          traceback=traceback_lib.format_exc(),
      )
    use_bulk = self._enable_bulk_transport and _client_supports_bulk(context)
    async for chunk in response.serialize_async_chunks(
        chunk_size=self._stream_chunk_bytes,
        bulk_server=self._bulk_server if use_bulk else None,
    ):
      yield chunk
    del response

  async def _check_context_instance_id(self, context: Any) -> Optional[str]:
    """Validates `x-tunix-expected-instance-id` metadata, aborting on mismatch."""
    expected_instance_id = _get_metadata_value(
        context, _EXPECTED_INSTANCE_ID_METADATA_KEY
    )
    try:
      self._check_expected_instance_id(expected_instance_id)
    except InstanceMismatchError as exc:
      await self._abort_rpc(
          context, "ABORTED", f"{_INSTANCE_MISMATCH_ERROR_PREFIX}{exc}", exc
      )
    return expected_instance_id

  async def _handle_dispatch_task(
      self, request_iterator: AsyncIterator[bytes], context: Any
  ) -> bytes:
    """Handles client-streaming task dispatch and returns the task ACK ID."""
    expected_instance_id = await self._check_context_instance_id(context)
    self._ack_from_context(context)
    try:
      request = await ExecutionRequest.deserialize_async_chunks(
          request_iterator, bulk_server=self._bulk_server
      )
      # TODO(b/577214994): Hash received wire bytes inside
      # `ExecutionRequest.deserialize_async_chunks` instead of re-pickling the
      # payload on every gRPC `DispatchTask`.
      digest = await asyncio.get_running_loop().run_in_executor(
          network._SERDE_EXECUTOR, _request_payload_digest, request  # pylint: disable=protected-access
      )
      request_id = await self.dispatch_task(
          request,
          expected_instance_id=expected_instance_id,
          _payload_digest=digest,
      )
    except network._BulkTransportError as exc:  # pylint: disable=protected-access
      await self._abort_rpc(context, "FAILED_PRECONDITION", str(exc), exc)
    except InstanceMismatchError as exc:
      await self._abort_rpc(
          context, "ABORTED", f"{_INSTANCE_MISMATCH_ERROR_PREFIX}{exc}", exc
      )
    except ValueError as exc:
      await self._abort_rpc(context, "INVALID_ARGUMENT", str(exc), exc)
    return cloudpickle.dumps(request_id)

  async def _handle_poll_responses(
      self, request_bytes: bytes, context: Any
  ) -> AsyncIterator[bytes]:
    """Streams the next completed task response to a long-polling client.

    Each non-empty request pickles `(timeout_s, client_id, ack_id)`. Dequeued
    responses receive a monotonic `ack_id` and stay in `_unacked_responses`
    until the same `client_id` acknowledges `ack_id` (on a later poll or via
    `x-tunix-poll-ack` RPC metadata) or a new `client_id` takes over;
    unacknowledged responses are resent before dequeuing from
    `_response_queue`.

    Args:
      request_bytes: Pickled `(timeout_s, client_id, ack_id)` tuple, or `b""` to
        use `(LONG_POLL_TIMEOUT_S, "", None)`.
      context: The gRPC servicer context, or `None` in direct unit-test calls.

    Yields:
      Serialized byte chunks for at most one `ExecutionResponse`.
    """
    await self._check_context_instance_id(context)
    timeout_s, client_id, ack_id = (
        cloudpickle.loads(request_bytes)  # pylint: disable=g-unsafe-pickle-load
        if request_bytes
        else (LONG_POLL_TIMEOUT_S, "", None)
    )
    if client_id != self._poll_client_id:
      self._poll_client_id = client_id
      self._clear_unacked()
    elif ack_id is not None:
      self._pop_unacked(ack_id)
    if self._unacked_responses:
      _, (response, orig_task) = next(iter(self._unacked_responses.items()))
    else:
      response = await self._dequeue_response(timeout_s=timeout_s)
      if response is None:
        return
      if client_id != self._poll_client_id:
        self._get_response_queue().put_nowait(response)
        return
      orig_task, _ = self._in_flight_requests.get(
          response.request_id or "", (None, None)
      )
      self._next_ack_id += 1
      response.ack_id = self._next_ack_id
      self._unacked_responses[response.ack_id] = (response, orig_task)
    # pylint: disable=protected-access
    poll_chunk_bytes = min(
        self._stream_chunk_bytes, network._CONCURRENT_STREAM_CHUNK_BYTES
    )
    use_bulk = self._enable_bulk_transport and _client_supports_bulk(context)
    network._inc_active_poll_rpcs()
    try:
      async for chunk in response.serialize_async_chunks(
          chunk_size=poll_chunk_bytes,
          bulk_server=self._bulk_server if use_bulk else None,
      ):
        yield chunk
      # Move `request_id` from `_in_flight_requests` into the TTL
      # `_completed_requests` cache while `_unacked_responses` retains the
      # payload until ACK.
      self._release_in_flight(response, orig_task)
    finally:
      network._dec_active_poll_rpcs()
    # pylint: enable=protected-access

  async def start_serving_async(self, port: int = 50051) -> Any:
    """Starts an asynchronous gRPC server listening on [::]:port."""
    if not _GRPC_AVAILABLE or _grpc_lib is None or _grpc_aio_lib is None:
      raise RuntimeError("grpc is not installed or available.")

    self._stopped = False
    # pylint: disable=protected-access
    self._server = _grpc_aio_lib.server(
        options=network._grpc_server_options(self._max_message_bytes)
    )
    # pylint: enable=protected-access
    handler = _grpc_lib.method_handlers_generic_handler(
        "tunix.ExecutionService",
        {
            "Execute": _grpc_lib.stream_stream_rpc_method_handler(
                self._handle_execute,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
            "DispatchTask": _grpc_lib.stream_unary_rpc_method_handler(
                self._handle_dispatch_task,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
            "PollResponses": _grpc_lib.unary_stream_rpc_method_handler(
                self._handle_poll_responses,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
            "GetBulkPort": _grpc_lib.unary_unary_rpc_method_handler(
                self._handle_get_bulk_port,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
        },
    )
    self._server.add_generic_rpc_handlers((handler,))
    # NOTE: add_insecure_port is for local loopback / isolated pod testing (experimental v0).
    # For production across trust boundaries, use secure_server_credentials (ALTS/mTLS).
    try:
      self._server.add_insecure_port(f"[::]:{port}")
      # pylint: disable=protected-access
      if self._enable_bulk_transport and self._bulk_server is None:
        self._bulk_server = network._BulkTransferServer()
        self._bulk_server.start(port=self._configured_bulk_port)
      # pylint: enable=protected-access
      await self._server.start()
    except BaseException:
      if self._bulk_server is not None:
        bulk_srv = self._bulk_server
        self._bulk_server = None
        await asyncio.get_running_loop().run_in_executor(None, bulk_srv.stop)
      if self._server is not None:
        grpc_srv = self._server
        self._server = None
        with contextlib.suppress(Exception):
          await grpc_srv.stop(0)
      raise
    return self._server

  @property
  def serve_loop(self) -> Optional[Any]:
    """The event loop running the blocking start_serving(), or None."""
    return self._serve_loop

  def start_serving(self, port: int = 50051) -> None:
    """Blocking: starts the gRPC server and serves until it is stopped.

    Runs an event loop for the server's lifetime.
    """
    if _running_loop() is not None:
      raise RuntimeError(
          "GrpcRemoteExecutionServer.start_serving() is blocking and cannot be "
          "called from a running event loop; await start_serving_async() and "
          "hold the server task instead."
      )
    loop = asyncio.new_event_loop()
    self._serve_loop = loop
    try:
      asyncio.set_event_loop(loop)
      loop.run_until_complete(self.start_serving_async(port))
      if self._server is not None:
        loop.run_until_complete(self._server.wait_for_termination())
        loop.run_until_complete(asyncio.sleep(0.1))
    finally:
      self._stopped = True
      for task in list(self._background_tasks):
        task.cancel()
      self._unacked_responses.clear()
      self._in_flight_requests.clear()
      self._completed_requests.clear()
      self._shutdown_sync_executor(wait=True, cancel_futures=True)
      if self._bulk_server is not None:
        self._bulk_server.stop()
        self._bulk_server = None
      self._serve_loop = None
      asyncio.set_event_loop(None)
      loop.close()

  async def stop_serving(self, grace: float = 0.5) -> None:
    """Stops the gRPC server, cancels background tasks, and drains executors."""
    if self._server:
      await self._server.stop(grace)
    self._stopped = True
    if self._background_tasks:
      tasks = list(self._background_tasks)
      for task in tasks:
        task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)
    self._unacked_responses.clear()
    self._in_flight_requests.clear()
    self._completed_requests.clear()
    await self._drain_sync_executor_async(cancel_futures=True)
    if self._bulk_server is not None:
      bulk_srv = self._bulk_server
      self._bulk_server = None
      await asyncio.get_running_loop().run_in_executor(None, bulk_srv.stop)


async def serve_worker(
    worker_service: Any,
    *,
    port: int,
    discovery: Any,
    metadata: Mapping[str, Any],
    drain_fn: Optional[Callable[[], Awaitable[Any]]] = None,
    stop_grace_s: float = 5.0,
) -> None:
  """Serves `worker_service` over gRPC, registers discovery, and drains on stop.

  Wakes on `SIGINT`/`SIGTERM` or when `worker_service` invokes its `set_on_stop`
  callback (from an incoming `stop(abort=...)` RPC), stops the gRPC server
  before invoking `worker_service.stop()` and optional `drain_fn`, and raises
  `SystemExit(1)` if an abort stop was requested.

  Args:
    worker_service: Bound worker instance exposing `instance_id`, `set_on_stop`,
      and `stop`.
    port: TCP port for `GrpcRemoteExecutionServer`.
    discovery: Discovery client exposing `register(metadata=...)`.
    metadata: Registration metadata mapping to pickle and publish.
    drain_fn: Optional async callback awaited after `worker_service.stop()`.
    stop_grace_s: Grace period in seconds for `server.stop_serving`.

  Raises:
    SystemExit: With code `1` if an abort stop (`abort=True`) was requested.
  """
  stop_event = asyncio.Event()
  loop = asyncio.get_running_loop()
  aborted: List[bool] = []
  worker_service.set_on_stop(
      lambda abort=False: (
          aborted.append(bool(abort)),
          loop.call_soon_threadsafe(stop_event.set),
      )
  )

  server = GrpcRemoteExecutionServer(worker_service)
  await server.start_serving_async(port)
  try:
    discovery.register(
        metadata=pickle.dumps(
            {"instance_id": worker_service.instance_id, **metadata}
        )
    )
    for sig in (signal.SIGINT, signal.SIGTERM):
      with contextlib.suppress(NotImplementedError):
        loop.add_signal_handler(sig, stop_event.set)
    with contextlib.suppress(asyncio.CancelledError):
      await stop_event.wait()
  finally:
    await asyncio.sleep(0)
    try:
      await server.stop_serving(grace=stop_grace_s)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("Failed to stop worker gRPC server cleanly.")
    try:
      worker_service.stop()
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("Failed to stop worker service cleanly.")
    finally:
      worker_service.set_on_stop(None)
    if drain_fn is not None:
      try:
        await drain_fn()
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("Failed to drain worker resources cleanly.")

  if any(aborted):
    raise SystemExit(1)


class ActorHandle(abc.ABC):
  """Stateful 1-to-1 routing handle targeting a specific remote worker instance."""

  _closed: bool = False
  _expected_instance_id: Optional[str] = None

  @classmethod
  def from_address(
      cls,
      target_address: str,
      *,
      rpc_timeout_s: Optional[float] = RPC_TIMEOUT_S,
      stream_chunk_bytes: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
      max_message_bytes: int = network._MAX_MESSAGE_BYTES,  # pylint: disable=protected-access
      enable_bulk_transport: bool = True,
      bulk_hosts: Optional[Sequence[str]] = None,
      expected_instance_id: Optional[str] = None,
  ) -> "ActorHandle":
    """Instantiates a remote actor handle targeting the specified string URI.

    Args:
      target_address: Target worker URI (e.g. `grpc://10.0.0.1:50051`).
      rpc_timeout_s: Per-RPC deadline in seconds, or `None` for no timeout.
      stream_chunk_bytes: Slice size per frame on fallback gRPC streaming calls.
      max_message_bytes: Maximum allowed size of a single gRPC message frame.
      enable_bulk_transport: Whether to use out-of-band zero-copy bulk TCP
        sockets for payloads >= 512 KiB.
      bulk_hosts: Optional sequence of bare hostnames or IPv4/IPv6 literals on
        the target worker for multi-NIC bulk TCP striping. When provided, takes
        precedence over server-advertised `bulk_hosts` and the host extracted
        from `target_address`. All entries must route to the same remote server
        instance. Reachable hosts discovered during the initial TCP probe are
        cached until the bulk port is invalidated. Cannot be specified when
        `enable_bulk_transport=False`.
      expected_instance_id: Optional worker incarnation ID sent on
        `dispatch_task` and `poll_responses` to reject restarted workers.

    Returns:
      An `ActorHandle` instance targeting `target_address`.
    """
    if target_address.startswith("grpc://") and _GRPC_AVAILABLE:
      return GrpcRemoteActorHandle(
          target_address=target_address,
          rpc_timeout_s=rpc_timeout_s,
          stream_chunk_bytes=stream_chunk_bytes,
          max_message_bytes=max_message_bytes,
          enable_bulk_transport=enable_bulk_transport,
          bulk_hosts=bulk_hosts,
          expected_instance_id=expected_instance_id,
      )
    return RemoteActorHandle(target_address=target_address)

  @abc.abstractmethod
  def submit(self, method_name: Optional[str] = None, *args, **kwargs) -> Any:
    """Synchronous / fire-and-forget method execution across actor handle."""
    pass

  @abc.abstractmethod
  async def asubmit(
      self, method_name: Optional[str] = None, *args, **kwargs
  ) -> Any:
    """Asynchronous coroutine returning the completed result or raising exception."""
    pass

  @abc.abstractmethod
  async def dispatch_task(
      self,
      request_id: Optional[str] = None,
      method_name: Optional[str] = None,
      *args,
      **kwargs,
  ) -> str:
    """Dispatches task asynchronously on remote server and receives task ACK ID."""
    pass

  @abc.abstractmethod
  async def poll_responses(
      self, timeout_s: float = LONG_POLL_TIMEOUT_S
  ) -> Optional[ExecutionResponse]:
    """Long-polls remote server response queue for completed result."""
    pass

  @property
  def is_closed(self) -> bool:
    """Returns whether `close()` or `sync_close()` has been invoked."""
    return self._closed

  async def close(self) -> None:
    """Releases any underlying transport resources held by this handle."""
    self._closed = True

  def sync_close(self) -> None:
    """Releases transport resources from either sync or running-loop context.

    Without a running event loop, `close()` runs to completion and its errors
    propagate. Inside a running loop, `close()` is scheduled as a best-effort
    background task: this method returns before it finishes, and failures are
    logged at WARNING instead of raised.
    """
    self._closed = True
    coro = self.close()
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      asyncio.run(coro)
    else:
      task = loop.create_task(coro)
      _BACKGROUND_CLOSE_TASKS.add(task)
      task.add_done_callback(_on_background_close_done)


_BACKGROUND_CLOSE_TASKS: set[asyncio.Task[Any]] = set()


def _on_background_close_done(task: asyncio.Task[Any]) -> None:
  """Removes a finished background close task and logs any exception."""
  _BACKGROUND_CLOSE_TASKS.discard(task)
  if not task.cancelled():
    exc = task.exception()
    if exc is not None:
      logging.warning("Background ActorHandle.sync_close() failed: %r", exc)


class RemoteActorHandle(ActorHandle):
  """ActorHandle targeting a remote network worker address over gRPC/Stubby."""

  def __init__(self, target_address: str):
    self.target_address = target_address

  def submit(self, method_name: Optional[str] = None, *args, **kwargs) -> Any:
    del method_name, args, kwargs
    raise NotImplementedError(
        f"Remote execution over {self.target_address} not initialized."
    )

  async def asubmit(
      self, method_name: Optional[str] = None, *args, **kwargs
  ) -> Any:
    del method_name, args, kwargs
    raise NotImplementedError(
        f"Remote execution over {self.target_address} not initialized."
    )

  async def dispatch_task(
      self,
      request_id: Optional[str] = None,
      method_name: Optional[str] = None,
      *args,
      **kwargs,
  ) -> str:
    del method_name, args, request_id, kwargs
    raise NotImplementedError(
        f"Remote execution over {self.target_address} not initialized."
    )

  async def poll_responses(
      self, timeout_s: float = LONG_POLL_TIMEOUT_S
  ) -> Optional[ExecutionResponse]:
    del timeout_s
    raise NotImplementedError(
        f"Remote execution over {self.target_address} not initialized."
    )


class GrpcRemoteActorHandle(RemoteActorHandle):
  """ActorHandle connecting to GrpcRemoteExecutionServer over TCP sockets via gRPC."""

  def __init__(
      self,
      target_address: str,
      *,
      rpc_timeout_s: Optional[float] = RPC_TIMEOUT_S,
      stream_chunk_bytes: int = network._STREAM_CHUNK_BYTES,  # pylint: disable=protected-access
      max_message_bytes: int = network._MAX_MESSAGE_BYTES,  # pylint: disable=protected-access
      enable_bulk_transport: bool = True,
      bulk_hosts: Optional[Sequence[str]] = None,
      expected_instance_id: Optional[str] = None,
  ):
    """Initializes a gRPC actor handle targeting `target_address`.

    Args:
      target_address: Target worker URI (e.g. `grpc://10.0.0.1:50051`).
      rpc_timeout_s: Per-RPC deadline in seconds, or `None` for no timeout.
      stream_chunk_bytes: Slice size per frame on fallback gRPC streaming calls.
      max_message_bytes: Maximum allowed size of a single gRPC message frame.
      enable_bulk_transport: Whether to use out-of-band zero-copy bulk TCP
        sockets for payloads >= 512 KiB.
      bulk_hosts: Optional sequence of bare hostnames or IPv4/IPv6 literals on
        the target worker for multi-NIC bulk TCP striping. Overrides
        server-advertised `bulk_hosts` and the host extracted from
        `target_address`. All entries must route to the same remote server
        instance. Cannot be specified when `enable_bulk_transport=False`.
      expected_instance_id: Optional worker incarnation ID sent on
        `dispatch_task` and `poll_responses` to reject restarted workers.

    Raises:
      RuntimeError: If `grpc` is not installed or available.
      ValueError: If streaming or `bulk_hosts` configuration is invalid.
    """
    if not _GRPC_AVAILABLE or _grpc_aio_lib is None:
      raise RuntimeError("grpc is not installed or available.")
    if not enable_bulk_transport and bulk_hosts is not None:
      raise ValueError(
          "bulk_hosts cannot be specified when enable_bulk_transport=False."
      )
    # pylint: disable=protected-access
    network._validate_stream_config(stream_chunk_bytes, max_message_bytes)
    self._configured_bulk_hosts: Tuple[str, ...] = network._validate_bulk_hosts(
        bulk_hosts, allow_empty=bulk_hosts is None
    )
    self.target_address = target_address
    self._host_port = target_address.removeprefix("grpc://")
    self._enable_bulk_transport = enable_bulk_transport
    if enable_bulk_transport:
      try:
        self._bulk_host, _ = network._extract_host_and_port(target_address)
      except ValueError as exc:
        if not self._configured_bulk_hosts:
          raise ValueError(
              "Bulk TCP transport requires a direct host[:port] target address "
              f"(got {target_address!r}); pass enable_bulk_transport=False to "
              "use non-host[:port] gRPC target schemes."
          ) from exc
        self._bulk_host = self._configured_bulk_hosts[0]
      self._active_bulk_hosts: Tuple[str, ...] = (
          self._configured_bulk_hosts or (self._bulk_host,)
      )
    else:
      self._bulk_host = ""
      self._active_bulk_hosts = ()
    # pylint: enable=protected-access
    self._bulk_port: Optional[int] = None
    self._bulk_probe_failed_until: float = 0.0
    self._bulk_fallback_logged: bool = False
    self._resolve_task: Optional[asyncio.Task[int]] = None
    self._bulk_port_gen: int = 0
    self._seen_bulk_targets: Set[Tuple[str, int]] = set()
    self._channel: Optional[Any] = None
    self._channel_loop: Optional[asyncio.AbstractEventLoop] = None
    self._rpc: Optional[Any] = None
    self._dispatch_rpc: Optional[Any] = None
    self._poll_rpc: Optional[Any] = None
    self._get_bulk_port_rpc: Optional[Any] = None
    self._rpc_timeout_s = rpc_timeout_s
    self._stream_chunk_bytes = stream_chunk_bytes
    self._max_message_bytes = max_message_bytes
    # Blocking submit() runs on a persistent background event loop so repeated
    # calls reuse one channel. gRPC aio channels are bound to the loop that
    # created them, so they cannot be shared with the caller's async loop nor
    # survive a per-call asyncio.run() loop.
    self._sync_loop: Optional[asyncio.AbstractEventLoop] = None
    self._sync_thread: Optional[threading.Thread] = None
    self._sync_channel: Optional[Any] = None
    self._sync_rpc: Optional[Any] = None
    self._sync_get_bulk_port_rpc: Optional[Any] = None
    self._sync_lock = threading.Lock()
    # Terminal: once closed, a handle never opens a new channel. A caller that
    # still holds the handle (e.g. a weight sync round that started before the
    # worker was evicted) gets an error instead of leaking a fresh channel.
    self._closed = False
    self._send_locks: weakref.WeakKeyDictionary[
        asyncio.AbstractEventLoop, asyncio.Lock
    ] = weakref.WeakKeyDictionary()
    self._send_locks_guard = threading.Lock()
    self._client_id: str = uuid.uuid4().hex
    # Server `ack_id` of the last polled response; see `_handle_poll_responses`.
    self._last_ack_id: Optional[int] = None
    self._expected_instance_id: Optional[str] = expected_instance_id or None

  def _call_metadata(
      self,
      *,
      bulk: bool,
      include_ack: bool = True,
      include_instance_id: bool = False,
  ) -> Tuple[Tuple[str, str], ...]:
    """Builds per-RPC metadata headers for bulk, poll-ACK, and instance ID."""
    items: List[Tuple[str, str]] = (
        list(_BULK_CAPABILITY_METADATA) if bulk else []
    )
    if include_ack and self._last_ack_id is not None:
      items.append(
          (_POLL_ACK_METADATA_KEY, f"{self._client_id}:{self._last_ack_id}")
      )
    if include_instance_id and self._expected_instance_id is not None:
      items.append(
          (_EXPECTED_INSTANCE_ID_METADATA_KEY, self._expected_instance_id)
      )
    return tuple(items)

  def _raise_if_closed(self) -> None:
    if self._closed:
      raise ClosedActorError(
          f"GrpcRemoteActorHandle to {self._host_port} is closed."
      )

  def sync_close(self) -> None:
    # Terminal immediately: inside a running loop the base class only schedules
    # `close()`, and the handle must not open channels before that task runs.
    with self._sync_lock:
      self._closed = True
    super().sync_close()

  def _get_send_lock(self) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    with self._send_locks_guard:
      lock = self._send_locks.get(loop)
      if lock is None:
        lock = asyncio.Lock()
        self._send_locks[loop] = lock
      return lock

  def _make_rpc(self, channel: Any) -> Any:
    return channel.stream_stream(
        "/tunix.ExecutionService/Execute",
        request_serializer=lambda b: b,
        response_deserializer=lambda b: b,
    )

  def _make_get_bulk_port_rpc(self, channel: Any) -> Any:
    return channel.unary_unary(
        "/tunix.ExecutionService/GetBulkPort",
        request_serializer=lambda b: b,
        response_deserializer=lambda b: b,
    )

  def _get_active_resolve_task(
      self, loop: asyncio.AbstractEventLoop
  ) -> Optional[asyncio.Task[int]]:
    task = self._resolve_task
    if task is None or task.done():
      return None
    if task.get_loop() is loop:
      return task
    return None

  def _record_bulk_fallback(self, msg: str, *args: Any) -> None:
    """Negative-caches a failed bulk port probe with cooldown and logs once."""
    self._bulk_port = 0
    self._bulk_probe_failed_until = (
        time.monotonic() + network._BULK_PROBE_RETRY_COOLDOWN_S  # pylint: disable=protected-access
    )
    if not self._bulk_fallback_logged:
      self._bulk_fallback_logged = True
      logging.warning(msg, *args)
    else:
      logging.debug(msg, *args)

  def _invalidate_bulk_port(self) -> None:
    """Evicts cached bulk port and closes pooled sockets to bulk targets."""
    self._bulk_port_gen += 1
    self._resolve_task = None
    targets = set(self._seen_bulk_targets)
    if self._bulk_port is not None and self._bulk_port > 0:
      for host in self._active_bulk_hosts:
        targets.add((host, self._bulk_port))
    self._bulk_port = None
    self._bulk_probe_failed_until = 0.0
    self._active_bulk_hosts = (
        (self._configured_bulk_hosts or (self._bulk_host,))
        if self._enable_bulk_transport
        else ()
    )
    for host, port in targets:
      network._DEFAULT_BULK_SOCKET_POOL.close_target(host, port)  # pylint: disable=protected-access

  async def _probe_and_cache_bulk_port(
      self,
      port: int,
      gen: int,
      advertised_hosts: Sequence[str] = (),
  ) -> int:
    """Probes TCP connectivity across candidate NIC hosts concurrently."""
    if port <= 0:
      if self._bulk_port_gen == gen:
        self._bulk_port = 0
        self._bulk_probe_failed_until = float("inf")
      return 0
    candidate_hosts: Tuple[str, ...] = (
        self._configured_bulk_hosts
        or tuple(advertised_hosts)
        or (self._bulk_host,)
    )
    # pylint: disable=protected-access
    results = await asyncio.gather(
        *(
            network._DEFAULT_BULK_SOCKET_POOL.probe_async(host, port)
            for host in candidate_hosts
        ),
        return_exceptions=True,
    )
    # pylint: enable=protected-access
    for res in results:
      if isinstance(res, BaseException) and not isinstance(res, Exception):
        raise res
    reachable_hosts: List[str] = []
    failed_hosts: List[Tuple[str, BaseException]] = []
    for host, res in zip(candidate_hosts, results):
      if isinstance(res, BaseException):
        failed_hosts.append((host, res))
      else:
        reachable_hosts.append(host)
    if not reachable_hosts:
      if self._bulk_port_gen == gen:
        failures_str = ", ".join(
            f"{f'[{host}]:{port}' if ':' in host else f'{host}:{port}'} ({exc})"
            for host, exc in failed_hosts
        )
        self._record_bulk_fallback(
            "Bulk TCP probe failed across all candidate NICs [%s]; falling"
            " back to gRPC chunks.",
            failures_str,
        )
      return 0
    if self._bulk_port_gen != gen:
      return 0
    if failed_hosts:
      for failed_host, failed_exc in failed_hosts:
        target_str = (
            f"[{failed_host}]:{port}"
            if ":" in failed_host
            else f"{failed_host}:{port}"
        )
        logging.warning(
            "Bulk TCP probe to NIC host %s failed (%s); continuing with"
            " reachable bulk_hosts=%s.",
            target_str,
            failed_exc,
            tuple(reachable_hosts),
        )
    self._bulk_port = port
    self._active_bulk_hosts = tuple(reachable_hosts)
    self._bulk_probe_failed_until = 0.0
    for host in reachable_hosts:
      self._seen_bulk_targets.add((host, port))
    return port

  async def _query_and_probe_bulk_port(
      self,
      get_bulk_port_rpc: Any,
      gen: int,
  ) -> int:
    """Calls `GetBulkPort` and probes the returned TCP port across NIC hosts."""
    try:
      probe_rpc_timeout = (
          min(float(self._rpc_timeout_s), network._BULK_PROBE_TIMEOUT_S)  # pylint: disable=protected-access
          if self._rpc_timeout_s is not None
          else network._BULK_PROBE_TIMEOUT_S  # pylint: disable=protected-access
      )
      resp_bytes = await get_bulk_port_rpc(b"", timeout=probe_rpc_timeout)
      try:
        port, advertised_hosts = network._decode_bulk_port_response(  # pylint: disable=protected-access
            resp_bytes
        )
      except ValueError as exc:
        if self._bulk_port_gen == gen:
          self._record_bulk_fallback(
              "Invalid GetBulkPort response from %s (%s); falling back to gRPC"
              " chunks.",
              self._host_port,
              exc,
          )
        return 0
      return await self._probe_and_cache_bulk_port(
          port, gen, advertised_hosts=advertised_hosts
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if self._bulk_port_gen == gen:
        if (
            _grpc_lib is not None
            and _grpc_aio_lib is not None
            and isinstance(exc, _grpc_aio_lib.AioRpcError)
            and exc.code() == _grpc_lib.StatusCode.UNIMPLEMENTED
        ):
          self._bulk_port = 0
          self._bulk_probe_failed_until = float("inf")
        else:
          self._record_bulk_fallback(
              "GetBulkPort RPC to %s failed (%s); falling back to gRPC chunks.",
              self._host_port,
              exc,
          )
    return 0

  async def _ensure_bulk_port(self, get_bulk_port_rpc: Any) -> int:
    """Resolves and probes the target server's out-of-band bulk TCP port."""
    if not self._enable_bulk_transport or get_bulk_port_rpc is None:
      return 0
    loop = asyncio.get_running_loop()
    if self._bulk_port is not None:
      if self._bulk_port > 0:
        return self._bulk_port
      now = time.monotonic()
      if now < self._bulk_probe_failed_until:
        return 0
      # Cooldown expired: schedule a non-blocking background re-probe on the
      # active loop so in-flight RPCs never stall for 2s when the bulk port is
      # firewalled.
      if self._get_active_resolve_task(loop) is None:
        self._bulk_probe_failed_until = (
            now + network._BULK_PROBE_RETRY_COOLDOWN_S  # pylint: disable=protected-access
        )
        self._resolve_task = loop.create_task(
            self._query_and_probe_bulk_port(
                get_bulk_port_rpc, self._bulk_port_gen
            )
        )
      return 0
    task = self._get_active_resolve_task(loop)
    if task is None:
      task = loop.create_task(
          self._query_and_probe_bulk_port(
              get_bulk_port_rpc, self._bulk_port_gen
          )
      )
      self._resolve_task = task
    try:
      return await asyncio.shield(task)
    except asyncio.CancelledError:
      curr_task = asyncio.current_task(loop)
      if curr_task is not None and curr_task.cancelling() > 0:
        raise
      return 0

  async def _prepare_request_chunks(
      self,
      request: ExecutionRequest,
      get_bulk_port_rpc: Any,
      *,
      push_tracker: Optional[network._BulkPushTracker] = None,  # pylint: disable=protected-access
      need_port_for_response: bool = True,
  ) -> Tuple[int, AsyncIterator[bytes]]:
    """Prepares serialized request chunks and resolves bulk port when required."""
    # pylint: disable=protected-access
    total_bytes, manifest, views, raw_buffers, spec_iter = (
        network._prepare_serialized_chunk_specs(
            request._as_tuple(), chunk_size=self._stream_chunk_bytes
        )
    )
    can_bulk_push = (
        self._enable_bulk_transport
        and network._can_use_bulk_transfer(total_bytes, views)
    )
    bulk_port = 0
    if can_bulk_push or need_port_for_response:
      try:
        bulk_port = await self._ensure_bulk_port(get_bulk_port_rpc)
      except BaseException:
        network._release_views_and_buffers(views, raw_buffers)
        raise
    if can_bulk_push and bulk_port > 0:
      return (
          bulk_port,
          network._stream_bulk_push_chunks(
              views,
              raw_buffers,
              self._active_bulk_hosts,
              bulk_port,
              push_tracker=push_tracker,
              seen_bulk_targets=self._seen_bulk_targets,
          ),
      )
    return (
        bulk_port,
        network._iter_async_from_chunk_specs(
            manifest,
            views,
            raw_buffers,
            spec_iter,
            offload=total_bytes >= network._ASYNC_OFFLOAD_THRESHOLD_BYTES,
        ),
    )
    # pylint: enable=protected-access

  @staticmethod
  async def _cancel_and_close_request_stream(
      call: Any,
      chunks: Optional[AsyncIterator[bytes]],
  ) -> None:
    """Cancels gRPC's request poller task before closing the chunk generator."""
    if call is not None:
      if hasattr(call, "cancel"):
        with contextlib.suppress(Exception):
          call.cancel()
      poller = getattr(call, "_async_request_poller", None)
      if isinstance(poller, asyncio.Task) and not poller.done():
        poller.cancel()
        with contextlib.suppress(BaseException):
          await poller
    if chunks is not None:
      aclose = getattr(chunks, "aclose", None)
      if aclose is not None:
        with contextlib.suppress(Exception):
          await aclose()

  def _check_post_rpc_push_tracker(
      self, push_tracker: network._BulkPushTracker  # pylint: disable=protected-access
  ) -> None:
    if push_tracker.error is not None:
      logging.debug(
          "Bulk push post-ACK error after RPC succeeded: %s",
          push_tracker.error,
      )
      self._invalidate_bulk_port()

  def _raise_mapped_grpc_error(
      self, exc: BaseException, *, include_precondition: bool = True
  ) -> None:
    """Maps structured gRPC status codes to typed transport/value errors."""
    if not (
        _grpc_lib is not None
        and _grpc_aio_lib is not None
        and isinstance(exc, _grpc_aio_lib.AioRpcError)
    ):
      return
    code = exc.code()
    details = exc.details() or ""
    if (
        include_precondition
        and code == _grpc_lib.StatusCode.FAILED_PRECONDITION
    ):
      self._invalidate_bulk_port()
      raise ConnectionError(str(exc.details())) from exc
    if code == _grpc_lib.StatusCode.ABORTED and details.startswith(
        _INSTANCE_MISMATCH_ERROR_PREFIX
    ):
      raise InstanceMismatchError(
          details.removeprefix(_INSTANCE_MISMATCH_ERROR_PREFIX)
      ) from exc
    if code == _grpc_lib.StatusCode.INVALID_ARGUMENT:
      raise ValueError(details or str(exc)) from exc

  def _handle_rpc_exception(
      self,
      exc: BaseException,
      push_tracker: network._BulkPushTracker,  # pylint: disable=protected-access
  ) -> NoReturn:
    """Invalidates cached bulk port only on transport errors and re-raises."""
    if isinstance(exc, asyncio.CancelledError):
      curr_task = asyncio.current_task()
      if curr_task is not None and curr_task.cancelling() > 0:
        raise exc
    # Server-authoritative rejections (instance mismatch / invalid reuse) take
    # precedence over secondary bulk-push socket errors caused by the abort.
    self._raise_mapped_grpc_error(exc, include_precondition=False)
    if push_tracker.error is not None:
      self._invalidate_bulk_port()
      raise push_tracker.error from exc
    self._raise_mapped_grpc_error(exc, include_precondition=True)
    if isinstance(exc, network._BulkTransportError):  # pylint: disable=protected-access
      self._invalidate_bulk_port()
    raise exc

  @staticmethod
  def _is_retryable_transport_error(
      exc: BaseException,
      push_tracker: Optional[network._BulkPushTracker],  # pylint: disable=protected-access
  ) -> bool:
    """Returns whether a failed session RPC may succeed if simply retried."""
    # When the bulk-push request iterator raises, `grpc.aio` cancels the
    # `StreamUnaryCall` (`exc` is `CancelledError` with `push_tracker.error`
    # set); real caller cancellation is already re-raised as `CancelledError`
    # by `_handle_rpc_exception` before this check runs.
    if push_tracker is not None and push_tracker.error is not None:
      return True
    if isinstance(exc, network._BulkTransportError):  # pylint: disable=protected-access
      return True
    return (
        _grpc_lib is not None
        and _grpc_aio_lib is not None
        and isinstance(exc, _grpc_aio_lib.AioRpcError)
        and exc.code()
        in (
            _grpc_lib.StatusCode.UNAVAILABLE,
            _grpc_lib.StatusCode.DEADLINE_EXCEEDED,
            # Stale cached bulk port; retried after invalidation.
            _grpc_lib.StatusCode.FAILED_PRECONDITION,
            # A server shutting down (e.g. restarting) may cancel an in-flight
            # call instead of failing it with UNAVAILABLE. Caller cancellation
            # surfaces as `asyncio.CancelledError` instead.
            _grpc_lib.StatusCode.CANCELLED,
        )
    )

  def _raise_session_rpc_error(
      self,
      exc: BaseException,
      operation: str,
      push_tracker: Optional[network._BulkPushTracker] = None,  # pylint: disable=protected-access
  ) -> NoReturn:
    """Raises the error for a failed `dispatch_task` / `poll_responses` RPC.

    Retryable transport faults (bulk transfer failures, a stale bulk port, and
    gRPC `UNAVAILABLE` / `DEADLINE_EXCEEDED` / peer-side `CANCELLED`) are raised
    as `TransientTransportError` so `TaskSession` retries them; caller
    cancellation, server-authoritative rejections (`InstanceMismatchError`,
    `ValueError`), and all other errors propagate unchanged.

    Args:
      exc: The exception raised by the RPC.
      operation: Description of the RPC for error messages, e.g. "polling".
      push_tracker: Bulk push tracker of a dispatch RPC, if any.

    Raises:
      TransientTransportError: If the failure is retryable.
    """
    try:
      self._handle_rpc_exception(
          exc,
          push_tracker
          if push_tracker is not None
          else network._BulkPushTracker(),  # pylint: disable=protected-access
      )
    except BaseException as raised:
      if isinstance(
          raised, (asyncio.CancelledError, InstanceMismatchError, ValueError)
      ) or not self._is_retryable_transport_error(exc, push_tracker):
        raise
      if (
          _grpc_aio_lib is not None
          and isinstance(exc, _grpc_aio_lib.AioRpcError)
          and raised is exc
      ):
        detail = f"{exc.code().name} ({exc.details()})"
      else:
        detail = str(raised)
      raise TransientTransportError(
          f"Transient transport error {operation} {self._host_port}: {detail}"
      ) from raised

  async def _ensure_async_channel(self) -> Any:
    """Ensures the async gRPC channel and stubs are bound to the active loop."""
    assert _grpc_aio_lib is not None
    self._raise_if_closed()
    current_loop = _running_loop()
    if (
        self._channel is None
        or self._channel_loop is not current_loop
        or (self._channel_loop is not None and self._channel_loop.is_closed())
    ):
      old_channel = self._channel
      self._channel = _grpc_aio_lib.insecure_channel(
          self._host_port,
          options=network._grpc_channel_options(self._max_message_bytes),  # pylint: disable=protected-access
      )
      self._channel_loop = current_loop
      self._rpc = self._make_rpc(self._channel)
      self._get_bulk_port_rpc = self._make_get_bulk_port_rpc(self._channel)
      self._dispatch_rpc = self._channel.stream_unary(
          "/tunix.ExecutionService/DispatchTask",
          request_serializer=lambda b: b,
          response_deserializer=cloudpickle.loads,  # pylint: disable=g-unsafe-pickle-load
      )
      self._poll_rpc = self._channel.unary_stream(
          "/tunix.ExecutionService/PollResponses",
          request_serializer=cloudpickle.dumps,
          response_deserializer=lambda b: b,
      )
      if old_channel is not None:
        try:
          await old_channel.close()
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      self._raise_if_closed()
    return self._channel

  async def _execute_rpc(
      self,
      rpc: Any,
      get_bulk_port_rpc: Any,
      method_name: Optional[str],
      args: Sequence[Any],
      kwargs: Dict[str, Any],
  ) -> Any:
    """Streams an ExecutionRequest over `rpc` and unwraps the ExecutionResponse."""
    request = ExecutionRequest(
        method_name=method_name, args=args, kwargs=kwargs
    )
    push_tracker = network._BulkPushTracker()  # pylint: disable=protected-access
    send_lock = self._get_send_lock()
    await send_lock.acquire()
    lock_released = False

    def _release_send_lock() -> None:
      nonlocal lock_released
      if not lock_released:
        lock_released = True
        send_lock.release()

    raw_chunks: Optional[AsyncIterator[bytes]] = None
    try:
      self._raise_if_closed()
      bulk_port, raw_chunks = await self._prepare_request_chunks(
          request,
          get_bulk_port_rpc,
          push_tracker=push_tracker,
          need_port_for_response=True,
      )

      async def _locked_chunks() -> AsyncIterator[bytes]:
        assert raw_chunks is not None
        try:
          async for chunk in raw_chunks:
            yield chunk
        finally:
          aclose = getattr(raw_chunks, "aclose", None)
          if aclose is not None:
            with contextlib.suppress(Exception):
              await aclose()
          _release_send_lock()

      call_kwargs: Dict[str, Any] = {"timeout": self._rpc_timeout_s}
      metadata = self._call_metadata(bulk=bulk_port > 0)
      if metadata:
        call_kwargs["metadata"] = metadata
      self._raise_if_closed()
      call = rpc(_locked_chunks(), **call_kwargs)
      try:
        response = await ExecutionResponse.deserialize_async_chunks(
            call,
            bulk_hosts=self._active_bulk_hosts,
            seen_bulk_targets=self._seen_bulk_targets,
        )
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        await self._cancel_and_close_request_stream(call, raw_chunks)
        self._handle_rpc_exception(exc, push_tracker)
      self._check_post_rpc_push_tracker(push_tracker)
      assert response is not None
      return response.unwrap()
    finally:
      if raw_chunks is not None and not lock_released:
        aclose = getattr(raw_chunks, "aclose", None)
        if aclose is not None:
          with contextlib.suppress(Exception):
            await aclose()
      _release_send_lock()

  def submit(self, method_name: Optional[str] = None, *args, **kwargs) -> Any:
    """Blocking gRPC invocation; safe to call repeatedly.

    Runs on a persistent background event loop owned by this handle, so repeated
    calls reuse a single channel rather than establishing a new one each time.
    Cannot be called from within a running event loop (use asubmit()).
    """
    if _running_loop() is not None:
      raise RuntimeError(
          "GrpcRemoteActorHandle.submit() is blocking and cannot be called from"
          " a running event loop; use asubmit() instead."
      )
    with self._sync_lock:
      self._raise_if_closed()
      loop = self._ensure_sync_loop_locked()
      coro = self._invoke_on_sync_loop(method_name, args, kwargs)
      try:
        future = asyncio.run_coroutine_threadsafe(coro, loop)
      except BaseException:
        coro.close()
        raise
    return future.result()

  def _ensure_sync_loop_locked(self) -> asyncio.AbstractEventLoop:
    """Lazily starts (once) the background loop used by blocking submit()."""
    if self._sync_loop is None:
      self._sync_loop = asyncio.new_event_loop()
      self._sync_thread = threading.Thread(
          target=self._sync_loop.run_forever,
          name=f"grpc-submit-{self._host_port}",
          daemon=True,
      )
      self._sync_thread.start()
    return self._sync_loop

  async def _invoke_on_sync_loop(
      self,
      method_name: Optional[str],
      args: Sequence[Any],
      kwargs: Dict[str, Any],
  ) -> Any:
    assert _grpc_aio_lib is not None
    with self._sync_lock:
      self._raise_if_closed()
      if self._sync_rpc is None:
        self._sync_channel = _grpc_aio_lib.insecure_channel(
            self._host_port,
            options=network._grpc_channel_options(self._max_message_bytes),  # pylint: disable=protected-access
        )
        self._sync_rpc = self._make_rpc(self._sync_channel)
        self._sync_get_bulk_port_rpc = self._make_get_bulk_port_rpc(
            self._sync_channel
        )
      rpc = self._sync_rpc
      get_bulk_port_rpc = self._sync_get_bulk_port_rpc
    return await self._execute_rpc(
        rpc, get_bulk_port_rpc, method_name, args, kwargs
    )

  async def asubmit(
      self, method_name: Optional[str] = None, *args, **kwargs
  ) -> Any:
    """Asynchronously invokes remote method over gRPC."""
    await self._ensure_async_channel()
    rpc = self._rpc
    get_bulk_port_rpc = self._get_bulk_port_rpc
    if rpc is None:
      raise ClosedActorError(
          f"GrpcRemoteActorHandle to {self._host_port} is closed."
      )
    return await self._execute_rpc(
        rpc, get_bulk_port_rpc, method_name, args, kwargs
    )

  async def dispatch_task(
      self,
      request_id: Optional[str] = None,
      method_name: Optional[str] = None,
      *args,
      **kwargs,
  ) -> str:
    """Asynchronously dispatches task request on remote server, returning task ACK ID."""
    await self._ensure_async_channel()
    # Bind the stubs before the next `await`: a concurrent `close()` (e.g. a
    # mid-run eviction) resets them to `None`, and calling `None` would raise a
    # `TypeError` that `TaskSession` treats as a non-retryable caller error.
    dispatch_rpc = self._dispatch_rpc
    get_bulk_port_rpc = self._get_bulk_port_rpc
    if dispatch_rpc is None:
      raise ClosedActorError(
          f"GrpcRemoteActorHandle to {self._host_port} is closed."
      )
    request = ExecutionRequest(
        request_id=request_id, method_name=method_name, args=args, kwargs=kwargs
    )
    push_tracker = network._BulkPushTracker()  # pylint: disable=protected-access
    _, chunks = await self._prepare_request_chunks(
        request,
        get_bulk_port_rpc,
        push_tracker=push_tracker,
        need_port_for_response=False,
    )
    call_kwargs: Dict[str, Any] = {"timeout": self._rpc_timeout_s}
    metadata = self._call_metadata(bulk=False, include_instance_id=True)
    if metadata:
      call_kwargs["metadata"] = metadata
    call: Any = None
    try:
      self._raise_if_closed()
      call = dispatch_rpc(chunks, **call_kwargs)
      result = await call
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      await self._cancel_and_close_request_stream(call, chunks)
      self._raise_session_rpc_error(exc, "dispatching to", push_tracker)
    finally:
      aclose = getattr(chunks, "aclose", None)
      if aclose is not None:
        with contextlib.suppress(Exception):
          await aclose()
    self._check_post_rpc_push_tracker(push_tracker)
    return result

  async def poll_responses(
      self, timeout_s: float = LONG_POLL_TIMEOUT_S
  ) -> Optional[ExecutionResponse]:
    """Long-polls the server for the next completed response (with poll ACK)."""
    await self._ensure_async_channel()
    # Bind the stubs before the next `await`; see `dispatch_task`.
    poll_rpc = self._poll_rpc
    get_bulk_port_rpc = self._get_bulk_port_rpc
    if poll_rpc is None:
      raise ClosedActorError(
          f"GrpcRemoteActorHandle to {self._host_port} is closed."
      )
    bulk_port = await self._ensure_bulk_port(get_bulk_port_rpc)
    call_kwargs: Dict[str, Any] = {"timeout": self._rpc_timeout_s}
    metadata = self._call_metadata(
        bulk=bulk_port > 0, include_ack=False, include_instance_id=True
    )
    if metadata:
      call_kwargs["metadata"] = metadata
    self._raise_if_closed()
    call = poll_rpc(
        (timeout_s, self._client_id, self._last_ack_id), **call_kwargs
    )
    try:
      response = await ExecutionResponse.deserialize_async_chunks(
          call,
          allow_empty=True,
          bulk_hosts=self._active_bulk_hosts,
          seen_bulk_targets=self._seen_bulk_targets,
      )
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      if isinstance(exc, network._BulkTransportError) and hasattr(  # pylint: disable=protected-access
          call, "cancel"
      ):
        call.cancel()
      self._raise_session_rpc_error(exc, "polling")
    if response is not None and response.ack_id is not None:
      self._last_ack_id = response.ack_id
    return response

  async def close(self) -> None:
    with self._sync_lock:
      self._closed = True
      sync_loop = self._sync_loop
      sync_thread = self._sync_thread
      sync_channel = self._sync_channel
      self._sync_loop = None
      self._sync_thread = None
      self._sync_channel = None
      self._sync_rpc = None
      self._sync_get_bulk_port_rpc = None
    loop = _running_loop()
    if loop is not None:
      active_task = self._get_active_resolve_task(loop)
      if active_task is not None:
        active_task.cancel()
    self._invalidate_bulk_port()
    self._seen_bulk_targets.clear()
    if self._channel is not None:
      # TODO(b/577214994): When `close()` runs on another thread (e.g. a
      # displaced handle closed from the discovery server thread) while
      # `self._channel_loop` is still running, schedule the `_resolve_task`
      # cancellation and `channel.close()` onto `self._channel_loop` via
      # `asyncio.run_coroutine_threadsafe` instead of the current loop.
      # `self._channel` is lazily created on the caller's event loop (e.g.
      # `RLProgram.run()`), which is typically already closed by the time
      # `WorkerRegistry.close()` runs on a fresh shutdown loop. Calling
      # `channel.close()` releases the underlying C-core channel so the
      # interpreter does not hang at exit, while ignoring cross-loop poller
      # cleanup errors so shutdown can proceed to `_sync_loop` teardown.
      try:
        await self._channel.close()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      self._channel = None
      self._channel_loop = None
      self._rpc = None
      self._get_bulk_port_rpc = None
      self._dispatch_rpc = None
      self._poll_rpc = None
    if sync_loop is not None:

      async def _close_sync_channel() -> None:
        current = asyncio.current_task()
        pending = [
            task
            for task in asyncio.all_tasks(sync_loop)
            if task is not current and not task.done()
        ]
        for task in pending:
          task.cancel()
        if sync_channel is not None:
          # Still drain the cancelled tasks below if closing the channel fails.
          with contextlib.suppress(Exception):
            await sync_channel.close()
        if pending:
          await asyncio.gather(*pending, return_exceptions=True)
          # Let `_chain_future` done-callbacks scheduled via `call_soon` settle
          # each caller's `concurrent.futures.Future` before the loop stops.
          await asyncio.sleep(0)

      try:
        # `shield` keeps a cancelled `close()` (e.g. a background `sync_close()`
        # task whose loop is exiting) from cancelling the teardown itself.
        await asyncio.shield(
            asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    _close_sync_channel(), sync_loop
                )
            )
        )
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      finally:
        # Runs even if `close()` is cancelled, so the loop and thread exit.
        sync_loop.call_soon_threadsafe(sync_loop.stop)
      if sync_thread is not None:
        await asyncio.get_running_loop().run_in_executor(
            None, sync_thread.join, 5
        )
        if sync_thread.is_alive():
          logging.warning(
              "Background sync thread '%s' failed to join within 5 seconds. "
              "This may lead to leaked thread resources.",
              sync_thread.name,
          )
        else:
          sync_loop.close()
    with self._send_locks_guard:
      self._send_locks.clear()


class InProcessActorHandle(ActorHandle):
  """ActorHandle bridging calls directly to an in-process RemoteExecutionServer."""

  def __init__(
      self,
      server: RemoteExecutionServer,
      *,
      expected_instance_id: Optional[str] = None,
  ):
    self.server = server
    self._expected_instance_id = expected_instance_id or None

  def submit(self, method_name: Optional[str] = None, *args, **kwargs) -> Any:
    """Executes method synchronously or raises runtime error if coroutine required."""
    request = ExecutionRequest(
        method_name=method_name, args=args, kwargs=kwargs
    )
    target_name = method_name or "__call__"
    method = getattr(self.server.bound_instance, target_name, None)
    if method and inspect.iscoroutinefunction(method):
      try:
        loop = asyncio.get_running_loop()
        if loop.is_running():
          raise RuntimeError(
              "InProcessActorHandle.submit() cannot be called from a running "
              "async event loop for coroutine methods. Use asubmit() instead."
          )
      except RuntimeError as e:
        if "submit() cannot be called" in str(e):
          raise
      response = asyncio.run(self.server.execute_request(request))
      return response.unwrap()

    response = self.server.execute_sync_request(request)
    return response.unwrap()

  async def asubmit(
      self, method_name: Optional[str] = None, *args, **kwargs
  ) -> Any:
    """Executes method asynchronously over in-process server."""
    request = ExecutionRequest(
        method_name=method_name, args=args, kwargs=kwargs
    )
    return await self._run_async(request)

  async def dispatch_task(
      self,
      request_id: Optional[str] = None,
      method_name: Optional[str] = None,
      *args,
      **kwargs,
  ) -> str:
    """Dispatches task execution asynchronously on bound server and returns task ACK ID."""
    request = ExecutionRequest(
        request_id=request_id, method_name=method_name, args=args, kwargs=kwargs
    )
    return await self.server.dispatch_task(
        request, expected_instance_id=self._expected_instance_id
    )

  async def poll_responses(
      self, timeout_s: float = LONG_POLL_TIMEOUT_S
  ) -> Optional[ExecutionResponse]:
    """Long-polls bound server's response queue for completed results."""
    return await self.server.poll_response(
        timeout_s=timeout_s, expected_instance_id=self._expected_instance_id
    )

  async def _run_async(self, request: ExecutionRequest) -> Any:
    response = await self.server.execute_request(request)
    return response.unwrap()


def remote(
    cls_or_func: Optional[Any] = None,
    *,
    transport: str = "inprocess",
    address: Optional[str] = None,
) -> Any:
  """Decorator turning classes/functions into Actor factories (like @ray.remote).

  Args:
    cls_or_func: Positional target class or function when decorated without
      parentheses (e.g. `@remote class Foo:`). When called as
      `@remote("grpc://...")`, this receives the target URI string directly.
      When keyword arguments are used, this defaults to `None`.
    transport: Execution engine transport (`"inprocess"`, `"grpc"`, or
      `"stubby"`). Automatically inferred when `address` contains `"://"`.
    address: Optional explicit target URI string (e.g.
      `"grpc://localhost:50051"`).

  Returns:
    An `ActorFactory` class proxy (for decorated classes) or task wrapper
    (for decorated functions) exposing a `.remote(*args, **kwargs)` handle.

  Usage:
    # 1. Bare decorator (without parentheses): `cls_or_func` receives the class
    # or function directly (not a string and not None).
    @remote
    class BareWorker: ...
    handle = BareWorker.remote()

    @remote
    def standalone_task(x: int) -> int: ...
    handle = standalone_task.remote

    # 2. Positional string argument: `cls_or_func` receives the URI directly.
    # Dispatches to address="grpc://worker-pod:50051" and transport="grpc".
    @remote("grpc://worker-pod:50051")
    class RemoteWorker: ...
    handle = RemoteWorker.remote()

    # 3. Keyword arguments: `cls_or_func` is None. Returns `decorator` wrapper.
    @remote(transport="inprocess")
    class MyWorker: ...

    @remote(address="grpc://worker-pod:50051")
    class ExplicitWorker: ...

    # 4. Late address binding (dynamic pod discovery at runtime):
    @remote(transport="grpc")
    class DynamicWorker: ...
    handle = DynamicWorker.remote(address="grpc://allocated-pod-42:50051")
  """

  if isinstance(cls_or_func, str):
    address = cls_or_func
    cls_or_func = None

  if address and "://" in address and transport == "inprocess":
    transport = address.split("://")[0]

  def decorator(target: Any) -> Any:
    if inspect.isclass(target):

      class ActorFactory:

        @classmethod
        def remote(cls, *args, **kwargs) -> ActorHandle:
          if transport == "inprocess":
            instance = target(*args, **kwargs)
            server = InProcessRemoteExecutionServer(instance)
            return InProcessActorHandle(server)
          elif transport in ("grpc", "stubby"):
            target_addr = address or kwargs.pop(
                "address", f"{transport}://localhost:50051"
            )
            return ActorHandle.from_address(target_addr)
          else:
            raise ValueError(f"Unsupported transport: {transport}")

      ActorFactory.__name__ = target.__name__
      ActorFactory.__doc__ = target.__doc__
      return ActorFactory
    elif inspect.isfunction(target) or inspect.ismethod(target):
      if transport != "inprocess":
        raise NotImplementedError(
            f"Remote execution over transport='{transport}' is not yet "
            "supported for standalone functions. @remote over gRPC/stubby "
            "currently requires decorating a class (e.g. @remote class "
            "MyWorker: ...)."
        )

      def remote_func(*args, **kwargs) -> Any:
        if inspect.iscoroutinefunction(target):

          class _FunctionContainer:

            async def execute(self, *f_args, **f_kwargs):
              return await target(*f_args, **f_kwargs)

        else:

          class _FunctionContainer:

            def execute(self, *f_args, **f_kwargs):
              return target(*f_args, **f_kwargs)

        server = InProcessRemoteExecutionServer(_FunctionContainer())
        handle = InProcessActorHandle(server)
        if inspect.iscoroutinefunction(target):
          try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
              return handle.asubmit("execute", *args, **kwargs)
          except RuntimeError:
            pass
        return handle.submit("execute", *args, **kwargs)

      remote_func.remote = remote_func  # pyrefly: ignore[missing-attribute]
      return remote_func
    else:
      raise TypeError(
          f"@remote expects a class or function, got {type(target)}"
      )

  if cls_or_func is None:
    return decorator
  return decorator(cls_or_func)
