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

"""Minimal multiplexed asyncio TCP RPC for the standalone RL driver.

Frames are `[4-byte big-endian length][optional 32-byte HMAC-SHA256][payload]`
on a single persistent TCP connection per client. Concurrent callers multiplex
via monotonically increasing `request_id`s. Payloads are authenticated via
HMAC-SHA256 when `auth_token` is configured and deserialized through a
restricted `pickle.Unpickler` allowlisting only expected DTO and NumPy types.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
import hashlib
import hmac
import inspect
import io
import os
import pickle
import struct
import time
from typing import Any

from absl import logging

RPC_AUTH_TOKEN_ENV = "STANDALONE_RL_RPC_TOKEN"

_HEADER = struct.Struct("!I")
_HMAC_LEN = hashlib.sha256().digest_size
_DEFAULT_MAX_FRAME_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap.
_DEFAULT_MAX_CONNECTIONS = 64
_DEFAULT_MAX_CONCURRENT_CALLS = 1024
_DEFAULT_FRAME_READ_TIMEOUT_S = 300.0
_MSG_REQ = 0
_MSG_OK = 1
_MSG_ERR = 2

RpcHandler = Callable[..., Awaitable[Any] | Any]

_ALLOWED_BUILTINS = frozenset({
    "bool",
    "bytearray",
    "bytes",
    "complex",
    "dict",
    "float",
    "frozenset",
    "int",
    "list",
    "object",
    "range",
    "set",
    "slice",
    "str",
    "tuple",
    "KeyError",
    "RuntimeError",
    "TimeoutError",
    "TypeError",
    "ValueError",
})

_ALLOWED_STDLIB_CLASSES: dict[str, frozenset[str]] = {
    "codecs": frozenset({"encode"}),
    "collections": frozenset({"OrderedDict", "defaultdict", "deque"}),
    "copyreg": frozenset({"_reconstructor"}),
    "pathlib": frozenset({"PosixPath", "PurePosixPath"}),
    "uuid": frozenset({"UUID"}),
}

_ALLOWED_NUMPY_MODULES = frozenset({
    "numpy",
    "numpy.core.multiarray",
    "numpy._core.multiarray",
    "numpy.core.numeric",
    "numpy._core.numeric",
    "numpy.dtypes",
})

_ALLOWED_NUMPY_NAMES = frozenset({
    "_frombuffer",
    "_reconstruct",
    "bool_",
    "dtype",
    "float16",
    "float32",
    "float64",
    "generic",
    "int8",
    "int16",
    "int32",
    "int64",
    "ndarray",
    "number",
    "scalar",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
})

_ALLOWED_TUNIX_MODULE_PREFIXES = (
    "tunix.common.",
    "tunix.experimental.standalone_rl.",
    "tunix.rl.agentic.agents.",
    "tunix.rl.common.",
    "tunix.rl.rollout.",
    "tunix.rl.weight_sync.",
    "tunix.trajectory.",
)


def auth_token_from_env() -> bytes | None:
  """Reads the optional shared RPC auth token from `RPC_AUTH_TOKEN_ENV`."""
  raw = os.environ.get(RPC_AUTH_TOKEN_ENV, "").strip()
  return raw.encode("utf-8") if raw else None


def _normalize_auth_token(auth_token: bytes | str | None) -> bytes | None:
  if auth_token is None:
    return None
  if isinstance(auth_token, str):
    return auth_token.encode("utf-8") if auth_token else None
  return auth_token or None


class _RestrictedUnpickler(pickle.Unpickler):  # pylint: disable=g-unsafe-pickle-load
  """Unpickler restricted to safe builtins, NumPy arrays, and Tunix DTOs."""

  def find_class(self, module: str, name: str) -> Any:
    if module == "builtins" and name in _ALLOWED_BUILTINS:
      return super().find_class(module, name)
    allowed_stdlib = _ALLOWED_STDLIB_CLASSES.get(module)
    if allowed_stdlib is not None and name in allowed_stdlib:
      return super().find_class(module, name)
    if module in _ALLOWED_NUMPY_MODULES and (
        name in _ALLOWED_NUMPY_NAMES or name.endswith("DType")
    ):
      return super().find_class(module, name)
    if module == "ml_dtypes" and name in {
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
    }:
      return super().find_class(module, name)
    if any(module.startswith(p) for p in _ALLOWED_TUNIX_MODULE_PREFIXES):
      if not name.startswith("_"):
        return super().find_class(module, name)
    raise pickle.UnpicklingError(
        f"Disallowed class in RPC payload: {module}.{name}"
    )


def _restricted_loads(payload: bytes) -> Any:
  return _RestrictedUnpickler(io.BytesIO(payload)).load()


class RpcRemoteError(RuntimeError):
  """Raised on the client when a remote RPC handler fails."""

  def __init__(self, method: str, exc_type: str, message: str) -> None:
    super().__init__(f"RPC {method!r} failed remotely ({exc_type}): {message}")
    self.method = method
    self.exc_type = exc_type
    self.remote_message = message


def _parse_address(address: str) -> tuple[str, int]:
  host, sep, port_str = address.rpartition(":")
  if not sep or not host:
    raise ValueError(f"Expected 'host:port' address, got {address!r}.")
  port = int(port_str)
  if port <= 0 or port > 65535:
    raise ValueError(f"Port out of range in address {address!r}.")
  return host.strip("[]"), port


async def _write_frame(
    writer: asyncio.StreamWriter,
    lock: asyncio.Lock,
    obj: object,
    *,
    auth_token: bytes | None = None,
    max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
) -> None:
  """Serializes and writes one length-prefixed (optionally signed) frame."""
  data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
  if len(data) > max_frame_bytes:
    raise ValueError(
        f"RPC frame size {len(data)} exceeds limit {max_frame_bytes}."
    )
  tag = (
      hmac.new(auth_token, data, hashlib.sha256).digest()
      if auth_token is not None
      else b""
  )
  async with lock:
    writer.write(_HEADER.pack(len(data)) + tag + data)
    await writer.drain()


async def _read_frame(
    reader: asyncio.StreamReader,
    *,
    auth_token: bytes | None = None,
    max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
    frame_timeout_s: float | None = None,
) -> Any:
  """Reads, verifies, and deserializes one length-prefixed RPC frame."""
  header = await reader.readexactly(_HEADER.size)
  (length,) = _HEADER.unpack(header)
  if length > max_frame_bytes:
    raise ValueError(
        f"Incoming RPC frame size {length} exceeds limit {max_frame_bytes}."
    )
  expected_bytes = length + (_HMAC_LEN if auth_token is not None else 0)
  read_coro = reader.readexactly(expected_bytes)
  raw = (
      await asyncio.wait_for(read_coro, timeout=frame_timeout_s)
      if frame_timeout_s is not None
      else await read_coro
  )
  if auth_token is not None:
    received_tag = raw[:_HMAC_LEN]
    payload = raw[_HMAC_LEN:]
    expected_tag = hmac.new(auth_token, payload, hashlib.sha256).digest()
    if not hmac.compare_digest(expected_tag, received_tag):
      raise PermissionError("RPC frame HMAC authentication failed.")
  else:
    payload = raw
  return _restricted_loads(payload)


class RpcServer:
  """Asyncio TCP server dispatching named RPC methods concurrently."""

  def __init__(
      self,
      handlers: Mapping[str, RpcHandler],
      *,
      host: str = "0.0.0.0",
      port: int = 20001,
      auth_token: bytes | str | None = None,
      max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
      max_connections: int = _DEFAULT_MAX_CONNECTIONS,
      max_concurrent_calls: int = _DEFAULT_MAX_CONCURRENT_CALLS,
      frame_read_timeout_s: float = _DEFAULT_FRAME_READ_TIMEOUT_S,
  ) -> None:
    if not handlers:
      raise ValueError("RpcServer requires at least one handler.")
    if max_connections <= 0:
      raise ValueError(f"max_connections must be > 0, got {max_connections}.")
    if max_concurrent_calls <= 0:
      raise ValueError(
          f"max_concurrent_calls must be > 0, got {max_concurrent_calls}."
      )
    self._handlers: dict[str, RpcHandler] = dict(handlers)
    self._host = host
    self._port = port
    self._auth_token = _normalize_auth_token(auth_token)
    self._max_frame_bytes = max_frame_bytes
    self._max_connections = max_connections
    self._call_semaphore = asyncio.Semaphore(max_concurrent_calls)
    self._frame_read_timeout_s = frame_read_timeout_s
    self._server: asyncio.Server | None = None
    self._active_tasks: set[asyncio.Task[None]] = set()
    self._writers: set[asyncio.StreamWriter] = set()

  @property
  def port(self) -> int:
    if self._server is None or not self._server.sockets:
      return self._port
    return int(self._server.sockets[0].getsockname()[1])

  async def start(self) -> None:
    self._server = await asyncio.start_server(
        self._handle_client, self._host, self._port
    )
    logging.info("RpcServer listening on %s:%d", self._host, self.port)

  async def close(self) -> None:
    """Closes the server, disconnects clients, and cancels active RPC tasks."""
    if self._server is not None:
      self._server.close()
    for writer in list(self._writers):
      writer.close()
    for task in list(self._active_tasks):
      task.cancel()
    if self._active_tasks:
      await asyncio.gather(*self._active_tasks, return_exceptions=True)
      self._active_tasks.clear()
    if self._server is not None:
      await self._server.wait_closed()
      self._server = None

  async def serve_forever(self) -> None:
    if self._server is None:
      await self.start()
    assert self._server is not None
    async with self._server:
      await self._server.serve_forever()

  async def _handle_client(
      self,
      reader: asyncio.StreamReader,
      writer: asyncio.StreamWriter,
  ) -> None:
    """Serves multiplexed RPC requests on a single client TCP connection."""
    if len(self._writers) >= self._max_connections:
      logging.warning(
          "Rejecting RPC connection: active connections reached limit %d.",
          self._max_connections,
      )
      writer.close()
      try:
        await writer.wait_closed()
      except (ConnectionError, OSError):
        pass
      return

    write_lock = asyncio.Lock()
    conn_tasks: set[asyncio.Task[None]] = set()
    self._writers.add(writer)

    async def _run_call(
        req_id: int,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
      try:
        handler = self._handlers.get(method)
        if handler is None:
          raise KeyError(f"Unknown RPC method: {method!r}")
        result = handler(*args, **kwargs)
        if inspect.isawaitable(result):
          result = await result
        await _write_frame(
            writer,
            write_lock,
            (_MSG_OK, req_id, result),
            auth_token=self._auth_token,
            max_frame_bytes=self._max_frame_bytes,
        )
      except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.exception("RPC handler %r failed (req_id=%d)", method, req_id)
        try:
          await _write_frame(
              writer,
              write_lock,
              (_MSG_ERR, req_id, (type(exc).__name__, str(exc))),
              auth_token=self._auth_token,
              max_frame_bytes=self._max_frame_bytes,
          )
        except (ConnectionError, OSError):
          pass
      finally:
        self._call_semaphore.release()

    try:
      while True:
        msg_type, req_id, body = await _read_frame(
            reader,
            auth_token=self._auth_token,
            max_frame_bytes=self._max_frame_bytes,
            frame_timeout_s=self._frame_read_timeout_s,
        )
        if msg_type != _MSG_REQ:
          raise ValueError(f"Unexpected RPC message type {msg_type!r}.")
        method, args, kwargs = body
        await self._call_semaphore.acquire()
        try:
          task = asyncio.create_task(_run_call(req_id, method, args, kwargs))
        except BaseException:
          self._call_semaphore.release()
          raise
        conn_tasks.add(task)
        self._active_tasks.add(task)
        task.add_done_callback(conn_tasks.discard)
        task.add_done_callback(self._active_tasks.discard)
    except (
        asyncio.IncompleteReadError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
        PermissionError,
        ValueError,
        pickle.UnpicklingError,
    ) as exc:
      if not isinstance(exc, (asyncio.IncompleteReadError, ConnectionError)):
        logging.warning("Closing RPC client connection: %s", exc)
    finally:
      for task in list(conn_tasks):
        task.cancel()
      if conn_tasks:
        await asyncio.gather(*conn_tasks, return_exceptions=True)
      self._writers.discard(writer)
      writer.close()
      try:
        await writer.wait_closed()
      except (ConnectionError, OSError):
        pass


class RpcClient:
  """Persistent multiplexed asyncio RPC client."""

  def __init__(
      self,
      address: str,
      *,
      default_timeout_s: float = 3600.0,
      auth_token: bytes | str | None = None,
      max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
      frame_read_timeout_s: float = _DEFAULT_FRAME_READ_TIMEOUT_S,
  ) -> None:
    self._address = address
    self._host, self._port = _parse_address(address)
    self._default_timeout_s = default_timeout_s
    self._auth_token = _normalize_auth_token(auth_token)
    self._max_frame_bytes = max_frame_bytes
    self._frame_read_timeout_s = frame_read_timeout_s
    self._reader: asyncio.StreamReader | None = None
    self._writer: asyncio.StreamWriter | None = None
    self._write_lock = asyncio.Lock()
    self._connect_lock = asyncio.Lock()
    self._reader_task: asyncio.Task[None] | None = None
    self._pending: dict[int, tuple[str, asyncio.Future[Any]]] = {}
    self._next_req_id = 0

  @property
  def address(self) -> str:
    return self._address

  async def connect(self, *, timeout_s: float = 600.0) -> None:
    """Connects to the server, retrying DNS/refused errors until timeout."""
    deadline = time.monotonic() + timeout_s
    attempt = 0
    while True:
      try:
        await self._ensure_connected()
        return
      except (OSError, asyncio.TimeoutError) as exc:
        attempt += 1
        if time.monotonic() >= deadline:
          raise TimeoutError(
              f"Timed out connecting to RPC server {self._address} after"
              f" {timeout_s:.1f}s (last error: {exc})."
          ) from exc
        if attempt == 1 or attempt % 10 == 0:
          logging.info(
              "Waiting for RPC server %s (attempt %d: %s)...",
              self._address,
              attempt,
              exc,
          )
        await asyncio.sleep(min(2.0, 0.25 * attempt))

  async def _ensure_connected(self) -> None:
    """Opens or re-opens the persistent TCP connection if disconnected."""
    async with self._connect_lock:
      if (
          self._writer is not None
          and not self._writer.is_closing()
          and self._reader_task is not None
          and not self._reader_task.done()
      ):
        return
      if self._writer is not None:
        self._writer.close()
        self._writer = None
      self._reader = None
      reader, writer = await asyncio.open_connection(self._host, self._port)
      self._reader = reader
      self._writer = writer
      self._reader_task = asyncio.create_task(self._read_loop(reader, writer))

  async def _read_loop(
      self,
      reader: asyncio.StreamReader,
      writer: asyncio.StreamWriter,
  ) -> None:
    """Reads RPC replies from the server and resolves pending call futures."""
    try:
      while True:
        msg_type, req_id, payload = await _read_frame(
            reader,
            auth_token=self._auth_token,
            max_frame_bytes=self._max_frame_bytes,
            frame_timeout_s=self._frame_read_timeout_s,
        )
        entry = self._pending.pop(req_id, None)
        if entry is None:
          continue
        method, fut = entry
        if fut.done():
          continue
        if msg_type == _MSG_OK:
          fut.set_result(payload)
        elif msg_type == _MSG_ERR:
          exc_type, message = payload
          fut.set_exception(RpcRemoteError(method, exc_type, message))
        else:
          fut.set_exception(
              RuntimeError(f"Unknown RPC reply type {msg_type!r}.")
          )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      self._fail_pending(
          ConnectionError(f"RPC connection to {self._address} lost: {exc}")
      )
    finally:
      if self._writer is writer:
        self._writer = None
      if self._reader is reader:
        self._reader = None
      writer.close()
      self._fail_pending(
          ConnectionError(f"RPC connection to {self._address} closed.")
      )

  def _fail_pending(self, exc: Exception) -> None:
    for _, fut in list(self._pending.values()):
      if not fut.done():
        fut.set_exception(exc)
    self._pending.clear()

  async def call(
      self,
      method: str,
      *args: Any,
      timeout_s: float | None = None,
      **kwargs: Any,
  ) -> Any:
    """Invokes `method` remotely and awaits its reply."""
    await self._ensure_connected()
    assert self._writer is not None
    self._next_req_id += 1
    req_id = self._next_req_id
    fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    self._pending[req_id] = (method, fut)
    try:
      await _write_frame(
          self._writer,
          self._write_lock,
          (_MSG_REQ, req_id, (method, args, kwargs)),
          auth_token=self._auth_token,
          max_frame_bytes=self._max_frame_bytes,
      )
      effective_timeout = (
          self._default_timeout_s if timeout_s is None else timeout_s
      )
      return await asyncio.wait_for(fut, timeout=effective_timeout)
    except BaseException:
      self._pending.pop(req_id, None)
      raise

  async def close(self) -> None:
    """Stops the reader task, closes the socket, and fails pending calls."""
    if self._reader_task is not None:
      self._reader_task.cancel()
      await asyncio.gather(self._reader_task, return_exceptions=True)
      self._reader_task = None
    if self._writer is not None:
      self._writer.close()
      try:
        await self._writer.wait_closed()
      except (ConnectionError, OSError):
        pass
      self._writer = None
    self._reader = None
    self._fail_pending(ConnectionError("RpcClient closed."))
