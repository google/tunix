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

"""Stdlib-only telemetry protocol and factory hook for Trajectory Store."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import functools
import threading
from typing import Any, ContextManager, Protocol, TypeVar

_FnT = TypeVar("_FnT", bound=Callable[..., Any])
_NOOP_CONTEXT: ContextManager[None] = contextlib.nullcontext()


class StoreTelemetry(Protocol):
  """Telemetry interface implemented by external adapters (for example OTel)."""

  def track_caller_stall(self, op: str) -> ContextManager[None]:
    """Times a caller-thread store operation (`enqueue`/`flush`/`read`/`close`)."""

  def track_write(self) -> ContextManager[None]:
    """Times one background writer batch execution."""

  def record_lost_tasks(self, reason: str, count: int = 1) -> None:
    """Records tasks dropped on `queue_full`, `write_error`, or `close_timeout`."""

  def record_tasks_written(self, count: int = 1) -> None:
    """Records tasks successfully persisted by the background writer."""

  def record_bytes_written(self, record_type: str, num_bytes: int) -> None:
    """Records serialized payload bytes written for `record_type`."""

  def close(self) -> None:
    """Releases any process-level scrape callbacks registered by this emitter."""


class _NoOpStoreTelemetry:
  """Zero-overhead default telemetry implementation when no adapter is wired."""

  def track_caller_stall(self, op: str) -> ContextManager[None]:
    del op
    return _NOOP_CONTEXT

  def track_write(self) -> ContextManager[None]:
    return _NOOP_CONTEXT

  def record_lost_tasks(self, reason: str, count: int = 1) -> None:
    del reason, count

  def record_tasks_written(self, count: int = 1) -> None:
    del count

  def record_bytes_written(self, record_type: str, num_bytes: int) -> None:
    del record_type, num_bytes

  def close(self) -> None:
    pass


NOOP_TELEMETRY: StoreTelemetry = _NoOpStoreTelemetry()

StoreTelemetryFactory = Callable[[str, Callable[[], int]], StoreTelemetry]

_FACTORY_LOCK = threading.Lock()
_telemetry_factory: StoreTelemetryFactory | None = None


def set_telemetry_factory(factory: StoreTelemetryFactory | None) -> None:
  """Registers (or clears) the process-wide `StoreTelemetry` factory."""
  global _telemetry_factory
  with _FACTORY_LOCK:
    _telemetry_factory = factory


def create_telemetry(
    backend: str | None,
    queue_depth_fn: Callable[[], int],
) -> StoreTelemetry:
  """Builds a `StoreTelemetry` via the registered factory, or returns no-op."""
  if backend is None:
    return NOOP_TELEMETRY
  with _FACTORY_LOCK:
    factory = _telemetry_factory
  if factory is None:
    return NOOP_TELEMETRY
  return factory(backend, queue_depth_fn)


def timed_store_call(op: str) -> Callable[[_FnT], _FnT]:
  """Times a `TrajectoryStore` method via `self._writer.telemetry`."""

  def decorator(fn: _FnT) -> _FnT:
    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
      with self._writer.telemetry.track_caller_stall(op):  # pylint: disable=protected-access
        return fn(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]

  return decorator
