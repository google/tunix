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

"""Stdlib-only telemetry fakes for trajectory unit tests."""

import collections
from collections.abc import Iterator
import contextlib
import threading


class RecordingTelemetry:
  """Thread-safe in-memory `StoreTelemetry` fake for trajectory unit tests."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self.caller_ops: collections.Counter[str] = collections.Counter()
    self.write_count: int = 0
    self.lost_tasks: collections.Counter[str] = collections.Counter()
    self.tasks_written: int = 0
    self.bytes_written: collections.Counter[str] = collections.Counter()
    self.closed: int = 0

  @contextlib.contextmanager
  def track_caller_stall(self, op: str) -> Iterator[None]:
    try:
      yield
    finally:
      with self._lock:
        self.caller_ops[op] += 1

  @contextlib.contextmanager
  def track_write(self) -> Iterator[None]:
    try:
      yield
    finally:
      with self._lock:
        self.write_count += 1

  def record_lost_tasks(self, reason: str, count: int = 1) -> None:
    with self._lock:
      self.lost_tasks[reason] += count

  def record_tasks_written(self, count: int = 1) -> None:
    with self._lock:
      self.tasks_written += count

  def record_bytes_written(self, record_type: str, num_bytes: int) -> None:
    with self._lock:
      self.bytes_written[record_type] += num_bytes

  def close(self) -> None:
    with self._lock:
      self.closed += 1
