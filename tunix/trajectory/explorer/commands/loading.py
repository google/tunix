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

"""Loads the trajectories that the subcommands read, a chunk at a time."""

from collections.abc import Iterator, Sequence
from typing import Any

from tunix.trajectory import store
from tunix.trajectory import trajectory as trajectory_lib

# How many trajectories are loaded at a time, so that a subcommand that reads
# the whole run holds only this many in memory.
CHUNK_SIZE = 64


def load_trajectories(
    reader: store.TrajectoryReader, trajectory_ids: Sequence[str]
) -> Iterator[trajectory_lib.Trajectory[Any]]:
  """Yields the trajectories `trajectory_ids`, loading `CHUNK_SIZE` at a time.

  Args:
    reader: The trajectory store reader backend.
    trajectory_ids: The IDs of the trajectories to load, in the order to yield
      them.
  """
  for start in range(0, len(trajectory_ids), CHUNK_SIZE):
    chunk = trajectory_ids[start : start + CHUNK_SIZE]
    yield from reader.get_trajectories(chunk).values()
