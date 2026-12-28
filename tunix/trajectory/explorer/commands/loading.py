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
import sys
from typing import Any

from tunix.trajectory import client as trajectory_client
from tunix.trajectory import trajectory as trajectory_lib

# How many trajectories are loaded at a time, so that a subcommand that reads
# the whole run holds only this many in memory.
CHUNK_SIZE = 64

# How many trajectory IDs a warning names before it only counts the rest.
_MAX_LISTED_IDS = 10


def load_trajectories(
    reader: trajectory_client.TrajectoryReader, trajectory_ids: Sequence[str]
) -> Iterator[trajectory_lib.Trajectory[Any]]:
  """Yields the trajectories `trajectory_ids`, loading `CHUNK_SIZE` at a time.

  Each chunk takes one tolerant read (`strict=False`), keeping incomplete
  trajectories up to their last readable step (without status or reward). Once
  all chunks have been yielded, a warning on stderr names the incomplete ones.

  Args:
    reader: The trajectory store reader backend.
    trajectory_ids: The IDs of the trajectories to load, in the order to yield
      them.

  Raises:
    trajectory_client.TrajectoryNotFoundError: If the store does not hold a
      trajectory of `trajectory_ids`.
    pydantic.ValidationError: If a trajectory cannot be read even in part, for
      instance because its metadata is corrupt.
  """
  partial: list[str] = []
  for start in range(0, len(trajectory_ids), CHUNK_SIZE):
    chunk = trajectory_ids[start : start + CHUNK_SIZE]
    loaded = reader.get_trajectories(chunk, strict=False)
    partial.extend(tid for tid, traj in loaded.items() if traj.is_incomplete)
    yield from loaded.values()
    del loaded  # Frees this chunk before the next one loads.
  warn_incomplete(partial)


def warn_incomplete(trajectory_ids: Sequence[str]) -> None:
  """Prints a warning on stderr that names trajectories read only in part.

  Prints nothing if `trajectory_ids` is empty.

  Args:
    trajectory_ids: The IDs of the trajectories with `is_incomplete` set, in the
      order to name them.
  """
  if not trajectory_ids:
    return
  count = len(trajectory_ids)
  names = ", ".join(trajectory_ids[:_MAX_LISTED_IDS])
  if count > _MAX_LISTED_IDS:
    names += f", and {count - _MAX_LISTED_IDS} more"
  print(
      f"trajectory-explore: warning: {count}"
      f" {'trajectory' if count == 1 else 'trajectories'} incomplete in the"
      f" store, read only in part: {names}",
      file=sys.stderr,
  )
