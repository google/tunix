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

"""Testing and mock data utilities for Trajectory Explorer CLI commands."""

from collections.abc import Mapping, Sequence
import contextlib
import io
import json
from typing import Any

from tunix.trajectory import client as trajectory_client
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory.explorer.commands import base
from tunix.trajectory.explorer.diagnostics import schema_diagnostics


class TrackingReader(
    trajectory_client.TrajectoryReader[trajectory_lib.TrajectoryMetadata]
):
  """Tracks the trajectory IDs that each read method was asked for.

  Attributes:
    requested_ids: The IDs of each `get_trajectories` call.
    metadata_requests: The IDs of each `get_trajectories_metadata` call, None
      for a call that lists the whole run.
    metrics_requests: The IDs of each `get_trajectories_metrics` call, None for
      a call that reads the metrics of the whole run.
  """

  def __init__(self, delegate: trajectory_client.TrajectoryReader[Any]) -> None:
    self._delegate = delegate
    self.requested_ids: list[list[str]] = []
    self.metadata_requests: list[list[str] | None] = []
    self.metrics_requests: list[list[str] | None] = []

  def get_trajectories_metadata(
      self,
      trajectory_ids: Sequence[str] | None = None,
      *,
      ignore_missing: bool = False,
  ) -> dict[str, trajectory_lib.TrajectoryMetadata]:
    self.metadata_requests.append(
        None if trajectory_ids is None else list(trajectory_ids)
    )
    return self._delegate.get_trajectories_metadata(
        trajectory_ids, ignore_missing=ignore_missing
    )

  def get_trajectories(
      self,
      trajectory_ids: Sequence[str],
      *,
      ignore_missing: bool = False,
      strict: bool = True,
      attempt: int | None = None,
  ) -> dict[str, trajectory_lib.Trajectory[Any]]:
    self.requested_ids.append(list(trajectory_ids))
    return self._delegate.get_trajectories(
        trajectory_ids,
        ignore_missing=ignore_missing,
        strict=strict,
        attempt=attempt,
    )

  def get_trajectories_metrics(
      self,
      trajectory_ids: Sequence[str] | None = None,
  ) -> dict[str, trajectory_lib.TrajectoryMetrics]:
    self.metrics_requests.append(
        None if trajectory_ids is None else list(trajectory_ids)
    )
    return self._delegate.get_trajectories_metrics(trajectory_ids)


def create_store(
    prefill: bool = True,
    trajectories: Sequence[trajectory_lib.Trajectory] | None = None,
    metrics: Mapping[str, trajectory_lib.TrajectoryMetrics] | None = None,
) -> in_memory_store.InMemoryTrajectoryStore[trajectory_lib.TrajectoryMetadata]:
  """Creates an in-memory trajectory store optionally pre-populated with test fixtures.

  Args:
    prefill: If True and `trajectories` is None, populates the store with
      `trajectory_testing.TRAJECTORY_1` and `trajectory_testing.TRAJECTORY_2`.
    trajectories: Optional explicit sequence of trajectories to populate into
      the store instead of the default fixtures.
    metrics: Optional metrics to record, by trajectory ID.

  Returns:
    An initialized InMemoryTrajectoryStore instance.
  """
  mem_store = in_memory_store.InMemoryTrajectoryStore()
  items = trajectories
  if items is None and prefill:
    items = (
        trajectory_testing.TRAJECTORY_1,
        trajectory_testing.TRAJECTORY_2,
    )
  if items:
    for traj in items:
      meta = traj.get_metadata()
      if not traj.steps:
        mem_store.update_metadata(meta)
      else:
        for step in traj.steps:
          mem_store.add_step(step, meta)
  if metrics is not None:
    for trajectory_id, trajectory_metrics in metrics.items():
      mem_store.update_metrics(trajectory_id, trajectory_metrics)
  return mem_store


def drop_step(
    trajectory: trajectory_lib.Trajectory[Any], step_id: int
) -> trajectory_lib.Trajectory[Any]:
  """Returns a copy of `trajectory` without step `step_id`.

  Args:
    trajectory: The trajectory to copy.
    step_id: The ID of the step to leave out.

  Raises:
    ValueError: If `trajectory` has no step `step_id`.
  """
  steps = [s for s in trajectory.steps if s.step_id != step_id]
  if len(steps) == len(trajectory.steps):
    raise ValueError(f"Trajectory has no step {step_id}.")
  return trajectory.model_copy(update={"steps": steps})


def execute_command(
    cmd: base.BaseCommand,
    reader: trajectory_client.TrajectoryReader,
    *,
    output_json: bool = False,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
) -> tuple[int, str]:
  """Executes a CLI command against a reader while capturing standard output.

  Args:
    cmd: The CLI command instance to execute.
    reader: The TrajectoryReader to run the command against.
    output_json: Whether to request machine-readable JSON output.
    diagnostics: Schema diagnostics for the command to compute and render.

  Returns:
    A tuple of `(exit_code, stdout_output)`.
  """
  buffer = io.StringIO()
  with contextlib.redirect_stdout(buffer):
    exit_code = cmd.execute(
        reader, output_json=output_json, diagnostics=diagnostics
    )
  return exit_code, buffer.getvalue()


def parse_standard_json(text: str) -> Any:
  """Parses `text` as standard JSON, which has no `NaN` and no `Infinity`.

  Args:
    text: The JSON document to parse, such as a `--json` output.

  Returns:
    The parsed value.

  Raises:
    ValueError: If `text` is not standard JSON.
  """

  def reject(constant: str) -> None:
    raise ValueError(f"{constant} is not standard JSON")

  return json.loads(text, parse_constant=reject)
