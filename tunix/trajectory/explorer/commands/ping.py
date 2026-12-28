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

"""Minimal placeholder command to verify CLI execution."""

from collections.abc import Sequence
import dataclasses
import json
import sys
import termcolor
from tunix.trajectory import client as trajectory_client
from tunix.trajectory.explorer.commands import base
from tunix.trajectory.explorer.diagnostics import schema_diagnostics


@dataclasses.dataclass(frozen=True, kw_only=True)
class PingCommand(base.BaseCommand):
  """Verifies trajectory store connectivity and reports trajectory count."""

  def execute(
      self,
      reader: trajectory_client.TrajectoryReader,
      output_json: bool = False,
      *,
      diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
  ) -> int:
    """Executes the ping command against the reader.

    Args:
      reader: The trajectory store reader backend.
      output_json: Whether to format output as machine-readable JSON.
      diagnostics: Unused.

    Returns:
      Process exit code (0 for success).
    """
    del diagnostics  # Unused.
    # A store may hold steps of a trajectory whose metadata is not written yet;
    # such a trajectory is not counted.
    metas = reader.get_trajectories_metadata(ignore_missing=True)
    if output_json:
      print(json.dumps({"status": "ok", "trajectories_count": len(metas)}))
      return 0

    message = (
        "Trajectory Explorer initialized successfully."
        f" ({len(metas)} trajectories accessible)"
    )
    # Color codes would end up in the text that a pipe or a file receives, and
    # not every version of termcolor checks for a terminal itself.
    if sys.stdout.isatty():
      message = termcolor.colored(message, "green")
    print(message)
    return 0
