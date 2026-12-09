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

"""Lists the trajectories of a run that meet every condition."""

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import json
import sys
from typing import Any

import simple_parsing
from tunix.dist_rl.trajectory import store
from tunix.dist_rl.trajectory import trajectory as trajectory_lib
from tunix.dist_rl.trajectory.explorer.commands import base
from tunix.dist_rl.trajectory.explorer.diagnostics import conditions
from tunix.dist_rl.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.dist_rl.trajectory.explorer.diagnostics import stats
from tunix.dist_rl.trajectory.explorer.diagnostics import table

# How many trajectories are loaded at a time, so that a condition on step
# values, which loads the whole run, holds only this many in memory.
_LOAD_CHUNK_SIZE = 64


@dataclasses.dataclass(frozen=True, kw_only=True)
class FindCommand(base.BaseCommand):
  """Lists the trajectories that meet every --where condition."""

  where: list[str] = simple_parsing.field(
      default_factory=list,
      nargs="+",
      action="extend",
      # simple_parsing makes every nargs="+" field required.
      required=False,
      metavar="COND",
      help=(
          "One or more conditions COLUMN OP VALUE that a trajectory must all"
          " meet, one per shell argument (no commas), e.g. `--where"
          " status=SUCCEEDED 'total_reward<=0'`. OP is one of =, !=, <, <=, >,"
          " >=; quote conditions that contain < or >. COLUMN is a field of the"
          " `--json summary` records, by its own or its record name (prompt_id"
          " or tunix__prompt_id). A null never matches. Floats compare exactly"
          " but print rounded to 3 significant digits: to select a printed"
          " float, use a range rather than =. Repeat --where to add"
          " conditions; without it, every trajectory is listed."
      ),
  )

  def execute(
      self,
      reader: store.TrajectoryReader,
      output_json: bool = False,
      *,
      diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
  ) -> int:
    """Lists the trajectories that meet every condition of `where`.

    The conditions on metadata columns select the trajectories to load (see
    `conditions.metadata_matches`), from the metadata as listed: in a live
    run, a trajectory that starts to match afterwards is missed. Every
    condition then applies to the rows of the loaded trajectories.

    Args:
      reader: The trajectory store reader backend.
      output_json: Whether to format output as machine-readable JSON.
      diagnostics: Schema diagnostics whose columns conditions may name and the
        table shows.

    Returns:
      Process exit code: 0 on success, including when no trajectory matches,
      and 2 if a condition is invalid.
    """
    try:
      parsed = conditions.parse_conditions(self.where, diagnostics)
    except conditions.ConditionError as error:
      print(f"trajectory-explore: error: {error}", file=sys.stderr)
      return 2
    # As in `summary`, a record without an ID is not counted.
    metadata = {
        trajectory_id: record
        for trajectory_id, record in reader.get_trajectories_metadata().items()
        if record.trajectory_id is not None
    }
    if not metadata:
      if output_json:
        _print_json(num_total_trajectories=0)
      else:
        print("No trajectories found.")
      return 0
    ids_to_load = conditions.metadata_matches(metadata, parsed, diagnostics)
    run_stats = stats.RunStats.from_trajectories(
        _load(reader, ids_to_load), diagnostics=diagnostics
    )
    keep = conditions.matches(run_stats.df, parsed)
    if output_json:
      _print_json(
          num_total_trajectories=len(metadata),
          records=run_stats.to_json_records(rows=keep),
      )
    elif not keep.any():
      print("No trajectories match.")
    else:
      print(table.render_trajectory_table(run_stats, diagnostics, rows=keep))
      print(f"Matched: {keep.sum()} of {len(metadata)} trajectories")
    return 0


def _load(
    reader: store.TrajectoryReader, ids: Sequence[str]
) -> Iterator[trajectory_lib.Trajectory[Any]]:
  """Yields the trajectories `ids`, loading `_LOAD_CHUNK_SIZE` at a time."""
  for start in range(0, len(ids), _LOAD_CHUNK_SIZE):
    chunk = ids[start : start + _LOAD_CHUNK_SIZE]
    yield from reader.get_trajectories(chunk).values()


def _print_json(
    *,
    num_total_trajectories: int,
    records: Sequence[Mapping[str, schema_diagnostics.JsonScalar]] = (),
) -> None:
  """Prints the matching records and their counts as one JSON object."""
  print(
      json.dumps({
          "num_matched": len(records),
          "num_total_trajectories": num_total_trajectories,
          "trajectories": list(records),
      })
  )
