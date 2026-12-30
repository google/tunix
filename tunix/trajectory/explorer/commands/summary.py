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

"""Summarizes every trajectory in a run."""

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import json
import sys

import simple_parsing
from tunix.trajectory import client as trajectory_client
from tunix.trajectory.explorer.commands import base
from tunix.trajectory.explorer.commands import loading
from tunix.trajectory.explorer.diagnostics import formatting
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import stats
from tunix.trajectory.explorer.diagnostics import table


@dataclasses.dataclass(frozen=True, kw_only=True)
class SummaryCommand(base.BaseCommand):
  """Prints totals over the run, and optionally one line per trajectory."""

  limit: int | None = simple_parsing.field(
      default=None,
      help=(
          "Load whole trajectory groups in store order, stopping before the"
          " first group that would take the total past this many trajectories;"
          " 0 or a first group larger than the limit loads none."
      ),
  )
  show_trajectory_table: bool = simple_parsing.field(
      default=False,
      action="store_true",
      help="Also print one row per trajectory above the run totals.",
  )
  metadata_only: bool = simple_parsing.field(
      default=False,
      action="store_true",
      help=(
          "Read only the metadata of the trajectories, not their steps, which"
          " is much faster on remote storage. Step counts and tool calls print"
          " as - (null in JSON), tokens count only where the final metrics"
          " report them, and schema-specific table columns and summaries are"
          " left out."
      ),
  )

  def execute(
      self,
      reader: trajectory_client.TrajectoryReader,
      output_json: bool = False,
      *,
      diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
  ) -> int:
    """Summarizes all trajectories with metadata that the reader can see.

    A trajectory that the store holds only in part is summarized up to its last
    readable step, with a warning on stderr (see `loading.load_trajectories`),
    and its status and reward are left out. With `metadata_only` no step is
    read, so they are kept, without a warning.

    Args:
      reader: The trajectory store reader backend.
      output_json: Whether to format output as machine-readable JSON.
      diagnostics: Schema diagnostics to compute and render for the run.

    Returns:
      Process exit code (0 for success).
    """
    if self.limit is not None and self.limit < 0:
      print(
          "trajectory-explore: error: --limit must be non-negative, got"
          f" {self.limit}",
          file=sys.stderr,
      )
      return 2

    metadata = reader.get_trajectories_metadata(ignore_missing=True)
    # Each trajectory is read under the ID that the store lists it by, which
    # its metadata may not repeat.
    listing = [
        (trajectory_id, stats.group_key(record, diagnostics))
        for trajectory_id, record in metadata.items()
        if record.trajectory_id is not None
    ]
    total_count = len(listing)
    ids = _select_ids(listing, self.limit)
    if self.metadata_only:
      run_stats = stats.RunStats.from_metadata(
          [metadata[trajectory_id] for trajectory_id in ids],
          num_total_trajectories=total_count,
          diagnostics=diagnostics,
      )
    else:
      del metadata  # Frees the metadata before the steps load.
      run_stats = stats.RunStats.from_trajectories(
          loading.load_trajectories(reader, ids),
          num_total_trajectories=total_count,
          diagnostics=diagnostics,
      )
    if output_json:
      print(
          json.dumps(
              {
                  "run": run_stats.to_json_dict(),
                  "trajectories": run_stats.to_json_records(),
              },
              allow_nan=False,
          )
      )
    elif total_count == 0:
      print("No trajectories found.")
    else:
      if self.show_trajectory_table and run_stats.num_trajectories:
        print(table.render_trajectory_table(run_stats, diagnostics), end="\n\n")
      print(*_totals(run_stats, diagnostics), sep="\n")
    return 0


def _select_ids(
    listing: Sequence[tuple[str, str | None]], limit: int | None
) -> Sequence[str]:
  """Returns the IDs of the trajectories to load, in store order.

  Without `limit`, these are all of them. Otherwise groups are taken whole in
  order of first appearance, stopping before the first group that would take
  the total past `limit` trajectories; a trajectory without a group key is a
  group of one.

  Args:
    listing: The `(trajectory_id, group_key)` of each listed trajectory, in
      store order.
    limit: The `--limit` value, or None to select every trajectory.
  """
  if limit is None:
    return [trajectory_id for trajectory_id, _ in listing]
  # A trajectory without a group key is keyed by its position, an int, which
  # never equals a (str) group key.
  keyed = [
      (trajectory_id, i if key is None else key)
      for i, (trajectory_id, key) in enumerate(listing)
  ]
  chosen: set[str | int] = set()
  count = 0
  # `Counter` keeps the groups in order of first appearance.
  for group, size in collections.Counter(g for _, g in keyed).items():
    if count + size > limit:
      break
    chosen.add(group)
    count += size
  return [trajectory_id for trajectory_id, group in keyed if group in chosen]


def _totals(
    run_stats: stats.RunStats,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> list[str]:
  """Returns one line per run-level total.

  Args:
    run_stats: The run to render.
    diagnostics: The schema diagnostics `run_stats` was computed with.
  """
  n = run_stats.num_trajectories
  total = run_stats.num_total_trajectories
  if total is not None and n < total:
    trajectories_line = f"Trajectories: {n} (of {total})"
  else:
    trajectories_line = f"Trajectories: {n}"
  lines = [
      trajectories_line,
      f"Steps: {formatting.format_optional(run_stats.steps)}",
      (
          f"Tokens: {formatting.format_optional(run_stats.tokens)}"
          f" reported by {run_stats.num_with_tokens}/{n}"
      ),
      (
          f"Statuses: {formatting.format_counts(run_stats.status_counts)}"
          f" reported by {run_stats.num_with_status}/{n}"
      ),
  ]
  lines.extend(_format_reward_signs(run_stats.reward_signs_by_status))
  mean_reward = formatting.format_optional(
      run_stats.mean_reward, formatting.FLOAT_SPEC
  )
  lines.append(
      f"Mean reward: {mean_reward} reported by {run_stats.num_with_reward}/{n}"
  )
  for d in diagnostics:
    if d.NAMESPACE in run_stats.schema_stats:
      run_summary = run_stats.schema_stats[d.NAMESPACE]
      lines.extend(d.format_summary_totals(run_summary, n))
  if run_stats.tool_counts is None:
    lines.append(f"Tool calls: {formatting.MISSING}")
  elif run_stats.tool_counts:
    lines.append(
        f"Tool calls: {formatting.format_counts(run_stats.tool_counts)}"
    )
  return lines


def _format_reward_signs(
    by_status: Mapping[str, stats.RewardSignCounts],
) -> list[str]:
  """Returns the `Rewards by status:` line, then one aligned line per status.

  Statuses come most frequent first, as on the `Statuses:` line. There are no
  lines when no trajectory reports a status.

  Args:
    by_status: The run's `reward_signs_by_status`.
  """
  if not by_status:
    return []
  label_width = max(map(len, by_status)) + 1
  # No count exceeds the total of its status.
  width = len(str(max(counts.total for counts in by_status.values())))
  lines = ["Rewards by status:"]
  for status, counts in sorted(
      by_status.items(), key=lambda item: item[1].total, reverse=True
  ):
    lines.append(
        f"  {status + ':':<{label_width}} {counts.positive:>{width}} r>0,"
        f" {counts.non_positive:>{width}} r<=0,"
        f" {counts.unscored:>{width}} unscored"
    )
  return lines
