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

"""Shows the steps of one or more trajectories.

With `--show_group`, the header also summarizes the group of each
trajectory (see `SchemaDiagnostics.compute_group_summary`).
"""

from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import sys
import textwrap

import simple_parsing
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory.explorer.commands import base
from tunix.trajectory.explorer.commands import loading
from tunix.trajectory.explorer.diagnostics import formatting
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import stats

_TRAJECTORY_DELIMITER = f"\n\n{'=' * 80}\n\n"

# The summaries of the group of a trajectory, by schema diagnostics `NAMESPACE`.
_GroupSummaries = Mapping[str, Mapping[str, schema_diagnostics.JsonValue]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ShowCommand(base.BaseCommand):
  """Prints each trajectory's header, steps, and tool sequence."""

  trajectory_id: list[str] = simple_parsing.field(
      nargs="+",
      help=(
          "ID(s) of the trajectory or trajectories to show (space- or"
          " comma-separated)."
      ),
  )
  max_chars: int = simple_parsing.field(
      default=200,
      help=(
          "Cut messages, reasoning, tool arguments and observations to this"
          " many characters each, on one line; 0 (or a negative value) shows"
          " them in full, with the line breaks of messages, reasoning and"
          " observations."
      ),
  )
  show_group: bool = simple_parsing.field(
      default=False,
      action="store_true",
      help=(
          "Also print the statistics of each trajectory's group, such as the"
          " advantage of a Tunix rollout among the rollouts of its prompt."
          " Reads the metadata of every trajectory in the run, then the steps"
          " of the groups and the metrics of the trajectories shown."
      ),
  )

  def __post_init__(self) -> None:
    # Each value may be a comma-separated list. Whitespace around an ID comes
    # from a quoted one, such as "t1, t2".
    parts = ",".join(self.trajectory_id).split(",")
    object.__setattr__(
        self,
        "trajectory_id",
        [part.strip() for part in parts if part.strip()],
    )

  def execute(
      self,
      reader: trajectory_client.TrajectoryReader,
      output_json: bool = False,
      *,
      diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
  ) -> int:
    """Shows the trajectories in `trajectory_id`.

    A trajectory that the store holds only in part is shown as `summary` reads
    it: up to its last readable step, without status and reward, with a warning
    on stderr (see `loading.warn_incomplete`).

    Args:
      reader: The trajectory store reader backend.
      output_json: Whether to format output as machine-readable JSON.
      diagnostics: Schema diagnostics to compute and render for each trajectory
        of their schema, and that define its group.

    Returns:
      Process exit code: 0 on success, 1 if any trajectory does not exist, and
      2 if `trajectory_id` is empty.
    """
    if not self.trajectory_id:
      print(
          "trajectory-explore: error: --trajectory_id requires at least one ID",
          file=sys.stderr,
      )
      return 2
    trajectories = reader.get_trajectories(
        self.trajectory_id, ignore_missing=True, strict=False
    )
    missing = [tid for tid in self.trajectory_id if tid not in trajectories]
    if missing:
      print(
          "trajectory-explore: error: trajectory not found:"
          f" {', '.join(missing)}",
          file=sys.stderr,
      )
      return 1
    incomplete = [
        tid for tid, traj in trajectories.items() if traj.is_incomplete
    ]
    group_summaries = (
        _group_summaries(reader, trajectories, diagnostics, incomplete)
        if self.show_group
        else None
    )
    loading.warn_incomplete(incomplete)
    entries = [
        (
            trajectory,
            stats.TrajectoryStats.from_trajectory(
                trajectory, diagnostics=diagnostics
            ),
            None if group_summaries is None else group_summaries[trajectory_id],
        )
        for trajectory_id, trajectory in trajectories.items()
    ]
    if output_json:
      payloads = [
          _json_payload(trajectory, trajectory_stats, group)
          for trajectory, trajectory_stats, group in entries
      ]
      print(
          json.dumps(
              payloads[0] if len(payloads) == 1 else payloads, allow_nan=False
          )
      )
      return 0
    print(
        _TRAJECTORY_DELIMITER.join(
            _render_trajectory(
                trajectory, trajectory_stats, group, diagnostics, self.max_chars
            )
            for trajectory, trajectory_stats, group in entries
        )
    )
    return 0


def _group_summaries(
    reader: trajectory_client.TrajectoryReader,
    trajectories: Mapping[str, trajectory_lib.Trajectory[trajectory_lib.Step]],
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
    incomplete: list[str],
) -> dict[str, _GroupSummaries]:
  """Returns the summaries of the group of each trajectory to show.

  Only if a trajectory is in a group (see `stats.group_key`), it lists the
  run's metadata, once, to find the members of the groups, then loads the
  members that are not shown with `strict=False`, and the metrics of each shown
  trajectory in a group. A member whose metadata is not written yet, or that
  the store no longer holds, is left out of its group.

  Args:
    reader: The trajectory store reader backend.
    trajectories: The trajectories to show, by ID.
    diagnostics: The schema diagnostics, which define the groups and summarize
      them.
    incomplete: Receives the IDs of the members that the store holds only in
      part.

  Returns:
    For each trajectory to show, by ID, the summaries of its group by the
    diagnostics that define it, by `NAMESPACE` (see `stats.group_summaries`).
    Empty for a trajectory in no group or missing from the metadata listing.
  """
  keys = {
      trajectory_id: stats.group_key(trajectory, diagnostics)
      for trajectory_id, trajectory in trajectories.items()
  }
  # The IDs of the members of each group of a trajectory to show, in store
  # order.
  members: dict[str, list[str]] = {
      key: [] for key in keys.values() if key is not None
  }
  if members:
    listing = reader.get_trajectories_metadata(ignore_missing=True)
    for metadata in listing.values():
      key = stats.group_key(metadata, diagnostics)
      if key in members and metadata.trajectory_id is not None:
        members[key].append(metadata.trajectory_id)
  # Drop groups where none of the shown trajectories remain in the listing.
  members = {
      key: member_ids
      for key, member_ids in members.items()
      if any(tid in trajectories and keys[tid] == key for tid in member_ids)
  }
  unloaded: list[str] = []
  for member_ids in members.values():
    unloaded.extend(m for m in member_ids if m not in trajectories)
  loaded = dict(trajectories)
  if unloaded:
    members_read = reader.get_trajectories(
        unloaded, ignore_missing=True, strict=False
    )
    incomplete.extend(
        tid for tid, traj in members_read.items() if traj.is_incomplete
    )
    loaded.update(members_read)
  summaries: dict[str, _GroupSummaries] = {
      trajectory_id: {} for trajectory_id in trajectories
  }
  for key, member_ids in members.items():
    listed = set(member_ids)
    summaries.update(
        stats.group_summaries(
            [loaded[member] for member in member_ids if member in loaded],
            {
                trajectory_id: _metrics(reader, trajectory_id)
                for trajectory_id in trajectories
                if keys[trajectory_id] == key and trajectory_id in listed
            },
            diagnostics=diagnostics,
        )
    )
  return summaries


def _metrics(
    reader: trajectory_client.TrajectoryReader, trajectory_id: str
) -> trajectory_lib.TrajectoryMetrics | None:
  """Returns the metrics of a trajectory, or None if the store has none."""
  try:
    return reader.get_trajectories_metrics([trajectory_id])[trajectory_id]
  except trajectory_client.TrajectoryMetricsNotFoundError:
    return None


def _json_payload(
    trajectory: trajectory_lib.Trajectory[trajectory_lib.Step],
    trajectory_stats: stats.TrajectoryStats,
    group_summaries: _GroupSummaries | None,
) -> dict[str, object]:
  """Returns the `--json` payload of one trajectory.

  Args:
    trajectory: The trajectory to show.
    trajectory_stats: Its statistics.
    group_summaries: The summaries of its group, or None without `--show_group`.
  """
  payload: dict[str, object] = {
      "trajectory": _finite(trajectory.to_json_dict()),
      "stats": trajectory_stats.to_json_dict(),
  }
  if group_summaries is not None:
    payload["group"] = {
        namespace: dict(group_summary)
        for namespace, group_summary in group_summaries.items()
    }
  return payload


def _finite(
    value: schema_diagnostics.JsonValue,
) -> schema_diagnostics.JsonValue:
  """Returns `value` with None in place of each non-finite float (NaN, inf).

  JSON has no such numbers: `json.dumps` would write them as `NaN` and
  `Infinity`, which standard parsers reject.

  Args:
    value: A JSON value, such as `Trajectory.to_json_dict()` returns.
  """
  if isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, list):
    return [_finite(item) for item in value]
  if isinstance(value, dict):
    return {key: _finite(item) for key, item in value.items()}
  return value


def _render_trajectory(
    trajectory: trajectory_lib.Trajectory[trajectory_lib.Step],
    trajectory_stats: stats.TrajectoryStats,
    group_summaries: _GroupSummaries | None,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
    max_chars: int,
) -> str:
  """Renders a single trajectory's header, steps, and tool sequence."""
  blocks = [
      _render_header(
          trajectory, trajectory_stats, group_summaries, diagnostics
      ),
      *(_render_step(step, max_chars) for step in trajectory.steps),
  ]
  if trajectory_stats.tool_call_names:
    blocks.append(
        "Tool sequence: " + " -> ".join(trajectory_stats.tool_call_names)
    )
  return "\n\n".join(blocks)


def _render_header(
    trajectory: trajectory_lib.Trajectory[trajectory_lib.Step],
    trajectory_stats: stats.TrajectoryStats,
    group_summaries: _GroupSummaries | None,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> str:
  """Renders the trajectory's identity, headline figures and group lines."""
  reward = formatting.format_optional(
      trajectory_stats.total_reward, formatting.FLOAT_SPEC
  )
  lines = [
      f"Trajectory {trajectory.trajectory_id}",
      f"Agent: {trajectory.agent.name} {trajectory.agent.version}",
      f"Status: {formatting.format_optional(trajectory_stats.status)}",
      f"Reward: {reward}",
      f"Steps: {trajectory_stats.steps}",
      f"Tokens: {formatting.format_optional(trajectory_stats.tokens)}",
  ]
  for d in diagnostics:
    if d.NAMESPACE in trajectory_stats.schema_stats:
      values = trajectory_stats.schema_stats[d.NAMESPACE]
      lines.extend(d.format_show_header(values))
  if group_summaries is not None:
    for d in diagnostics:
      if d.NAMESPACE in group_summaries:
        lines.extend(d.format_show_group(group_summaries[d.NAMESPACE]))
  return "\n".join(lines)


def _render_step(step: trajectory_lib.Step, max_chars: int) -> str:
  """Renders one step: a title line followed by its indented content."""
  title = f"[{step.step_id}] {step.source}"
  if step.model_name:
    title += f"  {step.model_name}"
  step_tokens = stats.TokenCounts.from_metrics(step.metrics)
  if step_tokens is not None:
    title += f"  tokens {step_tokens}"

  lines = [title, _render_text("message", step.message, max_chars)]
  if step.reasoning_content:
    lines.append(_render_text("reasoning", step.reasoning_content, max_chars))
  for call in step.tool_calls or ():
    # The JSON of the arguments is on one line; collapsing its whitespace would
    # alter the string values.
    args = _cut(
        json.dumps(call.arguments, sort_keys=True, ensure_ascii=False),
        max_chars,
    )
    lines.append(
        f"  tool call[{call.tool_call_id}]: {call.function_name}({args})"
    )
  if step.observation and not _observation_repeats_message(step):
    for result in step.observation.results:
      label = "observation"
      if result.source_call_id is not None:
        label += f"[{result.source_call_id}]"
      lines.append(_render_text(label, result.content or "", max_chars))
      for ref in result.subagent_trajectory_ref or ():
        # Indented as a label, not as a line of an observation shown in full.
        # SubagentTrajectoryRef guarantees at least one of these is set.
        if ref.trajectory_id is not None:
          lines.append(f"  subagent: {ref.trajectory_id}")
        else:
          lines.append(f"  subagent (external): {ref.trajectory_path}")
  return "\n".join(lines)


def _observation_repeats_message(step: trajectory_lib.Step) -> bool:
  """Returns whether `step`'s observation only repeats its message.

  An environment step of a Tunix rollout stores what the environment returned
  as both its message and a single unattributed observation result.

  Args:
    step: The step being rendered.
  """
  if (
      step.source == trajectory_lib.Source.AGENT
      or step.observation is None
      or len(step.observation.results) != 1
  ):
    return False
  (result,) = step.observation.results
  return (
      result.content == step.message
      and result.source_call_id is None
      and not result.subagent_trajectory_ref
  )


def _render_text(label: str, text: str, max_chars: int) -> str:
  """Returns the line, or lines, that show a text of a step after its `label`.

  Args:
    label: What the text is, such as "message".
    text: The text to render.
    max_chars: If positive, the text is collapsed onto one line and cut to this
      many characters. Otherwise it is shown in full: a text of several lines
      starts below the label, and keeps its line breaks and indentation. A
      carriage return, as between the updates of a progress bar, is shown as a
      line break, so that the terminal does not write over the line.
  """
  if max_chars > 0:
    return f"  {label}: {_cut(' '.join(text.split()), max_chars)}"
  text = "\n".join(text.splitlines()).rstrip("\n")
  if "\n" not in text:
    return f"  {label}: {text}"
  return f"  {label}:\n{textwrap.indent(text, '    ')}"


def _cut(text: str, max_chars: int) -> str:
  """Returns `text` cut to `max_chars` characters, the last one an ellipsis.

  Args:
    text: The text to shorten.
    max_chars: Maximum number of characters to keep; 0 or a negative value
      keeps everything.
  """
  if max_chars > 0 and len(text) > max_chars:
    return text[: max_chars - 1] + "…"
  return text
