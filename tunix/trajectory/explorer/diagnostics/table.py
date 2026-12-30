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

"""Renders a run's per-trajectory table, as the CLI subcommands print it."""

from collections.abc import Sequence

import pandas as pd
from tunix.trajectory.explorer.diagnostics import formatting
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import stats


def render_trajectory_table(
    run_stats: stats.RunStats,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
    *,
    rows: pd.Series | None = None,
) -> str:
  """Renders one row per trajectory; unreported quantities print as `-`.

  Args:
    run_stats: The run to render.
    diagnostics: The schema diagnostics `run_stats` was computed with.
    rows: A boolean mask aligned with `run_stats.df` that selects the rows to
      render, or None to render every row.

  Returns:
    The table: the base columns, then those of each active schema diagnostics.

  Raises:
    ValueError: If there is no trajectory to render, or if a schema
      diagnostics' column header is already in the table.
  """
  df = run_stats.df
  env_steps = df["steps_user"] + df["steps_system"]
  token_columns = [f"tokens_{f}" for f in stats.TokenCounts._fields]
  tokens = [
      formatting.format_optional(stats.TokenCounts.from_fields(*row))
      for row in df[token_columns].itertuples(index=False)
  ]
  table = pd.DataFrame({
      "trajectory": df["trajectory_id"],
      "status": df["status"],
      # Adding the columns gives null if they are null, where `sum` gives 0.
      "steps": df["steps_agent"] + env_steps + df["steps_other"],
      "agent": df["steps_agent"],
      "env": env_steps,
      "tokens": tokens,
      "tool calls": df["num_tool_calls"],
      "reward": (
          df["total_reward"].map(
              lambda value: format(value, formatting.FLOAT_SPEC),
              na_action="ignore",
          )
      ),
  })
  for d in diagnostics:
    if d.NAMESPACE not in run_stats.schema_stats:
      continue
    columns = d.format_summary_columns(run_stats.columns_of(d))
    for header, column in columns.items():
      if header in table.columns:
        raise ValueError(
            f"{type(d).__name__}: summary column {header!r} is"
            " already in the table."
        )
      table[header] = column
  if rows is not None:
    table = table[rows]
  if table.empty:
    raise ValueError("There is no trajectory to render.")
  table = table.astype("string").fillna(formatting.MISSING)
  return table.to_string(index=False)
