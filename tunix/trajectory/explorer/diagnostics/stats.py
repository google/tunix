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

"""Derived statistics over ATIF trajectories.

`TrajectoryStats.from_trajectory` summarizes a single trajectory (steps, tokens,
tool calls, status, reward); `RunStats.from_trajectories` aggregates a
collection of them (a "run") into a per-trajectory `pandas.DataFrame`. A
quantity a trajectory does not report (status, reward, each token count) is
`None` rather than 0 (a null in the DataFrame). See `TokenCounts`.

Both also compute the schema diagnostics passed to them (`diagnostics=`): the
values that only one trajectory schema reports. See `schema_diagnostics.py`.

`metadata_frame` computes, without loading any step, the columns of
`RunStats.df` that metadata alone determines. `RunStats.from_metadata` builds a
whole run that way, with nulls for what needs the steps.

`group_key` gives the key of the group of a trajectory, and `group_summaries`
the summaries of a group by the schema diagnostics that define it.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import math
import types
from typing import NamedTuple, TypedDict

import pandas as pd
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory.explorer.diagnostics import schema_diagnostics

_Trajectory = trajectory_lib.Trajectory[trajectory_lib.StepT]


class StepCountsJson(TypedDict):
  """JSON form of `StepCounts`, plus the derived `total`."""

  agent: int
  user: int
  system: int
  other: int
  total: int


class TokenCountsJson(TypedDict):
  """JSON form of `TokenCounts`, plus the derived `total`.

  A count the source does not report is null, and so is `total` unless both
  `prompt` and `completion` are reported.
  """

  prompt: int | None
  completion: int | None
  cached: int | None
  total: int | None


class RewardSignCountsJson(TypedDict):
  """JSON form of `RewardSignCounts`, plus the derived `total`."""

  positive: int
  non_positive: int
  unscored: int
  total: int


class TrajectoryStatsJson(TypedDict):
  """JSON form of `TrajectoryStats`."""

  trajectory_id: str | None
  status: str | None
  total_reward: float | None
  steps: StepCountsJson
  tokens: TokenCountsJson | None
  tool_call_names: list[str]
  num_repeat_tool_calls: int
  # Each active schema diagnostics' `extract()` result, by `NAMESPACE`.
  schema_stats: dict[str, dict[str, schema_diagnostics.JsonScalar]]


class RunStatsJson(TypedDict):
  """JSON form of `RunStats`."""

  num_trajectories: int
  num_total_trajectories: int
  steps: StepCountsJson | None
  tokens: TokenCountsJson | None
  num_with_tokens: int
  status_counts: dict[str, int]
  num_with_status: int
  # Keyed in the order of `status_counts`.
  reward_signs_by_status: dict[str, RewardSignCountsJson]
  mean_reward: float | None
  num_with_reward: int
  tool_counts: dict[str, int] | None
  # Each active schema diagnostics' `summarize()` result, by `NAMESPACE`.
  schema_stats: dict[str, dict[str, schema_diagnostics.JsonValue]]


class StepCounts(NamedTuple):
  """Step counts, split by who produced each step (`Source`).

  `AGENT` steps are produced by the model, while `USER` and `SYSTEM` steps come
  from the environment (user prompts, tool outputs, and system instructions).

  Attributes:
    agent: Number of steps whose source is `Source.AGENT`.
    user: Number of steps whose source is `Source.USER`.
    system: Number of steps whose source is `Source.SYSTEM`.
    other: Number of steps whose source is any other `Source` member.
  """

  agent: int = 0
  user: int = 0
  system: int = 0
  other: int = 0

  @classmethod
  def from_steps(cls, steps: Sequence[trajectory_lib.Step]) -> StepCounts:
    """Returns the counts of `steps` by source."""
    by_source = collections.Counter(step.source for step in steps)
    agent = by_source[trajectory_lib.Source.AGENT]
    user = by_source[trajectory_lib.Source.USER]
    system = by_source[trajectory_lib.Source.SYSTEM]
    return cls(
        agent=agent,
        user=user,
        system=system,
        other=len(steps) - agent - user - system,
    )

  @property
  def total(self) -> int:
    """Returns the number of steps regardless of source."""
    return sum(self)

  @property
  def env_steps(self) -> int:
    """Returns the number of environment steps, `user + system`."""
    return self.user + self.system

  def __str__(self) -> str:
    """Formats the counts as `total (agent a, user u, system s, other o)`."""
    return (
        f"{self.total} (agent {self.agent}, user {self.user}, system"
        f" {self.system}, other {self.other})"
    )

  def to_json_dict(self) -> StepCountsJson:
    """Returns the counts as a plain JSON-serializable dict."""
    return StepCountsJson(
        agent=self.agent,
        user=self.user,
        system=self.system,
        other=self.other,
        total=self.total,
    )


class TokenCounts(NamedTuple):
  """Token counts reported by a step, a trajectory, or a run.

  Each count is None when the source does not report it, never a fabricated
  0: a source may report some counts and not others (e.g. an RL rollout
  reports only the completion tokens it generated). At least one count is
  reported: build instances with `from_fields`, `from_metrics` or
  `from_trajectory`, which return None instead of an all-None `TokenCounts`.

  Attributes:
    prompt: Input tokens, cached and non-cached.
    completion: Generated output tokens.
    cached: A subset of prompt tokens that hit the cache.
  """

  prompt: int | None = None
  completion: int | None = None
  cached: int | None = None

  @classmethod
  def from_fields(
      cls, prompt: int | None, completion: int | None, cached: int | None
  ) -> TokenCounts | None:
    """Returns counts from optional fields, or None if all are unset.

    Fields may also be nullable pandas values, e.g. `RunStats.df` cells:
    `pd.NA` counts as unset, and numpy integers are converted to `int`.
    """
    fields = [
        None if v is None or pd.isna(v) else int(v)
        for v in (prompt, completion, cached)
    ]
    return None if all(v is None for v in fields) else cls(*fields)

  @classmethod
  def from_metrics(
      cls, metrics: trajectory_lib.Metrics | None
  ) -> TokenCounts | None:
    """Returns the token counts a single step's metrics report, or None.

    Args:
      metrics: A step's metrics, or None if the step recorded none.
    """
    if metrics is None:
      return None
    return cls.from_fields(
        metrics.prompt_tokens, metrics.completion_tokens, metrics.cached_tokens
    )

  @classmethod
  def from_trajectory(cls, trajectory: _Trajectory) -> TokenCounts | None:
    """Returns the token counts a trajectory reports, or None if unreported.

    `final_metrics` is the producer's own sum over steps, so when it reports
    any token field it is used as a whole (the fields it omits stay None).
    Otherwise each of `prompt`, `completion` and `cached` is summed over the
    steps whose `metrics` report it, and stays None if no step does. When
    steps report different fields, the sums (and hence `total`) cover
    different steps.

    Args:
      trajectory: The trajectory to inspect.
    """
    final = trajectory.final_metrics
    if final is not None:
      from_final = cls.from_fields(
          final.total_prompt_tokens,
          final.total_completion_tokens,
          final.total_cached_tokens,
      )
      if from_final is not None:
        return from_final
    step_counts = [cls.from_metrics(step.metrics) for step in trajectory.steps]
    reported = [c for c in step_counts if c is not None]
    return cls.from_fields(
        prompt=_sum_reported(c.prompt for c in reported),
        completion=_sum_reported(c.completion for c in reported),
        cached=_sum_reported(c.cached for c in reported),
    )

  @property
  def total(self) -> int | None:
    """Returns `prompt + completion`, or None unless both are reported."""
    if self.prompt is None or self.completion is None:
      return None
    return self.prompt + self.completion

  def __str__(self) -> str:
    """Returns the counts formatted as `total (prompt+completion)`.

    Without both `prompt` and `completion` there is no total, so the reported
    counts are named instead, e.g. `50 completion`.
    """
    if self.total is not None:
      return f"{self.total} ({self.prompt}+{self.completion})"
    return ", ".join(
        f"{count} {name}"
        for name, count in self._asdict().items()
        if count is not None
    )

  def to_json_dict(self) -> TokenCountsJson:
    """Returns the counts as a plain JSON-serializable dict."""
    return TokenCountsJson(
        prompt=self.prompt,
        completion=self.completion,
        cached=self.cached,
        total=self.total,
    )


def _sum_reported(values: Iterable[int | None]) -> int | None:
  """Returns the sum of the non-None `values`, or None if none is reported."""
  reported = [v for v in values if v is not None]
  return sum(reported) if reported else None


class RewardSignCounts(NamedTuple):
  """How many trajectories scored above 0, at most 0, or not at all.

  The counts state the sign of `total_reward` and nothing more: whether a
  positive reward means a solved task depends on the reward function.

  Attributes:
    positive: Number of trajectories whose `total_reward` is above 0.
    non_positive: Number of trajectories whose `total_reward` is 0 or less.
    unscored: Number of trajectories that report no `total_reward`.
  """

  positive: int = 0
  non_positive: int = 0
  unscored: int = 0

  @property
  def total(self) -> int:
    """Returns the number of trajectories counted."""
    return sum(self)

  def to_json_dict(self) -> RewardSignCountsJson:
    """Returns the counts as a plain JSON-serializable dict."""
    return RewardSignCountsJson(
        positive=self.positive,
        non_positive=self.non_positive,
        unscored=self.unscored,
        total=self.total,
    )


@dataclasses.dataclass(frozen=True)
class TrajectoryStats:
  """Derived summary statistics of a single trajectory.

  Only the root trajectory is summarized; embedded `subagent_trajectories` are
  not traversed (call `from_trajectory` on each subagent for its figures).

  `status` and `total_reward` are read directly from `trajectory.status` and
  `trajectory.total_reward` (values packed in `extra` are not read).

  Attributes:
    trajectory_id: The trajectory's ID, or None if unset.
    status: The trajectory's status, stripped and upper-cased (e.g.
      `SUCCEEDED`), or None if unreported or blank. Statuses are not checked
      against any vocabulary.
    total_reward: Overall score of the trajectory (its episode return in RL), or
      None if unreported or non-finite (NaN, inf).
    steps: Step counts split by source.
    tokens: Token counts, or None if the trajectory reports none.
    tool_call_names: Function name of every tool call, in invocation order, with
      repeats kept.
    num_repeat_tool_calls: Number of tool calls that repeat the call just before
      them, in invocation order: the same function name and arguments, as a
      stuck agent issues them.
    schema_stats: The `extract()` result of each passed schema diagnostics that
      applies to the trajectory (it is an instance of its `SCHEMA`), by
      `NAMESPACE`, in the order passed.
  """

  trajectory_id: str | None
  status: str | None
  total_reward: float | None
  steps: StepCounts
  tokens: TokenCounts | None
  tool_call_names: tuple[str, ...]
  num_repeat_tool_calls: int
  schema_stats: Mapping[str, Mapping[str, schema_diagnostics.JsonScalar]]

  @classmethod
  def from_trajectory(
      cls,
      trajectory: _Trajectory,
      *,
      diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
  ) -> TrajectoryStats:
    """Derives the statistics of a single trajectory.

    Args:
      trajectory: The trajectory to summarize.
      diagnostics: Schema diagnostics to compute. Those whose `SCHEMA` the
        trajectory is not an instance of are skipped.

    Raises:
      ValueError: If two `diagnostics` share a `NAMESPACE`, a diagnostics has a
        column named like a core column of `RunStats.df`, or a diagnostics'
        `compute_columns()` does not return exactly the columns of its
        `COLUMN_DTYPES`.
      TypeError: If a diagnostics' `compute_columns()` returns a value that does
        not fit its column's dtype.
    """
    _check_diagnostics(diagnostics)
    status: str | None = None
    raw_status = trajectory.status
    if raw_status is not None:
      # Stripping and upper-casing merge spellings such as " succeeded" and
      # "SUCCEEDED"; a blank status counts as unreported.
      status = raw_status.strip().upper() or None
    total_reward = trajectory.total_reward
    if total_reward is not None and not math.isfinite(total_reward):
      total_reward = None
    tool_call_names = []
    num_repeat_tool_calls = 0
    previous_call: trajectory_lib.ToolCall | None = None
    for step in trajectory.steps:
      for call in step.tool_calls or ():
        tool_call_names.append(call.function_name)
        if _repeats(call, previous_call):
          num_repeat_tool_calls += 1
        previous_call = call
    return cls(
        trajectory_id=trajectory.trajectory_id,
        status=status,
        total_reward=total_reward,
        steps=StepCounts.from_steps(trajectory.steps),
        tokens=TokenCounts.from_trajectory(trajectory),
        tool_call_names=tuple(tool_call_names),
        num_repeat_tool_calls=num_repeat_tool_calls,
        schema_stats=types.MappingProxyType({
            d.NAMESPACE: d.extract(trajectory)
            for d in diagnostics
            if isinstance(trajectory, d.SCHEMA)
        }),
    )

  def to_json_dict(self) -> TrajectoryStatsJson:
    """Returns the stats as a plain JSON-serializable dict."""
    return TrajectoryStatsJson(
        trajectory_id=self.trajectory_id,
        status=self.status,
        total_reward=self.total_reward,
        steps=self.steps.to_json_dict(),
        tokens=self.tokens.to_json_dict() if self.tokens is not None else None,
        tool_call_names=list(self.tool_call_names),
        num_repeat_tool_calls=self.num_repeat_tool_calls,
        schema_stats={
            namespace: dict(values)
            for namespace, values in self.schema_stats.items()
        },
    )

  def to_row(self) -> dict[str, schema_diagnostics.JsonScalar]:
    """Returns the stats as one flat `RunStats.df` row.

    Unreported quantities are None, which become nulls in the DataFrame. The
    per-call `tool_call_names` sequence is reduced to `num_tool_calls`; the
    run keeps the per-tool tally in `RunStats.tool_counts`. Schema diagnostics
    values come last, as `{NAMESPACE}__{column}`.
    """
    row: dict[str, schema_diagnostics.JsonScalar] = {
        "trajectory_id": self.trajectory_id,
        "status": self.status,
        "total_reward": self.total_reward,
        **_prefixed("steps", self.steps, StepCounts._fields),
        **_prefixed("tokens", self.tokens, TokenCounts._fields),
        "num_tool_calls": len(self.tool_call_names),
        "num_repeat_tool_calls": self.num_repeat_tool_calls,
    }
    for namespace, values in self.schema_stats.items():
      for column, value in values.items():
        row[schema_column(namespace, column)] = value
    return row


def _repeats(
    call: trajectory_lib.ToolCall, previous: trajectory_lib.ToolCall | None
) -> bool:
  """Returns whether `call` repeats `previous`: same function and arguments.

  Args:
    call: A tool call.
    previous: The tool call just before it in invocation order, or None if
      `call` is the first.
  """
  return (
      previous is not None
      and call.function_name == previous.function_name
      and _same_value(call.arguments, previous.arguments)
  )


def _same_value(left: object, right: object) -> bool:
  """Returns whether `left` and `right` have the same type and value.

  Unlike `==`, distinguishes `True` from `1` and `1.0` from `1`, recursively
  through dicts, lists, and tuples.
  """
  if type(left) is not type(right):
    return False
  if isinstance(left, dict) and isinstance(right, dict):
    return left.keys() == right.keys() and all(
        _same_value(left[k], right[k]) for k in left
    )
  if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
    return len(left) == len(right) and all(
        _same_value(a, b) for a, b in zip(left, right)
    )
  return left == right


def _prefixed(
    prefix: str,
    counts: StepCounts | TokenCounts | None,
    fields: tuple[str, ...],
) -> dict[str, int | None]:
  """Returns `{f"{prefix}_{field}": value}`; all None if `counts` is None."""
  values = counts._asdict() if counts is not None else dict.fromkeys(fields)
  return {f"{prefix}_{field}": values[field] for field in fields}


def schema_column(namespace: str, column: str) -> str:
  """Returns the `RunStats.df` name of a schema diagnostics column."""
  # `__` separates the namespace, which may contain `_` but never `__`. No base
  # column contains `__`, so the names cannot collide.
  return f"{namespace}__{column}"


def _columns_of(
    df: pd.DataFrame,
    diagnostics: schema_diagnostics.SchemaDiagnostics,
    rows: pd.Index,
) -> pd.DataFrame:
  """Returns the rows of `df` that the run-level hooks of `diagnostics` receive.

  The core columns (`COLUMN_DTYPES`) keep their names, and those of
  `diagnostics` follow under their own names. The rows keep their labels in
  `df`.

  Args:
    df: The per-trajectory frame of a run, `RunStats.df`.
    diagnostics: A schema diagnostics active in the run.
    rows: The labels of the rows of `df` whose trajectories are instances of
      the `SCHEMA` of `diagnostics`.
  """
  names = {
      schema_column(diagnostics.NAMESPACE, column): column
      for column in diagnostics.COLUMN_DTYPES
  }
  return df.loc[rows, [*COLUMN_DTYPES, *names]].rename(columns=names)


def _check_diagnostics(
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> None:
  """Checks `diagnostics` up front, whatever trajectories they get.

  Args:
    diagnostics: The schema diagnostics passed to compute.

  Raises:
    ValueError: If one of `diagnostics` has a column named like a core column
      (`COLUMN_DTYPES`), which its run-level hooks also receive, or two of them
      share a `NAMESPACE`.
  """
  seen: dict[str, schema_diagnostics.SchemaDiagnostics] = {}
  for d in diagnostics:
    shadowed = d.COLUMN_DTYPES.keys() & COLUMN_DTYPES.keys()
    if shadowed:
      raise ValueError(
          f"{type(d).__name__}: columns {sorted(shadowed)} have the names of"
          " core columns of RunStats.df."
      )
    if d.NAMESPACE in seen:
      raise ValueError(
          "Schema diagnostics must have distinct namespaces;"
          f" {type(seen[d.NAMESPACE]).__name__} and {type(d).__name__} share"
          f" {d.NAMESPACE!r}."
      )
    seen[d.NAMESPACE] = d


# The core columns that come from fields of every `TrajectoryMetadata`, so that
# metadata alone determines them. The others need the steps: `tokens_*` too,
# since they are summed over the steps unless `final_metrics` reports tokens.
_METADATA_CORE_COLUMN_DTYPES: Mapping[str, str] = types.MappingProxyType({
    "trajectory_id": "string",
    "status": "string",
    "total_reward": "float64",
})

COLUMN_DTYPES: Mapping[str, str] = types.MappingProxyType({
    **_METADATA_CORE_COLUMN_DTYPES,
    **{f"steps_{field}": "int64" for field in StepCounts._fields},
    # Capitalized "Int64" is pandas' nullable integer dtype: each token count
    # may be unreported.
    **{f"tokens_{field}": "Int64" for field in TokenCounts._fields},
    "num_tool_calls": "int64",
    "num_repeat_tool_calls": "int64",
})

# The core columns that only the steps determine, by nullable dtype: all but
# those of the metadata and the tokens, which `final_metrics` may report. They
# are derived so that `RunStats.from_metadata` leaves a new core column null
# instead of reporting the 0 or False of a trajectory without steps.
_STEP_COLUMN_DTYPES: Mapping[str, str] = types.MappingProxyType({
    column: {"int64": "Int64", "bool": "boolean"}.get(dtype, dtype)
    for column, dtype in COLUMN_DTYPES.items()
    if column not in _METADATA_CORE_COLUMN_DTYPES
    and not column.startswith("tokens_")
})


def _run_frame(
    trajectories: Iterable[_Trajectory],
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> tuple[pd.DataFrame, collections.Counter[str], dict[str, pd.Index]]:
  """Returns the per-trajectory frame of a run, before any run-level hook runs.

  Args:
    trajectories: The trajectories of the run, iterated once.
    diagnostics: The schema diagnostics to compute.

  Returns:
    The frame, as `RunStats.df`; the number of calls of each tool across the
    run, in first-seen order; and the labels of the rows of the frame whose
    trajectories are instances of the `SCHEMA` of each active diagnostics, by
    `NAMESPACE`, in the order of `diagnostics`.

  Raises:
    ValueError: If two `diagnostics` share a `NAMESPACE`, a diagnostics has a
      column named like a core column, or a diagnostics' `compute_columns()`
      does not return exactly the columns of its `COLUMN_DTYPES`.
    TypeError: If a diagnostics' `compute_columns()` returns a value that does
      not fit its column's dtype.
  """
  _check_diagnostics(diagnostics)
  rows = []
  tool_counts = collections.Counter[str]()
  # The positions of the trajectories of each schema, by `NAMESPACE`; they
  # are also the labels of their rows in `df`.
  schema_rows = collections.defaultdict[str, list[int]](list)
  for position, trajectory in enumerate(trajectories):
    stats = TrajectoryStats.from_trajectory(trajectory, diagnostics=diagnostics)
    tool_counts.update(stats.tool_call_names)
    for namespace in stats.schema_stats:
      schema_rows[namespace].append(position)
    rows.append(stats.to_row())
  active = tuple(d for d in diagnostics if d.NAMESPACE in schema_rows)
  column_dtypes = dict(COLUMN_DTYPES)
  for d in active:
    for column, dtype in d.COLUMN_DTYPES.items():
      column_dtypes[schema_column(d.NAMESPACE, column)] = dtype
  # Built as `object` so that values reach their dtype unchanged: inference
  # would first turn an integer column with a null into float64.
  df = pd.DataFrame(rows, columns=list(column_dtypes), dtype=object).astype(
      column_dtypes
  )
  active_rows = {
      d.NAMESPACE: pd.Index(schema_rows[d.NAMESPACE]) for d in active
  }
  return df, tool_counts, active_rows


@dataclasses.dataclass(frozen=True)
class RunStats:
  """Aggregated statistics across a collection of trajectories (a run).

  The per-trajectory figures are the rows of `df`; every run-level quantity is a
  reduction over its columns.

  Attributes:
    df: One row per trajectory, in the order the trajectories were given, with
      the columns and dtypes of `COLUMN_DTYPES` (except that `from_metadata`
      uses nullable `"Int64"` for the step and tool-call columns, filled with
      nulls), followed by the columns of each matching schema diagnostics as
      `{NAMESPACE}__{column}` (see `TrajectoryStats.to_row`). Unreported
      quantities are null. See `from_metadata` for a run built without its
      steps.
    tool_counts: Read-only mapping from tool name to its number of calls across
      the run, keyed in first-seen order. None if the run was built without its
      steps.
    schema_stats: The `summarize()` result of each schema diagnostics active in
      the run, by `NAMESPACE`, in the order passed. Computed once, from
      `columns_of()`, when the run is built.
    num_total_trajectories: Total number of trajectories in the run, or None if
      equal to the number of loaded trajectories in `df`.
  """

  df: pd.DataFrame
  tool_counts: Mapping[str, int] | None
  schema_stats: Mapping[str, Mapping[str, schema_diagnostics.JsonValue]]
  num_total_trajectories: int | None = None
  # The labels of the rows of `df` whose trajectories are instances of the
  # `SCHEMA` of each active schema diagnostics, by `NAMESPACE`: the rows that
  # its run-level hooks receive (see `columns_of`).
  _schema_rows: Mapping[str, pd.Index] = dataclasses.field(
      default_factory=dict, repr=False
  )
  # False when built without steps (`from_metadata`), so `steps` distinguishes
  # unreported steps from an empty run with 0 steps independently of
  # `tool_counts`.
  _has_steps: bool = True

  @classmethod
  def from_trajectories(
      cls,
      trajectories: Iterable[_Trajectory],
      num_total_trajectories: int | None = None,
      *,
      diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
  ) -> RunStats:
    """Derives per-trajectory and aggregate statistics for `trajectories`.

    Args:
      trajectories: The trajectories to summarize, iterated once.
      num_total_trajectories: Total number of trajectories in the run, or None
        if all of them are given.
      diagnostics: Schema diagnostics to compute. One is active in the run if
        any trajectory is an instance of its `SCHEMA`; the other trajectories
        get nulls in its columns, and its run-level hooks don't see them.

    Raises:
      ValueError: If two `diagnostics` share a `NAMESPACE`, a diagnostics has a
        column named like a core column of `df`, a diagnostics'
        `compute_columns()` does not return exactly the columns of its
        `COLUMN_DTYPES`, or its `compute_run_summary()` returns a non-finite
        float.
      TypeError: If a diagnostics' `compute_columns()` returns a value that does
        not fit its column's dtype, or its `compute_run_summary()` returns a
        value that is not JSON serializable.
    """
    df, tool_counts, active_rows = _run_frame(trajectories, diagnostics)
    return cls(
        df=df,
        tool_counts=types.MappingProxyType(tool_counts),
        schema_stats=types.MappingProxyType({
            d.NAMESPACE: d.summarize(
                _columns_of(df, d, active_rows[d.NAMESPACE])
            )
            for d in diagnostics
            if d.NAMESPACE in active_rows
        }),
        num_total_trajectories=(
            num_total_trajectories
            if num_total_trajectories is not None
            else len(df)
        ),
        _schema_rows=types.MappingProxyType(active_rows),
    )

  @classmethod
  def from_metadata(
      cls,
      records: Iterable[trajectory_lib.TrajectoryMetadata],
      num_total_trajectories: int | None = None,
      *,
      diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
  ) -> RunStats:
    """Derives the statistics that metadata alone determines, without any step.

    What needs the steps is unreported: `steps` and `tool_counts` are None, and
    the step and tool call columns of `df` are null (`Int64`). So are the tokens
    of a trajectory whose `final_metrics` reports none. A trajectory that the
    store holds only in part keeps the status and reward of its metadata, which
    a store clears when it reads the steps.

    Args:
      records: The metadata of the trajectories to summarize, iterated once.
      num_total_trajectories: Total number of trajectories in the run, or None
        if all of them are given.
      diagnostics: Schema diagnostics whose `METADATA_COLUMNS` `df` gets when
        any record's trajectory (see `TrajectoryMetadata.create_trajectory`) is
        an instance of the diagnostics' `SCHEMA`. None is active in the run, as
        its run summary may need the steps.

    Raises:
      ValueError: If `diagnostics` are invalid, as in `metadata_frame`.
      TypeError: If a diagnostics' `compute_columns()` returns a value that does
        not fit its column's dtype.
    """
    _check_diagnostics(diagnostics)
    rows, seen_namespaces = _rows_without_steps(records, diagnostics)
    active = tuple(d for d in diagnostics if d.NAMESPACE in seen_namespaces)
    dtypes = {
        **COLUMN_DTYPES,
        **_STEP_COLUMN_DTYPES,
        **metadata_column_dtypes(active),
    }
    step_nulls = dict.fromkeys(_STEP_COLUMN_DTYPES)
    df = pd.DataFrame(
        [row | step_nulls for row in rows], columns=list(dtypes), dtype=object
    ).astype(dtypes)
    return cls(
        df=df,
        tool_counts=None,
        schema_stats=types.MappingProxyType({}),
        num_total_trajectories=(
            num_total_trajectories
            if num_total_trajectories is not None
            else len(df)
        ),
        _has_steps=False,
    )

  @property
  def num_trajectories(self) -> int:
    """Returns the number of trajectories in the run."""
    return len(self.df)

  @property
  def steps(self) -> StepCounts | None:
    """Returns the step counts summed across the run, split by source.

    None if the run was built without its steps (see `from_metadata`).
    """
    if not self._has_steps:
      return None
    return StepCounts(
        agent=int(self.df["steps_agent"].sum()),
        user=int(self.df["steps_user"].sum()),
        system=int(self.df["steps_system"].sum()),
        other=int(self.df["steps_other"].sum()),
    )

  @property
  def num_with_tokens(self) -> int:
    """Returns the number of trajectories that report any token count."""
    token_columns = [f"tokens_{field}" for field in TokenCounts._fields]
    return int(self.df[token_columns].notna().any(axis=1).sum())

  @property
  def tokens(self) -> TokenCounts | None:
    """Returns the token counts summed across the run, or None if none reported.

    Each of `prompt`, `completion` and `cached` is summed over the trajectories
    that report it, and stays None if none of them does. A run normally comes
    from one producer; if its trajectories report different fields, the sums
    (and hence `total`) cover different trajectories.
    """
    # `min_count=1` keeps a field with no reported value null instead of 0.
    return TokenCounts.from_fields(
        *(self.df[f"tokens_{f}"].sum(min_count=1) for f in TokenCounts._fields)
    )

  @property
  def status_counts(self) -> Mapping[str, int]:
    """Returns a read-only mapping from status to its number of trajectories.

    Trajectories that report no status are not counted.
    """
    counts = self.df["status"].value_counts(sort=False)
    return types.MappingProxyType(
        {str(status): int(count) for status, count in counts.items()}
    )

  @property
  def num_with_status(self) -> int:
    """Returns the number of trajectories that report a status."""
    return int(self.df["status"].notna().sum())

  @property
  def num_with_reward(self) -> int:
    """Returns the number of trajectories that report a reward."""
    return int(self.df["total_reward"].notna().sum())

  @property
  def mean_reward(self) -> float | None:
    """Returns the mean `total_reward`, or None if no trajectory reports one."""
    if self.num_with_reward == 0:
      return None
    return float(self.df["total_reward"].mean())

  @property
  def reward_signs_by_status(self) -> Mapping[str, RewardSignCounts]:
    """Returns a read-only mapping from status to its reward sign counts.

    Statuses are keyed in first-seen order, like `status_counts`. Trajectories
    that report no status are not counted.
    """
    reported = self.df[self.df["status"].notna()]
    reward = reported["total_reward"]
    # The columns follow the order of the `RewardSignCounts` fields.
    counts = (
        pd.DataFrame({
            "positive": reward.gt(0),
            "non_positive": reward.le(0),
            "unscored": reward.isna(),
        })
        .groupby(reported["status"], sort=False)
        .sum()
    )
    return types.MappingProxyType({
        str(status): RewardSignCounts(*map(int, row))
        for status, *row in counts.itertuples()
    })

  def columns_of(
      self, diagnostics: schema_diagnostics.SchemaDiagnostics
  ) -> pd.DataFrame:
    """Returns the frame that the run-level hooks of `diagnostics` receive.

    `compute_run_summary` and `format_summary_columns` get one row per
    trajectory of its `SCHEMA`, under its label in `df`: the core columns
    (`COLUMN_DTYPES`) under their names, then the columns of `diagnostics`
    under their own names.

    Args:
      diagnostics: An active schema diagnostics of the run.

    Raises:
      KeyError: If `diagnostics` is not active in the run.
    """
    if diagnostics.NAMESPACE not in self.schema_stats:
      raise KeyError(
          f"Schema diagnostics {diagnostics.NAMESPACE!r} is not active in the"
          " run."
      )
    return _columns_of(
        self.df, diagnostics, self._schema_rows[diagnostics.NAMESPACE]
    )

  def to_json_dict(self) -> RunStatsJson:
    """Returns the totals as a plain JSON-serializable dict."""
    status_counts = collections.Counter(self.status_counts).most_common()
    tool_counts = (
        dict(collections.Counter(self.tool_counts).most_common())
        if self.tool_counts is not None
        else None
    )
    steps = self.steps
    tokens = self.tokens
    reward_signs = self.reward_signs_by_status
    return RunStatsJson(
        num_trajectories=self.num_trajectories,
        num_total_trajectories=(
            self.num_total_trajectories
            if self.num_total_trajectories is not None
            else self.num_trajectories
        ),
        steps=steps.to_json_dict() if steps is not None else None,
        tokens=tokens.to_json_dict() if tokens is not None else None,
        num_with_tokens=self.num_with_tokens,
        status_counts=dict(status_counts),
        num_with_status=self.num_with_status,
        reward_signs_by_status={
            status: reward_signs[status].to_json_dict()
            for status, _ in status_counts
        },
        mean_reward=self.mean_reward,
        num_with_reward=self.num_with_reward,
        tool_counts=tool_counts,
        schema_stats={
            namespace: dict(summary)
            for namespace, summary in self.schema_stats.items()
        },
    )

  def to_json_records(
      self, *, rows: pd.Series | None = None
  ) -> list[dict[str, schema_diagnostics.JsonScalar]]:
    """Returns the rows of `df` as JSON-serializable records, nulls as None.

    `to_dict` yields native Python values (unlike `to_json`, which rounds floats
    to 10 significant digits); only the nulls need mapping to None.

    Args:
      rows: A boolean mask aligned with `df` that selects the rows to return, or
        None to return every row.
    """
    df = self.df if rows is None else self.df[rows]
    return [
        {k: None if pd.isna(v) else v for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


def metadata_column_dtypes(
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> Mapping[str, str]:
  """Returns the columns of `RunStats.df` that metadata alone determines.

  They are `trajectory_id`, `status` and `total_reward`, then the
  `METADATA_COLUMNS` of each of `diagnostics` as `{NAMESPACE}__{column}`, in
  the order of its `COLUMN_DTYPES`.

  Args:
    diagnostics: The schema diagnostics that `RunStats.df` is computed with.

  Returns:
    The dtype of each column, by `RunStats.df` name.

  Raises:
    ValueError: If two `diagnostics` share a `NAMESPACE`, or a diagnostics has
      a column named like a core column of `RunStats.df`.
  """
  _check_diagnostics(diagnostics)
  dtypes = dict(_METADATA_CORE_COLUMN_DTYPES)
  for d in diagnostics:
    for column, dtype in d.COLUMN_DTYPES.items():
      if column in d.METADATA_COLUMNS:
        dtypes[schema_column(d.NAMESPACE, column)] = dtype
  return types.MappingProxyType(dtypes)


def metadata_frame(
    records: Iterable[trajectory_lib.TrajectoryMetadata],
    *,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
) -> pd.DataFrame:
  """Returns the columns that metadata alone determines, without any step.

  Each record becomes a trajectory with no steps, which
  `TrajectoryStats.from_trajectory` summarizes as it does for `RunStats.df`.
  Each value therefore equals the one that `RunStats.df` reports for the full
  trajectory, as long as the diagnostics list in `METADATA_COLUMNS` only
  columns that do not depend on the steps. Only the diagnostics that list
  `METADATA_COLUMNS` see these trajectories.

  Args:
    records: The metadata of the trajectories, iterated once.
    diagnostics: The schema diagnostics that `RunStats.df` is computed with.

  Returns:
    One row per record, in order, with the columns and dtypes of
    `metadata_column_dtypes(diagnostics)`. The columns of a diagnostics are
    null in the rows of trajectories that are not instances of its `SCHEMA`,
    as in `RunStats.df`.

  Raises:
    ValueError: If two `diagnostics` share a `NAMESPACE`, a diagnostics has a
      column named like a core column of `RunStats.df`, or a diagnostics that
      lists `METADATA_COLUMNS` has a `compute_columns()` that does not return
      exactly the columns of its `COLUMN_DTYPES`.
    TypeError: If such a `compute_columns()` returns a value that does not fit
      its column's dtype.
  """
  # `metadata_column_dtypes` checks `diagnostics` first, even without records.
  dtypes = metadata_column_dtypes(diagnostics)
  rows, _ = _rows_without_steps(records, diagnostics)
  # As in `RunStats.from_trajectories`: built as `object` so that values reach
  # their dtype unchanged. `columns` drops the step-derived columns, and leaves
  # the columns of a diagnostics null in the rows of other schemas.
  return pd.DataFrame(rows, columns=list(dtypes), dtype=object).astype(
      dict(dtypes)
  )


def _rows_without_steps(
    records: Iterable[trajectory_lib.TrajectoryMetadata],
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> tuple[list[dict[str, schema_diagnostics.JsonScalar]], set[str]]:
  """Returns the `RunStats.df` row of each record, as a trajectory of no steps.

  Only the values that metadata determines are those of the full trajectory.

  Args:
    records: The metadata of the trajectories, iterated once.
    diagnostics: The schema diagnostics to compute. Only those that list
      `METADATA_COLUMNS` see these trajectories.

  Returns:
    The rows and the `NAMESPACE` of each diagnostics that matched at least one
    record.
  """
  listing = tuple(d for d in diagnostics if d.METADATA_COLUMNS)
  rows: list[dict[str, schema_diagnostics.JsonScalar]] = []
  seen_namespaces: set[str] = set()
  for record in records:
    traj_stats = TrajectoryStats.from_trajectory(
        record.create_trajectory(), diagnostics=listing
    )
    seen_namespaces.update(traj_stats.schema_stats)
    rows.append(traj_stats.to_row())
  return rows, seen_namespaces


def group_key(
    metadata: trajectory_lib.TrajectoryMetadata,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> str | None:
  """Returns the key of the group of a trajectory, given its metadata.

  Args:
    metadata: The listed metadata of a trajectory of any schema, or the
      trajectory itself.
    diagnostics: The schema diagnostics that define groups (see
      `SchemaDiagnostics.group_key`).

  Returns:
    The first group key that `diagnostics` give the trajectory, in the order
    passed, or None if none does: the trajectory is then a group of one.
  """
  for d in diagnostics:
    key = d.group_key(metadata)
    if key is not None:
      return key
  return None


def group_summaries(
    group: Sequence[_Trajectory],
    metrics: Mapping[str, trajectory_lib.TrajectoryMetrics | None],
    *,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> dict[str, dict[str, Mapping[str, schema_diagnostics.JsonValue]]]:
  """Returns the summaries of the group of some of its trajectories.

  A trajectory's group is summarized by each of `diagnostics` that defines it:
  each diagnostics of the trajectory's schema whose `group_key` gives it the
  key of its group (the first key that `diagnostics` give it, see `group_key`).
  Its `summarize_group` receives the trajectories of the group that it gives
  that key, in order, as its run-level hooks receive a run (see
  `RunStats.columns_of`), with rows labeled by their position in `group`.

  Args:
    group: The trajectories of one group, e.g. in store order: all those to
      which `group_key` gives one key. No two of them may have the same ID.
    metrics: The metrics of each trajectory of `group` to summarize, by
      trajectory ID, or None for one that the store has no metrics for. A
      trajectory without an ID cannot be summarized.
    diagnostics: The schema diagnostics, which define the groups and summarize
      them.

  Returns:
    For each trajectory ID of `metrics`, in order, the `summarize_group()`
    result of each diagnostics that defines its group, by `NAMESPACE`.

  Raises:
    ValueError: If `group_key` does not give all the trajectories of `group`
      one key, two of them have the same ID, or `metrics` has a key that is not
      the ID of a trajectory of `group`. Also if two `diagnostics` share a
      `NAMESPACE`, a diagnostics has a column named like a core column, a
      diagnostics' `compute_columns()` does not return exactly the columns of
      its `COLUMN_DTYPES`, or its `compute_group_summary()` returns a
      non-finite float.
    TypeError: If a diagnostics' `compute_columns()` returns a value that does
      not fit its column's dtype, or its `compute_group_summary()` returns a
      value that is not JSON serializable.
  """
  keys = {group_key(trajectory, diagnostics) for trajectory in group}
  if len(keys) != 1 or None in keys:
    raise ValueError(
        "The trajectories of a group must all have the same group key, not"
        f" None; got {sorted(keys, key=repr)}."
    )
  (key,) = keys
  # A trajectory without an ID is in the group, but `metrics` cannot name it.
  id_counts = collections.Counter(
      trajectory.trajectory_id
      for trajectory in group
      if trajectory.trajectory_id is not None
  )
  duplicates = [
      trajectory_id for trajectory_id, count in id_counts.items() if count > 1
  ]
  if duplicates:
    raise ValueError(
        "The trajectories of a group must have distinct IDs; got"
        f" {duplicates} more than once in the group {key!r}."
    )
  rows: dict[str, int] = {
      trajectory.trajectory_id: row
      for row, trajectory in enumerate(group)
      if trajectory.trajectory_id is not None
  }
  unknown = [
      trajectory_id for trajectory_id in metrics if trajectory_id not in rows
  ]
  if unknown:
    raise ValueError(f"Trajectories {unknown} are not in the group {key!r}.")
  df, _, schema_rows = _run_frame(group, diagnostics)
  # The frame of the group that each active diagnostics summarizes, built once:
  # the rows of its schema that it gives the key, labeled by their position in
  # `group`. A diagnostics that gives none of them the key summarizes nothing.
  frames: list[tuple[schema_diagnostics.SchemaDiagnostics, pd.DataFrame]] = []
  for d in diagnostics:
    if d.NAMESPACE in schema_rows:
      keyed = [
          row
          for row in schema_rows[d.NAMESPACE]
          if d.group_key(group[row]) == key
      ]
      if keyed:
        frames.append((d, _columns_of(df, d, pd.Index(keyed))))
  return {
      trajectory_id: {
          # A copy for each call, as a hook may change the frame it gets.
          d.NAMESPACE: d.summarize_group(
              frame.copy(), rows[trajectory_id], trajectory_metrics
          )
          for d, frame in frames
          if rows[trajectory_id] in frame.index
      }
      for trajectory_id, trajectory_metrics in metrics.items()
  }
