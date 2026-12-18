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

"""Schema diagnostics: statistics specific to one trajectory schema.

A `SchemaDiagnostics` subclass declares the columns, run summary and output
lines that one `TrajectoryMetadata` subclass contributes to the explorer:

  class AcmeEvalDiagnostics(SchemaDiagnostics[EvalTrajectoryMetadata]):
    COLUMN_DTYPES = {"verdict": "string", "latency_ms": "Float64"}

The schema may also be a `Trajectory` subclass, so that `compute_columns` can
read the steps, as `TunixDiagnostics` does with `TunixTrajectory`. Diagnostics
are not registered; callers pass instances explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
import types
from typing import Any, ClassVar, Generic, TypeVar, final, get_args, get_origin

import pandas as pd
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory.explorer.diagnostics import formatting

JsonScalar = str | int | float | bool | None
JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]

MetadataT = TypeVar("MetadataT", bound=trajectory_lib.TrajectoryMetadata)

# The supported column dtypes, each with the types of the non-null values that
# a column of the dtype holds.
_NULLABLE_DTYPES: Mapping[str, tuple[type[Any], ...]] = types.MappingProxyType({
    "string": (str,),
    "Int64": (int,),
    "Float64": (int, float),
    "boolean": (bool,),
})

# An `EXTENSIONS_KEY` of the form `_<namespace>_extensions`, capturing the
# namespace: lowercase snake case without leading, trailing or double
# underscores.
_EXTENSIONS_KEY_PATTERN = re.compile(
    r"_([a-z][a-z0-9]*(?:_[a-z0-9]+)*)_extensions"
)


class SchemaDiagnostics(Generic[MetadataT]):
  """Diagnostics for one schema, a `TrajectoryMetadata` or `Trajectory` subclass.

  A subclass passes its schema as the generic parameter, declares its columns in
  `COLUMN_DTYPES`, and may override `compute_columns`, `compute_run_summary`,
  `group_key`, `compute_group_summary` and the `format_*` hooks, which all have
  defaults. `extract`, `summarize` and `summarize_group` are final. Instances
  hold no state.

  `compute_columns` and `format_show_header` are called only for trajectories
  that are instances of the schema, and `compute_run_summary` and
  `format_summary_columns` receive only their rows of the run: the core columns
  of `RunStats.df` (`stats.COLUMN_DTYPES`, e.g. `df["total_reward"]`), then
  this class's columns under their own names (e.g. `df["masked_out"]`). A
  column must therefore not have the name of a core column. Unlike these hooks,
  `group_key` receives the listed metadata of every trajectory, whatever its
  schema, so an override returns None for metadata of other schemas.

  Attributes:
    SCHEMA: The generic parameter of the class's `SchemaDiagnostics[X]` base.
    NAMESPACE: The key this class's values are reported under, derived from
      `SCHEMA.EXTENSIONS_KEY` ("_tunix_extensions" -> "tunix").
    COLUMN_DTYPES: The nullable pandas dtype of each column: "string", "Int64",
      "Float64" or "boolean".
    HIDDEN_COLUMNS: Columns of `COLUMN_DTYPES` that the default
      `format_show_header` and `format_summary_columns` leave out, e.g. inputs
      of the run summary that are not worth printing per trajectory. They are
      still extracted, so they reach `RunStats.df` and the JSON output. Empty by
      default.
    METADATA_COLUMNS: Columns of `COLUMN_DTYPES` whose `compute_columns` value
      depends only on the record's metadata, never on its steps.
      `stats.metadata_frame` computes them without loading any step, by calling
      `compute_columns` on a trajectory with no steps: a class that lists any
      column must accept one (the values of its other columns are discarded).
      Commands may filter trajectories on these columns before loading their
      steps, so listing a column that depends on the steps makes such filters
      miss trajectories. Empty by default.
  """

  SCHEMA: ClassVar[type[trajectory_lib.TrajectoryMetadata]]
  NAMESPACE: ClassVar[str]
  COLUMN_DTYPES: ClassVar[Mapping[str, str]]
  HIDDEN_COLUMNS: ClassVar[frozenset[str]] = frozenset()
  METADATA_COLUMNS: ClassVar[frozenset[str]] = frozenset()

  def __init_subclass__(cls, **kwargs: Any) -> None:
    """Derives `SCHEMA` and `NAMESPACE`, and validates the subclass.

    Args:
      **kwargs: Forwarded to `object.__init_subclass__`.

    Raises:
      TypeError: If the class does not subclass `SchemaDiagnostics[X]` directly
        for a `TrajectoryMetadata` subclass `X`, if `X.EXTENSIONS_KEY` does not
        have the form `_<namespace>_extensions`, if the class overrides
        `extract`, `summarize` or `summarize_group`, if a column name is not an
        identifier or its dtype is not nullable, or if `HIDDEN_COLUMNS` or
        `METADATA_COLUMNS` names a column that is not in `COLUMN_DTYPES`.
      AttributeError: If the class declares no `COLUMN_DTYPES`, or `X` has no
        `EXTENSIONS_KEY`.
    """
    super().__init_subclass__(**kwargs)
    cls.SCHEMA = _schema_of(cls)
    cls.NAMESPACE = _namespace_of(cls.SCHEMA)
    if "extract" in vars(cls):
      raise TypeError(
          f"{cls.__name__} overrides extract(); override compute_columns()"
          " instead."
      )
    if "summarize" in vars(cls):
      raise TypeError(
          f"{cls.__name__} overrides summarize(); override"
          " compute_run_summary() instead."
      )
    if "summarize_group" in vars(cls):
      raise TypeError(
          f"{cls.__name__} overrides summarize_group(); override"
          " compute_group_summary() instead."
      )
    for column, dtype in cls.COLUMN_DTYPES.items():
      if not column.isidentifier():
        raise TypeError(
            f"{cls.__name__}: column {column!r} is not an identifier."
        )
      if dtype not in _NULLABLE_DTYPES:
        raise TypeError(
            f"{cls.__name__}: column {column!r} has dtype {dtype!r}; expected"
            f" a nullable dtype, one of {list(_NULLABLE_DTYPES)}."
        )
    unknown_hidden = cls.HIDDEN_COLUMNS.difference(cls.COLUMN_DTYPES)
    if unknown_hidden:
      raise TypeError(
          f"{cls.__name__}: HIDDEN_COLUMNS {sorted(unknown_hidden)} are not"
          " columns of COLUMN_DTYPES."
      )
    unknown_metadata = cls.METADATA_COLUMNS.difference(cls.COLUMN_DTYPES)
    if unknown_metadata:
      raise TypeError(
          f"{cls.__name__}: METADATA_COLUMNS {sorted(unknown_metadata)} are"
          " not columns of COLUMN_DTYPES."
      )

  @final
  def extract(self, record: MetadataT) -> Mapping[str, JsonScalar]:
    """Returns this class's value of each column for one record.

    The values are those of `compute_columns(record)`, in `COLUMN_DTYPES`
    order, with non-finite floats (NaN, inf) replaced by None.

    Args:
      record: A trajectory, or trajectory metadata, of this class's schema.

    Raises:
      ValueError: If `compute_columns` does not return exactly the columns of
        `COLUMN_DTYPES`.
      TypeError: If a value does not fit its column's dtype.
    """
    computed = self.compute_columns(record)
    if computed.keys() != self.COLUMN_DTYPES.keys():
      raise ValueError(
          f"{type(self).__name__}.compute_columns() returned columns"
          f" {list(computed)}; expected {list(self.COLUMN_DTYPES)}."
      )
    values: dict[str, JsonScalar] = {}
    for column, dtype in self.COLUMN_DTYPES.items():
      value = computed[column]
      if isinstance(value, float) and not math.isfinite(value):
        value = None
      if not _fits_dtype(value, dtype):
        raise TypeError(
            f"{type(self).__name__}.compute_columns() returned"
            f" {column}={value!r}, which does not fit dtype {dtype!r}."
        )
      values[column] = value
    return values

  def compute_columns(self, record: MetadataT) -> Mapping[str, JsonScalar]:
    """Returns the value of each of this class's columns for one record.

    `extract` checks and returns the result. The default reads the record's
    attribute named after each column.

    Args:
      record: A trajectory, or trajectory metadata, of this class's schema.

    Raises:
      AttributeError: If the record has no attribute named after a column.
    """
    return {column: getattr(record, column) for column in self.COLUMN_DTYPES}

  @final
  def summarize(self, df: pd.DataFrame) -> Mapping[str, JsonValue]:
    """Returns this class's run summary, computed from its columns.

    The summary is that of `compute_run_summary(df)`, checked to be standard
    JSON serializable.

    Args:
      df: The run's core columns, then this class's columns, one row per
        trajectory of the schema.

    Raises:
      TypeError: If `compute_run_summary` returns a value that is not JSON
        serializable, such as a numpy integer.
      ValueError: If `compute_run_summary` returns a non-finite float (NaN,
        inf), which standard JSON cannot represent.
    """
    run_summary = self.compute_run_summary(df)
    _check_json(f"{type(self).__name__}.compute_run_summary()", run_summary)
    return run_summary

  def compute_run_summary(self, df: pd.DataFrame) -> Mapping[str, JsonValue]:
    """Returns this class's run summary, computed from its columns.

    `summarize` checks and returns the result. The default returns an empty
    mapping.

    Args:
      df: The run's core columns, then this class's columns, one row per
        trajectory of the schema.
    """
    del df  # Unused.
    return {}

  def group_key(
      self, metadata: trajectory_lib.TrajectoryMetadata
  ) -> str | None:
    """Returns the key of the group that a listed trajectory belongs to.

    `summary --limit` loads whole groups, so that it never splits a group. It
    calls this on the metadata it lists, before any steps load. `show
    --show_group` calls it too, to find the group of each trajectory it shows,
    and `stats.group_summaries` to find the diagnostics that summarize the
    group (see `compute_group_summary`). The default returns None.

    Args:
      metadata: The listed metadata of a trajectory of any schema.

    Returns:
      The group key, or None if the trajectory is in no group, which makes it
      a group of one.
    """
    del metadata  # Unused.
    return None

  @final
  def summarize_group(
      self,
      group: pd.DataFrame,
      row_label: int,
      metrics: trajectory_lib.TrajectoryMetrics | None,
  ) -> Mapping[str, JsonValue]:
    """Returns this class's summary of the group of one trajectory.

    The summary is that of `compute_group_summary(group, row_label, metrics)`,
    checked to be standard JSON serializable.

    Args:
      group: The trajectories of the group, as `compute_group_summary` gets
        them.
      row_label: The label of the trajectory's row in `group`.
      metrics: The trajectory's recorded metrics, or None if it has none.

    Raises:
      TypeError: If `compute_group_summary` returns a value that is not JSON
        serializable, such as a numpy float32.
      ValueError: If `compute_group_summary` returns a non-finite float (NaN,
        inf), which standard JSON cannot represent.
    """
    group_summary = self.compute_group_summary(group, row_label, metrics)
    _check_json(f"{type(self).__name__}.compute_group_summary()", group_summary)
    return group_summary

  def compute_group_summary(
      self,
      group: pd.DataFrame,
      row_label: int,
      metrics: trajectory_lib.TrajectoryMetrics | None,
  ) -> Mapping[str, JsonValue]:
    """Returns the summary of the group of one trajectory of this class's schema.

    `summarize_group` checks and returns the result. Through it,
    `stats.group_summaries` calls this only for a trajectory whose group this
    class defines: one to which `group_key` gives the key of its group, the
    first key that the schema diagnostics give it (see `stats.group_key`). The
    summary may, e.g., compare the trajectory with the others of `group`. The
    default returns an empty mapping.

    Args:
      group: The trajectories that this class groups with the trajectory, itself
        included, i.e. those of its group that are of the schema and to which
        `group_key` gives the same key, in order. They come as the run-level
        hooks receive a run: the core columns of `RunStats.df`, then this
        class's columns under their own names.
      row_label: The label of the trajectory's row in `group`.
      metrics: The trajectory's metrics (see
        `TrajectoryReader.get_trajectories_metrics`), such as what a trainer
        recorded about it, or None if the store has none for it.
    """
    del group, row_label, metrics  # Unused.
    return {}

  # Presentation hooks, used only by the explorer's CLI commands.

  def format_show_header(
      self, values: Mapping[str, JsonScalar]
  ) -> Sequence[str]:
    """Returns the lines this class adds to a trajectory's header in `show`.

    The default returns one `column: value` line per column that is not in
    `HIDDEN_COLUMNS`, with `-` for None and Float64 values to 3 significant
    digits.

    Args:
      values: This class's `extract()` result for the trajectory.
    """
    lines = []
    for column, dtype in self.COLUMN_DTYPES.items():
      if column in self.HIDDEN_COLUMNS:
        continue
      spec = formatting.FLOAT_SPEC if dtype == "Float64" else ""
      lines.append(
          f"{column}: {formatting.format_optional(values[column], spec)}"
      )
    return lines

  def format_show_group(
      self, group_summary: Mapping[str, JsonValue]
  ) -> Sequence[str]:
    """Returns the lines this class adds to a header in `show --show_group`.

    They follow the lines of `format_show_header`. The default returns no
    lines.

    Args:
      group_summary: This class's `summarize_group()` result for the shown
        trajectory.
    """
    del group_summary  # Unused.
    return ()

  def format_summary_columns(
      self, df: pd.DataFrame
  ) -> Mapping[str, pd.Series]:
    """Returns the columns this class adds to the `summary` table, by header.

    The default returns each column that is not in `HIDDEN_COLUMNS` under its
    own name, with Float64 values formatted to 3 significant digits. A header
    must not already be in the table, as a base header (e.g. `reward`) or a
    header of another schema diagnostics: `table.render_trajectory_table`
    raises ValueError rather than overwrite that column.

    Args:
      df: The run's core columns, then this class's columns, one row per
        trajectory of the schema.
    """
    columns = {}
    for column, dtype in self.COLUMN_DTYPES.items():
      if column in self.HIDDEN_COLUMNS:
        continue
      if dtype == "Float64":
        columns[column] = df[column].map(
            lambda value: format(value, formatting.FLOAT_SPEC),
            na_action="ignore",
        )
      else:
        columns[column] = df[column]
    return columns

  def format_summary_totals(
      self, run_summary: Mapping[str, JsonValue], num_trajectories: int
  ) -> Sequence[str]:
    """Returns the lines this class adds to the run totals in `summary`.

    The default returns no lines.

    Args:
      run_summary: This class's `summarize()` result.
      num_trajectories: The number of trajectories in the run.
    """
    del run_summary, num_trajectories  # Unused.
    return ()


def _schema_of(
    cls: type[SchemaDiagnostics[Any]],
) -> type[trajectory_lib.TrajectoryMetadata]:
  """Returns the schema `X` of `cls`'s `SchemaDiagnostics[X]` base."""
  for base in types.get_original_bases(cls):
    if get_origin(base) is SchemaDiagnostics:
      (schema,) = get_args(base)
      if isinstance(schema, type) and issubclass(
          schema, trajectory_lib.TrajectoryMetadata
      ):
        return schema
  raise TypeError(
      f"{cls.__name__} must subclass SchemaDiagnostics[X] directly, where X is"
      " a TrajectoryMetadata subclass."
  )


def _namespace_of(schema: type[trajectory_lib.TrajectoryMetadata]) -> str:
  """Returns the namespace in `schema.EXTENSIONS_KEY` ("_tunix_extensions")."""
  match = _EXTENSIONS_KEY_PATTERN.fullmatch(schema.EXTENSIONS_KEY)
  if match is None:
    raise TypeError(
        f"{schema.__name__}.EXTENSIONS_KEY is {schema.EXTENSIONS_KEY!r};"
        " schema diagnostics need the form '_<namespace>_extensions', with a"
        " lowercase snake_case namespace."
    )
  return match.group(1)


def _fits_dtype(value: object, dtype: str) -> bool:
  """Returns whether a column of the nullable pandas `dtype` holds `value`.

  None fits every dtype, and a bool fits only "boolean".
  """
  if value is None:
    return True
  if isinstance(value, bool):
    return dtype == "boolean"
  return isinstance(value, _NULLABLE_DTYPES[dtype])


def _check_json(source: str, value: Mapping[str, JsonValue]) -> None:
  """Checks that `value` is standard JSON, as `json.dumps` writes it.

  Args:
    source: The hook that returned `value`, for error messages, e.g.
      "AcmeEvalDiagnostics.compute_run_summary()".
    value: The value to check.

  Raises:
    TypeError: If `value` holds a value that is not JSON serializable, such as
      a numpy integer.
    ValueError: If `value` holds a non-finite float (NaN, inf), which standard
      JSON cannot represent.
  """
  try:
    json.dumps(dict(value), allow_nan=False)
  except TypeError as e:
    raise TypeError(
        f"{source} returned a value that is not JSON serializable: {e}"
    ) from e
  except ValueError as e:
    raise ValueError(
        f"{source} returned a value that is not standard JSON: {e}"
    ) from e
