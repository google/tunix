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

"""Parses the conditions that select trajectories.

A condition has the form `COLUMN OP VALUE`, e.g. `status=SUCCEEDED` or
`total_reward<=0`, where COLUMN is a column of `RunStats.df` and OP is one of
`=`, `!=`, `<`, `<=`, `>` and `>=`. `parse_conditions` checks conditions
against the columns of `RunStats.df` before any trajectory is read.
"""

from collections.abc import Sequence
import dataclasses
import math
import re
from typing import Literal, TypeGuard, get_args

from tunix.dist_rl.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.dist_rl.trajectory.explorer.diagnostics import stats

ConditionOp = Literal["=", "!=", "<", "<=", ">", ">="]
ConditionValue = str | int | float | bool

# A column name, an operator and a value, with optional spaces around the
# operator. The pattern is anchored at the start, so the operator is the first
# one after the column name and later characters stay in the value
# (`prompt_id=a=b` has the value `a=b`). `==` is matched only to reject it.
_CONDITION = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|!=|==|=|<|>)\s*(.*?)\s*$"
)
_OPERATORS: frozenset[str] = frozenset(get_args(ConditionOp))
_ORDERING_OPERATORS: frozenset[ConditionOp] = frozenset({"<", "<=", ">", ">="})
_INTEGER_DTYPES = frozenset({"int64", "Int64"})
_FLOAT_DTYPES = frozenset({"float64", "Float64"})
# The dtypes that ordering operators apply to. Checked explicitly rather than
# with `pd.api.types.is_numeric_dtype`, which accepts "boolean".
_NUMERIC_DTYPES = _INTEGER_DTYPES | _FLOAT_DTYPES
# A value starting with one of these comes from a mistyped operator, such as
# `=>` in `status=>X` or `<>` in `total_reward<>0`.
_OPERATOR_CHARACTERS = "=<>!"
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


class ConditionError(ValueError):
  """A condition that is malformed or does not fit its column."""


@dataclasses.dataclass(frozen=True)
class Condition:
  """A parsed condition on one column of `RunStats.df`.

  Attributes:
    column: The `RunStats.df` name of the column, e.g. `tunix__prompt_id`.
    op: The operator: `=`, `!=`, `<`, `<=`, `>` or `>=`.
    value: The value, parsed according to the dtype of the column.
  """

  column: str
  op: ConditionOp
  value: ConditionValue


def parse_conditions(
    texts: Sequence[str],
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> tuple[Condition, ...]:
  """Parses conditions on the columns of `RunStats.df`.

  A condition may name a core column (`stats.COLUMN_DTYPES`, e.g.
  `total_reward`) or a column of one of `diagnostics`, hidden ones included,
  by its short name (`prompt_id`) or its `RunStats.df` name
  (`tunix__prompt_id`). Its value is parsed according to the column's dtype:
  `true` or `false` (any case) for a boolean, an integer within the int64 range
  for an integer, a finite number for a float, and the text itself for a
  string, upper-cased for `status` as `RunStats.df` reports statuses.

  A value may not start with `=`, `<`, `>` or `!`, whatever the dtype of its
  column, so that a mistyped operator, such as `=!` for `!=` in
  `status=!FAILED`, is rejected rather than read as part of the value. There
  is no quoting or escape, so a string column cannot be filtered on such a
  value, e.g. `prompt_id=<unk>`.

  Args:
    texts: The conditions as typed, e.g. `["status=SUCCEEDED"]`.
    diagnostics: The schema diagnostics whose columns conditions may name.

  Returns:
    The parsed conditions, in order.

  Raises:
    ConditionError: If a condition is not of the form `COLUMN OP VALUE`, uses
      an unknown operator, names an unknown or ambiguous column, applies an
      ordering operator to a column that is not numeric, or has a value that
      does not fit the dtype of its column.
    ValueError: If two `diagnostics` share a `NAMESPACE`, or a diagnostics has
      a column named like a core column of `RunStats.df`.
  """
  stats.metadata_column_dtypes(diagnostics)
  return tuple(_parse_condition(text, diagnostics) for text in texts)


def _is_condition_op(op: str) -> TypeGuard[ConditionOp]:
  """Returns whether `op` is one of the six supported operators."""
  return op in _OPERATORS


def _parse_condition(
    text: str, diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics]
) -> Condition:
  """Parses one condition; see `parse_conditions`."""
  match = _CONDITION.fullmatch(text)
  if match is None:
    raise ConditionError(
        f"invalid condition {text!r}: expected COLUMN OP VALUE, where OP is"
        " one of =, !=, <, <=, >, >=. Quote conditions that contain < or >,"
        " e.g. 'total_reward<=0'."
    )
  name, op, raw_value = match.groups()
  if not _is_condition_op(op):
    hint = "; use '='." if op == "==" else "."
    raise ConditionError(
        f"invalid condition {text!r}: unknown operator {op!r}{hint}"
    )
  if not raw_value:
    raise ConditionError(f"invalid condition {text!r}: missing value.")
  unprefixed = raw_value.lstrip(_OPERATOR_CHARACTERS)
  if unprefixed != raw_value:
    # The operator as typed, spaces included: `< =` in `total_reward< =0`.
    end = match.start(3) + len(raw_value) - len(unprefixed)
    raise ConditionError(
        f"invalid condition {text!r}: unknown operator"
        f" {text[match.start(2) : end]!r}."
    )
  column, dtype = _resolve_column(text, name, diagnostics)
  if op in _ORDERING_OPERATORS and dtype not in _NUMERIC_DTYPES:
    raise ConditionError(
        f"invalid condition {text!r}: {op} needs a numeric column, but"
        f" {name} is {dtype}."
    )
  value = _parse_value(text, name, dtype, raw_value)
  return Condition(column=column, op=op, value=value)


def _resolve_column(
    text: str,
    name: str,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> tuple[str, str]:
  """Returns the `RunStats.df` name and the dtype of the column `name`.

  Args:
    text: The condition as typed, for error messages.
    name: A core column, or the short or `RunStats.df` name of a column of one
      of `diagnostics`.
    diagnostics: The schema diagnostics whose columns may be named.

  Raises:
    ConditionError: If no column has that name, or two diagnostics have a
      column of that short name.
  """
  if name in stats.COLUMN_DTYPES:
    return name, stats.COLUMN_DTYPES[name]
  short_matches = []
  for d in diagnostics:
    for column, dtype in d.COLUMN_DTYPES.items():
      df_column = stats.schema_column(d.NAMESPACE, column)
      if name == df_column:
        return df_column, dtype
      if name == column:
        short_matches.append((df_column, dtype))
  if len(short_matches) == 1:
    return short_matches[0]
  if short_matches:
    names = ", ".join(df_column for df_column, _ in short_matches)
    raise ConditionError(
        f"invalid condition {text!r}: column {name!r} is ambiguous; use one"
        f" of: {names}."
    )
  available = list(stats.COLUMN_DTYPES)
  for d in diagnostics:
    available.extend(c for c in d.COLUMN_DTYPES if c not in available)
  raise ConditionError(
      f"invalid condition {text!r}: unknown column {name!r}; available"
      f" columns: {', '.join(available)}."
  )


def _parse_value(
    text: str, name: str, dtype: str, raw_value: str
) -> ConditionValue:
  """Parses `raw_value` according to `dtype`; see `parse_conditions`.

  Args:
    text: The condition as typed, for error messages.
    name: The column as typed, for error messages.
    dtype: The dtype of the column.
    raw_value: The value as typed, without surrounding spaces.

  Returns:
    A bool for a boolean column, an int for an integer column, a float for a
    float column, and a str otherwise.

  Raises:
    ConditionError: If `raw_value` does not fit `dtype`.
  """
  if dtype == "boolean":
    lowered = raw_value.lower()
    if lowered not in ("true", "false"):
      raise ConditionError(
          f"invalid condition {text!r}: {name} is boolean; expected true or"
          f" false, got {raw_value!r}."
      )
    return lowered == "true"
  if dtype in _INTEGER_DTYPES:
    try:
      integer = int(raw_value)
    except ValueError as e:
      raise ConditionError(
          f"invalid condition {text!r}: {name} holds integers; got"
          f" {raw_value!r}."
      ) from e
    if not _INT64_MIN <= integer <= _INT64_MAX:
      raise ConditionError(
          f"invalid condition {text!r}: {raw_value} is out of the int64 range."
      )
    return integer
  if dtype in _FLOAT_DTYPES:
    try:
      number = float(raw_value)
    except ValueError as e:
      raise ConditionError(
          f"invalid condition {text!r}: {name} holds numbers; got"
          f" {raw_value!r}."
      ) from e
    if not math.isfinite(number):
      raise ConditionError(
          f"invalid condition {text!r}: expected a finite number, got"
          f" {raw_value!r}."
      )
    return number
  return raw_value.upper() if name == "status" else raw_value
