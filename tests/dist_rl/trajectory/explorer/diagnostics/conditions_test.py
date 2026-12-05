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

"""Unit tests for the conditions that select trajectories."""

from typing import ClassVar

from absl.testing import absltest
from absl.testing import parameterized
from tunix.dist_rl.trajectory import trajectory as trajectory_lib
from tunix.dist_rl.trajectory.explorer.diagnostics import conditions
from tunix.dist_rl.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.dist_rl.trajectory.explorer.diagnostics import tunix_diagnostics

_TUNIX_DIAGNOSTICS = (tunix_diagnostics.TunixDiagnostics(),)


class _EvalMetadata(trajectory_lib.TrajectoryMetadata):
  """A hypothetical evaluation schema that also records a prompt."""

  EXTENSIONS_KEY: ClassVar[str] = "_acme_eval_extensions"

  prompt_id: str | None = None


class _EvalDiagnostics(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
  COLUMN_DTYPES = {"prompt_id": "string"}


def _parse(*texts: str) -> tuple[conditions.Condition, ...]:
  """Parses `texts` against the core and Tunix columns."""
  return conditions.parse_conditions(texts, _TUNIX_DIAGNOSTICS)


class ParseConditionsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("equal", "status=SUCCEEDED", "status", "=", "SUCCEEDED"),
      ("not_equal", "status!=FAILED", "status", "!=", "FAILED"),
      ("less", "total_reward<0", "total_reward", "<", 0.0),
      ("at_most", "total_reward<=0.5", "total_reward", "<=", 0.5),
      ("greater", "steps_agent>2", "steps_agent", ">", 2),
      ("at_least", "steps_agent>=2", "steps_agent", ">=", 2),
      (
          "spaces_around_a_number",
          " total_reward <= -1.5 ",
          "total_reward",
          "<=",
          -1.5,
      ),
      # `float()` ignores spaces, so only a string shows that they are stripped.
      (
          "spaces_around_a_string",
          " prompt_id = p_1 ",
          "tunix__prompt_id",
          "=",
          "p_1",
      ),
      ("status_is_upper_cased", "status=succeeded", "status", "=", "SUCCEEDED"),
      ("short_name", "prompt_id=p_1", "tunix__prompt_id", "=", "p_1"),
      ("df_name", "tunix__prompt_id=p_1", "tunix__prompt_id", "=", "p_1"),
      (
          "value_with_operator_characters",
          "prompt_id=a=b<=c",
          "tunix__prompt_id",
          "=",
          "a=b<=c",
      ),
      ("hidden_column", "masked_out=TRUE", "tunix__masked_out", "=", True),
      ("boolean_false", "valid=False", "tunix__valid", "=", False),
      ("nullable_integer", "nonfinite_logp>0", "tunix__nonfinite_logp", ">", 0),
      ("negative_float", "logp_min<-1", "tunix__logp_min", "<", -1.0),
      (
          "largest_int64",
          "num_tool_calls<=9223372036854775807",
          "num_tool_calls",
          "<=",
          2**63 - 1,
      ),
      (
          "smallest_int64",
          "num_tool_calls>=-9223372036854775808",
          "num_tool_calls",
          ">=",
          -(2**63),
      ),
  )
  def test_parses_a_condition(
      self,
      text: str,
      column: str,
      op: conditions.ConditionOp,
      value: conditions.ConditionValue,
  ) -> None:
    (parsed,) = _parse(text)

    self.assertEqual(
        parsed, conditions.Condition(column=column, op=op, value=value)
    )
    # Equality cannot tell `True` from `1`, or `0.0` from `0`.
    self.assertIs(type(parsed.value), type(value))

  def test_parses_every_condition_in_order(self) -> None:
    parsed = _parse("status=SUCCEEDED", "total_reward<=0")

    self.assertEqual(
        [(c.column, c.op, c.value) for c in parsed],
        [("status", "=", "SUCCEEDED"), ("total_reward", "<=", 0.0)],
    )
    self.assertEmpty(_parse())

  @parameterized.named_parameters(
      ("no_operator", "nonfinite_logp", "Quote conditions that contain <"),
      ("double_equals", "status==SUCCEEDED", "unknown operator '=='; use '='"),
      ("at_least_typo", "status=>X", "unknown operator '=>'"),
      ("not_equal_typo", "status=!X", "unknown operator '=!'"),
      ("diamond", "total_reward<>0", "unknown operator '<>'"),
      ("at_most_typo", "total_reward=<0", "unknown operator '=<'"),
      ("spaced_operator", "total_reward< =0", "unknown operator '< ='"),
      (
          "string_starting_with_an_operator",
          "prompt_id=<unk>",
          "unknown operator '=<'",
      ),
      ("missing_value", "prompt_id=", "missing value"),
      ("less_on_a_string", "status<A", "< needs a numeric column"),
      ("at_most_on_a_string", "status<=A", "<= needs a numeric column"),
      ("greater_on_a_boolean", "valid>false", "> needs a numeric column"),
      ("at_least_on_a_boolean", "valid>=false", ">= needs a numeric column"),
      ("fractional_integer", "steps_agent=2.5", "steps_agent holds integers"),
      (
          "integer_above_int64",
          "steps_agent=9223372036854775808",
          "out of the int64 range",
      ),
      (
          "integer_below_int64",
          "steps_agent=-9223372036854775809",
          "out of the int64 range",
      ),
      ("not_a_number", "total_reward<abc", "total_reward holds numbers"),
      ("nan", "total_reward=nan", "expected a finite number"),
      ("negative_inf", "logp_min<-inf", "expected a finite number"),
      ("not_a_boolean", "valid=yes", "expected true or false"),
  )
  def test_rejects_an_invalid_condition(self, text: str, error: str) -> None:
    with self.assertRaisesRegex(conditions.ConditionError, error):
      _parse(text)

  def test_an_unknown_column_lists_the_available_columns(self) -> None:
    diagnostics = (*_TUNIX_DIAGNOSTICS, _EvalDiagnostics())

    # The core columns, then the short names of the schema columns, hidden ones
    # such as `masked_out` included.
    with self.assertRaisesRegex(
        conditions.ConditionError,
        "invalid condition 'reward<=0': unknown column 'reward'; available"
        " columns: trajectory_id, .*, num_tool_calls, masked_out, prompt_id,",
    ) as raised:
      conditions.parse_conditions(["reward<=0"], diagnostics)
    # Listed once, although both diagnostics have a `prompt_id` column.
    self.assertEqual(str(raised.exception).count("prompt_id"), 1)

  def test_a_short_name_of_two_diagnostics_is_ambiguous(self) -> None:
    diagnostics = (*_TUNIX_DIAGNOSTICS, _EvalDiagnostics())

    with self.assertRaisesRegex(
        conditions.ConditionError,
        "invalid condition 'prompt_id=p_1': column 'prompt_id' is ambiguous;"
        " use one of: tunix__prompt_id, acme_eval__prompt_id",
    ):
      conditions.parse_conditions(["prompt_id=p_1"], diagnostics)
    self.assertEqual(
        conditions.parse_conditions(["acme_eval__prompt_id=p_1"], diagnostics)[
            0
        ].column,
        "acme_eval__prompt_id",
    )

  def test_schema_columns_need_their_diagnostics(self) -> None:
    with self.assertRaisesRegex(
        conditions.ConditionError, "unknown column 'prompt_id'"
    ):
      conditions.parse_conditions(["prompt_id=p_1"], ())

  def test_diagnostics_are_checked_up_front(self) -> None:
    class Shadowing(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
      COLUMN_DTYPES = {"status": "string"}

    shadowing = (Shadowing(),)
    duplicated = (*_TUNIX_DIAGNOSTICS, tunix_diagnostics.TunixDiagnostics())

    # As in `RunStats.from_trajectories`, even without conditions.
    with self.assertRaisesRegex(ValueError, "names of core columns"):
      conditions.parse_conditions([], shadowing)
    with self.assertRaisesRegex(ValueError, "share 'tunix'"):
      conditions.parse_conditions([], duplicated)
    # Before any column is resolved: `prompt_id` would otherwise be ambiguous
    # between `tunix__prompt_id` and itself.
    with self.assertRaisesRegex(ValueError, "share 'tunix'"):
      conditions.parse_conditions(["prompt_id=p_1"], duplicated)


if __name__ == "__main__":
  absltest.main()
