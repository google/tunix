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
import pandas as pd
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types_testing
from tunix.trajectory.explorer.diagnostics import conditions
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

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
      (
          "repeat_tool_calls",
          "num_repeat_tool_calls>0",
          "num_repeat_tool_calls",
          ">",
          0,
      ),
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
        " columns: trajectory_id, .*, num_repeat_tool_calls, masked_out,"
        " prompt_id,",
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


class MatchesTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    # Three rows of `RunStats.df` columns; the second reports nothing.
    self.df = pd.DataFrame(
        {
            "status": pd.array(["SUCCEEDED", None, "FAILED"], dtype="string"),
            "total_reward": pd.array([1.0, None, 0.0], dtype="float64"),
            "tunix__masked_out": pd.array([False, None, True], dtype="boolean"),
            "tunix__nonfinite_logp": pd.array([0, None, 2], dtype="Int64"),
            "tunix__logp_min": pd.array([-0.5, None, -3.0], dtype="Float64"),
        },
        index=[5, 7, 9],
    )

  @parameterized.named_parameters(
      ("string", "status!=SUCCEEDED", [False, False, True]),
      ("numpy_float", "total_reward!=0", [True, False, False]),
      ("boolean", "masked_out!=true", [True, False, False]),
      ("nullable_integer", "nonfinite_logp!=0", [False, False, True]),
      ("nullable_float", "logp_min<-1", [False, False, True]),
  )
  def test_a_null_never_matches(self, text: str, expected: list[bool]) -> None:
    keep = conditions.matches(self.df, _parse(text))

    self.assertEqual(keep.tolist(), expected)
    self.assertEqual(keep.index.tolist(), [5, 7, 9])

  @parameterized.named_parameters(
      ("less", "total_reward<0", [False, False, False]),
      ("at_most", "total_reward<=0", [False, False, True]),
      ("greater", "total_reward>0", [True, False, False]),
      ("at_least", "total_reward>=0", [True, False, True]),
  )
  def test_only_an_inclusive_operator_matches_a_row_at_the_bound(
      self, text: str, expected: list[bool]
  ) -> None:
    keep = conditions.matches(self.df, _parse(text))

    # The first row's reward is above the bound, and the third's is at it.
    self.assertEqual(keep.tolist(), expected)

  def test_a_row_must_meet_every_condition(self) -> None:
    keep = conditions.matches(
        self.df, _parse("status=SUCCEEDED", "total_reward>0")
    )

    self.assertEqual(keep.tolist(), [True, False, False])

  def test_no_conditions_keep_every_row(self) -> None:
    self.assertEqual(
        conditions.matches(self.df, ()).tolist(), [True, True, True]
    )

  def test_a_column_missing_from_the_frame_matches_no_row(self) -> None:
    keep = conditions.matches(self.df, _parse("prompt_id=p_1"))

    self.assertEqual(keep.tolist(), [False, False, False])


class MetadataMatchesTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    rollout = trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.get_metadata()
    self.metadata: dict[str, trajectory_lib.TrajectoryMetadata] = {
        "t1": rollout.model_copy(update={"trajectory_id": "t1"}),
        "t2": rollout.model_copy(
            update={
                "trajectory_id": "t2",
                "prompt_id": "p_2",
                "status": "FAILED",
            }
        ),
        "t3": rollout.model_copy(
            update={"trajectory_id": "t3", "total_reward": None}
        ),
    }

  def _matching(self, *texts: str) -> list[str]:
    return conditions.metadata_matches(
        self.metadata, _parse(*texts), _TUNIX_DIAGNOSTICS
    )

  def test_keeps_the_ids_whose_metadata_meets_every_condition(self) -> None:
    # `t3` reports no reward, and a null never matches.
    self.assertEqual(self._matching("prompt_id=p_1", "total_reward>0"), ["t1"])

  def test_ignores_the_conditions_on_columns_computed_from_steps(self) -> None:
    self.assertEqual(
        self._matching("status=SUCCEEDED", "logp_min<-1"), ["t1", "t3"]
    )
    self.assertEqual(self._matching("logp_min<-1"), ["t1", "t2", "t3"])

  def test_a_schema_column_matches_no_trajectory_of_another_schema(
      self,
  ) -> None:
    self.metadata = {"traj_1001": trajectory_testing.METADATA_1}

    self.assertEmpty(self._matching("prompt_id=p_1"))


if __name__ == "__main__":
  absltest.main()
