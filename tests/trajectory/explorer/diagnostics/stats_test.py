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

"""Unit tests for trajectory statistics derivation."""

from collections.abc import Mapping, Sequence
import dataclasses
import json
from typing import Any, ClassVar

from absl.testing import absltest
from absl.testing import parameterized
import pandas as pd
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import stats as stats_lib
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

_AGENT = trajectory_lib.Agent(name="a", version="1.0")
_TUNIX_DIAGNOSTICS = tunix_diagnostics.TunixDiagnostics()
# The `RunStats.df` names of the Tunix columns, which the Tunix diagnostics own.
_TUNIX_DF_COLUMNS = [f"tunix__{c}" for c in _TUNIX_DIAGNOSTICS.COLUMN_DTYPES]


def _trajectory(
    steps: list[trajectory_lib.Step] | None = None,
    **kwargs: Any,
) -> trajectory_lib.Trajectory[trajectory_lib.Step]:
  """Builds a base ATIF trajectory with the given steps and metadata."""
  return trajectory_lib.Trajectory(
      trajectory_id="traj_test",
      agent=_AGENT,
      steps=steps or [],
      **kwargs,
  )


def _step(
    step_id: int,
    source: trajectory_lib.Source,
    **kwargs: Any,
) -> trajectory_lib.Step:
  """Builds a base ATIF step."""
  return trajectory_lib.Step(
      step_id=step_id, source=source, message="m", **kwargs
  )


def _tunix_trajectory(
    trajectory_id: str = "traj_test", **kwargs: Any
) -> trajectory_types.TunixTrajectory:
  """Builds a Tunix trajectory, which can report `status` and `total_reward`."""
  return trajectory_types.TunixTrajectory(
      trajectory_id=trajectory_id, agent=_AGENT, **kwargs
  )


class _EvalMetadata(trajectory_lib.TrajectoryMetadata):
  """A hypothetical evaluation schema."""

  EXTENSIONS_KEY: ClassVar[str] = "_acme_eval_extensions"

  verdict: str | None = None
  num_retries: int | None = None
  latency_ms: float | None = None


class _EvalDiagnostics(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):

  COLUMN_DTYPES = {
      "verdict": "string",
      "num_retries": "Int64",
      "latency_ms": "Float64",
  }


class StepCountsTest(absltest.TestCase):

  def test_counts_are_split_by_source(self) -> None:
    trajectory = _trajectory([
        _step(1, trajectory_lib.Source.SYSTEM),
        _step(2, trajectory_lib.Source.USER),
        _step(3, trajectory_lib.Source.AGENT),
        _step(4, trajectory_lib.Source.AGENT),
    ])

    steps = stats_lib.TrajectoryStats.from_trajectory(trajectory).steps

    self.assertEqual(steps, stats_lib.StepCounts(agent=2, user=1, system=1))
    self.assertEqual(steps.total, 4)
    self.assertEqual(steps.env_steps, 2)

  def test_total_is_the_sum_of_the_source_split(self) -> None:
    counts = stats_lib.StepCounts(agent=2, user=2, other=1)

    self.assertEqual(counts.total, 5)
    self.assertEqual(sum(counts), counts.total)
    self.assertEqual(
        counts.to_json_dict(),
        {"total": 5, "agent": 2, "user": 2, "system": 0, "other": 1},
    )

  def test_str_shows_total_and_source_split(self) -> None:
    counts = stats_lib.StepCounts(agent=3, user=2, system=1, other=0)

    self.assertEqual(str(counts), "6 (agent 3, user 2, system 1, other 0)")
    self.assertEqual(f"{counts}", str(counts))


class TokenCountsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          "prompt_and_completion",
          stats_lib.TokenCounts(prompt=100, completion=50, cached=20),
          150,
          "150 (100+50)",
      ),
      # Without both prompt and completion there is no total to split.
      (
          "completion_only",
          stats_lib.TokenCounts(completion=50),
          None,
          "50 completion",
      ),
      (
          "prompt_and_cached",
          stats_lib.TokenCounts(prompt=100, cached=20),
          None,
          "100 prompt, 20 cached",
      ),
  )
  def test_total_and_str(
      self,
      counts: stats_lib.TokenCounts,
      expected_total: int | None,
      expected_str: str,
  ) -> None:
    self.assertEqual(counts.total, expected_total)
    self.assertEqual(str(counts), expected_str)
    self.assertEqual(f"{counts}", expected_str)

  @parameterized.named_parameters(
      ("no_metrics", None, None),
      (
          "metrics_without_token_fields",
          trajectory_lib.Metrics(cost_usd=0.01),
          None,
      ),
      (
          "partial_token_fields",
          trajectory_lib.Metrics(prompt_tokens=7),
          stats_lib.TokenCounts(prompt=7, completion=None, cached=None),
      ),
      (
          "all_token_fields",
          trajectory_lib.Metrics(
              prompt_tokens=10, completion_tokens=2, cached_tokens=1
          ),
          stats_lib.TokenCounts(prompt=10, completion=2, cached=1),
      ),
  )
  def test_from_metrics(
      self,
      metrics: trajectory_lib.Metrics | None,
      expected: stats_lib.TokenCounts | None,
  ) -> None:
    self.assertEqual(stats_lib.TokenCounts.from_metrics(metrics), expected)

  def test_final_metrics_are_authoritative(self) -> None:
    trajectory = _trajectory(
        [
            _step(
                1,
                trajectory_lib.Source.AGENT,
                metrics=trajectory_lib.Metrics(
                    prompt_tokens=1, completion_tokens=1
                ),
            )
        ],
        final_metrics=trajectory_lib.FinalMetrics(
            total_prompt_tokens=100,
            total_completion_tokens=20,
            total_cached_tokens=50,
        ),
    )

    tokens = stats_lib.TrajectoryStats.from_trajectory(trajectory).tokens

    expected = stats_lib.TokenCounts(prompt=100, completion=20, cached=50)
    self.assertEqual(tokens, expected)
    self.assertEqual(expected.total, 120)

  @parameterized.named_parameters(
      ("final_metrics_absent", None),
      (
          "final_metrics_carry_no_token_totals",
          trajectory_lib.FinalMetrics(total_steps=3),
      ),
  )
  def test_steps_are_summed_when_final_metrics_report_no_tokens(
      self, final_metrics: trajectory_lib.FinalMetrics | None
  ) -> None:
    trajectory = _trajectory(
        [
            _step(1, trajectory_lib.Source.USER),
            _step(
                2,
                trajectory_lib.Source.AGENT,
                metrics=trajectory_lib.Metrics(
                    prompt_tokens=10, completion_tokens=2, cached_tokens=1
                ),
            ),
            _step(
                3,
                trajectory_lib.Source.AGENT,
                metrics=trajectory_lib.Metrics(
                    prompt_tokens=20, completion_tokens=3
                ),
            ),
        ],
        final_metrics=final_metrics,
    )

    tokens = stats_lib.TrajectoryStats.from_trajectory(trajectory).tokens

    self.assertEqual(
        tokens, stats_lib.TokenCounts(prompt=30, completion=5, cached=1)
    )

  def test_a_measured_zero_is_kept(self) -> None:
    trajectory = _trajectory(
        final_metrics=trajectory_lib.FinalMetrics(
            total_prompt_tokens=0, total_completion_tokens=0
        )
    )

    tokens = stats_lib.TrajectoryStats.from_trajectory(trajectory).tokens

    self.assertEqual(tokens, stats_lib.TokenCounts(prompt=0, completion=0))

  def test_steps_with_metrics_but_no_token_fields_are_unreported(self) -> None:
    trajectory = _trajectory([
        _step(
            1,
            trajectory_lib.Source.AGENT,
            metrics=trajectory_lib.Metrics(cost_usd=0.01),
        )
    ])

    self.assertIsNone(
        stats_lib.TrajectoryStats.from_trajectory(trajectory).tokens
    )


def _tool_calling_trajectory(
    calls_per_step: Sequence[Sequence[tuple[str, Mapping[str, object]]]],
) -> trajectory_lib.Trajectory[trajectory_lib.Step]:
  """Builds a trajectory of agent steps making the given `(name, args)` calls."""
  steps = []
  for step_id, calls in enumerate(calls_per_step, start=1):
    tool_calls = [
        trajectory_lib.ToolCall(
            tool_call_id=f"{step_id}_{i}",
            function_name=name,
            arguments=dict(arguments),
        )
        for i, (name, arguments) in enumerate(calls)
    ]
    steps.append(
        _step(step_id, trajectory_lib.Source.AGENT, tool_calls=tool_calls)
    )
  return _trajectory(steps)


class ToolCallsTest(parameterized.TestCase):

  def test_sequence_follows_invocation_order(self) -> None:
    trajectory = _trajectory([
        _step(
            1,
            trajectory_lib.Source.AGENT,
            tool_calls=[
                trajectory_lib.ToolCall(tool_call_id="1", function_name="b"),
                trajectory_lib.ToolCall(tool_call_id="2", function_name="a"),
            ],
        ),
        _step(
            2,
            trajectory_lib.Source.AGENT,
            tool_calls=[
                trajectory_lib.ToolCall(tool_call_id="3", function_name="b")
            ],
        ),
    ])

    names = stats_lib.TrajectoryStats.from_trajectory(
        trajectory
    ).tool_call_names

    self.assertEqual(names, ("b", "a", "b"))

  @parameterized.named_parameters(
      ("no_calls", [], 0),
      ("different_arguments", [[("a", {"x": 1}), ("a", {"x": 2})]], 0),
      ("different_functions", [[("a", {"x": 1}), ("b", {"x": 1})]], 0),
      ("int_then_bool", [[("a", {"flag": 1}), ("a", {"flag": True})]], 0),
      ("int_then_float", [[("a", {"x": 1}), ("a", {"x": 1.0})]], 0),
      (
          "nested_dict_type_change",
          [[("a", {"opts": {"flag": 0}}), ("a", {"opts": {"flag": False}})]],
          0,
      ),
      (
          "nested_list_type_change",
          [[("a", {"items": [1]}), ("a", {"items": [1.0]})]],
          0,
      ),
      ("extra_argument_key", [[("a", {"x": 1, "y": 2}), ("a", {"x": 1})]], 0),
      (
          "different_list_length",
          [[("a", {"items": [1]}), ("a", {"items": [1, 2]})]],
          0,
      ),
      ("same_call_twice_in_one_step", [[("a", {"x": 1}), ("a", {"x": 1})]], 1),
      (
          "same_nested_arguments_different_key_order",
          [[
              ("a", {"x": 1, "y": [True, {"z": 1.0}]}),
              ("a", {"y": [True, {"z": 1.0}], "x": 1}),
          ]],
          1,
      ),
      (
          "same_call_in_consecutive_steps",
          [[("a", {"x": 1})], [("a", {"x": 1})]],
          1,
      ),
      ("same_call_three_times", [[("a", {}), ("a", {}), ("a", {})]], 2),
      ("interrupted_run", [[("a", {}), ("a", {}), ("b", {}), ("a", {})]], 1),
  )
  def test_repeats_are_calls_identical_to_the_previous_call(
      self,
      calls_per_step: Sequence[Sequence[tuple[str, Mapping[str, object]]]],
      expected: int,
  ) -> None:
    trajectory = _tool_calling_trajectory(calls_per_step)

    stats = stats_lib.TrajectoryStats.from_trajectory(trajectory)

    self.assertEqual(stats.num_repeat_tool_calls, expected)
    self.assertEqual(stats.to_row()["num_repeat_tool_calls"], expected)
    self.assertEqual(stats.to_json_dict()["num_repeat_tool_calls"], expected)


class OutcomeTest(parameterized.TestCase):
  """Tests for `status` and `total_reward` on `TrajectoryStats`."""

  @parameterized.named_parameters(
      ("status_name", "SUCCEEDED"),
      ("status_name_in_lower_case", "succeeded"),
      ("status_name_padded_with_whitespace", " succeeded\n"),
  )
  def test_schemas_that_declare_the_fields_report_them(
      self, status: str
  ) -> None:
    trajectory = _tunix_trajectory(total_reward=0.5, status=status)

    stats = stats_lib.TrajectoryStats.from_trajectory(trajectory)

    self.assertEqual(stats.status, "SUCCEEDED")
    self.assertEqual(stats.total_reward, 0.5)

  def test_base_trajectory_reports_status_and_total_reward(self) -> None:
    trajectory = _trajectory(status=" succeeded\n", total_reward=1.25)

    stats = stats_lib.TrajectoryStats.from_trajectory(trajectory)

    self.assertEqual(stats.status, "SUCCEEDED")
    self.assertEqual(stats.total_reward, 1.25)

  def test_extra_values_are_ignored_when_fields_are_unset(self) -> None:
    trajectory = _trajectory(extra={"status": "SUCCEEDED", "reward": 1.0})

    stats = stats_lib.TrajectoryStats.from_trajectory(trajectory)

    self.assertIsNone(stats.status)
    self.assertIsNone(stats.total_reward)

  @parameterized.named_parameters(
      ("unstated", None),
      ("empty", ""),
      ("blank", " \n"),
  )
  def test_an_unstated_or_blank_status_is_unreported(
      self, status: str | None
  ) -> None:
    stats = stats_lib.TrajectoryStats.from_trajectory(
        _tunix_trajectory(status=status)
    )

    self.assertIsNone(stats.status)

  def test_any_status_is_reported_upper_cased(self) -> None:
    # Statuses are not checked against any vocabulary.
    trajectory = _tunix_trajectory(status="completed")

    stats = stats_lib.TrajectoryStats.from_trajectory(trajectory)

    self.assertEqual(stats.status, "COMPLETED")

  @parameterized.named_parameters(
      ("nan", float("nan")),
      ("inf", float("inf")),
      ("negative_inf", float("-inf")),
  )
  def test_a_non_finite_total_reward_is_unreported(self, value: float) -> None:
    trajectory = _tunix_trajectory(total_reward=value)

    self.assertIsNone(
        stats_lib.TrajectoryStats.from_trajectory(trajectory).total_reward
    )


class RewardSignCountsTest(absltest.TestCase):

  def test_counts_default_to_zero_and_sum_to_the_total(self) -> None:
    counts = stats_lib.RewardSignCounts(positive=3, unscored=1)

    self.assertEqual(counts.non_positive, 0)
    self.assertEqual(counts.total, 4)
    self.assertEqual(
        counts.to_json_dict(),
        {"positive": 3, "non_positive": 0, "unscored": 1, "total": 4},
    )


class RunStatsTest(parameterized.TestCase):

  def test_df_has_one_typed_row_per_trajectory(self) -> None:
    reporting = _tunix_trajectory(
        trajectory_id="traj_1",
        steps=[
            trajectory_types.TunixAgentStep(
                step_id=0,
                source=trajectory_lib.Source.AGENT,
                message="m",
                tool_calls=[
                    trajectory_lib.ToolCall(
                        tool_call_id="0",
                        function_name="a",
                    ),
                    trajectory_lib.ToolCall(
                        tool_call_id="1",
                        function_name="b",
                    ),
                ],
            ),
            trajectory_types.TunixEnvStep(
                step_id=1, source=trajectory_lib.Source.USER, message="m"
            ),
        ],
        status="SUCCEEDED",
        total_reward=0.5,
        # Every token count is reported: the row is compared with `to_row()`
        # below, and a `pd.NA` cell cannot be compared with None.
        final_metrics=trajectory_lib.FinalMetrics(
            total_prompt_tokens=5,
            total_completion_tokens=2,
            total_cached_tokens=1,
        ),
    )
    silent = _tunix_trajectory(trajectory_id="traj_2")

    run = stats_lib.RunStats.from_trajectories([reporting, silent])

    # The row keys and the schema are spelled out separately; pin them together.
    row = stats_lib.TrajectoryStats.from_trajectory(reporting).to_row()
    self.assertEqual(list(row), list(stats_lib.COLUMN_DTYPES))
    self.assertEqual(run.df.columns.tolist(), list(stats_lib.COLUMN_DTYPES))
    self.assertEqual(
        run.df.dtypes.astype(str).to_dict(), dict(stats_lib.COLUMN_DTYPES)
    )
    self.assertEqual(run.df["trajectory_id"].tolist(), ["traj_1", "traj_2"])

    # Reported quantities land in the right typed column.
    reported = run.df.loc[run.df.trajectory_id == "traj_1"]
    self.assertEqual(reported.squeeze(axis=0).to_dict(), row)
    self.assertEqual(reported["status"].item(), "SUCCEEDED")
    self.assertEqual(reported["total_reward"].item(), 0.5)
    self.assertEqual(reported["tokens_prompt"].item(), 5)
    self.assertEqual(reported["tokens_completion"].item(), 2)
    self.assertEqual(reported["num_tool_calls"].item(), 2)
    self.assertEqual(reported["num_repeat_tool_calls"].item(), 0)

    # Unreported quantities are nulls, not zeros; counts are always reported.
    unreported = run.df.loc[run.df.trajectory_id == "traj_2"]
    self.assertTrue(unreported["status"].isna().all())
    self.assertTrue(unreported["total_reward"].isna().all())
    self.assertTrue(unreported["tokens_prompt"].isna().all())
    self.assertTrue(unreported["tokens_completion"].isna().all())
    self.assertTrue(unreported["tokens_cached"].isna().all())
    self.assertEqual(unreported["num_tool_calls"].item(), 0)

  def test_empty_run_keeps_the_column_schema(self) -> None:
    run = stats_lib.RunStats.from_trajectories([])

    self.assertEmpty(run.df)
    self.assertEqual(
        run.df.dtypes.astype(str).to_dict(), dict(stats_lib.COLUMN_DTYPES)
    )

  def test_totals_sum_over_trajectories(self) -> None:
    run = stats_lib.RunStats.from_trajectories([
        _trajectory(
            [_step(i, trajectory_lib.Source.AGENT) for i in range(1, 7)],
            final_metrics=trajectory_lib.FinalMetrics(
                total_prompt_tokens=520,
                total_completion_tokens=90,
                total_cached_tokens=220,
            ),
        ),
        _trajectory(
            [_step(1, trajectory_lib.Source.USER)]
            + [_step(i, trajectory_lib.Source.AGENT) for i in range(2, 5)],
            final_metrics=trajectory_lib.FinalMetrics(
                total_prompt_tokens=180,
                total_completion_tokens=35,
                total_cached_tokens=0,
            ),
        ),
        _trajectory([_step(1, trajectory_lib.Source.SYSTEM)]),
        # A rollout reports only completion tokens: it adds to `completion`
        # and to `num_with_tokens`, but not to `prompt` or `cached`.
        trajectory_types_testing.TUNIX_ROLLOUT_TRAJECTORY,
    ])

    self.assertEqual(run.num_trajectories, 4)
    self.assertEqual(
        run.steps, stats_lib.StepCounts(agent=11, user=2, system=3)
    )
    self.assertEqual(
        run.tokens,
        stats_lib.TokenCounts(prompt=700, completion=133, cached=220),
    )
    self.assertEqual(run.num_with_tokens, 3)

  def test_mean_reward_averages_only_reporting_trajectories(self) -> None:
    run = stats_lib.RunStats.from_trajectories([
        _tunix_trajectory(total_reward=1.0),
        _tunix_trajectory(total_reward=0.0),
        _tunix_trajectory(),
    ])

    self.assertEqual(run.df["total_reward"].dropna().tolist(), [1.0, 0.0])
    self.assertEqual(run.mean_reward, 0.5)
    self.assertEqual(run.num_with_reward, 2)

  @parameterized.named_parameters(
      ("empty_run", 0),
      ("trajectories_reporting_nothing", 2),
  )
  def test_quantities_are_unreported_when_no_trajectory_reports_them(
      self, num_trajectories: int
  ) -> None:
    run = stats_lib.RunStats.from_trajectories(
        [_trajectory() for _ in range(num_trajectories)]
    )

    self.assertEqual(run.num_trajectories, num_trajectories)
    self.assertEqual(run.steps, stats_lib.StepCounts())
    self.assertIsNone(run.tokens)
    self.assertEqual(run.num_with_tokens, 0)
    self.assertIsNone(run.mean_reward)
    self.assertEqual(run.num_with_reward, 0)
    self.assertEmpty(run.status_counts)
    self.assertEqual(run.num_with_status, 0)
    self.assertEmpty(run.reward_signs_by_status)
    self.assertEmpty(run.tool_counts)

  def test_status_counts_tally_only_reporting_trajectories(self) -> None:
    # "SUCCEEDED" and "succeeded" must merge into a single bucket: the
    # per-trajectory `.upper()` normalisation is what makes the run-level
    # tally correct. A blank status is not counted, like an unstated one.
    run = stats_lib.RunStats.from_trajectories([
        _tunix_trajectory(status="TIMEOUT"),
        _tunix_trajectory(status="SUCCEEDED"),
        _tunix_trajectory(),
        _tunix_trajectory(status="succeeded"),
        _tunix_trajectory(status=" "),
    ])

    self.assertEqual(run.status_counts, {"SUCCEEDED": 2, "TIMEOUT": 1})
    self.assertEqual(list(run.status_counts), ["TIMEOUT", "SUCCEEDED"])
    self.assertEqual(run.num_with_status, 3)
    self.assertEqual(
        run.to_json_dict()["status_counts"], {"SUCCEEDED": 2, "TIMEOUT": 1}
    )
    self.assertEqual(
        list(run.to_json_dict()["status_counts"]), ["SUCCEEDED", "TIMEOUT"]
    )

  def test_reward_signs_are_counted_per_status(self) -> None:
    run = stats_lib.RunStats.from_trajectories([
        _tunix_trajectory(status="MAX_STEPS_REACHED", total_reward=1.0),
        _tunix_trajectory(status="SUCCEEDED", total_reward=1.0),
        _tunix_trajectory(status=" succeeded", total_reward=0.25),
        _tunix_trajectory(status="SUCCEEDED", total_reward=0.0),
        _tunix_trajectory(status="SUCCEEDED", total_reward=-1.0),
        _tunix_trajectory(status="SUCCEEDED"),
        _tunix_trajectory(status="SUCCEEDED", total_reward=float("nan")),
        # Trajectories that report no status are not counted.
        _tunix_trajectory(total_reward=1.0),
    ])

    self.assertEqual(
        run.reward_signs_by_status,
        {
            "MAX_STEPS_REACHED": stats_lib.RewardSignCounts(positive=1),
            "SUCCEEDED": stats_lib.RewardSignCounts(
                positive=2, non_positive=2, unscored=2
            ),
        },
    )
    self.assertEqual(
        list(run.reward_signs_by_status), ["MAX_STEPS_REACHED", "SUCCEEDED"]
    )
    # The JSON keeps the order of its `status_counts`, most frequent first.
    self.assertEqual(
        run.to_json_dict()["reward_signs_by_status"],
        {
            "SUCCEEDED": {
                "positive": 2,
                "non_positive": 2,
                "unscored": 2,
                "total": 6,
            },
            "MAX_STEPS_REACHED": {
                "positive": 1,
                "non_positive": 0,
                "unscored": 0,
                "total": 1,
            },
        },
    )
    self.assertEqual(
        list(run.to_json_dict()["reward_signs_by_status"]),
        ["SUCCEEDED", "MAX_STEPS_REACHED"],
    )

  def test_tool_counts_are_summed_across_the_run(self) -> None:
    def with_tools(*names: str) -> trajectory_lib.Trajectory:
      return _trajectory([
          _step(
              1,
              trajectory_lib.Source.AGENT,
              tool_calls=[
                  trajectory_lib.ToolCall(
                      tool_call_id=str(i), function_name=name
                  )
                  for i, name in enumerate(names)
              ],
          )
      ])

    run = stats_lib.RunStats.from_trajectories(
        [with_tools("b", "c"), with_tools("c", "a")]
    )

    tool_counts = run.tool_counts
    json_tool_counts = run.to_json_dict()["tool_counts"]
    assert tool_counts is not None and json_tool_counts is not None
    self.assertEqual(tool_counts, {"c": 2, "a": 1, "b": 1})
    self.assertEqual(list(tool_counts), ["b", "c", "a"])
    self.assertEqual(list(json_tool_counts), ["c", "b", "a"])

  def test_run_json(self) -> None:
    run = stats_lib.RunStats.from_trajectories([
        _tunix_trajectory(
            steps=[
                trajectory_types.TunixAgentStep(
                    step_id=0, source=trajectory_lib.Source.AGENT, message="m"
                )
            ],
            total_reward=1.0,
            status="SUCCEEDED",
            final_metrics=trajectory_lib.FinalMetrics(
                total_prompt_tokens=5, total_completion_tokens=2
            ),
        ),
        _tunix_trajectory(),
    ])

    self.assertEqual(
        run.to_json_dict(),
        {
            "num_trajectories": 2,
            "num_total_trajectories": 2,
            "steps": {
                "total": 1,
                "agent": 1,
                "user": 0,
                "system": 0,
                "other": 0,
            },
            "tokens": {
                "prompt": 5,
                "completion": 2,
                "cached": None,
                "total": 7,
            },
            "num_with_tokens": 1,
            "status_counts": {"SUCCEEDED": 1},
            "num_with_status": 1,
            "reward_signs_by_status": {
                "SUCCEEDED": {
                    "positive": 1,
                    "non_positive": 0,
                    "unscored": 0,
                    "total": 1,
                }
            },
            "mean_reward": 1.0,
            "num_with_reward": 1,
            "tool_counts": {},
            "schema_stats": {},
        },
    )

  def test_from_trajectories_with_num_total_trajectories(self) -> None:
    run = stats_lib.RunStats.from_trajectories(
        [_tunix_trajectory()], num_total_trajectories=10
    )
    self.assertEqual(run.num_trajectories, 1)
    self.assertEqual(run.num_total_trajectories, 10)
    json_dict = run.to_json_dict()
    self.assertEqual(json_dict["num_trajectories"], 1)
    self.assertEqual(json_dict["num_total_trajectories"], 10)


class JsonDictTest(absltest.TestCase):

  def test_unreported_quantities_serialize_as_null(self) -> None:
    trajectory = trajectory_types.TunixTrajectory(agent=_AGENT, steps=[])

    payload = stats_lib.TrajectoryStats.from_trajectory(
        trajectory
    ).to_json_dict()

    self.assertEqual(
        payload,
        {
            "trajectory_id": None,
            "status": None,
            "total_reward": None,
            "steps": {
                "total": 0,
                "agent": 0,
                "user": 0,
                "system": 0,
                "other": 0,
            },
            "tokens": None,
            "tool_call_names": [],
            "num_repeat_tool_calls": 0,
            "schema_stats": {},
        },
    )
    # A rollout reports only completion tokens; the other counts stay null.
    rollout_payload = stats_lib.TrajectoryStats.from_trajectory(
        trajectory_types_testing.TUNIX_ROLLOUT_TRAJECTORY
    ).to_json_dict()
    self.assertEqual(
        rollout_payload["tokens"],
        {"prompt": None, "completion": 8, "cached": None, "total": None},
    )

  def test_stats_serialize_every_reported_quantity(self) -> None:
    trajectory = _tunix_trajectory(
        status="SUCCEEDED",
        total_reward=0.85,
        steps=[
            trajectory_types.TunixAgentStep(
                step_id=0,
                source=trajectory_lib.Source.AGENT,
                message="m",
                tool_calls=[
                    trajectory_lib.ToolCall(
                        tool_call_id="0", function_name="find_files"
                    )
                ],
            ),
            trajectory_types.TunixEnvStep(
                step_id=1, source=trajectory_lib.Source.USER, message="m"
            ),
        ],
        final_metrics=trajectory_lib.FinalMetrics(
            total_prompt_tokens=520,
            total_completion_tokens=90,
            total_cached_tokens=220,
        ),
    )

    payload = stats_lib.TrajectoryStats.from_trajectory(
        trajectory
    ).to_json_dict()

    self.assertEqual(
        payload,
        {
            "trajectory_id": "traj_test",
            "status": "SUCCEEDED",
            "total_reward": 0.85,
            "steps": {
                "total": 2,
                "agent": 1,
                "user": 1,
                "system": 0,
                "other": 0,
            },
            "tokens": {
                "prompt": 520,
                "completion": 90,
                "cached": 220,
                "total": 610,
            },
            "tool_call_names": ["find_files"],
            "num_repeat_tool_calls": 0,
            "schema_stats": {},
        },
    )

  def test_run_records_keep_full_precision_and_nulls_as_none(self) -> None:
    run = stats_lib.RunStats.from_trajectories([
        _tunix_trajectory(total_reward=1 / 3),
        trajectory_types_testing.TUNIX_ROLLOUT_TRAJECTORY,
    ])

    records = run.to_json_records()

    self.assertEqual(
        [r["trajectory_id"] for r in records], ["traj_test", "t_rollout"]
    )
    self.assertEqual(list(records[0]), list(stats_lib.COLUMN_DTYPES))
    # `to_json` would round 1/3 to 10 digits; a null is None, not NaN.
    self.assertEqual(records[0]["total_reward"], 1 / 3)
    self.assertIsNone(records[1]["total_reward"])
    self.assertEqual(json.loads(json.dumps(records)), records)

  def test_run_records_only_of_the_selected_rows(self) -> None:
    run = stats_lib.RunStats.from_trajectories([
        _tunix_trajectory(total_reward=1 / 3),
        trajectory_types_testing.TUNIX_ROLLOUT_TRAJECTORY,
    ])

    records = run.to_json_records(rows=run.df["trajectory_id"] == "t_rollout")

    self.assertEqual(records, run.to_json_records()[1:])


class SchemaDiagnosticsTest(parameterized.TestCase):
  """Tests for the schema diagnostics passed as `diagnostics=`."""

  def test_trajectory_stats_carry_the_values_of_active_diagnostics(
      self,
  ) -> None:
    trajectory = _tunix_trajectory(masked_out=True)
    stats = stats_lib.TrajectoryStats.from_trajectory(
        trajectory, diagnostics=(_TUNIX_DIAGNOSTICS,)
    )

    values = _TUNIX_DIAGNOSTICS.extract(trajectory)
    self.assertEqual(stats.schema_stats, {"tunix": values})
    self.assertEqual(stats.to_json_dict()["schema_stats"], {"tunix": values})
    self.assertIs(stats.to_row()["tunix__masked_out"], True)

  def test_diagnostics_skip_trajectories_of_other_schemas(self) -> None:
    stats = stats_lib.TrajectoryStats.from_trajectory(
        _trajectory(), diagnostics=(_TUNIX_DIAGNOSTICS,)
    )

    self.assertEmpty(stats.schema_stats)
    self.assertEqual(stats.to_json_dict()["schema_stats"], {})
    self.assertEqual(list(stats.to_row()), list(stats_lib.COLUMN_DTYPES))

  def test_run_df_gets_a_nullable_column_per_schema_column(self) -> None:
    run = stats_lib.RunStats.from_trajectories(
        [
            _tunix_trajectory("traj_1", masked_out=True),
            _tunix_trajectory("traj_2", masked_out=False),
            _tunix_trajectory("traj_3"),
            _trajectory(),
        ],
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )

    self.assertEqual(
        run.df.columns.tolist(), [*stats_lib.COLUMN_DTYPES, *_TUNIX_DF_COLUMNS]
    )
    masked_out = run.df["tunix__masked_out"]
    self.assertEqual(str(masked_out.dtype), "boolean")
    # Trajectories that don't report the value, or aren't of the schema, get
    # nulls.
    self.assertEqual(masked_out.isna().tolist(), [False, False, True, True])
    self.assertEqual(masked_out.dropna().tolist(), [True, False])
    self.assertEqual(
        run.columns_of(_TUNIX_DIAGNOSTICS).columns.tolist(),
        [*stats_lib.COLUMN_DTYPES, *_TUNIX_DIAGNOSTICS.COLUMN_DTYPES],
    )
    # The run summary is computed from the frame the run-level hooks receive.
    self.assertEqual(
        run.schema_stats["tunix"],
        _TUNIX_DIAGNOSTICS.summarize(run.columns_of(_TUNIX_DIAGNOSTICS)),
    )

  def test_trajectories_can_be_a_one_shot_iterator(self) -> None:
    # `trajectories` may be a one-shot iterator, such as a generator.
    run = stats_lib.RunStats.from_trajectories(
        iter([_tunix_trajectory(masked_out=True), _trajectory()]),
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )

    self.assertEqual(
        run.df["tunix__masked_out"].isna().tolist(), [False, True]
    )

  def test_active_diagnostics_keep_the_order_passed(self) -> None:
    # The first trajectory matches the second diagnostics passed.
    run = stats_lib.RunStats.from_trajectories(
        [
            _EvalMetadata(agent=_AGENT, verdict="pass").create_trajectory(
                steps=[]
            ),
            _tunix_trajectory(masked_out=True),
        ],
        diagnostics=(_TUNIX_DIAGNOSTICS, _EvalDiagnostics()),
    )

    self.assertEqual(
        run.df.columns.tolist()[len(stats_lib.COLUMN_DTYPES) :],
        [
            *_TUNIX_DF_COLUMNS,
            "acme_eval__verdict",
            "acme_eval__num_retries",
            "acme_eval__latency_ms",
        ],
    )
    self.assertEqual(list(run.schema_stats), ["tunix", "acme_eval"])
    # Each row is null in the other schema's columns.
    self.assertEqual(
        run.df["tunix__masked_out"].isna().tolist(), [True, False]
    )
    self.assertEqual(
        run.df["acme_eval__verdict"].isna().tolist(), [False, True]
    )

  def test_schema_values_serialize_as_json(self) -> None:
    run = stats_lib.RunStats.from_trajectories(
        [_tunix_trajectory(masked_out=False)],
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )

    payload = json.loads(json.dumps(run.to_json_dict()))
    # The run summary survives a JSON round trip unchanged.
    self.assertEqual(
        payload["schema_stats"], {"tunix": dict(run.schema_stats["tunix"])}
    )
    # `summary --json` rows are `df` records: a boolean cell must come out as a
    # plain `bool`, which `json` can serialize (unlike `numpy.bool_`).
    (row,) = run.df.to_dict(orient="records")
    self.assertEqual(json.dumps(row["tunix__masked_out"]), "false")

  def test_columns_are_cast_to_their_nullable_dtypes(self) -> None:
    diagnostics = _EvalDiagnostics()
    run = stats_lib.RunStats.from_trajectories(
        [
            _EvalMetadata(
                agent=_AGENT, verdict="pass", num_retries=2, latency_ms=1.5
            ).create_trajectory(steps=[]),
            _EvalMetadata(agent=_AGENT).create_trajectory(steps=[]),
        ],
        diagnostics=(diagnostics,),
    )

    columns = run.columns_of(diagnostics)[list(diagnostics.COLUMN_DTYPES)]
    self.assertEqual(
        columns.dtypes.astype(str).tolist(), ["string", "Int64", "Float64"]
    )
    self.assertEqual(columns.iloc[0].tolist(), ["pass", 2, 1.5])
    self.assertTrue(columns.iloc[1].isna().all())

  def test_integer_columns_with_nulls_keep_large_values_exact(self) -> None:
    diagnostics = _EvalDiagnostics()
    run = stats_lib.RunStats.from_trajectories(
        [
            _EvalMetadata(
                agent=_AGENT, num_retries=2**53 + 1
            ).create_trajectory(steps=[]),
            _EvalMetadata(agent=_AGENT).create_trajectory(steps=[]),
        ],
        diagnostics=(diagnostics,),
    )

    num_retries = run.columns_of(diagnostics)["num_retries"]
    self.assertEqual(num_retries.isna().tolist(), [False, True])
    # 2**53 + 1 is the smallest int a float64 cannot hold exactly.
    self.assertEqual(num_retries.iloc[0], 2**53 + 1)

  def test_run_level_hooks_see_the_core_columns(self) -> None:
    class Reporting(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
      COLUMN_DTYPES = {"verdict": "string"}

      def compute_run_summary(
          self, df: pd.DataFrame
      ) -> Mapping[str, schema_diagnostics.JsonValue]:
        return {"columns": df.columns.tolist()}

    diagnostics = Reporting()
    run = stats_lib.RunStats.from_trajectories(
        [
            _EvalMetadata(agent=_AGENT, verdict="pass").create_trajectory(
                steps=[]
            )
        ],
        diagnostics=(diagnostics,),
    )

    columns = [*stats_lib.COLUMN_DTYPES, "verdict"]
    self.assertEqual(run.schema_stats["acme_eval"], {"columns": columns})
    self.assertEqual(run.columns_of(diagnostics).columns.tolist(), columns)

  def test_run_level_hooks_see_only_the_trajectories_of_their_schema(
      self,
  ) -> None:
    class Reporting(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"masked_out": "boolean"}

      def compute_run_summary(
          self, df: pd.DataFrame
      ) -> Mapping[str, schema_diagnostics.JsonValue]:
        return {"trajectory_ids": df["trajectory_id"].tolist()}

    diagnostics = Reporting()
    run = stats_lib.RunStats.from_trajectories(
        [
            _tunix_trajectory("traj_1", masked_out=True),
            _trajectory(),
            # Its only column is null, yet it is a trajectory of the schema.
            _tunix_trajectory("traj_3"),
        ],
        diagnostics=(diagnostics,),
    )

    self.assertEqual(
        run.schema_stats["tunix"], {"trajectory_ids": ["traj_1", "traj_3"]}
    )
    # The rows keep their labels in `df`, which `summary` matches them by.
    self.assertEqual(run.columns_of(diagnostics).index.tolist(), [0, 2])

  def test_columns_must_not_have_the_names_of_core_columns(self) -> None:
    class Shadowing(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"status": "string"}

    diagnostics = (Shadowing(),)
    error = r"Shadowing: columns \['status'\] have the names of core columns"
    with self.assertRaisesRegex(ValueError, error):
      stats_lib.RunStats.from_trajectories(
          [_tunix_trajectory(status="SUCCEEDED")], diagnostics=diagnostics
      )
    # Like the namespace check, it runs up front, whatever the trajectories: a
    # trajectory of another schema or an empty run fails too.
    with self.assertRaisesRegex(ValueError, error):
      stats_lib.TrajectoryStats.from_trajectory(
          _trajectory(), diagnostics=diagnostics
      )
    with self.assertRaisesRegex(ValueError, error):
      stats_lib.RunStats.from_trajectories([], diagnostics=diagnostics)

  @parameterized.named_parameters(
      ("run_of_another_schema", 2),
      ("empty_run", 0),
  )
  def test_diagnostics_that_match_no_trajectory_are_inactive(
      self, num_trajectories: int
  ) -> None:
    run = stats_lib.RunStats.from_trajectories(
        [_trajectory() for _ in range(num_trajectories)],
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )

    self.assertEmpty(run.schema_stats)
    self.assertEqual(run.df.columns.tolist(), list(stats_lib.COLUMN_DTYPES))
    self.assertEqual(run.to_json_dict()["schema_stats"], {})
    with self.assertRaisesRegex(KeyError, "'tunix' is not active"):
      run.columns_of(_TUNIX_DIAGNOSTICS)

  def test_diagnostics_must_have_distinct_namespaces(self) -> None:
    diagnostics = (_TUNIX_DIAGNOSTICS, tunix_diagnostics.TunixDiagnostics())

    with self.assertRaisesRegex(ValueError, "tunix"):
      stats_lib.TrajectoryStats.from_trajectory(
          _tunix_trajectory(), diagnostics=diagnostics
      )
    # An empty run never reaches the per-trajectory check above, so this pins
    # the up-front check of `from_trajectories` itself.
    with self.assertRaisesRegex(ValueError, "tunix"):
      stats_lib.RunStats.from_trajectories([], diagnostics=diagnostics)

  def test_computed_columns_are_checked(self) -> None:
    class Untyped(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
      COLUMN_DTYPES = {"verdict": "string"}

      def compute_columns(
          self, record: _EvalMetadata
      ) -> Mapping[str, schema_diagnostics.JsonScalar]:
        del record  # Unused.
        return {"verdict": 1}

    with self.assertRaisesRegex(TypeError, "Untyped"):
      stats_lib.TrajectoryStats.from_trajectory(
          _EvalMetadata(agent=_AGENT).create_trajectory(steps=[]),
          diagnostics=(Untyped(),),
      )


class MetadataFrameTest(absltest.TestCase):

  def test_core_columns_are_normalized_as_in_run_stats(self) -> None:
    frame = stats_lib.metadata_frame([
        _tunix_trajectory(
            "traj_1", status=" succeeded ", total_reward=1.5
        ).get_metadata(),
        _trajectory(total_reward=float("inf")).get_metadata(),
    ])

    self.assertEqual(
        frame.columns.tolist(), ["trajectory_id", "status", "total_reward"]
    )
    self.assertEqual(
        frame.dtypes.astype(str).tolist(), ["string", "string", "float64"]
    )
    self.assertEqual(frame["trajectory_id"].tolist(), ["traj_1", "traj_test"])
    # Statuses are stripped and upper-cased; a non-finite reward is null.
    self.assertEqual(frame["status"].iloc[0], "SUCCEEDED")
    self.assertEqual(frame["status"].isna().tolist(), [False, True])
    self.assertEqual(frame["total_reward"].iloc[0], 1.5)
    self.assertEqual(frame["total_reward"].isna().tolist(), [False, True])

  def test_schema_columns_are_the_metadata_columns_of_the_diagnostics(
      self,
  ) -> None:
    frame = stats_lib.metadata_frame(
        [
            _tunix_trajectory(
                "traj_1", prompt_id="p_1", group_index=2, masked_out=True
            ).get_metadata(),
            _trajectory().get_metadata(),
        ],
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )

    self.assertEqual(
        frame.columns.tolist(),
        [
            "trajectory_id",
            "status",
            "total_reward",
            "tunix__masked_out",
            "tunix__prompt_id",
            "tunix__group_index",
        ],
    )
    self.assertEqual(
        frame.dtypes.astype(str).tolist()[3:], ["boolean", "string", "Int64"]
    )
    self.assertTrue(frame["tunix__masked_out"].iloc[0])
    self.assertEqual(frame["tunix__prompt_id"].iloc[0], "p_1")
    self.assertEqual(frame["tunix__group_index"].iloc[0], 2)
    # The base ATIF trajectory is not a Tunix one: its Tunix columns are null.
    self.assertEqual(frame["tunix__masked_out"].isna().tolist(), [False, True])
    self.assertEqual(frame["tunix__prompt_id"].isna().tolist(), [False, True])
    self.assertEqual(frame["tunix__group_index"].isna().tolist(), [False, True])

  def test_no_records_give_an_empty_frame_with_the_columns(self) -> None:
    diagnostics = (_TUNIX_DIAGNOSTICS,)

    frame = stats_lib.metadata_frame([], diagnostics=diagnostics)

    self.assertEmpty(frame)
    self.assertEqual(
        frame.dtypes.astype(str).to_dict(),
        dict(stats_lib.metadata_column_dtypes(diagnostics)),
    )

  def test_diagnostics_without_metadata_columns_are_not_run(self) -> None:
    class StepReading(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
      COLUMN_DTYPES = {"verdict": "string"}

      def compute_columns(
          self, record: _EvalMetadata
      ) -> Mapping[str, schema_diagnostics.JsonScalar]:
        raise ValueError(f"{record.trajectory_id} has no steps to read.")

    frame = stats_lib.metadata_frame(
        [_EvalMetadata(trajectory_id="traj_1", agent=_AGENT)],
        diagnostics=(StepReading(),),
    )

    self.assertEqual(
        frame.columns.tolist(), ["trajectory_id", "status", "total_reward"]
    )
    self.assertEqual(frame["trajectory_id"].tolist(), ["traj_1"])

  def test_diagnostics_are_checked_up_front(self) -> None:
    class Shadowing(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"status": "string"}

    shadowing = (Shadowing(),)
    duplicated = (_TUNIX_DIAGNOSTICS, tunix_diagnostics.TunixDiagnostics())

    # As in `RunStats.from_trajectories`, even without records.
    with self.assertRaisesRegex(ValueError, "names of core columns"):
      stats_lib.metadata_column_dtypes(shadowing)
    with self.assertRaisesRegex(ValueError, "names of core columns"):
      stats_lib.metadata_frame([], diagnostics=shadowing)
    with self.assertRaisesRegex(ValueError, "share 'tunix'"):
      stats_lib.metadata_column_dtypes(duplicated)
    with self.assertRaisesRegex(ValueError, "share 'tunix'"):
      stats_lib.metadata_frame([], diagnostics=duplicated)


class RunStatsFromMetadataTest(absltest.TestCase):

  def test_reports_what_metadata_tells_and_null_for_the_rest(self) -> None:
    run = stats_lib.RunStats.from_metadata(
        [trajectory_types_testing.TUNIX_METADATA_1],
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )

    self.assertEqual(
        run.to_json_dict(),
        {
            "num_trajectories": 1,
            "num_total_trajectories": 1,
            "steps": None,
            "tokens": {
                "prompt": 100,
                "completion": 50,
                "cached": 20,
                "total": 150,
            },
            "num_with_tokens": 1,
            "status_counts": {"SUCCEEDED": 1},
            "num_with_status": 1,
            "reward_signs_by_status": {
                "SUCCEEDED": {
                    "positive": 1,
                    "non_positive": 0,
                    "unscored": 0,
                    "total": 1,
                }
            },
            "mean_reward": 3.5,
            "num_with_reward": 1,
            "tool_counts": None,
            # The run summary of the Tunix diagnostics needs the steps.
            "schema_stats": {},
        },
    )
    self.assertEqual(
        run.to_json_records(),
        [{
            "trajectory_id": "t_atif",
            "status": "SUCCEEDED",
            "total_reward": 3.5,
            "steps_agent": None,
            "steps_user": None,
            "steps_system": None,
            "steps_other": None,
            "tokens_prompt": 100,
            "tokens_completion": 50,
            "tokens_cached": 20,
            "num_tool_calls": None,
            "num_repeat_tool_calls": None,
            "tunix__masked_out": False,
            "tunix__prompt_id": "p_1",
            "tunix__group_index": 2,
        }],
    )

  def test_only_the_metadata_and_token_columns_have_values(self) -> None:
    run = stats_lib.RunStats.from_metadata(
        [trajectory_types_testing.TUNIX_METADATA_1]
    )

    # If a new core column shows up here, it holds the value of a trajectory
    # without steps, such as 0 or False, and should be null instead.
    self.assertEqual(
        run.df.columns[run.df.notna().all()].tolist(),
        [
            "trajectory_id",
            "status",
            "total_reward",
            "tokens_prompt",
            "tokens_completion",
            "tokens_cached",
        ],
    )

  def test_equals_the_full_run_in_the_columns_that_metadata_tells(self) -> None:
    trajectories = [
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY,
        _tunix_trajectory(
            "traj_2", status=" timeout ", total_reward=float("nan")
        ),
        _tunix_trajectory("traj_3"),
        # Not a Tunix trajectory, so its Tunix columns are null.
        trajectory_testing.TRAJECTORY_1,
    ]
    diagnostics = (_TUNIX_DIAGNOSTICS,)
    full = stats_lib.RunStats.from_trajectories(
        trajectories, num_total_trajectories=9, diagnostics=diagnostics
    )

    run = stats_lib.RunStats.from_metadata(
        (t.get_metadata() for t in trajectories),
        num_total_trajectories=9,
        diagnostics=diagnostics,
    )

    columns = [
        *stats_lib.metadata_column_dtypes(diagnostics),
        *(f"tokens_{field}" for field in stats_lib.TokenCounts._fields),
    ]
    pd.testing.assert_frame_equal(run.df[columns], full.df[columns])
    self.assertEqual(run.num_total_trajectories, 9)

  def test_tokens_that_only_the_steps_report_are_null(self) -> None:
    run = stats_lib.RunStats.from_metadata(
        [trajectory_types_testing.TUNIX_ROLLOUT_TRAJECTORY.get_metadata()]
    )

    self.assertIsNone(run.tokens)
    self.assertEqual(run.num_with_tokens, 0)

  def test_no_records_give_an_empty_run_without_steps(self) -> None:
    run = stats_lib.RunStats.from_metadata(
        [], num_total_trajectories=2, diagnostics=(_TUNIX_DIAGNOSTICS,)
    )

    self.assertEqual(run.num_trajectories, 0)
    self.assertEqual(run.num_total_trajectories, 2)
    self.assertEqual(run.df.columns.tolist(), list(stats_lib.COLUMN_DTYPES))
    self.assertIsNone(run.steps)
    self.assertIsNone(run.tool_counts)

  def test_omits_columns_of_diagnostics_with_no_matching_records(self) -> None:
    run = stats_lib.RunStats.from_metadata(
        [trajectory_testing.TRAJECTORY_1.get_metadata()],
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )
    full = stats_lib.RunStats.from_trajectories(
        [trajectory_testing.TRAJECTORY_1],
        diagnostics=(_TUNIX_DIAGNOSTICS,),
    )

    self.assertEqual(run.df.columns.tolist(), full.df.columns.tolist())
    self.assertEqual(
        run.to_json_records()[0].keys(), full.to_json_records()[0].keys()
    )

  def test_diagnostics_are_checked_up_front(self) -> None:
    class Shadowing(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"status": "string"}

    with self.assertRaisesRegex(ValueError, "names of core columns"):
      stats_lib.RunStats.from_metadata([], diagnostics=(Shadowing(),))
    with self.assertRaisesRegex(ValueError, "share 'tunix'"):
      stats_lib.RunStats.from_metadata(
          [],
          diagnostics=(
              _TUNIX_DIAGNOSTICS,
              tunix_diagnostics.TunixDiagnostics(),
          ),
      )

  def test_steps_stays_none_independently_of_tool_counts(self) -> None:
    run = stats_lib.RunStats.from_metadata(
        [trajectory_types_testing.TUNIX_METADATA_1]
    )

    self.assertIsNone(dataclasses.replace(run, tool_counts={}).steps)


class GroupKeyTest(absltest.TestCase):

  def test_is_the_first_group_key_that_the_diagnostics_give(self) -> None:
    class OneGroup(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
      COLUMN_DTYPES = {}

      def group_key(
          self, metadata: trajectory_lib.TrajectoryMetadata
      ) -> str | None:
        del metadata  # Unused.
        return "all"

    metadata = _tunix_trajectory(prompt_id="p_1").get_metadata()

    self.assertEqual(
        stats_lib.group_key(metadata, (_TUNIX_DIAGNOSTICS, OneGroup())), "p_1"
    )
    self.assertEqual(
        stats_lib.group_key(metadata, (OneGroup(), _TUNIX_DIAGNOSTICS)), "all"
    )

  def test_a_trajectory_without_a_group_key_has_none(self) -> None:
    # Such a trajectory is a group of one.
    self.assertIsNone(
        stats_lib.group_key(
            _tunix_trajectory().get_metadata(), (_TUNIX_DIAGNOSTICS,)
        )
    )
    self.assertIsNone(
        stats_lib.group_key(_tunix_trajectory(prompt_id="p_1"), ())
    )


def _eval_trajectory(
    trajectory_id: str | None, verdict: str | None
) -> trajectory_lib.Trajectory[Any]:
  """Builds a trajectory of the evaluation schema, without steps."""
  return _EvalMetadata(
      trajectory_id=trajectory_id, agent=_AGENT, verdict=verdict
  ).create_trajectory(steps=[])


class _VerdictGroups(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
  """Groups evaluations by verdict, and reports what each summary receives.

  It also checks that `group_summaries` runs no run-level hook, and gives each
  summary a frame of its own: it drops the trajectory's row from the one it
  gets.
  """

  COLUMN_DTYPES = {"verdict": "string"}

  def group_key(
      self, metadata: trajectory_lib.TrajectoryMetadata
  ) -> str | None:
    if not isinstance(metadata, _EvalMetadata):
      return None
    return metadata.verdict

  def compute_run_summary(
      self, df: pd.DataFrame
  ) -> Mapping[str, schema_diagnostics.JsonValue]:
    del df  # Unused.
    raise AssertionError("group_summaries ran a run-level hook.")

  def compute_group_summary(
      self,
      group: pd.DataFrame,
      row_label: int,
      metrics: trajectory_lib.TrajectoryMetrics | None,
  ) -> Mapping[str, schema_diagnostics.JsonValue]:
    summary: Mapping[str, schema_diagnostics.JsonValue] = {
        # A null ID is `pd.NA`, which is not JSON.
        "group": [
            None if pd.isna(trajectory_id) else trajectory_id
            for trajectory_id in group["trajectory_id"]
        ],
        "row": row_label,
        # Its own column, unprefixed, in the row labeled `row_label`.
        "verdict": str(group.loc[row_label, "verdict"]),
        "metrics": None if metrics is None else metrics.extra,
    }
    group.drop(index=row_label, inplace=True)
    return summary


class GroupSummariesTest(parameterized.TestCase):

  def test_each_trajectory_gets_its_row_and_metrics(self) -> None:
    group = [_eval_trajectory(f"e_{i}", "pass") for i in range(3)]
    metrics = trajectory_lib.TrajectoryMetrics(extra={"score": 1})

    summaries = stats_lib.group_summaries(
        group, {"e_2": None, "e_0": metrics}, diagnostics=(_VerdictGroups(),)
    )

    # In the order of `metrics`, with rows labeled by position in `group`.
    members = ["e_0", "e_1", "e_2"]
    self.assertEqual(
        list(summaries.items()),
        [
            (
                "e_2",
                {
                    "acme_eval": {
                        "group": members,
                        "row": 2,
                        "verdict": "pass",
                        "metrics": None,
                    }
                },
            ),
            (
                "e_0",
                {
                    "acme_eval": {
                        "group": members,
                        "row": 0,
                        "verdict": "pass",
                        "metrics": {"score": 1},
                    }
                },
            ),
        ],
    )

  def test_only_the_diagnostics_that_define_a_group_summarize_it(
      self,
  ) -> None:
    class OneGroup(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {}

      def group_key(
          self, metadata: trajectory_lib.TrajectoryMetadata
      ) -> str | None:
        del metadata  # Unused.
        return "all"

    # `OneGroup` gives every trajectory the key "all" first, but summarizes only
    # `t_0`, the one trajectory of its schema.
    group = [
        _eval_trajectory("e_0", "all"),
        _eval_trajectory("e_1", "fail"),
        _eval_trajectory("e_2", "all"),
        _tunix_trajectory("t_0"),
    ]

    summaries = stats_lib.group_summaries(
        group,
        {"e_0": None, "e_1": None, "t_0": None},
        diagnostics=(OneGroup(), _VerdictGroups()),
    )

    # `_VerdictGroups` gives the key "all" to `e_0` and `e_2` only: it defines
    # their group, from just those two, and not that of `e_1`.
    self.assertEqual(
        summaries,
        {
            "e_0": {
                "acme_eval": {
                    "group": ["e_0", "e_2"],
                    "row": 0,
                    "verdict": "all",
                    "metrics": None,
                }
            },
            "e_1": {},
            "t_0": {"tunix": {}},
        },
    )

  def test_each_diagnostics_gets_only_the_trajectories_of_its_schema(
      self,
  ) -> None:
    # The Tunix diagnostics give the rollouts the key "p_1", and
    # `_VerdictGroups` gives it to the evaluation.
    group = [
        _tunix_trajectory("t_0", prompt_id="p_1"),
        _tunix_trajectory("t_1", prompt_id="p_1"),
        _eval_trajectory("e_0", "p_1"),
    ]

    summaries = stats_lib.group_summaries(
        group,
        {"e_0": None, "t_0": None},
        diagnostics=(_TUNIX_DIAGNOSTICS, _VerdictGroups()),
    )

    self.assertEqual(
        summaries["e_0"],
        {
            "acme_eval": {
                "group": ["e_0"],
                "row": 2,
                "verdict": "p_1",
                "metrics": None,
            }
        },
    )
    self.assertEqual(list(summaries["t_0"]), ["tunix"])
    self.assertEqual(summaries["t_0"]["tunix"]["rollouts"], 2)

  @parameterized.named_parameters(
      ("no_trajectory", []),
      (
          "two_keys",
          [_eval_trajectory("e_0", "pass"), _eval_trajectory("e_1", "fail")],
      ),
      ("no_key", [_eval_trajectory("e_0", None)]),
      (
          "key_and_no_key",
          [_eval_trajectory("e_0", "pass"), _eval_trajectory("e_1", None)],
      ),
  )
  def test_the_trajectories_must_share_a_group_key(
      self, group: list[trajectory_lib.Trajectory[Any]]
  ) -> None:
    with self.assertRaisesRegex(ValueError, "must all have the same group key"):
      stats_lib.group_summaries(group, {}, diagnostics=(_VerdictGroups(),))

  def test_the_summarized_trajectories_must_be_in_the_group(self) -> None:
    with self.assertRaisesRegex(
        ValueError, r"\['e_9'\] are not in the group 'pass'"
    ):
      stats_lib.group_summaries(
          [_eval_trajectory("e_0", "pass")],
          {"e_9": None},
          diagnostics=(_VerdictGroups(),),
      )

  @parameterized.named_parameters(
      ("duplicate_summarized", "e_0"),
      ("other_summarized", "e_1"),
  )
  def test_the_trajectories_must_have_distinct_ids(
      self, summarized: str
  ) -> None:
    group = [
        _eval_trajectory("e_0", "pass"),
        _eval_trajectory("e_1", "pass"),
        _eval_trajectory("e_0", "pass"),
    ]

    with self.assertRaisesRegex(
        ValueError, r"\['e_0'\] more than once in the group 'pass'"
    ):
      stats_lib.group_summaries(
          group, {summarized: None}, diagnostics=(_VerdictGroups(),)
      )

  def test_trajectories_without_an_id_are_not_duplicates(self) -> None:
    group = [
        _eval_trajectory(None, "pass"),
        _eval_trajectory("e_1", "pass"),
        _eval_trajectory(None, "pass"),
    ]

    summaries = stats_lib.group_summaries(
        group, {"e_1": None}, diagnostics=(_VerdictGroups(),)
    )

    # Both are in the group, with a null ID, though neither can be summarized.
    self.assertEqual(
        summaries,
        {
            "e_1": {
                "acme_eval": {
                    "group": [None, "e_1", None],
                    "row": 1,
                    "verdict": "pass",
                    "metrics": None,
                }
            }
        },
    )

  def test_a_trajectory_without_an_id_cannot_be_summarized(self) -> None:
    group = [_eval_trajectory(None, "pass")]
    diagnostics = (_VerdictGroups(),)

    with self.assertRaisesRegex(
        ValueError, r"\[None\] are not in the group 'pass'"
    ):
      stats_lib.group_summaries(group, {None: None}, diagnostics=diagnostics)  # pyrefly: ignore[bad-assignment]

  def test_a_group_summary_must_be_json(self) -> None:
    # `_VerdictGroups` reports the metrics' `extra` as is: here, with a set.
    metrics = trajectory_lib.TrajectoryMetrics(extra={"tags": {"a"}})

    with self.assertRaisesRegex(TypeError, "not JSON serializable"):
      stats_lib.group_summaries(
          [_eval_trajectory("e_0", "pass")],
          {"e_0": metrics},
          diagnostics=(_VerdictGroups(),),
      )

  def test_an_inactive_diagnostics_summarizes_nothing(self) -> None:
    # No trajectory of the group has the schema of the Tunix diagnostics.
    summaries = stats_lib.group_summaries(
        [_eval_trajectory("e_0", "pass")],
        {"e_0": None},
        diagnostics=(_TUNIX_DIAGNOSTICS, _VerdictGroups()),
    )

    self.assertEqual(list(summaries["e_0"]), ["acme_eval"])


if __name__ == "__main__":
  absltest.main()
