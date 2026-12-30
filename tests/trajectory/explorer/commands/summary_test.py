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

"""Unit tests for SummaryCommand execution."""

from collections.abc import Sequence
import contextlib
import io
import itertools
import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing
from tunix.trajectory.explorer.commands import loading
from tunix.trajectory.explorer.commands import summary
from tunix.trajectory.explorer.commands import testing
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

_NO_OUTCOME_TRAJECTORY_1 = trajectory_testing.TRAJECTORY_1
_NO_OUTCOME_TRAJECTORY_2 = trajectory_testing.TRAJECTORY_2
_TOOL_CALLING_TRAJECTORY = trajectory_types_testing.PAIRED_ATIF_TRAJECTORY
_SUCCEEDED_TRAJECTORY = trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY
_ROLLOUT_TRAJECTORY = trajectory_types_testing.TUNIX_ROLLOUT_TRAJECTORY
_TUNIX_DIAGNOSTICS = (tunix_diagnostics.TunixDiagnostics(),)


def _rollout(
    trajectory_id: str, prompt_id: str | None
) -> trajectory_types.TunixTrajectory:
  """Returns a succeeded Tunix rollout of `prompt_id`."""
  return _SUCCEEDED_TRAJECTORY.model_copy(
      update={"trajectory_id": trajectory_id, "prompt_id": prompt_id}
  )


class MixedSchemaReader(
    trajectory_client.TrajectoryReader[trajectory_lib.TrajectoryMetadata]
):
  """Reads the given trajectories, which may be of several schemas.

  No store can serve such a run, since a store holds a single metadata type.
  """

  def __init__(
      self, trajectories: Sequence[trajectory_lib.Trajectory[Any]]
  ) -> None:
    self._trajectories: dict[str, trajectory_lib.Trajectory[Any]] = {}
    for t in trajectories:
      assert t.trajectory_id is not None
      self._trajectories[t.trajectory_id] = t

  def get_trajectories_metadata(
      self,
      trajectory_ids: Sequence[str] | None = None,
      *,
      ignore_missing: bool = False,
  ) -> dict[str, trajectory_lib.TrajectoryMetadata]:
    del ignore_missing  # Unused: `summary` requests only present IDs.
    if trajectory_ids is None:
      return {i: t.get_metadata() for i, t in self._trajectories.items()}
    return {i: self._trajectories[i].get_metadata() for i in trajectory_ids}

  def get_trajectories(
      self,
      trajectory_ids: Sequence[str],
      *,
      ignore_missing: bool = False,
      strict: bool = True,
  ) -> dict[str, trajectory_lib.Trajectory[Any]]:
    del ignore_missing, strict  # Unused: the trajectories are all complete.
    return {i: self._trajectories[i] for i in trajectory_ids}

  def get_trajectories_metrics(
      self,
      trajectory_ids: Sequence[str] | None = None,
  ) -> dict[str, trajectory_lib.TrajectoryMetrics]:
    del trajectory_ids  # Unused.
    raise NotImplementedError("`summary` does not read metrics.")


class SummaryTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.cmd = summary.SummaryCommand()
    self.table_cmd = summary.SummaryCommand(show_trajectory_table=True)

  def test_empty_store(self) -> None:
    mem_store = testing.create_store(prefill=False)
    exit_code, out = testing.execute_command(self.cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertEqual(out.strip(), "No trajectories found.")

  def test_empty_store_json(self) -> None:
    mem_store = testing.create_store(prefill=False)
    exit_code, out = testing.execute_command(
        self.cmd, mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertEqual(data["run"]["num_trajectories"], 0)
    self.assertEqual(data["trajectories"], [])

  def test_human_readable_lists_every_trajectory_and_totals(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _NO_OUTCOME_TRAJECTORY_2]
    )
    exit_code, out = testing.execute_command(self.table_cmd, mem_store)
    self.assertEqual(exit_code, 0)
    lines = out.splitlines()
    # Header plus one row per trajectory; the fixtures report no status,
    # tokens or reward, so those columns are "-". Cells are right-justified.
    self.assertIn("trajectory", lines[0])
    self.assertRegex(
        lines[1],
        rf"^\s*{_NO_OUTCOME_TRAJECTORY_1.trajectory_id}"
        r"\s+-\s+1\s+1\s+0\s+-\s+0\s+-$",
    )
    self.assertRegex(
        lines[2],
        rf"^\s*{_NO_OUTCOME_TRAJECTORY_2.trajectory_id}"
        r"\s+-\s+5\s+3\s+2\s+-\s+0\s+-$",
    )
    self.assertIn("Trajectories: 2", out)
    self.assertIn("Steps: 6 (agent 4, user 2, system 0, other 0)", out)
    self.assertIn("Tokens: - reported by 0/2", out)
    self.assertIn("Statuses: - reported by 0/2", out)
    self.assertNotIn("Rewards by status:", out)
    self.assertIn("Mean reward: - reported by 0/2", out)
    self.assertNotIn("Tool calls:", out)

  def test_human_readable_prints_only_the_totals_by_default(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _NO_OUTCOME_TRAJECTORY_2]
    )
    exit_code, out = testing.execute_command(self.cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertStartsWith(out, "Trajectories: 2\n")
    self.assertNotIn(_NO_OUTCOME_TRAJECTORY_1.trajectory_id, out)
    # The flag only adds the table, and a blank line, above the same totals.
    _, with_table = testing.execute_command(self.table_cmd, mem_store)
    self.assertEndsWith(with_table, f"\n\n{out}")

  def test_human_readable_with_tokens_tools_and_status(self) -> None:
    # The Tunix schema declares `status` and `total_reward`.
    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])
    exit_code, out = testing.execute_command(self.table_cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertRegex(
        out.splitlines()[1],
        rf"^\s*{_SUCCEEDED_TRAJECTORY.trajectory_id}"
        rf"\s+{_SUCCEEDED_TRAJECTORY.status}\s+3\s+1\s+2\s+150 \(100\+50\)"
        rf"\s+1\s+{_SUCCEEDED_TRAJECTORY.total_reward}$",
    )
    self.assertIn("Tokens: 150 (100+50) reported by 1/1", out)
    self.assertIn(
        f"Statuses: {_SUCCEEDED_TRAJECTORY.status} x1 reported by 1/1", out
    )
    self.assertIn(
        f"Mean reward: {_SUCCEEDED_TRAJECTORY.total_reward} reported by 1/1",
        out,
    )
    self.assertIn("Tool calls: search x1", out)
    # A rollout reports only completion tokens, so no prompt count is shown.
    rollout_store = testing.create_store(trajectories=[_ROLLOUT_TRAJECTORY])
    _, rollout_out = testing.execute_command(self.table_cmd, rollout_store)
    self.assertRegex(
        rollout_out.splitlines()[1],
        rf"^\s*{_ROLLOUT_TRAJECTORY.trajectory_id}"
        r"\s+-\s+5\s+2\s+3\s+8 completion\s+0\s+-$",
    )
    self.assertIn("Tokens: 8 completion reported by 1/1", rollout_out)

  def test_human_readable_rewards_by_status_follow_the_statuses(self) -> None:
    truncated = _SUCCEEDED_TRAJECTORY.model_copy(
        update={
            "trajectory_id": "t_truncated",
            "status": "MAX_STEPS_REACHED",
            "total_reward": 0.0,
        }
    )
    unscored = _SUCCEEDED_TRAJECTORY.model_copy(
        update={"trajectory_id": "t_unscored", "total_reward": None}
    )
    mem_store = testing.create_store(
        trajectories=[truncated, _SUCCEEDED_TRAJECTORY, unscored]
    )
    exit_code, out = testing.execute_command(self.cmd, mem_store)
    self.assertEqual(exit_code, 0)
    # The most frequent status comes first, as on the `Statuses:` line.
    self.assertIn(
        "Statuses: SUCCEEDED x2, MAX_STEPS_REACHED x1 reported by 3/3\n"
        "Rewards by status:\n"
        "  SUCCEEDED:         1 r>0, 0 r<=0, 1 unscored\n"
        "  MAX_STEPS_REACHED: 0 r>0, 1 r<=0, 0 unscored\n"
        "Mean reward: 1.75 reported by 2/3\n",
        out,
    )

  def test_any_status_is_counted_upper_cased(self) -> None:
    # A status outside `TrajectoryStatus` used to make the whole run fail.
    trajectory = _SUCCEEDED_TRAJECTORY.model_copy(
        update={"status": "completed"}
    )
    mem_store = testing.create_store(trajectories=[trajectory])
    exit_code, out = testing.execute_command(self.cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn("Statuses: COMPLETED x1 reported by 1/1", out)

  def test_json_output(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _TOOL_CALLING_TRAJECTORY]
    )
    exit_code, out = testing.execute_command(
        self.cmd, mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertEqual(data["run"]["num_trajectories"], 2)
    self.assertEqual(data["run"]["steps"]["total"], 4)
    self.assertEqual(data["run"]["tokens"]["total"], 150)
    self.assertEqual(data["run"]["num_with_tokens"], 1)
    self.assertEqual(data["run"]["status_counts"], {"SUCCEEDED": 1})
    self.assertEqual(
        data["run"]["reward_signs_by_status"],
        {
            "SUCCEEDED": {
                "positive": 1,
                "non_positive": 0,
                "unscored": 0,
                "total": 1,
            }
        },
    )
    self.assertEqual(data["run"]["mean_reward"], 3.5)
    self.assertEqual(data["run"]["tool_counts"], {"search": 1})
    # One flat record per trajectory, the columns of `RunStats.df`, with
    # unreported quantities as null.
    self.assertEqual(
        [t["trajectory_id"] for t in data["trajectories"]],
        [
            _NO_OUTCOME_TRAJECTORY_1.trajectory_id,
            _TOOL_CALLING_TRAJECTORY.trajectory_id,
        ],
    )
    self.assertEqual(
        data["trajectories"][0],
        {
            "trajectory_id": _NO_OUTCOME_TRAJECTORY_1.trajectory_id,
            "status": None,
            "total_reward": None,
            "steps_agent": 1,
            "steps_user": 0,
            "steps_system": 0,
            "steps_other": 0,
            "tokens_prompt": None,
            "tokens_completion": None,
            "tokens_cached": None,
            "num_tool_calls": 0,
            "num_repeat_tool_calls": 0,
        },
    )
    self.assertEqual(data["trajectories"][1]["tokens_prompt"], 100)

  def test_json_output_ignores_the_trajectory_table_flag(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _TOOL_CALLING_TRAJECTORY]
    )
    _, out = testing.execute_command(self.cmd, mem_store, output_json=True)
    _, table_out = testing.execute_command(
        self.table_cmd, mem_store, output_json=True
    )
    self.assertEqual(table_out, out)
    self.assertLen(json.loads(out)["trajectories"], 2)

  def test_json_output_with_status_and_reward(self) -> None:
    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])
    exit_code, out = testing.execute_command(
        self.cmd, mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertEqual(
        data["run"]["status_counts"], {_SUCCEEDED_TRAJECTORY.status: 1}
    )
    self.assertEqual(
        data["run"]["reward_signs_by_status"],
        {
            _SUCCEEDED_TRAJECTORY.status: {
                "positive": 1,
                "non_positive": 0,
                "unscored": 0,
                "total": 1,
            }
        },
    )
    self.assertEqual(
        data["run"]["mean_reward"], _SUCCEEDED_TRAJECTORY.total_reward
    )
    self.assertEqual(
        data["trajectories"][0]["status"], _SUCCEEDED_TRAJECTORY.status
    )
    self.assertEqual(
        data["trajectories"][0]["total_reward"],
        _SUCCEEDED_TRAJECTORY.total_reward,
    )

  def test_json_output_keeps_full_reward_precision(self) -> None:
    # 1/3 has 16 significant digits; a lossy serializer (e.g. pandas'
    # `to_json`, which rounds to 10) would make the row disagree with the
    # run-level mean computed from the very same value.
    trajectory = _SUCCEEDED_TRAJECTORY.model_copy(
        update={"total_reward": 1 / 3}
    )
    mem_store = testing.create_store(trajectories=[trajectory])
    exit_code, out = testing.execute_command(
        self.cmd, mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertEqual(data["trajectories"][0]["total_reward"], 1 / 3)
    self.assertEqual(data["run"]["mean_reward"], 1 / 3)

  def test_json_output_has_null_for_a_non_finite_reward(self) -> None:
    # NaN is also how pandas marks a missing value; inf is not.
    for reward in (float("nan"), float("inf")):
      with self.subTest(reward=reward):
        # The last rollout of a prompt group of 3, so that the group
        # statistics are computed too.
        mem_store = testing.create_store(
            trajectories=trajectory_types_testing.make_prompt_group(
                [1.0, 0.0, reward]
            )
        )
        exit_code, out = testing.execute_command(
            self.cmd,
            mem_store,
            output_json=True,
            diagnostics=_TUNIX_DIAGNOSTICS,
        )
        self.assertEqual(exit_code, 0)
        data = testing.parse_standard_json(out)
        self.assertIsNone(data["trajectories"][2]["total_reward"])
        self.assertEqual(data["run"]["mean_reward"], 0.5)
        self.assertIsNotNone(
            data["run"]["schema_stats"]["tunix"]["prompt_groups"]["regimes"]
        )

  def test_json_output_with_schema_diagnostics(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_SUCCEEDED_TRAJECTORY, _ROLLOUT_TRAJECTORY]
    )
    exit_code, out = testing.execute_command(
        self.cmd, mem_store, output_json=True, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    # The rollout has no `prompt_id`, so the only group has 1 rollout (G = 1):
    # the run has no regimes, and no sample groups.
    self.assertEqual(
        data["run"]["schema_stats"],
        {
            "tunix": {
                "prompt_groups": {
                    "num_groups": 1,
                    "num_incomplete": 0,
                    "num_ungrouped": 1,
                    "regimes": None,
                },
                "logprobs": {
                    "mean": -0.35,
                    "min": -0.5,
                    "num_non_finite": 0,
                    "num_zero_mask": 0,
                    "num_misaligned": 0,
                },
                "sample_groups": {"contrastive": [], "dead_or_degenerate": []},
            }
        },
    )
    # The rollout was not post-processed, so it does not report the value.
    self.assertEqual(
        [t["tunix__masked_out"] for t in data["trajectories"]], [False, None]
    )
    # Hidden columns are reported too; the rollout has no status.
    self.assertEqual(
        [t["tunix__trainable_tokens"] for t in data["trajectories"]], [2, None]
    )
    self.assertEqual(
        [t["tunix__valid"] for t in data["trajectories"]], [True, False]
    )

  def test_human_readable_with_schema_diagnostics(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_SUCCEEDED_TRAJECTORY, _ROLLOUT_TRAJECTORY]
    )
    exit_code, out = testing.execute_command(
        self.table_cmd, mem_store, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    lines = out.splitlines()
    # Schema columns come after the base columns; `masked_out` is hidden.
    self.assertRegex(lines[0], r"\s+reward\s+valid\s+logp_mean\s+logp_min$")
    self.assertRegex(
        lines[1],
        rf"\s+{_SUCCEEDED_TRAJECTORY.total_reward}\s+True\s+-0\.35\s+-0\.5$",
    )
    # The rollout reports no status, reward or logprobs, so it is not valid.
    self.assertRegex(lines[2], r"\s+-\s+False\s+-\s+-$")
    # Schema totals come before the tool calls.
    self.assertIn(
        "Mean reward: 3.5 reported by 1/2\n"
        "Prompt Groups: 1 (0 incomplete, 1 ungrouped trajectories)\n"
        "Rollout Logprobs (mask=1): mean -0.35, min -0.5"
        "  |  Anomalies: 0 non_finite, 0 zero_mask, 0 misaligned\n"
        "Tool calls: search x1\n",
        out,
    )

  def test_schema_diagnostics_skip_runs_of_other_schemas(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _TOOL_CALLING_TRAJECTORY]
    )
    _, with_diagnostics = testing.execute_command(
        self.table_cmd, mem_store, diagnostics=_TUNIX_DIAGNOSTICS
    )
    _, without_diagnostics = testing.execute_command(self.table_cmd, mem_store)
    self.assertMultiLineEqual(with_diagnostics, without_diagnostics)

  def test_schema_columns_show_dash_in_rows_of_other_schemas(self) -> None:
    class PromptDiagnostics(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"prompt_id": "string"}

    other_prompt = _SUCCEEDED_TRAJECTORY.model_copy(
        update={"trajectory_id": "t_other_prompt", "prompt_id": "p_2"}
    )
    # The diagnostics apply to rows 0 and 2 only, which `columns_of()` returns
    # under their labels in `RunStats.df`, so each value lands on its own row.
    reader = MixedSchemaReader(
        [_SUCCEEDED_TRAJECTORY, _NO_OUTCOME_TRAJECTORY_1, other_prompt]
    )
    exit_code, out = testing.execute_command(
        self.table_cmd, reader, diagnostics=(PromptDiagnostics(),)
    )
    self.assertEqual(exit_code, 0)
    lines = out.splitlines()
    self.assertRegex(lines[0], r"\s+reward\s+prompt_id$")
    self.assertRegex(
        lines[1],
        rf"^\s*{_SUCCEEDED_TRAJECTORY.trajectory_id}\s.*"
        rf"\s{_SUCCEEDED_TRAJECTORY.prompt_id}$",
    )
    self.assertRegex(
        lines[2], rf"^\s*{_NO_OUTCOME_TRAJECTORY_1.trajectory_id}\s.*\s-$"
    )
    self.assertRegex(
        lines[3],
        rf"^\s*{other_prompt.trajectory_id}\s.*\s{other_prompt.prompt_id}$",
    )

  def test_hidden_schema_columns_are_only_in_json(self) -> None:
    class HidingDiagnostics(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"masked_out": "boolean", "prompt_id": "string"}
      HIDDEN_COLUMNS = frozenset({"prompt_id"})

    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])
    diagnostics = (HidingDiagnostics(),)
    _, out = testing.execute_command(
        self.table_cmd, mem_store, diagnostics=diagnostics
    )
    _, json_out = testing.execute_command(
        self.cmd, mem_store, output_json=True, diagnostics=diagnostics
    )
    self.assertRegex(out.splitlines()[0], r"\s+reward\s+masked_out$")
    self.assertNotIn(_SUCCEEDED_TRAJECTORY.prompt_id, out)
    self.assertEqual(
        json.loads(json_out)["trajectories"][0]["tunix__prompt_id"],
        _SUCCEEDED_TRAJECTORY.prompt_id,
    )

  def test_limit_truncates_loaded_trajectories_and_updates_totals(self) -> None:
    mem_store = testing.create_store(
        trajectories=[
            _NO_OUTCOME_TRAJECTORY_1,
            _NO_OUTCOME_TRAJECTORY_2,
            _TOOL_CALLING_TRAJECTORY,
        ]
    )
    cmd = summary.SummaryCommand(limit=2, show_trajectory_table=True)
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn(_NO_OUTCOME_TRAJECTORY_1.trajectory_id, out)
    self.assertIn(_NO_OUTCOME_TRAJECTORY_2.trajectory_id, out)
    self.assertNotIn(_TOOL_CALLING_TRAJECTORY.trajectory_id, out)
    self.assertIn("Trajectories: 2 (of 3)", out)

  def test_trajectories_are_loaded_in_chunks(self) -> None:
    reader = testing.TrackingReader(
        testing.create_store(
            trajectories=[
                _NO_OUTCOME_TRAJECTORY_1,
                _NO_OUTCOME_TRAJECTORY_2,
                _TOOL_CALLING_TRAJECTORY,
            ]
        )
    )
    with mock.patch.object(loading, "CHUNK_SIZE", 2):
      exit_code, out = testing.execute_command(self.cmd, reader)

    self.assertEqual(exit_code, 0)
    self.assertEqual(
        reader.requested_ids,
        [
            [
                _NO_OUTCOME_TRAJECTORY_1.trajectory_id,
                _NO_OUTCOME_TRAJECTORY_2.trajectory_id,
            ],
            [_TOOL_CALLING_TRAJECTORY.trajectory_id],
        ],
    )
    self.assertStartsWith(out, "Trajectories: 3\n")

  def test_limit_bounds_get_trajectories_call(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _NO_OUTCOME_TRAJECTORY_2]
    )
    tracking_reader = testing.TrackingReader(mem_store)
    cmd = summary.SummaryCommand(limit=1)
    exit_code, _ = testing.execute_command(cmd, tracking_reader)
    self.assertEqual(exit_code, 0)
    self.assertEqual(
        tracking_reader.requested_ids,
        [[_NO_OUTCOME_TRAJECTORY_1.trajectory_id]],
    )

  def test_limit_json_output(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _TOOL_CALLING_TRAJECTORY]
    )
    cmd = summary.SummaryCommand(limit=1)
    exit_code, out = testing.execute_command(cmd, mem_store, output_json=True)
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertEqual(data["run"]["num_trajectories"], 1)
    self.assertEqual(data["run"]["num_total_trajectories"], 2)
    self.assertLen(data["trajectories"], 1)
    self.assertEqual(
        data["trajectories"][0]["trajectory_id"],
        _NO_OUTCOME_TRAJECTORY_1.trajectory_id,
    )

  def test_limit_greater_than_total_shows_normal_totals(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _NO_OUTCOME_TRAJECTORY_2]
    )
    cmd = summary.SummaryCommand(limit=5)
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn("Trajectories: 2", out)
    self.assertNotIn("(of 2)", out)

  def test_limit_zero_with_trajectories(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _NO_OUTCOME_TRAJECTORY_2]
    )
    cmd = summary.SummaryCommand(limit=0)
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn("Trajectories: 0 (of 2)", out)

    exit_code, json_out = testing.execute_command(
        cmd, mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(json_out)
    self.assertEqual(data["run"]["num_trajectories"], 0)
    self.assertEqual(data["run"]["num_total_trajectories"], 2)
    self.assertEmpty(data["trajectories"])

  def test_negative_limit_exits_2(self) -> None:
    mem_store = testing.create_store(trajectories=[_NO_OUTCOME_TRAJECTORY_1])
    cmd = summary.SummaryCommand(limit=-1)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      exit_code = cmd.execute(mem_store)
    self.assertEqual(exit_code, 2)
    self.assertIn(
        "trajectory-explore: error: --limit must be non-negative, got -1",
        stderr.getvalue(),
    )

  def test_limit_loads_whole_prompt_groups(self) -> None:
    # 64 prompts with 8 rollouts each, listed prompt by prompt.
    rollouts = [_rollout(f"t{i}", f"p{i // 8}") for i in range(512)]
    reader = testing.TrackingReader(testing.create_store(trajectories=rollouts))
    exit_code, out = testing.execute_command(
        summary.SummaryCommand(limit=500),
        reader,
        diagnostics=_TUNIX_DIAGNOSTICS,
    )
    self.assertEqual(exit_code, 0)
    # The 63rd group would take the count past the limit, so it does not load.
    self.assertEqual(
        list(itertools.chain.from_iterable(reader.requested_ids)),
        [f"t{i}" for i in range(496)],
    )
    self.assertIn("Trajectories: 496 (of 512)", out)

  def test_limit_loads_interleaved_groups_whole(self) -> None:
    rollouts = [
        _rollout("a1", "a"),
        _rollout("b1", "b"),
        _rollout("a2", "a"),
        _rollout("c1", "c"),
        _rollout("b2", "b"),
    ]
    reader = testing.TrackingReader(testing.create_store(trajectories=rollouts))
    exit_code, _ = testing.execute_command(
        summary.SummaryCommand(limit=4), reader, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    # Groups a and b load whole, in store order, and group c would not fit.
    self.assertEqual(reader.requested_ids, [["a1", "b1", "a2", "b2"]])

  def test_limit_counts_a_rollout_without_prompt_id_as_a_group_of_one(
      self,
  ) -> None:
    # The e rollouts have an empty `prompt_id`, and the n rollouts have none.
    rollouts = [
        _rollout("e1", ""),
        _rollout("n1", None),
        _rollout("a1", "a"),
        _rollout("e2", ""),
        _rollout("a2", "a"),
        _rollout("n2", None),
    ]
    reader = testing.TrackingReader(testing.create_store(trajectories=rollouts))
    exit_code, out = testing.execute_command(
        summary.SummaryCommand(limit=4), reader, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    self.assertEqual(reader.requested_ids, [["e1", "n1", "a1", "a2"]])
    self.assertIn("Trajectories: 4 (of 6)", out)
    # The run summary agrees: e1 and n1 are ungrouped, and a is one group.
    self.assertIn(
        "Prompt Groups: 1 (0 incomplete, 2 ungrouped trajectories)", out
    )

  def test_limit_loads_nothing_if_the_first_group_does_not_fit(self) -> None:
    rollouts = [_rollout(f"t{i}", f"p{i // 8}") for i in range(16)]
    reader = testing.TrackingReader(testing.create_store(trajectories=rollouts))
    exit_code, out = testing.execute_command(
        summary.SummaryCommand(limit=5), reader, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    self.assertEmpty(reader.requested_ids)
    self.assertStartsWith(out, "Trajectories: 0 (of 16)\n")

  def test_limit_stops_at_the_first_group_that_does_not_fit(self) -> None:
    # Groups of 2, 10 and 3 rollouts: b does not fit, so c does not load
    # either, although it would fit.
    rollouts = (
        [_rollout(f"a{i}", "a") for i in range(2)]
        + [_rollout(f"b{i}", "b") for i in range(10)]
        + [_rollout(f"c{i}", "c") for i in range(3)]
    )
    reader = testing.TrackingReader(testing.create_store(trajectories=rollouts))
    exit_code, out = testing.execute_command(
        summary.SummaryCommand(limit=5), reader, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    self.assertEqual(reader.requested_ids, [["a0", "a1"]])
    self.assertIn("Trajectories: 2 (of 15)", out)

  def test_limit_zero_prints_no_trajectory_table(self) -> None:
    mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY_1, _NO_OUTCOME_TRAJECTORY_2]
    )
    _, out = testing.execute_command(summary.SummaryCommand(limit=0), mem_store)
    exit_code, with_table = testing.execute_command(
        summary.SummaryCommand(limit=0, show_trajectory_table=True), mem_store
    )
    self.assertEqual(exit_code, 0)
    self.assertEqual(with_table, out)
    self.assertStartsWith(out, "Trajectories: 0 (of 2)\n")

  def test_metadata_only_loads_no_steps(self) -> None:
    reader = testing.TrackingReader(
        testing.create_store(
            trajectories=[_SUCCEEDED_TRAJECTORY, _ROLLOUT_TRAJECTORY]
        )
    )

    exit_code, out = testing.execute_command(
        summary.SummaryCommand(metadata_only=True),
        reader,
        diagnostics=_TUNIX_DIAGNOSTICS,
    )

    self.assertEqual(exit_code, 0)
    # Only the steps of the rollout report its tokens.
    self.assertEqual(
        out,
        "Trajectories: 2\n"
        "Steps: -\n"
        "Tokens: 150 (100+50) reported by 1/2\n"
        "Statuses: SUCCEEDED x1 reported by 1/2\n"
        "Rewards by status:\n"
        "  SUCCEEDED: 1 r>0, 0 r<=0, 0 unscored\n"
        "Mean reward: 3.5 reported by 1/2\n"
        "Tool calls: -\n",
    )
    self.assertEmpty(reader.requested_ids)

  def test_metadata_only_table_leaves_out_what_needs_the_steps(self) -> None:
    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])

    _, out = testing.execute_command(
        summary.SummaryCommand(metadata_only=True, show_trajectory_table=True),
        mem_store,
        diagnostics=_TUNIX_DIAGNOSTICS,
    )

    header, row, *_ = out.splitlines()
    # Without the columns of the Tunix diagnostics.
    self.assertEqual(
        header.split(),
        "trajectory status steps agent env tokens tool calls reward".split(),
    )
    self.assertEqual(
        row.split(),
        ["t_atif", "SUCCEEDED", "-", "-", "-", "150", "(100+50)", "-", "3.5"],
    )

  def test_metadata_only_json_output_keeps_the_keys_of_the_totals(self) -> None:
    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])

    _, out = testing.execute_command(
        summary.SummaryCommand(metadata_only=True),
        mem_store,
        output_json=True,
        diagnostics=_TUNIX_DIAGNOSTICS,
    )
    _, full_out = testing.execute_command(
        self.cmd, mem_store, output_json=True, diagnostics=_TUNIX_DIAGNOSTICS
    )

    data = testing.parse_standard_json(out)
    full_data = testing.parse_standard_json(full_out)
    self.assertEqual(data["run"].keys(), full_data["run"].keys())
    self.assertIsNone(data["run"]["steps"])
    self.assertIsNone(data["run"]["tool_counts"])
    (record,) = data["trajectories"]
    (full_record,) = full_data["trajectories"]
    self.assertContainsSubset(record.keys(), full_record.keys())
    self.assertEqual(record["total_reward"], 3.5)
    self.assertIsNone(record["steps_agent"])
    # A column that the Tunix diagnostics read from the metadata.
    self.assertEqual(
        record["tunix__prompt_id"], _SUCCEEDED_TRAJECTORY.prompt_id
    )

  def test_metadata_only_json_omits_inactive_schema_columns(self) -> None:
    mem_store = testing.create_store(trajectories=[_NO_OUTCOME_TRAJECTORY_1])

    _, out = testing.execute_command(
        summary.SummaryCommand(metadata_only=True),
        mem_store,
        output_json=True,
        diagnostics=_TUNIX_DIAGNOSTICS,
    )
    _, full_out = testing.execute_command(
        self.cmd, mem_store, output_json=True, diagnostics=_TUNIX_DIAGNOSTICS
    )

    (record,) = testing.parse_standard_json(out)["trajectories"]
    (full_record,) = testing.parse_standard_json(full_out)["trajectories"]
    self.assertEqual(record.keys(), full_record.keys())

  def test_metadata_only_with_limit_takes_whole_groups(self) -> None:
    rollouts = [
        _rollout("a1", "a"),
        _rollout("b1", "b"),
        _rollout("a2", "a"),
        _rollout("c1", "c"),
        _rollout("b2", "b"),
    ]
    reader = testing.TrackingReader(testing.create_store(trajectories=rollouts))

    _, out = testing.execute_command(
        summary.SummaryCommand(limit=4, metadata_only=True),
        reader,
        output_json=True,
        diagnostics=_TUNIX_DIAGNOSTICS,
    )

    data = json.loads(out)
    # Groups a and b are whole, in store order, and group c would not fit.
    self.assertEqual(
        [t["trajectory_id"] for t in data["trajectories"]],
        ["a1", "b1", "a2", "b2"],
    )
    self.assertEqual(data["run"]["num_total_trajectories"], 5)
    self.assertEmpty(reader.requested_ids)

  def test_metadata_only_keeps_the_outcome_of_an_incomplete_trajectory(
      self,
  ) -> None:
    mem_store = testing.create_store(
        trajectories=[testing.drop_step(_TOOL_CALLING_TRAJECTORY, 2)]
    )

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      _, out = testing.execute_command(
          summary.SummaryCommand(metadata_only=True), mem_store
      )
    full_stderr = io.StringIO()
    with contextlib.redirect_stderr(full_stderr):
      _, full_out = testing.execute_command(self.cmd, mem_store)

    self.assertEmpty(stderr.getvalue())
    self.assertIn("Statuses: SUCCEEDED x1 reported by 1/1", out)
    self.assertIn("Mean reward: 3.5 reported by 1/1", out)
    # Reading the steps reveals the gap, which clears the status and reward,
    # with a warning.
    self.assertEqual(
        full_stderr.getvalue(),
        "trajectory-explore: warning: 1 trajectory incomplete in the store,"
        " read only in part: t_atif\n",
    )
    self.assertIn("Statuses: - reported by 0/1", full_out)
    self.assertIn("Mean reward: - reported by 0/1", full_out)

  def test_reads_trajectories_by_the_ids_that_the_store_lists(self) -> None:
    # Two metadata files that name the same trajectory, as if one had been
    # copied into the directory of another.
    reader = mock.create_autospec(
        trajectory_client.TrajectoryReader, instance=True
    )
    reader.get_trajectories_metadata.return_value = {
        "t1": _SUCCEEDED_TRAJECTORY.get_metadata(),
        "t2": _SUCCEEDED_TRAJECTORY.get_metadata(),
    }
    reader.get_trajectories.side_effect = lambda ids, **_: dict.fromkeys(
        ids, _SUCCEEDED_TRAJECTORY
    )

    _, out = testing.execute_command(self.cmd, reader)
    _, metadata_only_out = testing.execute_command(
        summary.SummaryCommand(metadata_only=True), reader
    )

    reader.get_trajectories.assert_called_once_with(["t1", "t2"], strict=False)
    self.assertStartsWith(out, "Trajectories: 2\n")
    self.assertStartsWith(metadata_only_out, "Trajectories: 2\n")


if __name__ == "__main__":
  absltest.main()
