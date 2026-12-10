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

"""Unit tests for ShowCommand execution."""

import contextlib
import io
import json
import textwrap
from typing import Any

from absl.testing import absltest
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory.explorer.commands import show
from tunix.trajectory.explorer.commands import testing
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

_NO_OUTCOME_TRAJECTORY = trajectory_testing.TRAJECTORY_2
_TOOL_CALLING_TRAJECTORY = trajectory_testing.PAIRED_ATIF_TRAJECTORY
_SUCCEEDED_TRAJECTORY = trajectory_testing.PAIRED_TUNIX_TRAJECTORY
_ROLLOUT_TRAJECTORY = trajectory_testing.TUNIX_ROLLOUT_TRAJECTORY
_TUNIX_DIAGNOSTICS = (tunix_diagnostics.TunixDiagnostics(),)


def _trajectory_id(trajectory: trajectory_lib.Trajectory[Any]) -> str:
  """Returns the fixture's ID, which every stored fixture must carry."""
  if trajectory.trajectory_id is None:
    raise ValueError("test fixture has no trajectory_id")
  return trajectory.trajectory_id


class ShowTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.mem_store = testing.create_store(
        trajectories=[_NO_OUTCOME_TRAJECTORY, _TOOL_CALLING_TRAJECTORY]
    )

  def test_unknown_trajectory_exits_1_with_message_on_stderr(self) -> None:
    cmd = show.ShowCommand(trajectory_id=["nope"])
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      exit_code, out = testing.execute_command(cmd, self.mem_store)
    self.assertEqual(exit_code, 1)
    self.assertEmpty(out)
    self.assertIn("trajectory not found: nope", stderr.getvalue())

  def test_header_and_steps(self) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_NO_OUTCOME_TRAJECTORY)]
    )
    exit_code, out = testing.execute_command(cmd, self.mem_store)
    self.assertEqual(exit_code, 0)
    expected = textwrap.dedent("""\
        Trajectory traj_1002
        Agent: agent_v2 2.0
        Status: -
        Reward: -
        Steps: 5 (agent 3, user 2, system 0, other 0)
        Tokens: -

        [1] user
          message: First step in traj 2

        [2] agent
          message: Second step in traj 2

        [3] user
          message: Third step in traj 2

        [4] agent
          message: Fourth step in traj 2

        [5] agent
          message: Fifth step in traj 2
    """)
    self.assertMultiLineEqual(out, expected)

  def test_tool_calls_observations_and_tokens(self) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_TOOL_CALLING_TRAJECTORY)]
    )
    exit_code, out = testing.execute_command(cmd, self.mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn("Status: SUCCEEDED", out)
    self.assertIn("Reward: 3.5", out)
    self.assertIn("Tokens: 150 (100+50)", out)
    self.assertIn("gemini-2.5-pro  tokens 150 (100+50)", out)
    self.assertIn("reasoning: Reasoning trace", out)
    self.assertIn('tool call[call_1]: search({"query": "tunix"})', out)
    self.assertIn("observation[call_1]: search result", out)
    self.assertIn("subagent: sub_traj_ref_1", out)
    self.assertIn("Tool sequence: search", out)
    # A rollout reports only completion tokens, so no prompt count is shown.
    rollout_store = testing.create_store(trajectories=[_ROLLOUT_TRAJECTORY])
    rollout_cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_ROLLOUT_TRAJECTORY)]
    )
    _, rollout_out = testing.execute_command(rollout_cmd, rollout_store)
    self.assertIn("Tokens: 8 completion", rollout_out)
    self.assertIn("[1] agent  tokens 3 completion", rollout_out)
    self.assertIn("[3] agent  tokens 5 completion", rollout_out)

  def test_tool_call_arguments_rendered_with_sorted_keys(self) -> None:
    step = trajectory_testing.STEP_1_1.model_copy(
        update={
            "tool_calls": [
                trajectory_lib.ToolCall(
                    tool_call_id="call_1",
                    function_name="search",
                    # Insertion order is deliberately unsorted.
                    arguments={"query": "tunix", "limit": 3, "cursor": "abc"},
                )
            ]
        }
    )
    trajectory = trajectory_testing.TRAJECTORY_1.model_copy(
        update={"steps": [step]}
    )
    mem_store = testing.create_store(trajectories=[trajectory])
    cmd = show.ShowCommand(trajectory_id=[_trajectory_id(trajectory)])
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn(
        'tool call[call_1]: search({"cursor": "abc", "limit": 3, "query": "tunix"})',
        out,
    )

  def test_observations_are_labeled_with_their_source_call_id(self) -> None:
    step = trajectory_testing.STEP_1_1.model_copy(
        update={
            "tool_calls": [
                trajectory_lib.ToolCall(
                    tool_call_id="call_a",
                    function_name="read",
                    arguments={"path": "a.txt"},
                ),
                trajectory_lib.ToolCall(
                    tool_call_id="call_b",
                    function_name="read",
                    arguments={"path": "b.txt"},
                ),
            ],
            "observation": trajectory_lib.Observation(
                results=[
                    # Results arrive in the opposite order to the calls.
                    trajectory_lib.ObservationResult(
                        source_call_id="call_b", content="contents of b"
                    ),
                    trajectory_lib.ObservationResult(
                        source_call_id="call_a", content="contents of a"
                    ),
                    trajectory_lib.ObservationResult(content="unattributed"),
                ]
            ),
        }
    )
    trajectory = trajectory_testing.TRAJECTORY_1.model_copy(
        update={"steps": [step]}
    )
    mem_store = testing.create_store(trajectories=[trajectory])
    cmd = show.ShowCommand(trajectory_id=[_trajectory_id(trajectory)])
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    expected_lines = textwrap.dedent("""\
        [1] agent
          message: Hello world
          tool call[call_a]: read({"path": "a.txt"})
          tool call[call_b]: read({"path": "b.txt"})
          observation[call_b]: contents of b
          observation[call_a]: contents of a
          observation: unattributed
    """)
    self.assertIn(expected_lines, out)

  def test_path_only_subagent_ref_renders_path(self) -> None:
    step = trajectory_testing.STEP_1_1.model_copy(
        update={
            "observation": trajectory_lib.Observation(
                results=[
                    trajectory_lib.ObservationResult(
                        content="delegated",
                        subagent_trajectory_ref=[
                            trajectory_lib.SubagentTrajectoryRef(
                                trajectory_path="gs://bucket/sub.json"
                            )
                        ],
                    )
                ]
            )
        }
    )
    trajectory = trajectory_testing.TRAJECTORY_1.model_copy(
        update={"steps": [step]}
    )
    mem_store = testing.create_store(trajectories=[trajectory])
    cmd = show.ShowCommand(trajectory_id=[_trajectory_id(trajectory)])
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn("subagent (external): gs://bucket/sub.json", out)
    self.assertNotIn("None", out)

  def test_status_and_reward_from_tunix_schema(self) -> None:
    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_SUCCEEDED_TRAJECTORY)]
    )
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertRegex(out, rf"Status: \S*{_SUCCEEDED_TRAJECTORY.status}")
    self.assertIn(f"Reward: {_SUCCEEDED_TRAJECTORY.total_reward}", out)

  def test_any_status_is_shown_upper_cased(self) -> None:
    trajectory = _SUCCEEDED_TRAJECTORY.model_copy(
        update={"status": "not_a_status"}
    )
    mem_store = testing.create_store(trajectories=[trajectory])
    cmd = show.ShowCommand(trajectory_id=[_trajectory_id(trajectory)])
    exit_code, out = testing.execute_command(cmd, mem_store)
    self.assertEqual(exit_code, 0)
    self.assertIn("Status: NOT_A_STATUS", out)

  def test_schema_diagnostics_lines_end_the_header(self) -> None:
    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_SUCCEEDED_TRAJECTORY)]
    )
    exit_code, out = testing.execute_command(
        cmd, mem_store, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    header = out.split("\n\n", maxsplit=1)[0].splitlines()
    # `TunixDiagnostics.format_show_header` picks its own lines (not
    # `masked_out`).
    self.assertEqual(
        header[-7:],
        [
            "Tokens: 150 (100+50)",
            "prompt_id: p_1",
            "group_index: 2",
            "valid: True",
            "logp_mean: -0.35",
            "logp_min: -0.5",
            "logp_finite: 2/2",
        ],
    )

  def test_schema_diagnostics_skip_trajectories_of_other_schemas(
      self,
  ) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_NO_OUTCOME_TRAJECTORY)]
    )
    _, with_diagnostics = testing.execute_command(
        cmd, self.mem_store, diagnostics=_TUNIX_DIAGNOSTICS
    )
    _, without_diagnostics = testing.execute_command(cmd, self.mem_store)
    self.assertMultiLineEqual(with_diagnostics, without_diagnostics)

  def test_json_output_carries_schema_stats(self) -> None:
    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_SUCCEEDED_TRAJECTORY)]
    )
    exit_code, out = testing.execute_command(
        cmd, mem_store, output_json=True, diagnostics=_TUNIX_DIAGNOSTICS
    )
    self.assertEqual(exit_code, 0)
    self.assertEqual(
        json.loads(out)["stats"]["schema_stats"],
        {"tunix": _TUNIX_DIAGNOSTICS[0].extract(_SUCCEEDED_TRAJECTORY)},
    )

  def test_hidden_schema_columns_are_only_in_json(self) -> None:
    class HidingDiagnostics(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_lib.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"masked_out": "boolean", "prompt_id": "string"}
      HIDDEN_COLUMNS = frozenset({"prompt_id"})

    mem_store = testing.create_store(trajectories=[_SUCCEEDED_TRAJECTORY])
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_SUCCEEDED_TRAJECTORY)]
    )
    diagnostics = (HidingDiagnostics(),)
    _, out = testing.execute_command(cmd, mem_store, diagnostics=diagnostics)
    _, json_out = testing.execute_command(
        cmd, mem_store, output_json=True, diagnostics=diagnostics
    )
    header = out.split("\n\n", maxsplit=1)[0].splitlines()
    self.assertEqual(header[-1], "masked_out: False")
    self.assertNotIn("prompt_id", out)
    self.assertEqual(
        json.loads(json_out)["stats"]["schema_stats"],
        {
            "tunix": {
                "masked_out": False,
                "prompt_id": _SUCCEEDED_TRAJECTORY.prompt_id,
            }
        },
    )

  def test_max_chars_truncates_content(self) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_NO_OUTCOME_TRAJECTORY)], max_chars=8
    )
    _, out = testing.execute_command(cmd, self.mem_store)
    self.assertIn(
        f"message: {_NO_OUTCOME_TRAJECTORY.steps[0].message[:7]}…", out
    )

  def test_json_output(self) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_TOOL_CALLING_TRAJECTORY)]
    )
    exit_code, out = testing.execute_command(
        cmd, self.mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertEqual(
        data["trajectory"]["trajectory_id"],
        _TOOL_CALLING_TRAJECTORY.trajectory_id,
    )
    self.assertLen(
        data["trajectory"]["steps"], len(_TOOL_CALLING_TRAJECTORY.steps)
    )
    self.assertEqual(data["stats"]["tool_call_names"], ["search"])
    self.assertEqual(data["stats"]["tokens"]["total"], 150)

  def test_multiple_trajectories_human_output_separated_by_delimiter(
      self,
  ) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[
            _trajectory_id(_NO_OUTCOME_TRAJECTORY),
            _trajectory_id(_TOOL_CALLING_TRAJECTORY),
        ]
    )
    exit_code, out = testing.execute_command(cmd, self.mem_store)
    self.assertEqual(exit_code, 0)
    _, out_1 = testing.execute_command(
        show.ShowCommand(
            trajectory_id=[_trajectory_id(_NO_OUTCOME_TRAJECTORY)]
        ),
        self.mem_store,
    )
    _, out_2 = testing.execute_command(
        show.ShowCommand(
            trajectory_id=[_trajectory_id(_TOOL_CALLING_TRAJECTORY)]
        ),
        self.mem_store,
    )
    self.assertMultiLineEqual(out, f"{out_1}\n{'=' * 80}\n\n{out_2}")

  def test_multiple_trajectories_json_output_emits_list(self) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[
            _trajectory_id(_NO_OUTCOME_TRAJECTORY),
            _trajectory_id(_TOOL_CALLING_TRAJECTORY),
        ]
    )
    exit_code, out = testing.execute_command(
        cmd, self.mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertIsInstance(data, list)
    self.assertLen(data, 2)
    self.assertEqual(
        data[0]["trajectory"]["trajectory_id"],
        _NO_OUTCOME_TRAJECTORY.trajectory_id,
    )
    self.assertEqual(
        data[1]["trajectory"]["trajectory_id"],
        _TOOL_CALLING_TRAJECTORY.trajectory_id,
    )

  def test_comma_separated_trajectory_ids_normalized_and_executed(self) -> None:
    id_1 = _trajectory_id(_NO_OUTCOME_TRAJECTORY)
    id_2 = _trajectory_id(_TOOL_CALLING_TRAJECTORY)
    cmd = show.ShowCommand(trajectory_id=[f"{id_1},{id_2}"])
    self.assertEqual(cmd.trajectory_id, [id_1, id_2])
    exit_code, out = testing.execute_command(
        cmd, self.mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertLen(data, 2)
    self.assertEqual(data[0]["trajectory"]["trajectory_id"], id_1)
    self.assertEqual(data[1]["trajectory"]["trajectory_id"], id_2)

  def test_multiple_trajectories_missing_id_fails_batch_with_nothing_printed(
      self,
  ) -> None:
    cmd = show.ShowCommand(
        trajectory_id=[
            _trajectory_id(_NO_OUTCOME_TRAJECTORY),
            "missing_traj",
        ]
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      exit_code, out = testing.execute_command(cmd, self.mem_store)
    self.assertEqual(exit_code, 1)
    self.assertEmpty(out)
    self.assertIn("trajectory not found: missing_traj", stderr.getvalue())

  def test_empty_trajectory_id_list_exits_2(self) -> None:
    for raw_ids in ([], ["", ","]):
      with self.subTest(raw_ids=raw_ids):
        cmd = show.ShowCommand(trajectory_id=raw_ids)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
          exit_code, out = testing.execute_command(cmd, self.mem_store)
        self.assertEqual(exit_code, 2)
        self.assertEmpty(out)
        self.assertIn(
            "trajectory-explore: error: --trajectory_id requires at least"
            " one ID",
            stderr.getvalue(),
        )


class TruncateToLineTest(absltest.TestCase):

  def test_collapses_whitespace(self) -> None:
    self.assertEqual(show._truncate_to_line("a\n  b\t c", 10), "a b c")

  def test_cuts_with_ellipsis(self) -> None:
    self.assertEqual(show._truncate_to_line("abcdef", 4), "abc…")
    self.assertEqual(show._truncate_to_line("abcd", 4), "abcd")

  def test_zero_keeps_everything(self) -> None:
    self.assertEqual(show._truncate_to_line("a" * 500, 0), "a" * 500)

  def test_negative_keeps_everything(self) -> None:
    # A negative limit must not fall through to Python's negative slicing.
    self.assertEqual(show._truncate_to_line("abcdef", -1), "abcdef")
    self.assertEqual(show._truncate_to_line("a" * 500, -3), "a" * 500)


if __name__ == "__main__":
  absltest.main()
