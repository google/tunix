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

from collections.abc import Sequence
import contextlib
import io
import json
import textwrap
from typing import Any, ClassVar
from unittest import mock

from absl.testing import absltest
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing
from tunix.trajectory.explorer.commands import show
from tunix.trajectory.explorer.commands import testing
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

_NO_OUTCOME_TRAJECTORY = trajectory_testing.TRAJECTORY_2
_TOOL_CALLING_TRAJECTORY = trajectory_types_testing.PAIRED_ATIF_TRAJECTORY
_SUCCEEDED_TRAJECTORY = trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY
_ROLLOUT_TRAJECTORY = trajectory_types_testing.TUNIX_ROLLOUT_TRAJECTORY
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

  def _show_step(self, max_chars: int = 200, **update: Any) -> str:
    """Returns what `show` prints for a trajectory of one step.

    Args:
      max_chars: The `--max_chars` value.
      **update: The fields to set on the step, an agent step that says "Hello
        world".
    """
    step = trajectory_testing.STEP_1_1.model_copy(update=update)
    trajectory = trajectory_testing.TRAJECTORY_1.model_copy(
        update={"steps": [step]}
    )
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(trajectory)], max_chars=max_chars
    )
    exit_code, out = testing.execute_command(
        cmd, testing.create_store(trajectories=[trajectory])
    )
    self.assertEqual(exit_code, 0)
    return out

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
    self.assertIn("\n  subagent: sub_traj_ref_1\n", out)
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

  def test_tool_call_arguments_keep_the_whitespace_of_their_values(
      self,
  ) -> None:
    out = self._show_step(
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_1",
                function_name="run",
                arguments={"code": "def f(x):\n    if x:\n        return 1"},
            )
        ]
    )
    self.assertIn(
        r'tool call[call_1]: run({"code": "def f(x):\n    if x:\n        return'
        r' 1"})',
        out,
    )

  def test_tool_call_arguments_show_non_ascii_text_as_it_is(self) -> None:
    out = self._show_step(
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_1",
                function_name="search",
                arguments={"query": "中文搜索 café"},
            )
        ]
    )
    self.assertIn('tool call[call_1]: search({"query": "中文搜索 café"})', out)

  def test_max_chars_cuts_tool_call_arguments(self) -> None:
    out = self._show_step(
        max_chars=12,
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_1",
                function_name="search",
                arguments={"query": "tunix"},
            )
        ],
    )
    self.assertIn('tool call[call_1]: search({"query": "…)', out)

  def test_texts_are_collapsed_onto_one_line_by_default(self) -> None:
    out = self._show_step(message="a\n  b\t c")
    self.assertIn("\n  message: a b c\n", out)

  def test_max_chars_zero_or_negative_shows_texts_in_full(self) -> None:
    for max_chars in (0, -1):
      with self.subTest(max_chars=max_chars):
        out = self._show_step(
            max_chars=max_chars,
            message="def f(x):\n    return 1\n",
            reasoning_content="One line  with two spaces\n\n",
            observation=trajectory_lib.Observation(
                results=[
                    trajectory_lib.ObservationResult(
                        content="a.py\n  b.py",
                        subagent_trajectory_ref=[
                            trajectory_lib.SubagentTrajectoryRef(
                                trajectory_id="sub_1"
                            )
                        ],
                    )
                ]
            ),
        )
        # A text of several lines starts below its label, and keeps its
        # layout; a text of one line stays on the line of its label, even
        # with trailing line breaks.
        self.assertEndsWith(
            out,
            textwrap.dedent("""\
                [1] agent
                  message:
                    def f(x):
                        return 1
                  reasoning: One line  with two spaces
                  observation:
                    a.py
                      b.py
                  subagent: sub_1
            """),
        )

  def test_texts_in_full_break_lines_at_carriage_returns(self) -> None:
    out = self._show_step(
        max_chars=0,
        message="ok\r\n",
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(content="10%\r50%\r\n100%\r\n")
            ]
        ),
    )
    self.assertEndsWith(
        out,
        textwrap.dedent("""\
            [1] agent
              message: ok
              observation:
                10%
                50%
                100%
        """),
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
    self.assertIn("\n  subagent (external): gs://bucket/sub.json\n", out)
    self.assertNotIn("None", out)

  def test_an_observation_that_repeats_the_message_is_shown_once(self) -> None:
    # As in an environment step of a Tunix rollout, which stores what the
    # environment returned as both its message and its observation.
    out = self._show_step(
        source=trajectory_lib.Source.SYSTEM,
        message="total 8 a.py b.py",
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(content="total 8 a.py b.py")
            ]
        ),
    )
    self.assertEndsWith(out, "\n[1] system\n  message: total 8 a.py b.py\n")

  def test_an_observation_that_adds_to_the_message_is_shown(self) -> None:
    cases = (
        (
            "different_text",
            trajectory_lib.Source.SYSTEM,
            [trajectory_lib.ObservationResult(content="other text")],
            "  observation: other text\n",
        ),
        (
            "source_call_id",
            trajectory_lib.Source.SYSTEM,
            [
                trajectory_lib.ObservationResult(
                    source_call_id="call_1", content="same text"
                )
            ],
            "  observation[call_1]: same text\n",
        ),
        (
            "subagent_ref",
            trajectory_lib.Source.SYSTEM,
            [
                trajectory_lib.ObservationResult(
                    content="same text",
                    subagent_trajectory_ref=[
                        trajectory_lib.SubagentTrajectoryRef(
                            trajectory_id="sub_1"
                        )
                    ],
                )
            ],
            "  observation: same text\n  subagent: sub_1\n",
        ),
        (
            "agent_step",
            trajectory_lib.Source.AGENT,
            [trajectory_lib.ObservationResult(content="same text")],
            "  observation: same text\n",
        ),
        (
            "multiple_results",
            trajectory_lib.Source.SYSTEM,
            [
                trajectory_lib.ObservationResult(content="same text"),
                trajectory_lib.ObservationResult(content="other text"),
            ],
            "  observation: same text\n  observation: other text\n",
        ),
    )
    for name, source, results, expected_observation in cases:
      with self.subTest(name=name):
        out = self._show_step(
            source=source,
            message="same text",
            observation=trajectory_lib.Observation(results=results),
        )
        self.assertEndsWith(
            out,
            f"\n[1] {source}\n  message: same text\n{expected_observation}",
        )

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
            trajectory_types.TunixTrajectoryMetadata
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

  def test_json_output_has_null_for_non_finite_floats(self) -> None:
    # A NaN total reward, a -inf logprob after a finite one, and an infinite
    # reward on the last step.
    first_step, agent_step, last_step = _SUCCEEDED_TRAJECTORY.steps
    trajectory = _SUCCEEDED_TRAJECTORY.model_copy(
        update={
            "total_reward": float("nan"),
            "steps": [
                first_step,
                agent_step.model_copy(
                    update={
                        "metrics": trajectory_lib.Metrics(
                            logprobs=[-0.1, float("-inf")]
                        )
                    }
                ),
                last_step.model_copy(update={"reward": float("inf")}),
            ],
        }
    )
    mem_store = testing.create_store(trajectories=[trajectory])
    cmd = show.ShowCommand(trajectory_id=[_trajectory_id(trajectory)])

    exit_code, out = testing.execute_command(cmd, mem_store, output_json=True)

    self.assertEqual(exit_code, 0)
    data = testing.parse_standard_json(out)
    steps = data["trajectory"]["steps"]
    self.assertIsNone(data["trajectory"]["total_reward"])
    self.assertEqual(steps[1]["metrics"]["logprobs"], [-0.1, None])
    self.assertIsNone(steps[2]["reward"])
    self.assertIsNone(data["stats"]["total_reward"])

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

  def test_whitespace_around_trajectory_ids_is_ignored(self) -> None:
    # As in the single shell argument `--trajectory_id "traj_1002, t_atif"`.
    cmd = show.ShowCommand(trajectory_id=["traj_1002, t_atif ", " "])
    self.assertEqual(cmd.trajectory_id, ["traj_1002", "t_atif"])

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

  def test_every_unknown_trajectory_is_named(self) -> None:
    cmd = show.ShowCommand(
        trajectory_id=["nope", _trajectory_id(_NO_OUTCOME_TRAJECTORY), "gone"]
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      exit_code, out = testing.execute_command(cmd, self.mem_store)
    self.assertEqual(exit_code, 1)
    self.assertEmpty(out)
    self.assertEqual(
        stderr.getvalue(),
        "trajectory-explore: error: trajectory not found: nope, gone\n",
    )

  def test_a_trajectory_with_a_step_gap_is_shown_up_to_the_gap(self) -> None:
    # The store holds steps 1 and 3 of the trajectory.
    mem_store = testing.create_store(
        trajectories=[testing.drop_step(_TOOL_CALLING_TRAJECTORY, 2)]
    )
    cmd = show.ShowCommand(
        trajectory_id=[_trajectory_id(_TOOL_CALLING_TRAJECTORY)]
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      exit_code, out = testing.execute_command(cmd, mem_store)

    self.assertEqual(exit_code, 0)
    # It is left with its first step, and without its status and reward.
    self.assertIn(
        "Status: -\nReward: -\nSteps: 1 (agent 0, user 1, system 0, other 0)\n",
        out,
    )
    self.assertIn("\n[1] user\n", out)
    self.assertNotIn("\n[3] user\n", out)
    self.assertEqual(
        stderr.getvalue(),
        "trajectory-explore: warning: 1 trajectory incomplete in the store,"
        " read only in part: t_atif\n",
    )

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


# 7 valid rollouts with rewards 1, 1, 0, 0, 1, 0 and 0, then a masked-out one.
_PROMPT_GROUP = trajectory_types_testing.TUNIX_PROMPT_GROUP
_PROMPT_GROUP_STATS = "valid reward mean 0.429, std 0.535, valid 7/8"


def _prompt_group(
    prompt: int, rewards: Sequence[float]
) -> list[trajectory_types.TunixTrajectory]:
  """Returns valid rollouts of prompt `p_<prompt>`, one per reward.

  As in `trajectory_types_testing.make_prompt_group`, rollout i has the ID
  `traj_p<prompt>_g<i>`.

  Args:
    prompt: The number of the prompt.
    rewards: The `total_reward` of each rollout, in order.
  """
  return [
      rollout.model_copy(
          update={
              "trajectory_id": f"traj_p{prompt}_g{i}",
              "prompt_id": f"p_{prompt}",
          }
      )
      for i, rollout in enumerate(
          trajectory_types_testing.make_prompt_group(rewards)
      )
  ]


class _EvalMetadata(trajectory_lib.TrajectoryMetadata):
  """A hypothetical evaluation schema."""

  EXTENSIONS_KEY: ClassVar[str] = "_acme_eval_extensions"


class _OneGroupDiagnostics(schema_diagnostics.SchemaDiagnostics[_EvalMetadata]):
  """Puts every trajectory, whatever its schema, in one group."""

  COLUMN_DTYPES = {}

  def group_key(
      self, metadata: trajectory_lib.TrajectoryMetadata
  ) -> str | None:
    del metadata  # Unused.
    return "all"


class ShowGroupTest(absltest.TestCase):
  """Tests `show --show_group` on a prompt group of 8 rollouts."""

  def setUp(self) -> None:
    super().setUp()
    self.reader = testing.TrackingReader(
        testing.create_store(trajectories=_PROMPT_GROUP)
    )

  def _show(
      self,
      *trajectory_ids: str,
      show_group: bool = True,
      output_json: bool = False,
      diagnostics: Sequence[
          schema_diagnostics.SchemaDiagnostics[Any]
      ] = _TUNIX_DIAGNOSTICS,
  ) -> str:
    """Returns the output of `show` on `trajectory_ids` from `self.reader`."""
    exit_code, out = testing.execute_command(
        show.ShowCommand(
            trajectory_id=list(trajectory_ids), show_group=show_group
        ),
        self.reader,
        output_json=output_json,
        diagnostics=diagnostics,
    )
    self.assertEqual(exit_code, 0)
    return out

  def test_the_group_line_ends_the_header(self) -> None:
    out = self._show("traj_p1_g0")

    header = out.split("\n\n", maxsplit=1)[0].splitlines()
    self.assertEqual(
        header[-2:],
        [
            "logp_finite: 2/2",
            (
                "advantage: 1.07 (grpo preview; prompt group"
                f" {_PROMPT_GROUP_STATS})"
            ),
        ],
    )
    # The run is listed once, then the rest of the group is loaded.
    self.assertEqual(self.reader.metadata_requests, [None])
    self.assertEqual(
        self.reader.requested_ids,
        [["traj_p1_g0"], [f"traj_p1_g{i}" for i in range(1, 8)]],
    )
    self.assertEqual(self.reader.metrics_requests, [["traj_p1_g0"]])

  def test_json_output_carries_the_group_summary(self) -> None:
    group = json.loads(self._show("traj_p1_g0", output_json=True))["group"]

    self.assertEqual(list(group), ["tunix"])
    self.assertEqual(group["tunix"]["advantage_source"], "grpo_preview")
    self.assertAlmostEqual(group["tunix"]["advantage"], 1.069, places=3)

  def test_without_the_flag_only_the_trajectory_is_read(self) -> None:
    out = self._show("traj_p1_g0", show_group=False)
    json_out = self._show("traj_p1_g0", show_group=False, output_json=True)

    self.assertNotIn("advantage:", out)
    self.assertNotIn("group", json.loads(json_out))
    self.assertEqual(self.reader.requested_ids, [["traj_p1_g0"]] * 2)
    self.assertEmpty(self.reader.metadata_requests)
    self.assertEmpty(self.reader.metrics_requests)

  def test_a_recorded_advantage_comes_from_the_store(self) -> None:
    self.reader = testing.TrackingReader(
        testing.create_store(
            trajectories=_PROMPT_GROUP,
            metrics={
                "traj_p1_g0": trajectory_lib.TrajectoryMetrics(
                    extra={"advantage": 0.5}
                )
            },
        )
    )

    out = self._show("traj_p1_g0")

    self.assertIn(
        "\nadvantage: 0.5 (recorded by trainer; prompt group"
        f" {_PROMPT_GROUP_STATS})\n",
        out,
    )

  def test_shown_rollouts_of_a_group_share_its_reads(self) -> None:
    out = self._show("traj_p1_g2", "traj_p1_g0")

    self.assertEqual(self.reader.metadata_requests, [None])
    self.assertEqual(
        self.reader.requested_ids,
        [
            ["traj_p1_g2", "traj_p1_g0"],
            ["traj_p1_g1", *(f"traj_p1_g{i}" for i in range(3, 8))],
        ],
    )
    first, second = out.split("=" * 80)
    self.assertIn("\nadvantage: -0.802 (grpo preview;", first)
    self.assertIn("\nadvantage: 1.07 (grpo preview;", second)

  def test_shown_trajectories_of_several_groups_get_their_own_summaries(
      self,
  ) -> None:
    ungrouped = _PROMPT_GROUP[0].model_copy(
        update={"trajectory_id": "ungrouped", "prompt_id": None}
    )
    # A third prompt, p_3, has rollouts in the run but none shown.
    self.reader = testing.TrackingReader(
        testing.create_store(
            trajectories=[
                *_PROMPT_GROUP,
                *_prompt_group(2, [1.0, 0.0]),
                ungrouped,
                *_prompt_group(3, [1.0, 0.0]),
            ]
        )
    )

    out = self._show("traj_p1_g0", "ungrouped", "traj_p2_g1")

    first, second, third = out.split("=" * 80)
    self.assertIn(
        "\nadvantage: 1.07 (grpo preview; prompt group"
        f" {_PROMPT_GROUP_STATS})\n",
        first,
    )
    self.assertNotIn("advantage:", second)
    self.assertIn(
        "\nadvantage: -0.707 (grpo preview; prompt group valid reward mean 0.5,"
        " std 0.707, valid 2/2)\n",
        third,
    )
    # The run is listed once, then the rest of both groups is loaded in one
    # call, without the rollouts of p_3, and the metrics of the shown rollouts
    # that are in a group.
    self.assertEqual(self.reader.metadata_requests, [None])
    self.assertEqual(
        self.reader.requested_ids,
        [
            ["traj_p1_g0", "ungrouped", "traj_p2_g1"],
            [*(f"traj_p1_g{i}" for i in range(1, 8)), "traj_p2_g0"],
        ],
    )
    self.assertEqual(
        self.reader.metrics_requests, [["traj_p1_g0"], ["traj_p2_g1"]]
    )

  def test_trajectories_in_no_group_read_nothing_more(self) -> None:
    ungrouped = _PROMPT_GROUP[0].model_copy(
        update={"trajectory_id": "ungrouped", "prompt_id": None}
    )

    # A rollout without a prompt, and a trajectory of another schema.
    for trajectory in (ungrouped, trajectory_testing.TRAJECTORY_2):
      with self.subTest(trajectory_id=trajectory.trajectory_id):
        self.reader = testing.TrackingReader(
            testing.create_store(trajectories=[trajectory])
        )

        out = self._show(_trajectory_id(trajectory))
        json_out = self._show(_trajectory_id(trajectory), output_json=True)

        self.assertNotIn("advantage:", out)
        self.assertEqual(json.loads(json_out)["group"], {})
        self.assertEmpty(self.reader.metadata_requests)
        self.assertEmpty(self.reader.metrics_requests)

  def test_only_the_diagnostics_that_define_the_group_summarize_it(
      self,
  ) -> None:
    ungrouped = _PROMPT_GROUP[0].model_copy(
        update={"trajectory_id": "ungrouped", "prompt_id": None}
    )
    self.reader = testing.TrackingReader(
        testing.create_store(trajectories=[*_PROMPT_GROUP, ungrouped])
    )

    # The first diagnostics puts every trajectory in one group, which the
    # Tunix diagnostics, grouping rollouts by prompt, don't summarize.
    json_out = self._show(
        "ungrouped",
        "traj_p1_g0",
        output_json=True,
        diagnostics=(_OneGroupDiagnostics(), *_TUNIX_DIAGNOSTICS),
    )

    self.assertEqual([p["group"] for p in json.loads(json_out)], [{}, {}])

  def test_a_group_member_with_a_step_gap_is_read_up_to_the_gap(self) -> None:
    # The store holds steps 0 and 2 of `traj_p1_g1`, which is not shown.
    self.reader = testing.TrackingReader(
        testing.create_store(
            trajectories=[
                _PROMPT_GROUP[0],
                testing.drop_step(_PROMPT_GROUP[1], 1),
                *_PROMPT_GROUP[2:],
            ]
        )
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      out = self._show("traj_p1_g0")

    # Without its agent step, the rollout is no longer valid.
    self.assertIn(", valid 6/8)\n", out)
    self.assertEqual(
        stderr.getvalue(),
        "trajectory-explore: warning: 1 trajectory incomplete in the store,"
        " read only in part: traj_p1_g1\n",
    )

  def test_one_warning_names_the_shown_and_the_other_incomplete_rollouts(
      self,
  ) -> None:
    # The store holds steps 0 and 2 of `traj_p1_g0`, which is shown, and of
    # `traj_p1_g1`, which is not.
    self.reader = testing.TrackingReader(
        testing.create_store(
            trajectories=[
                testing.drop_step(_PROMPT_GROUP[0], 1),
                testing.drop_step(_PROMPT_GROUP[1], 1),
                *_PROMPT_GROUP[2:],
            ]
        )
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      out = self._show("traj_p1_g0")

    # Without their agent steps, neither rollout is valid.
    self.assertIn(", valid 5/8)\n", out)
    self.assertEqual(
        stderr.getvalue(),
        "trajectory-explore: warning: 2 trajectories incomplete in the store,"
        " read only in part: traj_p1_g0, traj_p1_g1\n",
    )

  def test_a_group_member_that_left_the_store_is_left_out(self) -> None:
    # The listing still names `traj_p1_g8`, which can no longer be loaded.
    listing = self.reader.get_trajectories_metadata()
    listing["traj_p1_g8"] = listing["traj_p1_g7"].model_copy(
        update={"trajectory_id": "traj_p1_g8"}
    )
    stderr = io.StringIO()
    with (
        mock.patch.object(
            self.reader,
            "get_trajectories_metadata",
            autospec=True,
            return_value=listing,
        ),
        contextlib.redirect_stderr(stderr),
    ):
      out = self._show("traj_p1_g0")

    self.assertIn(f"prompt group {_PROMPT_GROUP_STATS})\n", out)
    self.assertEmpty(stderr.getvalue())

  def test_a_shown_trajectory_that_left_the_listing_gets_no_group_summary(
      self,
  ) -> None:
    # `traj_p1_g0` was loaded, then dropped out of the metadata listing.
    listing = self.reader.get_trajectories_metadata()
    del listing["traj_p1_g0"]
    stderr = io.StringIO()
    with (
        mock.patch.object(
            self.reader,
            "get_trajectories_metadata",
            autospec=True,
            return_value=listing,
        ),
        contextlib.redirect_stderr(stderr),
    ):
      out = self._show("traj_p1_g0")

    self.assertNotIn("advantage:", out)
    self.assertEmpty(stderr.getvalue())
    self.assertEqual(self.reader.requested_ids, [["traj_p1_g0"]])
    self.assertEmpty(self.reader.metrics_requests)

  def test_one_of_two_shown_trajectories_leaving_the_listing_keeps_the_other(
      self,
  ) -> None:
    listing = self.reader.get_trajectories_metadata()
    del listing["traj_p1_g0"]
    stderr = io.StringIO()
    with (
        mock.patch.object(
            self.reader,
            "get_trajectories_metadata",
            autospec=True,
            return_value=listing,
        ),
        contextlib.redirect_stderr(stderr),
    ):
      out = self._show("traj_p1_g0", "traj_p1_g1")

    first, second = out.split("=" * 80)
    self.assertNotIn("advantage:", first)
    self.assertIn(", valid 6/7)\n", second)
    self.assertEmpty(stderr.getvalue())
    self.assertEqual(self.reader.metrics_requests, [["traj_p1_g1"]])


class CutTest(absltest.TestCase):

  def test_keeps_whitespace(self) -> None:
    self.assertEqual(show._cut("a\n  b\t c", 10), "a\n  b\t c")

  def test_cuts_with_ellipsis(self) -> None:
    self.assertEqual(show._cut("abcdef", 4), "abc…")
    self.assertEqual(show._cut("abcd", 4), "abcd")

  def test_zero_keeps_everything(self) -> None:
    self.assertEqual(show._cut("a" * 500, 0), "a" * 500)

  def test_negative_keeps_everything(self) -> None:
    # A negative limit must not fall through to Python's negative slicing.
    self.assertEqual(show._cut("abcdef", -1), "abcdef")
    self.assertEqual(show._cut("a" * 500, -3), "a" * 500)


if __name__ == "__main__":
  absltest.main()
