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

"""Unit tests for FindCommand execution."""

import contextlib
import io
import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing
from tunix.trajectory.explorer.commands import find
from tunix.trajectory.explorer.commands import loading
from tunix.trajectory.explorer.commands import testing
from tunix.trajectory.explorer.diagnostics import conditions
from tunix.trajectory.explorer.diagnostics import stats
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

_TUNIX_DIAGNOSTICS = (tunix_diagnostics.TunixDiagnostics(),)
_ALL_IDS = ["t1", "t2", "t3", "t4"]


def _rollout(
    trajectory_id: str, **update: Any
) -> trajectory_types.TunixTrajectory:
  """Returns the paired Tunix fixture with another ID and `update` applied."""
  return trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.model_copy(
      update={"trajectory_id": trajectory_id, **update}
  )


# `t1` and `t2` answer prompt `p_1`, as samples 2 and 3; `t3` was masked out;
# `t4` is ungrouped and reports no status. `t4`'s logprobs differ from the
# others', so a row printed with the values of another row would show.
_TRAJECTORIES = (
    _rollout("t1", total_reward=1.0),
    _rollout("t2", total_reward=0.0, group_index=3),
    _rollout(
        "t3",
        prompt_id="p_2",
        status="ENV_TIMEOUT",
        total_reward=None,
        masked_out=True,
    ),
    _rollout(
        "t4",
        prompt_id="",
        status=None,
        total_reward=-1.0,
        steps=[
            trajectory_types_testing.TUNIX_ENV_STEP_0,
            trajectory_types_testing.TUNIX_AGENT_STEP_1.model_copy(
                update={"logprobs": np.array([-3.0, -1.0])}
            ),
            trajectory_types_testing.TUNIX_ENV_STEP_2,
        ],
    ),
)


class FindTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.reader = testing.TrackingReader(
        testing.create_store(trajectories=_TRAJECTORIES)
    )

  def _find(self, *where: str, output_json: bool = False) -> str:
    """Runs `find --where *where` against `self.reader`; returns stdout."""
    exit_code, out = testing.execute_command(
        find.FindCommand(where=list(where)),
        self.reader,
        output_json=output_json,
        diagnostics=_TUNIX_DIAGNOSTICS,
    )
    self.assertEqual(exit_code, 0)
    return out

  @parameterized.named_parameters(
      ("on_prompt", ["prompt_id=p_1"], ["t1", "t2"]),
      ("on_status_and_reward", ["status=succeeded", "total_reward<=0"], ["t2"]),
      (
          "on_prompt_and_steps",
          ["prompt_id=p_1", "steps_agent>=1"],
          ["t1", "t2"],
      ),
      ("on_group_index", ["group_index=3"], ["t2"]),
      ("on_group_index_skips_ungrouped", ["group_index=2"], ["t1", "t3"]),
      ("without_conditions", [], _ALL_IDS),
      # A null never matches: `t3` reports no reward, and `t4` no status.
      ("reward_not_equal", ["total_reward!=0"], ["t1", "t4"]),
      ("status_not_equal", ["status!=SUCCEEDED"], ["t3"]),
  )
  def test_loads_and_lists_only_the_matching_trajectories(
      self, where: list[str], ids: list[str]
  ) -> None:
    lines = self._find(*where).splitlines()

    self.assertEqual(lines[0].split()[:2], ["trajectory", "status"])
    self.assertEqual([line.split()[0] for line in lines[1:-1]], ids)
    self.assertEqual(lines[-1], f"Matched: {len(ids)} of 4 trajectories")
    # The conditions on metadata columns leave only these to load.
    self.assertEqual(self.reader.requested_ids, [ids])

  def test_a_condition_on_step_values_loads_every_trajectory(self) -> None:
    lines = self._find("logp_min<-1").splitlines()

    self.assertLen(lines, 3)
    # `t4`, with its own logp_mean and logp_min.
    self.assertRegex(lines[1], r"^\s*t4\s.*\s-2\s+-3$")
    self.assertEqual(lines[2], "Matched: 1 of 4 trajectories")
    self.assertEqual(self.reader.requested_ids, [_ALL_IDS])

  def test_nothing_is_loaded_when_no_metadata_matches(self) -> None:
    self.assertEqual(self._find("status=CANCELLED"), "No trajectories match.\n")
    self.assertEmpty(self.reader.requested_ids)

  @parameterized.named_parameters(
      ("after_the_metadata", ["prompt_id=p_1", "steps_agent>=5"], ["t1", "t2"]),
      ("on_step_values", ["nonfinite_logp>0"], _ALL_IDS),
  )
  def test_no_loaded_trajectory_matches(
      self, where: list[str], loaded: list[str]
  ) -> None:
    out = self._find(*where)
    json_out = self._find(*where, output_json=True)

    self.assertEqual(out, "No trajectories match.\n")
    self.assertEqual(
        json.loads(json_out),
        {"num_matched": 0, "num_total_trajectories": 4, "trajectories": []},
    )
    self.assertEqual(self.reader.requested_ids, [loaded, loaded])

  def test_json_lists_every_column_of_the_matching_trajectories(self) -> None:
    data = json.loads(self._find("prompt_id=p_1", output_json=True))

    self.assertEqual(
        list(data), ["num_matched", "num_total_trajectories", "trajectories"]
    )
    self.assertEqual(data["num_matched"], 2)
    self.assertEqual(data["num_total_trajectories"], 4)
    # Hidden columns, such as `prompt_id`, are in the records.
    self.assertEqual(
        [
            (t["trajectory_id"], t["total_reward"], t["tunix__prompt_id"])
            for t in data["trajectories"]
        ],
        [("t1", 1.0, "p_1"), ("t2", 0.0, "p_1")],
    )

  # NaN is also how pandas marks a missing value; inf is not.
  @parameterized.named_parameters(
      ("nan", float("nan")),
      ("inf", float("inf")),
  )
  def test_json_has_null_for_a_non_finite_reward(self, reward: float) -> None:
    self.reader = testing.TrackingReader(
        testing.create_store(trajectories=[_rollout("t1", total_reward=reward)])
    )

    data = testing.parse_standard_json(self._find(output_json=True))

    self.assertEqual(data["num_matched"], 1)
    self.assertIsNone(data["trajectories"][0]["total_reward"])

  @parameterized.parameters(
      ([],),
      (["prompt_id=p_1"],),
      (["tunix__prompt_id=p_2"],),
      (["trajectory_id=t3"],),
      (["status=SUCCEEDED", "total_reward<=0"],),
      (["logp_min<-1"],),
      (["prompt_id=p_1", "steps_agent>=5"],),
      (["total_reward!=0"],),
      (["masked_out=true"],),
      (["masked_out=false"],),
      (["group_index=2"],),
  )
  def test_the_metadata_filter_never_changes_the_result(
      self, where: list[str]
  ) -> None:
    # The records of the rows that meet the conditions among all the rows.
    run_stats = stats.RunStats.from_trajectories(
        _TRAJECTORIES, diagnostics=_TUNIX_DIAGNOSTICS
    )
    keep = conditions.matches(
        run_stats.df, conditions.parse_conditions(where, _TUNIX_DIAGNOSTICS)
    )

    data = json.loads(self._find(*where, output_json=True))

    self.assertEqual(data["trajectories"], run_stats.to_json_records(rows=keep))

  @parameterized.named_parameters(
      ("without_conditions", []),
      ("with_a_condition", ["prompt_id=p_1"]),
  )
  def test_empty_store(self, where: list[str]) -> None:
    self.reader = testing.TrackingReader(testing.create_store(prefill=False))

    self.assertEqual(self._find(*where), "No trajectories found.\n")
    self.assertEqual(
        json.loads(self._find(*where, output_json=True)),
        {"num_matched": 0, "num_total_trajectories": 0, "trajectories": []},
    )

  @parameterized.named_parameters(
      ("unknown_column", "reward<=0", "unknown column 'reward'"),
      ("ordering_on_a_string", "status<A", "< needs a numeric column"),
  )
  def test_an_invalid_condition_exits_2_before_any_read(
      self, condition: str, error: str
  ) -> None:
    reader = mock.create_autospec(
        trajectory_client.TrajectoryReader, instance=True
    )
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      exit_code, out = testing.execute_command(
          find.FindCommand(where=["prompt_id=p_1", condition]),
          reader,
          diagnostics=_TUNIX_DIAGNOSTICS,
      )

    self.assertEqual(exit_code, 2)
    self.assertEmpty(out)
    self.assertRegex(
        stderr.getvalue(), f"^trajectory-explore: error: .*{error}"
    )
    self.assertEmpty(reader.mock_calls)

  def test_a_schema_column_matches_nothing_in_a_run_of_another_schema(
      self,
  ) -> None:
    # The default fixtures are plain ATIF trajectories.
    self.reader = testing.TrackingReader(testing.create_store())

    self.assertEqual(self._find("prompt_id=p_1"), "No trajectories match.\n")
    self.assertEmpty(self.reader.requested_ids)

  def test_trajectories_are_loaded_in_chunks(self) -> None:
    with mock.patch.object(loading, "CHUNK_SIZE", 3):
      out = self._find()

    self.assertEqual(self.reader.requested_ids, [["t1", "t2", "t3"], ["t4"]])
    self.assertEndsWith(out, "\nMatched: 4 of 4 trajectories\n")


if __name__ == "__main__":
  absltest.main()
