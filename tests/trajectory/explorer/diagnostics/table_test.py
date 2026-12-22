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

"""Unit tests for the per-trajectory table."""

from collections.abc import Mapping

from absl.testing import absltest
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import stats
from tunix.trajectory.explorer.diagnostics import table


class RenderTrajectoryTableTest(absltest.TestCase):

  def test_renders_one_row_per_trajectory(self) -> None:
    run_stats = stats.RunStats.from_trajectories(
        [trajectory_testing.TRAJECTORY_1, trajectory_testing.TRAJECTORY_2]
    )

    lines = table.render_trajectory_table(run_stats, ()).splitlines()

    self.assertRegex(lines[0], r"^trajectory\s+status\s+steps\s")
    # Neither trajectory reports a status, which prints as `-`.
    self.assertEqual(
        [line.split()[:2] for line in lines[1:]],
        [["traj_1001", "-"], ["traj_1002", "-"]],
    )

  def test_rows_select_the_trajectories_to_render(self) -> None:
    run_stats = stats.RunStats.from_trajectories(
        [trajectory_testing.TRAJECTORY_1, trajectory_testing.TRAJECTORY_2]
    )

    out = table.render_trajectory_table(
        run_stats, (), rows=run_stats.df["trajectory_id"] == "traj_1002"
    )

    rendered_ids = [line.split()[0] for line in out.splitlines()[1:]]
    self.assertEqual(rendered_ids, ["traj_1002"])

  def test_rows_that_select_no_trajectory_raise(self) -> None:
    run_stats = stats.RunStats.from_trajectories(
        [trajectory_testing.TRAJECTORY_1]
    )

    with self.assertRaisesRegex(ValueError, "no trajectory to render"):
      table.render_trajectory_table(
          run_stats, (), rows=run_stats.df["trajectory_id"] == "traj_1002"
      )

  def test_a_run_without_trajectories_raises(self) -> None:
    run_stats = stats.RunStats.from_trajectories([])

    with self.assertRaisesRegex(ValueError, "no trajectory to render"):
      table.render_trajectory_table(run_stats, ())

  def test_rewards_print_to_3_significant_digits(self) -> None:
    run_stats = stats.RunStats.from_trajectories([
        trajectory_testing.TRAJECTORY_1.model_copy(
            update={"total_reward": 1 / 3}
        )
    ])

    lines = table.render_trajectory_table(run_stats, ()).splitlines()

    # `reward` is the last column.
    self.assertEqual(lines[1].split()[-1], "0.333")

  def test_schema_columns_must_not_reuse_a_table_header(self) -> None:
    # `reward` is a header of the table but not a core column of `RunStats.df`
    # (that is `total_reward`), which a schema column may not shadow either.
    class RewardDiagnostics(
        schema_diagnostics.SchemaDiagnostics[
            trajectory_types.TunixTrajectoryMetadata
        ]
    ):
      COLUMN_DTYPES = {"reward": "Float64"}

      def compute_columns(
          self, record: trajectory_types.TunixTrajectoryMetadata
      ) -> Mapping[str, schema_diagnostics.JsonScalar]:
        return {"reward": record.total_reward}

    diagnostics = (RewardDiagnostics(),)
    run_stats = stats.RunStats.from_trajectories(
        [trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY],
        diagnostics=diagnostics,
    )

    with self.assertRaisesRegex(ValueError, "'reward' is already in the table"):
      table.render_trajectory_table(run_stats, diagnostics)


if __name__ == "__main__":
  absltest.main()
