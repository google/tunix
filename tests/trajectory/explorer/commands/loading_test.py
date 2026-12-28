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

"""Unit tests for the trajectory loader of the subcommands."""

from collections.abc import Sequence
import contextlib
import gc
import io
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types_testing
from tunix.trajectory.explorer.commands import loading
from tunix.trajectory.explorer.commands import testing

_ONE_STEP_TRAJECTORY = trajectory_testing.TRAJECTORY_1
_SUCCEEDED_TRAJECTORY = trajectory_types_testing.PAIRED_ATIF_TRAJECTORY
_GAP_TRAJECTORY = testing.drop_step(
    _SUCCEEDED_TRAJECTORY.model_copy(update={"trajectory_id": "t_gap"}), 2
)
_TAIL_DROPPED_TRAJECTORY = testing.drop_step(
    _SUCCEEDED_TRAJECTORY.model_copy(
        update={
            "trajectory_id": "t_tail",
            "final_metrics": trajectory_lib.FinalMetrics(total_steps=3),
        }
    ),
    3,
)


class LoadTrajectoriesTest(absltest.TestCase):

  def _load(
      self,
      reader: trajectory_client.TrajectoryReader,
      trajectory_ids: Sequence[str],
  ) -> tuple[list[trajectory_lib.Trajectory[Any]], str]:
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
      loaded = list(loading.load_trajectories(reader, trajectory_ids))
    return loaded, stderr.getvalue()

  def test_incomplete_trajectories_are_read_in_one_call_per_chunk(self) -> None:
    reader = testing.TrackingReader(
        testing.create_store(
            trajectories=[
                _ONE_STEP_TRAJECTORY,
                _GAP_TRAJECTORY,
                _TAIL_DROPPED_TRAJECTORY,
                _SUCCEEDED_TRAJECTORY,
            ]
        )
    )

    with mock.patch.object(loading, "CHUNK_SIZE", 2):
      loaded, stderr = self._load(
          reader, ["traj_1001", "t_gap", "t_tail", "t_atif"]
      )

    self.assertEqual(
        [(t.trajectory_id, len(t.steps), t.status) for t in loaded],
        [
            ("traj_1001", 1, None),
            ("t_gap", 1, None),
            ("t_tail", 2, None),
            ("t_atif", 3, "SUCCEEDED"),
        ],
    )
    self.assertEqual(
        reader.requested_ids,
        [["traj_1001", "t_gap"], ["t_tail", "t_atif"]],
    )
    self.assertEqual(
        stderr,
        "trajectory-explore: warning: 2 trajectories incomplete in the store,"
        " read only in part: t_gap, t_tail\n",
    )

  def test_a_warning_names_at_most_ten_trajectories(self) -> None:
    ids = [f"t{i}" for i in range(12)]
    reader = testing.create_store(
        trajectories=[
            testing.drop_step(
                _SUCCEEDED_TRAJECTORY.model_copy(update={"trajectory_id": i}), 2
            )
            for i in ids
        ]
    )

    _, stderr_of_ten = self._load(reader, ids[:10])
    _, stderr = self._load(reader, ids)

    self.assertEqual(
        stderr_of_ten,
        "trajectory-explore: warning: 10 trajectories incomplete in the store,"
        " read only in part: t0, t1, t2, t3, t4, t5, t6, t7, t8, t9\n",
    )
    self.assertEqual(
        stderr,
        "trajectory-explore: warning: 12 trajectories incomplete in the store,"
        " read only in part: t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, and 2"
        " more\n",
    )

  def test_a_chunk_is_freed_before_the_next_one_is_loaded(self) -> None:
    # The incomplete trajectory comes first: only its ID may outlive its chunk.
    reader = testing.create_store(
        trajectories=[_GAP_TRAJECTORY, _SUCCEEDED_TRAJECTORY]
    )
    read = reader.get_trajectories
    loaded: list[weakref.ref[Any]] = []
    num_alive_at_each_read: list[int] = []

    def read_and_count(
        trajectory_ids: Sequence[str], **kwargs: bool
    ) -> dict[str, trajectory_lib.Trajectory[Any]]:
      gc.collect()
      num_alive_at_each_read.append(sum(ref() is not None for ref in loaded))
      return read(trajectory_ids, **kwargs)

    stderr = io.StringIO()
    with (
        mock.patch.object(loading, "CHUNK_SIZE", 1),
        mock.patch.object(reader, "get_trajectories", read_and_count),
        contextlib.redirect_stderr(stderr),
    ):
      for trajectory in loading.load_trajectories(reader, ["t_gap", "t_atif"]):
        loaded.append(weakref.ref(trajectory))
        del trajectory

    self.assertEqual(num_alive_at_each_read, [0, 0])
    self.assertEqual(
        stderr.getvalue(),
        "trajectory-explore: warning: 1 trajectory incomplete in the store,"
        " read only in part: t_gap\n",
    )


if __name__ == "__main__":
  absltest.main()
