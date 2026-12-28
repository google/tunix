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

"""SQL-free persistent-store integration tests for Tunix trajectory types."""

from collections.abc import Collection
from typing import Any

from absl.testing import absltest
import numpy as np
from tunix.trajectory import file_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing


class TunixFileStoreIntegrationTest(trajectory_testing.TrajectoryTestCase):
  """Verifies FileTrajectoryStore round-trips Tunix trajectory types."""

  def _open_store(
      self,
      root_dir: str,
      run_id: str,
      *,
      copy_step: bool = False,
      exclude_step_arrays: Collection[str] = (),
  ) -> file_store.FileTrajectoryStore[Any]:
    """Opens a FileTrajectoryStore and registers close cleanup."""
    instance: file_store.FileTrajectoryStore[Any] = (
        file_store.FileTrajectoryStore(
            root_dir=root_dir,
            run_id=run_id,
            copy_step=copy_step,
            exclude_step_arrays=exclude_step_arrays,
        )
    )
    self.addCleanup(instance.close)
    return instance

  def test_file_store_paired_tunix_trajectory_round_trips(self) -> None:
    root_dir = self.create_tempdir().full_path
    expected = trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY
    meta = expected.get_metadata()
    trajectory_id = "t_atif"
    writer = self._open_store(root_dir, "round_trip")

    for step in expected.steps:
      writer.add_step(step, meta)
    writer.flush()

    reader = self._open_store(root_dir, "round_trip")
    loaded = reader.get_trajectories([trajectory_id])[trajectory_id]

    self.assertIsInstance(loaded, trajectory_types.TunixTrajectory)
    self.assertTrajectoryEqual(loaded, expected)
    agent_step = loaded.steps[1]
    self.assertIsInstance(agent_step, trajectory_types.TunixAgentStep)
    expected_experts = (
        trajectory_types_testing.TUNIX_AGENT_STEP_1.prefill_routed_experts
    )
    self.assertIsNotNone(agent_step.prefill_routed_experts)
    self.assertIsNotNone(expected_experts)
    np.testing.assert_array_equal(
        np.asarray(agent_step.prefill_routed_experts),
        np.asarray(expected_experts),
    )

  def test_file_store_exclude_prefill_routed_experts_clears_companions(
      self,
  ) -> None:
    root_dir = self.create_tempdir().full_path
    meta = trajectory_types_testing.TUNIX_METADATA_1
    env_step = trajectory_types_testing.TUNIX_ENV_STEP_0
    agent_step = trajectory_types_testing.TUNIX_AGENT_STEP_1
    trajectory_id = "t_atif"
    writer = self._open_store(
        root_dir,
        "exclude_prefill",
        copy_step=True,
        exclude_step_arrays=["prefill_routed_experts"],
    )

    writer.add_step(env_step, meta)
    writer.add_step(agent_step, meta)
    writer.flush()

    reader = self._open_store(root_dir, "exclude_prefill")
    loaded = reader.get_trajectories([trajectory_id])[trajectory_id]

    loaded_agent = loaded.steps[1]
    self.assertIsInstance(loaded_agent, trajectory_types.TunixAgentStep)
    self.assertIsNone(loaded_agent.prefill_routed_experts)
    self.assertIsNone(loaded_agent.prefill_start)
    self.assertIsNone(loaded_agent.prefill_num_context)
    np.testing.assert_array_equal(
        np.asarray(loaded_agent.assistant_tokens),
        np.asarray(agent_step.assistant_tokens),
    )
    self.assertIsNotNone(agent_step.prefill_routed_experts)

  def test_file_store_corrupt_tunix_extensions_raises_or_truncates(
      self,
  ) -> None:
    root_dir = self.create_tempdir().full_path
    trajectory_id = "corrupt_tunix_traj"
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=trajectory_id,
        agent=trajectory_lib.Agent(name="test_agent", version="1.0"),
        status="SUCCEEDED",
        total_reward=1.0,
    )
    step1 = trajectory_testing.make_step(step_id=1, message="step 1")
    step2_corrupt = trajectory_lib.Step(
        step_id=2,
        source=trajectory_lib.Source.AGENT,
        message="step 2",
        extra={
            trajectory_types.TUNIX_EXTENSIONS_KEY: {
                "prefill_start": 0,
                "prefill_num_context": 1,
                "prefill_routed_experts": {
                    "shape": [1, 1, 1],
                    "dtype": "int16",
                    "data": "AA==",
                },
            }
        },
    )
    step3 = trajectory_testing.make_step(step_id=3, message="step 3")
    writer = self._open_store(root_dir, "corrupt_tunix")

    for step in (step1, step2_corrupt, step3):
      writer.add_step(step, meta)
    writer.flush()

    reader = self._open_store(root_dir, "corrupt_tunix")
    with self.assertRaisesRegex(ValueError, "Decoded Int3DArray byte length"):
      reader.get_trajectories([trajectory_id], strict=True)

    loaded = reader.get_trajectories([trajectory_id], strict=False)[
        trajectory_id
    ]
    self.assertIsInstance(loaded, trajectory_types.TunixTrajectory)
    self.assertEqual([s.step_id for s in loaded.steps], [0])
    self.assertEqual([s.message for s in loaded.steps], ["step 1"])
    self.assertTrue(loaded.is_incomplete)
    self.assertIsNone(loaded.status)
    self.assertIsNone(loaded.total_reward)


if __name__ == "__main__":
  absltest.main()
