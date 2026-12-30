# Copyright 2025 Google LLC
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
"""Unit tests for JAX-free Token-mode trajectory rehydration."""

from absl.testing import absltest
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.trajectory import rehydration
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


class RehydrationTest(absltest.TestCase):

  def test_rehydrate_validation_errors(self):
    overlong_traj = agent_types.Trajectory(
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([10, 11], dtype=np.int32),
                assistant_routed_experts=np.zeros((3, 1, 1), dtype=np.int16),
            )
        ]
    )
    with self.assertRaisesRegex(ValueError, "exceeds token length"):
      rehydration.finalize_terminal_step_routing(overlong_traj)

    bad_prompt_routed = agent_types.Trajectory(
        prompt_tokens=np.array([], dtype=np.int32),
        prompt_length=None,
        prompt_routed_experts=np.zeros((2, 1, 1), dtype=np.int16),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([10], dtype=np.int32),
                assistant_masks=np.array([1], dtype=np.int32),
                assistant_routed_experts=np.zeros((1, 1, 1), dtype=np.int16),
            )
        ],
    )
    with self.assertRaisesRegex(ValueError, "prompt_routed_experts length"):
      rehydration.trajectory_to_token_dict(bad_prompt_routed)

    mixed_dtype = agent_types.Trajectory(
        prompt_tokens=np.array([1, 2], dtype=np.int32),
        prompt_length=2,
        prompt_routed_experts=np.zeros((2, 1, 1), dtype=np.uint8),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([10], dtype=np.int32),
                assistant_masks=np.array([1], dtype=np.int32),
                assistant_routed_experts=np.zeros((1, 1, 1), dtype=np.int16),
            )
        ],
    )
    with self.assertRaises(TypeError):
      rehydration.trajectory_to_token_dict(mixed_dtype)

    untracked = agent_types.Trajectory(
        steps=[agent_types.Step(model_response="hi", assistant_tokens=None)]
    )
    with self.assertRaisesRegex(ValueError, "untracked"):
      rehydration.trajectory_to_token_dict(untracked)

  def test_empty_segment_still_validates_masks_logprobs_and_routing(self):
    bad_empty_masks = agent_types.Trajectory(
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([], dtype=np.int32),
                assistant_masks=np.array([1], dtype=np.int32),
            )
        ]
    )
    with self.assertRaisesRegex(ValueError, "assistant_masks length"):
      rehydration.trajectory_to_token_dict(bad_empty_masks)

    bad_empty_logprobs = agent_types.Trajectory(
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([], dtype=np.int32),
                assistant_masks=np.array([], dtype=np.int32),
                logprobs=np.array([-0.1], dtype=np.float32),
            )
        ]
    )
    with self.assertRaisesRegex(ValueError, "logprobs length"):
      rehydration.trajectory_to_token_dict(bad_empty_logprobs)

    # Empty env segment with env_routed_experts=None is valid on a routed
    # trajectory (matches converter._split_prefill_routed_experts and
    # finalize_terminal_step_routing).
    valid_empty_env_routed = agent_types.Trajectory(
        prompt_tokens=np.array([1, 2], dtype=np.int32),
        prompt_length=2,
        prompt_routed_experts=np.full((2, 1, 1), 3, dtype=np.int16),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([10], dtype=np.int32),
                assistant_masks=np.array([1], dtype=np.int32),
                assistant_routed_experts=np.full((1, 1, 1), 4, dtype=np.int16),
                env_tokens=np.array([], dtype=np.int32),
                env_masks=np.array([], dtype=np.int32),
                env_routed_experts=None,
            )
        ],
    )
    valid_dict = rehydration.trajectory_to_token_dict(valid_empty_env_routed)
    self.assertEqual(valid_dict["routed_experts"].shape, (3, 1, 1))

    # Non-empty routing on an empty env segment must still raise.
    bad_empty_env_routed = agent_types.Trajectory(
        prompt_tokens=np.array([1, 2], dtype=np.int32),
        prompt_length=2,
        prompt_routed_experts=np.full((2, 1, 1), 3, dtype=np.int16),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([10], dtype=np.int32),
                assistant_masks=np.array([1], dtype=np.int32),
                assistant_routed_experts=np.full((1, 1, 1), 4, dtype=np.int16),
                env_tokens=np.array([], dtype=np.int32),
                env_masks=np.array([], dtype=np.int32),
                env_routed_experts=np.full((1, 1, 1), 5, dtype=np.int16),
            )
        ],
    )
    with self.assertRaisesRegex(ValueError, "env_routed_experts length"):
      rehydration.trajectory_to_token_dict(bad_empty_env_routed)

  def test_rehydrate_token_dict_routed_experts_and_overlong_filter(self):
    tunix_traj = agent_types.Trajectory(
        task={"prompts": ["p"]},
        prompt_tokens=np.array([1, 2], dtype=np.int32),
        prompt_length=2,
        prompt_routed_experts=np.full((2, 1, 2), 3, dtype=np.int16),
        steps=[
            agent_types.Step(
                model_response="a0",
                observation="o0",
                reward=1.0,
                assistant_tokens=np.array([10, 11, 90], dtype=np.int32),
                assistant_masks=np.array([1, 1, 0], dtype=np.int32),
                logprobs=np.array([-0.1, -0.2, 0.0], dtype=np.float32),
                assistant_routed_experts=np.full((1, 1, 2), 4, dtype=np.int16),
                env_tokens=np.array([20, 21], dtype=np.int32),
                env_masks=np.array([0, 0], dtype=np.int32),
                info={"policy_version": 5},
            ),
        ],
        reward=1.0,
        status=agent_types.TrajectoryStatus.MAX_STEPS_REACHED,
        masked_out=None,
    )
    rehydration.finalize_terminal_step_routing(tunix_traj)
    asst_routed = tunix_traj.steps[0].assistant_routed_experts
    env_routed = tunix_traj.steps[0].env_routed_experts
    assert asst_routed is not None
    assert env_routed is not None
    self.assertEqual(asst_routed.shape, (3, 1, 2))
    self.assertTrue(np.all(asst_routed[1:] == agent_types.UNSET_ROUTED_EXPERT))
    self.assertEqual(env_routed.shape, (2, 1, 2))
    token_dict = rehydration.trajectory_to_token_dict(
        tunix_traj, overlong_filter=True, group_id="g0"
    )
    self.assertEqual(token_dict["assistant_turn_lengths"], [2])
    np.testing.assert_array_equal(
        token_dict["conversation_masks"], np.zeros(5, dtype=np.int32)
    )
    self.assertEqual(token_dict["routed_experts"].shape, (7, 1, 2))
    self.assertEqual(token_dict["policy_versions"], [5])
    self.assertEqual(token_dict["group_id"], "g0")

  def test_trajectory_to_token_dict_rejects_missing_masks(self):
    bad_traj = agent_types.Trajectory(
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([10, 11], dtype=np.int32),
                assistant_masks=None,
            )
        ]
    )
    with self.assertRaisesRegex(ValueError, "missing assistant_masks"):
      rehydration.trajectory_to_token_dict(bad_traj)

  def test_rehydrate_token_dict_end_to_end_and_rejects_truncated(self):
    complete_steps = [
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="solve 1+1",
            env_tokens=[1, 2],
        ),
        trajectory_types.TunixAgentStep(
            step_id=1,
            source=trajectory_lib.Source.AGENT,
            message="2",
            assistant_tokens=[10, 11],
            assistant_masks=[1, 1],
            logprobs=[-0.1, -0.2],
            policy_version=7,
        ),
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="correct",
            reward=1.0,
            env_tokens=[20],
            env_masks=[0],
        ),
    ]
    stored = trajectory_types.TunixTrajectory(
        trajectory_id="stored_ok",
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="SUCCEEDED",
        total_reward=1.5,
        final_reward=0.5,
        final_metrics=trajectory_lib.FinalMetrics(total_steps=1),
        steps=complete_steps,
    )
    token_dict = rehydration.rehydrate_token_dict(stored, group_id="g1")
    self.assertEqual(
        token_dict["conversation_text"],
        [
            {"role": "user", "content": "solve 1+1"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "correct"},
        ],
    )
    np.testing.assert_array_equal(token_dict["prompt_tokens"], [1, 2])
    np.testing.assert_array_equal(
        token_dict["conversation_tokens"], [10, 11, 20]
    )
    np.testing.assert_array_equal(token_dict["conversation_masks"], [1, 1, 0])
    self.assertEqual(token_dict["trajectory_reward"], 1.5)
    self.assertEqual(token_dict["policy_versions"], [7])
    self.assertEqual(token_dict["group_id"], "g1")

    incomplete = trajectory_types.TunixTrajectory(
        trajectory_id="stored_inc",
        agent=trajectory_lib.Agent(name="a", version="1"),
        steps=complete_steps,
    )
    object.__setattr__(incomplete, "_is_incomplete", True)
    with self.assertRaisesRegex(ValueError, "incomplete"):
      rehydration.rehydrate_token_dict(incomplete)

    missing_turn = trajectory_types.TunixTrajectory(
        trajectory_id="stored_missing_turn",
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="SUCCEEDED",
        total_reward=1.5,
        final_metrics=trajectory_lib.FinalMetrics(total_steps=2),
        steps=complete_steps,
    )
    with self.assertRaisesRegex(ValueError, "truncated"):
      rehydration.rehydrate_token_dict(missing_turn)

    unpaired_agent = trajectory_types.TunixTrajectory(
        trajectory_id="stored_unpaired",
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="SUCCEEDED",
        total_reward=1.5,
        final_metrics=trajectory_lib.FinalMetrics(total_steps=1),
        steps=complete_steps[:2],
    )
    with self.assertRaisesRegex(ValueError, "unpaired AGENT"):
      rehydration.rehydrate_token_dict(unpaired_agent)


if __name__ == "__main__":
  absltest.main()
