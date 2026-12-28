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

"""Testing fixtures and helpers for Tunix RL trajectory types."""

from collections.abc import Collection, Sequence
import datetime
from typing import Final

import numpy as np
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types

TEST_TIMESTAMP: Final[datetime.datetime] = datetime.datetime(
    2026, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc
)


def to_atif_trajectory(
    tunix_trajectory: trajectory_types.TunixTrajectory,
) -> trajectory_lib.Trajectory:
  """Projects a TunixTrajectory to the base ATIF Trajectory a store returns."""
  return trajectory_lib.Trajectory(
      **tunix_trajectory.to_atif_metadata().model_dump(),
      steps=[step.to_atif_step() for step in tunix_trajectory.steps],
  )


TUNIX_ENV_STEP_0: Final[trajectory_types.TunixEnvStep] = (
    trajectory_types.TunixEnvStep(
        step_id=0,
        timestamp=TEST_TIMESTAMP,
        source=trajectory_lib.Source.USER,
        message="User prompt",
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(
                    source_call_id="call_env_0",
                    content="env observation content",
                    subagent_trajectory_ref=[
                        trajectory_lib.SubagentTrajectoryRef(
                            trajectory_id="sub_traj_ref_0",
                            session_id="sub_sess_ref_0",
                            extra={"ref_key": "ref_val"},
                        )
                    ],
                    extra={"obs_res_key": "obs_res_val"},
                )
            ]
        ),
        is_copied_context=False,
        llm_call_count=1,
        extra={"env_extra_key": "env_extra_val"},
        reward=1.0,
        done=False,
        env_tokens=np.array([1, 2]),
        env_masks=np.array([1, 1]),
    )
)

TUNIX_AGENT_STEP_1: Final[trajectory_types.TunixAgentStep] = (
    trajectory_types.TunixAgentStep(
        step_id=1,
        timestamp=TEST_TIMESTAMP,
        source=trajectory_lib.Source.AGENT,
        model_name="gemini-2.5-pro",
        reasoning_effort=0.8,
        message="Agent turn",
        reasoning_content="Reasoning trace",
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_1",
                function_name="search",
                arguments={"query": "tunix"},
                extra={"tc_key": "tc_val"},
            )
        ],
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(
                    source_call_id="call_1",
                    content="search result",
                    subagent_trajectory_ref=[
                        trajectory_lib.SubagentTrajectoryRef(
                            trajectory_id="sub_traj_ref_1",
                            session_id="sub_sess_ref_1",
                            extra={"ref_key": "ref_val"},
                        )
                    ],
                    extra={"obs_res_key": "obs_res_val"},
                )
            ]
        ),
        metrics=trajectory_lib.Metrics(
            prompt_tokens=100,
            completion_tokens=50,
            cached_tokens=20,
            cost_usd=0.01,
            prompt_token_ids=[1, 2],
            completion_token_ids=[3, 4],
            logprobs=[-0.1, -0.2],
            extra={"metric_key": "metric_val"},
        ),
        is_copied_context=False,
        llm_call_count=1,
        extra={"user_key": "val"},
        assistant_tokens=np.array([10, 20]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.5, -0.2]),
        policy_version=3,
        prefill_routed_experts=np.array([[[1, 2]], [[3, 4]], [[5, 6]]]),
        prefill_start=0,
        prefill_num_context=1,
    )
)

TUNIX_ENV_STEP_2: Final[trajectory_types.TunixEnvStep] = (
    TUNIX_ENV_STEP_0.model_copy(
        update={"step_id": 2, "reward": 1.0, "done": True}
    )
)

TUNIX_METADATA_1: Final[trajectory_types.TunixTrajectoryMetadata] = (
    trajectory_types.TunixTrajectoryMetadata(
        schema_version="ATIF-v1.7",
        session_id="sess_01",
        trajectory_id="t_atif",
        agent=trajectory_lib.Agent(
            name="agent_v1",
            version="1.0",
            model_name="gemini-2.5-pro",
            tool_definitions=[{"name": "search", "description": "search tool"}],
            extra={"agent_key": "agent_val"},
        ),
        notes="Metadata projection test",
        final_metrics=trajectory_lib.FinalMetrics(
            total_prompt_tokens=100,
            total_completion_tokens=50,
            total_cached_tokens=20,
            total_cost_usd=0.01,
            total_steps=2,
            extra={"final_key": "final_val"},
        ),
        continued_trajectory_ref="traj_prev_1000",
        extra={"user_meta": "val"},
        prompt_id="p_1",
        group_index=2,
        target_policy_versions=[2, 3],
        status="SUCCEEDED",
        total_reward=3.5,
        gamma=0.9,
        masked_out=False,
        hyperparams={"temperature": 0.7},
        env_time={"step_0": 0.05},
        reward_time={"step_1": 0.02},
    )
)

TUNIX_SUBAGENT_TRAJECTORY_1: Final[trajectory_types.TunixTrajectory] = (
    trajectory_types.TunixTrajectory(
        **TUNIX_METADATA_1.model_dump(exclude={"trajectory_id"}),
        trajectory_id="sub_traj_1",
        steps=[TUNIX_ENV_STEP_0, TUNIX_AGENT_STEP_1],
        subagent_trajectories=[],
    )
)

TUNIX_TRAJECTORY_1: Final[trajectory_types.TunixTrajectory] = (
    trajectory_types.TunixTrajectory(
        **TUNIX_METADATA_1.model_dump(),
        steps=[TUNIX_ENV_STEP_0, TUNIX_AGENT_STEP_1],
        subagent_trajectories=[TUNIX_SUBAGENT_TRAJECTORY_1],
    )
)

PAIRED_TUNIX_TRAJECTORY: Final[trajectory_types.TunixTrajectory] = (
    trajectory_types.TunixTrajectory(
        **TUNIX_METADATA_1.model_dump(exclude={"status"}),
        status="SUCCEEDED",
        steps=[TUNIX_ENV_STEP_0, TUNIX_AGENT_STEP_1, TUNIX_ENV_STEP_2],
    )
)


PAIRED_ATIF_TRAJECTORY: Final[trajectory_lib.Trajectory] = to_atif_trajectory(
    PAIRED_TUNIX_TRAJECTORY
)

# A Tunix rollout with the token fields that the trajectory collector records:
# step 0 carries the prompt token IDs, each agent step's metrics report only
# completion tokens (no prompt tokens), and the terminal environment step
# records no tokens.
TUNIX_ROLLOUT_TRAJECTORY: Final[trajectory_types.TunixTrajectory] = (
    trajectory_types.TunixTrajectory(
        trajectory_id="t_rollout",
        agent=trajectory_lib.Agent(name="agent_v1", version="1.0"),
        steps=[
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message="Task prompt",
                env_tokens=np.array([1, 2, 3, 4]),
            ),
            trajectory_types.TunixAgentStep(
                step_id=1,
                source=trajectory_lib.Source.AGENT,
                message="Agent turn 0",
                metrics=trajectory_lib.Metrics(completion_tokens=3),
                assistant_tokens=np.array([10, 11, 12]),
            ),
            trajectory_types.TunixEnvStep(
                step_id=2,
                source=trajectory_lib.Source.SYSTEM,
                message="Observation 0",
                env_tokens=np.array([20, 21]),
            ),
            trajectory_types.TunixAgentStep(
                step_id=3,
                source=trajectory_lib.Source.AGENT,
                message="Agent turn 1",
                metrics=trajectory_lib.Metrics(completion_tokens=5),
                assistant_tokens=np.array([30, 31, 32, 33, 34]),
            ),
            trajectory_types.TunixEnvStep(
                step_id=4,
                source=trajectory_lib.Source.SYSTEM,
                message="Observation 1",
                done=True,
            ),
        ],
    )
)


def make_prompt_group(
    rewards: Sequence[float | None], *, masked_out: Collection[int] = ()
) -> list[trajectory_types.TunixTrajectory]:
  """Factory creating the rollouts of one prompt from `PAIRED_TUNIX_TRAJECTORY`.

  Args:
    rewards: The `total_reward` of each rollout, in order.
    masked_out: The positions of the rollouts that the overlong filter masked
      out.

  Returns:
    One succeeded rollout of prompt `p_1` per reward: rollout i has the ID
    `traj_p1_g<i>` and the `group_index` i.
  """
  return [
      PAIRED_TUNIX_TRAJECTORY.model_copy(
          update={
              "trajectory_id": f"traj_p1_g{index}",
              "group_index": index,
              "total_reward": reward,
              "masked_out": index in masked_out,
          }
      )
      for index, reward in enumerate(rewards)
  ]


# A finished prompt group of 8 rollouts: 7 valid ones with rewards 1, 1, 0, 0,
# 1, 0 and 0, then one that the overlong filter masked out. The valid rewards
# have a mean of 0.429 and a sample standard deviation of 0.535, so the `grpo`
# advantage is 1.07 for a reward of 1 and -0.802 for a reward of 0.
TUNIX_PROMPT_GROUP: Final[tuple[trajectory_types.TunixTrajectory, ...]] = (
    tuple(
        make_prompt_group(
            [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], masked_out={7}
        )
    )
)
