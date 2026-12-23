"""Testing utilities and fixtures for trajectory tests."""

import collections
from collections.abc import Collection, Iterator, Sequence
import contextlib
import dataclasses
import datetime
import threading
from typing import Final

from absl.testing import parameterized
import numpy as np
import pydantic
from tunix.rl.agentic.agents import agent_types
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


def to_atif_trajectory(
    tunix_trajectory: trajectory_types.TunixTrajectory,
) -> trajectory_lib.Trajectory:
  """Projects a TunixTrajectory to the base ATIF Trajectory a store returns."""
  return trajectory_lib.Trajectory(
      **tunix_trajectory.to_atif_metadata().model_dump(),
      steps=[step.to_atif_step() for step in tunix_trajectory.steps],
  )


TEST_TIMESTAMP: Final[datetime.datetime] = datetime.datetime(
    2026, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc
)

# A single trajectory with a single step.
TRAJECTORY_ID_1: Final[str] = "traj_1001"
METADATA_1: Final[trajectory_lib.TrajectoryMetadata] = (
    trajectory_lib.TrajectoryMetadata(
        trajectory_id=TRAJECTORY_ID_1,
        agent=trajectory_lib.Agent(name="agent_v1", version="1.0"),
    )
)
STEP_1_1: Final[trajectory_lib.Step] = trajectory_lib.Step(
    step_id=1,
    source=trajectory_lib.Source.AGENT,
    message="Hello world",
    timestamp=TEST_TIMESTAMP,
)
TRAJECTORY_1: Final[trajectory_lib.Trajectory] = trajectory_lib.Trajectory(
    **METADATA_1.model_dump(),
    steps=[STEP_1_1],
)

# A single trajectory with two steps.
TRAJECTORY_ID_2: Final[str] = "traj_1002"
METADATA_2: Final[trajectory_lib.TrajectoryMetadata] = (
    trajectory_lib.TrajectoryMetadata(
        trajectory_id=TRAJECTORY_ID_2,
        agent=trajectory_lib.Agent(name="agent_v2", version="2.0"),
    )
)
STEP_2_1: Final[trajectory_lib.Step] = trajectory_lib.Step(
    step_id=1,
    source=trajectory_lib.Source.USER,
    message="First step in traj 2",
    timestamp=TEST_TIMESTAMP,
)
STEP_2_2: Final[trajectory_lib.Step] = trajectory_lib.Step(
    step_id=2,
    source=trajectory_lib.Source.AGENT,
    message="Second step in traj 2",
    timestamp=TEST_TIMESTAMP,
)
STEP_2_3: Final[trajectory_lib.Step] = trajectory_lib.Step(
    step_id=3,
    source=trajectory_lib.Source.USER,
    message="Third step in traj 2",
    timestamp=TEST_TIMESTAMP,
)
STEP_2_4: Final[trajectory_lib.Step] = trajectory_lib.Step(
    step_id=4,
    source=trajectory_lib.Source.AGENT,
    message="Fourth step in traj 2",
    timestamp=TEST_TIMESTAMP,
)
STEP_2_5: Final[trajectory_lib.Step] = trajectory_lib.Step(
    step_id=5,
    source=trajectory_lib.Source.AGENT,
    message="Fifth step in traj 2",
    timestamp=TEST_TIMESTAMP,
)
TRAJECTORY_2: Final[trajectory_lib.Trajectory] = trajectory_lib.Trajectory(
    **METADATA_2.model_dump(),
    steps=[STEP_2_1, STEP_2_2, STEP_2_3, STEP_2_4, STEP_2_5],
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


def make_metadata(
    trajectory_id: str | None = TRAJECTORY_ID_1,
    agent: trajectory_lib.Agent | None = None,
    session_id: str | None = None,
) -> trajectory_lib.TrajectoryMetadata:
  """Factory creating a TrajectoryMetadata instance with sensible defaults."""
  if agent is None:
    agent = trajectory_lib.Agent(name="test_agent", version="1.0")
  return trajectory_lib.TrajectoryMetadata(
      trajectory_id=trajectory_id,
      agent=agent,
      session_id=session_id,
  )


def make_step(
    step_id: int = 1,
    source: trajectory_lib.Source = trajectory_lib.Source.AGENT,
    message: str = "test message",
    timestamp: datetime.datetime | None = TEST_TIMESTAMP,
) -> trajectory_lib.Step:
  """Factory creating a Step instance with sensible defaults."""
  return trajectory_lib.Step(
      step_id=step_id,
      source=source,
      message=message,
      timestamp=timestamp,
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


class TrajectoryTestCase(parameterized.TestCase):
  """Base TestCase providing custom assertion methods for trajectory objects."""

  def assertStepEqual(
      self,
      actual: trajectory_lib.Step | agent_types.Step,
      expected: trajectory_lib.Step | agent_types.Step,
      msg: str | None = None,
  ) -> None:
    """Asserts that two Step instances (ATIF or Tunix) are equal."""
    self.assertEqual(type(actual), type(expected))
    if isinstance(actual, pydantic.BaseModel) and isinstance(
        expected, pydantic.BaseModel
    ):
      self.assertEqual(actual.model_dump(), expected.model_dump(), msg=msg)
    elif dataclasses.is_dataclass(actual):
      for field in dataclasses.fields(actual):
        v1 = getattr(actual, field.name)
        v2 = getattr(expected, field.name)
        if isinstance(v1, np.ndarray) or isinstance(v2, np.ndarray):
          np.testing.assert_array_equal(
              v1, v2, err_msg=msg or f"Field '{field.name}' mismatch"
          )
        else:
          self.assertEqual(v1, v2, msg=msg or f"Field '{field.name}' mismatch")
    else:
      self.assertEqual(actual, expected, msg=msg)

  def assertTrajectoryEqual(
      self,
      actual: trajectory_lib.Trajectory | trajectory_types.TunixTrajectory,
      expected: (
          trajectory_lib.Trajectory | trajectory_types.TunixTrajectory
      ),
      msg: str | None = None,
  ) -> None:
    """Asserts that two Trajectory instances (ATIF or Tunix) are equal."""
    self.assertIsInstance(
        actual,
        (trajectory_lib.Trajectory, trajectory_types.TunixTrajectory),
    )
    self.assertIsInstance(
        expected,
        (trajectory_lib.Trajectory, trajectory_types.TunixTrajectory),
    )
    self.assertEqual(actual.model_dump(), expected.model_dump(), msg=msg)


class RecordingTelemetry:
  """Thread-safe in-memory `StoreTelemetry` fake for trajectory unit tests."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self.caller_ops: collections.Counter[str] = collections.Counter()
    self.write_count: int = 0
    self.lost_tasks: collections.Counter[str] = collections.Counter()
    self.tasks_written: int = 0
    self.bytes_written: collections.Counter[str] = collections.Counter()
    self.closed: int = 0

  @contextlib.contextmanager
  def track_caller_stall(self, op: str) -> Iterator[None]:
    try:
      yield
    finally:
      with self._lock:
        self.caller_ops[op] += 1

  @contextlib.contextmanager
  def track_write(self) -> Iterator[None]:
    try:
      yield
    finally:
      with self._lock:
        self.write_count += 1

  def record_lost_tasks(self, reason: str, count: int = 1) -> None:
    with self._lock:
      self.lost_tasks[reason] += count

  def record_tasks_written(self, count: int = 1) -> None:
    with self._lock:
      self.tasks_written += count

  def record_bytes_written(self, record_type: str, num_bytes: int) -> None:
    with self._lock:
      self.bytes_written[record_type] += num_bytes

  def close(self) -> None:
    with self._lock:
      self.closed += 1
