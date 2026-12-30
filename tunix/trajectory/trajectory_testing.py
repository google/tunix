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

"""Testing utilities, fixtures, and custom subclasses for trajectory tests."""

from __future__ import annotations

from collections.abc import Sequence, Set
import datetime
from typing import Any, ClassVar, Final, Self

from absl.testing import parameterized
import numpy as np
import pydantic
from tunix.trajectory import trajectory as trajectory_lib

# Shared constants and configuration.
TEST_TIMESTAMP: Final[datetime.datetime] = datetime.datetime(
    2026, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc
)
TRAJECTORY_ID_1: Final[str] = "traj_1001"
TRAJECTORY_ID_2: Final[str] = "traj_1002"
CUSTOM_EXTENSIONS_KEY: Final[str] = "_custom_trajectory_extensions"

_CUSTOM_STEP_MODEL_CONFIG: Final[pydantic.ConfigDict] = pydantic.ConfigDict(
    arbitrary_types_allowed=True,
    extra="forbid",
    ser_json_inf_nan="strings",
)


# Base ATIF factories and test base class.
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


class TrajectoryTestCase(parameterized.TestCase):
  """Base TestCase providing custom assertion methods for trajectory objects."""

  def assertStepEqual(
      self,
      actual: trajectory_lib.Step,
      expected: trajectory_lib.Step,
      msg: str | None = None,
  ) -> None:
    """Asserts that two Step instances are equal."""
    self.assertEqual(type(actual), type(expected))
    self.assertEqual(actual.model_dump(), expected.model_dump(), msg=msg)

  def assertTrajectoryEqual(
      self,
      actual: trajectory_lib.Trajectory,
      expected: trajectory_lib.Trajectory,
      msg: str | None = None,
  ) -> None:
    """Asserts that two Trajectory instances are equal."""
    self.assertIsInstance(actual, trajectory_lib.Trajectory)
    self.assertIsInstance(expected, trajectory_lib.Trajectory)
    self.assertEqual(actual.model_dump(), expected.model_dump(), msg=msg)


# Generic 0-indexed ATIF subclasses for store and writer tests.
class CustomAgentStep(trajectory_lib.Step):
  """Generic 0-indexed agent step subclass for store and writer tests."""

  model_config = _CUSTOM_STEP_MODEL_CONFIG

  EXTENSIONS_KEY: ClassVar[str] = CUSTOM_EXTENSIONS_KEY
  EXCLUDABLE_ARRAY_FIELDS: ClassVar[frozenset[str]] = frozenset({
      "tokens",
      "masks",
      "scores",
      "routing_ids",
  })
  _ROUTING_COMPANION_FIELDS: ClassVar[frozenset[str]] = frozenset({
      "routing_start",
      "routing_count",
  })

  tokens: trajectory_lib.IntArray = None
  masks: trajectory_lib.IntArray = None
  scores: trajectory_lib.FloatArray = None
  version: int | None = None
  routing_ids: trajectory_lib.IntArray = None
  routing_start: int | None = None
  routing_count: int | None = None

  @pydantic.model_validator(mode="after")
  def validate_custom_agent_step(self) -> CustomAgentStep:
    """Validates that companion routing fields are all None or all set."""
    routing_fields = (self.routing_ids, self.routing_start, self.routing_count)
    if any(x is not None for x in routing_fields) and not all(
        x is not None for x in routing_fields
    ):
      raise ValueError(
          "routing_ids, routing_start, and routing_count must be all None or"
          " all set."
      )
    return self

  def without_excluded_fields(self, exclude: Set[str]) -> Self:
    """Drops `exclude` fields, clearing routing scalars with `routing_ids`."""
    if "routing_ids" in exclude:
      exclude = exclude | self._ROUTING_COMPANION_FIELDS
    return super().without_excluded_fields(exclude)

  def to_atif_step(self, step_id_offset: int = 1) -> trajectory_lib.Step:
    """Converts this 0-indexed step to a 1-indexed base ATIF Step."""
    return super().to_atif_step(step_id_offset=step_id_offset)

  @classmethod
  def from_atif_step(
      cls, step: trajectory_lib.Step, step_id_offset: int = 1
  ) -> Self:
    """Rehydrates a 1-indexed ATIF Step into a 0-indexed CustomAgentStep."""
    return super().from_atif_step(step, step_id_offset=step_id_offset)


class CustomEnvStep(trajectory_lib.Step):
  """Generic 0-indexed environment step subclass for store and writer tests."""

  model_config = _CUSTOM_STEP_MODEL_CONFIG

  EXTENSIONS_KEY: ClassVar[str] = CUSTOM_EXTENSIONS_KEY
  EXCLUDABLE_ARRAY_FIELDS: ClassVar[frozenset[str]] = frozenset({
      "env_tokens",
      "env_masks",
  })

  reward: float | None = None
  done: bool | None = None
  env_tokens: trajectory_lib.IntArray = None
  env_masks: trajectory_lib.IntArray = None

  def to_atif_step(self, step_id_offset: int = 1) -> trajectory_lib.Step:
    """Converts this 0-indexed step to a 1-indexed base ATIF Step."""
    return super().to_atif_step(step_id_offset=step_id_offset)

  @classmethod
  def from_atif_step(
      cls, step: trajectory_lib.Step, step_id_offset: int = 1
  ) -> Self:
    """Rehydrates a 1-indexed ATIF Step into a 0-indexed CustomEnvStep."""
    return super().from_atif_step(step, step_id_offset=step_id_offset)


def _upcast_custom_step(
    step: trajectory_lib.Step,
) -> CustomAgentStep | CustomEnvStep:
  """Rehydrates a 1-indexed ATIF Step into the custom subclass by source."""
  if isinstance(step, (CustomAgentStep, CustomEnvStep)):
    return step
  match step.source:
    case trajectory_lib.Source.AGENT:
      return CustomAgentStep.from_atif_step(step)
    case trajectory_lib.Source.USER | trajectory_lib.Source.SYSTEM:
      return CustomEnvStep.from_atif_step(step)
    case _:
      raise ValueError(f"Unsupported step source: {step.source}")


class CustomTrajectoryMetadata(trajectory_lib.TrajectoryMetadata):
  """Generic metadata subclass extending base ATIF TrajectoryMetadata."""

  EXTENSIONS_KEY: ClassVar[str] = CUSTOM_EXTENSIONS_KEY
  STEP_CLASSES: ClassVar[tuple[type[trajectory_lib.Step], ...]] = (
      CustomAgentStep,
      CustomEnvStep,
  )

  prompt_id: str | None = None
  group_index: int = 0
  target_versions: list[int] | None = None
  gamma: float | None = None
  hyperparams: trajectory_lib.MetadataDict = None
  timings: trajectory_lib.MetadataDict = None

  def get_prompt_id(self) -> str | None:
    """Returns the prompt identifier for this custom trajectory."""
    return self.prompt_id

  def create_trajectory(
      self,
      steps: Sequence[trajectory_lib.Step] | None = None,
      subagent_trajectories: (
          Sequence[trajectory_lib.Trajectory[Any]] | None
      ) = None,
      *,
      strict: bool = True,
      is_incomplete: bool = False,
  ) -> CustomTrajectory:
    """Creates a CustomTrajectory, rehydrating 1-indexed ATIF inputs."""
    return self._create_paired_trajectory(
        CustomTrajectory,
        steps,
        subagent_trajectories,
        step_rehydrator=_upcast_custom_step,
        subagent_rehydrator=CustomTrajectory.from_atif_trajectory,
        strict=strict,
        is_incomplete=is_incomplete,
    )


class CustomTrajectory(
    CustomTrajectoryMetadata,
    trajectory_lib.Trajectory[CustomAgentStep | CustomEnvStep],
):
  """Generic paired trajectory subclass with 0-indexed steps."""

  STEP_ID_START: ClassVar[int] = 0
  # Redeclare to satisfy Pydantic 2 when subclassing parameterized
  # `Trajectory[StepT]` across modules without re-exporting `Trajectory`.
  subagent_trajectories: list[CustomTrajectory] | None = None

  def get_metadata(self) -> CustomTrajectoryMetadata:
    """Returns metadata without steps or subagent trajectories."""
    data = self.model_dump(exclude={"steps", "subagent_trajectories"})
    return CustomTrajectoryMetadata(**data)

  @classmethod
  def from_atif_trajectory(
      cls,
      atif_trajectory: trajectory_lib.Trajectory[Any],
      *,
      strict: bool = True,
  ) -> CustomTrajectory:
    """Rehydrates a 1-indexed ATIF Trajectory into a CustomTrajectory."""
    if isinstance(atif_trajectory, cls):
      return atif_trajectory

    return CustomTrajectoryMetadata.from_atif_metadata(
        atif_trajectory
    ).create_trajectory(
        steps=atif_trajectory.steps,
        subagent_trajectories=atif_trajectory.subagent_trajectories,
        strict=strict,
    )


# Base ATIF fixtures (metadata, steps, then trajectory).
# A single trajectory with one step.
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

# A single trajectory with five steps.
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

# Custom subclass fixtures (metadata, steps, then trajectories).
CUSTOM_METADATA_1: Final[CustomTrajectoryMetadata] = (
    CustomTrajectoryMetadata(
        schema_version="ATIF-v1.7",
        session_id="sess_01",
        trajectory_id="t_custom",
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
        target_versions=[2, 3],
        status="SUCCEEDED",
        total_reward=3.5,
        gamma=0.9,
        hyperparams={"temperature": 0.7},
        timings={"step_0": 0.05},
    )
)
CUSTOM_ENV_STEP_0: Final[CustomEnvStep] = CustomEnvStep(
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
CUSTOM_AGENT_STEP_1: Final[CustomAgentStep] = CustomAgentStep(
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
            arguments={"query": "example"},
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
    tokens=np.array([10, 20]),
    masks=np.array([1, 1]),
    scores=np.array([-0.5, -0.2]),
    version=3,
    routing_ids=np.array([1, 2, 3]),
    routing_start=0,
    routing_count=1,
)
CUSTOM_ENV_STEP_2: Final[CustomEnvStep] = CUSTOM_ENV_STEP_0.model_copy(
    update={"step_id": 2, "reward": 1.0, "done": True}
)
CUSTOM_TRAJECTORY_1: Final[CustomTrajectory] = CustomTrajectory(
    **CUSTOM_METADATA_1.model_dump(),
    steps=[CUSTOM_ENV_STEP_0, CUSTOM_AGENT_STEP_1],
)
PAIRED_CUSTOM_TRAJECTORY: Final[CustomTrajectory] = CustomTrajectory(
    **CUSTOM_METADATA_1.model_dump(),
    steps=[CUSTOM_ENV_STEP_0, CUSTOM_AGENT_STEP_1, CUSTOM_ENV_STEP_2],
)
