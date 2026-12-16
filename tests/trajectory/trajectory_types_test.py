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

"""Tests for Tunix RL trajectory types and Int3DArray serialization."""

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import pydantic
from tunix.trajectory import trajectory
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing


class TunixStepTest(trajectory_testing.TrajectoryTestCase):
  """Tests Tunix-specific step fields."""

  def test_step_policy_version_agent_step_success(self):
    step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory.Source.AGENT,
        message="Agent turn",
        policy_version=42,
    )
    self.assertEqual(step.policy_version, 42)
    step_dict = step.model_dump()
    self.assertEqual(step_dict["policy_version"], 42)
    restored_step = trajectory_types.TunixAgentStep(**step_dict)
    self.assertEqual(restored_step, step)


class TunixStepArrayExclusionTest(trajectory_testing.TrajectoryTestCase):
  """Tests excludable array field declarations on Tunix step classes."""

  @parameterized.named_parameters(
      ("tunix_agent_step", trajectory_types.TunixAgentStep),
      ("tunix_env_step", trajectory_types.TunixEnvStep),
  )
  def test_excludable_array_fields_are_model_fields(self, step_cls):
    self.assertContainsSubset(
        step_cls.EXCLUDABLE_ARRAY_FIELDS, step_cls.model_fields
    )

  def test_excludable_step_array_fields_follow_step_classes(self):
    self.assertEqual(
        (
            trajectory_types.TunixTrajectoryMetadata
            .excludable_step_array_fields()
        ),
        frozenset({
            "assistant_tokens",
            "assistant_masks",
            "logprobs",
            "prefill_routed_experts",
            "env_tokens",
            "env_masks",
        }),
    )

  def test_dropping_prefill_routed_experts_clears_companions(self):
    step = trajectory_types_testing.TUNIX_AGENT_STEP_1
    self.assertIsNotNone(step.prefill_routed_experts)

    filtered = step.without_excluded_fields(
        frozenset({"prefill_routed_experts"})
    )

    self.assertIsNone(filtered.prefill_routed_experts)
    self.assertIsNone(filtered.prefill_start)
    self.assertIsNone(filtered.prefill_num_context)
    self.assertIsNotNone(step.prefill_start)
    # The filtered step still satisfies `validate_agent_source`.
    rehydrated = trajectory_types.TunixAgentStep.from_atif_step(
        filtered.to_atif_step()
    )
    self.assertIsNone(rehydrated.prefill_routed_experts)

  def test_without_excluded_fields_non_prefill_keeps_prefill_companions(self):
    step = trajectory_types_testing.TUNIX_AGENT_STEP_1
    self.assertIsNotNone(step.prefill_routed_experts)
    self.assertIsNotNone(step.prefill_start)
    self.assertIsNotNone(step.prefill_num_context)

    filtered = step.without_excluded_fields(
        frozenset({"assistant_tokens", "logprobs"})
    )

    self.assertIsInstance(filtered, trajectory_types.TunixAgentStep)
    self.assertIsNone(filtered.assistant_tokens)
    self.assertIsNone(filtered.logprobs)
    self.assertIs(filtered.assistant_masks, step.assistant_masks)
    self.assertIs(filtered.prefill_routed_experts, step.prefill_routed_experts)
    self.assertEqual(filtered.prefill_start, step.prefill_start)
    self.assertEqual(filtered.prefill_num_context, step.prefill_num_context)


class TunixScalarListFieldsTest(absltest.TestCase):
  """Tests `SCALAR_LIST_FIELDS` derived on Tunix trajectory models."""

  def test_scalar_list_fields_populated_from_annotations(self) -> None:
    self.assertEqual(
        trajectory_types.TunixAgentStep.SCALAR_LIST_FIELDS,
        frozenset({"assistant_tokens", "assistant_masks", "logprobs"}),
    )
    self.assertEqual(
        trajectory_types.TunixEnvStep.SCALAR_LIST_FIELDS,
        frozenset({"env_tokens", "env_masks"}),
    )
    self.assertEqual(
        trajectory_types.TunixTrajectoryMetadata.SCALAR_LIST_FIELDS,
        frozenset({"target_policy_versions"}),
    )
    self.assertEqual(
        trajectory_types.TunixTrajectory.SCALAR_LIST_FIELDS,
        frozenset({"target_policy_versions"}),
    )


class TunixTrajectoryTest(trajectory_testing.TrajectoryTestCase):
  """Tests Tunix trajectory construction, step helpers, and metadata fields."""

  def test_dynamic_step_logging(self):
    traj = trajectory_types.TunixTrajectory(
        agent=trajectory.Agent(name="test-agent", version="1.0")
    )
    self.assertEmpty(traj.steps)

    step1 = traj.add_step(source=trajectory.Source.USER, message="Start task")
    self.assertEqual(step1.step_id, 0)
    self.assertLen(traj.steps, 1)
    self.assertEqual(traj.steps[0].message, "Start task")

    step2 = traj.add_step(
        source=trajectory.Source.AGENT,
        message="Working",
        reasoning_content="Logic here",
        policy_version=5,
    )
    self.assertEqual(step2.step_id, 1)
    self.assertLen(traj.steps, 2)
    self.assertEqual(traj.steps[1].reasoning_content, "Logic here")
    self.assertEqual(traj.steps[1].policy_version, 5)

  def test_trajectory_metadata_target_policy_versions(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_pv_test",
        agent=trajectory.Agent(name="test_agent", version="1.0"),
        target_policy_versions=[1, 2, 3],
    )
    self.assertEqual(meta.target_policy_versions, [1, 2, 3])
    dumped = meta.model_dump()
    self.assertEqual(dumped["target_policy_versions"], [1, 2, 3])
    restored = trajectory_types.TunixTrajectoryMetadata.model_validate(
        dumped
    )
    self.assertEqual(restored.target_policy_versions, [1, 2, 3])

  def test_tunix_create_trajectory_with_subagent_trajectories(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="tunix_parent",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
        prompt_id="prompt_abc",
        group_index=3,
        status="COMPLETED",
        total_reward=1.5,
        hyperparams={"temperature": 0.7},
    )
    steps = [
        trajectory_types.TunixAgentStep(
            step_id=0, source=trajectory.Source.AGENT, message="Act"
        )
    ]
    subagents = [
        trajectory_types.TunixTrajectory(
            trajectory_id="tunix_sub_1",
            agent=trajectory.Agent(name="sub_agent", version="1.0"),
        )
    ]

    traj = meta.create_trajectory(steps=steps, subagent_trajectories=subagents)

    self.assertIsInstance(traj, trajectory_types.TunixTrajectory)
    self.assertEqual(traj.trajectory_id, "tunix_parent")
    self.assertEqual(traj.prompt_id, "prompt_abc")
    self.assertEqual(traj.group_index, 3)
    self.assertEqual(traj.status, "COMPLETED")
    self.assertEqual(traj.total_reward, 1.5)
    self.assertEqual(traj.hyperparams, {"temperature": 0.7})
    self.assertLen(traj.steps, 1)
    self.assertLen(traj.subagent_trajectories, 1)
    self.assertEqual(traj.subagent_trajectories[0].trajectory_id, "tunix_sub_1")
    self.assertIsNot(traj.subagent_trajectories, subagents)

  def test_tunix_create_trajectory_rehydrates_atif_subagent_trajectories(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="tunix_parent",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
    )
    atif_subagent = trajectory.Trajectory(
        trajectory_id="atif_sub",
        agent=trajectory.Agent(name="sub_agent", version="1.0"),
        steps=[
            trajectory.Step(
                step_id=1, source=trajectory.Source.USER, message="Sub prompt"
            ),
            trajectory.Step(
                step_id=2, source=trajectory.Source.AGENT, message="Sub reply"
            ),
        ],
    )

    traj = meta.create_trajectory(subagent_trajectories=[atif_subagent])

    self.assertLen(traj.subagent_trajectories, 1)
    subagent = traj.subagent_trajectories[0]
    self.assertIsInstance(subagent, trajectory_types.TunixTrajectory)
    self.assertEqual(subagent.trajectory_id, "atif_sub")
    self.assertLen(subagent.steps, 2)
    self.assertIsInstance(subagent.steps[0], trajectory_types.TunixEnvStep)
    self.assertEqual(subagent.steps[0].step_id, 0)
    self.assertEqual(subagent.steps[0].message, "Sub prompt")
    self.assertIsInstance(
        subagent.steps[1], trajectory_types.TunixAgentStep
    )
    self.assertEqual(subagent.steps[1].step_id, 1)
    self.assertEqual(subagent.steps[1].message, "Sub reply")

  def test_tunix_create_trajectory_without_subagent_trajectories(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="tunix_empty",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
    )

    traj = meta.create_trajectory()

    self.assertIsInstance(traj, trajectory_types.TunixTrajectory)
    self.assertEmpty(traj.steps)
    self.assertIsNone(traj.subagent_trajectories)

  def test_tunix_create_trajectory_promotes_plain_atif_steps(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="tunix_promote",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
    )
    plain_steps = [
        trajectory.Step(
            step_id=1, source=trajectory.Source.USER, message="User prompt"
        ),
        trajectory.Step(
            step_id=2, source=trajectory.Source.AGENT, message="Agent response"
        ),
        trajectory.Step.model_validate(
            {"step_id": 3, "source": "agent", "message": "Dict agent step"}
        ),
        trajectory.Step.model_validate(
            {"step_id": 4, "source": "user", "message": "Dict user step"}
        ),
    ]

    traj = meta.create_trajectory(steps=plain_steps)

    self.assertIsInstance(traj, trajectory_types.TunixTrajectory)
    self.assertLen(traj.steps, 4)
    self.assertIsInstance(traj.steps[0], trajectory_types.TunixEnvStep)
    self.assertEqual(traj.steps[0].step_id, 0)
    self.assertEqual(traj.steps[0].message, "User prompt")
    self.assertIsInstance(traj.steps[1], trajectory_types.TunixAgentStep)
    self.assertEqual(traj.steps[1].step_id, 1)
    self.assertEqual(traj.steps[1].message, "Agent response")
    self.assertIsInstance(traj.steps[2], trajectory_types.TunixAgentStep)
    self.assertEqual(traj.steps[2].step_id, 2)
    self.assertEqual(traj.steps[2].message, "Dict agent step")
    self.assertIsInstance(traj.steps[3], trajectory_types.TunixEnvStep)
    self.assertEqual(traj.steps[3].step_id, 3)
    self.assertEqual(traj.steps[3].message, "Dict user step")

  def test_tunix_create_trajectory_rejects_non_step_inputs(self):
    # Only typed `Step` instances are accepted; raw dicts are not silently
    # reinterpreted as either ATIF or Tunix steps.
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="tunix_promote_err",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
    )
    tunix_shaped_dict = {
        "step_id": 1,
        "source": "user",
        "message": "m",
        "reward": 1.0,
    }
    non_steps: tuple[Any, ...] = (
        {"invalid": "data"},
        tunix_shaped_dict,
        "not_a_step",
    )
    for non_step in non_steps:
      with self.subTest(non_step=non_step):
        with self.assertRaises(AttributeError):
          meta.create_trajectory(steps=[non_step])

  def test_tunix_create_trajectory_propagates_step_rehydration_errors(self):
    # Rehydration failures surface as-is instead of falling back to treating
    # the input as an already-Tunix step.
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="tunix_promote_err",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
    )
    bad_ext_step = trajectory.Step(
        step_id=1,
        source=trajectory.Source.USER,
        message="m",
        extra={
            trajectory_types.TUNIX_EXTENSIONS_KEY: {"reward": "not_a_float"}
        },
    )

    with self.assertRaisesRegex(pydantic.ValidationError, "reward"):
      meta.create_trajectory(steps=[bad_ext_step])

  def test_tunix_create_trajectory_rejects_unknown_source(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="tunix_unknown_source",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
    )
    unknown_source_step = trajectory.Step.model_construct(
        step_id=1, source="bogus", message="m"
    )

    with self.assertRaisesRegex(ValueError, "Unsupported step source"):
      meta.create_trajectory(steps=[unknown_source_step])

  def test_step_initialization_with_rl_fields(self):
    step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory.Source.AGENT,
        message="Running bash command",
        reasoning_content="Thought process",
        assistant_tokens=np.array([10, 20]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.1, -0.2]),
        extra={"custom_key": "custom_val"},
    )
    self.assertEqual(step.step_id, 1)
    self.assertEqual(step.source, trajectory.Source.AGENT)
    self.assertEqual(step.message, "Running bash command")
    self.assertEqual(step.reasoning_content, "Thought process")
    np.testing.assert_array_equal(step.assistant_tokens, np.array([10, 20]))
    np.testing.assert_array_equal(step.assistant_masks, np.array([1, 1]))
    np.testing.assert_array_equal(step.logprobs, np.array([-0.1, -0.2]))
    self.assertEqual(step.extra, {"custom_key": "custom_val"})

  def test_step_env_fields(self):
    step = trajectory_types.TunixEnvStep(
        step_id=2,
        source=trajectory.Source.SYSTEM,
        message="Observation result",
        reward=1.0,
        done=True,
        env_tokens=np.array([100]),
        env_masks=np.array([1]),
    )
    self.assertEqual(step.reward, 1.0)
    self.assertTrue(step.done)
    np.testing.assert_array_equal(step.env_tokens, np.array([100]))
    np.testing.assert_array_equal(step.env_masks, np.array([1]))

  def test_trajectory_metadata_first_class_fields(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_1",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
        prompt_id="prompt_abc",
        group_index=2,
        status="COMPLETED",
        total_reward=4.2,
        hyperparams={"temperature": 0.7},
        env_time={"init": 0.1, "step": 0.5},
        reward_time={"eval": 0.2},
        extra={"unstructured_key": "val"},
    )
    self.assertIsInstance(meta, trajectory_types.TunixTrajectoryMetadata)
    self.assertIsInstance(meta, trajectory.TrajectoryMetadata)
    self.assertEqual(meta.trajectory_id, "traj_1")
    self.assertEqual(meta.prompt_id, "prompt_abc")
    self.assertEqual(meta.group_index, 2)
    self.assertEqual(meta.status, "COMPLETED")
    self.assertEqual(meta.total_reward, 4.2)
    self.assertEqual(meta.hyperparams, {"temperature": 0.7})
    self.assertEqual(meta.env_time, {"init": 0.1, "step": 0.5})
    self.assertEqual(meta.reward_time, {"eval": 0.2})
    self.assertEqual(meta.extra, {"unstructured_key": "val"})

  def test_trajectory_get_metadata_preserves_first_class_fields(self):
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="traj_1",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
        prompt_id="prompt_abc",
        group_index=2,
        status="COMPLETED",
        total_reward=4.2,
        hyperparams={"top_p": 0.9},
        env_time={"init": 0.1},
        reward_time={"eval": 0.2},
        extra={"custom": "field"},
        steps=[
            trajectory_types.TunixAgentStep(
                step_id=0,
                source=trajectory.Source.AGENT,
                message="hello",
            )
        ],
    )
    meta = traj.get_metadata()
    self.assertIsInstance(meta, trajectory_types.TunixTrajectoryMetadata)
    self.assertIsInstance(meta, trajectory.TrajectoryMetadata)
    self.assertEqual(meta.trajectory_id, "traj_1")
    self.assertEqual(meta.prompt_id, "prompt_abc")
    self.assertEqual(meta.group_index, 2)
    self.assertEqual(meta.status, "COMPLETED")
    self.assertEqual(meta.total_reward, 4.2)
    self.assertEqual(meta.hyperparams, {"top_p": 0.9})
    self.assertEqual(meta.env_time, {"init": 0.1})
    self.assertEqual(meta.reward_time, {"eval": 0.2})
    self.assertEqual(meta.extra, {"custom": "field"})

  def test_trajectory_serialization_deserialization_with_first_class_metadata(
      self,
  ):
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="traj_roundtrip",
        agent=trajectory.Agent(name="agent_test", version="1.0"),
        prompt_id="p1",
        group_index=1,
        status="RUNNING",
        total_reward=1.0,
        hyperparams={"temperature": 0.5},
        env_time={"step": 0.05},
        reward_time={"reward": 0.01},
        extra={"meta": "data"},
        steps=[
            trajectory_types.TunixAgentStep(
                step_id=0,
                source=trajectory.Source.AGENT,
                message="action message",
            )
        ],
    )
    data = traj.to_json_dict()
    restored = trajectory_types.TunixTrajectory.from_json_dict(data)
    self.assertEqual(restored.trajectory_id, traj.trajectory_id)
    self.assertEqual(restored.prompt_id, "p1")
    self.assertEqual(restored.group_index, 1)
    self.assertEqual(restored.status, "RUNNING")
    self.assertEqual(restored.total_reward, 1.0)
    self.assertEqual(restored.hyperparams, {"temperature": 0.5})
    self.assertEqual(restored.env_time, {"step": 0.05})
    self.assertEqual(restored.reward_time, {"reward": 0.01})
    self.assertEqual(restored.extra, {"meta": "data"})
    self.assertLen(restored.steps, 1)


class TunixAtifProjectionTest(trajectory_testing.TrajectoryTestCase):
  """Covers the `to_atif_*()` projection of Tunix models into base ATIF."""

  def test_to_atif_step_on_tunix_agent_step_packs_subclass_fields_into_extra(
      self,
  ):
    agent_step = trajectory_types_testing.TUNIX_AGENT_STEP_1.model_copy(
        update={
            "extra": {
                "user_key": "val",
            }
        }
    )

    atif_agent_step = agent_step.to_atif_step()

    self.assertIs(type(atif_agent_step), trajectory.Step)
    self.assertEqual(atif_agent_step.step_id, agent_step.step_id + 1)
    self.assertEqual(
        atif_agent_step.extra,
        {
            "user_key": "val",
            trajectory_types.TUNIX_EXTENSIONS_KEY: {
                "assistant_tokens": trajectory._INT_1D_CODEC.serialize(
                    [10, 20]
                ),
                "assistant_masks": trajectory._INT_1D_CODEC.serialize([1, 1]),
                "logprobs": trajectory._FLOAT_1D_CODEC.serialize([-0.5, -0.2]),
                "policy_version": 3,
                "prefill_routed_experts": (
                    trajectory_types._serialize_int_3d_array(
                        [[[1, 2]], [[3, 4]], [[5, 6]]]
                    )
                ),
                "prefill_start": 0,
                "prefill_num_context": 1,
            },
        },
    )

  def test_to_atif_step_on_tunix_env_step_packs_subclass_fields_into_extra(
      self,
  ):
    env_step = trajectory_types_testing.TUNIX_ENV_STEP_0

    atif_env_step = env_step.to_atif_step()

    self.assertIs(type(atif_env_step), trajectory.Step)
    self.assertEqual(atif_env_step.step_id, env_step.step_id + 1)
    self.assertEqual(
        atif_env_step.extra,
        {
            "env_extra_key": "env_extra_val",
            trajectory_types.TUNIX_EXTENSIONS_KEY: {
                "reward": 1.0,
                "done": False,
                "env_tokens": trajectory._INT_1D_CODEC.serialize([1, 2]),
                "env_masks": trajectory._INT_1D_CODEC.serialize([1, 1]),
            },
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="agent_step",
          step_cls=trajectory_types.TunixAgentStep,
          tunix_step=trajectory_types_testing.TUNIX_AGENT_STEP_1,
      ),
      dict(
          testcase_name="env_step",
          step_cls=trajectory_types.TunixEnvStep,
          tunix_step=trajectory_types_testing.TUNIX_ENV_STEP_0,
      ),
  )
  def test_to_atif_step_packs_every_tunix_only_field_into_extra(
      self, step_cls, tunix_step
  ):
    tunix_only_field_names = set(step_cls.model_fields) - set(
        trajectory.Step.model_fields
    )

    atif_step = tunix_step.to_atif_step()

    self.assertContainsSubset(
        tunix_only_field_names,
        atif_step.extra[trajectory_types.TUNIX_EXTENSIONS_KEY],
    )

  def test_to_atif_metadata_packs_every_tunix_only_field_into_extra(self):
    tunix_only_field_names = set(
        trajectory_types.TunixTrajectoryMetadata.model_fields
    ) - set(trajectory.TrajectoryMetadata.model_fields)

    atif_metadata = trajectory_types_testing.TUNIX_METADATA_1.to_atif_metadata()

    self.assertContainsSubset(
        tunix_only_field_names,
        atif_metadata.extra[trajectory_types.TUNIX_EXTENSIONS_KEY],
    )

  def test_to_atif_metadata_on_tunix_metadata_packs_subclass_fields_into_extra(
      self,
  ):
    atif_metadata = trajectory_types_testing.TUNIX_METADATA_1.to_atif_metadata()

    self.assertIs(type(atif_metadata), trajectory.TrajectoryMetadata)
    self.assertEqual(atif_metadata.trajectory_id, "t_atif")
    self.assertEqual(atif_metadata.session_id, "sess_01")
    self.assertEqual(atif_metadata.notes, "Metadata projection test")
    self.assertEqual(atif_metadata.attempt, 1)
    self.assertEqual(atif_metadata.status, "SUCCEEDED")
    self.assertEqual(atif_metadata.total_reward, 3.5)
    self.assertEqual(
        atif_metadata.extra,
        {
            "user_meta": "val",
            trajectory_types.TUNIX_EXTENSIONS_KEY: {
                "prompt_id": "p_1",
                "group_index": 2,
                "target_policy_versions": [2, 3],
                "gamma": 0.9,
                "masked_out": False,
                "hyperparams": {"temperature": 0.7},
                "env_time": {"step_0": 0.05},
                "reward_time": {"step_1": 0.02},
                "final_reward": None,
                "step_min_policy_version": None,
                "step_max_policy_version": None,
                "env_handle": None,
            },
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="agent_step",
          model=trajectory_types_testing.TUNIX_AGENT_STEP_1,
          expect_list=False,
      ),
      dict(
          testcase_name="env_step",
          model=trajectory_types_testing.TUNIX_ENV_STEP_0,
          expect_list=False,
      ),
      dict(
          testcase_name="metadata",
          model=trajectory_types_testing.TUNIX_METADATA_1,
          expect_list=True,
      ),
      dict(
          testcase_name="trajectory",
          model=trajectory_types_testing.TUNIX_TRAJECTORY_1,
          expect_list=True,
      ),
  )
  def test_to_atif_packed_lists_contain_only_json_scalars(
      self,
      model: trajectory.Step | trajectory.TrajectoryMetadata,
      expect_list: bool,
  ) -> None:
    """Keeps packed lists flat so `trajectory` uses its fast copy path."""
    projected = (
        model.to_atif_step()
        if isinstance(model, trajectory.Step)
        else model.to_atif_metadata()
    )
    packed = projected.extra[trajectory_types.TUNIX_EXTENSIONS_KEY]
    json_scalar_types = frozenset({bool, int, float, str, type(None)})

    checked_lists = 0
    for key, value in packed.items():
      if isinstance(value, list):
        checked_lists += 1
        self.assertTrue(
            json_scalar_types.issuperset(map(type, value)),
            msg=f"{key} holds non-scalar elements: {value!r}",
        )
    self.assertNotEmpty(packed)
    self.assertEqual(checked_lists > 0, expect_list)


class TunixAtifRehydrationTest(trajectory_testing.TrajectoryTestCase):
  """Covers the `from_atif_*()` rehydration of base ATIF into Tunix models."""

  @parameterized.named_parameters(
      dict(
          testcase_name="agent_step",
          step_cls=trajectory_types.TunixAgentStep,
          tunix_step=trajectory_types_testing.TUNIX_AGENT_STEP_1,
          expected_extra={"user_key": "val"},
      ),
      dict(
          testcase_name="env_step",
          step_cls=trajectory_types.TunixEnvStep,
          tunix_step=trajectory_types_testing.TUNIX_ENV_STEP_0,
          expected_extra={"env_extra_key": "env_extra_val"},
      ),
  )
  def test_from_atif_step_round_trip_restores_tunix_step(
      self, step_cls, tunix_step, expected_extra
  ):
    atif_step = tunix_step.to_atif_step()

    rehydrated_step = step_cls.from_atif_step(atif_step)

    self.assertStepEqual(rehydrated_step, tunix_step)
    self.assertEqual(rehydrated_step.extra, expected_extra)

  @parameterized.named_parameters(
      dict(
          testcase_name="agent_step",
          step_cls=trajectory_types.TunixAgentStep,
          tunix_step=trajectory_types_testing.TUNIX_AGENT_STEP_1,
          array_field_names=(
              "assistant_tokens",
              "assistant_masks",
              "logprobs",
              "prefill_routed_experts",
          ),
      ),
      dict(
          testcase_name="env_step",
          step_cls=trajectory_types.TunixEnvStep,
          tunix_step=trajectory_types_testing.TUNIX_ENV_STEP_0,
          array_field_names=("env_tokens", "env_masks"),
      ),
  )
  def test_from_atif_step_round_trip_preserves_array_values(
      self, step_cls, tunix_step, array_field_names
  ):
    # `assertStepEqual` compares serialized dumps, where both ndarrays and
    # lists render as lists, so array payloads are checked element-wise here.
    # Only the values survive the round trip; the ndarray container does not.
    rehydrated_step = step_cls.from_atif_step(tunix_step.to_atif_step())

    for field_name in array_field_names:
      np.testing.assert_array_equal(
          getattr(rehydrated_step, field_name),
          getattr(tunix_step, field_name),
          err_msg=f"Field '{field_name}' mismatch",
      )

  def test_from_atif_trajectory_round_trip_restores_tunix_trajectory(self):
    tunix_trajectory = trajectory_types_testing.TUNIX_TRAJECTORY_1
    atif_trajectory = trajectory_types_testing.to_atif_trajectory(
        tunix_trajectory
    )

    rehydrated_trajectory = (
        trajectory_types.TunixTrajectory.from_atif_trajectory(
            atif_trajectory
        )
    )

    self.assertIs(
        type(rehydrated_trajectory), trajectory_types.TunixTrajectory
    )
    # Stores omit subagent trajectories, so the projection carries none and
    # the round trip restores every other field.
    self.assertTrajectoryEqual(
        rehydrated_trajectory,
        tunix_trajectory.model_copy(update={"subagent_trajectories": None}),
    )

  def test_from_atif_trajectory_renumbers_steps_to_zero_indexed(self):
    atif_trajectory = trajectory_types_testing.to_atif_trajectory(
        trajectory_types_testing.TUNIX_TRAJECTORY_1
    )
    self.assertEqual([step.step_id for step in atif_trajectory.steps], [1, 2])

    rehydrated_trajectory = (
        trajectory_types.TunixTrajectory.from_atif_trajectory(
            atif_trajectory
        )
    )

    self.assertEqual(
        [step.step_id for step in rehydrated_trajectory.steps], [0, 1]
    )

  def test_from_atif_trajectory_upcasts_steps_by_source(self):
    atif_trajectory = trajectory_types_testing.to_atif_trajectory(
        trajectory_types_testing.TUNIX_TRAJECTORY_1
    )

    rehydrated_trajectory = (
        trajectory_types.TunixTrajectory.from_atif_trajectory(
            atif_trajectory
        )
    )

    env_step, agent_step = rehydrated_trajectory.steps
    self.assertIs(type(env_step), trajectory_types.TunixEnvStep)
    self.assertIs(type(agent_step), trajectory_types.TunixAgentStep)

  def test_from_atif_trajectory_rehydrates_nested_subagent_trajectories(self):
    atif_subagent_trajectory = trajectory_types_testing.to_atif_trajectory(
        trajectory_types_testing.TUNIX_SUBAGENT_TRAJECTORY_1
    )
    atif_trajectory = trajectory_types_testing.to_atif_trajectory(
        trajectory_types_testing.TUNIX_TRAJECTORY_1
    ).model_copy(update={"subagent_trajectories": [atif_subagent_trajectory]})

    rehydrated_trajectory = (
        trajectory_types.TunixTrajectory.from_atif_trajectory(
            atif_trajectory
        )
    )

    (rehydrated_subagent,) = rehydrated_trajectory.subagent_trajectories
    self.assertIs(
        type(rehydrated_subagent), trajectory_types.TunixTrajectory
    )
    self.assertEqual(rehydrated_subagent.trajectory_id, "sub_traj_1")
    self.assertEqual(
        [step.step_id for step in rehydrated_subagent.steps], [0, 1]
    )

  def test_from_atif_metadata_round_trip_restores_tunix_metadata(self):
    tunix_metadata = trajectory_types_testing.TUNIX_METADATA_1
    atif_metadata = tunix_metadata.to_atif_metadata()

    rehydrated_metadata = (
        trajectory_types.TunixTrajectoryMetadata.from_atif_metadata(
            atif_metadata
        )
    )

    self.assertIs(
        type(rehydrated_metadata), trajectory_types.TunixTrajectoryMetadata
    )
    self.assertEqual(rehydrated_metadata, tunix_metadata)
    self.assertEqual(rehydrated_metadata.extra, {"user_meta": "val"})

  def test_pydantic_init_subclass_registers_tunix_metadata_only(self):
    self.assertIn(
        trajectory_types.TunixTrajectoryMetadata,
        trajectory.TrajectoryMetadata._SUBCLASS_FIELDS,
    )
    self.assertEqual(
        trajectory.TrajectoryMetadata._SUBCLASS_FIELDS[
            trajectory_types.TunixTrajectoryMetadata
        ],
        frozenset({
            "prompt_id",
            "group_index",
            "target_policy_versions",
            "gamma",
            "masked_out",
            "hyperparams",
            "env_time",
            "reward_time",
            "final_reward",
            "step_min_policy_version",
            "step_max_policy_version",
            "env_handle",
        }),
    )
    self.assertNotIn(
        trajectory_types.TunixTrajectory,
        trajectory.TrajectoryMetadata._SUBCLASS_FIELDS,
    )

  def test_tunix_metadata_recovery_fields_round_trip_through_atif(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="t_recovery_rt",
        agent=trajectory.Agent(name="agent", version="1.0"),
        step_min_policy_version=2,
        step_max_policy_version=5,
        env_handle={"claim_uid": "sb-42", "lease_expires_at": 1700000000.0},
    )
    atif_meta = meta.to_atif_metadata()
    restored = trajectory_types.TunixTrajectoryMetadata.from_atif_metadata(
        trajectory.TrajectoryMetadata.model_validate_json(
            atif_meta.model_dump_json(exclude_none=True)
        )
    )
    self.assertEqual(restored.step_min_policy_version, 2)
    self.assertEqual(restored.step_max_policy_version, 5)
    self.assertEqual(
        restored.env_handle,
        {"claim_uid": "sb-42", "lease_expires_at": 1700000000.0},
    )

  def test_tunix_subclasses_define_extensions_key(self):
    self.assertEqual(
        trajectory_types.TunixAgentStep.EXTENSIONS_KEY,
        trajectory_types.TUNIX_EXTENSIONS_KEY,
    )
    self.assertEqual(
        trajectory_types.TunixEnvStep.EXTENSIONS_KEY,
        trajectory_types.TUNIX_EXTENSIONS_KEY,
    )
    self.assertEqual(
        trajectory_types.TunixTrajectoryMetadata.EXTENSIONS_KEY,
        trajectory_types.TUNIX_EXTENSIONS_KEY,
    )
    self.assertEqual(
        trajectory_types.TunixTrajectory.EXTENSIONS_KEY,
        trajectory_types.TUNIX_EXTENSIONS_KEY,
    )

  def test_from_atif_trajectory_on_already_tunix_trajectory_is_noop(self):
    tunix_model = trajectory_types_testing.TUNIX_TRAJECTORY_1
    self.assertIs(
        trajectory_types.TunixTrajectory.from_atif_trajectory(tunix_model),
        tunix_model,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="agent_class_rejects_user_source",
          step_cls=trajectory_types.TunixAgentStep,
          source=trajectory.Source.USER,
          expected_error=(
              "TunixAgentStep is only applicable when source is 'agent'"
          ),
      ),
      dict(
          testcase_name="env_class_rejects_agent_source",
          step_cls=trajectory_types.TunixEnvStep,
          source=trajectory.Source.AGENT,
          expected_error=(
              "TunixEnvStep is only applicable when source is 'system' or"
              " 'user'"
          ),
      ),
  )
  def test_from_atif_step_with_mismatched_source_raises_value_error(
      self, step_cls, source, expected_error
  ):
    atif_step = trajectory_testing.STEP_1_1.model_copy(
        update={"source": source}
    )

    with self.assertRaisesRegex(ValueError, expected_error):
      step_cls.from_atif_step(atif_step)


class TunixAgentStepTokenLogprobLengthTest(parameterized.TestCase):
  """Covers the `assistant_tokens` / `logprobs` length validator."""

  def _make_step(self, **kwargs: Any) -> trajectory_types.TunixAgentStep:
    return trajectory_types.TunixAgentStep(
        step_id=1, source=trajectory.Source.AGENT, message="hi", **kwargs
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="matching_arrays",
          assistant_tokens=np.array([7, 8, 9], dtype=np.int32),
          logprobs=np.array([-0.5, -0.25, -0.125], dtype=np.float32),
      ),
      dict(
          testcase_name="matching_lists",
          assistant_tokens=[7, 8],
          logprobs=[-0.5, -0.25],
      ),
      dict(
          testcase_name="tokens_only",
          assistant_tokens=np.array([7, 8, 9]),
          logprobs=None,
      ),
      dict(
          testcase_name="logprobs_only",
          assistant_tokens=None,
          logprobs=np.array([-0.5]),
      ),
      dict(
          testcase_name="neither",
          assistant_tokens=None,
          logprobs=None,
      ),
  )
  def test_accepts_equal_lengths_or_missing_arrays(
      self, assistant_tokens: Any, logprobs: Any
  ):
    step = self._make_step(assistant_tokens=assistant_tokens, logprobs=logprobs)

    for actual, expected in (
        (step.assistant_tokens, assistant_tokens),
        (step.logprobs, logprobs),
    ):
      if expected is None:
        self.assertIsNone(actual)
      else:
        np.testing.assert_array_equal(actual, expected)

  def test_rejects_mismatched_lengths(self):
    with self.assertRaisesRegex(
        pydantic.ValidationError,
        r"Length of assistant_tokens \(3\) must match length of logprobs"
        r" \(2\)",
    ):
      self._make_step(
          assistant_tokens=np.array([7, 8, 9]),
          logprobs=np.array([-0.5, -0.25]),
      )


class Int3DArraySerializationTest(parameterized.TestCase):
  """Tests compact base64 binary serialization and validation for Int3DArray."""

  def test_int_3d_array_serializes_to_base64_blob_and_round_trips(self):
    arr = np.arange(24, dtype=np.int16).reshape(3, 4, 2)
    step = trajectory_types.TunixAgentStep(
        step_id=0,
        source=trajectory.Source.AGENT,
        message="routed",
        prefill_routed_experts=arr,
        prefill_start=0,
        prefill_num_context=1,
    )

    dumped = step.model_dump(mode="json")
    blob = dumped["prefill_routed_experts"]
    self.assertEqual(blob["shape"], [3, 4, 2])
    self.assertEqual(blob["dtype"], "int16")
    self.assertIsInstance(blob["data"], str)

    restored = trajectory_types.TunixAgentStep.model_validate(dumped)
    self.assertIsInstance(restored.prefill_routed_experts, np.ndarray)
    self.assertEqual(restored.prefill_routed_experts.dtype, np.int16)
    np.testing.assert_array_equal(restored.prefill_routed_experts, arr)

  def test_int_3d_array_empty_shape_round_trips(self):
    arr = np.zeros((0, 4, 2), dtype=np.int16)
    step = trajectory_types.TunixAgentStep(
        step_id=0,
        source=trajectory.Source.AGENT,
        message="empty_routed",
        prefill_routed_experts=arr,
        prefill_start=0,
        prefill_num_context=0,
    )
    dumped = step.model_dump(mode="json")
    self.assertEqual(
        dumped["prefill_routed_experts"],
        {"shape": [0, 4, 2], "dtype": "int16", "data": ""},
    )
    restored = trajectory_types.TunixAgentStep.model_validate(dumped)
    np.testing.assert_array_equal(restored.prefill_routed_experts, arr)

  @parameterized.named_parameters(
      dict(
          testcase_name="uint8_3d",
          shape=(3, 4, 2),
      ),
      dict(
          testcase_name="uint10_packed_4d",
          shape=(3, 4, 2, 5),
      ),
      dict(
          testcase_name="uint10_packed_4d_k10",
          shape=(3, 4, 1, 13),
      ),
  )
  def test_uint8_routed_experts_serializes_and_round_trips(self, shape):
    arr = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(shape)
    step = trajectory_types.TunixAgentStep(
        step_id=0,
        source=trajectory.Source.AGENT,
        message="routed_u8",
        prefill_routed_experts=arr,
        prefill_start=0,
        prefill_num_context=1,
    )

    dumped = step.model_dump(mode="json")
    blob = dumped["prefill_routed_experts"]
    self.assertEqual(blob["shape"], list(shape))
    self.assertEqual(blob["dtype"], "uint8")
    self.assertIsInstance(blob["data"], str)

    restored = trajectory_types.TunixAgentStep.model_validate(dumped)
    self.assertIsInstance(restored.prefill_routed_experts, np.ndarray)
    self.assertEqual(restored.prefill_routed_experts.dtype, np.uint8)
    np.testing.assert_array_equal(restored.prefill_routed_experts, arr)

  @parameterized.named_parameters(
      dict(
          testcase_name="wrong_ndim",
          bad_value=np.zeros((3, 4), dtype=np.int16),
          expected_error="Expected a 3D array",
      ),
      dict(
          testcase_name="wrong_uint8_4d_last_dim",
          bad_value=np.zeros((3, 4, 2, 4), dtype=np.uint8),
          expected_error="Expected a 3D uint8 array or 4D uint10-packed",
      ),
      dict(
          testcase_name="float_array",
          bad_value=np.zeros((1, 2, 2), dtype=np.float32),
          expected_error="Expected an integer array",
      ),
      dict(
          testcase_name="out_of_int16_range",
          bad_value=[[[40000, 1]]],
          expected_error="exceed int16 range",
      ),
      dict(
          testcase_name="bad_blob_keys",
          bad_value={"shape": [1, 1, 1], "dtype": "int16"},
          expected_error="Invalid serialized Int3DArray keys",
      ),
      dict(
          testcase_name="bad_blob_dtype",
          bad_value={"shape": [1, 1, 1], "dtype": "int32", "data": "AAAA"},
          expected_error="Unsupported Int3DArray dtype",
      ),
      dict(
          testcase_name="bad_blob_shape",
          bad_value={"shape": [1, -1, 1], "dtype": "int16", "data": ""},
          expected_error="Invalid Int3DArray shape",
      ),
      dict(
          testcase_name="bad_int16_4d_blob_shape",
          bad_value={"shape": [1, 1, 1, 5], "dtype": "int16", "data": ""},
          expected_error="Invalid Int3DArray shape",
      ),
      dict(
          testcase_name="bad_uint8_4d_blob_shape",
          bad_value={"shape": [1, 1, 1, 6], "dtype": "uint8", "data": ""},
          expected_error="Invalid Int3DArray shape",
      ),
      dict(
          testcase_name="bad_base64",
          bad_value={"shape": [1, 1, 1], "dtype": "int16", "data": "%%%"},
          expected_error="Failed to decode Int3DArray blob",
      ),
      dict(
          testcase_name="byte_length_mismatch",
          bad_value={"shape": [2, 1, 1], "dtype": "int16", "data": "AA=="},
          expected_error="does not match shape",
      ),
  )
  def test_int_3d_array_rejects_invalid_inputs(self, bad_value, expected_error):
    with self.assertRaisesRegex(ValueError, expected_error):
      trajectory_types.TunixAgentStep(
          step_id=0,
          source=trajectory.Source.AGENT,
          message="invalid",
          prefill_routed_experts=bad_value,
          prefill_start=0,
          prefill_num_context=0,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_start_and_num_context",
          kwargs=dict(
              prefill_routed_experts=np.zeros((2, 2, 1), dtype=np.int16)
          ),
          expected_error="either all None or all set",
      ),
      dict(
          testcase_name="missing_routed_experts",
          kwargs=dict(prefill_start=0, prefill_num_context=1),
          expected_error="either all None or all set",
      ),
      dict(
          testcase_name="negative_prefill_start",
          kwargs=dict(
              prefill_routed_experts=np.zeros((2, 2, 1), dtype=np.int16),
              prefill_start=-1,
              prefill_num_context=1,
          ),
          expected_error="prefill_start must be >= 0",
      ),
      dict(
          testcase_name="num_context_exceeds_rows",
          kwargs=dict(
              prefill_routed_experts=np.zeros((2, 2, 1), dtype=np.int16),
              prefill_start=0,
              prefill_num_context=3,
          ),
          expected_error="prefill_num_context must be in",
      ),
  )
  def test_agent_step_rejects_invalid_prefill_metadata(
      self, kwargs, expected_error
  ):
    with self.assertRaisesRegex(ValueError, expected_error):
      trajectory_types.TunixAgentStep(
          step_id=0,
          source=trajectory.Source.AGENT,
          message="bad_prefill",
          **kwargs,
      )

  def test_add_step_rejects_prefill_fields_for_non_agent_source(self):
    traj = trajectory_types.TunixTrajectory(
        session_id="s1",
        agent=trajectory.Agent(name="a", version="1"),
    )
    with self.assertRaisesRegex(
        ValueError, "only valid when source is 'agent'"
    ):
      traj.add_step(
          trajectory.Source.USER,
          "env",
          prefill_routed_experts=np.zeros((1, 2, 1), dtype=np.int16),
          prefill_start=0,
          prefill_num_context=0,
      )


class TunixTolerantCreateTrajectoryTest(absltest.TestCase):
  """Tests tolerant trajectory construction and 0-indexed `add_step` wiring."""

  def test_create_trajectory_strict_true_subagent_corrupt_step_raises_error(
      self,
  ) -> None:
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="parent_strict_subagent",
        agent=trajectory.Agent(name="test", version="1.0"),
    )
    step1 = trajectory_testing.make_step(step_id=1, message="parent step 1")
    sub_step1 = trajectory_testing.make_step(step_id=1, message="sub step 1")
    sub_step2_corrupt = trajectory.Step(
        step_id=2,
        source=trajectory.Source.AGENT,
        message="sub step 2",
        extra={
            "_tunix_extensions": {
                "prefill_start": -5,
                "prefill_num_context": 0,
                "prefill_routed_experts": {
                    "shape": [1, 1, 1],
                    "dtype": "int16",
                    "data": "AAAA",
                },
            }
        },
    )
    atif_subagent = trajectory.Trajectory(
        trajectory_id="sub_corrupt_step",
        agent=trajectory.Agent(name="sub", version="1.0"),
        steps=[sub_step1, sub_step2_corrupt],
        extra={
            "_tunix_extensions": {
                "status": "SUCCEEDED",
                "total_reward": 5.0,
            }
        },
    )

    with self.assertRaisesRegex(ValueError, "Decoded Int3DArray byte length"):
      meta.create_trajectory(
          steps=[step1],
          subagent_trajectories=[atif_subagent],
          strict=True,
      )

  def test_create_trajectory_strict_false_retains_valid_subagent_step_prefix(
      self,
  ) -> None:
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="parent_tolerant_subagent",
        agent=trajectory.Agent(name="test", version="1.0"),
        status="SUCCEEDED",
        total_reward=10.0,
        final_metrics=trajectory.FinalMetrics(total_steps=1),
    )
    step1 = trajectory_testing.make_step(step_id=1, message="parent step 1")
    sub_step1 = trajectory_testing.make_step(step_id=1, message="sub step 1")
    sub_step2_corrupt = trajectory.Step(
        step_id=2,
        source=trajectory.Source.AGENT,
        message="sub step 2",
        extra={
            "_tunix_extensions": {
                "prefill_start": -5,
                "prefill_num_context": 0,
                "prefill_routed_experts": {
                    "shape": [1, 1, 1],
                    "dtype": "int16",
                    "data": "AAAA",
                },
            }
        },
    )
    sub_step3 = trajectory_testing.make_step(step_id=3, message="sub step 3")
    atif_subagent = trajectory.Trajectory(
        trajectory_id="sub_corrupt_step",
        agent=trajectory.Agent(name="sub", version="1.0"),
        steps=[sub_step1, sub_step2_corrupt, sub_step3],
        extra={
            "_tunix_extensions": {
                "status": "SUCCEEDED",
                "total_reward": 5.0,
            }
        },
    )

    traj = meta.create_trajectory(
        steps=[step1],
        subagent_trajectories=[atif_subagent],
        strict=False,
    )

    self.assertEqual([s.step_id for s in traj.steps], [0])
    self.assertEqual(traj.status, "SUCCEEDED")
    self.assertEqual(traj.total_reward, 10.0)
    self.assertFalse(traj.is_incomplete)
    self.assertIsNotNone(traj.subagent_trajectories)
    (recovered_subagent,) = traj.subagent_trajectories
    self.assertIsInstance(
        recovered_subagent, trajectory_types.TunixTrajectory
    )
    self.assertEqual([s.step_id for s in recovered_subagent.steps], [0])
    self.assertIsNone(recovered_subagent.status)
    self.assertIsNone(recovered_subagent.total_reward)
    self.assertTrue(recovered_subagent.is_incomplete)

  def test_from_atif_trajectory_strict_false_retains_valid_step_prefix(
      self,
  ) -> None:
    step1 = trajectory_testing.make_step(step_id=1, message="step 1")
    step2_corrupt = trajectory.Step(
        step_id=2,
        source=trajectory.Source.AGENT,
        message="step 2",
        extra={
            "_tunix_extensions": {
                "prefill_start": -5,
                "prefill_num_context": 0,
                "prefill_routed_experts": {
                    "shape": [1, 1, 1],
                    "dtype": "int16",
                    "data": "AAAA",
                },
            }
        },
    )
    atif_traj = trajectory.Trajectory(
        trajectory_id="atif_to_tunix_tolerant",
        agent=trajectory.Agent(name="test", version="1.0"),
        steps=[step1, step2_corrupt],
        extra={
            "_tunix_extensions": {
                "status": "SUCCEEDED",
                "total_reward": 7.5,
            }
        },
    )

    recovered = trajectory_types.TunixTrajectory.from_atif_trajectory(
        atif_traj, strict=False
    )

    self.assertEqual([s.step_id for s in recovered.steps], [0])
    self.assertIsNone(recovered.status)
    self.assertIsNone(recovered.total_reward)

  def test_add_step_tunix_trajectory_assigns_zero_indexed_step_ids(
      self,
  ) -> None:
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="tunix_add_step",
        agent=trajectory.Agent(name="test", version="1.0"),
    )

    env_step = traj.add_step(trajectory.Source.USER, "prompt")
    agent_step = traj.add_step(trajectory.Source.AGENT, "response")

    self.assertEqual(env_step.step_id, 0)
    self.assertEqual(agent_step.step_id, 1)
    self.assertEqual([s.step_id for s in traj.steps], [0, 1])


class TunixTrajectoryMetadataStoreHooksTest(parameterized.TestCase):
  """Direct unit tests for `TunixTrajectoryMetadata` store-summary hooks."""

  def _make_meta(
      self, *, prompt_id: str | None = None
  ) -> trajectory_types.TunixTrajectoryMetadata:
    return trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="t_hooks",
        agent=trajectory.Agent(name="test", version="1.0"),
        prompt_id=prompt_id,
    )

  @parameterized.named_parameters(
      ("unset", None, None),
      ("set", "p_tunix", "p_tunix"),
  )
  def test_get_prompt_id(
      self, prompt_id: str | None, expected: str | None
  ) -> None:
    self.assertEqual(
        self._make_meta(prompt_id=prompt_id).get_prompt_id(), expected
    )

  def test_step_ordinal_for_tunix_and_atif_steps(self) -> None:
    env_step = trajectory_types.TunixEnvStep(
        step_id=0, source=trajectory.Source.USER, message="u0"
    )
    agent_step = trajectory_types.TunixAgentStep(
        step_id=1, source=trajectory.Source.AGENT, message="a1"
    )
    atif_step = trajectory.Step(
        step_id=1, source=trajectory.Source.USER, message="u1"
    )
    self.assertEqual(
        trajectory_types.TunixTrajectoryMetadata.step_ordinal(env_step), 1
    )
    self.assertEqual(
        trajectory_types.TunixTrajectoryMetadata.step_ordinal(agent_step), 2
    )
    self.assertEqual(
        trajectory_types.TunixTrajectoryMetadata.step_ordinal(atif_step), 1
    )

  def test_record_and_recompute_step_summaries(self) -> None:
    meta = self._make_meta()
    env_step = trajectory_types.TunixEnvStep(
        step_id=0, source=trajectory.Source.USER, message="u0"
    )
    agent_none = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory.Source.AGENT,
        message="a_none",
        policy_version=None,
    )
    agent_zero = trajectory_types.TunixAgentStep(
        step_id=2,
        source=trajectory.Source.AGENT,
        message="a_zero",
        policy_version=0,
    )
    agent_five = trajectory_types.TunixAgentStep(
        step_id=3,
        source=trajectory.Source.AGENT,
        message="a_five",
        policy_version=5,
    )

    # Non-agent steps and policy_version=None leave bounds untouched.
    meta._record_step_summary(env_step)
    meta._record_step_summary(agent_none)
    self.assertEqual(
        (meta.step_min_policy_version, meta.step_max_policy_version),
        (None, None),
    )

    # Falsy policy_version=0 is recorded accurately and expands on larger
    # values.
    meta._record_step_summary(agent_zero)
    self.assertEqual(
        (meta.step_min_policy_version, meta.step_max_policy_version), (0, 0)
    )
    meta._record_step_summary(agent_five)
    self.assertEqual(
        (meta.step_min_policy_version, meta.step_max_policy_version), (0, 5)
    )

    # Recompute narrows bounds to the supplied steps; recording a lower
    # policy_version subsequently lowers `step_min_policy_version`.
    meta._recompute_step_summaries([env_step, agent_five])
    self.assertEqual(
        (meta.step_min_policy_version, meta.step_max_policy_version), (5, 5)
    )
    meta._record_step_summary(agent_zero)
    self.assertEqual(
        (meta.step_min_policy_version, meta.step_max_policy_version), (0, 5)
    )
    meta._recompute_step_summaries(())
    self.assertEqual(
        (meta.step_min_policy_version, meta.step_max_policy_version),
        (None, None),
    )

  def test_preserve_store_derived_fields_tunix_and_non_tunix_existing(
      self,
  ) -> None:
    existing = self._make_meta()
    existing.step_min_policy_version = 2
    existing.step_max_policy_version = 7

    target = self._make_meta()
    target._preserve_store_derived_fields(existing)
    self.assertEqual(
        (target.step_min_policy_version, target.step_max_policy_version), (2, 7)
    )

    # Non-Tunix existing metadata is a safe no-op leaving target bounds intact.
    base_existing = trajectory.TrajectoryMetadata(
        trajectory_id="t_hooks",
        agent=trajectory.Agent(name="test", version="1.0"),
    )
    target._preserve_store_derived_fields(base_existing)
    self.assertEqual(
        (target.step_min_policy_version, target.step_max_policy_version), (2, 7)
    )


if __name__ == "__main__":
  absltest.main()
