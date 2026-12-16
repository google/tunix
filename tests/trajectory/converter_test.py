# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for converter module."""

import dataclasses
import re
from typing import Any
from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.trajectory import converter
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types
from tunix.trajectory import trajectory_types_testing


class _AgentStepTestCase(parameterized.TestCase):
  """Base TestCase for `agent_types.Step` dataclass comparisons."""

  def assertStepEqual(
      self,
      actual: agent_types.Step,
      expected: agent_types.Step,
      msg: str | None = None,
  ) -> None:
    """Asserts that two `agent_types.Step` instances are equal."""
    self.assertIsInstance(actual, agent_types.Step, msg=msg)
    self.assertIsInstance(expected, agent_types.Step, msg=msg)
    for field in dataclasses.fields(actual):
      v1 = getattr(actual, field.name)
      v2 = getattr(expected, field.name)
      if isinstance(v1, np.ndarray) or isinstance(v2, np.ndarray):
        np.testing.assert_array_equal(
            v1, v2, err_msg=msg or f"Field '{field.name}' mismatch"
        )
      else:
        self.assertEqual(v1, v2, msg=msg or f"Field '{field.name}' mismatch")


class CreateAgentStepTest(trajectory_testing.TrajectoryTestCase):

  def test_create_agent_step_none_returns_none(self):
    step = converter.create_agent_step(None, tunix_step_id=0)
    self.assertIsNone(step)

  def test_create_agent_step_converts_all_fields(self):
    mock_agent_step = agent_types.Step(
        model_response="Calling bash tool",
        thought="I need to list files",
        action=agent_types.Action(
            action={"name": "bash", "arguments": {"command": "ls -la"}}
        ),
        assistant_tokens=np.array([101, 102]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.1, -0.2]),
        info={"trace_id": "123"},
    )

    agent_step = converter.create_agent_step(mock_agent_step, tunix_step_id=0)

    expected_step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Calling bash tool",
        reasoning_content="I need to list files",
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_1",
                function_name="bash",
                arguments={"command": "ls -la"},
            )
        ],
        metrics=trajectory_lib.Metrics(completion_tokens=2),
        assistant_tokens=mock_agent_step.assistant_tokens,
        assistant_masks=mock_agent_step.assistant_masks,
        logprobs=mock_agent_step.logprobs,
        extra={
            "trace_id": "123",
            "raw_action": {"name": "bash", "arguments": {"command": "ls -la"}},
        },
    )
    self.assertStepEqual(agent_step, expected_step)

  def test_create_agent_step_step_id_mapping(self):
    mock_agent_step = agent_types.Step(model_response="resp")
    agent_step = converter.create_agent_step(mock_agent_step, tunix_step_id=2)
    self.assertIsNotNone(agent_step)
    self.assertEqual(agent_step.step_id, 5)

  def test_create_agent_step_length_mismatch_raises_value_error(self):
    mock_rl_step = agent_types.Step(
        model_response="test",
        assistant_tokens=np.array([1, 2, 3]),
        logprobs=np.array([-0.1, -0.2]),
    )
    with self.assertRaises(ValueError):
      converter.create_agent_step(mock_rl_step, tunix_step_id=0)

  @parameterized.named_parameters(
      dict(
          testcase_name="int32_array",
          assistant_tokens=np.array([101, -102], dtype=np.int32),
          expected_count=2,
      ),
      dict(
          testcase_name="uint64_array",
          assistant_tokens=np.array([101, 2**64 - 1], dtype=np.uint64),
          expected_count=2,
      ),
      dict(
          testcase_name="int8_array",
          assistant_tokens=np.array([-128, 127], dtype=np.int8),
          expected_count=2,
      ),
      dict(
          testcase_name="uint8_array",
          assistant_tokens=np.array([0, 255], dtype=np.uint8),
          expected_count=2,
      ),
      dict(
          testcase_name="big_endian_int32_array",
          assistant_tokens=np.array([101, -102], dtype=">i4"),
          expected_count=2,
      ),
      dict(
          testcase_name="strided_int32_array",
          assistant_tokens=np.arange(6, dtype=np.int32)[::2],
          expected_count=3,
      ),
      dict(
          testcase_name="empty_int32_array",
          assistant_tokens=np.array([], dtype=np.int32),
          expected_count=0,
      ),
      dict(
          testcase_name="list",
          assistant_tokens=[101, 102],
          expected_count=2,
      ),
      dict(
          testcase_name="tuple_of_numpy_ints",
          assistant_tokens=(np.int64(101), np.int64(102)),
          expected_count=2,
      ),
  )
  def test_create_agent_step_records_completion_token_count_only(
      self, assistant_tokens: Any, expected_count: int
  ) -> None:
    """Verifies metrics carry only the token count, not the token arrays."""
    rl_step = agent_types.Step(
        model_response="resp", assistant_tokens=assistant_tokens
    )

    agent_step = converter.create_agent_step(rl_step, tunix_step_id=0)

    self.assertEqual(agent_step.metrics.completion_tokens, expected_count)
    self.assertIsNone(agent_step.metrics.completion_token_ids)
    self.assertIsNone(agent_step.metrics.logprobs)
    np.testing.assert_array_equal(agent_step.assistant_tokens, assistant_tokens)

  @parameterized.named_parameters(
      dict(
          testcase_name="float16_array",
          logprobs=np.array([-0.1, -np.inf, np.nan], dtype=np.float16),
          expected_logprobs=[float(np.float16(-0.1)), -np.inf, np.nan],
      ),
      dict(
          testcase_name="float32_array",
          logprobs=np.array([-0.1, -np.inf, np.nan], dtype=np.float32),
          expected_logprobs=[float(np.float32(-0.1)), -np.inf, np.nan],
      ),
      dict(
          testcase_name="float64_array",
          logprobs=np.array([-0.1, -np.inf, np.nan]),
          expected_logprobs=[-0.1, -np.inf, np.nan],
      ),
      dict(
          testcase_name="big_endian_float32_array",
          logprobs=np.array([-0.1, -np.inf], dtype=">f4"),
          expected_logprobs=[float(np.float32(-0.1)), -np.inf],
      ),
      dict(
          testcase_name="strided_float64_array",
          logprobs=np.array([-0.5, 9.0, -1.5, 9.0])[::2],
          expected_logprobs=[-0.5, -1.5],
      ),
      dict(
          testcase_name="empty_float32_array",
          logprobs=np.array([], dtype=np.float32),
          expected_logprobs=[],
      ),
      dict(
          testcase_name="int_array",
          logprobs=np.array([-1, 0]),
          expected_logprobs=[-1.0, 0.0],
      ),
      dict(
          testcase_name="list",
          logprobs=[-0.5, -1],
          expected_logprobs=[-0.5, -1.0],
      ),
  )
  def test_create_agent_step_keeps_logprobs_off_metrics(
      self, logprobs: Any, expected_logprobs: list[float]
  ) -> None:
    """Verifies logprobs stay on TunixAgentStep and are not copied to metrics."""
    rl_step = agent_types.Step(model_response="resp", logprobs=logprobs)

    agent_step = converter.create_agent_step(rl_step, tunix_step_id=0)

    # Without assistant_tokens there is no completion token count to record.
    self.assertIsNone(agent_step.metrics)
    np.testing.assert_array_equal(agent_step.logprobs, expected_logprobs)

  def test_create_agent_step_metrics_match_validated_metrics(self) -> None:
    """Verifies the unvalidated Metrics equals one built with validation."""
    rl_step = agent_types.Step(
        model_response="resp",
        assistant_tokens=np.array([101, 102], dtype=np.int32),
        logprobs=np.array([-0.5, -1.5], dtype=np.float32),
    )

    metrics = converter.create_agent_step(rl_step, tunix_step_id=0).metrics

    validated = trajectory_lib.Metrics.model_validate(metrics.model_dump())
    self.assertEqual(metrics, validated)
    self.assertEqual(metrics.model_fields_set, {"completion_tokens"})

  def test_create_agent_step_keeps_arrays_on_tunix_agent_step(self) -> None:
    """Verifies token and logprob arrays are stored once, on the agent step."""
    assistant_tokens = np.array([101, 102], dtype=np.int32)
    logprobs = np.array([-0.5, -1.5], dtype=np.float32)
    rl_step = agent_types.Step(
        model_response="resp",
        assistant_tokens=assistant_tokens,
        logprobs=logprobs,
    )

    agent_step = converter.create_agent_step(rl_step, tunix_step_id=0)

    self.assertIs(agent_step.assistant_tokens, assistant_tokens)
    self.assertIs(agent_step.logprobs, logprobs)
    self.assertEqual(agent_step.metrics.completion_tokens, 2)
    self.assertIsNone(agent_step.metrics.completion_token_ids)
    self.assertIsNone(agent_step.metrics.logprobs)

  def test_create_agent_step_multiple_tool_calls(self):
    mock_agent_step = agent_types.Step(
        model_response="Calling multiple tools",
        thought="I will invoke bash and python in sequence",
        action=agent_types.Action(
            action=[
                {
                    "id": "call_101",
                    "name": "bash",
                    "arguments": {"cmd": "pwd"},
                },
                {
                    "id": "call_102",
                    "name": "python",
                    "arguments": {"code": "print(42)"},
                },
            ]
        ),
    )
    agent_step = converter.create_agent_step(mock_agent_step, tunix_step_id=1)
    self.assertIsNotNone(agent_step)
    self.assertLen(agent_step.tool_calls, 2)
    self.assertEqual(agent_step.step_id, 3)
    self.assertEqual(agent_step.tool_calls[0].tool_call_id, "call_101")
    self.assertEqual(agent_step.tool_calls[0].function_name, "bash")
    self.assertEqual(agent_step.tool_calls[0].arguments, {"cmd": "pwd"})
    self.assertEqual(agent_step.tool_calls[1].tool_call_id, "call_102")
    self.assertEqual(agent_step.tool_calls[1].function_name, "python")
    self.assertEqual(agent_step.tool_calls[1].arguments, {"code": "print(42)"})

  def test_create_agent_step_with_policy_version(self):
    mock_agent_step = agent_types.Step(
        model_response="resp", info={"policy_version": 2}
    )
    agent_step = converter.create_agent_step(mock_agent_step, tunix_step_id=0)
    self.assertIsNotNone(agent_step)
    self.assertEqual(agent_step.policy_version, 2)

    # Explicit override takes precedence
    agent_step_override = converter.create_agent_step(
        mock_agent_step, tunix_step_id=0, policy_version=5
    )
    self.assertIsNotNone(agent_step_override)
    self.assertEqual(agent_step_override.policy_version, 5)

  @parameterized.parameters(0, 1, 5)
  def test_create_agent_step_preserves_and_roundtrips_policy_version(
      self, policy_version
  ):
    mock_agent_step = agent_types.Step(
        model_response="resp",
        info={"policy_version": policy_version},
    )
    agent_step = converter.create_agent_step(mock_agent_step, tunix_step_id=0)
    self.assertIsNotNone(agent_step)
    self.assertEqual(agent_step.policy_version, policy_version)

    # Verify roundtrip through to_tunix_step
    restored_step = converter.to_tunix_step(agent_step=agent_step)
    self.assertEqual(restored_step.info.get("policy_version"), policy_version)

  def _routed_trajectory(
      self,
      *,
      turn_1_start: int = 3,
      turn_1_num_context: int = 4,
  ) -> tuple[trajectory_types.TunixTrajectory, np.ndarray, np.ndarray]:
    """Builds a 2-turn MoE trajectory the way the collector records it.

    Prompt: 2 tokens. Turn 0: 3 assistant tokens (1 routed in turn 0, a 2-token
    tail routed in turn 1) + 2 env tokens. Turn 1: 2 assistant tokens (1 routed,
    the last one never prefilled).

    Args:
      turn_1_start: `prefill_start` recorded for turn 1.
      turn_1_num_context: `prefill_num_context` recorded for turn 1.

    Returns:
      The trajectory and the raw prefill arrays of turns 0 and 1.
    """
    rows = lambda start, n: np.arange(start, start + n * 4).reshape(n, 2, 2)
    prefill_0 = rows(0, 3)  # prompt (2) + turn 0 assistant (1)
    prefill_1 = rows(100, 5)  # turn 0 tail (2) + env (2) + turn 1 asst (1)
    step_0 = agent_types.Step(
        model_response="turn 0",
        observation="obs 0",
        assistant_tokens=np.array([10, 11, 12]),
        assistant_masks=np.array([1, 1, 1]),
        env_tokens=np.array([20, 21]),
        env_masks=np.array([0, 0]),
    )
    step_1 = agent_types.Step(
        model_response="turn 1",
        observation="obs 1",
        done=True,
        assistant_tokens=np.array([30, 31]),
        assistant_masks=np.array([1, 1]),
    )
    agent_step_0 = converter.create_agent_step(
        step_0,
        tunix_step_id=0,
        prefill_routed_experts=prefill_0,
        prefill_start=0,
        prefill_num_context=2,
    )
    agent_step_1 = converter.create_agent_step(
        step_1,
        tunix_step_id=1,
        prefill_routed_experts=prefill_1,
        prefill_start=turn_1_start,
        prefill_num_context=turn_1_num_context,
    )
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="traj_moe",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="SUCCEEDED",
        steps=[
            converter.create_task_step({"prompts": ["Solve MoE"]}),
            agent_step_0,
            converter.create_env_step(step_0, tunix_step_id=0),
            agent_step_1,
            converter.create_env_step(step_1, tunix_step_id=1),
        ],
    )
    return traj, prefill_0, prefill_1

  def test_create_agent_step_stores_raw_prefill_routed_experts(self):
    traj, prefill_0, prefill_1 = self._routed_trajectory()
    agent_step_0, agent_step_1 = traj.steps[1], traj.steps[3]
    np.testing.assert_array_equal(
        agent_step_0.prefill_routed_experts, prefill_0
    )
    self.assertEqual(agent_step_0.prefill_start, 0)
    self.assertEqual(agent_step_0.prefill_num_context, 2)
    np.testing.assert_array_equal(
        agent_step_1.prefill_routed_experts, prefill_1
    )
    self.assertEqual(agent_step_1.prefill_start, 3)
    self.assertEqual(agent_step_1.prefill_num_context, 4)

  def test_to_tunix_trajectory_splits_prefill_routed_experts(self):
    traj, prefill_0, prefill_1 = self._routed_trajectory()
    restored = converter.to_tunix_trajectory(traj.to_json_dict())
    np.testing.assert_array_equal(restored.prompt_routed_experts, prefill_0[:2])
    self.assertLen(restored.steps, 2)
    np.testing.assert_array_equal(
        restored.steps[0].assistant_routed_experts,
        np.concatenate([prefill_0[2:], prefill_1[:2]]),
    )
    np.testing.assert_array_equal(
        restored.steps[0].env_routed_experts, prefill_1[2:4]
    )
    # The last sampled token of the final turn was never prefilled.
    np.testing.assert_array_equal(
        restored.steps[1].assistant_routed_experts, prefill_1[4:]
    )
    self.assertIsNone(restored.steps[1].env_routed_experts)

  @parameterized.named_parameters(
      dict(
          testcase_name="uint8_3d",
          trailing_shape=(2, 4),
      ),
      dict(
          testcase_name="uint10_4d",
          trailing_shape=(2, 1, 5),
      ),
      dict(
          testcase_name="uint10_4d_non_div4_k6",
          trailing_shape=(2, 1, 8),
      ),
      dict(
          testcase_name="uint10_4d_non_div4_k10",
          trailing_shape=(2, 1, 13),
      ),
  )
  def test_to_tunix_trajectory_splits_compact_uint8_prefill_routed_experts(
      self, trailing_shape
  ):
    traj, _, _ = self._routed_trajectory()
    n_tail = int(np.prod(trailing_shape))
    prefill_0 = np.arange(3 * n_tail, dtype=np.uint8).reshape(
        (3,) + trailing_shape
    )
    prefill_1 = np.arange(3 * n_tail, 8 * n_tail, dtype=np.uint8).reshape(
        (5,) + trailing_shape
    )
    traj.steps[1].prefill_routed_experts = prefill_0
    traj.steps[3].prefill_routed_experts = prefill_1

    restored = converter.to_tunix_trajectory(traj.to_json_dict())
    self.assertEqual(restored.prompt_routed_experts.dtype, np.uint8)
    np.testing.assert_array_equal(restored.prompt_routed_experts, prefill_0[:2])
    np.testing.assert_array_equal(
        restored.steps[0].assistant_routed_experts,
        np.concatenate([prefill_0[2:], prefill_1[:2]], axis=0),
    )
    np.testing.assert_array_equal(
        restored.steps[0].env_routed_experts, prefill_1[2:4]
    )
    np.testing.assert_array_equal(
        restored.steps[1].assistant_routed_experts, prefill_1[4:]
    )

  def test_to_tunix_trajectory_normalizes_mixed_tier_non_div4_topk(self):
    from tunix.rl.common import packing  # pylint: disable=g-import-not-at-top

    traj, _, _ = self._routed_trajectory()
    raw_0 = np.arange(3 * 2 * 10, dtype=np.int16).reshape(3, 2, 10) % 200
    raw_0[0, 0, -1] = -1
    raw_1 = (
        np.arange(5 * 2 * 10, dtype=np.int16).reshape(5, 2, 10) + 260
    ) % 512
    raw_1[-1, -1, 0] = -1
    # Turn 0 fits in uint8 (3, 2, 10); Turn 1 requires uint10 (5, 2, 1, 13).
    enc_0 = packing.encode_routed_experts(raw_0, mode="auto", batched=False)
    enc_1 = packing.encode_routed_experts(raw_1, mode="auto", batched=False)
    self.assertEqual(enc_0.shape, (3, 2, 10))
    self.assertEqual(enc_1.shape, (5, 2, 1, 13))
    traj.steps[1].prefill_routed_experts = enc_0
    traj.steps[3].prefill_routed_experts = enc_1

    restored = converter.to_tunix_trajectory(traj.to_json_dict())
    self.assertEqual(restored.prompt_routed_experts.shape, (2, 2, 1, 13))
    self.assertEqual(
        restored.steps[0].assistant_routed_experts.shape, (3, 2, 1, 13)
    )
    self.assertEqual(restored.steps[0].env_routed_experts.shape, (2, 2, 1, 13))
    self.assertEqual(
        restored.steps[1].assistant_routed_experts.shape, (1, 2, 1, 13)
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(
            restored.prompt_routed_experts, batched=False
        ),
        raw_0[:2],
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(
            restored.steps[0].assistant_routed_experts, batched=False
        ),
        np.concatenate([raw_0[2:], raw_1[:2]], axis=0),
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(
            restored.steps[0].env_routed_experts, batched=False
        ),
        raw_1[2:4],
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(
            restored.steps[1].assistant_routed_experts, batched=False
        ),
        raw_1[4:],
    )

  def test_to_tunix_trajectory_truncated_to_previous_turn_splits_prefix_cleanly(
      self,
  ):
    traj, prefill_0, _ = self._routed_trajectory()
    traj.steps = traj.steps[:3]
    restored = converter.to_tunix_trajectory(traj.to_json_dict())
    np.testing.assert_array_equal(restored.prompt_routed_experts, prefill_0[:2])
    self.assertLen(restored.steps, 1)
    np.testing.assert_array_equal(
        restored.steps[0].assistant_routed_experts, prefill_0[2:]
    )
    self.assertIsNone(restored.steps[0].env_routed_experts)

  def test_to_tunix_trajectory_without_routing_leaves_fields_unset(self):
    traj, _, _ = self._routed_trajectory()
    for step in (traj.steps[1], traj.steps[3]):
      step.prefill_routed_experts = None
      step.prefill_start = None
      step.prefill_num_context = None
    restored = converter.to_tunix_trajectory(traj)
    self.assertIsNone(restored.prompt_routed_experts)
    for step in restored.steps:
      self.assertIsNone(step.assistant_routed_experts)
      self.assertIsNone(step.env_routed_experts)

  def test_to_tunix_trajectory_rejects_inconsistent_prefill_routing(self):
    for kwargs, error in (
        (dict(turn_1_start=4), "not contiguous"),
        (dict(turn_1_num_context=1), "smaller than"),
        (dict(turn_1_num_context=3), "routed rows"),
    ):
      with self.subTest(error=error):
        traj, _, _ = self._routed_trajectory(**kwargs)
        with self.assertRaisesRegex(ValueError, error):
          converter.to_tunix_trajectory(traj)

    with self.subTest(error="missing prefill routing"):
      traj, _, _ = self._routed_trajectory()
      traj.steps[3].prefill_routed_experts = None
      traj.steps[3].prefill_start = None
      traj.steps[3].prefill_num_context = None
      with self.assertRaisesRegex(ValueError, "missing prefill routing"):
        converter.to_tunix_trajectory(traj)

    with self.subTest(error="routed prefix rows"):
      traj, _, _ = self._routed_trajectory()
      traj.steps[3].assistant_tokens = np.array([], dtype=np.int32)
      with self.assertRaisesRegex(ValueError, "routed prefix rows"):
        converter.to_tunix_trajectory(traj)


class CreateEnvStepTest(trajectory_testing.TrajectoryTestCase):

  def test_create_env_step_none_returns_none(self):
    step = converter.create_env_step(None, tunix_step_id=0)
    self.assertIsNone(step)

  def test_create_env_step_converts_all_fields(self):
    mock_env_step = agent_types.Step(
        observation="file1.txt\nfile2.txt",
        reward=1.0,
        done=False,
        env_tokens=np.array([201]),
        env_masks=np.array([1]),
        info={"env_meta": "test_env"},
    )

    env_step = converter.create_env_step(mock_env_step, tunix_step_id=0)

    expected_step = trajectory_types.TunixEnvStep(
        step_id=2,
        source=trajectory_lib.Source.SYSTEM,
        message="file1.txt\nfile2.txt",
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(content="file1.txt\nfile2.txt")
            ]
        ),
        reward=1.0,
        done=False,
        env_tokens=mock_env_step.env_tokens,
        env_masks=mock_env_step.env_masks,
        extra={"env_meta": "test_env"},
    )
    self.assertStepEqual(env_step, expected_step)

  def test_create_env_step_step_id_mapping(self):
    mock_env_step = agent_types.Step(observation="obs")
    env_step = converter.create_env_step(mock_env_step, tunix_step_id=2)
    self.assertIsNotNone(env_step)
    self.assertEqual(env_step.step_id, 6)

  def test_create_env_step_list_observation(self):
    mock_env_step = agent_types.Step(
        observation=["file1.txt", "file2.txt"],
        reward=1.0,
        done=False,
    )

    env_step = converter.create_env_step(mock_env_step, tunix_step_id=0)

    expected_step = trajectory_types.TunixEnvStep(
        step_id=2,
        source=trajectory_lib.Source.SYSTEM,
        message="['file1.txt', 'file2.txt']",
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(content="file1.txt"),
                trajectory_lib.ObservationResult(content="file2.txt"),
            ]
        ),
        reward=1.0,
        done=False,
    )
    self.assertStepEqual(env_step, expected_step)

  def test_create_env_step_none_observation(self):
    mock_env_step = agent_types.Step(
        observation=None,
        reward=0.5,
        done=True,
    )

    env_step = converter.create_env_step(mock_env_step, tunix_step_id=0)

    expected_step = trajectory_types.TunixEnvStep(
        step_id=2,
        source=trajectory_lib.Source.SYSTEM,
        message="",
        observation=None,
        reward=0.5,
        done=True,
    )
    self.assertStepEqual(env_step, expected_step)


class CreateTaskStepTest(parameterized.TestCase):

  def test_create_task_step_none_returns_none(self):
    step = converter.create_task_step(None)
    self.assertIsNone(step)

  def test_create_task_step_empty_string_returns_none(self):
    step = converter.create_task_step("")
    self.assertIsNone(step)

  def test_create_task_step_string_prompt(self):
    step = converter.create_task_step("Solve 2+2")
    self.assertIsNotNone(step)
    self.assertEqual(step.step_id, 0)
    self.assertEqual(step.source, trajectory_lib.Source.USER)
    self.assertEqual(step.message, "Solve 2+2")

  def test_create_task_step_dict_with_prompts_list(self):
    step = converter.create_task_step({"prompts": ["What is the capital?"]})
    self.assertIsNotNone(step)
    self.assertEqual(step.step_id, 0)
    self.assertEqual(step.source, trajectory_lib.Source.USER)
    self.assertEqual(step.message, "What is the capital?")

  def test_create_task_step_dict_with_prompts_string(self):
    step = converter.create_task_step({"prompts": "What is the capital?"})
    self.assertIsNotNone(step)
    self.assertEqual(step.step_id, 0)
    self.assertEqual(step.source, trajectory_lib.Source.USER)
    self.assertEqual(step.message, "What is the capital?")

  def test_create_task_step_dict_empty_prompts_returns_none(self):
    step = converter.create_task_step({"prompts": []})
    self.assertIsNone(step)


class ToTunixStepTest(_AgentStepTestCase):

  def test_to_tunix_step_none_returns_empty_step(self):
    dto_step = converter.to_tunix_step(None, None)
    self.assertStepEqual(dto_step, agent_types.Step())

  def test_to_tunix_step_only_agent_step_passed(self):
    agent_traj_step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Calling search",
        reasoning_content="Search query planning",
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_1",
                function_name="search",
                arguments={"query": "tunix"},
            )
        ],
        metrics=trajectory_lib.Metrics(
            completion_tokens=2,
            completion_token_ids=[10, 20],
            logprobs=[-0.5, -0.3],
        ),
        extra={"trace_id": "agent_only_trace"},
    )

    dto_step = converter.to_tunix_step(
        agent_step=agent_traj_step, env_step=None
    )

    expected_step = agent_types.Step(
        model_response="Calling search",
        thought="Search query planning",
        action=agent_types.Action(
            action={
                "id": "call_1",
                "name": "search",
                "arguments": {"query": "tunix"},
            }
        ),
        assistant_tokens=np.array([10, 20]),
        logprobs=np.array([-0.5, -0.3]),
        info={"trace_id": "agent_only_trace"},
    )
    self.assertStepEqual(dto_step, expected_step)

  def test_to_tunix_step_only_env_step_passed(self):
    env_traj_step = trajectory_types.TunixEnvStep(
        step_id=2,
        source=trajectory_lib.Source.SYSTEM,
        message="Search completed successfully",
        observation=trajectory_lib.Observation(
            results=[
                trajectory_lib.ObservationResult(
                    content="Search completed successfully"
                )
            ]
        ),
        reward=1.0,
        done=True,
        env_tokens=[201, 202],
        env_masks=[1, 1],
        extra={"env_meta": "meta_val"},
    )

    dto_step = converter.to_tunix_step(agent_step=None, env_step=env_traj_step)

    expected_step = agent_types.Step(
        observation="Search completed successfully",
        reward=1.0,
        done=True,
        env_tokens=np.array([201, 202]),
        env_masks=np.array([1, 1]),
        info={"env_meta": "meta_val"},
    )
    self.assertStepEqual(dto_step, expected_step)

  def test_to_tunix_step_both_passed(self):
    agent_traj_step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Calling search",
        reasoning_content="Search query planning",
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_1",
                function_name="search",
                arguments={"query": "tunix"},
            )
        ],
        metrics=trajectory_lib.Metrics(
            completion_tokens=2,
            completion_token_ids=[10, 20],
            logprobs=[-0.5, -0.3],
        ),
        extra={"session_id": "sess_1"},
    )
    env_traj_step = trajectory_types.TunixEnvStep(
        step_id=2,
        source=trajectory_lib.Source.SYSTEM,
        message="search result",
        observation=trajectory_lib.Observation(
            results=[trajectory_lib.ObservationResult(content="search result")]
        ),
        reward=0.8,
        done=False,
        env_tokens=[99],
    )

    dto_step = converter.to_tunix_step(
        agent_step=agent_traj_step, env_step=env_traj_step
    )

    expected_step = agent_types.Step(
        model_response="Calling search",
        thought="Search query planning",
        action=agent_types.Action(
            action={
                "id": "call_1",
                "name": "search",
                "arguments": {"query": "tunix"},
            }
        ),
        observation="search result",
        reward=0.8,
        done=False,
        assistant_tokens=np.array([10, 20]),
        logprobs=np.array([-0.5, -0.3]),
        env_tokens=np.array([99]),
        info={"session_id": "sess_1"},
    )
    self.assertStepEqual(dto_step, expected_step)

  def test_roundtrip_step_conversion(self):
    mock_agent_step = agent_types.Step(
        model_response="Write code",
        thought="Plan the implementation",
        action=agent_types.Action(
            action={
                "id": "call_1",
                "name": "edit",
                "arguments": {"path": "main.py"},
            }
        ),
        assistant_tokens=np.array([5, 6]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.05, -0.01]),
        info={"session_id": "sess_123"},
    )
    mock_env_step = agent_types.Step(
        observation="File saved successfully",
        reward=1.0,
        done=True,
        env_tokens=np.array([42]),
        env_masks=np.array([1]),
    )

    agent_traj_step = converter.create_agent_step(
        mock_agent_step, tunix_step_id=0
    )
    env_traj_step = converter.create_env_step(mock_env_step, tunix_step_id=0)

    restored_step = converter.to_tunix_step(
        agent_step=agent_traj_step, env_step=env_traj_step
    )

    expected_step = agent_types.Step(
        model_response="Write code",
        thought="Plan the implementation",
        action=agent_types.Action(
            action={
                "id": "call_1",
                "name": "edit",
                "arguments": {"path": "main.py"},
            }
        ),
        observation="File saved successfully",
        reward=1.0,
        done=True,
        assistant_tokens=np.array([5, 6]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.05, -0.01]),
        env_tokens=np.array([42]),
        env_masks=np.array([1]),
        info={"session_id": "sess_123"},
    )
    self.assertStepEqual(restored_step, expected_step)

  def test_to_tunix_step_multiple_tool_calls(self):
    agent_traj_step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Calling multiple tools",
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_custom_1",
                function_name="read_file",
                arguments={"path": "a.txt"},
            ),
            trajectory_lib.ToolCall(
                tool_call_id="call_custom_2",
                function_name="write_file",
                arguments={"path": "b.txt", "content": "data"},
            ),
        ],
    )

    dto_step = converter.to_tunix_step(agent_step=agent_traj_step)

    expected_step = agent_types.Step(
        model_response="Calling multiple tools",
        action=agent_types.Action(
            action=[
                {
                    "id": "call_custom_1",
                    "name": "read_file",
                    "arguments": {"path": "a.txt"},
                },
                {
                    "id": "call_custom_2",
                    "name": "write_file",
                    "arguments": {"path": "b.txt", "content": "data"},
                },
            ]
        ),
    )
    self.assertStepEqual(dto_step, expected_step)

  def test_roundtrip_step_conversion_multiple_tool_calls(self):
    mock_agent_step = agent_types.Step(
        model_response="Execute tools",
        thought="Plan execution",
        action=agent_types.Action(
            action=[
                {
                    "id": "call_custom_1",
                    "name": "read_file",
                    "arguments": {"path": "a.txt"},
                },
                {
                    "id": "call_custom_2",
                    "name": "write_file",
                    "arguments": {"path": "b.txt", "content": "hello"},
                },
            ]
        ),
    )

    agent_traj_step = converter.create_agent_step(
        mock_agent_step, tunix_step_id=0
    )
    restored_step = converter.to_tunix_step(agent_step=agent_traj_step)

    self.assertStepEqual(restored_step, mock_agent_step)

  def test_roundtrip_openai_format(self):
    raw_action = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "search",
            "arguments": {"query": "tunix"},
        },
    }
    mock_agent_step = agent_types.Step(
        model_response="Calling search",
        action=agent_types.Action(action=raw_action),
    )
    agent_traj_step = converter.create_agent_step(
        mock_agent_step, tunix_step_id=0
    )
    self.assertIsNotNone(agent_traj_step.tool_calls)
    self.assertEqual(agent_traj_step.tool_calls[0].tool_call_id, "call_1")
    self.assertEqual(agent_traj_step.tool_calls[0].function_name, "search")
    self.assertEqual(
        agent_traj_step.tool_calls[0].arguments, {"query": "tunix"}
    )
    self.assertEqual(agent_traj_step.extra["raw_action"], raw_action)
    restored_step = converter.to_tunix_step(agent_step=agent_traj_step)
    self.assertStepEqual(restored_step, mock_agent_step)

  def test_roundtrip_anthropic_format(self):
    raw_action = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "weather",
        "input": {"city": "Paris"},
    }
    mock_agent_step = agent_types.Step(
        model_response="Calling weather",
        action=agent_types.Action(action=raw_action),
    )
    agent_traj_step = converter.create_agent_step(
        mock_agent_step, tunix_step_id=0
    )
    self.assertIsNotNone(agent_traj_step.tool_calls)
    self.assertEqual(agent_traj_step.tool_calls[0].tool_call_id, "toolu_1")
    self.assertEqual(agent_traj_step.tool_calls[0].function_name, "weather")
    self.assertEqual(agent_traj_step.tool_calls[0].arguments, {"city": "Paris"})
    self.assertEqual(agent_traj_step.extra["raw_action"], raw_action)
    restored_step = converter.to_tunix_step(agent_step=agent_traj_step)
    self.assertStepEqual(restored_step, mock_agent_step)

  def test_roundtrip_xml_action(self):
    raw_action = (
        "<function=file_editor>\n"
        "<parameter=command>view</parameter>\n"
        "<parameter=path>main.py</parameter>\n"
        "</function>"
    )
    mock_agent_step = agent_types.Step(
        model_response="Calling editor",
        action=agent_types.Action(action=raw_action),
    )
    agent_traj_step = converter.create_agent_step(
        mock_agent_step, tunix_step_id=0
    )
    self.assertIsNotNone(agent_traj_step.tool_calls)
    self.assertEqual(agent_traj_step.tool_calls[0].function_name, "file_editor")
    self.assertEqual(
        agent_traj_step.tool_calls[0].arguments,
        {"command": "view", "path": "main.py"},
    )
    self.assertEqual(agent_traj_step.extra["raw_action"], raw_action)
    restored_step = converter.to_tunix_step(agent_step=agent_traj_step)
    self.assertStepEqual(restored_step, mock_agent_step)

  def test_roundtrip_non_tool_actions(self):
    non_tool_payloads = [
        0,
        1,
        42,
        3.14,
        True,
        False,
        "I will now think about how to answer...",
        np.array([1, 2, 3]),
        {"not_a_tool": "just a dictionary payload", "count": 5},
    ]
    for raw_action in non_tool_payloads:
      mock_step = agent_types.Step(
          model_response="Non-tool step",
          action=agent_types.Action(action=raw_action),
      )
      agent_traj_step = converter.create_agent_step(mock_step, tunix_step_id=0)
      self.assertIn("raw_action", agent_traj_step.extra)
      restored_step = converter.to_tunix_step(agent_step=agent_traj_step)
      if isinstance(raw_action, np.ndarray):
        np.testing.assert_array_equal(restored_step.action.action, raw_action)
        self.assertEqual(restored_step.model_response, mock_step.model_response)
      else:
        self.assertStepEqual(restored_step, mock_step)

  def test_roundtrip_custom_dataclass_action(self):
    @dataclasses.dataclass
    class CustomCommand:
      tool: str
      payload: dict[str, Any]

      def __eq__(self, other):
        return (
            isinstance(other, CustomCommand)
            and self.tool == other.tool
            and self.payload == other.payload
        )

    cmd = CustomCommand(tool="shell", payload={"cmd": "whoami"})
    mock_agent_step = agent_types.Step(
        model_response="Run command",
        action=agent_types.Action(action=cmd),
    )
    agent_traj_step = converter.create_agent_step(
        mock_agent_step, tunix_step_id=0
    )
    self.assertIs(agent_traj_step.extra["raw_action"], cmd)
    restored_step = converter.to_tunix_step(agent_step=agent_traj_step)
    self.assertStepEqual(restored_step, mock_agent_step)
    self.assertIsInstance(restored_step.action.action, CustomCommand)

  def test_to_tunix_step_fallback_to_tool_calls_when_raw_action_absent(self):
    agent_traj_step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Calling search",
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="call_99",
                function_name="search",
                arguments={"q": "tunix"},
            )
        ],
        extra={"custom_tag": "external_source"},
    )
    dto_step = converter.to_tunix_step(agent_step=agent_traj_step)
    self.assertIsNotNone(dto_step.action)
    self.assertEqual(
        dto_step.action,
        agent_types.Action(
            action={
                "id": "call_99",
                "name": "search",
                "arguments": {"q": "tunix"},
            }
        ),
    )
    self.assertEqual(dto_step.info, {"custom_tag": "external_source"})

  def test_to_tunix_step_fallback_multiple_tool_calls_when_raw_action_absent(
      self,
  ):
    agent_traj_step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="Calling tools",
        tool_calls=[
            trajectory_lib.ToolCall(
                tool_call_id="c1",
                function_name="fn1",
                arguments={"a": 1},
            ),
            trajectory_lib.ToolCall(
                tool_call_id="c2",
                function_name="fn2",
                arguments={"b": 2},
            ),
        ],
    )
    dto_step = converter.to_tunix_step(agent_step=agent_traj_step)
    self.assertIsNotNone(dto_step.action)
    self.assertEqual(
        dto_step.action,
        agent_types.Action(
            action=[
                {"id": "c1", "name": "fn1", "arguments": {"a": 1}},
                {"id": "c2", "name": "fn2", "arguments": {"b": 2}},
            ]
        ),
    )

  def test_to_tunix_step_env_step_raw_action_excluded_from_info(self):
    agent_step = trajectory_types.TunixAgentStep(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="agent msg",
        extra={"raw_action": "agent_action", "other_agent_info": "ok"},
    )
    env_step = trajectory_types.TunixEnvStep(
        step_id=2,
        source=trajectory_lib.Source.SYSTEM,
        message="env msg",
        extra={"raw_action": "env_action", "other_env_info": "ok"},
    )
    dto_step = converter.to_tunix_step(agent_step=agent_step, env_step=env_step)
    self.assertEqual(dto_step.action, agent_types.Action(action="agent_action"))
    self.assertEqual(
        dto_step.info, {"other_agent_info": "ok", "other_env_info": "ok"}
    )
    self.assertNotIn("raw_action", dto_step.info)
    self.assertNotIn("action", dto_step.info)

  def test_roundtrip_falsy_raw_actions(self):
    falsy_actions = [0, False, "", [], {}]
    for falsy in falsy_actions:
      orig_step = agent_types.Step(
          model_response="resp",
          action=agent_types.Action(action=falsy),
      )
      agent_step = converter.create_agent_step(orig_step, tunix_step_id=0)
      self.assertIn("raw_action", agent_step.extra)
      self.assertEqual(agent_step.extra["raw_action"], falsy)
      restored = converter.to_tunix_step(agent_step=agent_step)
      self.assertStepEqual(restored, orig_step)


class ToTunixTrajectoryTest(_AgentStepTestCase):

  def test_to_tunix_trajectory_empty(self):
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="empty_t",
        agent=trajectory_lib.Agent(name="test_agent", version="1.0"),
        steps=[],
    )
    tunix_traj = converter.to_tunix_trajectory(traj)
    self.assertIsNone(tunix_traj.task)
    self.assertEmpty(tunix_traj.steps)
    self.assertEqual(tunix_traj.reward, 0.0)
    self.assertEqual(tunix_traj.status, agent_types.TrajectoryStatus.RUNNING)

  def test_to_tunix_trajectory_with_task_and_paired_steps(self):
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="t1",
        agent=trajectory_lib.Agent(name="test_agent", version="1.0"),
        total_reward=2.5,
        status="SUCCEEDED",
        steps=[
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message="Calculate 3+4",
            ),
            trajectory_types.TunixAgentStep(
                step_id=1,
                source=trajectory_lib.Source.AGENT,
                message="7",
                reasoning_content="Simple addition",
            ),
            trajectory_types.TunixEnvStep(
                step_id=2,
                source=trajectory_lib.Source.SYSTEM,
                message="Correct",
                reward=2.5,
                done=True,
            ),
        ],
        env_time={"env_step": 0.05},
        reward_time={"reward_eval": 0.01},
    )
    tunix_traj = converter.to_tunix_trajectory(traj)
    self.assertEqual(tunix_traj.task, {"prompts": ["Calculate 3+4"]})
    self.assertLen(tunix_traj.steps, 1)
    self.assertEqual(tunix_traj.steps[0].model_response, "7")
    self.assertEqual(tunix_traj.steps[0].thought, "Simple addition")
    self.assertEqual(tunix_traj.steps[0].observation, "Correct")
    self.assertEqual(tunix_traj.steps[0].reward, 2.5)
    self.assertTrue(tunix_traj.steps[0].done)
    self.assertEqual(tunix_traj.reward, 2.5)
    self.assertEqual(tunix_traj.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertEqual(tunix_traj.env_time, {"env_step": 0.05})
    self.assertEqual(tunix_traj.reward_time, {"reward_eval": 0.01})
    # Step 0 without env_tokens leaves prompt_tokens and prompt_length at their
    # defaults.
    self.assertEmpty(tunix_traj.prompt_tokens)
    self.assertIsNone(tunix_traj.prompt_length)
    self.assertIsNone(tunix_traj.masked_out)

  def test_to_tunix_trajectory_rehydrates_prompt_tokens_and_masked_out(self):
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="t_prompt_ids",
        agent=trajectory_lib.Agent(name="test_agent", version="1.0"),
        masked_out=True,
        steps=[
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message="Calculate 3+4",
                env_tokens=np.array([5, 100, 101]),
            ),
        ],
    )
    # Round-trip through JSON to cover the store's serialized form.
    tunix_traj = converter.to_tunix_trajectory(traj.to_json_dict())
    np.testing.assert_array_equal(tunix_traj.prompt_tokens, [5, 100, 101])
    self.assertEqual(tunix_traj.prompt_length, 3)
    self.assertTrue(tunix_traj.masked_out)
    traj_dict = tunix_traj.to_dict()
    np.testing.assert_array_equal(traj_dict["prompt_tokens"], [5, 100, 101])
    self.assertEqual(traj_dict["prompt_length"], 3)

  def test_to_tunix_trajectory_from_dict(self):
    traj_dict = {
        "trajectory_id": "dict_traj",
        "agent": {"name": "test_agent", "version": "1.0"},
        "total_reward": 1.0,
        "status": "FAILED",
        "steps": [
            {
                "step_id": 0,
                "source": "user",
                "message": "Task from dict",
            },
            {
                "step_id": 1,
                "source": "agent",
                "message": "response",
            },
        ],
    }
    tunix_traj = converter.to_tunix_trajectory(traj_dict)
    self.assertEqual(tunix_traj.task, {"prompts": ["Task from dict"]})
    self.assertLen(tunix_traj.steps, 1)
    self.assertEqual(tunix_traj.steps[0].model_response, "response")
    self.assertEqual(tunix_traj.reward, 1.0)
    self.assertEqual(tunix_traj.status, agent_types.TrajectoryStatus.FAILED)

  @parameterized.named_parameters(
      (status.name.lower(), status) for status in agent_types.TrajectoryStatus
  )
  def test_to_tunix_trajectory_restores_stated_status(
      self, status: agent_types.TrajectoryStatus
  ) -> None:
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="status_t",
        agent=trajectory_lib.Agent(name="test_agent", version="1.0"),
        status=status.name,
        steps=[],
    )

    tunix_traj = converter.to_tunix_trajectory(traj)

    self.assertEqual(tunix_traj.status, status)

  @parameterized.named_parameters(
      ("schema_status_name", "COMPLETED"),
      ("lowercase_name", "succeeded"),
      ("unknown_name", "NOT_A_STATUS"),
      ("non_member_attribute", "mro"),
  )
  def test_to_tunix_trajectory_with_unrecognized_status_raises_value_error(
      self, status: str
  ) -> None:
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="bad_status_t",
        agent=trajectory_lib.Agent(name="test_agent", version="1.0"),
        status=status,
        steps=[],
    )

    with self.assertRaisesRegex(
        ValueError, f"Unrecognized trajectory status '{re.escape(status)}'"
    ):
      converter.to_tunix_trajectory(traj)

  def test_roundtrip_trajectory_full_with_json_dict_and_hybrid_action(self):
    orig_rl_step = agent_types.Step(
        model_response="Querying DB",
        thought="I will query the database",
        action=agent_types.Action(
            action={"query": "SELECT * FROM users", "limit": 10}
        ),
        observation="Found 10 rows",
        reward=1.0,
        done=True,
        mc_return=1.0,
        info={"session": "test_session_123"},
    )
    agent_step = converter.create_agent_step(orig_rl_step, tunix_step_id=0)
    env_step = converter.create_env_step(orig_rl_step, tunix_step_id=0)
    user_step = converter.create_task_step("Find users")

    traj = trajectory_types.TunixTrajectory(
        trajectory_id="roundtrip_traj_1",
        agent=trajectory_lib.Agent(name="db_agent", version="1.0"),
        total_reward=1.0,
        status="SUCCEEDED",
        steps=[user_step, agent_step, env_step],
    )
    json_dict = traj.to_json_dict()
    restored_tunix_traj = converter.to_tunix_trajectory(json_dict)

    self.assertEqual(restored_tunix_traj.task, {"prompts": ["Find users"]})
    self.assertLen(restored_tunix_traj.steps, 1)
    self.assertStepEqual(restored_tunix_traj.steps[0], orig_rl_step)

  def test_deepswe_guarded_env_steps(self):
    guard_obs = (
        "[ACTION GUARD] This exact action just failed. Repeating it will"
        " produce the same result.\nPlease try a DIFFERENT approach:\n- View"
        " the file around the relevant lines with a specific view_range"
    )
    guard_info = {
        "guard_blocked": True,
        "guard_reason": "repeated_failure",
    }
    mock_env_step = agent_types.Step(
        observation=guard_obs,
        reward=0.0,
        done=False,
        info=guard_info,
    )
    env_step = converter.create_env_step(mock_env_step, tunix_step_id=0)
    self.assertIsNotNone(env_step)
    self.assertEqual(env_step.message, guard_obs)
    self.assertEqual(env_step.observation.results[0].content, guard_obs)
    self.assertEqual(env_step.reward, 0.0)
    self.assertFalse(env_step.done)
    self.assertEqual(env_step.extra, guard_info)

    restored_env_step = converter.to_tunix_step(env_step=env_step)
    self.assertStepEqual(restored_env_step, mock_env_step)

  def test_deepswe_token_warning_injection_step(self):
    token_warning_obs = (
        "Execution output of [execute_bash]:\nTests passed.\n"
        "\nYou are running out of tokens. Stop exploring now. Do not call"
        " file_editor, str_replace_editor, search, execute_bash, or any view"
        " command again. You must immediately submit using the final tool."
        " Output exactly this XML and nothing else:\n"
        "<function=finish>\n"
        "<parameter=command>submit</parameter>\n"
        "<parameter=result>FINAL_RESULT</parameter>\n"
        "</function>\n"
    )
    mock_env_step = agent_types.Step(
        observation=token_warning_obs,
        reward=0.0,
        done=False,
        info={"cur_tokens": 28500, "max_steps": 30},
    )
    env_traj_step = converter.create_env_step(mock_env_step, tunix_step_id=0)
    self.assertIsNotNone(env_traj_step)
    self.assertEqual(env_traj_step.message, token_warning_obs)
    self.assertEqual(env_traj_step.extra["cur_tokens"], 28500)

    restored = converter.to_tunix_step(env_step=env_traj_step)
    self.assertStepEqual(restored, mock_env_step)

  def test_deepswe_full_multi_turn_trajectory_roundtrip_lossless(self):
    task_prompt = (
        "Consider the following github issue:\n"
        "<github_issue>\n"
        "sympy.tensor.array.ImmutableDenseNDimArray equality fails for nested"
        " arrays\n"
        "</github_issue>\n"
        "Can you help me implement the necessary changes?"
    )

    turn1_thought = "Let's search for ImmutableDenseNDimArray in the codebase."
    turn1_action_xml = (
        "<function=search>\n"
        "  <parameter=search_term>class"
        " ImmutableDenseNDimArray</parameter>\n"
        "  <parameter=path>/testbed/sympy/tensor</parameter>\n"
        "</function>"
    )
    turn1_step = agent_types.Step(
        model_response=f"{turn1_thought}\n\n{turn1_action_xml}",
        thought=turn1_thought,
        action=agent_types.Action(action=turn1_action_xml),
        observation=(
            "Matches found in:\n"
            "/testbed/sympy/tensor/array/dense_ndim_array.py: line 42"
        ),
        reward=0.0,
        done=False,
        mc_return=1.0,
        info={"step": 1},
    )

    turn2_thought = "Let's view the implementation of ImmutableDenseNDimArray."
    turn2_action_xml = (
        "<function=file_editor>\n  <parameter=command>view</parameter>\n "
        " <parameter=path>/testbed/sympy/tensor/array/dense_ndim_array.py</parameter>\n"
        "  <parameter=view_range>[40, 60]</parameter>\n "
        " <parameter=concise>False</parameter>\n</function>"
    )
    turn2_step = agent_types.Step(
        model_response=f"{turn2_thought}\n\n{turn2_action_xml}",
        thought=turn2_thought,
        action=agent_types.Action(action=turn2_action_xml),
        observation=(
            "40: class ImmutableDenseNDimArray(DenseNDimArray):\n41:    "
            " def __eq__(self, other):\n42:         return False\n"
        ),
        reward=0.0,
        done=False,
        mc_return=1.0,
        info={"step": 2},
    )

    turn3_thought = "Let's fix the equality method using str_replace."
    turn3_action_xml = (
        "<function=file_editor>\n  <parameter=command>str_replace</parameter>\n"
        "  <parameter=path>/testbed/sympy/tensor/array/dense_ndim_array.py</parameter>\n"
        "  <parameter=old_str>    def __eq__(self, other):\n        return"
        " False</parameter>\n  <parameter=new_str>    def __eq__(self,"
        " other):\n        return self._array =="
        " other._array</parameter>\n</function>"
    )
    turn3_step = agent_types.Step(
        model_response=f"{turn3_thought}\n\n{turn3_action_xml}",
        thought=turn3_thought,
        action=agent_types.Action(action=turn3_action_xml),
        observation=(
            "The file /testbed/sympy/tensor/array/dense_ndim_array.py has been"
            " edited."
        ),
        reward=0.0,
        done=False,
        mc_return=1.0,
        info={"step": 3},
    )

    turn4_thought = "Let's run the test suite to verify our fix."
    turn4_action_xml = (
        "<function=execute_bash>\n"
        "  <parameter=cmd>pytest"
        " sympy/tensor/array/tests/test_ndim_array_equality.py</parameter>\n"
        "</function>"
    )
    turn4_step = agent_types.Step(
        model_response=f"{turn4_thought}\n\n{turn4_action_xml}",
        thought=turn4_thought,
        action=agent_types.Action(action=turn4_action_xml),
        observation=(
            "======================== 5 passed in 0.42s"
            " ========================"
        ),
        reward=0.0,
        done=False,
        mc_return=1.0,
        info={"step": 4},
    )

    turn5_thought = "All tests pass. Let's finish and submit our solution."
    turn5_action_xml = (
        "<function=finish>\n  <parameter=command>submit</parameter>\n "
        " <parameter=result>Fixed ImmutableDenseNDimArray"
        " equality</parameter>\n</function>"
    )
    turn5_step = agent_types.Step(
        model_response=f"{turn5_thought}\n\n{turn5_action_xml}",
        thought=turn5_thought,
        action=agent_types.Action(action=turn5_action_xml),
        observation="<<<Finished>>>\nEvaluation score: 1.0",
        reward=1.0,
        done=True,
        mc_return=1.0,
        info={"step": 5, "resolved": True},
    )

    original_trajectory = agent_types.Trajectory(
        task={"prompts": [task_prompt]},
        steps=[turn1_step, turn2_step, turn3_step, turn4_step, turn5_step],
        reward=1.0,
        status=agent_types.TrajectoryStatus.SUCCEEDED,
        env_time={"step_time": 1.25},
        reward_time={"eval_time": 0.45},
    )

    # Convert to TunixTrajectory Steps
    converted_steps = [converter.create_task_step(original_trajectory.task)]
    for idx, s in enumerate(original_trajectory.steps):
      agent_st = converter.create_agent_step(s, tunix_step_id=idx)
      converted_steps.append(agent_st)
      env_st = converter.create_env_step(s, tunix_step_id=idx)
      converted_steps.append(env_st)

    tunix_traj_obj = trajectory_types.TunixTrajectory(
        trajectory_id="deepswe_episode_001",
        agent=trajectory_lib.Agent(name="DeepSWEAgent", version="1.0"),
        total_reward=1.0,
        status="SUCCEEDED",
        steps=converted_steps,
        env_time={"step_time": 1.25},
        reward_time={"eval_time": 0.45},
    )

    # Verify tool calls are cleanly populated in every agent step
    self.assertEqual(converted_steps[1].tool_calls[0].function_name, "search")
    self.assertEqual(
        converted_steps[3].tool_calls[0].function_name, "file_editor"
    )
    self.assertEqual(
        converted_steps[5].tool_calls[0].function_name, "file_editor"
    )
    self.assertEqual(
        converted_steps[7].tool_calls[0].function_name, "execute_bash"
    )
    self.assertEqual(converted_steps[9].tool_calls[0].function_name, "finish")

    # Serialize to JSON dict and deserialize
    traj_json_dict = tunix_traj_obj.to_json_dict()
    restored_tunix_traj = converter.to_tunix_trajectory(traj_json_dict)

    # Verify complete lossless roundtrip of the trajectory
    self.assertEqual(restored_tunix_traj.task, original_trajectory.task)
    self.assertEqual(restored_tunix_traj.reward, 1.0)
    self.assertEqual(
        restored_tunix_traj.status, agent_types.TrajectoryStatus.SUCCEEDED
    )
    self.assertEqual(restored_tunix_traj.env_time, {"step_time": 1.25})
    self.assertEqual(restored_tunix_traj.reward_time, {"eval_time": 0.45})
    self.assertLen(restored_tunix_traj.steps, len(original_trajectory.steps))

    for i in range(len(original_trajectory.steps)):
      self.assertStepEqual(
          restored_tunix_traj.steps[i], original_trajectory.steps[i]
      )

  def test_to_tunix_trajectory_on_base_atif_trajectory_rehydrates_metadata(
      self,
  ):
    rl_trajectory = converter.to_tunix_trajectory(
        trajectory_types_testing.PAIRED_ATIF_TRAJECTORY
    )

    self.assertEqual(
        rl_trajectory.reward,
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.total_reward,
    )
    self.assertEqual(
        rl_trajectory.status, agent_types.TrajectoryStatus.SUCCEEDED
    )
    self.assertEqual(
        rl_trajectory.env_time,
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.env_time,
    )
    self.assertEqual(
        rl_trajectory.reward_time,
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.reward_time,
    )

  def test_to_tunix_trajectory_on_base_atif_trajectory_rehydrates_steps(self):
    prompt_step, agent_step, trailing_env_step = (
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.steps
    )

    rl_trajectory = converter.to_tunix_trajectory(
        trajectory_types_testing.PAIRED_ATIF_TRAJECTORY
    )

    self.assertEqual(rl_trajectory.task, {"prompts": [prompt_step.message]})
    (paired_step,) = rl_trajectory.steps
    self.assertEqual(paired_step.mc_return, trailing_env_step.reward)
    self.assertEqual(paired_step.reward, trailing_env_step.reward)
    self.assertTrue(paired_step.done)
    np.testing.assert_array_equal(
        paired_step.assistant_tokens, agent_step.assistant_tokens
    )
    np.testing.assert_array_equal(
        paired_step.env_tokens, trailing_env_step.env_tokens
    )

  def test_to_tunix_trajectory_on_base_atif_json_dict_rehydrates_steps_and_metadata(
      self,
  ) -> None:
    prompt_step, agent_step, trailing_env_step = (
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.steps
    )

    rl_trajectory = converter.to_tunix_trajectory(
        trajectory_types_testing.PAIRED_ATIF_TRAJECTORY.to_json_dict()
    )

    self.assertEqual(
        rl_trajectory.reward,
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.total_reward,
    )
    self.assertEqual(
        rl_trajectory.status, agent_types.TrajectoryStatus.SUCCEEDED
    )
    self.assertEqual(
        rl_trajectory.env_time,
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.env_time,
    )
    self.assertEqual(
        rl_trajectory.reward_time,
        trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.reward_time,
    )
    self.assertEqual(rl_trajectory.task, {"prompts": [prompt_step.message]})
    (paired_step,) = rl_trajectory.steps
    self.assertEqual(paired_step.mc_return, trailing_env_step.reward)
    self.assertEqual(paired_step.reward, trailing_env_step.reward)
    self.assertTrue(paired_step.done)
    np.testing.assert_array_equal(
        paired_step.assistant_tokens, agent_step.assistant_tokens
    )
    np.testing.assert_array_equal(
        paired_step.env_tokens, trailing_env_step.env_tokens
    )

  def test_to_tunix_trajectory_on_empty_steps_atif_json_dict_unpacks_extensions(
      self,
  ) -> None:
    empty_tunix = trajectory_types_testing.PAIRED_TUNIX_TRAJECTORY.model_copy(
        update={"steps": [], "masked_out": True}
    )
    atif_dict = trajectory_types_testing.to_atif_trajectory(
        empty_tunix
    ).to_json_dict()

    rl_trajectory = converter.to_tunix_trajectory(atif_dict)

    self.assertEqual(
        rl_trajectory.status, agent_types.TrajectoryStatus.SUCCEEDED
    )
    self.assertEqual(rl_trajectory.reward, empty_tunix.total_reward)
    self.assertTrue(rl_trajectory.masked_out)
    self.assertEqual(rl_trajectory.env_time, empty_tunix.env_time)
    self.assertEqual(rl_trajectory.reward_time, empty_tunix.reward_time)
    self.assertEmpty(rl_trajectory.steps)

  def test_to_tunix_trajectory_computes_discounted_mc_return(self):
    traj = trajectory_types.TunixTrajectory(
        trajectory_id="t_discounted",
        agent=trajectory_lib.Agent(name="test_agent", version="1.0"),
        total_reward=3.5,
        gamma=0.9,
        status="SUCCEEDED",
        steps=[
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message="Prompt",
            ),
            trajectory_types.TunixAgentStep(
                step_id=1,
                source=trajectory_lib.Source.AGENT,
                message="Turn 0",
            ),
            trajectory_types.TunixEnvStep(
                step_id=2,
                source=trajectory_lib.Source.SYSTEM,
                message="Obs 0",
                reward=1.0,
                done=False,
            ),
            trajectory_types.TunixAgentStep(
                step_id=3,
                source=trajectory_lib.Source.AGENT,
                message="Turn 1",
            ),
            trajectory_types.TunixEnvStep(
                step_id=4,
                source=trajectory_lib.Source.SYSTEM,
                message="Obs 1",
                reward=2.5,
                done=True,
            ),
        ],
    )
    tunix_traj = converter.to_tunix_trajectory(traj.to_json_dict())
    self.assertLen(tunix_traj.steps, 2)
    self.assertAlmostEqual(tunix_traj.steps[0].mc_return, 3.25)
    self.assertAlmostEqual(tunix_traj.steps[1].mc_return, 2.5)

  def test_to_tunix_trajectory_multi_turn_conversion(self):
    # 1. Create a mock trajectory metadata via create_trajectory_metadata()
    class MockRolloutRequest:
      prompt_id = "prompt_123"
      group_index = 0
      metadata = {"req_key": "req_val"}

    class MockAgent:
      name = "multi_turn_agent"
      version = "2.0"
      trajectory = agent_types.Trajectory(
          reward=4.5,
          env_time={"init": 0.1, "step": 0.6},
          reward_time={"eval": 0.25},
      )

    meta = converter.create_trajectory_metadata(
        traj_id="traj_multi_turn_test",
        request=MockRolloutRequest(),
        agent=MockAgent(),
        target_policy_versions=[1, 2, 3],
        status="SUCCEEDED",
        extra={"custom_extra": "custom_val"},
    )

    # 2. Add the first step to it via calling create_task_step (step_id = 0)
    step_0 = converter.create_task_step("Solve task step by step")
    self.assertIsNotNone(step_0)
    self.assertEqual(step_0.step_id, 0)
    self.assertEqual(step_0.source, trajectory_lib.Source.USER)

    # 3. Add Tunix turn 0 (tunix_step_id=0) agent step -> converted step_id = 1
    mock_agent_step_1 = agent_types.Step(
        model_response="Action 1 response",
        thought="Thought 1",
        action=agent_types.Action(
            action={
                "id": "call_1",
                "name": "tool_1",
                "arguments": {"arg1": "val1"},
            }
        ),
        assistant_tokens=np.array([101, 102]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.1, -0.2]),
        mc_return=1.0,
        info={"trace_1": "abc"},
    )
    step_1 = converter.create_agent_step(mock_agent_step_1, tunix_step_id=0)
    self.assertIsNotNone(step_1)
    self.assertEqual(step_1.step_id, 1)

    # 4. Add Tunix turn 0 (tunix_step_id=0) env step -> converted step_id = 2
    mock_env_step_1 = agent_types.Step(
        observation="Observation 1 result",
        reward=0.5,
        done=False,
        env_tokens=np.array([201]),
        env_masks=np.array([1]),
        info={"env_meta_1": "val1"},
    )
    step_2 = converter.create_env_step(mock_env_step_1, tunix_step_id=0)
    self.assertIsNotNone(step_2)
    self.assertEqual(step_2.step_id, 2)

    # 5. Add Tunix turn 1 (tunix_step_id=1) agent step -> converted step_id = 3
    mock_agent_step_2 = agent_types.Step(
        model_response="Action 2 response",
        thought="Thought 2",
        action=agent_types.Action(
            action={
                "id": "call_2",
                "name": "tool_2",
                "arguments": {"arg2": "val2"},
            }
        ),
        assistant_tokens=np.array([103, 104]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.3, -0.4]),
        mc_return=2.0,
        info={"trace_2": "def"},
    )
    step_3 = converter.create_agent_step(mock_agent_step_2, tunix_step_id=1)
    self.assertIsNotNone(step_3)
    self.assertEqual(step_3.step_id, 3)

    # 6. Add Tunix turn 1 (tunix_step_id=1) env step -> converted step_id = 4
    mock_env_step_2 = agent_types.Step(
        observation="Observation 2 result",
        reward=1.0,
        done=False,
        env_tokens=np.array([202]),
        env_masks=np.array([1]),
        info={"env_meta_2": "val2"},
    )
    step_4 = converter.create_env_step(mock_env_step_2, tunix_step_id=1)
    self.assertIsNotNone(step_4)
    self.assertEqual(step_4.step_id, 4)

    # 7. Add Tunix turn 2 (tunix_step_id=2) agent step -> converted step_id = 5
    mock_agent_step_3 = agent_types.Step(
        model_response="Action 3 response",
        thought="Thought 3",
        action=None,
        assistant_tokens=np.array([105, 106]),
        assistant_masks=np.array([1, 1]),
        logprobs=np.array([-0.5, -0.6]),
        mc_return=3.0,
        info={"trace_3": "ghi"},
    )
    step_5 = converter.create_agent_step(mock_agent_step_3, tunix_step_id=2)
    self.assertIsNotNone(step_5)
    self.assertEqual(step_5.step_id, 5)

    # 8. Add Tunix turn 2 (tunix_step_id=2) env step -> converted step_id = 6
    mock_env_step_3 = agent_types.Step(
        observation="Observation 3 result",
        reward=3.0,
        done=True,
        env_tokens=np.array([203]),
        env_masks=np.array([1]),
        info={"env_meta_3": "val3"},
    )
    step_6 = converter.create_env_step(mock_env_step_3, tunix_step_id=2)
    self.assertIsNotNone(step_6)
    self.assertEqual(step_6.step_id, 6)

    traj = trajectory_types.TunixTrajectory(
        **meta.model_dump(),
        steps=[step_0, step_1, step_2, step_3, step_4, step_5, step_6],
    )

    # 9. Call to_tunix_trajectory to convert the trajectory
    converted_traj = converter.to_tunix_trajectory(traj)

    # 10. Verify received trajectory
    # a) Trajectory task should have the same prompt as Step #0
    self.assertEqual(
        converted_traj.task, {"prompts": ["Solve task step by step"]}
    )
    self.assertEqual(converted_traj.task["prompts"][0], traj.steps[0].message)

    # b) Step #0 contains (3) and (4)
    self.assertLen(converted_traj.steps, 3)
    expected_step_0 = converter.to_tunix_step(
        agent_step=step_1, env_step=step_2
    )
    expected_step_0.mc_return = 4.5
    self.assertStepEqual(converted_traj.steps[0], expected_step_0)
    self.assertEqual(
        converted_traj.steps[0].model_response, "Action 1 response"
    )
    self.assertEqual(converted_traj.steps[0].thought, "Thought 1")
    self.assertEqual(
        converted_traj.steps[0].action,
        agent_types.Action(
            action={
                "id": "call_1",
                "name": "tool_1",
                "arguments": {"arg1": "val1"},
            }
        ),
    )
    self.assertEqual(
        converted_traj.steps[0].observation, "Observation 1 result"
    )
    self.assertEqual(converted_traj.steps[0].reward, 0.5)
    self.assertFalse(converted_traj.steps[0].done)
    self.assertEqual(converted_traj.steps[0].mc_return, 4.5)
    np.testing.assert_array_equal(
        converted_traj.steps[0].assistant_tokens, np.array([101, 102])
    )
    np.testing.assert_array_equal(
        converted_traj.steps[0].assistant_masks, np.array([1, 1])
    )
    np.testing.assert_array_equal(
        converted_traj.steps[0].logprobs, np.array([-0.1, -0.2])
    )
    np.testing.assert_array_equal(
        converted_traj.steps[0].env_tokens, np.array([201])
    )
    np.testing.assert_array_equal(
        converted_traj.steps[0].env_masks, np.array([1])
    )
    self.assertEqual(
        converted_traj.steps[0].info,
        {"trace_1": "abc", "env_meta_1": "val1"},
    )

    # c) Step #1 contains (5) and (6)
    expected_step_1 = converter.to_tunix_step(
        agent_step=step_3, env_step=step_4
    )
    expected_step_1.mc_return = 4.0
    self.assertStepEqual(converted_traj.steps[1], expected_step_1)
    self.assertEqual(
        converted_traj.steps[1].model_response, "Action 2 response"
    )
    self.assertEqual(converted_traj.steps[1].thought, "Thought 2")
    self.assertEqual(
        converted_traj.steps[1].action,
        agent_types.Action(
            action={
                "id": "call_2",
                "name": "tool_2",
                "arguments": {"arg2": "val2"},
            }
        ),
    )


class CreateTrajectoryMetadataTest(parameterized.TestCase):

  def test_create_trajectory_metadata_defaults(self):
    meta = converter.create_trajectory_metadata(traj_id="traj_100")
    self.assertIsInstance(meta, trajectory_types.TunixTrajectoryMetadata)
    self.assertIsInstance(meta, trajectory_lib.TrajectoryMetadata)
    self.assertEqual(meta.trajectory_id, "traj_100")
    self.assertEqual(meta.agent.name, "agent")
    self.assertEqual(meta.agent.version, "1.0")
    self.assertEqual(meta.status, "RUNNING")
    self.assertIsNone(meta.prompt_id)
    self.assertEqual(meta.group_index, 0)
    self.assertIsNone(meta.target_policy_versions)
    self.assertIsNone(meta.total_reward)
    self.assertIsNone(meta.hyperparams)
    self.assertIsNone(meta.extra)

  def test_create_trajectory_metadata_from_request_and_agent(self):
    class MockRolloutRequest:
      prompt_id = "prompt_123"
      group_index = 4
      metadata = {"experiment": "exp_v1"}

    class MockAgent:
      name = "custom_agent"
      version = "2.1"
      trajectory = agent_types.Trajectory(
          reward=8.5,
          masked_out=False,
          env_time={"env": 0.2},
          reward_time={"rew": 0.05},
      )

    meta = converter.create_trajectory_metadata(
        traj_id="traj_200",
        request=MockRolloutRequest(),
        agent=MockAgent(),
        target_policy_versions=[1, 2, 3],
        status="SUCCEEDED",
        extra={"custom_tag": "run_1"},
        hyperparams={"temperature": 0.8, "top_k": 40},
    )
    self.assertIsInstance(meta, trajectory_types.TunixTrajectoryMetadata)
    self.assertEqual(meta.trajectory_id, "traj_200")
    self.assertEqual(meta.agent.name, "custom_agent")
    self.assertEqual(meta.agent.version, "2.1")
    self.assertEqual(meta.prompt_id, "prompt_123")
    self.assertEqual(meta.group_index, 4)
    self.assertEqual(meta.target_policy_versions, [1, 2, 3])
    self.assertEqual(meta.status, "SUCCEEDED")
    self.assertEqual(meta.total_reward, 8.5)
    self.assertFalse(meta.masked_out)
    self.assertEqual(meta.hyperparams, {"temperature": 0.8, "top_k": 40})
    self.assertEqual(meta.env_time, {"env": 0.2})
    self.assertEqual(meta.reward_time, {"rew": 0.05})
    self.assertEqual(
        meta.extra, {"experiment": "exp_v1", "custom_tag": "run_1"}
    )

  def test_create_trajectory_metadata_strips_env_config(self):
    class MockRolloutRequest:
      prompt_id = "prompt_harbor"
      group_index = 0
      metadata = {"env_config": {"verifier_bytes": b"\x80\xff"}}

    meta = converter.create_trajectory_metadata(
        traj_id="traj_harbor",
        request=MockRolloutRequest(),
    )
    self.assertIsNone(meta.extra)

    converter.update_trajectory_metadata(
        metadata=meta,
        extra={"env_config": {"verifier_bytes": b"\x80\xff"}},
    )
    self.assertIsNone(meta.extra)

    converter.update_trajectory_metadata(
        metadata=meta,
        extra={"env_config": {"verifier_bytes": b"\x80\xff"}, "tag": "v1"},
    )
    self.assertEqual(meta.extra, {"tag": "v1"})
    self.assertIn("traj_harbor", meta.model_dump_json(exclude_none=True))


class UpdateTrajectoryMetadataTest(parameterized.TestCase):

  def test_update_trajectory_metadata_from_agent(self):
    class MockAgent:
      trajectory = agent_types.Trajectory(
          status=agent_types.TrajectoryStatus.SUCCEEDED,
          reward=10.0,
          masked_out=False,
          env_time={"step_latency": [0.1, 0.2]},  # pyrefly: ignore[bad-argument-type]
          reward_time={"eval_latency": 0.05},
      )

    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_1",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="RUNNING",
    )

    updated_meta = converter.update_trajectory_metadata(
        metadata=meta,
        agent=MockAgent(),
        extra={"checkpoint": "step_100"},
    )

    self.assertEqual(updated_meta.status, "SUCCEEDED")
    self.assertEqual(updated_meta.total_reward, 10.0)
    self.assertFalse(updated_meta.masked_out)
    self.assertEqual(updated_meta.env_time, {"step_latency": [0.1, 0.2]})
    self.assertEqual(updated_meta.reward_time, {"eval_latency": 0.05})
    self.assertEqual(updated_meta.extra, {"checkpoint": "step_100"})

  def test_update_trajectory_metadata_status_override(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_2",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="RUNNING",
    )

    updated_meta = converter.update_trajectory_metadata(
        metadata=meta,
        status=agent_types.TrajectoryStatus.TIMEOUT,
    )

    self.assertEqual(updated_meta.status, "TIMEOUT")

  def test_update_trajectory_metadata_policy_version_appends_and_deduplicates(
      self,
  ):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_3",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="RUNNING",
    )
    self.assertIsNone(meta.target_policy_versions)

    # First agent step with policy_version 1
    converter.update_trajectory_metadata(metadata=meta, policy_version=1)
    self.assertEqual(meta.target_policy_versions, [1])

    # Second agent step with policy_version 2
    converter.update_trajectory_metadata(metadata=meta, policy_version=2)
    self.assertEqual(meta.target_policy_versions, [1, 2])

    # Third agent step with policy_version 2 (no duplicate)
    converter.update_trajectory_metadata(metadata=meta, policy_version=2)
    self.assertEqual(meta.target_policy_versions, [1, 2])

  def test_update_trajectory_metadata_target_policy_versions_override(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_4",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        target_policy_versions=[1, 2],
    )
    converter.update_trajectory_metadata(
        metadata=meta, target_policy_versions=[3, 4, 5]
    )
    self.assertEqual(meta.target_policy_versions, [3, 4, 5])

  def test_update_trajectory_metadata_masked_out(self):
    class MockAgent:
      trajectory = agent_types.Trajectory(masked_out=True)

    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_masked",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
    )
    self.assertIsNone(meta.masked_out)
    converter.update_trajectory_metadata(metadata=meta, agent=MockAgent())
    self.assertTrue(meta.masked_out)
    # Later syncs without masked_out set leave the recorded value in place.
    converter.update_trajectory_metadata(metadata=meta, policy_version=1)
    self.assertTrue(meta.masked_out)

  def test_update_trajectory_metadata_sets_final_metrics(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_final_metrics",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
    )
    self.assertIsNone(meta.final_metrics)
    final_metrics = trajectory_lib.FinalMetrics(
        total_prompt_tokens=7,
        total_completion_tokens=11,
        total_steps=2,
    )

    converter.update_trajectory_metadata(
        metadata=meta, final_metrics=final_metrics
    )
    self.assertEqual(meta.final_metrics, final_metrics)

    # Later syncs without final_metrics leave the recorded rollup in place.
    converter.update_trajectory_metadata(metadata=meta, policy_version=1)
    self.assertEqual(meta.final_metrics, final_metrics)

  def test_update_trajectory_metadata_does_not_derive_step_policy_version_bounds(
      self,
  ):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_pv_bounds",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        target_policy_versions=[1],
    )
    converter.update_trajectory_metadata(
        metadata=meta, target_policy_versions=[1, 5]
    )
    self.assertEqual(meta.target_policy_versions, [1, 5])
    self.assertIsNone(meta.step_min_policy_version)
    self.assertIsNone(meta.step_max_policy_version)

    # Pre-existing persisted step bounds are not overwritten by requested
    # target_policy_versions.
    meta.step_min_policy_version = 2
    meta.step_max_policy_version = 3
    converter.update_trajectory_metadata(metadata=meta, policy_version=9)
    self.assertEqual(meta.target_policy_versions, [1, 5, 9])
    self.assertEqual(meta.step_min_policy_version, 2)
    self.assertEqual(meta.step_max_policy_version, 3)

  def test_update_trajectory_metadata_sets_and_preserves_env_handle(self):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_env_handle",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
    )
    self.assertIsNone(meta.env_handle)

    source_handle = {"claim_uid": "sb-1", "lease_expires_at": 1234.5}
    converter.update_trajectory_metadata(
        metadata=meta, env_handle=source_handle
    )
    source_handle["claim_uid"] = "mutated"
    self.assertEqual(
        meta.env_handle, {"claim_uid": "sb-1", "lease_expires_at": 1234.5}
    )

    # Omitting env_handle preserves the existing persisted handle.
    converter.update_trajectory_metadata(metadata=meta, policy_version=2)
    self.assertEqual(
        meta.env_handle, {"claim_uid": "sb-1", "lease_expires_at": 1234.5}
    )

    # Round-trips under `_tunix_extensions` in ATIF metadata.
    atif_meta = meta.to_atif_metadata()
    self.assertEqual(
        atif_meta.extra[trajectory_types.TUNIX_EXTENSIONS_KEY]["env_handle"],
        {"claim_uid": "sb-1", "lease_expires_at": 1234.5},
    )

    # Base TrajectoryMetadata rejects non-None env_handle upfront before
    # mutating any fields, while env_handle=None remains a no-op.
    base_meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_base_env_handle",
        agent=trajectory_lib.Agent(name="agent", version="1.0"),
        status="RUNNING",
        extra={"existing": "v"},
    )
    converter.update_trajectory_metadata(metadata=base_meta, env_handle=None)
    with self.assertRaisesRegex(
        TypeError,
        r"env_handle requires TunixTrajectoryMetadata, got TrajectoryMetadata",
    ):
      converter.update_trajectory_metadata(
          metadata=base_meta,
          status="SUCCEEDED",
          extra={"should_not_apply": True},
          env_handle={"claim_uid": "sb-base"},
      )
    self.assertEqual(base_meta.status, "RUNNING")
    self.assertEqual(base_meta.extra, {"existing": "v"})


class ComputeFinalMetricsTest(parameterized.TestCase):

  def test_compute_final_metrics_none_trajectory(self):
    self.assertIsNone(converter.compute_final_metrics(None))

  def test_compute_final_metrics_sums_tokens_and_counts_turns(self):
    traj = agent_types.Trajectory(
        steps=[
            agent_types.Step(assistant_tokens=np.array([1, 2, 3])),
            agent_types.Step(assistant_tokens=[4, 5]),
        ],
        prompt_tokens=[101, 102, 103, 104],
    )

    final_metrics = converter.compute_final_metrics(traj)

    self.assertEqual(
        final_metrics,
        trajectory_lib.FinalMetrics(
            total_prompt_tokens=4,
            total_completion_tokens=5,
            total_steps=2,
        ),
    )

  def test_compute_final_metrics_prefers_unpadded_prompt_length(self):
    # Exact token continuity mode stores a left-padded prompt with its length.
    traj = agent_types.Trajectory(
        steps=[agent_types.Step(assistant_tokens=[7])],
        prompt_tokens=[0, 0, 0, 101, 102],
        prompt_length=2,
    )

    final_metrics = converter.compute_final_metrics(traj)

    self.assertIsNotNone(final_metrics)
    self.assertEqual(final_metrics.total_prompt_tokens, 2)

  def test_compute_final_metrics_skips_turns_without_tokens(self):
    traj = agent_types.Trajectory(
        steps=[
            agent_types.Step(assistant_tokens=None),
            agent_types.Step(assistant_tokens=[1, 2]),
        ],
    )

    final_metrics = converter.compute_final_metrics(traj)

    self.assertEqual(
        final_metrics,
        trajectory_lib.FinalMetrics(
            total_prompt_tokens=None,
            total_completion_tokens=2,
            total_steps=2,
        ),
    )

  def test_compute_final_metrics_no_tokens_reported(self):
    traj = agent_types.Trajectory(
        steps=[agent_types.Step(), agent_types.Step()],
    )

    final_metrics = converter.compute_final_metrics(traj)

    self.assertEqual(
        final_metrics,
        trajectory_lib.FinalMetrics(
            total_prompt_tokens=None,
            total_completion_tokens=None,
            total_steps=2,
        ),
    )

  def test_compute_final_metrics_empty_trajectory(self):
    final_metrics = converter.compute_final_metrics(agent_types.Trajectory())

    self.assertEqual(
        final_metrics,
        trajectory_lib.FinalMetrics(total_steps=0),
    )

  def test_compute_final_metrics_none_prompt_tokens(self):
    traj = agent_types.Trajectory(
        steps=[agent_types.Step(assistant_tokens=[1, 2])],
        prompt_tokens=None,  # pyrefly: ignore[bad-argument-type]
    )

    final_metrics = converter.compute_final_metrics(traj)

    self.assertIsNotNone(final_metrics)
    self.assertIsNone(final_metrics.total_prompt_tokens)
    self.assertEqual(final_metrics.total_completion_tokens, 2)

  def test_compute_final_metrics_zero_token_turn_counts_as_zero(self):
    traj = agent_types.Trajectory(
        steps=[agent_types.Step(assistant_tokens=[])],
    )

    final_metrics = converter.compute_final_metrics(traj)

    self.assertEqual(
        final_metrics,
        trajectory_lib.FinalMetrics(
            total_prompt_tokens=None,
            total_completion_tokens=0,
            total_steps=1,
        ),
    )

  def test_final_metrics_round_trips_through_atif_metadata(self):
    traj = agent_types.Trajectory(
        steps=[
            agent_types.Step(assistant_tokens=[1, 2, 3]),
            agent_types.Step(assistant_tokens=[4, 5]),
        ],
        prompt_tokens=[101, 102],
    )
    meta = converter.create_trajectory_metadata(traj_id="traj_round_trip")
    converter.update_trajectory_metadata(
        metadata=meta, final_metrics=converter.compute_final_metrics(traj)
    )

    atif_json = meta.to_atif_metadata().model_dump_json(exclude_none=True)
    restored = trajectory_types.TunixTrajectoryMetadata.from_atif_metadata(
        trajectory_lib.TrajectoryMetadata.model_validate_json(atif_json)
    )

    self.assertEqual(
        restored.final_metrics,
        trajectory_lib.FinalMetrics(
            total_prompt_tokens=2,
            total_completion_tokens=5,
            total_steps=2,
        ),
    )

  def test_create_and_update_metadata_strips_lineage_and_propagates_attempt(
      self,
  ):
    class _Req:
      prompt_id = "p1"
      group_index = 2
      metadata = {"lineage": object(), "keep": "yes"}

    req = _Req()
    meta = converter.create_trajectory_metadata(
        traj_id="t1", request=req, attempt=1_000_003
    )
    self.assertEqual(meta.attempt, 1_000_003)
    self.assertEqual(meta.extra, {"keep": "yes"})
    # Caller's request.metadata was not mutated.
    self.assertIn("lineage", req.metadata)

    converter.update_trajectory_metadata(
        metadata=meta,
        extra={"lineage": object()},
        final_reward=0.5,
    )
    self.assertEqual(meta.extra, {"keep": "yes"})
    self.assertEqual(meta.final_reward, 0.5)
    # Serializes under `_tunix_extensions` in ATIF v1.7 metadata.
    atif_meta = meta.to_atif_metadata()
    self.assertEqual(
        atif_meta.extra[trajectory_types.TUNIX_EXTENSIONS_KEY]["final_reward"],
        0.5,
    )

  def test_to_tunix_trajectory_restores_final_reward_from_metadata(self):
    stored = trajectory_types.TunixTrajectory(
        trajectory_id="t_final_rew",
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="SUCCEEDED",
        total_reward=3.5,
        gamma=0.5,
        final_reward=0.5,
        steps=[
            trajectory_types.TunixEnvStep(
                step_id=0, source=trajectory_lib.Source.USER, message="hi"
            ),
            trajectory_types.TunixAgentStep(
                step_id=1, source=trajectory_lib.Source.AGENT, message="a0"
            ),
            trajectory_types.TunixEnvStep(
                step_id=2,
                source=trajectory_lib.Source.SYSTEM,
                message="o0",
                reward=1.0,
            ),
            trajectory_types.TunixAgentStep(
                step_id=3, source=trajectory_lib.Source.AGENT, message="a1"
            ),
            trajectory_types.TunixEnvStep(
                step_id=4,
                source=trajectory_lib.Source.SYSTEM,
                message="o1",
                reward=2.0,
                done=True,
            ),
        ],
    )
    restored = converter.to_tunix_trajectory(stored)
    self.assertEqual([s.reward for s in restored.steps], [1.0, 2.5])
    self.assertEqual([s.mc_return for s in restored.steps], [2.25, 2.5])
    self.assertEqual(restored.reward, 3.5)

  def test_update_trajectory_metadata_positional_final_metrics_and_base_error(
      self,
  ):
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="traj_pos",
        agent=trajectory_lib.Agent(name="a", version="1.0"),
    )
    fm = trajectory_lib.FinalMetrics(
        total_prompt_tokens=3, total_completion_tokens=4, total_steps=1
    )
    # 10th positional argument remains `final_metrics`.
    converter.update_trajectory_metadata(
        meta, None, None, None, None, None, None, None, None, fm
    )
    self.assertEqual(meta.final_metrics, fm)
    self.assertIsNone(meta.final_reward)

    base_meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="traj_base",
        agent=trajectory_lib.Agent(name="a", version="1.0"),
        status="RUNNING",
    )
    with self.assertRaisesRegex(TypeError, "TunixTrajectoryMetadata"):
      converter.update_trajectory_metadata(
          metadata=base_meta, status="SUCCEEDED", final_reward=0.5
      )
    # Validation must fail before mutating any metadata field in place.
    self.assertEqual(base_meta.status, "RUNNING")

  def test_strict_false_incomplete_trajectory_does_not_apply_final_reward(self):
    # Engine-faithful total_steps=2 (2 agent turns -> 1 + 2*2 = 5 ATIF steps).
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id="t_incomplete_rew",
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="SUCCEEDED",
        total_reward=3.5,
        gamma=1.0,
        final_reward=0.5,
        final_metrics=trajectory_lib.FinalMetrics(total_steps=2),
    )
    steps = [
        trajectory_types.TunixEnvStep(
            step_id=0, source=trajectory_lib.Source.USER, message="hi"
        ),
        trajectory_types.TunixAgentStep(
            step_id=1, source=trajectory_lib.Source.AGENT, message="a0"
        ),
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="o0",
            reward=1.0,
        ),
        trajectory_types.TunixAgentStep(
            step_id=3, source=trajectory_lib.Source.AGENT, message="a1"
        ),
    ]
    # Missing terminal env step (step_id=4): trailing agent step is unpaired, so
    # final_reward must not be applied.
    missing_env = meta.create_trajectory(steps, strict=False)
    restored_missing_env = converter.to_tunix_trajectory(missing_env)
    self.assertEqual([s.reward for s in restored_missing_env.steps], [1.0, 0.0])
    self.assertEqual(
        [s.mc_return for s in restored_missing_env.steps], [1.0, 0.0]
    )

    # Missing whole turn 1 (steps 3 & 4): len(dto_steps)=1 < total_steps=2, so
    # final_reward must not be applied onto turn 0.
    missing_turn = meta.create_trajectory(steps[:3], strict=False)
    restored_missing_turn = converter.to_tunix_trajectory(missing_turn)
    self.assertEqual([s.reward for s in restored_missing_turn.steps], [1.0])
    self.assertEqual([s.mc_return for s in restored_missing_turn.steps], [1.0])

    # Gap-induced is_incomplete=True clears final_reward on TunixTrajectory too.
    gapped_steps = [
        *steps[:3],
        trajectory_types.TunixEnvStep(
            step_id=4, source=trajectory_lib.Source.SYSTEM, message="o1"
        ),
    ]
    incomplete = meta.create_trajectory(gapped_steps, strict=False)
    self.assertTrue(incomplete.is_incomplete)
    self.assertIsNone(incomplete.final_reward)
    restored_gapped = converter.to_tunix_trajectory(incomplete)
    self.assertEqual([s.reward for s in restored_gapped.steps], [1.0])
    self.assertEqual([s.mc_return for s in restored_gapped.steps], [1.0])

    # Also guard direct pre-built incomplete Trajectory inputs where
    # final_reward was still populated on metadata.
    raw_incomplete = trajectory_types.TunixTrajectory(
        trajectory_id="t_incomplete_raw",
        agent=trajectory_lib.Agent(name="a", version="1"),
        final_reward=0.5,
        steps=steps[:3],
    )
    object.__setattr__(raw_incomplete, "_is_incomplete", True)
    restored_raw = converter.to_tunix_trajectory(raw_incomplete)
    self.assertEqual([s.reward for s in restored_raw.steps], [1.0])
    self.assertEqual([s.mc_return for s in restored_raw.steps], [1.0])


if __name__ == "__main__":
  absltest.main()
