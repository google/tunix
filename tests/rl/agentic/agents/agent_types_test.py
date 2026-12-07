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

"""Tests for agent_types, especially TrajectoryItem serialization and attributes."""

import dataclasses
import pickle
from absl.testing import absltest
from absl.testing import parameterized
import cloudpickle
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.agents import model_agent
from tunix.rl.agentic.agents import tool_agent


class TrajectoryItemTest(absltest.TestCase):

  def test_pickle_roundtrip(self):
    traj = {
        "prompt_tokens": np.array([1, 2, 3], dtype=np.int32),
        "conversation_tokens": np.array([4, 5], dtype=np.int32),
        "conversation_masks": np.array([1.0, 1.0], dtype=np.float32),
        "reward": 1.5,
        "status": agent_types.TrajectoryStatus.SUCCEEDED,
        "policy_versions": [2],
    }
    item = agent_types.TrajectoryItem(
        prompt_id="prompt_42",
        group_index=1,
        start_step=0,
        traj=traj,
        metadata={"user_tag": "test_tag"},
    )

    serialized = pickle.dumps(item)
    restored = pickle.loads(serialized)

    self.assertEqual(restored.prompt_id, "prompt_42")
    self.assertEqual(restored.group_index, 1)
    self.assertEqual(restored.start_step, 0)
    self.assertEqual(restored.reward, 1.5)
    self.assertEqual(restored.status, agent_types.TrajectoryStatus.SUCCEEDED)
    self.assertEqual(restored.policy_versions, [2])
    self.assertEqual(restored.user_tag, "test_tag")
    self.assertEqual(restored.metadata, {"user_tag": "test_tag"})
    np.testing.assert_array_equal(restored.prompt_tokens, item.prompt_tokens)
    np.testing.assert_array_equal(
        restored.conversation_tokens, item.conversation_tokens
    )
    np.testing.assert_array_equal(
        restored.conversation_masks, item.conversation_masks
    )

  def test_cloudpickle_roundtrip(self):
    """Ensures cloudpickle does not cause infinite recursion during unpickling."""
    traj = {
        "prompt_tokens": np.array([10, 20], dtype=np.int32),
        "reward": 2.0,
        "policy_versions": [1, 3],
    }
    item = agent_types.TrajectoryItem(
        prompt_id="cloud_prompt",
        group_index=2,
        traj=traj,
        metadata={"meta_key": "meta_val"},
    )

    serialized = cloudpickle.dumps(item)
    restored = cloudpickle.loads(serialized)

    self.assertIsInstance(restored, agent_types.TrajectoryItem)
    self.assertEqual(restored.prompt_id, "cloud_prompt")
    self.assertEqual(restored.group_index, 2)
    self.assertEqual(restored.reward, 2.0)
    self.assertEqual(restored.policy_versions, [1, 3])
    self.assertEqual(restored.meta_key, "meta_val")
    np.testing.assert_array_equal(restored.prompt_tokens, [10, 20])

  def test_cloudpickle_roundtrip_empty_and_none_traj(self):
    item_none = agent_types.TrajectoryItem(prompt_id="empty_1", traj=None)
    restored_none = cloudpickle.loads(cloudpickle.dumps(item_none))
    self.assertEqual(restored_none.prompt_id, "empty_1")
    self.assertIsNone(restored_none.traj)

    item_empty = agent_types.TrajectoryItem(prompt_id="empty_2", traj={})
    restored_empty = cloudpickle.loads(cloudpickle.dumps(item_empty))
    self.assertEqual(restored_empty.prompt_id, "empty_2")
    self.assertEqual(restored_empty.traj, {})

  def test_dunder_attribute_lookup_raises_attribute_error(self):
    """Verifies that undefined dunder attributes never fall through to __getattr__."""
    item = agent_types.TrajectoryItem(
        prompt_id="p1",
        traj={"__custom__": "bad", "__deepcopy__": "bad"},
        metadata={"__meta_custom__": "bad"},
    )
    # Defined state methods exist on the object
    self.assertTrue(callable(item.__getstate__))
    self.assertTrue(callable(item.__setstate__))

    # Undefined dunders raise AttributeError even if present in traj or metadata
    with self.assertRaises(AttributeError):
      _ = item.__custom__
    with self.assertRaises(AttributeError):
      _ = item.__deepcopy__
    with self.assertRaises(AttributeError):
      _ = item.__meta_custom__

  def test_dynamic_getattr_precedence(self):
    item = agent_types.TrajectoryItem(
        prompt_id="p1",
        group_index=0,
        traj={"shared": "from_traj", "only_traj": 100},
        metadata={"shared": "from_meta", "only_meta": 200},
    )
    # Traj takes precedence over metadata
    self.assertEqual(item.shared, "from_traj")
    self.assertEqual(item.only_traj, 100)
    self.assertEqual(item.only_meta, 200)

    with self.assertRaises(AttributeError):
      _ = item.non_existent_key

  def test_identifier_attributes(self):
    item = agent_types.TrajectoryItem(
        prompt_id="prompt_a", group_index=3, traj={}
    )
    self.assertEqual(item.prompt_id, "prompt_a")
    self.assertEqual(item.group_index, 3)
    with self.assertRaises(AttributeError):
      _ = item.group_id
    with self.assertRaises(AttributeError):
      _ = item.pair_index

  def test_traj_id_property(self):
    item = agent_types.TrajectoryItem(
        prompt_id="task_99", group_index=4, traj={}
    )
    self.assertEqual(item.traj_id, "traj_task_99_g4")

  def test_to_dict_and_from_dict(self):
    traj = {
        "reward": 3.0,
        "status": agent_types.TrajectoryStatus.SUCCEEDED,
        "prompt_tokens": np.array([1, 2], dtype=np.int32),
    }
    item = agent_types.TrajectoryItem(
        prompt_id="p_dict",
        group_index=1,
        start_step=0,
        traj=traj,
        metadata={"extra": "data"},
    )
    d = item.to_dict()
    self.assertEqual(d["prompt_id"], "p_dict")
    self.assertEqual(d["group_index"], 1)
    self.assertEqual(d["start_step"], 0)
    self.assertEqual(d["traj"]["reward"], 3.0)
    self.assertEqual(d["metadata"], {"extra": "data"})

    restored = agent_types.TrajectoryItem.from_dict(d)
    self.assertEqual(restored.prompt_id, "p_dict")
    self.assertEqual(restored.group_index, 1)
    self.assertEqual(restored.reward, 3.0)
    self.assertEqual(restored.metadata, {"extra": "data"})
    np.testing.assert_array_equal(restored.prompt_tokens, [1, 2])

  def test_is_valid_reflects_in_place_mutation_and_honors_override(self):
    item = agent_types.TrajectoryItem(
        prompt_id="p_mut",
        group_index=0,
        traj={
            "status": agent_types.TrajectoryStatus.SUCCEEDED,
            "conversation_masks": np.ones(2, dtype=np.float32),
        },
    )
    self.assertTrue(item.is_valid)

    # In-place mutation of `traj` is dynamically reflected when not overridden.
    item.traj["status"] = agent_types.TrajectoryStatus.FAILED
    self.assertFalse(item.is_valid)
    item.traj["status"] = agent_types.TrajectoryStatus.CANCELLED
    self.assertFalse(item.is_valid)
    item.traj["status"] = "CANCELLED"
    self.assertFalse(item.is_valid)

    # Explicit override preserves the specified boolean even after mask zeroing.
    overridden = agent_types.TrajectoryItem(
        prompt_id="p_override",
        group_index=0,
        traj={
            "status": agent_types.TrajectoryStatus.SUCCEEDED,
            "conversation_masks": np.zeros(2, dtype=np.float32),
        },
        is_valid=True,
    )
    self.assertTrue(overridden.is_valid)


class AssistantTextTest(absltest.TestCase):

  def test_assistant_text_concatenates_assistant_turns_only(self):
    conversation = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    self.assertEqual(agent_types.assistant_text(conversation), "a1a2")

  def test_assistant_text_passes_through_plain_string(self):
    self.assertEqual(
        agent_types.assistant_text("already rendered"), "already rendered"
    )

  def test_assistant_text_handles_empty_and_malformed_entries(self):
    self.assertEqual(agent_types.assistant_text([]), "")
    self.assertEqual(
        agent_types.assistant_text(
            [None, {"role": "assistant"}, {"role": "assistant", "content": "x"}]
        ),
        "x",
    )


class TrajectoryTest(absltest.TestCase):

  def test_masked_out_default_and_to_dict(self):
    traj = agent_types.Trajectory(task="solve")
    self.assertIsNone(traj.masked_out)
    self.assertNotIn("masked_out", traj.to_dict())

    traj.masked_out = False
    self.assertFalse(traj.to_dict()["masked_out"])

    traj.masked_out = True
    self.assertTrue(traj.to_dict()["masked_out"])


class AgentChatCompletionsShallowSnapshotTest(absltest.TestCase):

  def test_model_agent_shares_message_dicts_across_turns(self):
    agent = model_agent.ModelAgent(system_prompt="sys")
    agent.update_from_env(observation="q1", reward=0.0, done=False, info={})
    agent.update_from_model("a1")
    agent.update_from_env(observation="q2", reward=0.0, done=False, info={})
    agent.update_from_model("a2")

    step0, step1 = agent.trajectory.steps
    self.assertLen(step0.chat_completions, 3)
    self.assertLen(step1.chat_completions, 5)
    self.assertIsNot(step0.chat_completions, agent.chat_completions)
    self.assertIsNot(step1.chat_completions, agent.chat_completions)
    for i in range(3):
      self.assertIs(step0.chat_completions[i], step1.chat_completions[i])
      self.assertIsNot(step0.chat_completions[i], agent.chat_completions[i])
    for i in range(3, 5):
      self.assertIsNot(step1.chat_completions[i], agent.chat_completions[i])

    agent.chat_completions[1]["content"] = "mutated"
    self.assertEqual(step0.chat_completions[1]["content"], "q1")
    self.assertEqual(step1.chat_completions[1]["content"], "q1")

  def test_tool_agent_shares_message_dicts_across_turns(self):
    agent = tool_agent.ToolAgent(system_prompt="sys")
    agent.update_from_env(observation="q1", reward=0.0, done=False, info={})
    agent.update_from_model("a1")
    agent.update_from_env(observation="q2", reward=0.0, done=False, info={})
    agent.update_from_model("a2")

    step0, step1 = agent.trajectory.steps
    self.assertLen(step0.chat_completions, 3)
    self.assertLen(step1.chat_completions, 5)
    self.assertIsNot(step0.chat_completions, agent.chat_completions)
    self.assertIsNot(step1.chat_completions, agent.chat_completions)
    for i in range(3):
      self.assertIs(step0.chat_completions[i], step1.chat_completions[i])
      self.assertIsNot(step0.chat_completions[i], agent.chat_completions[i])
    for i in range(3, 5):
      self.assertIsNot(step1.chat_completions[i], agent.chat_completions[i])

    agent.chat_completions[1]["content"] = "mutated"
    self.assertEqual(step0.chat_completions[1]["content"], "q1")
    self.assertEqual(step1.chat_completions[1]["content"], "q1")

  def test_trajectory_item_routed_experts_ref_roundtrip_and_mutual_exclusion(
      self,
  ):
    ref = agent_types.common_datatypes.RoutedExpertsRef(
        worker_id="rollout-0", instance_id="inst-0", ref_id=42
    )
    item = agent_types.TrajectoryItem(
        prompt_id="p_ref",
        group_index=2,
        traj={"reward": 1.0, "status": "SUCCEEDED"},
        metadata={"extra": "ok"},
        routed_experts_ref=ref,
    )
    self.assertEqual(item.routed_experts_ref, ref)
    self.assertNotIn("routed_experts_ref", item.metadata)

    serialized = item.to_dict()
    self.assertEqual(
        serialized["routed_experts_ref"],
        {"worker_id": "rollout-0", "instance_id": "inst-0", "ref_id": 42},
    )
    self.assertEqual(serialized["metadata"], {"extra": "ok"})
    restored = agent_types.TrajectoryItem.from_dict(serialized)
    self.assertEqual(restored.routed_experts_ref, ref)
    self.assertNotIn("routed_experts_ref", restored.metadata)

    replaced = dataclasses.replace(item, group_index=7)
    self.assertEqual(replaced.group_index, 7)
    self.assertEqual(replaced.routed_experts_ref, ref)
    self.assertEqual(replaced.metadata, {"extra": "ok"})
    cleared = dataclasses.replace(item, routed_experts_ref=None)
    self.assertIsNone(cleared.routed_experts_ref)
    self.assertEqual(cleared.metadata, {"extra": "ok"})

    inline = np.zeros((4, 2, 2), dtype=np.int16)
    with self.assertRaisesRegex(ValueError, "cannot hold both"):
      agent_types.TrajectoryItem(
          prompt_id="p_conflict",
          traj={"routed_experts": inline},
          routed_experts_ref=ref,
      )
    item_inline = agent_types.TrajectoryItem(
        prompt_id="p_inline", traj={"routed_experts": inline}
    )
    with self.assertRaisesRegex(ValueError, "cannot hold both"):
      item_inline.routed_experts_ref = ref
    with self.assertRaisesRegex(ValueError, "cannot hold both"):
      item.traj = {"routed_experts": inline}
    with self.assertRaisesRegex(ValueError, "cannot hold both"):
      item.metadata = {"routed_experts": inline}
    self.assertIn("routed_experts_ref=RoutedExpertsRef", repr(item))


class TrajectoryValidityPredicatesTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("none_traj", None, True, False),
      ("string_traj", "failed", True, False),
      ("list_traj", [], True, False),
      (
          "failed_enum",
          {
              "status": agent_types.TrajectoryStatus.FAILED,
              "conversation_masks": np.ones(2),
          },
          True,
          False,
      ),
      (
          "failed_str",
          {"status": "failed", "conversation_masks": np.ones(2)},
          True,
          False,
      ),
      (
          "timeout_enum",
          {
              "status": agent_types.TrajectoryStatus.TIMEOUT,
              "conversation_masks": np.ones(2),
          },
          True,
          False,
      ),
      (
          "timeout_str",
          {"status": "timeout", "conversation_masks": np.ones(2)},
          True,
          False,
      ),
      (
          "env_timeout_enum",
          {
              "status": agent_types.TrajectoryStatus.ENV_TIMEOUT,
              "conversation_masks": np.ones(2),
          },
          True,
          False,
      ),
      (
          "env_timeout_str",
          {"status": "env_timeout", "conversation_masks": np.ones(2)},
          True,
          False,
      ),
      (
          "cancelled_enum",
          {
              "status": agent_types.TrajectoryStatus.CANCELLED,
              "conversation_masks": np.ones(2),
          },
          True,
          False,
      ),
      (
          "cancelled_str",
          {"status": "cancelled", "conversation_masks": np.ones(2)},
          True,
          False,
      ),
      (
          "succeeded_enum",
          {"status": agent_types.TrajectoryStatus.SUCCEEDED},
          False,
          True,
      ),
      ("succeeded_str", {"status": "succeeded"}, False, True),
      (
          "max_steps_unmasked",
          {"status": agent_types.TrajectoryStatus.MAX_STEPS_REACHED},
          False,
          True,
      ),
      (
          "max_context_unmasked",
          {"status": agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED},
          False,
          True,
      ),
      (
          "running",
          {"status": agent_types.TrajectoryStatus.RUNNING},
          False,
          True,
      ),
      ("missing_status", {}, False, True),
      (
          "max_steps_overlong_masked",
          {
              "status": agent_types.TrajectoryStatus.MAX_STEPS_REACHED,
              "conversation_masks": np.zeros(3),
          },
          False,
          False,
      ),
      (
          "max_context_overlong_masked",
          {
              "status": agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED,
              "conversation_masks": np.zeros(3),
          },
          False,
          False,
      ),
  )
  def test_status_and_validity_predicates_separate_overlong_from_invalid(
      self, traj, want_invalid_status, want_valid
  ):
    self.assertEqual(
        agent_types.has_invalid_trajectory_status(traj), want_invalid_status
    )
    self.assertEqual(agent_types.is_valid_trajectory_dict(traj), want_valid)
    item = agent_types.TrajectoryItem(prompt_id="p", traj=traj)
    self.assertEqual(item.has_invalid_status, want_invalid_status)
    self.assertEqual(item.is_valid, want_valid)


if __name__ == "__main__":
  absltest.main()
