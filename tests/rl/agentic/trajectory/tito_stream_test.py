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

"""Unit tests for TitoTokenStream."""

from __future__ import annotations

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.trajectory import tito_stream
from tunix.rl.common import packing


def _i32(*vals: int) -> np.ndarray:
  return np.array(vals, dtype=np.int32)


def _f32(*vals: float) -> np.ndarray:
  return np.array(vals, dtype=np.float32)


class TitoTokenStreamTest(parameterized.TestCase):

  def test_init_validation(self):
    for bad in (0, -5, True, False, 1.5):
      with self.assertRaisesRegex(ValueError, "max_response_length"):
        tito_stream.TitoTokenStream(max_response_length=bad)  # pyrefly: ignore[bad-argument-type]
    for bad in (-1, True, 0.5):
      with self.assertRaisesRegex(ValueError, "max_close_tokens"):
        tito_stream.TitoTokenStream(max_close_tokens=bad)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(TypeError, "overlong_filter"):
      tito_stream.TitoTokenStream(overlong_filter=1)  # pyrefly: ignore[bad-argument-type]

  def test_plan_turn_staleness_is_o1_without_reconcatenating_history(self):
    stream = tito_stream.TitoTokenStream()
    plan0 = stream.plan_turn()
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1, 2),
        echoed_prompt_length=2,
        sampled_token_ids=_i32(10, 11),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.1, -0.2),
    )

    # Plan Turn 1 before env tokens, then mutate stream by committing env tokens
    # -> stale plan must fail fast in O(1).
    stale_plan = stream.plan_turn()
    self.assertTrue(stream.commit_env_tokens(_i32(30, 31), _i32(0, 0)))
    with self.assertRaisesRegex(ValueError, "Stale TurnPlan"):
      stream.commit_turn(
          plan=stale_plan,
          echoed_prompt_tokens=_i32(1, 2, 10, 11),
          echoed_prompt_length=4,
          sampled_token_ids=_i32(20),
          missing_close_token_ids=_i32(),
          sampled_logprobs=_f32(-0.3),
      )

    # Fresh Turn 1 plan commits without calling build_prompt_tokens() again.
    plan1 = stream.plan_turn()
    assert plan1.prompt_token_ids is not None
    with mock.patch.object(
        stream, "build_prompt_tokens", wraps=stream.build_prompt_tokens
    ) as build_spy:
      stream.commit_turn(
          plan=plan1,
          echoed_prompt_tokens=plan1.prompt_token_ids,
          echoed_prompt_length=int(plan1.prompt_token_ids.size),
          sampled_token_ids=_i32(20),
          missing_close_token_ids=_i32(),
          sampled_logprobs=_f32(-0.3),
      )
    build_spy.assert_not_called()

  def test_left_padded_turn0_prompt_with_r3_and_turn1_continuation(self):
    shape = (2, 4)
    stream = tito_stream.TitoTokenStream(
        max_close_tokens=1, routed_experts_encode_mode="int16"
    )
    # Left-padded Turn-0 prompt: 2 pad tokens + 3 real tokens [10, 11, 12].
    padded_p0 = _i32(0, 0, 10, 11, 12)
    plan0 = stream.plan_turn()
    r0 = np.arange(5 * 8, dtype=np.int16).reshape((5,) + shape)  # P=3 + G=2
    c0 = stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=padded_p0,
        echoed_prompt_length=3,
        sampled_token_ids=_i32(20, 21),
        missing_close_token_ids=_i32(99),
        sampled_logprobs=_f32(-0.1, -0.2),
        encoded_routing=stream.routing.encode_pure(r0),
    )
    np.testing.assert_array_equal(c0.prompt_tokens, padded_p0)
    self.assertEqual(c0.prompt_length, 3)
    self.assertEqual(stream.last_sampled_token_id, 21)
    self.assertTrue(stream.commit_env_tokens(_i32(30, 31), _i32(0, 0)))

    # Turn 1 continuation prompt unpads Turn-0: [10, 11, 12, 20, 21, 99, 30, 31]
    plan1 = stream.plan_turn()
    assert plan1.prompt_token_ids is not None
    np.testing.assert_array_equal(
        plan1.prompt_token_ids, [10, 11, 12, 20, 21, 99, 30, 31]
    )
    self.assertEqual(plan1.routed_experts_prompt_start, 5)
    self.assertEqual(plan1.expected_prefill_delta, 3)  # 1 close + 2 env

    # Left-padded echo on Turn 1 also matches after unpadding.
    padded_p1 = np.concatenate([_i32(0), plan1.prompt_token_ids])
    r1 = (100 + np.arange(4 * 8, dtype=np.int16)).reshape((4,) + shape)
    stream.commit_turn(
        plan=plan1,
        echoed_prompt_tokens=padded_p1,
        echoed_prompt_length=int(plan1.prompt_token_ids.size),
        sampled_token_ids=_i32(40),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.4),
        encoded_routing=stream.routing.encode_pure(r1),
    )

    tensors = stream.finalize(status=agent_types.TrajectoryStatus.SUCCEEDED)
    np.testing.assert_array_equal(tensors.prompt_tokens, padded_p0)
    self.assertEqual(tensors.prompt_length, 3)
    np.testing.assert_array_equal(
        tensors.conversation_tokens, [20, 21, 99, 30, 31, 40]
    )
    np.testing.assert_array_equal(
        tensors.conversation_masks, [1, 1, 0, 0, 0, 1]
    )
    self.assertEqual(tensors.assistant_turn_lengths, [2, 1])
    assert tensors.routed_experts is not None
    np.testing.assert_array_equal(
        tensors.routed_experts, np.concatenate([r0, r1], axis=0)
    )

  def test_commit_turn_enforces_max_generation_steps_bound(self):
    stream = tito_stream.TitoTokenStream(
        max_response_length=5, max_close_tokens=1
    )
    plan0 = stream.plan_turn()
    self.assertEqual(plan0.max_generation_steps, 4)

    with self.assertRaisesRegex(ValueError, "exceeding planned max_generation"):
      stream.commit_turn(
          plan=plan0,
          echoed_prompt_tokens=_i32(1, 2),
          echoed_prompt_length=2,
          sampled_token_ids=_i32(10, 11, 12, 13, 14),  # 5 > 4
          missing_close_token_ids=_i32(),
          sampled_logprobs=None,
      )
    self.assertEqual(stream.num_turns, 0)
    self.assertEqual(stream.response_token_count, 0)

    # Exact cap (4 sampled + 1 close = 5) succeeds.
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1, 2),
        echoed_prompt_length=2,
        sampled_token_ids=_i32(10, 11, 12, 13),
        missing_close_token_ids=_i32(99),
        sampled_logprobs=None,
    )
    self.assertEqual(stream.response_token_count, 5)
    self.assertEqual(stream.remaining_generation_budget(), 0)
    with self.assertRaisesRegex(ValueError, "budget exhausted"):
      stream.plan_turn()

  def test_commit_env_tokens_rejects_nonzero_masks_and_budget_overflow(self):
    stream = tito_stream.TitoTokenStream(
        max_response_length=6, max_close_tokens=1
    )
    with self.assertRaisesRegex(ValueError, "before Turn 0"):
      stream.commit_env_tokens(_i32(30), _i32(0))

    plan0 = stream.plan_turn()
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1),
        echoed_prompt_length=1,
        sampled_token_ids=_i32(10, 11),
        missing_close_token_ids=_i32(99),
        sampled_logprobs=None,
    )
    # Non-zero env_masks fails fast without mutating state.
    with self.assertRaisesRegex(ValueError, "only zeros"):
      stream.commit_env_tokens(_i32(30, 31), _i32(0, 1))
    self.assertEqual(stream.response_token_count, 3)

    # Length mismatch fails fast.
    with self.assertRaisesRegex(ValueError, "does not match env_masks length"):
      stream.commit_env_tokens(_i32(30, 31), _i32(0))

    # 3 used + 2 env + 1 close = 6 leaves 0 tokens for next turn -> False.
    self.assertFalse(stream.commit_env_tokens(_i32(30, 31), _i32(0, 0)))
    self.assertEqual(stream.response_token_count, 3)

    # 1 env token fits (3 + 1 + 1 = 5, 1 token left for Turn 1) -> True.
    self.assertTrue(stream.commit_env_tokens(_i32(30), _i32(0)))
    self.assertEqual(stream.response_token_count, 4)

    # Duplicate env commit on same turn fails fast.
    with self.assertRaisesRegex(ValueError, "already has env_tokens"):
      stream.commit_env_tokens(_i32(31), _i32(0))

  def test_atomic_rollback_on_commit_failure_after_auto_tier_promotion(self):
    shape = (2, 4)
    stream = tito_stream.TitoTokenStream(
        routed_experts_encode_mode="auto", routed_experts_num_experts=None
    )
    plan0 = stream.plan_turn()
    r0 = np.full((3,) + shape, 7, dtype=np.int16)
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1, 2),
        echoed_prompt_length=2,
        sampled_token_ids=_i32(10, 11),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.1, -0.2),
        encoded_routing=stream.routing.encode_pure(r0),
    )
    self.assertEqual(stream.routing.episode_encoding, "uint8")
    self.assertTrue(stream.commit_env_tokens(_i32(30, 31), _i32(0, 0)))

    plan1 = stream.plan_turn()
    assert plan1.prompt_token_ids is not None
    r1 = np.full((4,) + shape, 300, dtype=np.int16)  # promotes uint8 -> uint10
    enc1 = stream.routing.encode_pure(r1)
    self.assertEqual(enc1.new_ep_enc, "uint10")

    # Fail during assistant payload validation (bad logprobs length) AFTER
    # encode_pure promoted uint8 -> uint10.
    with self.assertRaisesRegex(ValueError, "sampled_logprobs shape"):
      stream.commit_turn(
          plan=plan1,
          echoed_prompt_tokens=plan1.prompt_token_ids,
          echoed_prompt_length=int(plan1.prompt_token_ids.size),
          sampled_token_ids=_i32(20, 21),
          missing_close_token_ids=_i32(),
          sampled_logprobs=_f32(-0.3),  # length 1 != 2
          encoded_routing=enc1,
      )

    # Stream and routing assembler remain strictly at Turn-0 uint8 state.
    self.assertEqual(stream.num_turns, 1)
    self.assertEqual(stream.response_token_count, 4)
    self.assertEqual(stream.routing.num_turns, 1)
    self.assertEqual(stream.routing.episode_encoding, "uint8")
    self.assertEqual(stream.routing.cumulative_routed_tokens, 3)

  def test_g0_close_and_g1_excludes_last_uint8_to_uint10_finalize(self):
    shape = (2, 4)
    # G=1, excludes_last=True on Turn 0 -> uint8 -> uint10 promotion on Turn 1
    # with G=0, missing_close=1.
    stream = tito_stream.TitoTokenStream(
        max_close_tokens=1,
        routed_experts_encode_mode="auto",
        routed_experts_num_experts=None,
    )
    plan0 = stream.plan_turn()
    r0 = np.full((2,) + shape, 5, dtype=np.int16)  # P=2, G=1, excludes_last
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1, 2),
        echoed_prompt_length=2,
        sampled_token_ids=_i32(10),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.1),
        encoded_routing=stream.routing.encode_pure(r0),
    )
    self.assertTrue(stream.commit_env_tokens(_i32(30), _i32(0)))

    plan1 = stream.plan_turn()
    assert plan1.prompt_token_ids is not None
    # Turn 1: prefill_delta = 2 (1 prev asst + 1 prev env), G=0, close=1.
    r1 = np.full((2,) + shape, 300, dtype=np.int16)
    stream.commit_turn(
        plan=plan1,
        echoed_prompt_tokens=plan1.prompt_token_ids,
        echoed_prompt_length=int(plan1.prompt_token_ids.size),
        sampled_token_ids=_i32(),
        missing_close_token_ids=_i32(99),
        sampled_logprobs=_f32(),
        encoded_routing=stream.routing.encode_pure(r1),
    )

    tensors = stream.finalize(status=agent_types.TrajectoryStatus.SUCCEEDED)
    np.testing.assert_array_equal(tensors.conversation_tokens, [10, 30, 99])
    np.testing.assert_array_equal(tensors.conversation_masks, [1, 0, 0])
    self.assertEqual(tensors.assistant_turn_lengths, [1, 0])
    assert tensors.routed_experts is not None
    self.assertEqual(
        packing.routed_experts_encoding(tensors.routed_experts, batched=False),
        "uint10",
    )
    expected_r3 = np.concatenate(
        [
            r0,
            r1,
            np.full((1,) + shape, agent_types.UNSET_ROUTED_EXPERT, np.int16),
        ],
        axis=0,
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(tensors.routed_experts, batched=False),
        expected_r3,
    )

  def test_finalize_topk_policy_versions_overlong_filter_and_empty_stream(self):
    empty = tito_stream.TitoTokenStream()
    empty_tensors = empty.finalize(
        status=agent_types.TrajectoryStatus.SUCCEEDED
    )
    self.assertIsNone(empty_tensors.prompt_tokens)
    self.assertIsNone(empty_tensors.prompt_length)
    self.assertEqual(empty_tensors.conversation_tokens.size, 0)
    self.assertIsNone(empty_tensors.old_logprobs)
    self.assertIsNone(empty_tensors.old_topk_token_ids)
    self.assertIsNone(empty_tensors.routed_experts)
    self.assertIsNone(empty_tensors.policy_versions)
    self.assertFalse(empty_tensors.masked_out)

    stream = tito_stream.TitoTokenStream(
        max_close_tokens=1, overlong_filter=True
    )
    plan0 = stream.plan_turn()
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1),
        echoed_prompt_length=1,
        sampled_token_ids=_i32(10, 11),
        missing_close_token_ids=_i32(99),
        sampled_logprobs=_f32(-0.1, -0.2),
        topk_token_ids=np.array([[10, 5], [11, 6]], dtype=np.int32),
        topk_logprobs=np.array([[-0.1, -2.0], [-0.2, -3.0]], dtype=np.float32),
        policy_version=4,
    )
    self.assertTrue(stream.commit_env_tokens(_i32(30), _i32(0)))
    plan1 = stream.plan_turn()
    assert plan1.prompt_token_ids is not None
    stream.commit_turn(
        plan=plan1,
        echoed_prompt_tokens=plan1.prompt_token_ids,
        echoed_prompt_length=int(plan1.prompt_token_ids.size),
        sampled_token_ids=_i32(20),
        missing_close_token_ids=_i32(),
        sampled_logprobs=None,  # fallback zero float32 logprobs
        topk_token_ids=np.array([[20, 7]], dtype=np.int32),
        topk_logprobs=np.array([[-0.5, -1.5]], dtype=np.float32),
        policy_version=5,
    )

    tensors = stream.finalize(
        status=agent_types.TrajectoryStatus.MAX_STEPS_REACHED
    )
    self.assertTrue(tensors.masked_out)
    self.assertTrue(
        stream.should_mask_out(agent_types.TrajectoryStatus.ENV_TIMEOUT)
    )
    env_timeout_tensors = stream.finalize(
        status=agent_types.TrajectoryStatus.ENV_TIMEOUT
    )
    self.assertTrue(env_timeout_tensors.masked_out)
    np.testing.assert_array_equal(
        env_timeout_tensors.conversation_masks, [0, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(tensors.conversation_masks, [0, 0, 0, 0, 0])
    assert tensors.old_logprobs is not None
    np.testing.assert_allclose(
        tensors.old_logprobs, [-0.1, -0.2, 0.0, 0.0, 0.0]
    )
    self.assertEqual(tensors.policy_versions, [4, 5])
    assert tensors.old_topk_token_ids is not None
    assert tensors.old_topk_logprobs is not None
    self.assertEqual(tensors.old_topk_token_ids.shape, (5, 2))
    np.testing.assert_array_equal(
        tensors.old_topk_token_ids[[0, 1, 4]], [[10, 5], [11, 6], [20, 7]]
    )
    np.testing.assert_array_equal(
        tensors.old_topk_token_ids[[2, 3]], [[0, 0], [0, 0]]
    )
    np.testing.assert_array_equal(tensors.old_topk_logprobs[[2, 3]], -np.inf)

  def test_validate_turn_echo_checks_length_mismatch_and_paired_r3_counts(self):
    stream = tito_stream.TitoTokenStream(routed_experts_encode_mode="int16")
    plan0 = stream.plan_turn()

    # Turn 0 echoed_prompt_length == 0 fails closed (e.g. empty error echo).
    with self.assertRaisesRegex(ValueError, "Turn 0 echoed_prompt_length"):
      stream.validate_turn_echo(
          plan=plan0,
          echoed_prompt_tokens=_i32(0),
          echoed_prompt_length=0,
          has_routed_experts=False,
      )
    with self.assertRaisesRegex(ValueError, "Turn 0 echoed_prompt_length"):
      stream.commit_turn(
          plan=plan0,
          echoed_prompt_tokens=_i32(),
          echoed_prompt_length=0,
          sampled_token_ids=_i32(10),
          missing_close_token_ids=_i32(),
          sampled_logprobs=None,
      )

    # echoed_prompt_length > len(echoed_prompt_tokens) fails fast.
    with self.assertRaisesRegex(ValueError, "exceeds echoed_prompt_tokens"):
      stream.validate_turn_echo(
          plan=plan0,
          echoed_prompt_tokens=_i32(1, 2),
          echoed_prompt_length=3,
          has_routed_experts=False,
      )

    # Paired routed_token_count / sampled_token_count check when R3 is active.
    with self.assertRaisesRegex(ValueError, "must be provided together"):
      stream.validate_turn_echo(
          plan=plan0,
          echoed_prompt_tokens=_i32(1, 2),
          echoed_prompt_length=2,
          has_routed_experts=True,
          routed_token_count=3,
      )
    with self.assertRaisesRegex(ValueError, "must be provided together"):
      stream.validate_turn_echo(
          plan=plan0,
          echoed_prompt_tokens=_i32(1, 2),
          echoed_prompt_length=2,
          has_routed_experts=True,
          sampled_token_count=2,
      )

    # Raw R3 bounds validation fails fast before off-loop encoding.
    with self.assertRaisesRegex(ValueError, "exceeds prompt \\+ sampled"):
      stream.validate_turn_echo(
          plan=plan0,
          echoed_prompt_tokens=_i32(1, 2),
          echoed_prompt_length=2,
          has_routed_experts=True,
          routed_token_count=5,
          sampled_token_count=2,
      )

    # Commit Turn 0, then verify Turn 1 prompt echo mismatch fails fast.
    r0 = np.full((3, 2, 4), 7, dtype=np.int16)
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1, 2),
        echoed_prompt_length=2,
        sampled_token_ids=_i32(10),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.1),
        encoded_routing=stream.routing.encode_pure(r0),
    )
    plan1 = stream.plan_turn()
    with self.assertRaisesRegex(ValueError, "differs from recorded history"):
      stream.validate_turn_echo(
          plan=plan1,
          echoed_prompt_tokens=_i32(1, 2, 99),
          echoed_prompt_length=3,
          has_routed_experts=True,
          routed_token_count=1,
          sampled_token_count=1,
      )

  def test_commit_env_and_turn_rolls_back_env_tokens_on_failure(self):
    shape = (2, 4)
    stream = tito_stream.TitoTokenStream(
        max_response_length=12,
        max_close_tokens=1,
        routed_experts_encode_mode="auto",
        routed_experts_num_experts=None,
    )
    r0 = np.full((3,) + shape, 7, dtype=np.int16)
    stream.commit_turn(
        plan=stream.plan_turn(),
        echoed_prompt_tokens=_i32(1, 2),
        echoed_prompt_length=2,
        sampled_token_ids=_i32(10, 11),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.1, -0.2),
        encoded_routing=stream.routing.encode_pure(r0),
    )
    prompt_before = stream.build_prompt_tokens().copy()
    version_before = stream._mutation_version  # pylint: disable=protected-access

    # Failure during commit_turn() must roll back env tokens, budget, version,
    # and routing state atomically.
    r1_promo = np.full((4,) + shape, 300, dtype=np.int16)
    enc1 = stream.routing.encode_pure(r1_promo)
    with self.assertRaisesRegex(ValueError, "sampled_logprobs shape"):
      stream.commit_env_and_turn(
          env_tokens=_i32(30, 31),
          env_masks=_i32(0, 0),
          echoed_prompt_tokens=_i32(1, 2, 10, 11, 30, 31),
          echoed_prompt_length=6,
          sampled_token_ids=_i32(20, 21),
          missing_close_token_ids=_i32(),
          sampled_logprobs=_f32(-0.3),  # length mismatch triggers rollback
          encoded_routing=enc1,
      )
    self.assertEqual(stream.num_turns, 1)
    self.assertEqual(stream.response_token_count, 2)
    self.assertEqual(stream._mutation_version, version_before)  # pylint: disable=protected-access
    self.assertEqual(stream.routing.num_turns, 1)
    self.assertEqual(stream.routing.episode_encoding, "uint8")
    self.assertEqual(stream.routing.cumulative_routed_tokens, 3)
    np.testing.assert_array_equal(stream.build_prompt_tokens(), prompt_before)

    # Subsequent valid commit_env_and_turn() succeeds cleanly without duplicate
    # env-token errors.
    stream.commit_env_and_turn(
        env_tokens=_i32(30, 31),
        env_masks=_i32(0, 0),
        echoed_prompt_tokens=_i32(1, 2, 10, 11, 30, 31),
        echoed_prompt_length=6,
        sampled_token_ids=_i32(20, 21),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.3, -0.4),
        encoded_routing=enc1,
    )
    self.assertEqual(stream.num_turns, 2)
    self.assertEqual(stream.response_token_count, 6)
    self.assertEqual(stream.routing.episode_encoding, "uint10")

  def test_max_context_length_caps_budget_and_rejects_overflow_env_tokens(self):
    stream = tito_stream.TitoTokenStream(
        max_response_length=100,
        max_context_length=10,
        max_close_tokens=1,
    )
    # Turn 0 prompt is 6 tokens (> max_context_length - max_response_length),
    # leaving only 10 - 6 - 2 - 1 = 1 token after Turn 0 commits 2 tokens.
    plan0 = stream.plan_turn()
    stream.commit_turn(
        plan=plan0,
        echoed_prompt_tokens=_i32(1, 2, 3, 4, 5, 6),
        echoed_prompt_length=6,
        sampled_token_ids=_i32(10, 11),
        missing_close_token_ids=_i32(),
        sampled_logprobs=_f32(-0.1, -0.2),
    )
    self.assertEqual(stream.remaining_generation_budget(), 1)
    # Appending 1 env token leaves 0 remaining tokens (no room for next turn).
    self.assertFalse(stream.commit_env_tokens(_i32(30), _i32(0)))
    self.assertEqual(stream.response_token_count, 2)


if __name__ == "__main__":
  absltest.main()
