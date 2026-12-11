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

"""Unit tests for RouterReplayAssembler."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.trajectory import router_replay_assembler as rra
from tunix.rl.common import packing


class RouterReplayAssemblerTest(parameterized.TestCase):

  def test_init_and_validate_bounds_errors(self):
    with self.assertRaises(ValueError):
      rra.RouterReplayAssembler(encode_mode="bad")  # pyrefly: ignore[bad-argument-type]

    asm = rra.RouterReplayAssembler(encode_mode="int16")
    # Turn 0 bounds: routed_len must be in [P, P + G].
    with self.assertRaisesRegex(ValueError, "smaller than prompt length"):
      asm.validate_tracked_bounds(
          turn_idx=0, echoed_prompt_length=3, raw_routed_len=2, n_sampled=2
      )
    with self.assertRaisesRegex(ValueError, "exceeds prompt \\+ sampled"):
      asm.validate_tracked_bounds(
          turn_idx=0, echoed_prompt_length=3, raw_routed_len=6, n_sampled=2
      )
    with self.assertRaisesRegex(ValueError, "Stale turn_idx"):
      asm.validate_tracked_bounds(
          turn_idx=1, echoed_prompt_length=3, raw_routed_len=3, n_sampled=1
      )

    # Commit Turn 0 without routing, then reject routing appearing on Turn 1.
    asm.commit_tracked_turn(
        turn_idx=0,
        echoed_prompt_length=2,
        n_sampled=1,
        n_close=0,
        encoded_routing=None,
    )
    self.assertFalse(asm.is_active)
    self.assertIsNone(asm.assemble())
    with self.assertRaisesRegex(ValueError, "first returned routed_experts"):
      asm.validate_presence(has_routed_experts=True)

  @parameterized.named_parameters(
      ("full_p_plus_g", False),
      ("vllm_p_plus_g_minus_1", True),
  )
  def test_tracked_delta_stitching_and_terminal_padding(
      self, excludes_last: bool
  ):
    shape = (2, 4)
    asm = rra.RouterReplayAssembler(encode_mode="int16")

    # Turn 0: P=3, G=3, n_close=2.
    r0_len = 3 + (2 if excludes_last else 3)
    r0 = np.arange(r0_len * 8, dtype=np.int16).reshape((r0_len,) + shape)
    c0 = asm.commit_tracked_turn(
        turn_idx=0,
        echoed_prompt_length=3,
        n_sampled=3,
        n_close=2,
        encoded_routing=asm.encode_pure(r0),
    )
    assert c0 is not None
    self.assertEqual(c0.prefill_record[1:], (0, 3))
    self.assertEqual(asm.cumulative_routed_tokens, r0_len)
    asm.attach_env_tokens(2)

    # Turn 1: prompt_len = 3 + 5 + 2 = 10; G=2, n_close=1.
    delta_prefill = 10 - r0_len
    r1_len = delta_prefill + (1 if excludes_last else 2)
    r1 = (1000 + np.arange(r1_len * 8, dtype=np.int16)).reshape(
        (r1_len,) + shape
    )
    c1 = asm.commit_tracked_turn(
        turn_idx=1,
        echoed_prompt_length=10,
        n_sampled=2,
        n_close=1,
        encoded_routing=asm.encode_pure(r1),
    )
    assert c1 is not None
    self.assertEqual(c1.prefill_record[1:], (r0_len, delta_prefill))
    self.assertEqual(c1.prev_env_routed_experts.shape, (2,) + shape)  # pyrefly: ignore[missing-attribute]
    # Attach terminal empty env_tokens (len 0) and verify (0, L, K) padding.
    asm.attach_env_tokens(0)

    self.assertTrue(asm.finalize_terminal_routing())
    # Idempotent on second call.
    self.assertFalse(asm.finalize_terminal_routing())
    self.assertEqual(asm.step_routings[1][1].shape, (0,) + shape)  # pyrefly: ignore[missing-attribute]

    assembled = asm.assemble()
    assert assembled is not None
    # Total tokens: 3 (prompt) + 5 (turn0 asst) + 2 (turn0 env) + 3 (turn1 asst)
    self.assertEqual(assembled.shape, (13,) + shape)
    n_trailing_pad = 2 if excludes_last else 1
    expected = np.concatenate(
        [
            r0,
            r1,
            np.full(
                (n_trailing_pad,) + shape,
                agent_types.UNSET_ROUTED_EXPERT,
                dtype=np.int16,
            ),
        ],
        axis=0,
    )
    np.testing.assert_array_equal(assembled, expected)

  def test_zero_generated_tokens_with_missing_close_and_r3(self):
    shape = (2, 4)
    # Case 1: Turn 0 has G=0, n_close=2 -> Turn 1 stitches both close tokens.
    asm = rra.RouterReplayAssembler(encode_mode="int16")
    r0 = np.full((3,) + shape, 5, dtype=np.int16)
    c0 = asm.commit_tracked_turn(
        turn_idx=0,
        echoed_prompt_length=3,
        n_sampled=0,
        n_close=2,
        encoded_routing=asm.encode_pure(r0),
    )
    assert c0 is not None
    self.assertEqual(c0.cur_assistant_routed_experts.shape, (0,) + shape)
    asm.attach_env_tokens(1)

    # Turn 1 prompt length = 3 (prompt) + 2 (close) + 1 (env) = 6; prefill=3.
    r1 = np.full((4,) + shape, 9, dtype=np.int16)  # 3 prefill + 1 sampled
    c1 = asm.commit_tracked_turn(
        turn_idx=1,
        echoed_prompt_length=6,
        n_sampled=1,
        n_close=0,
        encoded_routing=asm.encode_pure(r1),
    )
    assert c1 is not None
    self.assertEqual(c1.prev_assistant_routed_experts.shape, (2,) + shape)  # pyrefly: ignore[missing-attribute]
    self.assertEqual(c1.prev_env_routed_experts.shape, (1,) + shape)  # pyrefly: ignore[missing-attribute]
    assembled = asm.assemble()
    assert assembled is not None
    np.testing.assert_array_equal(assembled, np.concatenate([r0, r1], axis=0))

    # Case 2: Terminal G=0, n_close=2 pads both close tokens with UNSET.
    asm_term = rra.RouterReplayAssembler(encode_mode="int16")
    asm_term.commit_tracked_turn(
        turn_idx=0,
        echoed_prompt_length=3,
        n_sampled=0,
        n_close=2,
        encoded_routing=asm_term.encode_pure(r0),
    )
    assembled_term = asm_term.assemble()
    assert assembled_term is not None
    expected_term = np.concatenate(
        [
            r0,
            np.full((2,) + shape, agent_types.UNSET_ROUTED_EXPERT, np.int16),
        ],
        axis=0,
    )
    np.testing.assert_array_equal(assembled_term, expected_term)

  def test_single_generated_token_excludes_last_promotes_uint8_to_uint10(self):
    shape = (2, 4)
    asm = rra.RouterReplayAssembler(encode_mode="auto", num_experts=None)
    # Turn 0: P=3, G=1, excludes_last=True -> len(r0) == 3, so
    # step0.assistant_routed_experts is a 0-row (0, 2, 4) uint8 array.
    r0 = np.full((3,) + shape, 7, dtype=np.int16)
    enc0 = asm.encode_pure(r0)
    self.assertEqual(enc0.new_ep_enc, "uint8")
    c0 = asm.commit_tracked_turn(
        turn_idx=0,
        echoed_prompt_length=3,
        n_sampled=1,
        n_close=0,
        encoded_routing=enc0,
    )
    assert c0 is not None
    self.assertEqual(c0.cur_assistant_routed_experts.shape, (0,) + shape)
    asm.attach_env_tokens(1)

    # Turn 1: prompt_len = 3 + 1 + 1 = 5; prefill_delta = 2 (1 asst + 1 env);
    # expert ID 300 forces uint8 -> uint10 promotion including 0-row step0 asst.
    r1 = np.full((3,) + shape, 9, dtype=np.int16)  # 2 prefill + 1 sampled
    r1[-1, -1, -1] = 300
    enc1 = asm.encode_pure(r1)
    self.assertEqual(enc1.new_ep_enc, "uint10")
    c1 = asm.commit_tracked_turn(
        turn_idx=1,
        echoed_prompt_length=5,
        n_sampled=1,
        n_close=0,
        encoded_routing=enc1,
    )
    assert c1 is not None
    self.assertTrue(c1.promoted)
    self.assertEqual(asm.episode_encoding, "uint10")

    assembled = asm.assemble()
    assert assembled is not None
    self.assertEqual(
        packing.routed_experts_encoding(assembled, batched=False), "uint10"
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(assembled, batched=False),
        np.concatenate([r0, r1], axis=0),
    )

  def test_atomic_rollback_on_commit_failure_after_auto_tier_promotion(self):
    shape = (2, 4)
    asm = rra.RouterReplayAssembler(encode_mode="auto", num_experts=None)
    r0 = np.full((3,) + shape, 7, dtype=np.int16)
    asm.commit_tracked_turn(
        turn_idx=0,
        echoed_prompt_length=2,
        n_sampled=2,
        n_close=0,
        encoded_routing=asm.encode_pure(r0),
    )
    self.assertEqual(asm.episode_encoding, "uint8")
    asm.attach_env_tokens(2)

    # Encode Turn 1 with expert ID 300 (promotes uint8 -> uint10) but too few
    # rows to cover needed_asst(1) + env(2) == 3.
    r1_short = np.full((2,) + shape, 300, dtype=np.int16)
    enc1 = asm.encode_pure(r1_short)
    self.assertEqual(enc1.new_ep_enc, "uint10")

    with self.assertRaisesRegex(
        ValueError, "Mismatch between captured env_routed_experts length"
    ):
      asm.commit_tracked_turn(
          turn_idx=1,
          echoed_prompt_length=6,
          n_sampled=1,
          n_close=0,
          encoded_routing=enc1,
      )

    # Prior state must remain untouched at uint8 with 1 turn.
    self.assertEqual(asm.num_turns, 1)
    self.assertEqual(asm.episode_encoding, "uint8")
    self.assertEqual(asm.cumulative_routed_tokens, 3)
    self.assertEqual(
        packing.routed_experts_encoding(
            asm.prompt_routed_experts,  # pyrefly: ignore[bad-argument-type]
            batched=False,
        ),
        "uint8",
    )
    self.assertIsNone(asm.step_routings[0][1])

  def test_untracked_mode_multi_turn_and_tier_promotion(self):
    shape = (2, 4)
    asm = rra.RouterReplayAssembler(encode_mode="auto", num_experts=None)
    r0 = np.full((3,) + shape, 4, dtype=np.int16)
    c0 = asm.commit_untracked_turn(
        encoded_routing=asm.encode_pure(r0), prompt_len=1
    )
    assert c0 is not None
    self.assertEqual(c0.prefill_record[1:], (0, 1))
    self.assertEqual(asm.cumulative_routed_tokens, 3)

    r1 = np.full((2,) + shape, 300, dtype=np.int16)
    c1 = asm.commit_untracked_turn(encoded_routing=asm.encode_pure(r1))
    assert c1 is not None
    self.assertTrue(c1.promoted)
    self.assertEqual(c1.prefill_record[1:], (3, 0))
    self.assertEqual(asm.episode_encoding, "uint10")
    assembled = asm.assemble()
    assert assembled is not None
    np.testing.assert_array_equal(
        packing.decode_routed_experts(assembled, batched=False),
        np.concatenate([r0, r1], axis=0),
    )

    with self.assertRaisesRegex(ValueError, "no routed_experts at turn 2"):
      asm.commit_untracked_turn(encoded_routing=None)

    # Turn 0 with fewer routed rows than prompt_len fails atomically.
    asm_bad = rra.RouterReplayAssembler(encode_mode="auto", num_experts=None)
    r0_short = np.full((2,) + shape, 4, dtype=np.int16)
    with self.assertRaisesRegex(ValueError, "smaller than prompt length"):
      asm_bad.commit_untracked_turn(
          encoded_routing=asm_bad.encode_pure(r0_short), prompt_len=3
      )
    self.assertFalse(asm_bad.is_active)
    self.assertIsNone(asm_bad.episode_encoding)
    self.assertIsNone(asm_bad.prompt_routed_experts)
    self.assertEqual(asm_bad.num_turns, 0)

  def test_validate_encoded_tier_rejects_stale_promotion_and_mismatch(self):
    shape = (2, 4)
    asm = rra.RouterReplayAssembler(encode_mode="auto", num_experts=None)
    r0 = np.full((3,) + shape, 7, dtype=np.int16)
    asm.commit_tracked_turn(
        turn_idx=0,
        echoed_prompt_length=2,
        n_sampled=1,
        n_close=0,
        encoded_routing=asm.encode_pure(r0),
    )
    self.assertEqual(asm.episode_encoding, "uint8")

    stale_promotion = rra.EncodedTurnRouting(
        encoded_turn=np.zeros((1,) + shape, dtype=np.int16),
        new_ep_enc="int16",
        promoted_prompt=None,
        promoted_steps=[],  # len 0 != turn_idx 1
    )
    with self.assertRaisesRegex(ValueError, "Stale EncodedTurnRouting"):
      asm.commit_tracked_turn(
          turn_idx=1,
          echoed_prompt_length=3,
          n_sampled=1,
          n_close=0,
          encoded_routing=stale_promotion,
      )

    mismatched_tier = rra.EncodedTurnRouting(
        encoded_turn=np.zeros((1,) + shape, dtype=np.int16),
        new_ep_enc="int16",  # != active uint8 without promotion
        promoted_prompt=None,
        promoted_steps=None,
    )
    with self.assertRaisesRegex(ValueError, "does not match active episode"):
      asm.commit_tracked_turn(
          turn_idx=1,
          echoed_prompt_length=3,
          n_sampled=1,
          n_close=0,
          encoded_routing=mismatched_tier,
      )


if __name__ == "__main__":
  absltest.main()
