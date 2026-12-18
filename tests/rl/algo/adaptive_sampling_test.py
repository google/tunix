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

"""Unit tests for Reinforce-Ada per-prompt adaptive sampling decisions."""

from absl.testing import absltest
import numpy as np
from tunix.rl.algo import adaptive_sampling


class AdaptiveSamplingTest(absltest.TestCase):

  def _decide(
      self,
      rewards,
      *,
      valid_mask=None,
      round_idx=0,
      round_sizes=(4, 12, 16),
      target_group_size=8,
      min_per_class=1,
      reward_threshold=0.0,
      seed=0,
  ):
    if valid_mask is None:
      valid_mask = [True] * len(rewards)
    return adaptive_sampling.decide_round(
        rewards,
        valid_mask,
        round_idx=round_idx,
        round_sizes=round_sizes,
        target_group_size=target_group_size,
        min_per_class=min_per_class,
        reward_threshold=reward_threshold,
        rng=np.random.default_rng(seed),
    )

  def test_drops_easy_all_positive_prompt_on_round_zero(self):
    decision = self._decide([1.0, 1.0, 1.0, 1.0], round_idx=0)
    self.assertEqual(decision.action, "drop")
    self.assertEqual(decision.reason, "all_positive")
    self.assertEqual(
        (decision.pos_count, decision.neg_count, decision.invalid_count),
        (4, 0, 0),
    )

  def test_expands_all_negative_prompt_then_drops_on_last_round(self):
    d0 = self._decide([0.0] * 4, round_idx=0)
    self.assertEqual(d0.action, "expand")
    self.assertEqual(d0.reason, "all_negative")
    self.assertEqual(d0.extra_generations, 12)
    self.assertEqual((d0.pos_count, d0.neg_count, d0.invalid_count), (0, 4, 0))

    d1 = self._decide([0.0] * 16, round_idx=1)
    self.assertEqual(d1.action, "expand")
    self.assertEqual(d1.reason, "all_negative")
    self.assertEqual(d1.extra_generations, 16)

    d2 = self._decide([0.0] * 32, round_idx=2)
    self.assertEqual(d2.action, "drop")
    self.assertEqual(d2.reason, "exhausted")
    self.assertEqual((d2.pos_count, d2.neg_count, d2.invalid_count), (0, 32, 0))

  def test_pos_mode_tops_up_directly_to_target_group_size_when_mixed(self):
    # Mixed 4-sample probe with G=8 and schedule (4, 12, 16) tops up by 4,
    # rather than overshooting by 12.
    d0 = self._decide([0.0, 1.0, 0.0, 0.0], round_idx=0, min_per_class=1)
    self.assertEqual(d0.action, "expand")
    self.assertEqual(d0.reason, "top_up")
    self.assertEqual(d0.extra_generations, 4)
    self.assertEqual((d0.pos_count, d0.neg_count, d0.invalid_count), (1, 3, 0))

    d1 = self._decide([0.0, 1.0] + [0.0] * 6, round_idx=1, min_per_class=1)
    self.assertEqual(d1.action, "emit")
    self.assertEqual(d1.reason, "quota_met")
    self.assertEqual(d1.selected_indices, tuple(range(8)))

  def test_balance_mode_expands_until_min_per_class_or_last_round(self):
    # Only 1 positive on round 0 with min_per_class=4: uses full round_sizes[1].
    d0 = self._decide([0.0, 1.0, 0.0, 0.0], round_idx=0, min_per_class=4)
    self.assertEqual(d0.action, "expand")
    self.assertEqual(d0.reason, "under_quota")
    self.assertEqual(d0.extra_generations, 12)

    # Still only 2 positives at n=16: continues to final round.
    d1 = self._decide([1.0] * 2 + [0.0] * 14, round_idx=1, min_per_class=4)
    self.assertEqual(d1.action, "expand")
    self.assertEqual(d1.reason, "under_quota")
    self.assertEqual(d1.extra_generations, 16)

    # Final round at n=32 emits 8 even with only 2 positives (2 pos + 6 neg).
    rewards = [1.0] * 2 + [0.0] * 30
    d2 = self._decide(rewards, round_idx=2, min_per_class=4)
    self.assertEqual(d2.action, "emit")
    self.assertEqual(d2.reason, "exhausted")
    self.assertLen(d2.selected_indices, 8)
    self.assertEqual(sum(rewards[i] > 0.0 for i in d2.selected_indices), 2)
    self.assertEqual(sum(rewards[i] <= 0.0 for i in d2.selected_indices), 6)

  def test_balanced_downsampling_picks_half_and_half_when_available(self):
    rewards = [1.0] * 6 + [0.0] * 10
    d = self._decide(rewards, round_idx=1, min_per_class=4, target_group_size=8)
    self.assertEqual(d.action, "emit")
    self.assertLen(d.selected_indices, 8)
    self.assertEqual(list(d.selected_indices), sorted(set(d.selected_indices)))
    self.assertEqual(sum(rewards[i] > 0.0 for i in d.selected_indices), 4)
    self.assertEqual(sum(rewards[i] <= 0.0 for i in d.selected_indices), 4)

  def test_continuous_positive_untied_rewards_are_not_dropped_as_easy(self):
    d = self._decide(
        [0.2, 0.8, 0.5, 0.9],
        round_idx=0,
        round_sizes=(4, 4),
        target_group_size=4,
        min_per_class=1,
        reward_threshold=0.0,
    )
    # Untied rewards should not be dropped; with reward_threshold=0.0, neg is
    # empty so it expands once and then emits.
    self.assertEqual(d.action, "expand")
    d1 = self._decide(
        [0.2, 0.8, 0.5, 0.9, 0.3, 0.4, 0.6, 0.7],
        round_idx=1,
        round_sizes=(4, 4),
        target_group_size=4,
        min_per_class=1,
        reward_threshold=0.0,
    )
    self.assertEqual(d1.action, "emit")
    self.assertLen(d1.selected_indices, 4)

  def test_degenerate_invalid_group_expands_to_target_then_emits(self):
    d0 = self._decide([0.0] * 4, valid_mask=[False] * 4, round_idx=0)
    self.assertEqual(d0.action, "expand")
    self.assertEqual(d0.reason, "insufficient_valid")
    self.assertEqual(d0.extra_generations, 12)
    self.assertEqual((d0.pos_count, d0.neg_count, d0.invalid_count), (0, 0, 4))

    d1 = self._decide([0.0] * 16, valid_mask=[True] + [False] * 15, round_idx=1)
    self.assertEqual(d1.action, "emit")
    self.assertEqual(d1.reason, "degenerate_valid")
    self.assertEqual(d1.selected_indices, tuple(range(8)))
    self.assertEqual((d1.pos_count, d1.neg_count, d1.invalid_count), (0, 1, 15))

  def test_select_balanced_indices_backfills_from_invalid_and_validates(self):
    rng = np.random.default_rng(0)
    selected = adaptive_sampling.select_balanced_indices(
        [0], [1], [2, 3, 4], target_group_size=4, rng=rng
    )
    self.assertEqual(selected, (0, 1, 2, 3))
    with self.assertRaisesRegex(ValueError, "must lie in"):
      adaptive_sampling.select_balanced_indices([0], [1], [], 3, rng)

  def test_decide_round_validates_inputs(self):
    with self.assertRaisesRegex(ValueError, "round_idx"):
      self._decide([0.0, 1.0], round_idx=3)
    with self.assertRaisesRegex(ValueError, "valid_mask length"):
      self._decide([0.0, 1.0], valid_mask=[True])


if __name__ == "__main__":
  absltest.main()
