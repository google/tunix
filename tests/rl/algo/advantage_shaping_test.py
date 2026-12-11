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

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.algo import advantage_shaping
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry


class AdvantageShapingTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='equal_to_threshold',
          rewards=[1.0, 1.0, 0.0, 0.0],
          lp_pass_rate_threshold=0.5,
      ),
      dict(
          testcase_name='below_threshold',
          rewards=[1.0, 0.0, 0.0, 0.0],
          lp_pass_rate_threshold=0.5,
      ),
      dict(
          testcase_name='zero_passing_with_zero_threshold',
          rewards=[0.0, 0.0, 0.0, 0.0],
          lp_pass_rate_threshold=0.0,
      ),
      dict(
          testcase_name='all_passing_with_unit_threshold',
          rewards=[1.0, 1.0, 1.0, 1.0],
          lp_pass_rate_threshold=1.0,
      ),
  )
  def test_length_penalty_below_or_equal_threshold_noop(
      self, rewards, lp_pass_rate_threshold
  ):
    rewards_arr = np.array(rewards, dtype=np.float32)
    pass_mask = rewards_arr > 0
    lengths = np.array([500, 200, 100, 300], dtype=np.float32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards_arr,
        pass_mask,
        lengths,
        num_generations=4,
        lp_pass_rate_threshold=lp_pass_rate_threshold,
    )

    np.testing.assert_allclose(penalized, rewards_arr)
    self.assertEqual(stats['length_penalty/applied_frac'], 0.0)
    self.assertEqual(stats['length_penalty/mean'], 0.0)

  def test_length_penalty_above_threshold_curve(self):
    # 3 of 4 pass -> pass_rate = 0.75 > 0.5.
    # Passing lengths are [40, 160, 300]; 25th percentile is l* = 100.0
    # (whereas min would be 40.0).
    # Trajectory 0: l=40  -> excess=-0.6 <= 0.2 (in grace zone) -> penalty 0.0
    # Trajectory 1: l=160 -> excess=0.6  -> (0.6 - 0.2)/0.8 = 0.5 -> penalty 0.2
    # Trajectory 2: l=300 -> excess=2.0  -> clipped to 1.0 -> penalty 0.4
    # Trajectory 3: l=500 -> failed trajectory -> penalty 0.0
    rewards = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    pass_mask = rewards > 0
    lengths = np.array([40, 160, 300, 500], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_pass_rate_threshold=0.5,
        lp_percentile=25.0,
        lp_max_penalty=0.4,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_ramp_exponent=1.0,
    )

    np.testing.assert_allclose(
        penalized,
        np.array([1.0, 0.8, 0.6, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 1.0)
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.6 / 3.0, places=6)

  @parameterized.named_parameters(
      dict(
          testcase_name='percentile_0_min',
          lp_percentile=0.0,
          expected_penalized=[1.0, 0.6, 0.6, 0.6],
          expected_mean=0.3,
      ),
      dict(
          testcase_name='percentile_50_median',
          lp_percentile=50.0,
          expected_penalized=[1.0, 1.0, 1.0, 0.6],
          expected_mean=0.1,
      ),
      dict(
          testcase_name='percentile_75',
          lp_percentile=75.0,
          expected_penalized=[1.0, 1.0, 1.0, 0.76],
          expected_mean=0.06,
      ),
  )
  def test_length_penalty_percentiles(
      self, lp_percentile, expected_penalized, expected_mean
  ):
    rewards = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, True])
    lengths = np.array([100, 200, 200, 400], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_percentile=lp_percentile,
        lp_grace_ratio=0.0,
        lp_saturation_ratio=1.0,
        lp_ramp_exponent=1.0,
        lp_max_penalty=0.4,
    )

    np.testing.assert_allclose(
        penalized,
        np.array(expected_penalized, dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 1.0)
    self.assertAlmostEqual(
        stats['length_penalty/mean'], expected_mean, places=6
    )

  def test_length_penalty_default_grace_and_saturation_boundaries(self):
    # Exercises default kwargs: lp_percentile=25.0 -> l* = 100.0,
    # lp_grace_ratio=0.2 (l=120 -> 0 penalty), midpoint (l=135 -> 0.2 penalty),
    # and lp_saturation_ratio=0.5 (l=150 -> max penalty 0.4).
    rewards = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, True, True])
    lengths = np.array([100, 100, 120, 135, 150], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=5,
    )

    np.testing.assert_allclose(
        penalized,
        np.array([1.0, 1.0, 1.0, 0.8, 0.6], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 1.0)
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.12, places=6)

  @parameterized.named_parameters(
      dict(
          testcase_name='at_default_threshold_noop',
          # 2/4 = 0.5 <= default threshold 0.5 -> no-op even with outlier l=500.
          rewards=[1.0, 1.0, 0.0, 0.0],
          lengths=[100, 500, 100, 100],
          num_generations=4,
          expected_penalized=[1.0, 1.0, 0.0, 0.0],
          expected_applied_frac=0.0,
          expected_mean=0.0,
      ),
      dict(
          testcase_name='above_default_threshold_applies',
          # 3/5 = 0.6 > default threshold 0.5 -> passing lengths [100, 100, 200]
          # give l* = 100.0; idx 2 excess 1.0 >= 0.5 -> max penalty 0.4.
          rewards=[1.0, 1.0, 1.0, 0.0, 0.0],
          lengths=[100, 100, 200, 500, 500],
          num_generations=5,
          expected_penalized=[1.0, 1.0, 0.6, 0.0, 0.0],
          expected_applied_frac=1.0,
          expected_mean=0.4 / 3.0,
      ),
  )
  def test_length_penalty_default_pass_rate_threshold(
      self,
      rewards,
      lengths,
      num_generations,
      expected_penalized,
      expected_applied_frac,
      expected_mean,
  ):
    rewards_arr = np.array(rewards, dtype=np.float32)
    pass_mask = rewards_arr > 0
    lengths_arr = np.array(lengths, dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards_arr,
        pass_mask,
        lengths_arr,
        num_generations=num_generations,
    )

    np.testing.assert_allclose(
        penalized,
        np.array(expected_penalized, dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(
        stats['length_penalty/applied_frac'], expected_applied_frac
    )
    self.assertAlmostEqual(
        stats['length_penalty/mean'], expected_mean, places=6
    )

  def test_length_penalty_zero_max_penalty_applies_zero_penalty(self):
    # Boundary check: lp_max_penalty=0.0 is valid (>= 0.0) and deducts 0 even
    # when the group clears the pass-rate threshold with long passing outliers.
    rewards = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, False])
    lengths = np.array([40, 160, 300, 500], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_max_penalty=0.0,
    )

    np.testing.assert_allclose(penalized, rewards, atol=1e-6)
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 1.0)
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='linear',
          lp_ramp_exponent=1.0,
          expected_penalized=[1.0, 1.0, 0.9, 0.6],
          expected_mean=0.5 / 4.0,
      ),
      dict(
          testcase_name='quadratic',
          lp_ramp_exponent=2.0,
          expected_penalized=[1.0, 1.0, 0.975, 0.6],
          expected_mean=0.425 / 4.0,
      ),
  )
  def test_length_penalty_ramp_exponent(
      self, lp_ramp_exponent, expected_penalized, expected_mean
  ):
    rewards = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, True])
    # l* = 100.0; l=125 has ramp_progress = 0.25; l=200 has ramp_progress = 1.0.
    lengths = np.array([100, 100, 125, 200], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_percentile=25.0,
        lp_grace_ratio=0.0,
        lp_saturation_ratio=1.0,
        lp_ramp_exponent=lp_ramp_exponent,
        lp_max_penalty=0.4,
    )

    np.testing.assert_allclose(
        penalized,
        np.array(expected_penalized, dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(
        stats['length_penalty/mean'], expected_mean, places=6
    )

  def test_length_penalty_multiple_groups_partial_application(self):
    # Group 0: 3/4 pass (> 0.5) -> penalties [0.0, 0.2, 0.4, 0.0].
    # Group 1: 1/4 pass (<= 0.5) -> no-op, penalties [0.0, 0.0, 0.0, 0.0].
    rewards = np.array(
        [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32
    )
    pass_mask = rewards > 0
    lengths = np.array([40, 160, 300, 500, 100, 500, 500, 500], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_pass_rate_threshold=0.5,
        lp_percentile=25.0,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
    )

    np.testing.assert_allclose(
        penalized,
        np.array([1.0, 0.8, 0.6, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 0.5)
    # 4 passing trajectories total across both groups; total penalty is 0.6.
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.6 / 4.0, places=6)

  def test_length_penalty_valid_mask_reduces_pass_rate_below_threshold(self):
    rewards = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, False])
    valid_mask = np.array([True, True, False, True])
    lengths = np.array([100, 300, 500, 200], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_pass_rate_threshold=0.5,
        valid_mask=valid_mask,
    )

    np.testing.assert_allclose(penalized, rewards)
    self.assertEqual(stats['length_penalty/applied_frac'], 0.0)
    self.assertEqual(stats['length_penalty/mean'], 0.0)

  def test_length_penalty_valid_mask_excludes_invalid_from_percentile_and_stats(
      self,
  ):
    # Trajectory 3 has passed=True and huge length=1000, but valid_mask=False.
    # Valid passing lengths are [40, 160, 300] -> l* = 100.0.
    rewards = np.array([1.0, 1.0, 1.0, 2.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, True])
    valid_mask = np.array([True, True, True, False])
    lengths = np.array([40, 160, 300, 1000], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_pass_rate_threshold=0.5,
        lp_percentile=25.0,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
        valid_mask=valid_mask,
    )

    np.testing.assert_allclose(
        penalized,
        np.array([1.0, 0.8, 0.6, 2.0], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 1.0)
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.6 / 3.0, places=6)

  @parameterized.named_parameters(
      dict(testcase_name='zero_l_star', lengths=[0, 0, 200, 300]),
      dict(testcase_name='negative_l_star', lengths=[-10, -5, 200, 300]),
  )
  def test_length_penalty_non_positive_l_star_skips_group(self, lengths):
    rewards = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, True])

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        np.array(lengths, dtype=np.float32),
        num_generations=4,
        lp_percentile=25.0,
    )

    self.assertTrue(bool(np.all(np.isfinite(penalized))))
    np.testing.assert_allclose(penalized, rewards)
    self.assertEqual(stats['length_penalty/applied_frac'], 0.0)
    self.assertEqual(stats['length_penalty/mean'], 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='nan_in_passing',
          lengths=[np.nan, 100.0, 200.0, 300.0],
          lp_percentile=25.0,
      ),
      dict(
          testcase_name='all_pos_inf_in_passing',
          lengths=[np.inf, np.inf, np.inf, np.inf],
          lp_percentile=25.0,
      ),
      dict(
          testcase_name='pos_inf_at_percentile',
          lengths=[100.0, 100.0, 200.0, np.inf],
          lp_percentile=75.0,
      ),
      dict(
          testcase_name='pos_inf_above_percentile',
          lengths=[100.0, 100.0, 200.0, np.inf],
          lp_percentile=25.0,
      ),
      dict(
          testcase_name='neg_inf_in_passing',
          lengths=[-np.inf, 100.0, 200.0, 300.0],
          lp_percentile=50.0,
      ),
  )
  def test_length_penalty_non_finite_passing_lengths_skips_group(
      self, lengths, lp_percentile
  ):
    rewards = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, True])

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        np.array(lengths, dtype=np.float32),
        num_generations=4,
        lp_percentile=lp_percentile,
    )

    self.assertTrue(bool(np.all(np.isfinite(penalized))))
    np.testing.assert_allclose(penalized, rewards)
    self.assertEqual(stats['length_penalty/applied_frac'], 0.0)
    self.assertEqual(stats['length_penalty/mean'], 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='nan_in_invalid_slot',
          pass_mask=[True, True, True, True],
          valid_mask=[True, True, True, False],
          lengths=[40.0, 160.0, 300.0, np.nan],
          rewards=[1.0, 1.0, 1.0, 2.0],
          expected_penalized=[1.0, 0.8, 0.6, 2.0],
      ),
      dict(
          testcase_name='pos_inf_in_failing_slot',
          pass_mask=[True, True, True, False],
          valid_mask=None,
          lengths=[40.0, 160.0, 300.0, np.inf],
          rewards=[1.0, 1.0, 1.0, 0.0],
          expected_penalized=[1.0, 0.8, 0.6, 0.0],
      ),
  )
  def test_length_penalty_ignores_non_finite_lengths_outside_valid_passing(
      self, pass_mask, valid_mask, lengths, rewards, expected_penalized
  ):
    penalized, stats = advantage_shaping.group_relative_length_penalty(
        np.array(rewards, dtype=np.float32),
        np.array(pass_mask, dtype=bool),
        np.array(lengths, dtype=np.float32),
        num_generations=4,
        lp_pass_rate_threshold=0.5,
        lp_percentile=25.0,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
        valid_mask=(
            None if valid_mask is None else np.array(valid_mask, dtype=bool)
        ),
    )

    self.assertTrue(bool(np.all(np.isfinite(penalized))))
    np.testing.assert_allclose(
        penalized,
        np.array(expected_penalized, dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 1.0)
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.6 / 3.0, places=6)

  def test_length_penalty_non_finite_group_does_not_affect_healthy_group(self):
    # Group 0 has a NaN passing length -> skipped.
    # Group 1 is healthy (3/4 pass) -> penalties [0.0, 0.2, 0.4, 0.0].
    rewards = np.array(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32
    )
    pass_mask = rewards > 0
    lengths = np.array(
        [np.nan, 100.0, 200.0, 300.0, 40.0, 160.0, 300.0, 500.0],
        dtype=np.float32,
    )

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_pass_rate_threshold=0.5,
        lp_percentile=25.0,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
    )

    self.assertTrue(bool(np.all(np.isfinite(penalized))))
    np.testing.assert_allclose(
        penalized,
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.6, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 0.5)
    # 7 valid passing trajectories total; total penalty is 0.6.
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.6 / 7.0, places=6)

  def test_length_penalty_empty_batch(self):
    rewards = np.array([], dtype=np.float32)
    pass_mask = np.array([], dtype=bool)
    lengths = np.array([], dtype=np.int32)

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
    )

    self.assertEqual(penalized.shape, (0,))
    self.assertEqual(penalized.dtype, np.float32)
    self.assertFalse(np.shares_memory(rewards, penalized))
    self.assertEqual(
        stats,
        {
            'length_penalty/mean': 0.0,
            'length_penalty/applied_frac': 0.0,
        },
    )

  def test_length_penalty_flattens_2d_inputs_without_mutating_rewards(self):
    rewards = np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    rewards_copy = rewards.copy()
    pass_mask = np.array([[True, True, True, False]])
    lengths = np.array([[40, 160, 300, 500]], dtype=np.int64)

    penalized, _ = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
    )

    self.assertEqual(penalized.shape, (4,))
    self.assertEqual(penalized.dtype, np.float32)
    np.testing.assert_array_equal(rewards, rewards_copy)
    np.testing.assert_allclose(
        penalized, np.array([1.0, 0.8, 0.6, 0.0], dtype=np.float32), atol=1e-6
    )

  def test_length_penalty_flattens_2d_valid_mask(self):
    # Two groups of 4 laid out as (2, 4):
    # Group 0: idx 3 is invalid (l=1000) -> valid passing lengths [40, 160, 300]
    # give l* = 100.0 and penalties [0.0, 0.2, 0.4, 0.0].
    # Group 1: idx 2 is invalid -> valid pass rate 2/4 = 0.5 <= 0.5 -> no-op.
    rewards = np.array(
        [[1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 0.0]], dtype=np.float64
    )
    pass_mask = np.array([[True, True, True, True], [True, True, True, False]])
    valid_mask = np.array(
        [[True, True, True, False], [True, True, False, True]]
    )
    lengths = np.array(
        [[40, 160, 300, 1000], [100, 300, 500, 200]], dtype=np.int64
    )

    penalized, stats = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_pass_rate_threshold=0.5,
        lp_percentile=25.0,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
        valid_mask=valid_mask,
    )

    self.assertEqual(penalized.shape, (8,))
    self.assertEqual(penalized.dtype, np.float32)
    np.testing.assert_allclose(
        penalized,
        np.array([1.0, 0.8, 0.6, 2.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['length_penalty/applied_frac'], 0.5)
    # 5 valid passing trajectories across both groups; total penalty is 0.6.
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.6 / 5.0, places=6)

  def test_length_penalty_does_not_mutate_contiguous_float32_rewards(self):
    rewards = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    rewards_copy = rewards.copy()
    pass_mask = np.array([True, True, True, False])
    lengths = np.array([40, 160, 300, 500], dtype=np.int32)

    penalized, _ = advantage_shaping.group_relative_length_penalty(
        rewards,
        pass_mask,
        lengths,
        num_generations=4,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
    )

    np.testing.assert_array_equal(rewards, rewards_copy)
    self.assertFalse(np.shares_memory(rewards, penalized))
    np.testing.assert_allclose(
        penalized, np.array([1.0, 0.8, 0.6, 0.0], dtype=np.float32), atol=1e-6
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='negative_pass_rate_threshold',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_pass_rate_threshold=-0.1),
      ),
      dict(
          testcase_name='pass_rate_threshold_above_one',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_pass_rate_threshold=1.1),
      ),
      dict(
          testcase_name='saturation_equal_to_grace',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_grace_ratio=0.2, lp_saturation_ratio=0.2),
      ),
      dict(
          testcase_name='saturation_less_than_grace',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_grace_ratio=0.5, lp_saturation_ratio=0.2),
      ),
      dict(
          testcase_name='negative_grace_ratio',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_grace_ratio=-0.1, lp_saturation_ratio=0.5),
      ),
      dict(
          testcase_name='ramp_exponent_below_one',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_ramp_exponent=0.5),
      ),
      dict(
          testcase_name='zero_ramp_exponent',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_ramp_exponent=0.0),
      ),
      dict(
          testcase_name='negative_ramp_exponent',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_ramp_exponent=-1.0),
      ),
      dict(
          testcase_name='negative_max_penalty',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_max_penalty=-0.1),
      ),
      dict(
          testcase_name='percentile_below_zero',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_percentile=-1.0),
      ),
      dict(
          testcase_name='percentile_equal_to_hundred',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_percentile=100.0),
      ),
      dict(
          testcase_name='percentile_above_hundred',
          batch_size=4,
          num_generations=4,
          kwargs=dict(lp_percentile=101.0),
      ),
      dict(
          testcase_name='zero_num_generations',
          batch_size=4,
          num_generations=0,
          kwargs={},
      ),
      dict(
          testcase_name='negative_num_generations',
          batch_size=4,
          num_generations=-2,
          kwargs={},
      ),
      dict(
          testcase_name='empty_batch_zero_num_generations',
          batch_size=0,
          num_generations=0,
          kwargs={},
      ),
      dict(
          testcase_name='batch_not_divisible_by_num_generations',
          batch_size=5,
          num_generations=4,
          kwargs={},
      ),
  )
  def test_length_penalty_invalid_arguments_raise_value_error(
      self,
      batch_size,
      num_generations,
      kwargs,
  ):
    rewards = np.ones(batch_size, dtype=np.float32)
    pass_mask = np.ones(batch_size, dtype=bool)
    lengths = np.full(batch_size, 100, dtype=np.int32)

    with self.assertRaises(ValueError):
      advantage_shaping.group_relative_length_penalty(
          rewards,
          pass_mask,
          lengths,
          num_generations=num_generations,
          **kwargs,
      )

  @parameterized.product(
      arg_name=(
          'lp_pass_rate_threshold',
          'lp_percentile',
          'lp_grace_ratio',
          'lp_saturation_ratio',
          'lp_ramp_exponent',
          'lp_max_penalty',
      ),
      bad_value=(float('nan'), float('inf'), float('-inf')),
  )
  def test_length_penalty_non_finite_arguments_raise_value_error(
      self, arg_name, bad_value
  ):
    rewards = np.ones(4, dtype=np.float32)
    pass_mask = np.ones(4, dtype=bool)
    lengths = np.full(4, 100, dtype=np.int32)

    with self.assertRaisesRegex(ValueError, f'{arg_name} must be finite'):
      advantage_shaping.group_relative_length_penalty(
          rewards,
          pass_mask,
          lengths,
          num_generations=4,
          **{arg_name: bad_value},
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='passed_shorter',
          passed=[True, True],
          lengths=[100, 100, 100, 100],
          valid_mask=None,
          expected_regex='passed size',
      ),
      dict(
          testcase_name='lengths_longer',
          passed=[True, True, True, True],
          lengths=[100, 100, 100, 100, 100],
          valid_mask=None,
          expected_regex='lengths size',
      ),
      dict(
          testcase_name='valid_mask_shorter',
          passed=[True, True, True, True],
          lengths=[100, 100, 100, 100],
          valid_mask=[True, True],
          expected_regex='valid_mask size',
      ),
  )
  def test_length_penalty_mismatched_input_sizes_raise_value_error(
      self, passed, lengths, valid_mask, expected_regex
  ):
    rewards = np.ones(4, dtype=np.float32)
    with self.assertRaisesRegex(ValueError, expected_regex):
      advantage_shaping.group_relative_length_penalty(
          rewards,
          np.asarray(passed, dtype=bool),
          np.asarray(lengths, dtype=np.int32),
          num_generations=4,
          valid_mask=(
              None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
          ),
      )

  def test_quality_from_ranks_strict_ordering_and_non_passing_invariance(self):
    # Passing indices [1, 2, 3] have ranks [30.0, -5.0, 12.5] -> 1-indexed
    # ranks [3.0, 1.0, 2.0] across P=3 passes. With max discount 0.5, passing
    # qualities are [0.5, 1.0, 0.75]. Non-passing indices [0, 4] receive 1.0
    # regardless of extreme low/high rank values (-100.0 and 999.0).
    ranks = np.array([-100.0, 30.0, -5.0, 12.5, 999.0], dtype=np.float32)
    pass_mask = np.array([False, True, True, True, False])

    qualities = advantage_shaping.quality_from_ranks(
        ranks,
        num_generations=5,
        passed=pass_mask,
        max_rank_quality_discount=0.5,
    )

    self.assertEqual(qualities.shape, (5,))
    self.assertEqual(qualities.dtype, np.float32)
    np.testing.assert_allclose(
        qualities,
        np.array([1.0, 0.5, 1.0, 0.75, 1.0], dtype=np.float32),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='two_way_tie_at_best',
          # Tie ranks [(1+2)/2, (1+2)/2, 3] = [1.5, 1.5, 3.0], P=3, max=0.4 ->
          # discounts [0.1, 0.1, 0.4] -> qualities [0.9, 0.9, 0.6].
          ranks=[10.0, 10.0, 30.0],
          pass_mask=[True, True, True],
          num_generations=3,
          max_discount=0.4,
          expected_qualities=[0.9, 0.9, 0.6],
      ),
      dict(
          testcase_name='partial_tie_in_middle_with_unique_extremes',
          # Tie ranks [1.0, 4.0, 2.5, 2.5], P=4, max=0.6 ->
          # discounts [0.0, 0.6, 0.3, 0.3] -> qualities [1.0, 0.4, 0.7, 0.7].
          ranks=[5.0, 20.0, 10.0, 10.0],
          pass_mask=[True, True, True, True],
          num_generations=4,
          max_discount=0.6,
          expected_qualities=[1.0, 0.4, 0.7, 0.7],
      ),
      dict(
          testcase_name='three_way_tie_with_unique_worst',
          # Tie ranks [2.0, 4.0, 2.0, 2.0], P=4, max=0.6 ->
          # discounts [0.2, 0.6, 0.2, 0.2] -> qualities [0.8, 0.4, 0.8, 0.8].
          ranks=[10.0, 50.0, 10.0, 10.0],
          pass_mask=[True, True, True, True],
          num_generations=4,
          max_discount=0.6,
          expected_qualities=[0.8, 0.4, 0.8, 0.8],
      ),
      dict(
          testcase_name='all_tied_passing_ranks',
          # P=3 equal passing ranks get avg rank (3 + 1) / 2 = 2.0 ->
          # 1.0 - 0.5 * 0.5 = 0.75; non-passing index 3 stays 1.0.
          ranks=[7.0, 7.0, 7.0, 1.0],
          pass_mask=[True, True, True, False],
          num_generations=4,
          max_discount=0.5,
          expected_qualities=[0.75, 0.75, 0.75, 1.0],
      ),
  )
  def test_quality_from_ranks_tie_breaking(
      self,
      ranks,
      pass_mask,
      num_generations,
      max_discount,
      expected_qualities,
  ):
    qualities = advantage_shaping.quality_from_ranks(
        np.array(ranks, dtype=np.float32),
        num_generations=num_generations,
        passed=np.array(pass_mask, dtype=bool),
        max_rank_quality_discount=max_discount,
    )

    self.assertEqual(qualities.dtype, np.float32)
    np.testing.assert_allclose(
        qualities,
        np.array(expected_qualities, dtype=np.float32),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='zero_passing',
          ranks=[1.0, 2.0, 3.0, 4.0],
          pass_mask=[False, False, False, False],
          num_generations=4,
          expected_qualities=[1.0, 1.0, 1.0, 1.0],
      ),
      dict(
          testcase_name='single_passing',
          ranks=[4.0, 1.0, 2.0, 3.0],
          pass_mask=[False, True, False, False],
          num_generations=4,
          expected_qualities=[1.0, 1.0, 1.0, 1.0],
      ),
      dict(
          testcase_name='group_size_one',
          ranks=[10.0, 20.0],
          pass_mask=[True, True],
          num_generations=1,
          expected_qualities=[1.0, 1.0],
      ),
  )
  def test_quality_from_ranks_fewer_than_two_passing_returns_ones(
      self, ranks, pass_mask, num_generations, expected_qualities
  ):
    qualities = advantage_shaping.quality_from_ranks(
        np.array(ranks, dtype=np.float32),
        num_generations=num_generations,
        passed=np.array(pass_mask, dtype=bool),
    )

    self.assertEqual(qualities.dtype, np.float32)
    self.assertTrue(bool(np.all(np.isfinite(qualities))))
    np.testing.assert_array_equal(
        qualities, np.array(expected_qualities, dtype=np.float32)
    )

  def test_quality_from_ranks_passed_none_treats_all_as_passing(self):
    # Exercises default passed=None and default max_rank_quality_discount=0.5.
    ranks = np.array([30.0, 10.0, 20.0], dtype=np.float32)

    qualities = advantage_shaping.quality_from_ranks(ranks, num_generations=3)

    self.assertEqual(qualities.dtype, np.float32)
    np.testing.assert_allclose(
        qualities,
        np.array([0.5, 1.0, 0.75], dtype=np.float32),
        atol=1e-6,
    )

  def test_quality_from_ranks_multiple_groups_isolated(self):
    # Group 0 (1 pass < 2): all [1.0, 1.0, 1.0, 1.0].
    # Group 1 (2-way tie + 1 worse + 1 fail, max=0.6): tie ranks [1.5, 1.5, 3.0]
    #   with P=3 -> [0.85, 0.85, 0.4, 1.0].
    # Group 2 (4 distinct passes on [100..400] scale, max=0.6): ranks
    #   [1.0, 3.0, 2.0, 4.0] with P=4 -> [1.0, 0.6, 0.8, 0.4].
    ranks = np.array(
        [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            5.0,
            9.0,
            0.0,
            100.0,
            300.0,
            200.0,
            400.0,
        ],
        dtype=np.float32,
    )
    pass_mask = np.array([
        False,
        True,
        False,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ])

    qualities = advantage_shaping.quality_from_ranks(
        ranks,
        num_generations=4,
        passed=pass_mask,
        max_rank_quality_discount=0.6,
    )

    self.assertEqual(qualities.shape, (12,))
    self.assertEqual(qualities.dtype, np.float32)
    np.testing.assert_allclose(
        qualities,
        np.array(
            [
                1.0,
                1.0,
                1.0,
                1.0,
                0.85,
                0.85,
                0.4,
                1.0,
                1.0,
                0.6,
                0.8,
                0.4,
            ],
            dtype=np.float32,
        ),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='zero_discount',
          max_discount=0.0,
          expected_qualities=[1.0, 1.0, 1.0, 1.0],
      ),
      dict(
          testcase_name='full_discount',
          max_discount=1.0,
          expected_qualities=[1.0, 0.5, 0.0, 1.0],
      ),
      dict(
          testcase_name='custom_discount',
          max_discount=0.2,
          expected_qualities=[1.0, 0.9, 0.8, 1.0],
      ),
  )
  def test_quality_from_ranks_max_discount_parameter(
      self, max_discount, expected_qualities
  ):
    ranks = np.array([1.0, 2.0, 3.0, 99.0], dtype=np.float32)
    pass_mask = np.array([True, True, True, False])

    qualities = advantage_shaping.quality_from_ranks(
        ranks,
        num_generations=4,
        passed=pass_mask,
        max_rank_quality_discount=max_discount,
    )

    self.assertEqual(qualities.dtype, np.float32)
    np.testing.assert_allclose(
        qualities,
        np.array(expected_qualities, dtype=np.float32),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='list_of_floats',
          ranks=[-2.5, 0.0, 3.5, 1.0],
          pass_mask=[True, False, True, True],
          expected_qualities=[1.0, 1.0, 0.5, 0.75],
      ),
      dict(
          testcase_name='tuple_of_ints',
          ranks=(-10, 5, 0, 2),
          pass_mask=(True, True, False, True),
          expected_qualities=[1.0, 0.5, 1.0, 0.75],
      ),
  )
  def test_quality_from_ranks_accepts_python_sequences(
      self, ranks, pass_mask, expected_qualities
  ):
    qualities = advantage_shaping.quality_from_ranks(
        ranks,
        num_generations=4,
        passed=pass_mask,
        max_rank_quality_discount=0.5,
    )

    self.assertIsInstance(qualities, np.ndarray)
    self.assertEqual(qualities.shape, (4,))
    self.assertEqual(qualities.dtype, np.float32)
    np.testing.assert_allclose(
        qualities,
        np.array(expected_qualities, dtype=np.float32),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(testcase_name='float64', rank_dtype=np.float64),
      dict(testcase_name='int64', rank_dtype=np.int64),
  )
  def test_quality_from_ranks_flattens_2d_inputs_without_mutating_inputs(
      self, rank_dtype
  ):
    ranks = np.array([[30, -5], [10, 20]], dtype=rank_dtype)
    ranks_copy = ranks.copy()
    pass_mask = np.array([[True, True], [False, True]])
    pass_mask_copy = pass_mask.copy()

    qualities = advantage_shaping.quality_from_ranks(
        ranks,
        num_generations=4,
        passed=pass_mask,
        max_rank_quality_discount=0.5,
    )

    self.assertEqual(qualities.shape, (4,))
    self.assertEqual(qualities.dtype, np.float32)
    np.testing.assert_array_equal(ranks, ranks_copy)
    np.testing.assert_array_equal(pass_mask, pass_mask_copy)
    np.testing.assert_allclose(
        qualities,
        np.array([0.5, 1.0, 1.0, 0.75], dtype=np.float32),
        atol=1e-6,
    )

  def test_quality_from_ranks_empty_batch(self):
    ranks = np.array([], dtype=np.float64)

    qualities = advantage_shaping.quality_from_ranks(ranks, num_generations=4)

    self.assertEqual(qualities.shape, (0,))
    self.assertEqual(qualities.dtype, np.float32)
    self.assertFalse(np.shares_memory(ranks, qualities))

  @parameterized.named_parameters(
      dict(
          testcase_name='zero_num_generations',
          batch_size=4,
          num_generations=0,
          error_regex='positive',
      ),
      dict(
          testcase_name='negative_num_generations',
          batch_size=4,
          num_generations=-2,
          error_regex='positive',
      ),
      dict(
          testcase_name='batch_not_divisible_by_num_generations',
          batch_size=5,
          num_generations=4,
          error_regex='divisible',
      ),
  )
  def test_quality_from_ranks_invalid_group_size_raises_value_error(
      self, batch_size, num_generations, error_regex
  ):
    ranks = np.arange(batch_size, dtype=np.float32)

    with self.assertRaisesRegex(ValueError, error_regex):
      advantage_shaping.quality_from_ranks(
          ranks, num_generations=num_generations
      )

  def test_hard_mask_token_advantages_1d_broadcast_and_truth_table(self):
    # Exercises Eq. MASK: A_hat_{i,t} = (1 - h_{i,t}) * A_i * 1[t in T_i]
    # across positive (2.5), negative (-1.5), and zero (0.0) 1D advantages,
    # covering all 4 (token_flags, completion_mask) pairs:
    # (0, 1) -> A_i, (1, 1) -> 0.0, (0, 0) -> 0.0, (1, 0) -> 0.0.
    seq_advantages = np.array([2.5, -1.5, 0.0], dtype=np.float32)
    token_flags = np.array(
        [
            [0, 1, 0, 1, 0],
            [1, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
        ],
        dtype=np.int32,
    )
    completion_mask = np.array(
        [
            [1, 1, 0, 0, 1],
            [1, 1, 0, 1, 0],
            [1, 1, 0, 0, 1],
        ],
        dtype=np.int32,
    )

    masked = advantage_shaping.hard_mask_token_advantages(
        seq_advantages, token_flags, completion_mask
    )

    self.assertEqual(masked.shape, (3, 5))
    self.assertEqual(masked.dtype, np.float32)
    self.assertTrue(bool(np.all(np.isfinite(masked))))
    np.testing.assert_allclose(
        masked,
        np.array(
            [
                [2.5, 0.0, 0.0, 0.0, 2.5],
                [0.0, -1.5, 0.0, -1.5, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        atol=1e-6,
    )

  def test_hard_mask_token_advantages_2d_elementwise(self):
    seq_advantages = np.array(
        [[1.25, -2.5, 3.0, 4.5], [-0.5, 0.0, -1.75, 2.25]],
        dtype=np.float32,
    )
    token_flags = np.array([[0, 0, 1, 1], [0, 0, 0, 1]], dtype=np.int32)
    completion_mask = np.array([[1, 1, 1, 0], [0, 1, 1, 1]], dtype=np.int32)

    masked = advantage_shaping.hard_mask_token_advantages(
        seq_advantages, token_flags, completion_mask
    )

    self.assertEqual(masked.shape, (2, 4))
    self.assertEqual(masked.dtype, np.float32)
    np.testing.assert_allclose(
        masked,
        np.array(
            [[1.25, -2.5, 0.0, 0.0], [0.0, 0.0, -1.75, 0.0]],
            dtype=np.float32,
        ),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='boolean_masks',
          token_flags=[[False, True, False, True]],
          completion_mask=[[True, True, False, False]],
          mask_dtype=bool,
      ),
      dict(
          testcase_name='binary_int_masks',
          token_flags=[[0, 1, 0, 1]],
          completion_mask=[[1, 1, 0, 0]],
          mask_dtype=np.int32,
      ),
      dict(
          testcase_name='non_unit_nonzero_int_masks',
          token_flags=[[0, 3, 0, -2]],
          completion_mask=[[5, 2, 0, 0]],
          mask_dtype=np.int64,
      ),
  )
  def test_hard_mask_token_advantages_mask_and_flag_representations(
      self, token_flags, completion_mask, mask_dtype
  ):
    seq_advantages = np.array([-3.5], dtype=np.float32)

    masked = advantage_shaping.hard_mask_token_advantages(
        seq_advantages,
        np.array(token_flags, dtype=mask_dtype),
        np.array(completion_mask, dtype=mask_dtype),
    )

    self.assertEqual(masked.shape, (1, 4))
    self.assertEqual(masked.dtype, np.float32)
    np.testing.assert_allclose(
        masked,
        np.array([[-3.5, 0.0, 0.0, 0.0]], dtype=np.float32),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='1d_float64',
          advantages=[2.0, -4.0],
          adv_dtype=np.float64,
      ),
      dict(
          testcase_name='1d_int64',
          advantages=[2, -4],
          adv_dtype=np.int64,
      ),
      dict(
          testcase_name='2d_float64',
          advantages=[[2.0, 2.0], [-4.0, -4.0]],
          adv_dtype=np.float64,
      ),
  )
  def test_hard_mask_token_advantages_casts_to_float32_without_mutating_inputs(
      self, advantages, adv_dtype
  ):
    seq_advantages = np.array(advantages, dtype=adv_dtype)
    seq_advantages_copy = seq_advantages.copy()
    token_flags = np.array([[0, 1], [1, 0]], dtype=np.int64)
    token_flags_copy = token_flags.copy()
    completion_mask = np.array([[1, 1], [1, 1]], dtype=np.int64)
    completion_mask_copy = completion_mask.copy()

    masked = advantage_shaping.hard_mask_token_advantages(
        seq_advantages, token_flags, completion_mask
    )

    self.assertEqual(masked.shape, (2, 2))
    self.assertEqual(masked.dtype, np.float32)
    self.assertFalse(np.shares_memory(seq_advantages, masked))
    np.testing.assert_array_equal(seq_advantages, seq_advantages_copy)
    np.testing.assert_array_equal(token_flags, token_flags_copy)
    np.testing.assert_array_equal(completion_mask, completion_mask_copy)
    np.testing.assert_allclose(
        masked,
        np.array([[2.0, 0.0], [0.0, -4.0]], dtype=np.float32),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_batch_1d_advantages',
          adv_shape=(0,),
          mask_shape=(0, 4),
          expected_shape=(0, 4),
      ),
      dict(
          testcase_name='empty_batch_2d_advantages',
          adv_shape=(0, 4),
          mask_shape=(0, 4),
          expected_shape=(0, 4),
      ),
      dict(
          testcase_name='empty_tokens_1d_advantages',
          adv_shape=(3,),
          mask_shape=(3, 0),
          expected_shape=(3, 0),
      ),
      dict(
          testcase_name='empty_tokens_2d_advantages',
          adv_shape=(3, 0),
          mask_shape=(3, 0),
          expected_shape=(3, 0),
      ),
  )
  def test_hard_mask_token_advantages_empty_shapes(
      self, adv_shape, mask_shape, expected_shape
  ):
    seq_advantages = np.zeros(adv_shape, dtype=np.float32)
    token_flags = np.zeros(mask_shape, dtype=np.int32)
    completion_mask = np.ones(mask_shape, dtype=np.int32)

    masked = advantage_shaping.hard_mask_token_advantages(
        seq_advantages, token_flags, completion_mask
    )

    self.assertEqual(masked.shape, expected_shape)
    self.assertEqual(masked.dtype, np.float32)

  def test_span_mask_token_advantages_uncapped_shaping_and_stats(self):
    # Single group (G=3, T=5) with default kwargs:
    #   pos_flagged_retention=0.5, max_pos_clean_boost=2.0,
    #   neg_flagged_penalty_scale=1.5, min_neg_clean_retention=0.5,
    #   conserve_advantage_mass=True.
    # Row 0 (A=+2.0): comp=[1,1,1,0,0], flags=[0,0,1,1,0] -> 2 clean, 1 active
    #   flagged, 1 flagged pad (ignored), 1 clean pad (ignored).
    #   clean_pos_adv=4.0, flagged_pos_adv=2.0 -> boost = 1 + 0.5*(2/4) = 1.25.
    #   out[0] = [2.5, 2.5, 1.0, 0.0, 0.0] (sum = 6.0).
    # Row 1 (A=-4.0): comp=[1,1,1,0,0], flags=[0,1,0,1,0] -> 2 clean, 1 active
    #   flagged, 1 flagged pad (ignored).
    #   clean_neg_adv=8.0, flagged_neg_adv=4.0 -> ret = 1 - 0.5*(4/8) = 0.75.
    #   out[1] = [-3.0, -6.0, -3.0, 0.0, 0.0] (abs sum = 12.0).
    # Row 2 (A=0.0): remains all 0.0 and excluded from pos/neg mass stats.
    seq_advantages = np.array([2.0, -4.0, 0.0], dtype=np.float32)
    token_flags = np.array(
        [
            [0, 0, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 0, 0],
        ],
        dtype=np.int32,
    )
    completion_mask = np.array(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 0, 1, 0],
        ],
        dtype=np.int32,
    )

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=3,
    )

    self.assertEqual(shaped.shape, (3, 5))
    self.assertEqual(shaped.dtype, np.float32)
    self.assertTrue(bool(np.all(np.isfinite(shaped))))
    np.testing.assert_allclose(
        shaped,
        np.array(
            [
                [2.5, 2.5, 1.0, 0.0, 0.0],
                [-3.0, -6.0, -3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    expected_keys = {
        'advantage/pos_clean_boost',
        'advantage/neg_clean_retention',
        'advantage/pos_clean_capped_frac',
        'advantage/neg_clean_floored_frac',
        'advantage/mass_pos_before',
        'advantage/mass_pos_after',
        'advantage/mass_neg_before',
        'advantage/mass_neg_after',
        'advantage/mass_pos_ratio',
        'advantage/mass_neg_ratio',
        'pos_clean_boosts',
        'neg_clean_retentions',
    }
    self.assertEqual(set(stats), expected_keys)
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 1.25, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.75, places=6
    )
    self.assertEqual(stats['pos_clean_boosts'], [1.25])
    self.assertEqual(stats['neg_clean_retentions'], [0.75])
    self.assertEqual(stats['advantage/pos_clean_capped_frac'], 0.0)
    self.assertEqual(stats['advantage/neg_clean_floored_frac'], 0.0)
    self.assertAlmostEqual(stats['advantage/mass_pos_before'], 6.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_pos_after'], 6.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_before'], 12.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_after'], 12.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_pos_ratio'], 1.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_ratio'], 1.0, places=6)

  def test_span_mask_token_advantages_advantage_weighted_group_aggregation(
      self,
  ):
    # Two positive rows (+1.0, +3.0) and two negative rows (-1.0, -3.0) with
    # different flagged ratios verify that boost/retention uses |A_i|-weighted
    # mass rather than raw token counts, and that mass is conserved at the
    # group level even as per-sequence sums shift.
    # Pos: row 0 has 4 clean (mass 4.0); row 1 has 2 clean (6.0), 2 flag (6.0).
    #   boost = 1 + 0.5 * (6 / 10) = 1.3 (unweighted would be ~1.1667).
    # Neg: row 2 has 4 clean (mass 4.0); row 3 has 2 clean (6.0), 2 flag (6.0).
    #   ret = 1 - 0.5 * (6 / 10) = 0.7 (unweighted would be ~0.8333).
    seq_advantages = np.array([1.0, 3.0, -1.0, -3.0], dtype=np.float32)
    token_flags = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 1, 1],
        ],
        dtype=np.int32,
    )
    completion_mask = np.ones((4, 4), dtype=np.int32)

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=4,
    )

    np.testing.assert_allclose(
        shaped,
        np.array(
            [
                [1.3, 1.3, 1.3, 1.3],
                [3.9, 3.9, 1.5, 1.5],
                [-0.7, -0.7, -0.7, -0.7],
                [-2.1, -2.1, -4.5, -4.5],
            ],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 1.3, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.7, places=6
    )
    self.assertAlmostEqual(stats['advantage/mass_pos_before'], 16.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_pos_after'], 16.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_before'], 16.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_after'], 16.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_pos_ratio'], 1.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_ratio'], 1.0, places=6)
    # Per-sequence sums shifted away from original [4.0, 12.0, -4.0, -12.0].
    self.assertAlmostEqual(float(np.sum(shaped[0])), 5.2, places=5)
    self.assertAlmostEqual(float(np.sum(shaped[1])), 10.8, places=5)
    self.assertAlmostEqual(float(np.sum(shaped[2])), -2.8, places=5)
    self.assertAlmostEqual(float(np.sum(shaped[3])), -13.2, places=5)

  @parameterized.named_parameters(
      dict(
          testcase_name='without_mass_conservation',
          conserve_advantage_mass=False,
          expected_out=[
              [2.0, 0.5, 0.5, 0.5, 0.5],
              [-0.5, -1.5, -1.5, -1.5, -1.5],
          ],
          expected_pos_after=4.0,
          expected_neg_after=6.5,
          expected_pos_ratio=0.8,
          expected_neg_ratio=1.3,
      ),
      dict(
          testcase_name='with_mass_conservation',
          conserve_advantage_mass=True,
          # Scale pos by 5.0 / 4.0 = 1.25; scale neg by 5.0 / 6.5 = 10/13.
          expected_out=[
              [2.5, 0.625, 0.625, 0.625, 0.625],
              [
                  -5.0 / 13.0,
                  -15.0 / 13.0,
                  -15.0 / 13.0,
                  -15.0 / 13.0,
                  -15.0 / 13.0,
              ],
          ],
          expected_pos_after=5.0,
          expected_neg_after=5.0,
          expected_pos_ratio=1.0,
          expected_neg_ratio=1.0,
      ),
  )
  def test_span_mask_token_advantages_cap_and_floor_renormalization(
      self,
      conserve_advantage_mass,
      expected_out,
      expected_pos_after,
      expected_neg_after,
      expected_pos_ratio,
      expected_neg_ratio,
  ):
    # 1 clean + 4 flagged active tokens on both rows (mass_before = 5.0 each).
    # raw_pos_clean_boost = 1 + 0.5*(4/1) = 3.0 -> capped to 2.0.
    # raw_neg_clean_retention = 1 - 0.5*(4/1) = -1.0 -> floored to 0.5.
    seq_advantages = np.array([1.0, -1.0], dtype=np.float32)
    token_flags = np.array(
        [[0, 1, 1, 1, 1], [0, 1, 1, 1, 1]],
        dtype=np.int32,
    )
    completion_mask = np.ones((2, 5), dtype=np.int32)

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=2,
        conserve_advantage_mass=conserve_advantage_mass,
    )

    np.testing.assert_allclose(
        shaped, np.array(expected_out, dtype=np.float32), atol=1e-6
    )
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 2.0, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.5, places=6
    )
    self.assertEqual(stats['advantage/pos_clean_capped_frac'], 1.0)
    self.assertEqual(stats['advantage/neg_clean_floored_frac'], 1.0)
    self.assertEqual(stats['advantage/pos_clean_capped_frac'], 1.0)
    self.assertEqual(stats['advantage/neg_clean_floored_frac'], 1.0)
    self.assertAlmostEqual(stats['advantage/mass_pos_before'], 5.0, places=6)
    self.assertAlmostEqual(
        stats['advantage/mass_pos_after'], expected_pos_after, places=6
    )
    self.assertAlmostEqual(stats['advantage/mass_neg_before'], 5.0, places=6)
    self.assertAlmostEqual(
        stats['advantage/mass_neg_after'], expected_neg_after, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_pos_ratio'], expected_pos_ratio, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_neg_ratio'], expected_neg_ratio, places=6
    )

  def test_span_mask_token_advantages_exact_boundaries_not_counted(self):
    # Exercises non-default dyadic kwargs at the exact cap/floor equality:
    # Pos (1 clean, 2 flagged): boost = 1 + (1 - 0.25)*(4/2) = 2.5 == cap.
    # Neg (2 clean, 1 flagged): ret = 1 - (2.5 - 1)*(2/4) = 0.25 == floor.
    # Strict `>` and `<` comparisons must not mark either group capped/floored.
    seq_advantages = np.array([2.0, -2.0], dtype=np.float32)
    token_flags = np.array(
        [[0, 1, 1, 0], [0, 0, 1, 0]],
        dtype=np.int32,
    )
    completion_mask = np.array(
        [[1, 1, 1, 0], [1, 1, 1, 0]],
        dtype=np.int32,
    )

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=2,
        pos_flagged_retention=0.25,
        max_pos_clean_boost=2.5,
        neg_flagged_penalty_scale=2.5,
        min_neg_clean_retention=0.25,
    )

    np.testing.assert_allclose(
        shaped,
        np.array(
            [[5.0, 0.5, 0.5, 0.0], [-0.5, -0.5, -5.0, 0.0]],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 2.5, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.25, places=6
    )
    self.assertEqual(stats['advantage/pos_clean_capped_frac'], 0.0)
    self.assertEqual(stats['advantage/neg_clean_floored_frac'], 0.0)

  def test_span_mask_token_advantages_neutral_multipliers_are_identity(self):
    seq_advantages = np.array([2.5, -1.5], dtype=np.float32)
    token_flags = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int32)
    completion_mask = np.array([[1, 1, 1, 0], [1, 1, 0, 1]], dtype=np.int32)

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=2,
        pos_flagged_retention=1.0,
        neg_flagged_penalty_scale=1.0,
    )

    np.testing.assert_allclose(
        shaped,
        np.array(
            [[2.5, 2.5, 2.5, 0.0], [-1.5, -1.5, 0.0, -1.5]],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    self.assertEqual(stats['advantage/pos_clean_boost'], 1.0)
    self.assertEqual(stats['advantage/neg_clean_retention'], 1.0)
    self.assertEqual(stats['advantage/pos_clean_capped_frac'], 0.0)
    self.assertEqual(stats['advantage/neg_clean_floored_frac'], 0.0)
    self.assertAlmostEqual(stats['advantage/mass_pos_ratio'], 1.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_ratio'], 1.0, places=6)

  def test_span_mask_token_advantages_zero_pos_retention_matches_hard_mask(
      self,
  ):
    seq_advantages = np.array([2.0, 3.0], dtype=np.float32)
    token_flags = np.array([[0, 1, 0, 1], [1, 0, 0, 1]], dtype=np.int32)
    completion_mask = np.array([[1, 1, 1, 0], [1, 1, 0, 1]], dtype=np.int32)

    hard_masked = advantage_shaping.hard_mask_token_advantages(
        seq_advantages, token_flags, completion_mask
    )
    span_no_boost, stats_no_boost = (
        advantage_shaping.span_mask_token_advantages(
            seq_advantages,
            token_flags,
            completion_mask,
            num_generations=2,
            pos_flagged_retention=0.0,
            max_pos_clean_boost=1.0,
            conserve_advantage_mass=False,
        )
    )
    np.testing.assert_allclose(span_no_boost, hard_masked, atol=1e-6)
    self.assertEqual(
        stats_no_boost['advantage/pos_clean_capped_frac'], 1.0
    )

    # With uncapped boost (clean_pos=7.0, flagged_pos=8.0 -> boost=15/7):
    # flagged tokens are still zeroed, clean tokens carry all mass (15.0).
    span_boosted, stats_boosted = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=2,
        pos_flagged_retention=0.0,
        max_pos_clean_boost=3.0,
        conserve_advantage_mass=True,
    )
    boost = 15.0 / 7.0
    np.testing.assert_allclose(
        span_boosted,
        np.array(
            [
                [2.0 * boost, 0.0, 2.0 * boost, 0.0],
                [0.0, 3.0 * boost, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    self.assertAlmostEqual(
        stats_boosted['advantage/mass_pos_before'], 15.0, places=6
    )
    self.assertAlmostEqual(
        stats_boosted['advantage/mass_pos_after'], 15.0, places=6
    )
    self.assertAlmostEqual(
        stats_boosted['advantage/mass_pos_ratio'], 1.0, places=6
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='all_pos_flagged_retention_gt_zero_no_conserve',
          seq_advantages=[2.0],
          token_flags=[[1, 1, 1, 0]],
          completion_mask=[[1, 1, 1, 0]],
          num_generations=1,
          pos_flagged_retention=0.5,
          neg_flagged_penalty_scale=1.5,
          conserve_advantage_mass=False,
          expected_out=[[1.0, 1.0, 1.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_mass_pos=(6.0, 3.0, 0.5),
          expected_mass_neg=(0.0, 0.0, 1.0),
      ),
      dict(
          testcase_name='all_pos_flagged_retention_gt_zero_conserve',
          seq_advantages=[2.0],
          token_flags=[[1, 1, 1, 0]],
          completion_mask=[[1, 1, 1, 0]],
          num_generations=1,
          pos_flagged_retention=0.5,
          neg_flagged_penalty_scale=1.5,
          conserve_advantage_mass=True,
          expected_out=[[2.0, 2.0, 2.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_mass_pos=(6.0, 6.0, 1.0),
          expected_mass_neg=(0.0, 0.0, 1.0),
      ),
      dict(
          testcase_name='all_pos_flagged_zero_retention_no_conserve',
          seq_advantages=[2.0],
          token_flags=[[1, 1, 1, 0]],
          completion_mask=[[1, 1, 1, 0]],
          num_generations=1,
          pos_flagged_retention=0.0,
          neg_flagged_penalty_scale=1.5,
          conserve_advantage_mass=False,
          expected_out=[[0.0, 0.0, 0.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_mass_pos=(6.0, 0.0, 0.0),
          expected_mass_neg=(0.0, 0.0, 1.0),
      ),
      dict(
          testcase_name='all_pos_flagged_zero_retention_conserve_fallback',
          seq_advantages=[2.0],
          token_flags=[[1, 1, 1, 0]],
          completion_mask=[[1, 1, 1, 0]],
          num_generations=1,
          pos_flagged_retention=0.0,
          neg_flagged_penalty_scale=1.5,
          conserve_advantage_mass=True,
          expected_out=[[2.0, 2.0, 2.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_mass_pos=(6.0, 6.0, 1.0),
          expected_mass_neg=(0.0, 0.0, 1.0),
      ),
      dict(
          testcase_name='all_neg_flagged_no_conserve',
          seq_advantages=[-2.0],
          token_flags=[[1, 1, 1, 0]],
          completion_mask=[[1, 1, 1, 0]],
          num_generations=1,
          pos_flagged_retention=0.5,
          neg_flagged_penalty_scale=1.5,
          conserve_advantage_mass=False,
          expected_out=[[-3.0, -3.0, -3.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_mass_pos=(0.0, 0.0, 1.0),
          expected_mass_neg=(6.0, 9.0, 1.5),
      ),
      dict(
          testcase_name='all_neg_flagged_conserve',
          seq_advantages=[-2.0],
          token_flags=[[1, 1, 1, 0]],
          completion_mask=[[1, 1, 1, 0]],
          num_generations=1,
          pos_flagged_retention=0.5,
          neg_flagged_penalty_scale=1.5,
          conserve_advantage_mass=True,
          expected_out=[[-2.0, -2.0, -2.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_mass_pos=(0.0, 0.0, 1.0),
          expected_mass_neg=(6.0, 6.0, 1.0),
      ),
      dict(
          testcase_name='all_neg_flagged_zero_penalty_conserve_fallback',
          seq_advantages=[-2.0],
          token_flags=[[1, 1, 1, 0]],
          completion_mask=[[1, 1, 1, 0]],
          num_generations=1,
          pos_flagged_retention=0.5,
          neg_flagged_penalty_scale=0.0,
          conserve_advantage_mass=True,
          expected_out=[[-2.0, -2.0, -2.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_mass_pos=(0.0, 0.0, 1.0),
          expected_mass_neg=(6.0, 6.0, 1.0),
      ),
      dict(
          testcase_name='all_clean_mixed_signs',
          seq_advantages=[2.0, -3.0],
          token_flags=[[0, 0, 0, 0], [0, 0, 0, 0]],
          completion_mask=[[1, 1, 1, 0], [1, 1, 0, 0]],
          num_generations=2,
          pos_flagged_retention=0.5,
          neg_flagged_penalty_scale=1.5,
          conserve_advantage_mass=True,
          expected_out=[[2.0, 2.0, 2.0, 0.0], [-3.0, -3.0, 0.0, 0.0]],
          expected_pos_boosts=[1.0],
          expected_neg_retentions=[1.0],
          expected_mass_pos=(6.0, 6.0, 1.0),
          expected_mass_neg=(6.0, 6.0, 1.0),
      ),
  )
  def test_span_mask_token_advantages_all_flagged_and_all_clean_tokens(
      self,
      seq_advantages,
      token_flags,
      completion_mask,
      num_generations,
      pos_flagged_retention,
      neg_flagged_penalty_scale,
      conserve_advantage_mass,
      expected_out,
      expected_pos_boosts,
      expected_neg_retentions,
      expected_mass_pos,
      expected_mass_neg,
  ):
    shaped, stats = advantage_shaping.span_mask_token_advantages(
        np.array(seq_advantages, dtype=np.float32),
        np.array(token_flags, dtype=np.int32),
        np.array(completion_mask, dtype=np.int32),
        num_generations=num_generations,
        pos_flagged_retention=pos_flagged_retention,
        neg_flagged_penalty_scale=neg_flagged_penalty_scale,
        conserve_advantage_mass=conserve_advantage_mass,
    )

    self.assertEqual(shaped.dtype, np.float32)
    self.assertTrue(bool(np.all(np.isfinite(shaped))))
    np.testing.assert_allclose(
        shaped, np.array(expected_out, dtype=np.float32), atol=1e-6
    )
    self.assertEqual(stats['pos_clean_boosts'], expected_pos_boosts)
    self.assertEqual(stats['neg_clean_retentions'], expected_neg_retentions)
    self.assertEqual(stats['advantage/pos_clean_boost'], 1.0)
    self.assertEqual(stats['advantage/neg_clean_retention'], 1.0)
    self.assertEqual(stats['advantage/pos_clean_capped_frac'], 0.0)
    self.assertEqual(stats['advantage/neg_clean_floored_frac'], 0.0)
    pos_before, pos_after, pos_ratio = expected_mass_pos
    neg_before, neg_after, neg_ratio = expected_mass_neg
    self.assertAlmostEqual(
        stats['advantage/mass_pos_before'], pos_before, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_pos_after'], pos_after, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_pos_ratio'], pos_ratio, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_neg_before'], neg_before, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_neg_after'], neg_after, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_neg_ratio'], neg_ratio, places=6
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='all_positive',
          seq_advantages=[2.0, 2.0],
          token_flags=[[0, 0, 1], [0, 1, 0]],
          completion_mask=[[1, 1, 1], [1, 1, 1]],
          expected_out=[[2.5, 2.5, 1.0], [2.5, 1.0, 2.5]],
          expected_pos_boosts=[1.25],
          expected_neg_retentions=[],
          expected_pos_mean=1.25,
          expected_neg_mean=1.0,
          expected_pos_mass=12.0,
          expected_neg_mass=0.0,
      ),
      dict(
          testcase_name='all_negative',
          seq_advantages=[-2.0, -2.0],
          token_flags=[[0, 0, 1], [0, 1, 0]],
          completion_mask=[[1, 1, 1], [1, 1, 1]],
          expected_out=[[-1.5, -1.5, -3.0], [-1.5, -3.0, -1.5]],
          expected_pos_boosts=[],
          expected_neg_retentions=[0.75],
          expected_pos_mean=1.0,
          expected_neg_mean=0.75,
          expected_pos_mass=0.0,
          expected_neg_mass=12.0,
      ),
      dict(
          testcase_name='all_zero_advantages',
          seq_advantages=[0.0, 0.0],
          token_flags=[[0, 1, 0], [1, 0, 1]],
          completion_mask=[[1, 1, 1], [1, 1, 1]],
          expected_out=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_pos_mean=1.0,
          expected_neg_mean=1.0,
          expected_pos_mass=0.0,
          expected_neg_mass=0.0,
      ),
      dict(
          testcase_name='all_padded_nonzero_advantages',
          seq_advantages=[2.0, -3.0],
          token_flags=[[1, 1, 1], [1, 1, 1]],
          completion_mask=[[0, 0, 0], [0, 0, 0]],
          expected_out=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
          expected_pos_boosts=[],
          expected_neg_retentions=[],
          expected_pos_mean=1.0,
          expected_neg_mean=1.0,
          expected_pos_mass=0.0,
          expected_neg_mass=0.0,
      ),
  )
  def test_span_mask_token_advantages_degenerate_groups(
      self,
      seq_advantages,
      token_flags,
      completion_mask,
      expected_out,
      expected_pos_boosts,
      expected_neg_retentions,
      expected_pos_mean,
      expected_neg_mean,
      expected_pos_mass,
      expected_neg_mass,
  ):
    shaped, stats = advantage_shaping.span_mask_token_advantages(
        np.array(seq_advantages, dtype=np.float32),
        np.array(token_flags, dtype=np.int32),
        np.array(completion_mask, dtype=np.int32),
        num_generations=2,
    )

    self.assertEqual(shaped.dtype, np.float32)
    self.assertTrue(bool(np.all(np.isfinite(shaped))))
    np.testing.assert_allclose(
        shaped, np.array(expected_out, dtype=np.float32), atol=1e-6
    )
    self.assertEqual(stats['pos_clean_boosts'], expected_pos_boosts)
    self.assertEqual(stats['neg_clean_retentions'], expected_neg_retentions)
    self.assertAlmostEqual(
        stats['advantage/pos_clean_boost'], expected_pos_mean, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], expected_neg_mean, places=6
    )
    self.assertEqual(stats['advantage/pos_clean_capped_frac'], 0.0)
    self.assertEqual(stats['advantage/neg_clean_floored_frac'], 0.0)
    self.assertAlmostEqual(
        stats['advantage/mass_pos_before'], expected_pos_mass, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_pos_after'], expected_pos_mass, places=6
    )
    self.assertAlmostEqual(stats['advantage/mass_pos_ratio'], 1.0, places=6)
    self.assertAlmostEqual(
        stats['advantage/mass_neg_before'], expected_neg_mass, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_neg_after'], expected_neg_mass, places=6
    )
    self.assertAlmostEqual(stats['advantage/mass_neg_ratio'], 1.0, places=6)

  def test_span_mask_token_advantages_multiple_groups_isolated_undiluted_stats(
      self,
  ):
    # 4 groups of size G=2 with conserve_advantage_mass=False:
    #   Group 0: uncapped pos (boost=1.25, 6->6), unfloored neg (0.75, 12->12).
    #   Group 1: capped pos (boost=2.0, 5->4), floored neg (0.5, 5->6.5).
    #   Group 2: all-zero seq_advantages (no pos/neg -> must NOT dilute stats).
    #   Group 3: all-flagged pos & neg (mass 2->1 pos, 2->3 neg; no clean mass
    #            -> must NOT dilute boost/ret lists or capped/floored fracs).
    seq_advantages = np.array(
        [2.0, -4.0, 1.0, -1.0, 0.0, 0.0, 2.0, -2.0], dtype=np.float32
    )
    token_flags = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 1],
            [0, 1, 1, 1, 1],
            [0, 1, 0, 1, 0],
            [1, 0, 1, 0, 1],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    completion_mask = np.array(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=2,
        conserve_advantage_mass=False,
    )

    np.testing.assert_allclose(
        shaped,
        np.array(
            [
                [2.5, 2.5, 1.0, 0.0, 0.0],
                [-3.0, -3.0, -6.0, 0.0, 0.0],
                [2.0, 0.5, 0.5, 0.5, 0.5],
                [-0.5, -1.5, -1.5, -1.5, -1.5],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [-3.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    # Only groups 0 and 1 have clean mass; groups 2 and 3 are excluded.
    np.testing.assert_allclose(
        stats['pos_clean_boosts'], [1.25, 2.0], atol=1e-6
    )
    np.testing.assert_allclose(
        stats['neg_clean_retentions'], [0.75, 0.5], atol=1e-6
    )
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 1.625, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.625, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/pos_clean_capped_frac'], 0.5, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/neg_clean_floored_frac'], 0.5, places=6
    )
    # Masses sum across all groups (ratios are total_after / total_before).
    self.assertAlmostEqual(stats['advantage/mass_pos_before'], 13.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_pos_after'], 11.0, places=6)
    self.assertAlmostEqual(
        stats['advantage/mass_pos_ratio'], 11.0 / 13.0, places=6
    )
    self.assertAlmostEqual(stats['advantage/mass_neg_before'], 19.0, places=6)
    self.assertAlmostEqual(stats['advantage/mass_neg_after'], 21.5, places=6)
    self.assertAlmostEqual(
        stats['advantage/mass_neg_ratio'], 21.5 / 19.0, places=6
    )
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 1.625, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.625, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/pos_clean_capped_frac'], 0.5, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/neg_clean_floored_frac'], 0.5, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_pos_ratio'], 11.0 / 13.0, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/mass_neg_ratio'], 21.5 / 19.0, places=6
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='boolean_masks',
          token_flags=[[False, False, True, True], [False, True, False, True]],
          completion_mask=[
              [True, True, True, False],
              [True, True, True, False],
          ],
          mask_dtype=bool,
      ),
      dict(
          testcase_name='binary_int_masks',
          token_flags=[[0, 0, 1, 1], [0, 1, 0, 1]],
          completion_mask=[[1, 1, 1, 0], [1, 1, 1, 0]],
          mask_dtype=np.int32,
      ),
      dict(
          testcase_name='non_unit_nonzero_int_masks',
          token_flags=[[0, 0, 3, -5], [0, -2, 0, 7]],
          completion_mask=[[4, -1, 2, 0], [5, 2, -3, 0]],
          mask_dtype=np.int64,
      ),
  )
  def test_span_mask_token_advantages_mask_and_flag_representations(
      self, token_flags, completion_mask, mask_dtype
  ):
    seq_advantages = np.array([2.0, -4.0], dtype=np.float32)

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        np.array(token_flags, dtype=mask_dtype),
        np.array(completion_mask, dtype=mask_dtype),
        num_generations=2,
    )

    self.assertEqual(shaped.shape, (2, 4))
    self.assertEqual(shaped.dtype, np.float32)
    np.testing.assert_allclose(
        shaped,
        np.array(
            [[2.5, 2.5, 1.0, 0.0], [-3.0, -6.0, -3.0, 0.0]],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 1.25, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.75, places=6
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='1d_float64',
          advantages=[2.0, -4.0],
          adv_dtype=np.float64,
      ),
      dict(
          testcase_name='1d_int64',
          advantages=[2, -4],
          adv_dtype=np.int64,
      ),
      dict(
          testcase_name='2d_float64_flattened',
          advantages=[[2.0], [-4.0]],
          adv_dtype=np.float64,
      ),
  )
  def test_span_mask_token_advantages_casts_and_flattens_without_mutating(
      self, advantages, adv_dtype
  ):
    seq_advantages = np.array(advantages, dtype=adv_dtype)
    seq_advantages_copy = seq_advantages.copy()
    token_flags = np.array([[0, 0, 1], [0, 1, 0]], dtype=np.int64)
    token_flags_copy = token_flags.copy()
    completion_mask = np.ones((2, 3), dtype=np.int64)
    completion_mask_copy = completion_mask.copy()

    shaped, _ = advantage_shaping.span_mask_token_advantages(
        seq_advantages,
        token_flags,
        completion_mask,
        num_generations=2,
    )

    self.assertEqual(shaped.shape, (2, 3))
    self.assertEqual(shaped.dtype, np.float32)
    self.assertFalse(np.shares_memory(seq_advantages, shaped))
    np.testing.assert_array_equal(seq_advantages, seq_advantages_copy)
    np.testing.assert_array_equal(token_flags, token_flags_copy)
    np.testing.assert_array_equal(completion_mask, completion_mask_copy)
    np.testing.assert_allclose(
        shaped,
        np.array([[2.5, 2.5, 1.0], [-3.0, -6.0, -3.0]], dtype=np.float32),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_batch',
          seq_advantages=[],
          mask_shape=(0, 4),
          num_generations=4,
      ),
      dict(
          testcase_name='empty_tokens',
          seq_advantages=[2.0, -3.0, 0.0, 1.0],
          mask_shape=(4, 0),
          num_generations=2,
      ),
  )
  def test_span_mask_token_advantages_empty_shapes(
      self, seq_advantages, mask_shape, num_generations
  ):
    adv = np.array(seq_advantages, dtype=np.float32)
    token_flags = np.zeros(mask_shape, dtype=np.int32)
    completion_mask = np.ones(mask_shape, dtype=np.int32)

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        adv, token_flags, completion_mask, num_generations=num_generations
    )

    self.assertEqual(shaped.shape, mask_shape)
    self.assertEqual(shaped.dtype, np.float32)
    self.assertDictEqual(
        stats,
        {
            'advantage/pos_clean_boost': 1.0,
            'advantage/neg_clean_retention': 1.0,
            'advantage/pos_clean_capped_frac': 0.0,
            'advantage/neg_clean_floored_frac': 0.0,
            'advantage/mass_pos_before': 0.0,
            'advantage/mass_pos_after': 0.0,
            'advantage/mass_neg_before': 0.0,
            'advantage/mass_neg_after': 0.0,
            'advantage/mass_pos_ratio': 1.0,
            'advantage/mass_neg_ratio': 1.0,
            'pos_clean_boosts': [],
            'neg_clean_retentions': [],
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='seq_advantages_length_mismatch',
          adv_shape=(3,),
          flags_shape=(4, 2),
          comp_shape=(4, 2),
          num_generations=4,
          error_regex='does not match',
      ),
      dict(
          testcase_name='zero_num_generations',
          adv_shape=(4,),
          flags_shape=(4, 2),
          comp_shape=(4, 2),
          num_generations=0,
          error_regex='positive',
      ),
      dict(
          testcase_name='negative_num_generations',
          adv_shape=(4,),
          flags_shape=(4, 2),
          comp_shape=(4, 2),
          num_generations=-2,
          error_regex='positive',
      ),
      dict(
          testcase_name='batch_not_divisible_by_num_generations',
          adv_shape=(5,),
          flags_shape=(5, 2),
          comp_shape=(5, 2),
          num_generations=4,
          error_regex='divisible',
      ),
      dict(
          testcase_name='non_2d_completion_mask',
          adv_shape=(4,),
          flags_shape=(4,),
          comp_shape=(4,),
          num_generations=2,
          error_regex='completion_mask must be 2D',
      ),
      dict(
          testcase_name='incompatible_token_flags_shape',
          adv_shape=(4,),
          flags_shape=(4, 3),
          comp_shape=(4, 2),
          num_generations=2,
          error_regex='redundant_token_flags shape',
      ),
  )
  def test_span_mask_token_advantages_invalid_arguments_raise_value_error(
      self, adv_shape, flags_shape, comp_shape, num_generations, error_regex
  ):
    seq_advantages = np.ones(adv_shape, dtype=np.float32)
    token_flags = np.zeros(flags_shape, dtype=np.int32)
    completion_mask = np.ones(comp_shape, dtype=np.int32)

    with self.assertRaisesRegex(ValueError, error_regex):
      advantage_shaping.span_mask_token_advantages(
          seq_advantages,
          token_flags,
          completion_mask,
          num_generations=num_generations,
      )

  def test_gar_uncapped_redistribution_and_zero_valid_mean(self):
    # P={0, 1}, A_P=[0.2, 0.6], f_P=[1.0, 0.5]:
    # raw_sum = 0.8, weighted_adv = [0.2, 0.3], weighted_sum = 0.5
    # -> lambda = min(2.0, 0.8 / 0.5) = 1.6 (uncapped, preserves sum_P = 0.8)
    # -> A' = [0.32, 0.48, -0.8, 0.0], mean(A') = 0.0.
    advantages = np.array([0.2, 0.6, -0.8, 0.0], dtype=np.float32)
    passed = np.array([True, True, False, False])
    quality = np.array([1.0, 0.5, 1.0, 1.0], dtype=np.float32)

    redistributed, stats = advantage_shaping.groupwise_advantage_redistribution(
        advantages,
        passed,
        quality,
        num_generations=4,
    )

    self.assertEqual(redistributed.shape, (4,))
    self.assertEqual(redistributed.dtype, np.float32)
    self.assertTrue(bool(np.all(np.isfinite(redistributed))))
    np.testing.assert_allclose(
        redistributed,
        np.array([0.32, 0.48, -0.8, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(float(np.mean(redistributed)), 0.0, places=6)
    self.assertEqual(
        set(stats),
        {
            'advantage/gar_lambda_mean',
            'advantage/gar_applied_frac',
            'gar_lambdas',
        },
    )
    self.assertAlmostEqual(stats['advantage/gar_lambda_mean'], 1.6, places=6)
    np.testing.assert_allclose(stats['gar_lambdas'], [1.6], atol=1e-6)
    self.assertEqual(stats['advantage/gar_applied_frac'], 1.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='capped_below_raw_lambda',
          # raw_sum=1.2, weighted_sum=0.4 -> raw_lam=3.0 capped to 2.0.
          # A' = [0.4, 0.4, -1.2, 0.0], mean = -0.1
          # -> A^new = [0.5, 0.5, -1.1, 0.1].
          quality=[0.5, 0.25, 1.0, 1.0],
          gar_lambda_max=2.0,
          expected_out=[0.5, 0.5, -1.1, 0.1],
          expected_lambda=2.0,
      ),
      dict(
          testcase_name='exact_cap_boundary',
          # raw_sum=1.2, weighted_sum=0.6 -> raw_lam=2.0 == gar_lambda_max.
          # A' = [0.4, 0.8, -1.2, 0.0], mean = 0.0.
          quality=[0.5, 0.5, 1.0, 1.0],
          gar_lambda_max=2.0,
          expected_out=[0.4, 0.8, -1.2, 0.0],
          expected_lambda=2.0,
      ),
  )
  def test_gar_lambda_max_cap_and_valid_mean_recentering(
      self, quality, gar_lambda_max, expected_out, expected_lambda
  ):
    advantages = np.array([0.4, 0.8, -1.2, 0.0], dtype=np.float32)
    passed = np.array([True, True, False, False])

    redistributed, stats = advantage_shaping.groupwise_advantage_redistribution(
        advantages,
        passed,
        np.array(quality, dtype=np.float32),
        num_generations=4,
        gar_lambda_max=gar_lambda_max,
    )

    self.assertEqual(redistributed.dtype, np.float32)
    np.testing.assert_allclose(
        redistributed, np.array(expected_out, dtype=np.float32), atol=1e-6
    )
    self.assertAlmostEqual(float(np.mean(redistributed)), 0.0, places=6)
    self.assertAlmostEqual(
        stats['advantage/gar_lambda_mean'], expected_lambda, places=6
    )
    self.assertEqual(stats['advantage/gar_applied_frac'], 1.0)

  def test_gar_neutral_unit_quality_is_identity(self):
    advantages = np.array([0.25, 0.75, -0.4, -0.6], dtype=np.float32)
    passed = np.array([True, True, False, False])
    quality = np.ones(4, dtype=np.float32)

    redistributed, stats = advantage_shaping.groupwise_advantage_redistribution(
        advantages,
        passed,
        quality,
        num_generations=4,
    )

    np.testing.assert_allclose(redistributed, advantages, atol=1e-6)
    self.assertAlmostEqual(stats['advantage/gar_lambda_mean'], 1.0, places=6)
    np.testing.assert_allclose(stats['gar_lambdas'], [1.0], atol=1e-6)
    self.assertEqual(stats['advantage/gar_applied_frac'], 1.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='zero_passing',
          advantages=[0.5, -0.5, 0.25, -0.25],
          passed=[False, False, False, False],
          quality=[1.0, 0.5, 0.8, 0.6],
      ),
      dict(
          testcase_name='single_passing',
          advantages=[1.0, -0.5, -0.25, -0.25],
          passed=[True, False, False, False],
          quality=[0.5, 1.0, 1.0, 1.0],
      ),
      dict(
          testcase_name='passing_with_zero_advantage',
          advantages=[0.5, 0.0, -0.5, 0.0],
          passed=[True, True, False, False],
          quality=[1.0, 0.5, 1.0, 1.0],
      ),
      dict(
          testcase_name='passing_with_negative_advantage',
          advantages=[0.8, -0.1, -0.7, 0.0],
          passed=[True, True, False, False],
          quality=[1.0, 0.5, 1.0, 1.0],
      ),
      dict(
          testcase_name='zero_weighted_sum',
          advantages=[0.4, 0.6, -1.0, 0.0],
          passed=[True, True, False, False],
          quality=[0.0, 0.0, 1.0, 1.0],
      ),
  )
  def test_gar_gating_conditions_noop(self, advantages, passed, quality):
    adv_arr = np.array(advantages, dtype=np.float32)

    redistributed, stats = advantage_shaping.groupwise_advantage_redistribution(
        adv_arr,
        np.array(passed, dtype=bool),
        np.array(quality, dtype=np.float32),
        num_generations=4,
    )

    np.testing.assert_allclose(redistributed, adv_arr, atol=1e-6)
    self.assertEqual(stats['advantage/gar_lambda_mean'], 1.0)
    self.assertEqual(stats['gar_lambdas'], [1.0])
    self.assertEqual(stats['advantage/gar_applied_frac'], 0.0)
    self.assertEqual(stats['advantage/gar_applied_frac'], 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='invalid_pass_reduces_pass_count_below_two',
          advantages=[0.4, 0.6, -0.5, -0.5],
          passed=[True, True, False, False],
          quality=[1.0, 0.5, 1.0, 1.0],
          valid_mask=[True, False, True, True],
          expected_out=[0.4, 0.0, -0.5, -0.5],
          expected_lambda=1.0,
          expected_applied_frac=0.0,
      ),
      dict(
          testcase_name='capped_gar_ignores_invalid_outlier',
          # Valid indices {0, 1, 2}, P ∩ V = {0, 1}, raw_lam=3.0 -> capped 2.0.
          # Valid A' = [0.4, 0.4, -1.2], mean = -0.4 / 3 ->
          # valid A^new = [1.6 / 3, 1.6 / 3, -3.2 / 3]; invalid index 3 -> 0.0.
          advantages=[0.4, 0.8, -1.2, 99.0],
          passed=[True, True, False, True],
          quality=[0.5, 0.25, 1.0, 0.1],
          valid_mask=[True, True, True, False],
          expected_out=[1.6 / 3.0, 1.6 / 3.0, -3.2 / 3.0, 0.0],
          expected_lambda=2.0,
          expected_applied_frac=1.0,
      ),
      dict(
          testcase_name='all_invalid_group',
          advantages=[0.5, 0.5, -0.5, -0.5],
          passed=[True, True, False, False],
          quality=[1.0, 0.5, 1.0, 1.0],
          valid_mask=[False, False, False, False],
          expected_out=[0.0, 0.0, 0.0, 0.0],
          expected_lambda=1.0,
          expected_applied_frac=0.0,
      ),
  )
  def test_gar_valid_mask_excludes_invalid_from_pass_and_mean_shift(
      self,
      advantages,
      passed,
      quality,
      valid_mask,
      expected_out,
      expected_lambda,
      expected_applied_frac,
  ):
    redistributed, stats = advantage_shaping.groupwise_advantage_redistribution(
        np.array(advantages, dtype=np.float32),
        np.array(passed, dtype=bool),
        np.array(quality, dtype=np.float32),
        num_generations=4,
        gar_lambda_max=2.0,
        valid_mask=np.array(valid_mask, dtype=bool),
    )

    self.assertEqual(redistributed.dtype, np.float32)
    self.assertTrue(bool(np.all(np.isfinite(redistributed))))
    np.testing.assert_allclose(
        redistributed, np.array(expected_out, dtype=np.float32), atol=1e-6
    )
    self.assertAlmostEqual(
        stats['advantage/gar_lambda_mean'], expected_lambda, places=6
    )
    self.assertAlmostEqual(
        stats['advantage/gar_applied_frac'], expected_applied_frac, places=6
    )

  def test_gar_multiple_groups_isolated_and_stats_aggregation(self):
    # Group 0 (active): A_P=[0.5, 0.25], f_P=[0.5, 1.0] -> raw_sum=0.75,
    #   weighted_sum=0.5, lam=1.5 -> A'=[0.375, 0.375, -0.75, 0.0].
    # Group 1 (no-op): |P|=1 -> lam=1.0, unchanged.
    advantages = np.array(
        [0.5, 0.25, -0.75, 0.0, 1.0, -0.5, -0.25, -0.25], dtype=np.float32
    )
    passed = np.array([True, True, False, False, True, False, False, False])
    quality = np.array(
        [0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float32
    )

    redistributed, stats = advantage_shaping.groupwise_advantage_redistribution(
        advantages,
        passed,
        quality,
        num_generations=4,
    )

    np.testing.assert_allclose(
        redistributed,
        np.array(
            [0.375, 0.375, -0.75, 0.0, 1.0, -0.5, -0.25, -0.25],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(stats['gar_lambdas'], [1.5, 1.0], atol=1e-6)
    self.assertAlmostEqual(stats['advantage/gar_lambda_mean'], 1.25, places=6)
    self.assertAlmostEqual(stats['advantage/gar_applied_frac'], 0.5, places=6)

  def test_gar_flattens_2d_float64_inputs_without_mutating(self):
    advantages = np.array([[0.2, 0.6], [-0.8, 0.0]], dtype=np.float64)
    advantages_copy = advantages.copy()
    passed = np.array([[True, True], [False, False]])
    passed_copy = passed.copy()
    quality = np.array([[1.0, 0.5], [1.0, 1.0]], dtype=np.float64)
    quality_copy = quality.copy()

    redistributed, _ = advantage_shaping.groupwise_advantage_redistribution(
        advantages,
        passed,
        quality,
        num_generations=4,
    )

    self.assertEqual(redistributed.shape, (4,))
    self.assertEqual(redistributed.dtype, np.float32)
    self.assertFalse(np.shares_memory(advantages, redistributed))
    np.testing.assert_array_equal(advantages, advantages_copy)
    np.testing.assert_array_equal(passed, passed_copy)
    np.testing.assert_array_equal(quality, quality_copy)
    np.testing.assert_allclose(
        redistributed,
        np.array([0.32, 0.48, -0.8, 0.0], dtype=np.float32),
        atol=1e-6,
    )

  def test_mimo_registered_in_function_registry(self):
    self.assertIn('mimo', function_registry.list_advantage_estimators())
    self.assertIs(
        function_registry.get_advantage_estimator('mimo'),
        advantage_shaping.compute_mimo_advantages,
    )

  def test_compute_mimo_advantages_end_to_end_matches_manual_pipeline(self):
    # Full LP -> Norm (std_normalize=True) -> quality_from_ranks -> GAR -> SPAN
    # with valid_mask=[True, True, True, False]:
    # 1) LP (pass_rate=2/4=0.5 > 0.4, lp_percentile=0.0 -> l*=100,
    #    grace=0.2, sat=0.6, max_pen=0.4):
    #    penalties = [0.0, 0.2, 0.0, 0.0] -> penalized = [1.0, 0.8, -0.3, 9.0].
    # 2) Norm over 3 valid: mean=0.5, devs=[0.5, 0.3, -0.8], ddof=1 std=0.7 ->
    #    seq_adv = [0.5, 0.3, -0.8, 0.0] / (0.7 + 1e-6).
    # 3) quality_from_ranks on P={0, 1}, ranks=[1.0, 2.0], discount=0.5 ->
    #    quality = [1.0, 0.5, 1.0, 1.0].
    # 4) GAR: raw_sum / weighted_sum = (0.5 + 0.3) / (0.5 + 0.15) = 16 / 13.
    #    gar_adv[0] = (16/13) * A_0, gar_adv[1] = (8/13) * A_1, gar_adv[2] = A_2
    #    (valid mean remains 0.0), gar_adv[3] = 0.0.
    # 5) SPAN (3 clean + 1 flagged active token per valid row, col 4 padded):
    #    pos_clean_boost = 1 + 0.5*(1/3) = 7/6, pos_flagged = 0.5;
    #    neg_clean_ret = 1 - 0.5*(1/3) = 5/6, neg_flagged = 1.5.
    rewards = np.array([1.0, 1.0, -0.3, 9.0], dtype=np.float32)
    valid_mask = np.array([True, True, True, False])
    lengths = np.array([100, 140, 200, 999], dtype=np.int32)
    ranks = np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float32)
    completion_mask = np.array(
        [
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 0],
        ],
        dtype=np.int32,
    )
    redundant_token_flags = np.array(
        [
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.int32,
    )
    cfg = algorithm_config.MimoAdvantageConfig(
        lp_pass_rate_threshold=0.4,
        lp_percentile=0.0,
        lp_grace_ratio=0.2,
        lp_saturation_ratio=0.6,
        lp_ramp_exponent=1.0,
        lp_max_penalty=0.4,
        gar_lambda_max=2.0,
        gar_rank_quality_discount=0.5,
        span_beta_pos=0.5,
        span_alpha_max=2.0,
        span_kappa=1.5,
        span_beta_min=0.5,
        span_renormalize=True,
        std_normalize=True,
    )
    stats_out: dict[str, advantage_shaping.ShapingStatsValue] = {
        'seed_key': 1.0
    }

    token_adv = advantage_shaping.compute_mimo_advantages(
        rewards,
        num_generations=4,
        valid_mask=valid_mask,
        lengths=lengths,
        ranks=ranks,
        redundant_token_flags=redundant_token_flags,
        completion_mask=completion_mask,
        cfg=cfg,
        stats_out=stats_out,
    )
    token_adv_no_stats = advantage_shaping.compute_mimo_advantages(
        rewards,
        num_generations=4,
        valid_mask=valid_mask,
        lengths=lengths,
        ranks=ranks,
        redundant_token_flags=redundant_token_flags,
        completion_mask=completion_mask,
        cfg=cfg,
        stats_out=None,
    )

    denom = 0.7 + 1e-6
    gar0 = (16.0 / 13.0) * (0.5 / denom)
    gar1 = (8.0 / 13.0) * (0.3 / denom)
    gar2 = -0.8 / denom
    expected = np.array(
        [
            [gar0 * 7 / 6, gar0 * 7 / 6, gar0 * 7 / 6, gar0 * 0.5, 0.0],
            [gar1 * 7 / 6, gar1 * 7 / 6, gar1 * 7 / 6, gar1 * 0.5, 0.0],
            [gar2 * 5 / 6, gar2 * 5 / 6, gar2 * 5 / 6, gar2 * 1.5, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    self.assertEqual(token_adv.shape, (4, 5))
    self.assertEqual(token_adv.dtype, np.float32)
    np.testing.assert_allclose(token_adv, expected, atol=1e-5)
    np.testing.assert_array_equal(token_adv, token_adv_no_stats)
    self.assertEqual(stats_out['seed_key'], 1.0)
    self.assertAlmostEqual(stats_out['length_penalty/applied_frac'], 1.0)
    self.assertAlmostEqual(stats_out['length_penalty/mean'], 0.1, places=6)
    self.assertAlmostEqual(
        stats_out['advantage/gar_lambda_mean'], 16.0 / 13.0, places=5
    )
    self.assertAlmostEqual(stats_out['advantage/gar_applied_frac'], 1.0)
    self.assertAlmostEqual(
        stats_out['advantage/pos_clean_boost'], 7.0 / 6.0, places=5
    )
    self.assertAlmostEqual(
        stats_out['advantage/neg_clean_retention'], 5.0 / 6.0, places=5
    )
    self.assertAlmostEqual(stats_out['advantage/mass_pos_ratio'], 1.0, places=5)
    self.assertAlmostEqual(stats_out['advantage/mass_neg_ratio'], 1.0, places=5)

  @parameterized.named_parameters(
      dict(
          testcase_name='std_normalize_true',
          valid_mask=[True, True, True, False],
          std_normalize=True,
          expected_seq=[
              0.5 / (0.7 + 1e-6),
              0.3 / (0.7 + 1e-6),
              -0.8 / (0.7 + 1e-6),
              0.0,
          ],
      ),
      dict(
          testcase_name='std_normalize_false_drgrpo',
          valid_mask=[True, True, True, False],
          std_normalize=False,
          expected_seq=[0.5, 0.3, -0.8, 0.0],
      ),
      dict(
          testcase_name='single_valid_std_normalize_true',
          valid_mask=[True, False, False, False],
          std_normalize=True,
          expected_seq=[0.0, 0.0, 0.0, 0.0],
      ),
      dict(
          testcase_name='single_valid_std_normalize_false',
          valid_mask=[True, False, False, False],
          std_normalize=False,
          expected_seq=[0.0, 0.0, 0.0, 0.0],
      ),
  )
  def test_compute_mimo_advantages_std_normalize_true_vs_false_and_valid_mask(
      self, valid_mask, std_normalize, expected_seq
  ):
    rewards = np.array([1.0, 0.8, -0.3, 99.0], dtype=np.float32)
    completion_mask = np.ones((4, 2), dtype=np.int32)
    cfg = algorithm_config.MimoAdvantageConfig(std_normalize=std_normalize)

    token_adv = advantage_shaping.compute_mimo_advantages(
        rewards,
        num_generations=4,
        valid_mask=np.array(valid_mask, dtype=bool),
        lengths=np.array([100, 100, 100, 100], dtype=np.int32),
        completion_mask=completion_mask,
        cfg=cfg,
    )

    expected = np.repeat(
        np.array(expected_seq, dtype=np.float32)[:, None], 2, axis=1
    )
    self.assertEqual(token_adv.dtype, np.float32)
    np.testing.assert_allclose(token_adv, expected, atol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='percentile_50_median_penalizes_longest',
          # l*=200 -> penalties [0.0, 0.0, 0.0, 0.4] -> penalized [1.0, 1.0,
          # 1.0, 0.6], mean=0.9 -> seq_adv=[0.1, 0.1, 0.1, -0.3] (GAR skipped
          # because passing trajectories have negative advantages).
          lp_percentile=50.0,
          expected_lp_mean=0.1,
          expected_seq=[0.1, 0.1, 0.1, -0.3],
      ),
      dict(
          testcase_name='percentile_0_min_penalizes_longer',
          # l*=100 -> penalties [0.0, 0.4, 0.4, 0.4] -> penalized [1.0, 0.6,
          # 0.6, 0.6], mean=0.7 -> seq_adv=[0.3, -0.1, -0.1, -0.1] (GAR skipped
          # because passing trajectories have negative advantages).
          lp_percentile=0.0,
          expected_lp_mean=0.3,
          expected_seq=[0.3, -0.1, -0.1, -0.1],
      ),
  )
  def test_compute_mimo_advantages_forwards_lp_percentile(
      self, lp_percentile, expected_lp_mean, expected_seq
  ):
    rewards = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    lengths = np.array([100, 200, 200, 400], dtype=np.int32)
    completion_mask = np.ones((4, 2), dtype=np.int32)
    cfg = algorithm_config.MimoAdvantageConfig(
        lp_percentile=lp_percentile,
        lp_grace_ratio=0.0,
        lp_saturation_ratio=1.0,
        lp_max_penalty=0.4,
        std_normalize=False,
    )
    stats_out: dict[str, advantage_shaping.ShapingStatsValue] = {}

    token_adv = advantage_shaping.compute_mimo_advantages(
        rewards,
        num_generations=4,
        lengths=lengths,
        completion_mask=completion_mask,
        cfg=cfg,
        stats_out=stats_out,
    )

    expected = np.repeat(
        np.array(expected_seq, dtype=np.float32)[:, None], 2, axis=1
    )
    np.testing.assert_allclose(token_adv, expected, atol=1e-6)
    self.assertAlmostEqual(
        stats_out['length_penalty/mean'], expected_lp_mean, places=6
    )

  def test_compute_mimo_advantages_lp_pushes_passing_below_mean_skips_gar(self):
    # Pre-LP pass_bool is [True, True, True, False] (pass_rate=0.75 > 0.5).
    # Heavy LP penalty (1.2) reduces row 2's reward from 1.0 to -0.2 (< row 3's
    # 0.0), giving seq_adv=[0.55, 0.55, -0.65, -0.45]. Because pass_bool stays
    # pre-LP and row 2 has negative advantage, GAR must skip redistribution and
    # SPAN must apply negative-trajectory shaping to row 2.
    rewards = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    lengths = np.array([100, 100, 200, 100], dtype=np.int32)
    quality = np.array([1.0, 0.5, 0.5, 1.0], dtype=np.float32)
    completion_mask = np.ones((4, 4), dtype=np.int32)
    redundant_token_flags = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 1],
        ],
        dtype=np.int32,
    )
    cfg = algorithm_config.MimoAdvantageConfig(
        lp_pass_rate_threshold=0.5,
        lp_percentile=0.0,
        lp_grace_ratio=0.0,
        lp_saturation_ratio=1.0,
        lp_max_penalty=1.2,
        std_normalize=False,
    )
    stats_out: dict[str, advantage_shaping.ShapingStatsValue] = {}

    token_adv = advantage_shaping.compute_mimo_advantages(
        rewards,
        num_generations=4,
        lengths=lengths,
        quality=quality,
        redundant_token_flags=redundant_token_flags,
        completion_mask=completion_mask,
        cfg=cfg,
        stats_out=stats_out,
    )

    expected = np.array(
        [
            [0.55, 0.55, 0.55, 0.55],
            [0.55, 0.55, 0.55, 0.55],
            [-0.65 * 5 / 6, -0.65 * 5 / 6, -0.65 * 5 / 6, -0.65 * 1.5],
            [-0.45 * 5 / 6, -0.45 * 5 / 6, -0.45 * 5 / 6, -0.45 * 1.5],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(token_adv, expected, atol=1e-6)
    self.assertEqual(stats_out['advantage/gar_applied_frac'], 0.0)
    self.assertEqual(stats_out['advantage/gar_lambda_mean'], 1.0)
    self.assertAlmostEqual(
        stats_out['advantage/neg_clean_retention'], 5.0 / 6.0, places=6
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='default_passed_from_positive_rewards',
          rewards=[1.0, 1.0, 0.0, 0.0],
          num_generations=4,
          passed=None,
          lengths=[100, 100, 100, 100],
          quality=[1.0, 0.5, 1.0, 1.0],
          ranks=None,
          redundant_token_flags=None,
          completion_mask=[[1, 1], [1, 1], [1, 1], [1, 1]],
          cfg_kwargs=dict(std_normalize=False),
          expected_out=[
              [2.0 / 3.0, 2.0 / 3.0],
              [1.0 / 3.0, 1.0 / 3.0],
              [-0.5, -0.5],
              [-0.5, -0.5],
          ],
          expected_lp_mean=0.0,
          expected_gar_applied_frac=1.0,
      ),
      dict(
          testcase_name='explicit_passed_overrides_reward_sign',
          rewards=[1.0, 1.0, 0.0, 0.0],
          num_generations=4,
          passed=[True, False, False, False],
          lengths=[100, 100, 100, 100],
          quality=[1.0, 0.5, 1.0, 1.0],
          ranks=None,
          redundant_token_flags=None,
          completion_mask=[[1, 1], [1, 1], [1, 1], [1, 1]],
          cfg_kwargs=dict(std_normalize=False),
          expected_out=[
              [0.5, 0.5],
              [0.5, 0.5],
              [-0.5, -0.5],
              [-0.5, -0.5],
          ],
          expected_lp_mean=0.0,
          expected_gar_applied_frac=0.0,
      ),
      dict(
          testcase_name='default_lengths_inferred_from_completion_mask',
          rewards=[1.0, 1.0, 1.0, 0.0],
          num_generations=4,
          passed=None,
          lengths=None,
          quality=None,
          ranks=None,
          redundant_token_flags=None,
          completion_mask=[
              [1, 1, 0, 0],
              [1, 1, 0, 0],
              [1, 1, 1, 1],
              [1, 0, 0, 0],
          ],
          cfg_kwargs=dict(
              lp_grace_ratio=0.0,
              lp_saturation_ratio=1.0,
              lp_max_penalty=0.4,
              std_normalize=False,
          ),
          expected_out=[
              [0.35, 0.35, 0.0, 0.0],
              [0.35, 0.35, 0.0, 0.0],
              [-0.05, -0.05, -0.05, -0.05],
              [-0.65, 0.0, 0.0, 0.0],
          ],
          expected_lp_mean=0.4 / 3.0,
          expected_gar_applied_frac=0.0,
      ),
      dict(
          testcase_name='explicit_lengths_override_completion_mask',
          rewards=[1.0, 1.0, 1.0, 0.0],
          num_generations=4,
          passed=None,
          lengths=[100, 100, 100, 100],
          quality=None,
          ranks=None,
          redundant_token_flags=None,
          completion_mask=[
              [1, 1, 0, 0],
              [1, 1, 0, 0],
              [1, 1, 1, 1],
              [1, 0, 0, 0],
          ],
          cfg_kwargs=dict(
              lp_grace_ratio=0.0,
              lp_saturation_ratio=1.0,
              lp_max_penalty=0.4,
              std_normalize=False,
          ),
          expected_out=[
              [0.25, 0.25, 0.0, 0.0],
              [0.25, 0.25, 0.0, 0.0],
              [0.25, 0.25, 0.25, 0.25],
              [-0.75, 0.0, 0.0, 0.0],
          ],
          expected_lp_mean=0.0,
          expected_gar_applied_frac=1.0,
      ),
      dict(
          testcase_name='ranks_compute_quality_via_gar_rank_quality_discount',
          rewards=[1.0, 1.0, 0.0, 0.0],
          num_generations=4,
          passed=None,
          lengths=[100, 100, 100, 100],
          quality=None,
          ranks=[2.0, 1.0, 0.0, 0.0],
          redundant_token_flags=None,
          completion_mask=[[1, 1], [1, 1], [1, 1], [1, 1]],
          cfg_kwargs=dict(gar_rank_quality_discount=0.6, std_normalize=False),
          expected_out=[
              [2.0 / 7.0, 2.0 / 7.0],
              [5.0 / 7.0, 5.0 / 7.0],
              [-0.5, -0.5],
              [-0.5, -0.5],
          ],
          expected_lp_mean=0.0,
          expected_gar_applied_frac=1.0,
      ),
      dict(
          testcase_name='completion_mask_none_inferred_from_flags',
          rewards=[1.0, 0.0],
          num_generations=2,
          passed=None,
          lengths=None,
          quality=None,
          ranks=None,
          redundant_token_flags=[[0, 0, 1], [0, 0, 1]],
          completion_mask=None,
          cfg_kwargs=dict(std_normalize=False),
          expected_out=[
              [0.625, 0.625, 0.25],
              [-0.375, -0.375, -0.75],
          ],
          expected_lp_mean=0.0,
          expected_gar_applied_frac=0.0,
      ),
      dict(
          testcase_name='completion_mask_and_flags_both_none_returns_1d',
          rewards=[1.0, 0.0],
          num_generations=2,
          passed=None,
          lengths=None,
          quality=None,
          ranks=None,
          redundant_token_flags=None,
          completion_mask=None,
          cfg_kwargs=dict(std_normalize=False),
          expected_out=[0.5, -0.5],
          expected_lp_mean=0.0,
          expected_gar_applied_frac=0.0,
      ),
  )
  def test_compute_mimo_advantages_optional_inputs_and_quality_vs_ranks(
      self,
      rewards,
      num_generations,
      passed,
      lengths,
      quality,
      ranks,
      redundant_token_flags,
      completion_mask,
      cfg_kwargs,
      expected_out,
      expected_lp_mean,
      expected_gar_applied_frac,
  ):
    cfg = algorithm_config.MimoAdvantageConfig(**cfg_kwargs)
    stats_out: dict[str, advantage_shaping.ShapingStatsValue] = {}

    token_adv = advantage_shaping.compute_mimo_advantages(
        np.array(rewards, dtype=np.float32),
        num_generations=num_generations,
        passed=None if passed is None else np.array(passed, dtype=bool),
        lengths=None if lengths is None else np.array(lengths, dtype=np.int32),
        quality=(
            None if quality is None else np.array(quality, dtype=np.float32)
        ),
        ranks=None if ranks is None else np.array(ranks, dtype=np.float32),
        redundant_token_flags=(
            None
            if redundant_token_flags is None
            else np.array(redundant_token_flags, dtype=np.int32)
        ),
        completion_mask=(
            None
            if completion_mask is None
            else np.array(completion_mask, dtype=np.int32)
        ),
        cfg=cfg,
        stats_out=stats_out,
    )

    expected = np.array(expected_out, dtype=np.float32)
    self.assertEqual(token_adv.shape, expected.shape)
    self.assertEqual(token_adv.dtype, np.float32)
    np.testing.assert_allclose(token_adv, expected, atol=1e-6)
    self.assertAlmostEqual(
        stats_out['length_penalty/mean'], expected_lp_mean, places=6
    )
    self.assertAlmostEqual(
        stats_out['advantage/gar_applied_frac'],
        expected_gar_applied_frac,
        places=6,
    )

  def test_compute_mimo_advantages_flag_dtypes_and_non_finite_rewards(self):
    cfg_flags = algorithm_config.MimoAdvantageConfig(std_normalize=False)
    rewards_flags = np.array([1.0, 0.0], dtype=np.float32)
    comp_flags = np.ones((2, 3), dtype=np.int32)
    expected_flags = np.array(
        [[0.625, 0.625, 0.25], [-0.375, -0.375, -0.75]], dtype=np.float32
    )
    flag_variants = (
        ('bool', np.array([[False, False, True], [False, False, True]])),
        ('int32', np.array([[0, 0, 1], [0, 0, 1]], dtype=np.int32)),
        ('int64_non_unit', np.array([[0, 0, 256], [0, 0, -3]], dtype=np.int64)),
        (
            'float32_fractional',
            np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]], dtype=np.float32),
        ),
    )
    for variant_name, flags in flag_variants:
      with self.subTest(flag_variant=variant_name):
        token_adv = advantage_shaping.compute_mimo_advantages(
            rewards_flags,
            num_generations=2,
            redundant_token_flags=flags,
            completion_mask=comp_flags,
            cfg=cfg_flags,
        )
        np.testing.assert_allclose(token_adv, expected_flags, atol=1e-6)

    # Non-finite rewards must stay strictly 0.0 across all tokens even when GAR
    # caps lambda on valid passing peers (mean shift over the 3 valid peers:
    # seq_adv=[0, 1/3, 1/3, -2/3], quality=[1, 0.25, 0.25, 1], lam capped 2.0
    # -> A'=[0, 1/6, 1/6, -2/3], valid mean=-1/9 -> [0, 5/18, 5/18, -5/9]).
    cfg_nonfinite = algorithm_config.MimoAdvantageConfig(
        gar_lambda_max=2.0, std_normalize=False
    )
    quality = np.array([1.0, 0.25, 0.25, 1.0], dtype=np.float32)
    comp_nonfinite = np.ones((4, 3), dtype=np.int32)
    expected_valid = np.array(
        [
            [5.0 / 18.0, 5.0 / 18.0, 5.0 / 18.0],
            [5.0 / 18.0, 5.0 / 18.0, 5.0 / 18.0],
            [-5.0 / 9.0, -5.0 / 9.0, -5.0 / 9.0],
        ],
        dtype=np.float32,
    )
    for bad_reward in (np.nan, np.inf, -np.inf):
      with self.subTest(bad_reward=bad_reward):
        stats_out: dict[str, advantage_shaping.ShapingStatsValue] = {}
        token_adv = advantage_shaping.compute_mimo_advantages(
            np.array([bad_reward, 1.0, 1.0, 0.0], dtype=np.float32),
            num_generations=4,
            quality=quality,
            completion_mask=comp_nonfinite,
            cfg=cfg_nonfinite,
            stats_out=stats_out,
        )
        self.assertTrue(bool(np.all(np.isfinite(token_adv))))
        np.testing.assert_array_equal(
            token_adv[0], np.zeros(3, dtype=np.float32)
        )
        np.testing.assert_allclose(token_adv[1:], expected_valid, atol=1e-6)
        self.assertAlmostEqual(stats_out['advantage/gar_applied_frac'], 1.0)

  def test_span_mask_token_advantages_keyword_flag_argument(self):
    seq_advantages = np.array([2.0, -4.0], dtype=np.float32)
    redundant_token_flags = np.array([[0, 0, 1], [0, 1, 0]], dtype=np.int32)
    completion_mask = np.ones((2, 3), dtype=np.int32)

    shaped, stats = advantage_shaping.span_mask_token_advantages(
        seq_advantages=seq_advantages,
        redundant_token_flags=redundant_token_flags,
        completion_mask=completion_mask,
        num_generations=2,
    )

    np.testing.assert_allclose(
        shaped,
        np.array([[2.5, 2.5, 1.0], [-3.0, -6.0, -3.0]], dtype=np.float32),
        atol=1e-6,
    )
    self.assertAlmostEqual(stats['advantage/pos_clean_boost'], 1.25, places=6)
    self.assertAlmostEqual(
        stats['advantage/neg_clean_retention'], 0.75, places=6
    )

  def test_gar_and_mimo_empty_batch(self):
    empty_adv = np.array([], dtype=np.float64)
    gar_out, gar_stats = advantage_shaping.groupwise_advantage_redistribution(
        empty_adv,
        np.array([], dtype=bool),
        np.array([], dtype=np.float32),
        num_generations=4,
    )
    self.assertEqual(gar_out.shape, (0,))
    self.assertEqual(gar_out.dtype, np.float32)
    self.assertFalse(np.shares_memory(empty_adv, gar_out))
    self.assertDictEqual(
        gar_stats,
        {
            'advantage/gar_lambda_mean': 1.0,
            'advantage/gar_applied_frac': 0.0,
            'gar_lambdas': [],
        },
    )

    mimo_stats: dict[str, advantage_shaping.ShapingStatsValue] = {}
    mimo_out = advantage_shaping.compute_mimo_advantages(
        np.array([], dtype=np.float32),
        num_generations=4,
        completion_mask=np.empty((0, 4), dtype=np.int32),
        stats_out=mimo_stats,
    )
    self.assertEqual(mimo_out.shape, (0, 4))
    self.assertEqual(mimo_out.dtype, np.float32)
    self.assertEqual(mimo_stats['length_penalty/mean'], 0.0)
    self.assertEqual(mimo_stats['length_penalty/applied_frac'], 0.0)
    self.assertEqual(mimo_stats['advantage/gar_lambda_mean'], 1.0)
    self.assertEqual(mimo_stats['gar_lambdas'], [])
    self.assertEqual(mimo_stats['advantage/gar_applied_frac'], 0.0)
    self.assertEqual(mimo_stats['advantage/pos_clean_boost'], 1.0)
    self.assertEqual(mimo_stats['advantage/mass_pos_ratio'], 1.0)

    mimo_default_mask_out = advantage_shaping.compute_mimo_advantages(
        np.array([], dtype=np.float32), num_generations=4
    )
    self.assertEqual(mimo_default_mask_out.shape, (0,))
    self.assertEqual(mimo_default_mask_out.dtype, np.float32)

  @parameterized.named_parameters(
      dict(
          testcase_name='zero_num_generations',
          batch_size=4,
          passed_len=4,
          quality_len=4,
          valid_len=None,
          num_generations=0,
          gar_lambda_max=2.0,
      ),
      dict(
          testcase_name='negative_num_generations',
          batch_size=4,
          passed_len=4,
          quality_len=4,
          valid_len=None,
          num_generations=-2,
          gar_lambda_max=2.0,
      ),
      dict(
          testcase_name='batch_not_divisible_by_num_generations',
          batch_size=5,
          passed_len=5,
          quality_len=5,
          valid_len=None,
          num_generations=4,
          gar_lambda_max=2.0,
      ),
      dict(
          testcase_name='mismatched_passed_length',
          batch_size=4,
          passed_len=6,
          quality_len=4,
          valid_len=None,
          num_generations=4,
          gar_lambda_max=2.0,
      ),
      dict(
          testcase_name='mismatched_quality_length',
          batch_size=4,
          passed_len=4,
          quality_len=6,
          valid_len=None,
          num_generations=4,
          gar_lambda_max=2.0,
      ),
      dict(
          testcase_name='mismatched_valid_mask_length',
          batch_size=4,
          passed_len=4,
          quality_len=4,
          valid_len=6,
          num_generations=4,
          gar_lambda_max=2.0,
      ),
      dict(
          testcase_name='gar_lambda_max_below_one',
          batch_size=4,
          passed_len=4,
          quality_len=4,
          valid_len=None,
          num_generations=4,
          gar_lambda_max=0.5,
      ),
      dict(
          testcase_name='non_finite_gar_lambda_max',
          batch_size=4,
          passed_len=4,
          quality_len=4,
          valid_len=None,
          num_generations=4,
          gar_lambda_max=np.nan,
      ),
  )
  def test_gar_invalid_arguments_raise_value_error(
      self,
      batch_size,
      passed_len,
      quality_len,
      valid_len,
      num_generations,
      gar_lambda_max,
  ):
    advantages = np.ones(batch_size, dtype=np.float32)
    passed = np.ones(passed_len, dtype=bool)
    quality = np.ones(quality_len, dtype=np.float32)
    valid_mask = (
        None if valid_len is None else np.ones(valid_len, dtype=bool)
    )

    with self.assertRaises(ValueError):
      advantage_shaping.groupwise_advantage_redistribution(
          advantages,
          passed,
          quality,
          num_generations=num_generations,
          gar_lambda_max=gar_lambda_max,
          valid_mask=valid_mask,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='zero_num_generations',
          rewards_len=4,
          num_generations=0,
          comp_shape=None,
          flags_shape=None,
          lengths_len=None,
          ranks_len=None,
          quality_len=None,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='batch_not_divisible_by_num_generations',
          rewards_len=5,
          num_generations=4,
          comp_shape=None,
          flags_shape=None,
          lengths_len=None,
          ranks_len=None,
          quality_len=None,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='completion_mask_batch_mismatch',
          rewards_len=4,
          num_generations=4,
          comp_shape=(3, 2),
          flags_shape=None,
          lengths_len=None,
          ranks_len=None,
          quality_len=None,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='non_2d_completion_mask',
          rewards_len=4,
          num_generations=4,
          comp_shape=(4,),
          flags_shape=None,
          lengths_len=None,
          ranks_len=None,
          quality_len=None,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='incompatible_token_flags_shape',
          rewards_len=4,
          num_generations=4,
          comp_shape=(4, 2),
          flags_shape=(4, 3),
          lengths_len=None,
          ranks_len=None,
          quality_len=None,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='mismatched_lengths_shape',
          rewards_len=4,
          num_generations=4,
          comp_shape=None,
          flags_shape=None,
          lengths_len=6,
          ranks_len=None,
          quality_len=None,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='mismatched_ranks_shape',
          rewards_len=4,
          num_generations=4,
          comp_shape=None,
          flags_shape=None,
          lengths_len=None,
          ranks_len=8,
          quality_len=None,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='mismatched_quality_shape',
          rewards_len=4,
          num_generations=4,
          comp_shape=None,
          flags_shape=None,
          lengths_len=None,
          ranks_len=None,
          quality_len=6,
          passed_len=None,
          valid_len=None,
      ),
      dict(
          testcase_name='mismatched_passed_shape',
          rewards_len=4,
          num_generations=4,
          comp_shape=None,
          flags_shape=None,
          lengths_len=None,
          ranks_len=None,
          quality_len=None,
          passed_len=6,
          valid_len=None,
      ),
      dict(
          testcase_name='mismatched_valid_mask_shape',
          rewards_len=4,
          num_generations=4,
          comp_shape=None,
          flags_shape=None,
          lengths_len=None,
          ranks_len=None,
          quality_len=None,
          passed_len=None,
          valid_len=6,
      ),
      dict(
          testcase_name='both_quality_and_ranks_specified',
          rewards_len=4,
          num_generations=4,
          comp_shape=None,
          flags_shape=None,
          lengths_len=None,
          ranks_len=4,
          quality_len=4,
          passed_len=None,
          valid_len=None,
      ),
  )
  def test_compute_mimo_advantages_invalid_arguments_raise_value_error(
      self,
      rewards_len,
      num_generations,
      comp_shape,
      flags_shape,
      lengths_len,
      ranks_len,
      quality_len,
      passed_len,
      valid_len,
  ):
    rewards = np.ones(rewards_len, dtype=np.float32)

    with self.assertRaises(ValueError):
      advantage_shaping.compute_mimo_advantages(
          rewards,
          num_generations=num_generations,
          valid_mask=(
              None if valid_len is None else np.ones(valid_len, dtype=bool)
          ),
          passed=(
              None if passed_len is None else np.ones(passed_len, dtype=bool)
          ),
          lengths=(
              None
              if lengths_len is None
              else np.full(lengths_len, 100, dtype=np.int32)
          ),
          quality=(
              None
              if quality_len is None
              else np.ones(quality_len, dtype=np.float32)
          ),
          ranks=(
              None
              if ranks_len is None
              else np.arange(ranks_len, dtype=np.float32)
          ),
          redundant_token_flags=(
              None
              if flags_shape is None
              else np.zeros(flags_shape, dtype=np.int32)
          ),
          completion_mask=(
              None
              if comp_shape is None
              else np.ones(comp_shape, dtype=np.int32)
          ),
      )

  def test_hard_mask_token_advantages_python_sequence_inputs_and_shape_checks(
      self,
  ):
    # Regression test: Python list/tuple inputs must mask padded positions
    # rather than evaluating `list != 0` as scalar True before `np.asarray`.
    for comp_mask, flags in (
        ([[1, 1, 0, 0], [1, 0, 1, 0]], [[0, 1, 0, 0], [0, 0, 1, 0]]),
        (((1, 1, 0, 0), (1, 0, 1, 0)), ((0, 1, 0, 0), (0, 0, 1, 0))),
    ):
      with self.subTest(mask_type=type(comp_mask).__name__):
        masked = advantage_shaping.hard_mask_token_advantages(
            [2.0, -3.0], flags, comp_mask
        )
        np.testing.assert_allclose(
            masked,
            np.array(
                [[2.0, 0.0, 0.0, 0.0], [-3.0, 0.0, 0.0, 0.0]],
                dtype=np.float32,
            ),
            atol=1e-6,
        )

    with self.assertRaisesRegex(ValueError, 'completion_mask must be 2D'):
      advantage_shaping.hard_mask_token_advantages(
          np.ones(2), np.zeros(2), np.ones(2)
      )
    with self.assertRaisesRegex(ValueError, 'token_flags shape'):
      advantage_shaping.hard_mask_token_advantages(
          np.ones(2), np.zeros((2, 1)), np.ones((2, 3))
      )
    with self.assertRaisesRegex(ValueError, 'seq_advantages'):
      advantage_shaping.hard_mask_token_advantages(
          np.ones(3), np.zeros((2, 3)), np.ones((2, 3))
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='mismatched_passed_length',
          ranks=[1.0, 2.0, 3.0, 4.0],
          passed=[True, True],
          num_generations=4,
          max_discount=0.5,
      ),
      dict(
          testcase_name='nan_passing_rank',
          ranks=[1.0, float('nan'), 2.0, 3.0],
          passed=[True, True, True, False],
          num_generations=4,
          max_discount=0.5,
      ),
      dict(
          testcase_name='inf_passing_rank',
          ranks=[1.0, float('inf'), 2.0, 3.0],
          passed=[True, True, True, False],
          num_generations=4,
          max_discount=0.5,
      ),
      dict(
          testcase_name='negative_discount',
          ranks=[1.0, 2.0, 3.0, 4.0],
          passed=[True, True, True, True],
          num_generations=4,
          max_discount=-0.1,
      ),
      dict(
          testcase_name='discount_above_one',
          ranks=[1.0, 2.0, 3.0, 4.0],
          passed=[True, True, True, True],
          num_generations=4,
          max_discount=1.1,
      ),
      dict(
          testcase_name='nan_discount',
          ranks=[1.0, 2.0, 3.0, 4.0],
          passed=[True, True, True, True],
          num_generations=4,
          max_discount=float('nan'),
      ),
      dict(
          testcase_name='empty_batch_zero_num_generations',
          ranks=[],
          passed=[],
          num_generations=0,
          max_discount=0.5,
      ),
  )
  def test_quality_from_ranks_invalid_inputs_raise_value_error(
      self, ranks, passed, num_generations, max_discount
  ):
    with self.assertRaises(ValueError):
      advantage_shaping.quality_from_ranks(
          ranks,
          num_generations=num_generations,
          passed=passed,
          max_rank_quality_discount=max_discount,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='broadcast_flags_b_by_1',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((2, 1), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs={},
      ),
      dict(
          testcase_name='broadcast_flags_1_by_t',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((1, 3), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs={},
      ),
      dict(
          testcase_name='broadcast_flags_3d',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((1, 2, 3), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs={},
      ),
      dict(
          testcase_name='non_2d_completion_mask',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros(2, dtype=np.int32),
          comp=np.ones(2, dtype=np.int32),
          num_generations=2,
          kwargs={},
      ),
      dict(
          testcase_name='empty_batch_zero_num_generations',
          adv=np.ones(0, dtype=np.float32),
          flags=np.zeros((0, 3), dtype=np.int32),
          comp=np.ones((0, 3), dtype=np.int32),
          num_generations=0,
          kwargs={},
      ),
      dict(
          testcase_name='invalid_pos_flagged_retention',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((2, 3), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs=dict(pos_flagged_retention=1.5),
      ),
      dict(
          testcase_name='invalid_max_pos_clean_boost',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((2, 3), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs=dict(max_pos_clean_boost=0.5),
      ),
      dict(
          testcase_name='negative_penalty_scale',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((2, 3), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs=dict(neg_flagged_penalty_scale=-0.1),
      ),
      dict(
          testcase_name='zero_min_neg_clean_retention',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((2, 3), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs=dict(min_neg_clean_retention=0.0),
      ),
      dict(
          testcase_name='nan_max_pos_clean_boost',
          adv=np.ones(2, dtype=np.float32),
          flags=np.zeros((2, 3), dtype=np.int32),
          comp=np.ones((2, 3), dtype=np.int32),
          num_generations=2,
          kwargs=dict(max_pos_clean_boost=float('nan')),
      ),
  )
  def test_span_mask_token_advantages_rejects_bad_shapes_and_hparams(
      self, adv, flags, comp, num_generations, kwargs
  ):
    with self.assertRaises(ValueError):
      advantage_shaping.span_mask_token_advantages(
          adv, flags, comp, num_generations=num_generations, **kwargs
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='pos_inf_quality',
          quality=[float('inf'), 1.0, 1.0, 1.0],
          num_generations=4,
      ),
      dict(
          testcase_name='neg_inf_quality',
          quality=[float('-inf'), 1.0, 1.0, 1.0],
          num_generations=4,
      ),
      dict(
          testcase_name='nan_quality',
          quality=[float('nan'), 1.0, 1.0, 1.0],
          num_generations=4,
      ),
      dict(
          testcase_name='negative_quality',
          quality=[-0.5, 1.0, 1.0, 1.0],
          num_generations=4,
      ),
      dict(
          testcase_name='empty_batch_zero_num_generations',
          quality=[],
          num_generations=0,
      ),
  )
  def test_gar_rejects_invalid_quality_and_empty_bad_group_size(
      self, quality, num_generations
  ):
    batch_size = len(quality)
    with self.assertRaises(ValueError):
      advantage_shaping.groupwise_advantage_redistribution(
          np.ones(batch_size, dtype=np.float32),
          np.ones(batch_size, dtype=bool),
          np.array(quality, dtype=np.float32),
          num_generations=num_generations,
      )

  def test_compute_mimo_advantages_registry_1d_and_broadcast_flags_error(
      self,
  ):
    mimo_fn = function_registry.get_advantage_estimator('mimo')
    rewards = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    adv = mimo_fn(rewards, num_generations=2)
    self.assertEqual(adv.ndim, 1)
    self.assertEqual(adv.shape, (4,))
    self.assertEqual(adv.dtype, np.float32)

    with self.assertRaisesRegex(ValueError, 'redundant_token_flags shape'):
      advantage_shaping.compute_mimo_advantages(
          rewards,
          num_generations=2,
          completion_mask=np.ones((4, 3), dtype=np.int32),
          redundant_token_flags=np.zeros((4, 1), dtype=np.int32),
      )

  def test_compute_mimo_advantages_forwards_all_non_default_config_fields(self):
    # Exercises all 14 MimoAdvantageConfig fields with non-default values in
    # capped/floored and interior regimes so dropping any forwarded kwarg fails.
    rewards = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    lengths = np.array([100, 120, 180, 100], dtype=np.int32)
    ranks = np.array([1.0, 2.0, 3.0, 0.0], dtype=np.float32)
    completion_mask = np.ones((4, 4), dtype=np.int32)
    redundant_token_flags = np.array(
        [[0, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1]],
        dtype=np.int32,
    )
    cfg_capped = algorithm_config.MimoAdvantageConfig(
        lp_pass_rate_threshold=0.6,
        lp_percentile=50.0,
        lp_grace_ratio=0.1,
        lp_saturation_ratio=0.9,
        lp_ramp_exponent=2.0,
        lp_max_penalty=0.8,
        gar_lambda_max=1.2,
        gar_rank_quality_discount=0.8,
        span_beta_pos=0.2,
        span_alpha_max=1.5,
        span_kappa=2.0,
        span_beta_min=0.7,
        span_renormalize=False,
        std_normalize=False,
    )
    stats_capped: dict[str, advantage_shaping.ShapingStatsValue] = {}
    out_capped = advantage_shaping.compute_mimo_advantages(
        rewards,
        num_generations=4,
        lengths=lengths,
        ranks=ranks,
        redundant_token_flags=redundant_token_flags,
        completion_mask=completion_mask,
        cfg=cfg_capped,
        stats_out=stats_capped,
    )
    gar_adv = np.array([0.385, 0.241, 0.049, -0.675], dtype=np.float32)
    expected_capped = np.array(
        [
            [gar_adv[0] * 1.5] + [gar_adv[0] * 0.2] * 3,
            [gar_adv[1] * 1.5] + [gar_adv[1] * 0.2] * 3,
            [gar_adv[2] * 1.5] + [gar_adv[2] * 0.2] * 3,
            [gar_adv[3] * 0.7] + [gar_adv[3] * 2.0] * 3,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out_capped, expected_capped, atol=1e-5)
    self.assertAlmostEqual(
        stats_capped['length_penalty/mean'], 0.2 / 3.0, places=5
    )
    self.assertAlmostEqual(
        stats_capped['advantage/gar_lambda_mean'], 1.2, places=5
    )
    self.assertAlmostEqual(
        stats_capped['advantage/pos_clean_boost'], 1.5, places=5
    )
    self.assertAlmostEqual(
        stats_capped['advantage/neg_clean_retention'], 0.7, places=5
    )
    self.assertNotAlmostEqual(
        stats_capped['advantage/mass_pos_ratio'], 1.0, places=3
    )

    # Also verify interior SPAN boost/retention and lp_pass_rate_threshold=0.8
    # skipping a 0.75 pass-rate group (which default 0.5 would penalize).
    cfg_interior = algorithm_config.MimoAdvantageConfig(
        lp_pass_rate_threshold=0.8,
        span_beta_pos=0.2,
        span_kappa=2.0,
        span_renormalize=False,
        std_normalize=False,
    )
    interior_flags = np.array(
        [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]],
        dtype=np.int32,
    )
    stats_interior: dict[str, advantage_shaping.ShapingStatsValue] = {}
    advantage_shaping.compute_mimo_advantages(
        rewards,
        num_generations=4,
        lengths=lengths,
        redundant_token_flags=interior_flags,
        completion_mask=completion_mask,
        cfg=cfg_interior,
        stats_out=stats_interior,
    )
    self.assertEqual(stats_interior['length_penalty/applied_frac'], 0.0)
    self.assertAlmostEqual(
        stats_interior['advantage/pos_clean_boost'],
        1.0 + 0.8 * (1.0 / 3.0),
        places=5,
    )
    self.assertAlmostEqual(
        stats_interior['advantage/neg_clean_retention'],
        1.0 - 1.0 * (1.0 / 3.0),
        places=5,
    )


if __name__ == '__main__':
  absltest.main()
