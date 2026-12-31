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
    self.assertEqual(
        stats,
        {
            'length_penalty/mean': 0.0,
            'length_penalty/applied_frac': 0.0,
        },
    )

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
    self.assertCountEqual(
        stats.keys(), ['length_penalty/mean', 'length_penalty/applied_frac']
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
    # lp_grace_ratio=0.2 (l=120 -> 0 penalty), interior l=135
    # (excess=0.35 -> ramp=(0.35 - 0.2)/(0.5 - 0.2) = 0.5 -> penalty 0.2),
    # lp_saturation_ratio=0.5 (l=150 -> max penalty 0.4).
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
    self.assertAlmostEqual(stats['length_penalty/mean'], 0.6 / 5.0, places=6)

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
    lengths = np.array(
        [40, 160, 300, 500, 100, 500, 500, 500], dtype=np.int32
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
          testcase_name='empty_batch_negative_num_generations',
          batch_size=0,
          num_generations=-2,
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


if __name__ == '__main__':
  absltest.main()
