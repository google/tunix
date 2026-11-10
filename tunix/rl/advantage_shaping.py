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

"""MiMo advantage shaping: Length Penalty (LP), GAR, and SPAN."""

import numpy as np

ShapingStatsValue = float | list[float]


def _validate_group_size(batch_size: int, num_generations: int) -> int:
  if num_generations <= 0:
    raise ValueError(
        f"num_generations must be a positive, got {num_generations}"
    )
  if batch_size % num_generations != 0:
    raise ValueError(
        f"batch_size : {batch_size} must be divisible by num_generations:"
        f" {num_generations}."
    )
  return batch_size // num_generations


def group_relative_length_penalty(
    rewards: np.ndarray,
    passed: np.ndarray,
    lengths: np.ndarray,
    num_generations: int,
    *,
    lp_pass_rate_threshold: float = 0.5,
    lp_percentile: float = 25.0,
    lp_grace_ratio: float = 0.1,
    lp_saturation_ratio: float = 0.5,
    lp_ramp_exponent: float = 1.0,
    lp_max_penalty: float = 0.4,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
  """Applies MiMo group-relative length penalty (Eq. LP).

  Args:
    rewards: Sequence rewards of shape `[B]`.
    passed: Boolean mask of passing trajectories (`R_i > 0`), shape `[B]`.
    lengths: Total generated response tokens per trajectory, shape `[B]`.
    num_generations: Group size `G`.
    lp_pass_rate_threshold: Threshold `A_thr` on `|P| / G` above which LP
      applies.
    lp_percentile: Percentile length to be considered for rollout penalty
      setting.
    lp_grace_ratio: Relative length dead-zone `delta`.
    lp_saturation_ratio: Relative length saturation `s`.
    lp_ramp_exponent: Exponent `gamma` applied to clipped penalty ratio.
    lp_max_penalty: Maximum reward penalty `X`.
    valid_mask: Optional boolean mask of valid (non-padded) trajectories `[B]`.

  Returns:
    Tuple `(penalized_rewards, stats)` where `penalized_rewards` has shape `[B]`
    and `dtype=float32`.
  """
  if lp_saturation_ratio <= lp_grace_ratio:
    raise ValueError(
        f"lp_saturation_ratio: ({lp_saturation_ratio}) must be higher than"
        f" lp_grace_ratio: ({lp_grace_ratio})."
    )
  rewards_f32 = np.asarray(rewards, dtype=np.float32).reshape(-1)
  passed_bool = np.asarray(passed, dtype=bool).reshape(-1)
  lengths_f32 = np.asarray(lengths, dtype=np.float32).reshape(-1)
  batch_size = rewards_f32.shape[0]
  if batch_size == 0:
    empty_stats = {
        "length_penalty/mean": 0.0,
        "length_penalty/applied_frac": 0.0,
        "mean": 0.0,
        "applied_frac": 0.0,
    }
    return rewards_f32.copy(), empty_stats
  num_groups = _validate_group_size(batch_size, num_generations)
  if valid_mask is None:
    valid_bool = np.ones(batch_size, dtype=bool)
  else:
    valid_bool = np.asarray(valid_mask, dtype=bool).reshape(-1)

  penalized = rewards_f32.copy()
  penalties = np.zeros(batch_size, dtype=np.float32)
  applied_groups = 0
  denom = lp_saturation_ratio - lp_grace_ratio

  for g in range(num_groups):
    start = num_generations * g
    end = start + num_generations
    g_valid = valid_bool[start:end]
    g_passed = passed_bool[start:end] & g_valid
    pass_count = int(g_passed.sum())
    pass_rate = float(pass_count) / float(num_generations)
    if pass_count > 0 and pass_rate > lp_pass_rate_threshold:
      g_lengths = lengths_f32[start:end]
      l_star = float(np.percentile(g_lengths[g_passed], lp_percentile))
      if l_star <= 0:
        continue
      applied_groups += 1
      excess_ratio = (g_lengths / l_star) - 1.0
      ramp_progress = (excess_ratio - lp_grace_ratio) / denom
      ramp_progress = np.clip(ramp_progress, 0.0, 1.0)
      g_pen = np.where(
          g_passed,
          float(lp_max_penalty)
          * np.power(ramp_progress, float(lp_ramp_exponent)),
          0.0,
      ).astype(np.float32)
      penalties[start:end] = g_pen
      penalized[start:end] = rewards_f32[start:end] - g_pen

  pass_mask_all = passed_bool & valid_bool
  mean_penalty = (
      float(np.mean(penalties[pass_mask_all])) if np.any(pass_mask_all) else 0.0
  )
  applied_frac = float(applied_groups) / float(max(num_groups, 1))
  stats = {
      "length_penalty/mean": mean_penalty,
      "length_penalty/applied_frac": applied_frac,
      "mean": mean_penalty,
      "applied_frac": applied_frac,
  }
  return penalized, stats
