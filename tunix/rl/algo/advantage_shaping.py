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

"""MiMo advantage shaping: group-relative length penalty (LP)."""

import math
import numpy as np


def _validate_group_size(batch_size: int, num_generations: int) -> int:
  if num_generations <= 0:
    raise ValueError(
        f"num_generations must be positive, got {num_generations}."
    )
  if batch_size % num_generations != 0:
    raise ValueError(
        f"batch_size ({batch_size}) must be divisible by num_generations"
        f" ({num_generations})."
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
    lp_grace_ratio: float = 0.2,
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
    lp_pass_rate_threshold: Threshold `A_thr` in `[0, 1]` on `|P| / G` above
      which LP applies.
    lp_percentile: Percentile length in `[0, 100)` used as reference `L*`.
    lp_grace_ratio: Relative excess-length dead-zone `delta` (`>= 0.0`).
    lp_saturation_ratio: Relative excess-length saturation `s`
      (`> lp_grace_ratio`).
    lp_ramp_exponent: Exponent `gamma` (`>= 1.0`) applied to the clipped penalty
      ramp.
    lp_max_penalty: Maximum reward penalty `X` (`>= 0.0`).
    valid_mask: Optional boolean mask of valid (non-padded) trajectories `[B]`.

  Returns:
    Tuple `(penalized_rewards, stats)` where `penalized_rewards` has shape `[B]`
    and `dtype=float32`.
  """
  for name, value in (
      ("lp_pass_rate_threshold", lp_pass_rate_threshold),
      ("lp_percentile", lp_percentile),
      ("lp_grace_ratio", lp_grace_ratio),
      ("lp_saturation_ratio", lp_saturation_ratio),
      ("lp_ramp_exponent", lp_ramp_exponent),
      ("lp_max_penalty", lp_max_penalty),
  ):
    if not math.isfinite(value):
      raise ValueError(f"{name} must be finite, got {value!r}.")
  if not (0.0 <= lp_pass_rate_threshold <= 1.0):
    raise ValueError(
        "lp_pass_rate_threshold must be in [0, 1], got"
        f" {lp_pass_rate_threshold}."
    )
  if not (0.0 <= lp_percentile < 100.0):
    raise ValueError(f"lp_percentile must be in [0, 100), got {lp_percentile}.")
  if lp_max_penalty < 0.0:
    raise ValueError(f"lp_max_penalty must be >= 0.0, got {lp_max_penalty}.")
  if lp_grace_ratio < 0.0:
    raise ValueError(f"lp_grace_ratio must be >= 0.0, got {lp_grace_ratio}.")
  if lp_saturation_ratio <= lp_grace_ratio:
    raise ValueError(
        f"lp_saturation_ratio ({lp_saturation_ratio}) must be higher than"
        f" lp_grace_ratio ({lp_grace_ratio})."
    )
  if lp_ramp_exponent < 1.0:
    raise ValueError(
        f"lp_ramp_exponent must be >= 1.0, got {lp_ramp_exponent}."
    )

  rewards_f32 = np.asarray(rewards, dtype=np.float32).ravel()
  passed_bool = np.asarray(passed, dtype=bool).ravel()
  lengths_f32 = np.asarray(lengths, dtype=np.float32).ravel()
  batch_size = rewards_f32.shape[0]
  if passed_bool.shape != rewards_f32.shape:
    raise ValueError(
        f"passed size ({passed_bool.shape[0]}) must match rewards size"
        f" ({batch_size})."
    )
  if lengths_f32.shape != rewards_f32.shape:
    raise ValueError(
        f"lengths size ({lengths_f32.shape[0]}) must match rewards size"
        f" ({batch_size})."
    )
  num_groups = _validate_group_size(batch_size, num_generations)
  if valid_mask is None:
    valid_bool = np.ones(batch_size, dtype=bool)
  else:
    valid_bool = np.asarray(valid_mask, dtype=bool).ravel()
    if valid_bool.shape != rewards_f32.shape:
      raise ValueError(
          f"valid_mask size ({valid_bool.shape[0]}) must match rewards size"
          f" ({batch_size})."
      )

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
      passing_lengths = g_lengths[g_passed]
      if not np.all(np.isfinite(passing_lengths)):
        continue
      l_star = float(np.percentile(passing_lengths, lp_percentile))
      if not math.isfinite(l_star) or l_star <= 0:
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
  }
  return penalized, stats
