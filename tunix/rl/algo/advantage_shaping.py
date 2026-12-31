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

from collections.abc import Sequence
import math

import numpy as np
from tunix.rl.algo import advantages as advantages_lib
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry

ShapingStatsValue = float | list[float]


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


def _average_tie_ranks_1d(values: np.ndarray) -> np.ndarray:
  """Computes 1-indexed ranks with average tie-breaking (like rankdata)."""
  _, inv, counts = np.unique(
      values, return_inverse=True, return_counts=True
  )
  avg_ranks = np.cumsum(counts) - 0.5 * (counts - 1)
  return avg_ranks[inv].astype(np.float32)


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
  valid_bool = valid_bool & np.isfinite(rewards_f32)

  penalized = rewards_f32.copy()
  penalties = np.zeros(batch_size, dtype=np.float32)
  applied_groups = 0
  denom = lp_saturation_ratio - lp_grace_ratio

  for g in range(num_groups):
    start = num_generations * g
    chunk = slice(start, start + num_generations)
    g_valid = valid_bool[chunk]
    g_passed = passed_bool[chunk] & g_valid
    pass_count = int(g_passed.sum())
    pass_rate = float(pass_count) / float(num_generations)
    if pass_count > 0 and pass_rate > lp_pass_rate_threshold:
      g_lengths = lengths_f32[chunk]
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
      penalties[chunk] = g_pen
      penalized[chunk] = rewards_f32[chunk] - g_pen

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


def quality_from_ranks(
    ranks: Sequence[float] | np.ndarray,
    num_generations: int,
    passed: Sequence[bool] | np.ndarray | None = None,
    *,
    gar_rank_rho: float = 0.5,
) -> np.ndarray:
  """Maps within-group trajectory ranks to quality weights.

  Ranks passing trajectories per group using average tie-breaking and applies a
  linear quality decay `f_i = 1 - rho * (k_i - 1) / (|P| - 1)` (a Tunix
  simplification of GAGAR's 3-tier quality map in arXiv:2609.32577 App. A.1
  Eq. 6). Non-passing trajectories and groups with `< 2` passes receive `1.0`.

  Args:
    ranks: Per-trajectory ranks of shape `[B]` (lower is better). Passing
      entries must be finite.
    num_generations: Group size `G`.
    passed: Optional boolean pass mask of shape `[B]`; `None` treats all as
      passing.
    gar_rank_rho: Maximum rank quality discount (`max_rank_quality_discount`,
      `rho in [0, 1]`) — maximum quality discount applied to the worst passing
      rank.

  Returns:
    Quality weights of shape `[B]` and `dtype=float32`.
  """
  if not math.isfinite(gar_rank_rho) or not (0.0 <= gar_rank_rho <= 1.0):
    raise ValueError(
        f"gar_rank_rho must be finite and in [0, 1], got {gar_rank_rho}."
    )
  ranks_f32 = np.asarray(ranks, dtype=np.float32).ravel()
  batch_size = ranks_f32.shape[0]
  if passed is None:
    passed_bool = np.ones(batch_size, dtype=bool)
  else:
    passed_bool = np.asarray(passed, dtype=bool).ravel()
    if passed_bool.shape != ranks_f32.shape:
      raise ValueError(
          f"passed size ({passed_bool.shape[0]}) must match ranks size"
          f" ({batch_size})."
      )

  num_groups = _validate_group_size(batch_size, num_generations)
  if batch_size == 0:
    return np.empty(0, dtype=np.float32)

  quality_f32 = np.ones(batch_size, dtype=np.float32)
  for g in range(num_groups):
    start = g * num_generations
    chunk = slice(start, start + num_generations)
    g_ranks = ranks_f32[chunk]
    g_passed = passed_bool[chunk]
    g_passed_indices = np.flatnonzero(g_passed)
    pass_count = len(g_passed_indices)
    if pass_count == 0:
      continue
    passing_ranks = g_ranks[g_passed]
    if not np.all(np.isfinite(passing_ranks)):
      raise ValueError(
          f"Passing ranks in group {g} must be finite, got {passing_ranks!r}."
      )
    if pass_count < 2:
      continue
    g_tie_ranks = _average_tie_ranks_1d(passing_ranks)
    discount_vals = float(gar_rank_rho) * (
        (g_tie_ranks - 1.0) / float(pass_count - 1.0)
    )
    quality_vals = 1.0 - discount_vals
    quality_f32[start + g_passed_indices] = quality_vals.astype(np.float32)

  return quality_f32


def hard_mask_token_advantages(
    seq_advantages: np.ndarray,
    token_flags: np.ndarray,
    completion_mask: np.ndarray,
) -> np.ndarray:
  """Computes GSPO-MiMo hard-masked token advantages (Eq. MASK).

  Implements:
    `A_hat_{i,t} = (1 - h_{i,t}) * A_i * 1[t in T_i]`.

  Args:
    seq_advantages: Sequence advantages `[B]` (or token advantages `[B, T]`).
    token_flags: Binary redundant-token flags `h_{i,t}` of shape `[B, T]`.
    completion_mask: Active response token mask `[B, T]`.

  Returns:
    Float32 array of shape `[B, T]`.
  """
  comp_arr = np.asarray(completion_mask)
  flags_arr = np.asarray(token_flags)
  if comp_arr.ndim != 2:
    raise ValueError(
        f"completion_mask must be 2D [B, T], got shape {comp_arr.shape}."
    )
  if flags_arr.shape != comp_arr.shape:
    raise ValueError(
        f"token_flags shape {flags_arr.shape} must match completion_mask"
        f" shape {comp_arr.shape}."
    )
  comp_f32 = (comp_arr != 0).astype(np.float32)
  clean_f32 = (flags_arr == 0).astype(np.float32) * comp_f32
  adv_f32 = np.asarray(seq_advantages, dtype=np.float32)
  if adv_f32.ndim == 1:
    if adv_f32.shape[0] != comp_arr.shape[0]:
      raise ValueError(
          f"seq_advantages length ({adv_f32.shape[0]}) must match"
          f" completion_mask batch size ({comp_arr.shape[0]})."
      )
    adv_f32 = adv_f32[:, None]
  elif adv_f32.shape != comp_arr.shape:
    raise ValueError(
        f"seq_advantages shape {adv_f32.shape} must be [B] or match"
        f" completion_mask shape {comp_arr.shape}."
    )
  return (adv_f32 * clean_f32).astype(np.float32)


def span_mask_token_advantages(
    seq_advantages: np.ndarray,
    redundant_token_flags: np.ndarray,
    completion_mask: np.ndarray,
    num_generations: int,
    *,
    span_beta_pos: float = 0.5,
    span_alpha_max: float = 2.0,
    span_kappa: float = 1.5,
    span_beta_min: float = 0.5,
    span_renormalize: bool = True,
) -> tuple[np.ndarray, dict[str, ShapingStatsValue]]:
  """Computes MiMo span-level token advantages (SPAN / Section 4.3.3 Eq. 5).

  Implements Segment-Level Behavioral Penalties from MiMo-V2.6
  (arXiv:2610.11959 Section 4.3.3 Eq. 5) with optional soft positive-pool
  attenuation (`span_beta_pos`) and post-clip group advantage mass
  renormalization (`span_renormalize`).

  Args:
    seq_advantages: Sequence advantages `A^new_i` of shape `[B]`.
    redundant_token_flags: Binary redundant-token flags `h_{i,t}` of shape
      `[B, T]`.
    completion_mask: Active response token mask of shape `[B, T]`.
    num_generations: Group size `G`.
    span_beta_pos: Positive flagged-token retention (`pos_flagged_retention`,
      `beta_pos in [0, 1]`) — retention multiplier on flagged tokens of
      positive-advantage trajectories (`0.0` reproduces MiMo-V2.6 Eq. 5 hard
      zeroing; when `span_renormalize=True` and all active positive tokens in a
      group are flagged, `span_beta_pos=0.0` falls back to unmasked `A_i`).
    span_alpha_max: Maximum positive clean-token boost (`max_pos_clean_boost`,
      `alpha_max >= 1.0`) — upper cap on clean-token advantage boost for
      positive-advantage trajectories (MiMo-V2.6 Section 4.3.3).
    span_kappa: Negative flagged-token penalty scale
      (`neg_flagged_penalty_scale`, `kappa >= 0.0`, typically `>= 1.0`) —
      penalty amplification factor on redundant tokens of negative-advantage
      trajectories (MiMo-V2.6 Section 4.3.3 Eq. 5).
    span_beta_min: Minimum negative clean-token retention
      (`min_neg_clean_retention`, `beta_min in (0, 1]`) — lower floor on
      clean-token advantage retention for negative-advantage trajectories
      (MiMo-V2.6 Section 4.3.3).
    span_renormalize: Conserve advantage mass (`conserve_advantage_mass`) —
      whether to renormalize positive and negative token advantages per group
      so total group positive/negative advantage mass is conserved after
      capping/flooring (Tunix extension; MiMo-V2.6 Section 4.3.3 omits
      post-clip renormalization, i.e. `False`).

  Returns:
    Tuple `(token_advantages, stats)` where `token_advantages` has shape
    `[B, T]` and `dtype=float32`.
  """
  for name, value in (
      ("span_beta_pos", span_beta_pos),
      ("span_alpha_max", span_alpha_max),
      ("span_kappa", span_kappa),
      ("span_beta_min", span_beta_min),
  ):
    if not math.isfinite(value):
      raise ValueError(f"{name} must be finite, got {value!r}.")
  if not (0.0 <= span_beta_pos <= 1.0):
    raise ValueError(
        f"span_beta_pos must be in [0, 1], got {span_beta_pos}."
    )
  if span_alpha_max < 1.0:
    raise ValueError(
        f"span_alpha_max must be >= 1.0, got {span_alpha_max}."
    )
  if span_kappa < 0.0:
    raise ValueError(
        f"span_kappa must be >= 0.0, got {span_kappa}."
    )
  if not (0.0 < span_beta_min <= 1.0):
    raise ValueError(
        f"span_beta_min must be in (0, 1], got {span_beta_min}."
    )

  seq_advantages_f32 = np.asarray(seq_advantages, dtype=np.float32).ravel()
  comp_mask_bool = np.asarray(completion_mask) != 0
  raw_flags_bool = np.asarray(redundant_token_flags) != 0
  if comp_mask_bool.ndim != 2:
    raise ValueError(
        f"completion_mask must be 2D [B, T], got shape {comp_mask_bool.shape}."
    )
  if raw_flags_bool.shape != comp_mask_bool.shape:
    raise ValueError(
        f"redundant_token_flags shape {raw_flags_bool.shape} must match"
        f" completion_mask shape {comp_mask_bool.shape}."
    )
  token_flags_bool = raw_flags_bool & comp_mask_bool
  clean_mask_bool = (~token_flags_bool) & comp_mask_bool

  batch_size, seq_len = comp_mask_bool.shape
  if seq_advantages_f32.shape[0] != batch_size:
    raise ValueError(
        f"seq_advantages length: {seq_advantages_f32.shape[0]} does not match"
        f" completion_mask batch_size: {batch_size}."
    )

  num_groups = _validate_group_size(batch_size, num_generations)
  out = np.zeros((batch_size, seq_len), dtype=np.float32)
  pos_clean_boosts: list[float] = []
  neg_clean_retentions: list[float] = []
  pos_clean_capped = 0
  neg_clean_floored = 0
  mass_pos_before_list: list[float] = []
  mass_pos_after_list: list[float] = []
  mass_neg_before_list: list[float] = []
  mass_neg_after_list: list[float] = []

  for g in range(num_groups):
    start = g * num_generations
    chunk = slice(start, start + num_generations)
    g_seq_adv = seq_advantages_f32[chunk]  # [G]
    g_comp_mask = comp_mask_bool[chunk]  # [G, T]
    g_token_flags = token_flags_bool[chunk]  # [G, T]
    g_clean_mask = clean_mask_bool[chunk]  # [G, T]

    pos_traj = g_seq_adv > 0.0
    neg_traj = g_seq_adv < 0.0
    flagged_pos_adv = 0.0
    clean_pos_adv = 0.0
    flagged_neg_adv = 0.0
    clean_neg_adv = 0.0

    # Positive trajectories: boost clean tokens, attenuate redundant tokens
    # by span_beta_pos.
    if np.any(pos_traj):
      pos_adv_col = g_seq_adv[pos_traj, None]
      flagged_pos_adv = float(np.sum(g_token_flags[pos_traj] * pos_adv_col))
      clean_pos_adv = float(np.sum(g_clean_mask[pos_traj] * pos_adv_col))
      if clean_pos_adv > 1e-12:
        raw_pos_clean_boost = 1.0 + (1.0 - span_beta_pos) * (
            flagged_pos_adv / clean_pos_adv
        )
        if raw_pos_clean_boost > span_alpha_max:
          pos_clean_capped += 1
        pos_clean_boost = min(span_alpha_max, raw_pos_clean_boost)
        pos_clean_boosts.append(pos_clean_boost)
      else:
        pos_clean_boost = 1.0
    else:
      pos_clean_boost = 1.0

    if np.any(neg_traj):
      neg_adv_col = np.abs(g_seq_adv[neg_traj, None])
      flagged_neg_adv = float(np.sum(g_token_flags[neg_traj] * neg_adv_col))
      clean_neg_adv = float(np.sum(g_clean_mask[neg_traj] * neg_adv_col))
      if clean_neg_adv > 1e-12:
        raw_neg_clean_retention = 1.0 - (
            (span_kappa - 1.0) * (flagged_neg_adv / clean_neg_adv)
        )
        if raw_neg_clean_retention < span_beta_min:
          neg_clean_floored += 1
        neg_clean_retention = max(span_beta_min, raw_neg_clean_retention)
        neg_clean_retentions.append(neg_clean_retention)
      else:
        neg_clean_retention = 1.0
    else:
      neg_clean_retention = 1.0

    g_out = np.zeros((num_generations, seq_len), dtype=np.float64)
    for i in range(num_generations):
      adv_i = float(g_seq_adv[i])
      if adv_i > 0.0:
        weights = np.where(
            g_clean_mask[i],
            pos_clean_boost,
            np.where(g_token_flags[i], span_beta_pos, 0.0),
        )
        g_out[i] = weights * adv_i
      elif adv_i < 0.0:
        weights = np.where(
            g_token_flags[i],
            span_kappa,
            np.where(g_clean_mask[i], neg_clean_retention, 0.0),
        )
        g_out[i] = weights * adv_i

    pos_adv_before = clean_pos_adv + flagged_pos_adv
    neg_adv_before = clean_neg_adv + flagged_neg_adv

    if span_renormalize:
      if np.any(pos_traj) and pos_adv_before > 1e-12:
        pos_adv_after_raw = float(np.sum(g_out[pos_traj]))
        if pos_adv_after_raw > 1e-12:
          g_out[pos_traj] *= float(pos_adv_before / pos_adv_after_raw)
        else:
          g_out[pos_traj] = np.where(
              g_comp_mask[pos_traj], g_seq_adv[pos_traj, None], 0.0
          )
      if np.any(neg_traj) and neg_adv_before > 1e-12:
        neg_adv_after_raw = float(np.sum(np.abs(g_out[neg_traj])))
        if neg_adv_after_raw > 1e-12:
          g_out[neg_traj] *= neg_adv_before / neg_adv_after_raw
        else:
          g_out[neg_traj] = np.where(
              g_comp_mask[neg_traj], g_seq_adv[neg_traj, None], 0.0
          )

    out[chunk] = g_out.astype(np.float32)

    pos_adv_after = float(np.sum(g_out[pos_traj]))
    neg_adv_after = float(np.sum(np.abs(g_out[neg_traj])))

    mass_pos_before_list.append(pos_adv_before)
    mass_pos_after_list.append(pos_adv_after)
    mass_neg_before_list.append(neg_adv_before)
    mass_neg_after_list.append(neg_adv_after)

  pos_clean_boost_mean = (
      float(np.mean(pos_clean_boosts)) if pos_clean_boosts else 1.0
  )
  neg_clean_retention_mean = (
      float(np.mean(neg_clean_retentions)) if neg_clean_retentions else 1.0
  )
  pos_clean_capped_frac = (
      float(pos_clean_capped) / float(len(pos_clean_boosts))
      if pos_clean_boosts
      else 0.0
  )
  neg_clean_floored_frac = (
      float(neg_clean_floored) / float(len(neg_clean_retentions))
      if neg_clean_retentions
      else 0.0
  )
  total_pos_before = float(np.sum(mass_pos_before_list))
  total_pos_after = float(np.sum(mass_pos_after_list))
  total_neg_before = float(np.sum(mass_neg_before_list))
  total_neg_after = float(np.sum(mass_neg_after_list))
  mass_pos_ratio = (
      total_pos_after / total_pos_before if total_pos_before > 1e-12 else 1.0
  )
  mass_neg_ratio = (
      total_neg_after / total_neg_before if total_neg_before > 1e-12 else 1.0
  )

  stats: dict[str, ShapingStatsValue] = {
      "advantage/pos_clean_boost": pos_clean_boost_mean,
      "advantage/neg_clean_retention": neg_clean_retention_mean,
      "advantage/pos_clean_capped_frac": pos_clean_capped_frac,
      "advantage/neg_clean_floored_frac": neg_clean_floored_frac,
      "advantage/mass_pos_before": total_pos_before,
      "advantage/mass_pos_after": total_pos_after,
      "advantage/mass_neg_before": total_neg_before,
      "advantage/mass_neg_after": total_neg_after,
      "advantage/mass_pos_ratio": mass_pos_ratio,
      "advantage/mass_neg_ratio": mass_neg_ratio,
      "pos_clean_boosts": pos_clean_boosts,
      "neg_clean_retentions": neg_clean_retentions,
  }

  return out, stats


def groupwise_advantage_redistribution(
    advantages: np.ndarray,
    passed: np.ndarray,
    quality: np.ndarray,
    num_generations: int,
    *,
    gar_lambda_max: float = 2.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, ShapingStatsValue]]:
  """Applies Groupwise Advantage Redistribution (Eq. GAR).

  Applied per group only when `|P| >= 2`, `A_j > 0` for all `j in P`, and
  `sum_{j in P} f_j A_j > 0`:
    `lambda = min(lambda_max, sum_{j in P} A_j / sum_{j in P} (f_j * A_j))`
    `A'_i = lambda * f_i * A_i` for `i in P`, else `A_i`
    `A^new_i = A'_i - mean_{j in V}(A'_j)`

  Args:
    advantages: Sequence-level normalized advantages `A_i`, shape `[B]`.
    passed: Boolean mask of passing trajectories, shape `[B]`.
    quality: Non-negative finite quality multipliers `f_i`, shape `[B]`.
    num_generations: Group size `G`.
    gar_lambda_max: Maximum GAR redistribution multiplier (`lambda_max >= 1.0`)
      — upper cap on the redistribution multiplier `lambda` (MiMo-V2.6
      Section 4.3.2).
    valid_mask: Optional boolean mask of valid trajectories, shape `[B]`.

  Returns:
    Tuple `(new_advantages, stats)` with `new_advantages` of shape `[B]`.
  """
  if not math.isfinite(gar_lambda_max) or gar_lambda_max < 1.0:
    raise ValueError(
        f"gar_lambda_max must be finite and >= 1.0, got {gar_lambda_max}."
    )
  adv_f64 = np.asarray(advantages, dtype=np.float64).ravel()
  pass_bool = np.asarray(passed, dtype=bool).ravel()
  qual_f64 = np.asarray(quality, dtype=np.float64).ravel()
  batch_size = adv_f64.shape[0]
  if pass_bool.shape[0] != batch_size:
    raise ValueError(
        f"passed length ({pass_bool.shape[0]}) does not match advantages"
        f" length ({batch_size})."
    )
  if qual_f64.shape[0] != batch_size:
    raise ValueError(
        f"quality length ({qual_f64.shape[0]}) does not match advantages"
        f" length ({batch_size})."
    )
  if not np.all(np.isfinite(qual_f64)) or np.any(qual_f64 < 0.0):
    raise ValueError("quality entries must be finite and >= 0.0.")

  num_groups = _validate_group_size(batch_size, num_generations)
  if valid_mask is None:
    valid_bool = np.ones(batch_size, dtype=bool)
  else:
    valid_bool = np.asarray(valid_mask, dtype=bool).ravel()
    if valid_bool.shape[0] != batch_size:
      raise ValueError(
          f"valid_mask length ({valid_bool.shape[0]}) does not match"
          f" advantages length ({batch_size})."
      )
  valid_bool = valid_bool & np.isfinite(adv_f64)

  out = adv_f64.astype(np.float32).copy()
  lambdas: list[float] = []
  applied_groups = 0

  for g in range(num_groups):
    start = g * num_generations
    chunk = slice(start, start + num_generations)
    g_valid = valid_bool[chunk]
    valid_idx = np.flatnonzero(g_valid)
    if valid_idx.size == 0:
      lambdas.append(1.0)
      out[chunk] = 0.0
      continue

    g_adv = adv_f64[chunk].copy()
    g_pass = pass_bool[chunk] & g_valid
    g_qual = qual_f64[chunk]
    pass_idx = np.flatnonzero(g_pass)

    lam = 1.0
    if pass_idx.size >= 2 and np.all((pass_adv := g_adv[pass_idx]) > 0.0):
      weighted_adv = g_qual[pass_idx] * pass_adv
      weighted_sum = float(np.sum(weighted_adv))
      if weighted_sum > 1e-12:
        raw_sum = float(np.sum(pass_adv))
        lam = min(float(gar_lambda_max), raw_sum / weighted_sum)
        g_adv[pass_idx] = lam * weighted_adv
        valid_adv = g_adv[valid_idx]
        out[chunk] = 0.0
        out[start + valid_idx] = (valid_adv - np.mean(valid_adv)).astype(
            np.float32
        )
        applied_groups += 1
      else:
        out[chunk] = np.where(g_valid, out[chunk], 0.0).astype(np.float32)
    else:
      out[chunk] = np.where(g_valid, out[chunk], 0.0).astype(np.float32)
    lambdas.append(lam)

  lambda_mean = float(np.mean(lambdas)) if lambdas else 1.0
  applied_frac = float(applied_groups) / float(max(num_groups, 1))
  stats: dict[str, ShapingStatsValue] = {
      "advantage/gar_lambda_mean": lambda_mean,
      "advantage/gar_applied_frac": applied_frac,
      "gar_lambdas": lambdas,
  }
  return out, stats


def _group_normalize_advantages(
    rewards: np.ndarray,
    num_generations: int,
    valid_mask: np.ndarray | None = None,
    *,
    std_normalize: bool = True,
) -> np.ndarray:
  """Computes group-normalized scalar advantages delegating to advantages."""
  if std_normalize:
    return np.asarray(
        advantages_lib.compute_advantages(
            rewards, num_generations, valid_mask=valid_mask
        ),
        dtype=np.float32,
    )
  return np.asarray(
      advantages_lib.compute_drgrpo_advantages(
          rewards, num_generations, valid_mask=valid_mask
      ),
      dtype=np.float32,
  )


@function_registry.register_advantage_estimator("mimo")
def compute_mimo_advantages(
    rewards: np.ndarray,
    num_generations: int,
    valid_mask: np.ndarray | None = None,
    *,
    passed: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
    quality: np.ndarray | None = None,
    ranks: np.ndarray | None = None,
    redundant_token_flags: np.ndarray | None = None,
    completion_mask: np.ndarray | None = None,
    cfg: algorithm_config.MimoAdvantageConfig | None = None,
    stats_out: dict[str, ShapingStatsValue] | None = None,
) -> np.ndarray:
  """Registered `'mimo'` advantage estimator chaining LP -> Norm -> GAR -> SPAN.

  Args:
    rewards: Sequence rewards of shape `[B]`.
    num_generations: Group size `G`.
    valid_mask: Optional boolean mask of valid trajectories `[B]`.
    passed: Optional boolean mask of passing trajectories `[B]`.
    lengths: Optional per-trajectory response lengths `[B]`.
    quality: Optional precomputed quality multipliers `f_i` `[B]`.
    ranks: Optional per-trajectory group ranks `[B]`.
    redundant_token_flags: Optional binary redundant-token mask `h_{i,t}` `[B,
      T]`.
    completion_mask: Active response token mask of shape `[B, T]`.
    cfg: Optional `MimoAdvantageConfig` hyperparameters (LP `lp_*`, GAR
      `gar_lambda_max` / `gar_rank_rho`, SPAN `span_*`, and `std_normalize`).
    stats_out: Optional mutable dictionary populated with LP/GAR/SPAN metrics.

  Returns:
    Token-level advantages `float32[B, T]`, or 1D sequence-level advantages
    `float32[B]` when both `completion_mask` and `redundant_token_flags` are
    `None`.
  """
  mimo_cfg = cfg if cfg is not None else algorithm_config.MimoAdvantageConfig()
  rewards_arr = np.asarray(rewards, dtype=np.float32).ravel()
  batch_size = rewards_arr.shape[0]
  return_1d = completion_mask is None and redundant_token_flags is None

  if completion_mask is None:
    if redundant_token_flags is not None:
      comp_mask = np.ones_like(
          np.asarray(redundant_token_flags), dtype=np.float32
      )
    else:
      comp_mask = np.ones((batch_size, 1), dtype=np.float32)
  else:
    comp_mask = np.asarray(completion_mask, dtype=np.float32)
  if comp_mask.ndim != 2 or comp_mask.shape[0] != batch_size:
    raise ValueError(
        f"completion_mask must have shape [B={batch_size}, T], got"
        f" {comp_mask.shape}."
    )
  valid_bool = (
      np.ones(batch_size, dtype=bool)
      if valid_mask is None
      else np.asarray(valid_mask, dtype=bool).ravel()
  )
  if valid_bool.shape[0] != batch_size:
    raise ValueError(
        f"valid_mask length ({valid_bool.shape[0]}) does not match rewards"
        f" length ({batch_size})."
    )
  valid_bool = valid_bool & np.isfinite(rewards_arr)
  pass_bool = (
      (rewards_arr > 0.0)
      if passed is None
      else np.asarray(passed, dtype=bool).ravel()
  )
  if pass_bool.shape[0] != batch_size:
    raise ValueError(
        f"passed length ({pass_bool.shape[0]}) does not match rewards length"
        f" ({batch_size})."
    )
  pass_bool = pass_bool & valid_bool
  lengths_arr = (
      np.sum(comp_mask != 0, axis=-1).astype(np.int32)
      if lengths is None
      else np.asarray(lengths, dtype=np.int32).ravel()
  )
  if lengths_arr.shape[0] != batch_size:
    raise ValueError(
        f"lengths length ({lengths_arr.shape[0]}) does not match rewards"
        f" length ({batch_size})."
    )
  if redundant_token_flags is None:
    redundant_token_mask = np.zeros_like(comp_mask, dtype=bool)
  else:
    redundant_token_mask = np.asarray(redundant_token_flags) != 0
    if redundant_token_mask.shape != comp_mask.shape:
      raise ValueError(
          f"redundant_token_flags shape {redundant_token_mask.shape} must match"
          f" completion_mask shape {comp_mask.shape}."
      )

  # Advantage chaining: LP -> Group Normalization -> GAR -> SPAN.
  penalized_rewards, lp_stats = group_relative_length_penalty(
      rewards_arr,
      pass_bool,
      lengths_arr,
      num_generations,
      lp_pass_rate_threshold=mimo_cfg.lp_pass_rate_threshold,
      lp_percentile=mimo_cfg.lp_percentile,
      lp_max_penalty=mimo_cfg.lp_max_penalty,
      lp_grace_ratio=mimo_cfg.lp_grace_ratio,
      lp_saturation_ratio=mimo_cfg.lp_saturation_ratio,
      lp_ramp_exponent=mimo_cfg.lp_ramp_exponent,
      valid_mask=valid_bool,
  )

  seq_adv = _group_normalize_advantages(
      penalized_rewards,
      num_generations,
      valid_bool,
      std_normalize=mimo_cfg.std_normalize,
  )

  if quality is not None and ranks is not None:
    raise ValueError("Cannot specify both `quality` and `ranks`.")
  if quality is None:
    if ranks is not None:
      ranks_arr = np.asarray(ranks, dtype=np.float32).ravel()
      if ranks_arr.shape[0] != batch_size:
        raise ValueError(
            f"ranks length ({ranks_arr.shape[0]}) does not match rewards"
            f" length ({batch_size})."
        )
      qual_arr = quality_from_ranks(
          ranks_arr,
          num_generations,
          pass_bool,
          gar_rank_rho=mimo_cfg.gar_rank_rho,
      )
    else:
      qual_arr = np.ones(batch_size, dtype=np.float32)
  else:
    qual_arr = np.asarray(quality, dtype=np.float32).ravel()

  gar_adv, gar_stats = groupwise_advantage_redistribution(
      seq_adv,
      pass_bool,
      qual_arr,
      num_generations,
      gar_lambda_max=mimo_cfg.gar_lambda_max,
      valid_mask=valid_bool,
  )

  token_adv, span_stats = span_mask_token_advantages(
      gar_adv,
      redundant_token_mask,
      comp_mask,
      num_generations,
      span_beta_pos=mimo_cfg.span_beta_pos,
      span_alpha_max=mimo_cfg.span_alpha_max,
      span_kappa=mimo_cfg.span_kappa,
      span_beta_min=mimo_cfg.span_beta_min,
      span_renormalize=mimo_cfg.span_renormalize,
  )

  token_adv = np.where(valid_bool[:, None], token_adv, 0.0).astype(np.float32)

  if stats_out is not None:
    stats_out.update(lp_stats)
    stats_out.update(gar_stats)
    stats_out.update(span_stats)

  if return_1d:
    return token_adv[:, 0]
  return token_adv
