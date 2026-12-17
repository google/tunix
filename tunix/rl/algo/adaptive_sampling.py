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

"""Multi-round Reinforce-Ada per-prompt adaptive sampling policy.

Implements sequential, per-prompt rollout expansion with fixed-size balanced
downsampling (Reinforce-Ada, https://arxiv.org/abs/2510.04996). Each prompt
starts with `round_sizes[0]` rollouts: easy all-positive tied groups drop
immediately, low-signal or hard prompts expand through `round_sizes[1:]`, and
once a prompt gathers enough contrast (or exhausts its schedule) it emits
`target_group_size` indices after the caller computes advantages over the full
accumulated pool.
"""

from collections.abc import Sequence
import dataclasses
from typing import Literal

import numpy as np
from tunix.rl.algo import advantages as advantages_lib

DecisionReason = Literal[
    "all_positive",
    "all_negative",
    "top_up",
    "under_quota",
    "quota_met",
    "exhausted",
    "insufficient_valid",
    "degenerate_valid",
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class RoundDecision:
  """Per-prompt outcome after scoring one adaptive sampling round.

  Attributes:
    action: `"emit"` to materialize `selected_indices` for training, `"expand"`
      to dispatch `extra_generations` additional rollouts, or `"drop"` to
      discard the prompt and release its dispatch slot.
    reason: Why `action` was chosen (used for pipeline observability).
    extra_generations: Positive rollout count to request when `action ==
      "expand"`; `0` otherwise.
    selected_indices: Sorted unique indices into the prompt's accumulated pool
      when `action == "emit"`; empty otherwise.
    pos_count: Count of finite valid rewards strictly above `reward_threshold`.
    neg_count: Count of finite valid rewards at or below `reward_threshold`.
    invalid_count: Count of invalid or non-finite trajectories in the pool.
  """

  action: Literal["emit", "expand", "drop"]
  reason: DecisionReason
  extra_generations: int = 0
  selected_indices: tuple[int, ...] = ()
  pos_count: int = 0
  neg_count: int = 0
  invalid_count: int = 0


def _partition_indices(
    rewards: Sequence[float],
    valid_mask: Sequence[bool],
    reward_threshold: float,
) -> tuple[list[int], list[int], list[int]]:
  """Splits pool indices into `(positive, negative, invalid)` lists."""
  pos: list[int] = []
  neg: list[int] = []
  invalid: list[int] = []
  for idx, (reward, is_valid) in enumerate(
      zip(rewards, valid_mask, strict=True)
  ):
    if not is_valid or not np.isfinite(reward):
      invalid.append(idx)
    elif reward > reward_threshold:
      pos.append(idx)
    else:
      neg.append(idx)
  return pos, neg, invalid


def select_balanced_indices(
    pos_indices: Sequence[int],
    neg_indices: Sequence[int],
    invalid_indices: Sequence[int],
    target_group_size: int,
    rng: np.random.Generator,
) -> tuple[int, ...]:
  """Selects `target_group_size` unique indices, balancing positives/negatives.

  Draws up to `target_group_size // 2` positive indices and
  `target_group_size - take_pos` negative indices uniformly without replacement,
  backfilling any shortfall from the remaining valid class and finally from
  `invalid_indices` so the output length always equals `target_group_size`.

  Args:
    pos_indices: Pool indices classified as positive.
    neg_indices: Pool indices classified as negative.
    invalid_indices: Pool indices for invalid or non-finite trajectories.
    target_group_size: Exact number of indices to select.
    rng: NumPy generator used for shuffling within each class.

  Returns:
    Sorted tuple of `target_group_size` unique pool indices.
  """
  total = len(pos_indices) + len(neg_indices) + len(invalid_indices)
  if target_group_size < 0 or target_group_size > total:
    raise ValueError(
        f"target_group_size={target_group_size} must lie in [0, {total}]."
    )
  if target_group_size == total:
    return tuple(range(total))

  half = target_group_size // 2
  take_pos = min(len(pos_indices), half)
  take_neg = min(len(neg_indices), target_group_size - take_pos)
  if take_pos + take_neg < target_group_size:
    take_pos = min(len(pos_indices), target_group_size - take_neg)
  take_invalid = target_group_size - take_pos - take_neg

  chosen: list[int] = []
  if take_pos:
    pos_arr = np.asarray(pos_indices, dtype=np.int64)
    chosen.extend(
        int(i) for i in rng.choice(pos_arr, size=take_pos, replace=False)
    )
  if take_neg:
    neg_arr = np.asarray(neg_indices, dtype=np.int64)
    chosen.extend(
        int(i) for i in rng.choice(neg_arr, size=take_neg, replace=False)
    )
  if take_invalid:
    chosen.extend(int(i) for i in invalid_indices[:take_invalid])
  return tuple(sorted(chosen))


def decide_round(
    rewards: Sequence[float],
    valid_mask: Sequence[bool],
    *,
    round_idx: int,
    round_sizes: Sequence[int],
    target_group_size: int,
    min_per_class: int,
    reward_threshold: float,
    rng: np.random.Generator,
) -> RoundDecision:
  """Decides whether to emit, expand, or drop a prompt after `round_idx`.

  Args:
    rewards: Accumulated scalar rewards across rounds `0..round_idx`.
    valid_mask: Boolean validity mask aligned with `rewards`.
    round_idx: Zero-based index of the round that just completed.
    round_sizes: Configured per-round rollout counts.
    target_group_size: Fixed trained group size `G` emitted downstream.
    min_per_class: Minimum positive and negative valid counts required before
      stopping early (`1` for Reinforce-Ada-pos, `G // 2` for
      Reinforce-Ada-balance).
    reward_threshold: Cutoff classifying a valid reward as positive when `reward
      > reward_threshold`.
    rng: NumPy generator used for balanced downsampling when `len(rewards) >
      target_group_size`.

  Returns:
    The `RoundDecision` for this prompt.
  """
  if not 0 <= round_idx < len(round_sizes):
    raise ValueError(
        f"round_idx={round_idx} out of range for {len(round_sizes)} rounds."
    )
  if len(rewards) != len(valid_mask):
    raise ValueError(
        f"rewards length {len(rewards)} != valid_mask length {len(valid_mask)}."
    )

  n = len(rewards)
  is_last_round = round_idx + 1 >= len(round_sizes)
  pos, neg, invalid = _partition_indices(rewards, valid_mask, reward_threshold)
  valid_count = len(pos) + len(neg)

  def _make(
      action: Literal["emit", "expand", "drop"],
      reason: DecisionReason,
      *,
      extra_generations: int = 0,
      selected_indices: tuple[int, ...] = (),
  ) -> RoundDecision:
    return RoundDecision(
        action=action,
        reason=reason,
        extra_generations=extra_generations,
        selected_indices=selected_indices,
        pos_count=len(pos),
        neg_count=len(neg),
        invalid_count=len(invalid),
    )

  # Degenerate outage: fewer than 2 valid trajectories, so variance cannot be
  # judged. Expand until we reach `target_group_size`, then emit as a
  # degenerate group so failures surface in step telemetry rather than looping.
  if valid_count < advantages_lib.MIN_VALID_TRAJECTORIES_FOR_ADVANTAGE:
    if n < target_group_size and not is_last_round:
      return _make(
          "expand",
          "insufficient_valid",
          extra_generations=round_sizes[round_idx + 1],
      )
    if n >= target_group_size:
      return _make(
          "emit",
          "degenerate_valid",
          selected_indices=tuple(range(target_group_size)),
      )
    return _make("drop", "insufficient_valid")

  # Tied rewards (zero variance): drop all-positive groups immediately to save
  # compute on easy prompts; expand all-negative groups up to the final round.
  if advantages_lib.tied_rewards(rewards, valid_mask):
    if not neg:
      return _make("drop", "all_positive")
    if is_last_round:
      return _make("drop", "exhausted")
    return _make(
        "expand", "all_negative", extra_generations=round_sizes[round_idx + 1]
    )

  # Mixed rewards with non-zero variance.
  quota_met = len(pos) >= min_per_class and len(neg) >= min_per_class
  if n >= target_group_size and (quota_met or is_last_round):
    selected = (
        tuple(range(n))
        if n == target_group_size
        else select_balanced_indices(pos, neg, invalid, target_group_size, rng)
    )
    return _make(
        "emit",
        "quota_met" if quota_met else "exhausted",
        selected_indices=selected,
    )
  if is_last_round:
    return _make("drop", "exhausted")
  # Once the class quota is already met below `target_group_size`, top up
  # directly to `target_group_size` instead of overshooting.
  if quota_met and n < target_group_size:
    return _make("expand", "top_up", extra_generations=target_group_size - n)
  return _make(
      "expand", "under_quota", extra_generations=round_sizes[round_idx + 1]
  )
