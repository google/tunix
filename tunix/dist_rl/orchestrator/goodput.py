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

"""Per-step goodput token ledger and metrics for distributed RL."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import itertools

from absl import logging
import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import logging_utils

TOKEN_FATES: tuple[str, ...] = (
    "effective",
    "zero_advantage",
    "loss_masked",
    "invalid",
    "filtered",
)

ZERO_ADVANTAGE_ATOL = 1e-8


def sampled_tokens(item: datatypes.TrajectoryItem) -> int | None:
  """Returns how many completion tokens `item` sampled, if recorded."""
  traj = item.traj
  if not isinstance(traj, Mapping):
    return None
  turn_lengths = traj.get("assistant_turn_lengths")
  if turn_lengths is None:
    return None
  return sum(int(n) for n in turn_lengths)


@dataclasses.dataclass(frozen=True, kw_only=True)
class RolloutTokens:
  """Token counts of one rollout after advantages are computed."""

  traj_id: str
  sampled_tokens: int | None
  loss_tokens: int
  effective_tokens: int
  is_valid: bool

  @classmethod
  def of(
      cls,
      item: datatypes.TrajectoryItem,
      payload: datatypes.RLTrainerPayload,
  ) -> RolloutTokens:
    """Reads `RolloutTokens` from a scored rollout and its trainer payload."""
    loss_mask = np.asarray(payload.completion_mask) != 0
    advantages = np.asarray(payload.advantages, dtype=np.float32)
    if advantages.size == 1:
      advantages = advantages.reshape(())
    elif advantages.shape != loss_mask.shape:
      raise ValueError(
          f"{item.traj_id}: advantages must hold one value per rollout or per"
          f" completion token; got shape {advantages.shape} for a"
          f" completion_mask of shape {loss_mask.shape}."
      )
    effective_mask = loss_mask & (np.abs(advantages) > ZERO_ADVANTAGE_ATOL)
    return cls(
        traj_id=item.traj_id,
        sampled_tokens=sampled_tokens(item),
        loss_tokens=int(np.count_nonzero(loss_mask)),
        effective_tokens=int(np.count_nonzero(effective_mask)),
        is_valid=item.is_valid,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class TokenLedger:
  """Where the tokens sampled by one train step's rollouts went."""

  generated_tokens: int
  effective_tokens: int
  zero_advantage_tokens: int
  loss_masked_tokens: int
  invalid_tokens: int
  filtered_tokens: int
  accounting_error_tokens: int
  covered_rollouts: int
  total_rollouts: int
  effective_rollouts: int

  @property
  def sample_goodput(self) -> float | None:
    """Effective over generated tokens, or None when none were generated."""
    if self.generated_tokens == 0:
      return None
    return self.effective_tokens / self.generated_tokens

  @property
  def ledger_coverage(self) -> float | None:
    """Covered over total rollouts, or None when the step had no rollouts."""
    if self.total_rollouts == 0:
      return None
    return self.covered_rollouts / self.total_rollouts

  def fate_tokens(self) -> Mapping[str, int]:
    """Returns the token count of every fate, keyed by `TOKEN_FATES`."""
    return dict(
        zip(
            TOKEN_FATES,
            (
                self.effective_tokens,
                self.zero_advantage_tokens,
                self.loss_masked_tokens,
                self.invalid_tokens,
                self.filtered_tokens,
            ),
            strict=True,
        )
    )


def token_ledger(
    consumed: Sequence[RolloutTokens],
    filtered_groups: Sequence[Sequence[datatypes.TrajectoryItem]],
) -> TokenLedger:
  """Places the tokens a train step's rollouts sampled into their fates."""
  generated = effective = zero_advantage = loss_masked = invalid = 0
  accounting_error = covered = effective_rollouts = 0
  over_sampled: list[str] = []
  for rollout in consumed:
    if rollout.sampled_tokens is None:
      continue
    covered += 1
    generated += rollout.sampled_tokens
    if not rollout.is_valid:
      invalid += rollout.sampled_tokens
      continue
    effective += rollout.effective_tokens
    zero_advantage += rollout.loss_tokens - rollout.effective_tokens
    if rollout.effective_tokens > 0:
      effective_rollouts += 1
    unmasked = rollout.sampled_tokens - rollout.loss_tokens
    if unmasked >= 0:
      loss_masked += unmasked
    else:
      accounting_error -= unmasked
      over_sampled.append(rollout.traj_id)

  filtered_items = list(itertools.chain.from_iterable(filtered_groups))
  filtered_counts = [
      count
      for count in map(sampled_tokens, filtered_items)
      if count is not None
  ]
  filtered = sum(filtered_counts)
  covered += len(filtered_counts)
  generated += filtered

  if over_sampled:
    logging.warning(
        "Goodput ledger: %d consumed rollouts have more loss tokens than"
        " sampled tokens; counting the %d excess tokens as"
        " accounting_error_tokens: %s",
        len(over_sampled),
        accounting_error,
        logging_utils.summarize_list(over_sampled),
    )
  return TokenLedger(
      generated_tokens=generated,
      effective_tokens=effective,
      zero_advantage_tokens=zero_advantage,
      loss_masked_tokens=loss_masked,
      invalid_tokens=invalid,
      filtered_tokens=filtered,
      accounting_error_tokens=accounting_error,
      covered_rollouts=covered,
      total_rollouts=len(consumed) + len(filtered_items),
      effective_rollouts=effective_rollouts,
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepGoodput:
  """One train step's goodput token ledger and wall-time denominator."""

  ledger: TokenLedger
  step_time_sec: float

  @property
  def effective_tokens_per_sec(self) -> float | None:
    """Effective tokens over step wall seconds, or None without a step time."""
    if self.step_time_sec <= 0:
      return None
    return self.ledger.effective_tokens / self.step_time_sec


def goodput_metrics(step_goodput: StepGoodput) -> dict[str, float]:
  """Computes the step's `goodput/*` metrics for `MetricsLogger`."""
  ledger = step_goodput.ledger
  metrics = {
      "goodput/generated_tokens": float(ledger.generated_tokens),
      "goodput/effective_tokens": float(ledger.effective_tokens),
      "goodput/zero_advantage_tokens": float(ledger.zero_advantage_tokens),
      "goodput/loss_masked_tokens": float(ledger.loss_masked_tokens),
      "goodput/invalid_tokens": float(ledger.invalid_tokens),
      "goodput/filtered_tokens": float(ledger.filtered_tokens),
      "goodput/accounting_error_tokens": float(ledger.accounting_error_tokens),
      "goodput/effective_rollouts": float(ledger.effective_rollouts),
  }
  ratios = {
      "goodput/ledger_coverage": ledger.ledger_coverage,
      "goodput/sample_goodput": ledger.sample_goodput,
      "goodput/effective_tokens_per_sec": step_goodput.effective_tokens_per_sec,
  }
  for name, ratio in ratios.items():
    if ratio is not None:
      metrics[name] = ratio
  return metrics


def goodput_log_line(step_goodput: StepGoodput, *, step: int) -> str:
  """Formats the step's `[goodput]` log line."""
  ledger = step_goodput.ledger
  sg = (
      "n/a"
      if ledger.sample_goodput is None
      else format(ledger.sample_goodput, ".4f")
  )
  rate = (
      "n/a"
      if step_goodput.effective_tokens_per_sec is None
      else format(step_goodput.effective_tokens_per_sec, ".1f")
  )
  return (
      f"[goodput] step={step}"
      f" generated_tokens={ledger.generated_tokens}"
      f" effective_tokens={ledger.effective_tokens}"
      f" zero_advantage_tokens={ledger.zero_advantage_tokens}"
      f" loss_masked_tokens={ledger.loss_masked_tokens}"
      f" invalid_tokens={ledger.invalid_tokens}"
      f" filtered_tokens={ledger.filtered_tokens}"
      f" accounting_error_tokens={ledger.accounting_error_tokens}"
      f" covered_rollouts={ledger.covered_rollouts}"
      f" total_rollouts={ledger.total_rollouts}"
      f" effective_rollouts={ledger.effective_rollouts}"
      f" sample_goodput={sg}"
      f" effective_tokens_per_sec={rate}"
  )
