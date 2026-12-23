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

"""Schema diagnostics for Tunix RL trajectories."""

from collections.abc import Mapping, Sequence
import math
import types

import numpy as np
import pandas as pd
from tunix.rl.agentic.agents import agent_types
from tunix.rl.algo import advantages
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types
from tunix.trajectory.explorer.diagnostics import formatting
from tunix.trajectory.explorer.diagnostics import schema_diagnostics

_RUNNING_STATUS = agent_types.TrajectoryStatus.RUNNING.name
# The statuses, stripped and upper-cased, of the rollouts that are not valid
# for training: unset (blank), still running, or dropped by the trainer.
_INVALID_STATUSES = frozenset({
    "",
    _RUNNING_STATUS,
    *(status.name for status in agent_types.INVALID_TRAJECTORY_STATUSES),
})
# The key of `TrajectoryMetrics.extra` under which a trainer records the
# rollout's advantage.
_ADVANTAGE_KEY = "advantage"
_MIN_VALID = advantages.MIN_VALID_TRAJECTORIES_FOR_ADVANTAGE
# Valid rewards whose sample standard deviation is at most this count as equal.
_ZERO_STD_TOLERANCE = 1e-6
# The regimes of complete prompt groups, in display order, with their labels.
_REGIME_LABELS = types.MappingProxyType({
    "contrastive": f"contrastive (valid>={_MIN_VALID}, std>0)",
    "zero_std_dead": f"zero_std_dead (valid>={_MIN_VALID}, std=0, mean<=0)",
    "zero_std_saturated": "zero_std_saturated (std=0, mean>0)",
    "degenerate": f"degenerate (valid<{_MIN_VALID})",
})
# How many groups each sample table lists.
_NUM_SAMPLE_GROUPS = 5
# The sample tables' run summary keys, in display order, with their titles.
_SAMPLE_TITLES = types.MappingProxyType({
    "contrastive": "Sample Contrastive Groups:",
    "dead_or_degenerate": "Sample Dead / Degenerate Groups:",
})
_SAMPLE_HEADERS = (
    "prompt_id",
    "valid",
    "masked",
    "valid_mean",
    "valid_std",
    "agent steps (min/mean/max)",
    "statuses",
)


class TunixDiagnostics(
    schema_diagnostics.SchemaDiagnostics[trajectory_types.TunixTrajectory]
):
  """Diagnostics for Tunix RL trajectories (`TunixTrajectory`).

  Columns (all but `valid`, `logp_mean` and `logp_min` are hidden from the
  `summary` table; `show` prints its own selection, see `format_show_header`):
    masked_out: Whether the overlong filter zeroed the trajectory's training
      masks; null until the episode is post-processed.
    prompt_id: The prompt the rollout answered; the rollouts of a prompt form
      its group, whose rewards set their advantages. Null if unset or empty
      (`RolloutRequest`'s default): such a rollout is ungrouped, as in the
      trainer's `trajectory_queue_manager.default_key_fn`. It is the rollout's
      `group_key`, so `summary --limit` and the prompt groups agree on what a
      group is.
    group_index: The index of the rollout among the samples of its prompt;
      null if `prompt_id` is null (the rollout is ungrouped).
    trainable_tokens: The number of tokens the policy sampled (mask 1), the
      sum of the agent steps' `assistant_masks`: 0 if the rollout has no agent
      step, and null if it has some but none reports masks. The overlong
      filter zeroes only the masks sent to the trainer, not the stored ones,
      so a masked-out rollout keeps its count.
    valid: Whether the rollout is valid for training, judging from what the
      store records: its status is set and is neither RUNNING nor one of
      `agent_types.INVALID_TRAJECTORY_STATUSES`, it was not masked out, it has
      trainable tokens (unless `trainable_tokens` is null), and its reward is
      set and finite. The checks mirror the trainer's
      `agent_types.is_valid_trajectory_dict` and finite-reward mask in
      `payload_builder.create_trainer_payloads`. Never null. It judges the
      rollout alone, so it does not show that the trainer's loss leaves out
      the tokens whose logprobs are not finite, nor that, with any advantage
      estimator but `gae` (PPO's default), the trainer trains on no rollout of
      a prompt group with fewer than
      `advantages.MIN_VALID_TRAJECTORIES_FOR_ADVANTAGE` (2) valid rollouts.
    logp_mean: The mean of the rollout's finite logprobs at mask 1: those of
      the agent steps that report logprobs, every token of a step without
      masks; null if there is none.
    logp_min: The smallest of those finite logprobs; null if there is none.
    logp_tokens: The number of those finite logprobs, which weighs the rollout
      in the run's mean; null if no agent step reports logprobs.
    nonfinite_logp: The number of NaN or infinite logprobs at mask 1; null if
      no agent step reports logprobs.
    misaligned_logp_steps: The number of agent steps whose `logprobs` and
      `assistant_masks` differ in length; null if no agent step reports
      logprobs. Their logprobs are left out of the columns above, rather than
      stopping the analysis of the run.
  """

  COLUMN_DTYPES = types.MappingProxyType({
      "masked_out": "boolean",
      "prompt_id": "string",
      "group_index": "Int64",
      "trainable_tokens": "Int64",
      "valid": "boolean",
      "logp_mean": "Float64",
      "logp_min": "Float64",
      "logp_tokens": "Int64",
      "nonfinite_logp": "Int64",
      "misaligned_logp_steps": "Int64",
  })
  HIDDEN_COLUMNS = frozenset({
      "masked_out",
      "prompt_id",
      "group_index",
      "trainable_tokens",
      "logp_tokens",
      "nonfinite_logp",
      "misaligned_logp_steps",
  })
  # `compute_columns` reads these from the metadata, never from the steps.
  METADATA_COLUMNS = frozenset({"masked_out", "prompt_id", "group_index"})

  def compute_columns(
      self, record: trajectory_types.TunixTrajectory
  ) -> Mapping[str, schema_diagnostics.JsonScalar]:
    """Returns the record's value of each column."""
    prompt_id = self.group_key(record)
    trainable_tokens = _trainable_tokens(record)
    return {
        "masked_out": record.masked_out,
        "prompt_id": prompt_id,
        "group_index": None if prompt_id is None else record.group_index,
        "trainable_tokens": trainable_tokens,
        "valid": _is_valid(record, trainable_tokens),
        **_logprob_columns(record),
    }

  def compute_run_summary(
      self, df: pd.DataFrame
  ) -> Mapping[str, schema_diagnostics.JsonValue]:
    """Returns the prompt groups, logprob health and sample groups of the run.

    The keys are `prompt_groups` (see `_prompt_groups`), `logprobs` (see
    `_logprobs`) and `sample_groups` (see `_sample_groups`).

    Args:
      df: The run's core columns, then this class's columns, one row per Tunix
        trajectory.
    """
    rollouts = df[df["prompt_id"].notna()]
    groups = _groups(rollouts)
    return {
        "prompt_groups": _prompt_groups(groups, len(df) - len(rollouts)),
        "logprobs": _logprobs(df),
        "sample_groups": _sample_groups(groups, rollouts),
    }

  def group_key(
      self, metadata: trajectory_lib.TrajectoryMetadata
  ) -> str | None:
    """Returns the rollout's `prompt_id`, the key of its prompt group.

    Args:
      metadata: The listed metadata of a trajectory of any schema.

    Returns:
      The `prompt_id`, or None if it is unset or empty, or if `metadata` is not
      Tunix metadata.
    """
    if not isinstance(metadata, trajectory_types.TunixTrajectoryMetadata):
      return None
    return metadata.prompt_id or None

  def compute_group_summary(
      self,
      group: pd.DataFrame,
      row_label: int,
      metrics: trajectory_lib.TrajectoryMetrics | None,
  ) -> Mapping[str, schema_diagnostics.JsonValue]:
    """Returns the rollout's prompt group and advantage.

    Args:
      group: The rollouts of the rollout's prompt group, which share its
        `prompt_id` (see `group_key`): the core columns, then the Tunix columns.
      row_label: The label of the rollout's row in `group`.
      metrics: The rollout's metrics, or None if the store has none for it.

    Returns:
      `prompt_id`; the statistics of the prompt group that `summary` computes
      (see `_groups`): `rollouts`, `valid`, `valid_mean`, `valid_std` and
      `regime`; and `advantage`, with `advantage_source`, the first of:
        recorded: the finite advantage that the trainer recorded in the
          rollout's metrics, under `extra["advantage"]`;
        recorded_nonfinite: None, when the trainer recorded a NaN or infinite
          advantage under `extra["advantage"]`;
        incomplete: None, while a rollout of the group runs;
        single_rollout: None, as a prompt with 1 rollout has no group;
        invalid: None, as the trainer trains on no token of a rollout that is
          not valid (see the `valid` column);
        grpo_preview: the advantage that the default `grpo` estimator,
          `advantages.compute_advantages`, gives the rollout from the stored
          `total_reward` of the group's valid rollouts: 0 in a degenerate
          group. It is the trainer's advantage only if the trainer computes
          `grpo` advantages from those rewards, i.e. without reward functions
          that add to them, and leaves out invalid rollouts: one that passes
          no `valid_mask`, such as `agentic_grpo_learner`, counts them in the
          group's mean and standard deviation.

    Raises:
      TypeError: If the recorded advantage is neither None nor a number.
    """
    prompt_id = group.loc[row_label, "prompt_id"]
    prompt_group = _groups(group).loc[prompt_id]
    recorded = _recorded_advantage(
        metrics, str(group.loc[row_label, "trajectory_id"])
    )
    if recorded is not None:
      if math.isfinite(recorded):
        advantage, source = recorded, "recorded"
      else:
        advantage, source = None, "recorded_nonfinite"
    elif prompt_group["regime"] == "incomplete":
      advantage, source = None, "incomplete"
    elif len(group) == 1:
      advantage, source = None, "single_rollout"
    elif not group.loc[row_label, "valid"]:
      advantage, source = None, "invalid"
    else:
      source = "grpo_preview"
      preview = advantages.compute_advantages(
          group["total_reward"].to_numpy(dtype=float),
          num_generations=len(group),
          valid_mask=group["valid"].to_numpy(dtype=bool),
      )
      advantage = float(pd.Series(preview, index=group.index)[row_label])
    # Without enough valid rollouts, the mean or standard deviation is NaN.
    mean, std = prompt_group["valid_mean"], prompt_group["valid_std"]
    return {
        "prompt_id": str(prompt_id),
        "rollouts": int(prompt_group["rollouts"]),
        "valid": int(prompt_group["valid"]),
        "valid_mean": None if math.isnan(mean) else float(mean),
        "valid_std": None if math.isnan(std) else float(std),
        "regime": str(prompt_group["regime"]),
        "advantage": advantage,
        "advantage_source": source,
    }

  def format_show_header(
      self, values: Mapping[str, schema_diagnostics.JsonScalar]
  ) -> Sequence[str]:
    """Returns the header lines of a rollout in `show`.

    They give its prompt, its index among the prompt's samples, its validity
    and its logprobs at mask 1: their mean, their minimum, and `logp_finite`,
    the number of finite ones out of all of them (see `_format_logp_finite`).

    Args:
      values: The rollout's `extract()` values.
    """
    float_spec = formatting.FLOAT_SPEC
    return [
        *(
            f"{column}: {formatting.format_optional(values[column], spec)}"
            for column, spec in (
                ("prompt_id", ""),
                ("group_index", ""),
                ("valid", ""),
                ("logp_mean", float_spec),
                ("logp_min", float_spec),
            )
        ),
        f"logp_finite: {_format_logp_finite(values)}",
    ]

  def format_show_group(
      self, group_summary: Mapping[str, schema_diagnostics.JsonValue]
  ) -> Sequence[str]:
    """Returns the `advantage:` line, with the prompt group's statistics.

    Args:
      group_summary: The rollout's `summarize_group()` result.

    Raises:
      ValueError: If `advantage_source` is not one that `compute_group_summary`
        returns.
    """
    source = group_summary["advantage_source"]
    if source == "single_rollout":
      return [f"advantage: {formatting.MISSING} (prompt group has 1 rollout)"]
    float_spec = formatting.FLOAT_SPEC
    valid_mean = formatting.format_optional(
        group_summary["valid_mean"], float_spec
    )
    valid_std = formatting.format_optional(
        group_summary["valid_std"], float_spec
    )
    group_stats = (
        f"valid reward mean {valid_mean}, std {valid_std}, valid"
        f" {group_summary['valid']}/{group_summary['rollouts']}"
    )
    if source == "incomplete":
      return [
          f"advantage: {formatting.MISSING} (incomplete prompt group;"
          f" {group_stats})"
      ]
    if source == "invalid":
      return [f"advantage: invalid (prompt group {group_stats})"]
    if source == "recorded_nonfinite":
      return [
          "advantage: non-finite (recorded by trainer; prompt group"
          f" {group_stats})"
      ]
    if source == "recorded":
      origin = "recorded by trainer"
    elif source == "grpo_preview" and group_summary["regime"] == "degenerate":
      origin = "grpo preview, degenerate"
    elif source == "grpo_preview":
      origin = "grpo preview"
    else:
      raise ValueError(f"Unknown advantage source {source!r}.")
    advantage = formatting.format_optional(
        group_summary["advantage"], float_spec
    )
    return [f"advantage: {advantage} ({origin}; prompt group {group_stats})"]

  def format_summary_totals(
      self,
      run_summary: Mapping[str, schema_diagnostics.JsonValue],
      num_trajectories: int,
  ) -> Sequence[str]:
    """Returns the prompt groups, the logprobs line and the sample tables."""
    del num_trajectories  # Unused.
    return (
        *_format_prompt_groups(_as_dict(run_summary["prompt_groups"])),
        *_format_logprobs(run_summary["logprobs"]),
        *_format_sample_groups(_as_dict(run_summary["sample_groups"])),
    )


def _trainable_tokens(
    trajectory: trajectory_types.TunixTrajectory,
) -> int | None:
  """Returns the sum of the agent steps' `assistant_masks`.

  A rollout without agent steps (e.g. `max_steps=0`) sampled nothing, so it has
  0 trainable tokens, as the trainer sums its empty `conversation_masks`. None
  if the rollout has agent steps but none reports masks (the store excluded
  them, or the rollout did not track tokens).

  Args:
    trajectory: Trajectory whose agent step masks are summed.
  """
  agent_steps = [
      step
      for step in trajectory.steps
      if isinstance(step, trajectory_types.TunixAgentStep)
  ]
  masks = [
      step.assistant_masks
      for step in agent_steps
      if step.assistant_masks is not None
  ]
  if agent_steps and not masks:
    return None
  return sum(int(np.sum(m)) for m in masks)


def _is_valid(
    trajectory: trajectory_types.TunixTrajectory,
    trainable_tokens: int | None,
) -> bool:
  """Returns the `valid` column of a trajectory; see `TunixDiagnostics`.

  Never None, unlike the other Tunix columns. An unset status or reward makes
  the rollout invalid, while an unset `masked_out` (an episode that was not
  post-processed) or `trainable_tokens` (agent steps that report no masks) skips
  its check, as the trainer skips the mask check of a rollout without masks.

  Args:
    trajectory: The rollout.
    trainable_tokens: Its `trainable_tokens` column (see `_trainable_tokens`).
  """
  status = trajectory.status
  reward = trajectory.total_reward
  if status is None or reward is None:
    return False
  return (
      status.strip().upper() not in _INVALID_STATUSES
      and not trajectory.masked_out
      and (trainable_tokens is None or trainable_tokens > 0)
      and math.isfinite(reward)
  )


def _logprob_columns(
    trajectory: trajectory_types.TunixTrajectory,
) -> dict[str, schema_diagnostics.JsonScalar]:
  """Returns the logprob columns of a trajectory; see `TunixDiagnostics`."""
  counted: list[np.ndarray] = []
  num_logprob_steps = 0
  num_misaligned = 0
  for step in trajectory.steps:
    if not isinstance(step, trajectory_types.TunixAgentStep):
      continue
    if step.logprobs is None:
      continue
    num_logprob_steps += 1
    logprobs = np.asarray(step.logprobs, dtype=float)
    masks = step.assistant_masks
    if masks is None:
      # Only a step with masks has a template suffix (mask 0) after the tokens
      # the policy sampled, so every logprob of this step is a sampled token's.
      counted.append(logprobs)
    elif len(masks) == len(logprobs):
      counted.append(logprobs[np.asarray(masks, dtype=bool)])
    else:
      num_misaligned += 1
  if not num_logprob_steps:
    return {
        "logp_mean": None,
        "logp_min": None,
        "logp_tokens": None,
        "nonfinite_logp": None,
        "misaligned_logp_steps": None,
    }
  values = np.concatenate(counted) if counted else np.empty(0)
  finite = values[np.isfinite(values)]
  return {
      "logp_mean": float(finite.mean()) if finite.size else None,
      "logp_min": float(finite.min()) if finite.size else None,
      "logp_tokens": int(finite.size),
      "nonfinite_logp": int(values.size - finite.size),
      "misaligned_logp_steps": num_misaligned,
  }


def _recorded_advantage(
    metrics: trajectory_lib.TrajectoryMetrics | None, trajectory_id: str
) -> float | None:
  """Returns the advantage that the trainer recorded in a rollout's metrics.

  A trainer that computes the rollout's advantage records it under
  `extra["advantage"]`, as `agentic_grpo_learner` does.

  Args:
    metrics: The rollout's metrics, or None if the store has none for it.
    trajectory_id: The rollout's ID, which errors name.

  Returns:
    The recorded advantage (which may be non-finite), or None if the metrics
    hold none or store None under `extra["advantage"]`.

  Raises:
    TypeError: If the recorded advantage is neither None nor a number.
  """
  if metrics is None or metrics.extra is None:
    return None
  if _ADVANTAGE_KEY not in metrics.extra:
    return None
  advantage = metrics.extra[_ADVANTAGE_KEY]
  if advantage is None:
    return None
  if isinstance(advantage, bool) or not isinstance(advantage, (int, float)):
    raise TypeError(
        f"Trajectory {trajectory_id!r}: the recorded advantage {advantage!r} is"
        " not a number."
    )
  return float(advantage)


def _groups(rollouts: pd.DataFrame) -> pd.DataFrame:
  """Returns the prompt groups of `rollouts`, one row each, in first-seen order.

  A group with a RUNNING rollout is incomplete. A complete group gets the first
  regime that applies, from the rewards of its valid rollouts:

    degenerate: fewer than `MIN_VALID_TRAJECTORIES_FOR_ADVANTAGE` of them;
    contrastive: rewards that vary (sample standard deviation above 1e-6);
    zero_std_saturated: equal rewards above 0;
    zero_std_dead: equal rewards of 0 or less.

  Args:
    rollouts: The run's Tunix rows that have a `prompt_id`: the core columns,
      then the Tunix columns.

  Returns:
    One row per `prompt_id` (the index): `rollouts`, `valid` and `masked`, the
    numbers of rollouts, of valid ones and of masked-out ones; `valid_mean` and
    `valid_std`, the mean and sample standard deviation of the valid rollouts'
    rewards; `steps_min`, `steps_mean` and `steps_max`, over the agent steps of
    every rollout; and `regime`, which is "incomplete" for an incomplete group.
  """
  valid = rollouts["valid"].astype(bool)
  running = rollouts["status"].eq(_RUNNING_STATUS).fillna(False).astype(bool)
  groups = (
      pd.DataFrame({
          "prompt_id": rollouts["prompt_id"],
          "running": running,
          "valid": valid,
          "masked": rollouts["masked_out"].fillna(False).astype(bool),
          # Only the rewards of valid rollouts count.
          "reward": rollouts["total_reward"].where(valid),
          "steps": rollouts["steps_agent"],
      })
      .groupby("prompt_id", sort=False)
      .agg(
          running=("running", "any"),
          rollouts=("valid", "size"),
          valid=("valid", "sum"),
          masked=("masked", "sum"),
          valid_mean=("reward", "mean"),
          valid_std=("reward", "std"),
          steps_min=("steps", "min"),
          steps_mean=("steps", "mean"),
          steps_max=("steps", "max"),
      )
  )
  groups["regime"] = np.select(
      [
          groups["running"].to_numpy(dtype=bool),
          (groups["valid"] < _MIN_VALID).to_numpy(dtype=bool),
          (groups["valid_std"] > _ZERO_STD_TOLERANCE).to_numpy(dtype=bool),
          (groups["valid_mean"] > 0).to_numpy(dtype=bool),
      ],
      ["incomplete", "degenerate", "contrastive", "zero_std_saturated"],
      default="zero_std_dead",
  )
  return groups


def _prompt_groups(
    groups: pd.DataFrame, num_ungrouped: int
) -> dict[str, schema_diagnostics.JsonValue]:
  """Counts the run's prompt groups by regime.

  Args:
    groups: The run's prompt groups, from `_groups`.
    num_ungrouped: The number of the run's Tunix rollouts without a `prompt_id`.

  Returns:
    `num_groups`; `num_incomplete`, the number of incomplete groups;
    `num_ungrouped`; and `regimes`, the number of complete groups in each
    regime, or None if every complete group would be degenerate for lack of
    rollouts, as with one rollout per prompt (G = 1) in PPO or evaluation.
  """
  regimes = groups["regime"]
  complete = groups[regimes != "incomplete"]
  has_regimes = complete["rollouts"].ge(_MIN_VALID).any()
  regime_counts: dict[str, schema_diagnostics.JsonValue] = {
      regime: int((regimes == regime).sum()) for regime in _REGIME_LABELS
  }
  return {
      "num_groups": len(groups),
      "num_incomplete": int((regimes == "incomplete").sum()),
      "num_ungrouped": num_ungrouped,
      "regimes": regime_counts if has_regimes else None,
  }


def _sample_groups(
    groups: pd.DataFrame, rollouts: pd.DataFrame
) -> dict[str, schema_diagnostics.JsonValue]:
  """Returns up to 5 contrastive groups and 5 dead or degenerate ones.

  Contrastive groups come by decreasing `valid_std`, dead and degenerate ones
  by decreasing number of invalid rollouts, then of masked-out ones, and ties
  by `prompt_id`. Groups too small to be anything but degenerate (G = 1) are
  left out.

  Args:
    groups: The run's prompt groups, from `_groups`.
    rollouts: The run's Tunix rows that have a `prompt_id`.

  Returns:
    `contrastive` and `dead_or_degenerate`, each a list of groups with their
    `prompt_id`, `valid`, `masked`, `valid_mean`, `valid_std` (None without
    enough valid rollouts), `agent_steps` (`min`, `mean` and `max`), and
    `statuses`, the number of rollouts per status, most frequent first.
  """
  table = groups.reset_index()
  # Rollouts can be invalid without being masked out, e.g. FAILED ones.
  table["invalid"] = table["rollouts"] - table["valid"]
  contrastive = table[table["regime"] == "contrastive"].sort_values(
      ["valid_std", "prompt_id"], ascending=[False, True]
  )
  dead_or_degenerate = table[
      table["regime"].isin(["zero_std_dead", "degenerate"])
      & table["rollouts"].ge(_MIN_VALID)
  ].sort_values(
      ["invalid", "masked", "prompt_id"], ascending=[False, False, True]
  )
  return {
      "contrastive": _sample_rows(
          contrastive.head(_NUM_SAMPLE_GROUPS), rollouts
      ),
      "dead_or_degenerate": _sample_rows(
          dead_or_degenerate.head(_NUM_SAMPLE_GROUPS), rollouts
      ),
  }


def _sample_rows(
    groups: pd.DataFrame, rollouts: pd.DataFrame
) -> list[schema_diagnostics.JsonValue]:
  """Returns the run summary rows of a few groups; see `_sample_groups`."""
  rows: list[schema_diagnostics.JsonValue] = []
  for group in groups.to_dict(orient="records"):
    statuses = (
        rollouts.loc[rollouts["prompt_id"] == group["prompt_id"], "status"]
        .value_counts()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    # Without enough valid rollouts, the mean or standard deviation is NaN.
    mean, std = group["valid_mean"], group["valid_std"]
    rows.append({
        "prompt_id": str(group["prompt_id"]),
        "valid": int(group["valid"]),
        "masked": int(group["masked"]),
        "valid_mean": None if math.isnan(mean) else float(mean),
        "valid_std": None if math.isnan(std) else float(std),
        "agent_steps": {
            "min": int(group["steps_min"]),
            "mean": float(group["steps_mean"]),
            "max": int(group["steps_max"]),
        },
        "statuses": {str(s): int(n) for s, n in statuses.items()},
    })
  return rows


def _logprobs(
    tunix: pd.DataFrame,
) -> dict[str, schema_diagnostics.JsonValue] | None:
  """Returns the run's logprob health, or None if no rollout reports logprobs.

  Args:
    tunix: The run's Tunix rows: the core columns, then the Tunix columns.

  Returns:
    `mean`, the mean of every finite logprob at mask 1, and `min`, the smallest
    (None if there is none); `num_non_finite`, the number of NaN or infinite
    ones; `num_zero_mask`, the number of rollouts with agent steps whose masks
    are all 0; and `num_misaligned`, the number of rollouts with a misaligned
    step.
  """
  reported = tunix[tunix["logp_tokens"].notna()]
  if reported.empty:
    return None
  weights = reported["logp_tokens"]
  num_tokens = int(weights.sum())
  # A rollout without a finite logprob has a null mean, and a weight of 0.
  weighted_sum = float((reported["logp_mean"].fillna(0) * weights).sum())
  # A rollout without agent steps has no trainable token either, but no mask.
  zero_mask = tunix["trainable_tokens"].eq(0) & tunix["steps_agent"].gt(0)
  return {
      "mean": weighted_sum / num_tokens if num_tokens else None,
      "min": float(reported["logp_min"].min()) if num_tokens else None,
      "num_non_finite": int(reported["nonfinite_logp"].sum()),
      "num_zero_mask": int(zero_mask.sum()),
      "num_misaligned": int(reported["misaligned_logp_steps"].gt(0).sum()),
  }


def _format_logprobs(logprobs: schema_diagnostics.JsonValue) -> list[str]:
  """Returns the `Rollout Logprobs` line, if the run reports logprobs.

  Args:
    logprobs: The `logprobs` of the run summary, None without logprobs.
  """
  if logprobs is None:
    return []
  health = _as_dict(logprobs)
  mean = formatting.format_optional(health["mean"], formatting.FLOAT_SPEC)
  minimum = formatting.format_optional(health["min"], formatting.FLOAT_SPEC)
  return [
      f"Rollout Logprobs (mask=1): mean {mean}, min {minimum}"
      f"  |  Anomalies: {health['num_non_finite']} non_finite,"
      f" {health['num_zero_mask']} zero_mask,"
      f" {health['num_misaligned']} misaligned"
  ]


def _format_logp_finite(
    values: Mapping[str, schema_diagnostics.JsonScalar],
) -> str:
  """Returns the `logp_finite` value of a rollout's header in `show`.

  Args:
    values: The rollout's `extract()` values.

  Returns:
    The number of finite logprobs at mask 1 out of all of them, e.g. `47/48`,
    then the number of misaligned steps, whose logprobs are not counted, if
    any; `-` if no agent step reports logprobs.
  """
  if values["logp_tokens"] is None:
    return formatting.MISSING
  num_finite = _as_int(values["logp_tokens"])
  num_logprobs = num_finite + _as_int(values["nonfinite_logp"])
  num_misaligned = _as_int(values["misaligned_logp_steps"])
  if not num_misaligned:
    return f"{num_finite}/{num_logprobs}"
  steps = "step" if num_misaligned == 1 else "steps"
  return f"{num_finite}/{num_logprobs} ({num_misaligned} misaligned {steps})"


def _format_prompt_groups(
    groups: Mapping[str, schema_diagnostics.JsonValue],
) -> list[str]:
  """Returns the `Prompt Groups:` line, then one line per regime.

  The regime lines give each regime's share of the complete groups, and are
  left out when the run has no regimes (see `_prompt_groups`).

  Args:
    groups: The `prompt_groups` of the run summary.
  """
  num_groups = _as_int(groups["num_groups"])
  num_incomplete = _as_int(groups["num_incomplete"])
  lines = [
      f"Prompt Groups: {num_groups} ({num_incomplete} incomplete,"
      f" {groups['num_ungrouped']} ungrouped trajectories)"
  ]
  if groups["regimes"] is None:
    return lines
  num_complete = num_groups - num_incomplete
  regimes = _as_dict(groups["regimes"])
  label_width = max(map(len, _REGIME_LABELS.values())) + 1
  count_width = len(str(num_complete))
  for regime, label in _REGIME_LABELS.items():
    count = _as_int(regimes[regime])
    lines.append(
        f"  {label + ':':<{label_width}} {count:>{count_width}}"
        f" ({100 * count / num_complete:4.1f}%)"
    )
  return lines


def _format_sample_groups(
    samples: Mapping[str, schema_diagnostics.JsonValue],
) -> list[str]:
  """Returns a titled table for each non-empty list of sample groups.

  Args:
    samples: The `sample_groups` of the run summary.
  """
  lines = []
  for key, title in _SAMPLE_TITLES.items():
    rows = []
    for row in _as_list(samples[key]):
      group = _as_dict(row)
      steps = _as_dict(group["agent_steps"])
      statuses = _as_dict(group["statuses"])
      rows.append([
          str(group["prompt_id"]),
          str(group["valid"]),
          str(group["masked"]),
          formatting.format_optional(group["valid_mean"], ".3f"),
          formatting.format_optional(group["valid_std"], ".3f"),
          (
              f"{steps['min']} /"
              f" {formatting.format_optional(steps['mean'], '.1f')} /"
              f" {steps['max']}"
          ),
          formatting.format_counts(
              {s: _as_int(n) for s, n in statuses.items()}
          ),
      ])
    if rows:
      lines.extend([title, *_format_table(_SAMPLE_HEADERS, rows)])
  return lines


def _format_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]]
) -> list[str]:
  """Returns `headers`, then `rows`, in left-aligned columns indented by 2."""
  widths = [max(map(len, column)) for column in zip(headers, *rows)]
  return [
      "  "
      + "  ".join(
          cell.ljust(width) for cell, width in zip(row, widths)
      ).rstrip()
      for row in (headers, *rows)
  ]


def _as_dict(
    value: schema_diagnostics.JsonValue,
) -> Mapping[str, schema_diagnostics.JsonValue]:
  """Returns `value`, a mapping of the run summary, or raises TypeError."""
  if not isinstance(value, dict):
    raise TypeError(f"Expected a dict in the run summary, got {value!r}.")
  return value


def _as_list(
    value: schema_diagnostics.JsonValue,
) -> list[schema_diagnostics.JsonValue]:
  """Returns `value`, a list of the run summary, or raises TypeError."""
  if not isinstance(value, list):
    raise TypeError(f"Expected a list in the run summary, got {value!r}.")
  return value


def _as_int(value: schema_diagnostics.JsonValue) -> int:
  """Returns `value`, a count, or raises TypeError."""
  if not isinstance(value, int):
    raise TypeError(f"Expected an int count, got {value!r}.")
  return value
