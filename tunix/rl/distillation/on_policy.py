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

"""Sampled-token on-policy distillation (OPD), applied before batch assembly.

Teacher guidance adds a reverse-KL signal to the task advantage of each sampled
token, and the existing padding/packing and policy loss train on the result.
Scoring inputs are host arrays from the behavior policy, so neither the teacher
nor the old student participates in autodiff.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Final

from absl import logging
import numpy as np
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.distillation import teacher

# Metric name -> (per-group value, reduction over the step's groups).
_Metrics = dict[
    str, tuple[np.ndarray | float, Callable[[np.ndarray], float | np.number]]
]

# Key of a dataset record's `metadata` that names the teacher of its prompt
# group; a record without it is scored by `DEFAULT_TEACHER_NAME`.
TEACHER_METADATA_KEY: Final[str] = "opd_teacher"
DEFAULT_TEACHER_NAME: Final[str] = "default"


@dataclasses.dataclass(frozen=True, kw_only=True)
class OnPolicyDistillationConfig:
  """Weights for teacher guidance and the base task advantage.

  `task_reward_coefficient` scales the computed advantage, after group reward
  normalization; scaling rewards before GRPO normalization would cancel a
  positive coefficient. Zero selects pure distillation. `coefficient` is
  independent of the existing reference-policy KL coefficient.
  """

  coefficient: float = 1.0
  task_reward_coefficient: float = 0.0

  def __post_init__(self) -> None:
    for name, value in (
        ("coefficient", self.coefficient),
        ("task_reward_coefficient", self.task_reward_coefficient),
    ):
      if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"OPD {name} must be a number, got {value!r}.")
      if not math.isfinite(value) or value < 0:
        raise ValueError(f"OPD {name} must be finite and non-negative.")


def _sampled_token_terms(
    payload: datatypes.RLTrainerPayload,
    teacher_log_probs: np.ndarray | None,
    active: np.ndarray,
) -> np.ndarray:
  """Returns `[student - teacher, teacher, student]` logps of active tokens."""
  if payload.old_per_token_logps is None or teacher_log_probs is None:
    raise ValueError("OPD requires sampled student and teacher logprobs.")
  student = np.asarray(payload.old_per_token_logps, dtype=np.float32)
  scores = np.asarray(teacher_log_probs, dtype=np.float32)
  if student.shape != active.shape or scores.shape != active.shape:
    raise ValueError(
        "OPD student and teacher logprobs must match completion shape."
    )
  student, scores = student[active], scores[active]
  return np.stack([student - scores, scores, student])


def apply_opd_to_payloads(
    payloads: Sequence[datatypes.RLTrainerPayload],
    teacher_log_probs: Sequence[np.ndarray] | None,
    config: OnPolicyDistillationConfig,
) -> tuple[list[datatypes.RLTrainerPayload], np.ndarray]:
  """Combines fixed teacher/behavior scores with unbatched token advantages.

  Every loss-bearing response token gets the advantage
  `task_reward_coefficient * advantage - coefficient * (old_student_logp -
  teacher_logp)`. Tool observations and masked or failed trajectories get zero,
  and their scores are never read. The sampled-token reverse-KL signal may be
  negative; it is not a full-vocabulary KL. No input is mutated.

  Args:
    payloads: One unpadded, one-dimensional payload per trajectory.
    teacher_log_probs: Completion-aligned teacher scores per payload. May be
      None when the coefficient is zero or all tokens are masked.
    config: Teacher and base-advantage weights.

  Returns:
    The updated payloads and the mask-weighted `[reverse_kl, teacher_logprob,
    student_logprob, token_count]` sums over the teacher-scored tokens.
  """
  scores_per_payload: Sequence[np.ndarray | None] = (
      [None] * len(payloads) if teacher_log_probs is None else teacher_log_probs
  )
  if len(scores_per_payload) != len(payloads):
    raise ValueError("OPD teacher result count must match payload count.")
  result = []
  sums = np.zeros(4, dtype=np.float64)
  for payload, scores in zip(payloads, scores_per_payload):
    active = np.asarray(payload.completion_mask) > 0
    advantages = np.zeros(active.shape, dtype=np.float32)
    if config.task_reward_coefficient:
      task_advantages = np.asarray(payload.advantages, dtype=np.float32)
      if task_advantages.shape != active.shape:
        raise ValueError("OPD task advantages must match completion shape.")
      advantages[active] = (
          config.task_reward_coefficient * task_advantages[active]
      )
    if config.coefficient and np.any(active):
      terms = _sampled_token_terms(payload, scores, active)
      advantages[active] -= config.coefficient * terms[0]
      weights = np.asarray(payload.completion_mask, dtype=np.float64)[active]
      sums[:3] += terms @ weights
      sums[3] += np.sum(weights)
    if not np.all(np.isfinite(advantages)):
      raise ValueError(
          "OPD advantages are not finite: check the task advantages and the"
          " student and teacher logprobs of the loss-bearing tokens."
      )
    result.append(dataclasses.replace(payload, advantages=advantages))
  return result, sums


def token_mean(values: np.ndarray) -> float:
  """Reduces group-level (sum, count) pairs without bias toward short groups."""
  total, count = np.sum(values, axis=0)
  return float(total / max(count, 1.0))


def resolve_teacher_scorer(
    group: Sequence[datatypes.TrajectoryItem],
    scorers: Mapping[str, teacher.TeacherScorer],
) -> teacher.TeacherScorer | None:
  """Returns the scorer of the teacher that a prompt group names.

  Args:
    group: The rollouts of one prompt group.
    scorers: Teacher scorers by name; `"default"` scores a group that names no
      teacher.

  Returns:
    The group's scorer, or None when the group has no valid rollout to score.

  Raises:
    ValueError: If `metadata["opd_teacher"]` is not a non-empty string, the
      valid rollouts disagree on it, or the teacher is not in `scorers`.
  """
  names: set[str | None] = set()
  for item in group:
    if not item.is_valid:
      continue
    if TEACHER_METADATA_KEY not in item.metadata:
      names.add(None)
      continue
    value = item.metadata[TEACHER_METADATA_KEY]
    if not isinstance(value, str) or not value:
      raise ValueError(
          f"Prompt {item.prompt_id!r}: metadata[{TEACHER_METADATA_KEY!r}]"
          f" must be a non-empty string, got {value!r}."
      )
    names.add(value)
  if len(names) > 1:
    got = ", ".join(sorted(repr(n) for n in names))
    raise ValueError(
        f"Prompt {group[0].prompt_id!r}: rollouts disagree on"
        f" metadata[{TEACHER_METADATA_KEY!r}]: {got}."
    )
  if not names:
    return None
  tagged = names.pop()
  name = DEFAULT_TEACHER_NAME if tagged is None else tagged
  if name not in scorers:
    reason = (
        "names no teacher and 'default' is not configured"
        if tagged is None
        else f"names teacher {name!r}, which is not configured"
    )
    raise ValueError(
        f"Prompt {group[0].prompt_id!r} {reason}; configured:"
        f" {sorted(scorers)}."
    )
  return scorers[name]


def unmet_opd_requirements(
    opd_config: OnPolicyDistillationConfig,
    *,
    policy_loss_fn: str | algorithm_config.PolicyLossFn = "grpo",
    loss_algo: str = "grpo",
    score_centering: bool = False,
    rollout_temperature: object,
    use_rollout_logps: bool,
    max_staleness: int,
    num_iterations: int,
    batch_size: int,
    mini_batch_size: int,
    drop_zero_variance_groups: bool,
    has_teacher_scorer: bool = True,
    sync_weights: bool = True,
) -> list[str]:
  """Returns unmet OPD training invariants shared by config and program checks."""
  needs_teacher = opd_config.coefficient > 0
  valid_temperature = (
      not isinstance(rollout_temperature, bool)
      and isinstance(rollout_temperature, (int, float))
      and float(rollout_temperature) == 1.0
  )
  requirements = {
      # The OPD advantage is validated against the GRPO surrogate loss only.
      "policy_loss_fn='grpo'": policy_loss_fn == "grpo",
      # GSPO pools ratios per sequence rather than per sampled token.
      "loss_algo='grpo'": loss_algo == "grpo",
      # Score Centering assumes advantages do not depend on the token sampled
      # at position t; OPD's reverse-KL advantage does.
      "score_centering=False": not score_centering,
      # The sampled-token estimator needs the student's full distribution.
      "rollout_temperature=1.0": valid_temperature,
      "use_rollout_logps=True": bool(use_rollout_logps),
      "max_staleness=0 (off_policy_steps=0)": (
          not isinstance(max_staleness, bool) and max_staleness == 0
      ),
      # One optimizer step per rollout batch keeps every update at the
      # behavior policy, where the advantages equal the reverse-KL gradient.
      "num_iterations=1": (
          not isinstance(num_iterations, bool) and num_iterations == 1
      ),
      "mini_batch_size=batch_size": mini_batch_size == batch_size,
      "a teacher_scorer when coefficient is positive": (
          not needs_teacher or has_teacher_scorer
      ),
      "sync_weights=True for fresh student rollouts": (
          not needs_teacher or sync_weights
      ),
      # A group whose task rewards tie still carries the teacher signal.
      "drop_zero_variance_groups=False when coefficient is positive": (
          not needs_teacher or not drop_zero_variance_groups
      ),
  }
  return [name for name, met in requirements.items() if not met]


def validate_opd_program(
    opd_config: OnPolicyDistillationConfig,
    *,
    algo_config: algorithm_config.AlgorithmConfig,
    rollout_temperature: float,
    teacher_scorers: Mapping[str, teacher.TeacherScorer],
    sync_weights: bool,
    max_staleness: int,
    batch_size: int,
    mini_batch_size: int,
    loss_fn: str | algorithm_config.PolicyLossFn | None = None,
) -> None:
  """Rejects program settings outside the supported OPD contract.

  The rollout workers' `top_p`, `top_k`, and vLLM `generation_config` live in
  their `RolloutConfig`, which the program does not see; the launcher sets and
  validates those separately.

  Args:
    opd_config: The OPD objective.
    algo_config: The program's algorithm configuration.
    rollout_temperature: The temperature the rollout workers sample at.
    teacher_scorers: Teacher scorers by name (`"default"` scores prompts that
      name no teacher). A positive coefficient needs at least one.
    sync_weights: Whether the program syncs rollout weights every step.
    max_staleness: The program's maximum policy lag.
    batch_size: Prompt groups per rollout batch.
    mini_batch_size: Prompt groups per optimizer step.
    loss_fn: Optional policy loss override passed to the program; defaults to
      `algo_config.policy_loss_fn`.

  Raises:
    ValueError: If a setting is outside the OPD contract.
  """
  if not isinstance(algo_config, algorithm_config.GRPOConfig):
    raise ValueError("OPD currently supports GRPOConfig only.")
  effective_loss_fn = algo_config.policy_loss_fn if loss_fn is None else loss_fn
  unmet = unmet_opd_requirements(
      opd_config,
      policy_loss_fn=effective_loss_fn,
      loss_algo=algo_config.loss_algo,
      score_centering=algo_config.score_centering,
      rollout_temperature=rollout_temperature,
      use_rollout_logps=algo_config.use_rollout_logps,
      max_staleness=max_staleness,
      num_iterations=algo_config.num_iterations,
      batch_size=batch_size,
      mini_batch_size=mini_batch_size,
      drop_zero_variance_groups=algo_config.drop_zero_variance_groups,
      has_teacher_scorer=bool(teacher_scorers),
      sync_weights=sync_weights,
  )
  if unmet:
    raise ValueError(f"OPD requires {'; '.join(unmet)}.")


def _mask_overlong(
    payloads: Sequence[datatypes.RLTrainerPayload],
    *,
    max_prompt_length: int | None,
    max_response_length: int | None,
) -> tuple[list[datatypes.RLTrainerPayload], int]:
  """Zeroes the loss mask of trajectories that exceed a length budget.

  Batch assembly truncates such a trajectory after it was sampled and scored,
  so the trainer would see another context than the student and the teacher
  did. A masked trajectory keeps its batch slot, but it is neither sent to the
  teacher nor trained on.

  Args:
    payloads: One unpadded, one-dimensional payload per trajectory.
    max_prompt_length: Prompt token budget of batch assembly; None is no limit.
    max_response_length: Response token budget of batch assembly; None is no
      limit.

  Returns:
    The payloads, and the number of loss-bearing trajectories that were masked.
  """
  result = []
  skipped = 0
  for payload in payloads:
    mask = np.asarray(payload.completion_mask)
    overlong = (
        max_prompt_length is not None
        and np.size(payload.prompt_ids) > max_prompt_length
    ) or (
        max_response_length is not None
        and np.size(payload.completion_ids) > max_response_length
    )
    if overlong and np.any(mask > 0):
      payload = dataclasses.replace(
          payload, completion_mask=np.zeros_like(mask)
      )
      skipped += 1
    result.append(payload)
  return result, skipped


async def score_and_apply_opd(
    payloads: Sequence[datatypes.RLTrainerPayload],
    *,
    opd_config: OnPolicyDistillationConfig,
    teacher_scorer: teacher.TeacherScorer | None,
    max_prompt_length: int | None = None,
    max_response_length: int | None = None,
) -> tuple[list[datatypes.RLTrainerPayload], _Metrics]:
  """Scores active trajectories with the teacher and computes OPD advantages.

  A trajectory longer than `max_prompt_length` or `max_response_length` is
  skipped: its loss mask is zeroed, so it is not scored and does not train.

  Args:
    payloads: One unpadded, one-dimensional payload per trajectory.
    opd_config: Teacher and base-advantage weights.
    teacher_scorer: Async teacher scorer, required when `coefficient > 0` and at
      least one payload has active completion tokens.
    max_prompt_length: Prompt token budget of batch assembly; None is no limit.
    max_response_length: Response token budget of batch assembly; None is no
      limit.

  Returns:
    The updated payloads and per-group OPD metrics.
  """
  payloads, skipped = _mask_overlong(
      payloads,
      max_prompt_length=max_prompt_length,
      max_response_length=max_response_length,
  )
  if skipped:
    logging.warning(
        "OPD skipped %d of %d trajectories longer than max_prompt_length=%s or"
        " max_response_length=%s.",
        skipped,
        len(payloads),
        max_prompt_length,
        max_response_length,
    )
  teacher_log_probs = None
  active = [p for p in payloads if np.any(np.asarray(p.completion_mask) > 0)]
  if opd_config.coefficient > 0 and active:
    if teacher_scorer is None:
      raise ValueError(
          "OPD requires a teacher_scorer when coefficient is positive."
      )
    teacher_log_probs = await teacher_scorer(payloads)
  updated, sums = apply_opd_to_payloads(payloads, teacher_log_probs, opd_config)
  metrics: _Metrics = {
      "opd/token_count": (sums[3], np.sum),
      "opd/skipped_trajectories": (float(skipped), np.sum),
  }
  for name, total in zip(
      ("reverse_kl", "teacher_logprob", "student_logprob"), sums
  ):
    metrics[f"opd/{name}"] = (np.array([[total, sums[3]]]), token_mean)
  return updated, metrics
