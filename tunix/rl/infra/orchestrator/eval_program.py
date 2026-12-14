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


"""Standalone evaluation (`run_mode: eval`): one pass, without training.

`EvalProgram` runs on a cluster without a trainer. It evaluates the weights the
rollout workers serve, and logs the result at the step those weights belong to.
The pass itself is `evaluate`: it runs every prompt `attempts_per_prompt` times
through the engine and scores each prompt's attempts as training does
(`rl_program.score_group`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
import dataclasses
import math

from absl import logging
import numpy as np
from tunix.rl import rl_program
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry
from tunix.rl.algo import reward_manager as reward_manager_lib
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import dataset_utils
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.sft import metrics_logger as metrics_logger_lib
from tunix.utils import trajectory_logger

# Statuses of an attempt that ended on a system error rather than on the
# model's own outcome: the episode raised, the environment hung, or the episode
# was cancelled.
_FAILED_STATUSES: frozenset[datatypes.TrajectoryStatus] = frozenset({
    datatypes.TrajectoryStatus.FAILED,
    datatypes.TrajectoryStatus.ENV_TIMEOUT,
    datatypes.TrajectoryStatus.CANCELLED,
})

# Trajectory entries left out of the logged attempt records: per-token arrays
# that only training reads.
_UNLOGGED_TRAJECTORY_KEYS = (
    "routed_experts",
    "old_topk_token_ids",
    "old_topk_logprobs",
)
# Request plumbing left out of the logged attempt records.
_UNLOGGED_METADATA_KEYS = ("routed_experts", "env_config")

LogAttemptFn = Callable[[Mapping[str, object]], None]


def _check_positive_int(name: str, value: object) -> None:
  if isinstance(value, bool) or not isinstance(value, int) or value < 1:
    raise ValueError(f"{name} must be an int >= 1, got {value!r}.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvalConfig:
  """Settings of an evaluation pass.

  Attributes:
    attempts_per_prompt: Rollouts per prompt.
    max_in_flight_attempts: Most attempts dispatched and not yet returned. One
      prompt is always dispatched, even when its attempts exceed this.
    max_response_length: Response token budget of each attempt.
  """

  attempts_per_prompt: int
  max_in_flight_attempts: int
  max_response_length: int

  def __post_init__(self) -> None:
    _check_positive_int("attempts_per_prompt", self.attempts_per_prompt)
    _check_positive_int("max_in_flight_attempts", self.max_in_flight_attempts)
    _check_positive_int("max_response_length", self.max_response_length)


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvalResult:
  """Outcome of one evaluation pass.

  Attributes:
    num_prompts: Prompts evaluated.
    attempts_per_prompt: Rollouts per prompt.
    reward_mean: Mean reward over all attempts; an attempt that was not scored
      counts as 0. Pass@1 when the rewards are 0 or 1.
    best_of_k_reward_mean: Mean over the prompts of each prompt's best attempt.
      Pass@k, for k = `attempts_per_prompt`, when the rewards are 0 or 1.
    failed_attempts: Attempts that ended on a system error (the episode raised,
      the environment hung, or the episode was cancelled). They count as 0 in
      the two means, which is a floor only for rewards >= 0: with negative
      rewards they raise both means. `EvalProgram` fails such a run by
      default (`fail_on_failed_attempts`).
    metrics: The scalars to log, by `<prefix>/<name>`: the fields above, and
      the reward manager's own metrics reduced over the pass as a training step
      reduces them (over the scored attempts only).
  """

  num_prompts: int
  attempts_per_prompt: int
  reward_mean: float
  best_of_k_reward_mean: float
  failed_attempts: int
  metrics: Mapping[str, float]


def _status(item: datatypes.TrajectoryItem) -> datatypes.TrajectoryStatus:
  """Returns the status of a Token-mode trajectory item.

  The status is how an attempt reports a system error (`_FAILED_STATUSES`). It
  arrives in two forms: a rollout worker sends its name, while the engine
  stores the enum itself in the trajectory it builds for a worker error
  (`distributed_rl_engine`). Training's trajectory logging reads both forms
  too.

  Args:
    item: A completed rollout.
  """
  status = item.traj["status"]
  if isinstance(status, datatypes.TrajectoryStatus):
    return status
  return datatypes.TrajectoryStatus[status]


def _attempt_record(
    item: datatypes.TrajectoryItem, reward: float
) -> dict[str, object]:
  """Returns the logged record of one attempt."""
  trajectory = {
      key: value
      for key, value in item.traj.items()
      if key not in _UNLOGGED_TRAJECTORY_KEYS
  }
  trajectory["status"] = _status(item).name
  return {
      "prompt_id": item.prompt_id,
      "group_index": item.group_index,
      "status": _status(item).name,
      "reward": reward,
      "metadata": {
          key: value
          for key, value in item.metadata.items()
          if key not in _UNLOGGED_METADATA_KEYS
      },
      "trajectory": trajectory,
  }


def _take_completed_group(
    pending: dict[str, dict[int, datatypes.TrajectoryItem]],
    item: datatypes.TrajectoryItem,
    attempts_per_prompt: int,
) -> list[datatypes.TrajectoryItem] | None:
  """Files `item` under its prompt; returns the prompt's group once complete.

  Args:
    pending: Attempts received so far, by prompt id and then group index, of
      every prompt that still misses attempts. Updated in place.
    item: A completed rollout.
    attempts_per_prompt: Size of a complete group.

  Returns:
    The prompt's attempts in group-index order when `item` was the last one
    missing, else None.

  Raises:
    RuntimeError: If `item` belongs to no pending prompt, or repeats or
      exceeds a group index.
  """
  prompt_id = item.prompt_id
  if prompt_id not in pending:
    raise RuntimeError(
        f"Received a rollout of prompt {prompt_id!r}, which this evaluation"
        " did not dispatch or has already scored."
    )
  group = pending[prompt_id]
  if (
      item.group_index in group
      or not 0 <= item.group_index < attempts_per_prompt
  ):
    raise RuntimeError(
        f"Received an unexpected attempt {item.group_index} of prompt"
        f" {prompt_id!r}; expected each of 0..{attempts_per_prompt - 1} once."
    )
  group[item.group_index] = item
  if len(group) < attempts_per_prompt:
    return None
  del pending[prompt_id]
  return [group[index] for index in range(attempts_per_prompt)]


def _reduced_reward_metrics(
    reward_log_metrics: Iterable[rl_program.RewardLogMetrics],
) -> dict[str, float]:
  """Reduces the reward manager's per-group metrics over the pass."""
  accumulated: dict[
      str, tuple[rl_program.RewardLogMetricAggFn, list[np.ndarray]]
  ] = {}
  for group_metrics in reward_log_metrics:
    for name, (value, agg_fn) in group_metrics.items():
      if name not in accumulated:
        accumulated[name] = (agg_fn, [])
      accumulated[name][1].append(np.atleast_1d(value))
  return {
      name: float(agg_fn(np.concatenate(values)))
      for name, (agg_fn, values) in accumulated.items()
  }


async def evaluate(
    engine: rl_engine_interface.AbstractRLEngine,
    *,
    prompt_items: Iterable[Mapping[str, object]],
    config: EvalConfig,
    reward_manager: reward_manager_lib.AbstractRewardManager,
    log_attempt: LogAttemptFn | None = None,
    on_prompt_finished: Callable[[int], None] | None = None,
) -> EvalResult:
  """Runs one evaluation pass and returns its result.

  Every prompt is dispatched `config.attempts_per_prompt` times, at most
  `config.max_in_flight_attempts` attempts at a time, and scored once all its
  attempts are back. An attempt that is not valid (`TrajectoryItem.is_valid`:
  it failed, timed out, was cancelled, or has no trainable tokens) is not
  scored and counts as 0. An attempt that ended on a system error is also
  logged as a warning.

  Args:
    engine: Engine whose rollout workers serve the policy to evaluate. Nothing
      else may poll its rollouts during the pass.
    prompt_items: The prompts, a finite iterable of prompt items without a
      `prompt_id` (see `DistributedRLEngine.dispatch_rollouts`).
    config: Settings of the pass.
    reward_manager: Scores the attempts (see `rl_program.score_group`).
    log_attempt: Receives one record per attempt once its prompt is scored, or
      None.
    on_prompt_finished: Optional callback invoked with a prompt's 0-based
      `prompt_idx` once all its attempts complete and are scored.

  Returns:
    The result of the pass.

  Raises:
    ValueError: If `prompt_items` is empty, a prompt item already has a
      `prompt_id`, or a reward is not finite.
    RuntimeError: If the engine returns a rollout the pass does not expect.
  """
  attempts = config.attempts_per_prompt
  # Attempts received so far of the prompts that still miss some.
  pending: dict[str, dict[int, datatypes.TrajectoryItem]] = {}
  pending_indices: dict[Hashable, int] = {}
  prompt_rewards: list[list[float]] = []
  reward_log_metrics: list[rl_program.RewardLogMetrics] = []
  failed_attempts = 0
  in_flight = 0
  exhausted = False
  prompts = dataset_utils.iter_dataset_async(
      prompt_items,
      prefetch_size=max(1, config.max_in_flight_attempts // attempts),
  )
  while True:
    wave: list[dict[str, object]] = []
    while not exhausted and (
        in_flight + (len(wave) + 1) * attempts
        <= config.max_in_flight_attempts
        or (in_flight == 0 and not wave)
    ):
      try:
        prompt_idx, prompt_item = await anext(prompts)
      except StopAsyncIteration:
        exhausted = True
        break
      if "prompt_id" in prompt_item:
        raise ValueError(
            f"Prompt item {prompt_idx} already has a prompt_id"
            f" ({prompt_item['prompt_id']!r}); evaluate() assigns them."
        )
      prompt_id = f"eval_{prompt_idx}"
      wave.append({**prompt_item, "prompt_id": prompt_id})
      pending[prompt_id] = {}
      pending_indices[prompt_id] = prompt_idx
    if wave:
      await engine.dispatch_rollouts(
          wave,
          num_generations=attempts,
          max_response_length=config.max_response_length,
      )
      in_flight += len(wave) * attempts
    if in_flight == 0:
      break
    for item in await engine.poll_rollouts():
      in_flight -= 1
      group = _take_completed_group(pending, item, attempts)
      if group is None:
        continue
      finished_idx = pending_indices.pop(item.prompt_id)
      rewards, log_metrics = await asyncio.to_thread(
          rl_program.score_group,
          group,
          reward_manager=reward_manager,
          mode=metrics_logger_lib.Mode.EVAL,
      )
      for attempt, reward in zip(group, rewards, strict=True):
        if not math.isfinite(reward):
          raise ValueError(
              f"Attempt {attempt.group_index} of prompt"
              f" {attempt.prompt_id!r} has a non-finite reward ({reward})."
          )
        if _status(attempt) in _FAILED_STATUSES:
          failed_attempts += 1
          logging.warning(
              "[eval] Attempt %d of prompt %s failed (status=%s, error=%s);"
              " it counts as reward 0.",
              attempt.group_index,
              attempt.prompt_id,
              _status(attempt).name,
              attempt.metadata["error"]
              if "error" in attempt.metadata
              else "none reported",
          )
        if log_attempt is not None:
          log_attempt(_attempt_record(attempt, reward))
      prompt_rewards.append(rewards)
      if log_metrics:
        reward_log_metrics.append(log_metrics)
      if on_prompt_finished is not None:
        on_prompt_finished(finished_idx)

  if not prompt_rewards:
    raise ValueError("The evaluation dataset has no prompts.")
  rewards_by_prompt = np.asarray(prompt_rewards, dtype=np.float64)
  num_prompts = len(prompt_rewards)
  reward_mean = float(rewards_by_prompt.mean())
  best_of_k_reward_mean = float(rewards_by_prompt.max(axis=1).mean())
  if failed_attempts:
    logging.warning(
        "[eval] %d of %d attempts failed and count as reward 0.",
        failed_attempts,
        num_prompts * attempts,
    )
  return EvalResult(
      num_prompts=num_prompts,
      attempts_per_prompt=attempts,
      reward_mean=reward_mean,
      best_of_k_reward_mean=best_of_k_reward_mean,
      failed_attempts=failed_attempts,
      metrics={
          **_reduced_reward_metrics(reward_log_metrics),
          # Over every attempt, with the unscored ones as 0 (unlike the
          # reward manager's `rewards/mean`).
          "rewards/attempt_mean": reward_mean,
          "rewards/best_of_k_mean": best_of_k_reward_mean,
          "rollout/num_prompts": float(num_prompts),
          "rollout/num_attempts": float(num_prompts * attempts),
          "rollout/failed_attempts": float(failed_attempts),
      },
  )


class FailedAttemptsError(RuntimeError):
  """An evaluation finished with attempts that ended on a system error."""


class EvalProgram(rl_program.RLProgram):
  """Evaluates the weights the rollout workers serve; needs no trainer."""

  def __init__(
      self,
      *,
      prompt_items: Iterable[Mapping[str, object]],
      config: EvalConfig,
      algo_config: algorithm_config.AlgorithmConfig,
      reward_fns: Sequence[reward_manager_lib.RewardFn],
      step: int,
      fail_on_failed_attempts: bool,
      metrics_logging_options: metrics_logger_lib.MetricsLoggerOptions | None,
      trajectory_log_dir: str,
      on_prompt_finished: Callable[[int], None] | None = None,
  ):
    """Initializes the program.

    Args:
      prompt_items: The evaluation prompts, a finite iterable (see `evaluate`).
      config: Settings of the evaluation pass.
      algo_config: Selects the reward manager (`reward_mode`).
      reward_fns: Orchestrator-side reward functions.
      step: The step to log the result at: the training step of the weights the
        rollout workers serve, or 0 for the weights of an untrained model.
      fail_on_failed_attempts: Whether `run` raises `FailedAttemptsError` when
        an attempt ended on a system error. Failed attempts are logged as
        warnings either way.
      metrics_logging_options: Metrics logging; None logs no metrics.
      trajectory_log_dir: Directory for the per-attempt records; empty logs
        none.
      on_prompt_finished: Optional callback invoked with a prompt's 0-based
        `prompt_idx` once all its attempts complete and are scored.
    """
    super().__init__()
    self.prompt_items = prompt_items
    self.config = config
    self._step = step
    self.fail_on_failed_attempts = fail_on_failed_attempts
    self.on_prompt_finished = on_prompt_finished
    self.reward_manager: reward_manager_lib.AbstractRewardManager = (
        function_registry.get_reward_manager(algo_config.reward_mode)(
            reward_fns=reward_fns,
            algo_config=algo_config,
        )
    )
    self.metrics_logger = metrics_logger_lib.MetricsLogger(
        metrics_logging_options
    )
    self.trajectory_logger = (
        trajectory_logger.AsyncTrajectoryLogger(trajectory_log_dir)
        if trajectory_log_dir
        else None
    )
    self.result: EvalResult | None = None

  def run(
      self,
      engine: rl_engine_interface.AbstractRLEngine,
      **kwargs: object,
  ) -> None:
    """Runs the evaluation pass and logs its result.

    Args:
      engine: Engine whose rollout workers run the evaluation.
      **kwargs: Must be empty; this program takes no run options.

    Raises:
      TypeError: If `kwargs` is not empty.
      FailedAttemptsError: If `fail_on_failed_attempts` is set and an attempt
        ended on a system error. Raised after the result has been logged.
    """
    if kwargs:
      raise TypeError(
          f"EvalProgram.run takes no options, got {sorted(kwargs)}."
      )
    self.engine = engine
    result = asyncio.run(
        evaluate(
            engine,
            prompt_items=self.prompt_items,
            config=self.config,
            reward_manager=self.reward_manager,
            log_attempt=(
                None
                if self.trajectory_logger is None
                else self.trajectory_logger.log_item_async
            ),
            on_prompt_finished=self.on_prompt_finished,
        )
    )
    self.result = result
    for name, value in result.metrics.items():
      # The training layout: `<prefix>/eval/<name>`.
      prefix, separator, metric_name = name.partition("/")
      if not separator:
        raise ValueError(f"Metric {name!r} is not named <prefix>/<name>.")
      self.metrics_logger.log(
          prefix, metric_name, value, metrics_logger_lib.Mode.EVAL, self.step
      )
    logging.info(
        "[eval] step=%d: reward_mean=%.4f best_of_%d_reward_mean=%.4f"
        " prompts=%d failed_attempts=%d",
        self.step,
        result.reward_mean,
        result.attempts_per_prompt,
        result.best_of_k_reward_mean,
        result.num_prompts,
        result.failed_attempts,
    )
    if result.failed_attempts and self.fail_on_failed_attempts:
      raise FailedAttemptsError(
          f"{result.failed_attempts} evaluation attempt(s) ended on a system"
          " error and were counted as reward 0; see the warnings above. The"
          " result was logged."
      )

  def close(self) -> None:
    """Flushes and closes the loggers and the reward manager."""
    try:
      if self.trajectory_logger is not None:
        self.trajectory_logger.stop()
      self.metrics_logger.close()
    finally:
      self.reward_manager.close()
