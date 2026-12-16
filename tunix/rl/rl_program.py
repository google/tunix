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

"""Multi-stage reinforcement learning programs.

Provides modular program abstractions for orchestrating  RL training
pipelines.
"""

import abc
import asyncio
import collections
from collections.abc import (
    AsyncIterator,
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
import contextlib
import dataclasses
import functools
import itertools
import os
import sys
import threading
import time
from typing import Any, Literal, TYPE_CHECKING, TypeAlias, get_args

from absl import logging
import numpy as np
from tunix.rl.algo import advantages as advantages_lib
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry
from tunix.rl.algo import reward_manager as reward_manager_lib
from tunix.rl.common import datatypes
from tunix.rl.common import dispatch_window
from tunix.rl.common import lineage
from tunix.rl.common import logging_utils
from tunix.rl.common import otel_metrics
from tunix.rl.common import tagging
from tunix.rl.common import train_common as rl_common
from tunix.rl.distillation import on_policy
from tunix.rl.distillation import teacher
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import dataset_utils
from tunix.rl.infra.orchestrator import otel_events
from tunix.rl.infra.orchestrator import payload_builder
from tunix.rl.infra.orchestrator import relay_coordinator
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl.infra.orchestrator import startup_recovery
from tunix.rl.infra.orchestrator import step_telemetry
from tunix.rl.infra.queue import trajectory_queue_manager
from tunix.sft import metrics_logger as metrics_logger_lib
from tunix.trajectory import client as trajectory_store_lib
from tunix.utils import trajectory_logger

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

# `train_stage` phases accumulated into both `StepTimes` and OTel (`critique`
# streams in `critique_stage` before `StepTimes` exists; `packing` is tracked
# separately in `step_packing_time_sec`).
_StepTimesPhase: TypeAlias = Literal[
    "exposed_generation",
    "policy_training",
    "reference_logps",
    "sampler_agreement",
    "checkpoint",
    "weight_sync",
    "routed_experts_fetch",
]
_STEP_TIMES_PHASE_ATTRS: Mapping[_StepTimesPhase, str] = {
    phase: f"{phase}_time" for phase in get_args(_StepTimesPhase)
}

MetricsLogger = metrics_logger_lib.MetricsLogger

# Default consecutive all-infra-failure group drop limit when
# `algo_config.max_consecutive_filtered_groups` is `None`, so a sustained
# rollout/sandbox outage fails loudly instead of silently draining the dataset.
_DEFAULT_MAX_CONSECUTIVE_INVALID_GROUPS = 32

# Matches `eval_program._FAILED_STATUSES`: system/infra errors rather than
# model outcomes such as `TIMEOUT` or `overlong_filter=True` completions.
_INFRA_FAILURE_STATUSES: frozenset[datatypes.TrajectoryStatus] = frozenset({
    datatypes.TrajectoryStatus.FAILED,
    datatypes.TrajectoryStatus.ENV_TIMEOUT,
    datatypes.TrajectoryStatus.CANCELLED,
})


def _is_infra_failure(item: datatypes.TrajectoryItem) -> bool:
  """Returns whether `item` ended in a system/infrastructure failure."""
  if item.is_valid or not isinstance(item.traj, Mapping):
    return False
  status = item.traj.get("status")
  if isinstance(status, str):
    status = datatypes.TrajectoryStatus.__members__.get(status.upper(), status)
  return status in _INFRA_FAILURE_STATUSES


@dataclasses.dataclass(frozen=True)
class _FilteredDropSnapshot:
  """Per-step snapshot returned by `_FilteredDropAccumulator.reset_step`."""

  groups_by_reason: dict[str, int]
  trajectories: int
  trajectory_ids: list[str]
  tied_reward_sum: float
  tied_reward_count: int


@dataclasses.dataclass
class _FilteredDropAccumulator:
  """Per-step and streak counters for pre-admission filtered prompt groups.

  Tracked as scalars/IDs so dropped `TrajectoryItem`s are never retained in
  host RAM across the step.
  """

  groups_by_reason: dict[str, int] = dataclasses.field(
      default_factory=lambda: collections.defaultdict(int)
  )
  trajectories: int = 0
  tied_reward_sum: float = 0.0
  tied_reward_count: int = 0
  trajectory_ids: list[str] = dataclasses.field(default_factory=list)
  consecutive_by_reason: dict[str, int] = dataclasses.field(
      default_factory=lambda: collections.defaultdict(int)
  )

  def reset_step(self) -> _FilteredDropSnapshot:
    """Returns the step's drop snapshot and clears per-step accumulators."""
    snapshot = _FilteredDropSnapshot(
        groups_by_reason=dict(self.groups_by_reason),
        trajectories=self.trajectories,
        trajectory_ids=list(self.trajectory_ids),
        tied_reward_sum=self.tied_reward_sum,
        tied_reward_count=self.tied_reward_count,
    )
    self.groups_by_reason.clear()
    self.trajectories = 0
    self.tied_reward_sum = 0.0
    self.tied_reward_count = 0
    self.trajectory_ids.clear()
    return snapshot

  def reset_streaks(self) -> None:
    self.consecutive_by_reason.clear()


MetricsLoggerOptions = metrics_logger_lib.MetricsLoggerOptions
Mode = metrics_logger_lib.Mode
_extract_scalar = metrics_logger_lib.extract_scalar
BatchConfig = batch_assembly.BatchConfig
GroupOrder = trajectory_queue_manager.GroupOrder
TrajectoryQueueManager = trajectory_queue_manager.TrajectoryQueueManager
FifoGroupQueue = trajectory_queue_manager.FifoGroupQueue
BatchOrderedGroupQueue = trajectory_queue_manager.BatchOrderedGroupQueue

# Reward manager `log_metrics` entries: metric name -> (value, aggregation
# function), where each value is a per-call scalar or per-trajectory array.
RewardLogMetricAggFn = Callable[[np.ndarray], float | np.number]
RewardLogMetrics = Mapping[
    str, tuple[np.ndarray | float | np.number, RewardLogMetricAggFn]
]

# Maximum number of microbatch `train_step` tasks allowed in flight concurrently
# in `StandardRLProgram.train_stage`. Depth 2 double-buffers microbatch dispatch
# so the next microbatch's serialization, network transfer, and server-side
# unpickling overlap with the active microbatch's Trainer execution while
# bounding Trainer host memory to at most 2 in-flight microbatches (and
# Orchestrator host memory to at most 4 microbatches across packing,
# `pending_prep`, and `pending_trains`).
_MAX_INFLIGHT_TRAIN_STEPS = 2

# Maximum number of prompts coalesced into a single `dispatch_rollouts` RPC
# wave in `StandardRLProgram.rollout_dispatch_stage`. Caps each wave so rollout
# workers begin prefill promptly while reducing per-step dispatch round-trips
# from `O(batch_size)` to `O(ceil(batch_size / _MAX_DISPATCH_BATCH_SIZE))`. On
# threaded iterators (`iter_dataset_async`), up to
# `min(_MAX_DISPATCH_BATCH_SIZE, full_batch_size)` prefetched dataset reads
# accumulate before the wave's RPC fires.
_MAX_DISPATCH_BATCH_SIZE = 64


_DispatchedPromptItem: TypeAlias = (
    dict[str, object] | dispatch_window.HasPromptId
)
# An admitted prompt waiting for its wave: `prompt_id`, the dataset coordinates
# from `tagging.prompt_coordinates`, and the tagged item to dispatch.
_PendingPrompt: TypeAlias = tuple[
    Hashable, Mapping[str, int], _DispatchedPromptItem
]


def _normalize_prompt_item(
    prompt_idx: int,
    prompt_item: object,
    max_response_length: int | None,
) -> tuple[Hashable, _DispatchedPromptItem]:
  """Ensures `prompt_item` carries a unique `prompt_id` and response cap."""
  if isinstance(prompt_item, Mapping):
    item_dict = dict(prompt_item)
    if "prompt_id" not in item_dict:
      item_dict["prompt_id"] = f"prompt_{prompt_idx}"
    if (
        max_response_length is not None
        and "max_response_length" not in item_dict
    ):
      item_dict["max_response_length"] = max_response_length
    prompt_id = item_dict["prompt_id"]
    normalized_item: _DispatchedPromptItem = item_dict
  elif isinstance(prompt_item, dispatch_window.HasPromptId):
    prompt_id = prompt_item.prompt_id
    normalized_item = prompt_item
  else:
    prompt_id = f"prompt_{prompt_idx}"
    item_dict = {
        "prompt": prompt_item,
        "prompt_id": prompt_id,
    }
    if max_response_length is not None:
      item_dict["max_response_length"] = max_response_length
    normalized_item = item_dict
  if not isinstance(prompt_id, Hashable):
    raise TypeError(
        f"prompt_id must be hashable, got {type(prompt_id).__name__}."
    )
  return prompt_id, normalized_item


def _next_microbatch(
    batch_iter: Iterator[batch_assembly.AssembledBatch],
    lock: threading.Lock,
) -> list[batch_assembly.AssembledBatch | None]:
  """Advances `batch_iter` in a 1-element list so `.pop()` frees thread refs."""
  with lock:
    return [next(batch_iter, None)]


def _generation_metrics(
    groups: Sequence[Sequence[Any]],
) -> dict[str, float]:
  """Computes the step's `rollout/completions/*` metrics, grouped by prompt.

  Matches `agentic_grpo_learner.GRPOLearner._process_results`: the two means are
  per group, not per rollout, so a short group still weighs the same as a full
  one. Max and min are unaffected by grouping.

  `clipped` / `raw_length` come from `EpisodeRunner`, which derives them with
  `episode_runner.response_budget_facts` and records them on
  `TrajectoryItem.metadata`, because only the producer knows the budget a
  rollout was held to -- `DistributedRLEngine` lets a dataset item override
  `max_response_length`. Raw length counts env and tool tokens, per the
  rLLM/VERL `response_length` convention.

  Args:
    groups: Trajectory items for the step, grouped by prompt.

  Returns:
    Fully-qualified metric name to step value; empty when no rollout carried
    the annotations.
  """
  clip_ratios: list[float] = []
  group_mean_lengths: list[float] = []
  all_lengths: list[int] = []
  for group in groups:
    clipped = 0
    lengths: list[int] = []
    for item in group:
      # Token mode yields a dict; Trajectory mode yields a dataclass, which
      # never carries these. Both keys are required: a rollout annotated with
      # only one of them is a producer bug, and dropping it keeps that bug from
      # taking down the training step over a metric.
      traj = item.traj
      if not isinstance(traj, dict):
        continue
      meta = getattr(item, "metadata", None)
      if not isinstance(meta, dict):
        continue
      if meta.get("clipped") is None or meta.get("raw_length") is None:
        continue
      # A zero-length response is a rollout that ran and produced nothing; it
      # stays in the denominator, matching the agentic learner.
      lengths.append(int(meta["raw_length"]))
      clipped += int(meta["clipped"])
    if not lengths:
      continue
    clip_ratios.append(clipped / len(lengths))
    group_mean_lengths.append(float(np.mean(lengths)))
    all_lengths.extend(lengths)

  if not all_lengths:
    return {}
  return {
      "rollout/completions/clip_ratio": float(np.mean(clip_ratios)),
      "rollout/completions/mean_raw_length": float(np.mean(group_mean_lengths)),
      "rollout/completions/max_raw_length": float(np.max(all_lengths)),
      "rollout/completions/min_raw_length": float(np.min(all_lengths)),
  }


# Rollouts named per step in the `[rollout] ... slowest` log line.
_NUM_SLOWEST_ROLLOUTS_LOGGED = 3

# Trajectory metadata that `score_group` does not forward to reward functions:
# keys it already passes explicitly, orchestration plumbing that the engine and
# rollout workers attach to every trajectory (lineage telemetry, environment
# construction config, MoE routing replay arrays, and the group size, which
# reward functions can read from `algo_config.num_generations`), and the OPD
# teacher a dataset record names, which only routes the teacher scoring.
_NON_REWARD_METADATA_KEYS: frozenset[str] = frozenset({
    "prompts",
    "completions",
    "trajectory_rewards",
    "mode",
    "lineage",
    "env_config",
    "routed_experts",
    "num_generations",
    on_policy.TEACHER_METADATA_KEY,
})


def _extract_reward(item: Any) -> float:
  """Extracts the scalar trajectory reward from a TrajectoryItem.

  The orchestrator consumes only "Token"-mode trajectories, which are plain
  dicts carrying `trajectory_reward` (see
  `tunix.rl.rollout.trajectory_collect_engine`). Anything else is
  rejected rather than coerced.

  There is deliberately no default to avoid a silent failure.

  Args:
    item: A `TrajectoryItem`, or a raw trajectory mapping.

  Returns:
    The trajectory reward as a float.

  Raises:
    TypeError: If the trajectory is not a mapping.
    KeyError: If the mapping has no `trajectory_reward` entry.
  """
  traj = getattr(item, "traj", item)
  if not isinstance(traj, dict):
    raise TypeError(
        f"Expected a Token-mode trajectory mapping, got {type(traj).__name__}."
    )
  if "trajectory_reward" not in traj:
    raise KeyError(
        "Trajectory is missing the 'trajectory_reward' key; present"
        f" keys are {sorted(traj)}. Rollout backends and critique stage must"
        " stamp the trajectory reward under 'trajectory_reward'."
    )
  return float(traj["trajectory_reward"])


def _extract_rollout_prompt(
    metadata: Mapping[str, Any], conversation: Any
) -> str:
  """Extracts the initial prompt text for trajectory logging."""
  if "prompt" in metadata and metadata["prompt"]:
    return str(metadata["prompt"])
  if not isinstance(conversation, list):
    return ""
  return next(
      (
          str(msg.get("content") or "")
          for msg in conversation
          if isinstance(msg, dict) and msg.get("role") == "user"
      ),
      "",
  )


def _format_rollout_completion(conversation: Any) -> str:
  """Renders post-prompt interaction (assistant + env) for trajectory logging.

  In single-turn tasks (e.g. GSM8K), this yields the assistant's completion.
  In multi-turn agentic environments (e.g. ToolAgent, DeepSWE), this preserves
  both the assistant's turns and subsequent environment/tool feedback while
  excluding the initial prompt.

  Args:
    conversation: Either a list of chat messages or an already-rendered string.

  Returns:
    The rendered completion string for trajectory logging.
  """
  if not isinstance(conversation, list):
    return str(conversation)

  # Find the end of the initial prompt (first user turn).
  prompt_end_idx = 0
  for idx, msg in enumerate(conversation):
    if isinstance(msg, dict) and msg.get("role") == "user":
      prompt_end_idx = idx + 1
      break

  post_prompt = conversation[prompt_end_idx:]
  if not post_prompt:
    return datatypes.assistant_text(conversation)

  # For a single assistant turn (e.g. single-turn math), return raw content directly.
  if len(post_prompt) == 1 and isinstance(post_prompt[0], dict):
    return str(post_prompt[0].get("content", ""))

  # For multi-turn interactions, include role labels so env observations and assistant actions are distinguishable.
  lines = []
  for msg in post_prompt:
    if not isinstance(msg, dict):
      continue
    role = msg.get("role", "unknown")
    content = str(msg.get("content", ""))
    label = "environment" if role == "user" else role
    lines.append(f"[{label}]: {content}")
  return "\n".join(lines)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class ScoredGroup:
  """A scored prompt group of rollouts with group-relative advantages computed.

  Used by `StandardRLProgram.scored_q` between `critique_stage` and
  `train_stage` so `RLTrainerPayload` is never monkeypatched onto
  `TrajectoryItem` and completed prompt groups are queued as a unit without
  re-bucketing individual trajectories by `prompt_id`.

  Attributes:
    payloads: Trainer tensor DTOs for the group's rollouts (`len == G`),
      produced by `payload_builder.create_trainer_payloads`. Single owner of
      each rollout's `routed_experts` until packed by the batch assembler.
    items: Telemetry and lineage views of the group's rollouts with
      `routed_experts` and Score Centering top-k stripped (`len == G`).
    rewards: Scalar rewards computed by `critique_stage` (`len == G`), also
      stamped into each `item.traj["trajectory_reward"]` for downstream logging.
    rollout_ready_mono: Orchestrator monotonic time at which the group's
      rollouts were complete, or None when unknown.
    critique_time_s: Duration of `_critique_group` in seconds.
    reward_log_metrics: Per-group reward manager log metrics (`name -> (values,
      agg_fn)`) to be aggregated across the step in `train_stage`.
  """

  payloads: tuple[datatypes.RLTrainerPayload, ...]
  items: tuple[datatypes.TrajectoryItem, ...]
  rewards: tuple[float, ...]
  rollout_ready_mono: float | None = None
  critique_time_s: float = 0.0
  reward_log_metrics: RewardLogMetrics = dataclasses.field(default_factory=dict)

  def __post_init__(self) -> None:
    if not (len(self.payloads) == len(self.items) == len(self.rewards)):
      raise ValueError(
          "ScoredGroup requires equal-length payloads, items, and rewards;"
          f" got {len(self.payloads)}, {len(self.items)}, {len(self.rewards)}."
      )
    if not self.items:
      raise ValueError("ScoredGroup must contain at least one rollout.")
    first_prompt_id = self.items[0].prompt_id
    for item in self.items[1:]:
      if item.prompt_id != first_prompt_id:
        raise ValueError(
            "ScoredGroup requires all items to share a single prompt_id;"
            f" got {first_prompt_id!r} and {item.prompt_id!r}."
        )


def _scored_group_batch_idx(group: ScoredGroup) -> int:
  """Extracts the prompt-batch index for a `ScoredGroup`."""
  return trajectory_queue_manager.default_batch_idx_fn(group.items[0])


def _scored_group_policy_version(group: ScoredGroup) -> int:
  """Returns the oldest valid item policy version in `group` for EDF ordering."""
  valid_items = [item for item in group.items if item.is_valid]
  if valid_items:
    return min(
        trajectory_queue_manager.item_policy_version(item)
        for item in valid_items
    )
  return sys.maxsize


def _group_latest_policy_version(
    group: Sequence[datatypes.TrajectoryItem],
) -> int | None:
  """Returns the latest policy version across valid items in `group`.

  Returns:
    The latest policy version, or None if no valid items carry a version.
  """
  valid_versions = [
      trajectory_queue_manager.item_policy_version(it)
      for it in group
      if it.is_valid and trajectory_queue_manager.has_policy_version(it)
  ]
  return max(valid_versions) if valid_versions else None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _GroupArrivalInfo:
  """Fields of the `[pipeline] ARRIVED` log line of one scored group."""

  prompt_id: Hashable
  prompt_idx: int | None
  batch_idx: int | None
  intra_batch_idx: int | None
  policy_version: int | None


@dataclasses.dataclass(kw_only=True)
class RLStepResult:
  """Summary of a completed RL training step."""

  step: int
  policy_version: int
  num_rollouts: int
  num_microbatches: int
  reward_mean: float
  reward_std: float
  advantage_mean: float = 0.0
  advantage_std: float = 0.0
  train_result: Any = None


def score_group(
    group: Sequence[datatypes.TrajectoryItem],
    *,
    reward_manager: reward_manager_lib.AbstractRewardManager,
    mode: Mode,
) -> tuple[list[float], RewardLogMetrics]:
  """Scores a trajectory group via `reward_manager`.

  Shared by training (`StandardRLProgram`) and evaluation
  (`eval_program.evaluate`), so both score a trajectory the same way.

  Skips reward evaluation or extraction for failed, timed-out, or masked-out
  trajectories (`not item.is_valid`), assigning them `0.0`: although their
  payloads still go through trainer fwd/bwd to keep static batch shapes, their
  advantage and completion_mask are zeroed out, so scoring them is wasted work
  (and an aborted trajectory may lack a user turn or `trajectory_reward`).

  Forwards prompt text (`datatypes.prompt_text(conversation_text)`), assistant
  completions (`datatypes.assistant_text(conversation_text)`), environment
  `trajectory_rewards`, and the non-plumbing `metadata` fields shared by all
  valid items to `reward_manager`. Also returns the reward manager's
  `log_metrics` entries that carry an aggregation function, for the caller to
  reduce over a training step (`_collect_and_log_step_metrics`) or an
  evaluation pass.

  Args:
    group: Sequence of `TrajectoryItem`s in the group.
    reward_manager: The reward manager to score with.
    mode: Passed to the reward functions as `mode`.

  Returns:
    A `(rewards, log_metrics)` tuple aligned with `group` (`0.0` for invalid
    items).

  Raises:
    KeyError: If any valid item's `traj` is missing `"conversation_text"` or
      `"trajectory_reward"`.
    TypeError: If `conversation_text` or `traj` does not match the Token-mode
      schema.
    ValueError: If `conversation_text` contains no `"user"` message.
  """
  valid_items = [item for item in group if item.is_valid]
  if not valid_items:
    return [0.0] * len(group), {}
  prompts = [
      datatypes.prompt_text(item.traj["conversation_text"])
      for item in valid_items
  ]
  completions = [
      datatypes.assistant_text(item.traj["conversation_text"])
      for item in valid_items
  ]
  trajectory_rewards = [_extract_reward(item) for item in valid_items]
  metadata_keys = [
      k
      for k in valid_items[0].metadata
      if k not in _NON_REWARD_METADATA_KEYS
      and all(k in item.metadata for item in valid_items)
  ]
  reward_kwargs: dict[str, list[Any]] = {
      k: [item.metadata[k] for item in valid_items] for k in metadata_keys
  }
  rewards_info = reward_manager(
      prompts=prompts,
      completions=completions,
      trajectory_rewards=trajectory_rewards,
      mode=str(mode),
      **reward_kwargs,
  )
  log_metrics: RewardLogMetrics = {
      name: (value, agg_fn)
      for name, (value, agg_fn) in rewards_info["log_metrics"].items()
      if agg_fn is not None
  }
  valid_rewards = iter(rewards_info["rewards"])
  rewards = [
      float(next(valid_rewards)) if item.is_valid else 0.0 for item in group
  ]
  return rewards, log_metrics


class RLProgram(abc.ABC):
  """Base class for multi-stage DAG workflows."""

  def __init__(self):
    self._is_running = False
    self._step = 0
    self.policy_version = 0
    self.last_step_result: RLStepResult | None = None
    self.engine: rl_engine_interface.AbstractRLEngine | None = None

  @property
  def step(self) -> int:
    return self._step

  @abc.abstractmethod
  def run(
      self,
      engine: rl_engine_interface.AbstractRLEngine,
      **kwargs: Any,
  ) -> None:
    """Entry point running all stages on an event loop."""
    raise NotImplementedError("Subclasses must implement run.")

  def trainer_setup(self) -> rl_engine_interface.TrainerSetup | None:
    """Returns the actor trainer setup and optional compile dummy, if any."""
    return None

  def close(self) -> None:
    """Closes and releases program resources."""
    pass


class StandardRLProgram(RLProgram):
  """Standard RL program handling common multi-stage training workflows asynchronously.

  Runs 4 concurrent stages:
  1. Rollout dispatch stage: Fire-and-forget requests across worker pool.
  2. Polling stage: Long-polls completed rollout responses into grouping queue.
  3. Critique stage: Scores rewards, PRMs, and reference KL logprobs.
  4. Train stage: Streaming gradient accumulation over microbatches.

  When `rollout_returns_routed_experts=True`:
  - `use_routed_experts_relay=None` (default): enables Orchestrator Relay
    automatically when the wire encoding is statically resolvable
    (`algo_config.routed_experts_encode_mode != "auto"` or positive
    `algo_config.routed_experts_num_experts`), otherwise logs a warning and
    falls back to inline `routed_experts`.
  - `use_routed_experts_relay=True`: requires Orchestrator Relay and raises
    `ValueError` at construction time if the wire encoding is not statically
    resolvable.
  - `use_routed_experts_relay=False`: forces the inline baseline for A/B
    comparison.

  When Relay is enabled, rollout workers stage MoE `routed_experts` arrays
  locally and return lightweight `RoutedExpertsRef` handles materialized per
  microbatch. Relay requires positive `BatchConfig.max_prompt_length` and
  `BatchConfig.max_response_length` and a finite
  `staging_overcommit_factor >= 1.0` (values `> 1.0` relax the strict
  deadlock-free worst-case bound assuming average trajectories are shorter
  than `max_response_length`). When worker fault tolerance is enabled, any
  staged refs whose rollout worker was evicted or restarted before fetch are
  masked in place (`completion_mask=0`, `advantages=0`, `routed_experts=None`).

  When `opd_config` is set (on-policy distillation), `teacher_scorers` maps
  teacher names to scorers: records select one with `metadata["opd_teacher"]`,
  and records without it use `"default"`. Naming a teacher that it lacks fails
  the run.
  """

  def __init__(
      self,
      algo_config: algorithm_config.AlgorithmConfig,
      rollout_temperature: float,
      rollout_returns_routed_experts: bool,
      dataset: Iterable[Any] | None = None,
      max_steps: int | None = None,
      reward_fns: (
          reward_manager_lib.RewardFn
          | Sequence[reward_manager_lib.RewardFn]
          | None
      ) = None,
      assembler: batch_assembly.BatchAssembler | None = None,
      batch_config: batch_assembly.BatchConfig | None = None,
      batch_size: int | None = None,
      max_staleness: int = 0,
      max_version_span: int | None = None,
      sync_weights: bool = True,
      precompile_trainer: bool = True,
      loss_fn: str | algorithm_config.PolicyLossFn | None = None,
      metrics_logging_options: MetricsLoggerOptions | None = None,
      trajectory_log_dir: str | None = None,
      trajectory_store: trajectory_store_lib.TrajectoryStore | None = None,
      metrics_prefix: str = "",
      mode: Mode | str = Mode.TRAIN,
      group_order: GroupOrder | str = GroupOrder.TRAJECTORY_COMPLETION,
      on_step_begin: Callable[[int], None] | None = None,
      on_step_end: Callable[[int, Any], None] | None = None,
      on_prompt_finished: Callable[[int], None] | None = None,
      use_routed_experts_relay: bool | None = None,
      staging_overcommit_factor: float = 1.0,
      otel_logger_provider: "otel_logs_types.LoggerProvider | None" = None,
      otel_meter_provider: "otel_api_types.MeterProvider | None" = None,
      opd_config: on_policy.OnPolicyDistillationConfig | None = None,
      teacher_scorers: Mapping[str, teacher.TeacherScorer] | None = None,
  ):
    super().__init__()
    self.engine: rl_engine_interface.AbstractRLEngine | None = None
    if max_staleness < 0:
      raise ValueError("max_staleness must be non-negative.")
    if max_version_span is not None and max_version_span < 0:
      raise ValueError("max_version_span must be non-negative.")
    self.dataset = dataset
    self.max_steps = max_steps
    self.algo_config = algo_config
    self.batch_config = batch_config or batch_assembly.BatchConfig()
    self.max_response_length = self.batch_config.max_response_length
    self.pad_id = self.batch_config.pad_id
    # The trainer loss and the actor re-scoring request need a concrete eos
    # token; this is the one place the unset case falls back to `pad_id`.
    self.eos_id = (
        self.batch_config.eos_id
        if self.batch_config.eos_id is not None
        else self.pad_id
    )
    if not rollout_temperature > 0:
      raise ValueError(
          f"rollout_temperature must be positive, got {rollout_temperature!r}."
      )
    self._rollout_temperature = rollout_temperature
    self._rollout_returns_routed_experts = rollout_returns_routed_experts

    # `algo_config` has a 1:1 relationship with a single `StandardRLProgram`
    # instance and is not shared across multiple programs, so we propagate
    # `rollout_temperature` into `algo_config.temperature` in place.
    if self.algo_config.temperature is not None:
      raise ValueError(
          "Do not set temperature on AlgorithmConfig; pass it to"
          " StandardRLProgram."
      )
    self.algo_config.temperature = rollout_temperature
    self._relay: relay_coordinator.RelayCoordinator | None = None
    if rollout_returns_routed_experts and use_routed_experts_relay is not False:
      try:
        datatypes.resolve_routed_experts_wire_encoding(
            self.algo_config.routed_experts_encode_mode,
            self.algo_config.routed_experts_num_experts,
        )
      except ValueError as exc:
        if use_routed_experts_relay is True:
          raise
        logging.warning(
            "Orchestrator Relay disabled (falling back to inline"
            " routed_experts): %s",
            exc,
        )
      else:
        relay_coordinator.validate_batch_config(self.batch_config)
        self._relay = relay_coordinator.RelayCoordinator(
            staging_overcommit_factor=staging_overcommit_factor
        )
    self.sampler_is = self.algo_config.sampler_is
    self.sampler_is_threshold = self.algo_config.sampler_is_threshold
    self.sampler_rs = self.algo_config.sampler_rs
    self.sampler_rs_min = self.algo_config.sampler_rs_min
    self.sampler_rs_max = self.algo_config.sampler_rs_max
    self.seq_logprob_error_threshold = (
        self.algo_config.seq_logprob_error_threshold
    )

    reward_manager_fn = function_registry.get_reward_manager(
        self.algo_config.reward_mode
    )
    self.reward_manager: reward_manager_lib.AbstractRewardManager = (
        reward_manager_fn(
            reward_fns=reward_fns,
            algo_config=self.algo_config,
        )
    )
    self.num_generations = self.algo_config.num_generations
    self.mini_batch_size = self.batch_config.mini_batch_size
    if self.mini_batch_size <= 0 or self.num_generations <= 0:
      raise ValueError("mini_batch_size and num_generations must be positive.")
    self.full_batch_size = (
        self.mini_batch_size if batch_size is None else batch_size
    )
    # Keep batch_size as a public alias for callers that use recipe naming.
    self.batch_size = self.full_batch_size
    if self.full_batch_size <= 0:
      raise ValueError("batch_size must be positive.")
    if self.full_batch_size % self.mini_batch_size != 0:
      raise ValueError(
          "batch_size must be divisible by mini_batch_size; got "
          f"batch_size={self.full_batch_size}, "
          f"mini_batch_size={self.mini_batch_size}."
      )
    self.opd_config = opd_config
    self.teacher_scorers: Mapping[str, teacher.TeacherScorer] = (
        {} if teacher_scorers is None else dict(teacher_scorers)
    )
    if opd_config is None and self.teacher_scorers:
      raise ValueError("teacher_scorers requires an OPD configuration.")
    if opd_config is not None:
      resolved_mode = mode if isinstance(mode, Mode) else Mode(mode)
      if resolved_mode != Mode.TRAIN:
        raise ValueError(
            f"OPD requires Mode.TRAIN, got mode={resolved_mode!r}."
        )
      on_policy.validate_opd_program(
          opd_config,
          algo_config=self.algo_config,
          rollout_temperature=rollout_temperature,
          teacher_scorers=self.teacher_scorers,
          sync_weights=sync_weights,
          max_staleness=max_staleness,
          batch_size=self.full_batch_size,
          mini_batch_size=self.mini_batch_size,
          loss_fn=loss_fn,
      )
    effective_loss_fn = (
        loss_fn if loss_fn is not None else self.algo_config.policy_loss_fn
    )
    self.can_fuse_agreement_in_loss = (
        isinstance(effective_loss_fn, str)
        and effective_loss_fn == "grpo"
        and self.algo_config.num_iterations == 1
        and self.mini_batch_size >= self.full_batch_size
    )
    if self.algo_config.score_centering and not self.can_fuse_agreement_in_loss:
      raise ValueError(
          "score_centering needs one on-policy update per batch:"
          " policy_loss_fn='grpo', num_iterations=1, and"
          " mini_batch_size >= batch_size."
      )
    if assembler is not None:
      # The loss derives attention masks and positions from the pad id the
      # program forwards to the trainer, so a pre-built assembler must pad
      # with that same id and agree on the group and mini-batch sizes.
      if assembler.pad_id != self.pad_id:
        raise ValueError(
            "assembler.pad_id must match batch_config.pad_id; got"
            f" assembler.pad_id={assembler.pad_id} and"
            f" batch_config.pad_id={self.pad_id}."
        )
      if assembler.num_generations != self.num_generations:
        raise ValueError(
            "assembler.num_generations must match"
            " algo_config.num_generations; got"
            f" assembler.num_generations={assembler.num_generations} and"
            f" algo_config.num_generations={self.num_generations}."
        )
      if assembler.mini_batch_size != self.mini_batch_size:
        raise ValueError(
            "assembler.mini_batch_size must match"
            " batch_config.mini_batch_size; got"
            f" assembler.mini_batch_size={assembler.mini_batch_size} and"
            f" batch_config.mini_batch_size={self.mini_batch_size}."
        )
      self.assembler = assembler
    else:
      self.assembler = batch_assembly.create_batch_assembler(
          num_generations=self.num_generations,
          batch_config=self.batch_config,
      )
    # Per-step drop counts and consecutive streaks (since the last admitted
    # group) for pre-admission filtered prompt groups (zero-variance and
    # all-infra-failure). Kept separate by reason so
    # `max_consecutive_filtered_groups=None` caps only all-infra-failure drops.
    self._filtered_drops = _FilteredDropAccumulator()
    self.max_staleness = max_staleness
    self.max_version_span = max_version_span
    self.sync_weights = sync_weights
    self.precompile_trainer = precompile_trainer
    self.loss_fn = loss_fn
    self.metrics_logger: MetricsLogger = MetricsLogger(metrics_logging_options)
    if trajectory_log_dir is None and metrics_logging_options is not None:
      log_dir = getattr(metrics_logging_options, "log_dir", "")
      if log_dir:
        trajectory_log_dir = os.path.join(log_dir, "trajectories")
    self.trajectory_logger = (
        trajectory_logger.AsyncTrajectoryLogger(trajectory_log_dir)
        if trajectory_log_dir
        else None
    )
    if trajectory_log_dir:
      logging.info(
          "Trajectory logging enabled; resolved trajectory_log_dir=%s",
          trajectory_log_dir,
      )
    else:
      logging.info("Trajectory logging disabled; no trajectory_log_dir set.")
    # Received, not built: the orchestrator running this program owns the
    # Trajectory Store's construction and lifecycle (ClusterOrchestrator, one
    # per process), since a store's lifetime should span the whole
    # orchestrator process rather than just one program run. This program
    # only uses it; close() below does not close it.
    self._trajectory_store = trajectory_store
    self._startup_recovery_plan = startup_recovery.StartupRecoveryPlan()
    self.metrics_prefix = metrics_prefix
    self.mode = mode if isinstance(mode, Mode) else Mode(mode)
    self._otel_event_logs = otel_events.OrchestratorEventLogger(
        mode=self.mode.value,
        logger_provider=otel_logger_provider,
    )
    self.group_order = (
        group_order
        if isinstance(group_order, GroupOrder)
        else GroupOrder(group_order)
    )
    if self.algo_config.drop_zero_variance_groups and (
        self.group_order,
        self.mode,
    ) != (GroupOrder.TRAJECTORY_COMPLETION, Mode.TRAIN):
      raise ValueError(
          "algo_config.drop_zero_variance_groups requires"
          " GroupOrder.TRAJECTORY_COMPLETION and Mode.TRAIN."
      )
    self.on_step_begin = on_step_begin
    self.on_step_end = on_step_end
    self.on_prompt_finished = on_prompt_finished
    self._in_flight_rollouts = 0
    # The weight sync round the trainer is no longer waiting on, if any. It is
    # the one fact both lags below are derived from: while it is set the
    # trainer is a version ahead of the rollouts (`trainer_policy_version`),
    # and the dispatch cursor is a batch behind the trained one. The lag keeps
    # every batch within `max_staleness` when it is consumed: a batch admitted
    # now is stamped with the rollouts' version, not the trainer's.
    self._inflight_sync: asyncio.Task[int] | None = None
    self._dispatch_done = asyncio.Event()
    self._assembler_lock = threading.Lock()
    self.scored_q: (
        FifoGroupQueue[ScoredGroup] | BatchOrderedGroupQueue[ScoredGroup]
    )
    self.raw_q: TrajectoryQueueManager
    if self.group_order == GroupOrder.PROMPT_ARRIVAL:
      if max_version_span is not None:
        raise ValueError(
            "max_version_span is only supported with"
            " GroupOrder.TRAJECTORY_COMPLETION."
        )
      ordered_q: BatchOrderedGroupQueue[ScoredGroup] = (
          BatchOrderedGroupQueue.create(
              full_batch_size=self.full_batch_size,
              batch_idx_fn=_scored_group_batch_idx,
              on_group_dropped=self._on_scored_group_dropped,
          )
      )
      self.scored_q = ordered_q
      # PROMPT_ARRIVAL cannot drop groups in `raw_q` without stalling the
      # downstream `BatchOrderedGroupQueue` at the missing `batch_idx`;
      # staleness is bounded upstream by `DispatchWindow` instead.
      self.raw_q = TrajectoryQueueManager.create(
          num_generations=self.num_generations,
      )
      self.dispatch_window = dispatch_window.DispatchWindow(
          max_staleness=max_staleness,
          next_batch_fn=lambda: (
              ordered_q.next_batch_idx - int(self._inflight_sync is not None)
          ),
          full_batch_size=self.full_batch_size,
          persist_checkpoint_state=self._trajectory_store is not None,
      )
    else:
      self.scored_q = FifoGroupQueue.create(
          priority_fn=(
              _scored_group_policy_version if max_staleness > 0 else None
          ),
          on_group_dropped=self._on_scored_group_dropped,
      )
      self.dispatch_window = dispatch_window.DispatchWindow(
          max_staleness=max_staleness,
          next_batch_fn=lambda: (
              self._step - int(self._inflight_sync is not None)
          ),
          full_batch_size=self.full_batch_size,
          out_of_order_resume=True,
          persist_checkpoint_state=self._trajectory_store is not None,
      )
      self.raw_q = TrajectoryQueueManager.create(
          num_generations=self.num_generations,
          max_staleness=max_staleness,
          max_version_span=max_version_span,
          current_policy_version=lambda: self.trainer_policy_version,
          on_group_filtered=self._on_raw_group_filtered,
      )
    # Streaming OpenTelemetry metrics for step progress, phase durations, and
    # orchestrator queues; a no-op until `otel_setup.setup_metrics` installs a
    # provider.
    # `otel_meter_provider` overrides the process-global provider, for tests.
    self._otel_metrics = otel_metrics.OrchestratorOtelMetrics(
        mode=self.mode.value,
        queue_depths_fn=lambda: {
            "raw_partial": self.raw_q.incomplete_buckets_count,
            "raw_ready": self.raw_q.ready_groups_count,
            "scored": self.scored_q.pending_groups_count,
        },
        step_fn=lambda: self._step,
        meter_provider=otel_meter_provider,
    )

  @property
  def trajectory_store(self) -> trajectory_store_lib.TrajectoryStore | None:
    return self._trajectory_store

  def _actor_setup(
      self,
      *,
      compile_dummy: datatypes.RLTrainerPayload | None = None,
  ) -> rl_engine_interface.TrainerSetup:
    """Returns `Role.ACTOR` trainer setup shared by bring-up and `run_async`."""
    return rl_engine_interface.TrainerSetup(
        algo_config=self.algo_config,
        loss_fn=self.loss_fn,
        pad_id=self.pad_id,
        eos_id=self.eos_id,
        compile_dummy=compile_dummy,
    )

  def _build_trainer_dummy_payload(self) -> datatypes.RLTrainerPayload:
    """Builds a synthetic dummy microbatch matching the trainer step layout."""
    use_rollout_logps = bool(self.algo_config.use_rollout_logps)
    sampler_agreement_applied = (
        use_rollout_logps and not self.can_fuse_agreement_in_loss
    )
    with_sampler_is_weights = sampler_agreement_applied and (
        self.algo_config.sampler_is is not None
        or self.algo_config.sampler_rs is not None
    )
    routed_experts_encode_mode = (
        self.algo_config.routed_experts_encode_mode
        if self._rollout_returns_routed_experts
        else "auto"
    )
    score_centering_top_k = (
        self.algo_config.score_centering_top_k
        if self.algo_config.score_centering
        else None
    )
    return self.assembler.build_dummy_payload(
        with_old_per_token_logps=use_rollout_logps,
        with_ref_per_token_logps=self.algo_config.requires_reference_kl,
        with_sampler_is_weights=with_sampler_is_weights,
        sampler_agreement_applied=sampler_agreement_applied,
        with_routed_experts=self._rollout_returns_routed_experts,
        routed_experts_encode_mode=routed_experts_encode_mode,
        score_centering_top_k=score_centering_top_k,
    )

  def trainer_setup(self) -> rl_engine_interface.TrainerSetup:
    dummy = (
        self._build_trainer_dummy_payload() if self.precompile_trainer else None
    )
    return self._actor_setup(compile_dummy=dummy)

  def _on_scored_group_dropped(self, group: ScoredGroup) -> None:
    """Emits scored-queue drop lineage and releases staged routing refs."""
    self._otel_event_logs.record_scored_group_dropped(
        group.items,
        policy_version=self.trainer_policy_version,
    )
    if self._relay is not None:
      self._relay.release_dropped_refs(group.payloads)

  def _notify_prompt_finished(self, prompt_idx: object) -> None:
    """Invokes `on_prompt_finished(prompt_idx)` when configured."""
    if self.on_prompt_finished is None:
      return
    if not isinstance(prompt_idx, int) or isinstance(prompt_idx, bool):
      raise ValueError(
          f"on_prompt_finished requires an int prompt_idx, got {prompt_idx!r}."
      )
    self.on_prompt_finished(prompt_idx)

  def _notify_group_prompt_finished(
      self, group: Sequence[datatypes.TrajectoryItem]
  ) -> None:
    """Notifies `on_prompt_finished` for a completed or filtered group."""
    if self.on_prompt_finished is None or not group:
      return
    self._notify_prompt_finished(group[0].metadata.get("prompt_idx"))

  def _on_raw_group_filtered(
      self,
      group: list[datatypes.TrajectoryItem],
      *,
      filter_reason: str = otel_events.FILTER_REASON_VERSION_WINDOW,
  ) -> None:
    """Notifies `dispatch_window`, emits drop lineage, and frees staged refs."""
    self.dispatch_window.on_group_filtered(group)
    self._otel_event_logs.record_filtered_group(
        group,
        policy_version=self.trainer_policy_version,
        filter_reason=filter_reason,
    )
    if self._relay is not None:
      self._relay.release_dropped_refs(group)
    self._notify_group_prompt_finished(group)

  def _lineage_metadata(
      self, metadata: Mapping[str, Any] | None
  ) -> dict[str, Any]:
    """Returns `{"lineage": ctx}` only when OTel event logging is active."""
    if not self._otel_event_logs.enabled:
      return {}
    lineage_ctx = lineage.extract_lineage(metadata)
    return {"lineage": lineage_ctx} if lineage_ctx is not None else {}

  async def _record_step_completion_events(
      self,
      *,
      stats: otel_events.StepCommitStats,
      step_items: Sequence[datatypes.TrajectoryItem],
      filtered_trajectory_ids: Sequence[str],
  ) -> None:
    """Offloads step-completion OTel event logging when enabled."""
    if not self._otel_event_logs.enabled:
      return
    await asyncio.to_thread(
        self._otel_event_logs.record_step_completion,
        stats=stats,
        step_items=step_items,
        filtered_trajectory_ids=filtered_trajectory_ids,
    )

  def close(self) -> None:
    """Flushes and closes loggers, the reward manager, and program resources.

    Does not close `self._trajectory_store`: this program does not own it
    (see `__init__`), and closing a store the orchestrator may still be
    using — e.g. across a second `run_program()` call — would be wrong.
    """
    try:
      if self.trajectory_logger is not None:
        self.trajectory_logger.stop()
      if self.metrics_logger is not None:
        self.metrics_logger.close()
    finally:
      self._otel_metrics.close()
      self.reward_manager.close()

  async def _resume_from_checkpoint(self) -> None:
    """Realigns program orchestration state with the engine's restored checkpoint.

    Delegates restoring the trainer checkpoint to the engine (`run_async`
    synchronizes rollout weights once in `prepare_rollout_policy` after
    `configure_worker`), then translates the restored step into program
    orchestration state: the train-loop bound (`_step`), the exact set of
    committed and skipped `prompt_id`s (when off-policy state was persisted),
    or the dataset prefix to skip (resumed `_step` if any).
    """
    assert self.engine is not None
    restored_step = await self.engine.resume_from_checkpoint(
        role=datatypes.Role.ACTOR,
    )
    if restored_step <= 0:
      return
    self._step = restored_step
    self.policy_version = restored_step
    if isinstance(self.scored_q, BatchOrderedGroupQueue):
      self.scored_q.skip(0, restored_step)
    ckpt_meta = self.engine.restored_checkpoint_metadata
    off_policy_resume = self.dispatch_window.restore_checkpoint_metadata(
        ckpt_meta
    )
    # Matches `DistributedRLEngine.resume_from_checkpoint()`: a recorded
    # `policy_version` is honored only with off-policy resume state; otherwise
    # resume at the step boundary.
    if (
        off_policy_resume
        and isinstance(ckpt_meta, Mapping)
        and ckpt_meta.get("policy_version") is not None
    ):
      self.policy_version = int(ckpt_meta["policy_version"])
    if not self.sync_weights:
      logging.warning(
          "sync_weights is False; resumed rollout workers will use base weights"
          " instead of restored checkpoint policy_version=%d.",
          self.policy_version,
      )
    if off_policy_resume:
      logging.info(
          "Resuming from off-policy checkpoint: step=%d policy_version=%d"
          " (committed=%d, skipped=%d).",
          restored_step,
          self.policy_version,
          len(self.dispatch_window.committed_prompt_ids),
          len(self.dispatch_window.skipped_prompt_ids),
      )
      return
    logging.info(
        "Resuming from checkpoint: step=%d policy_version=%d (skipping %d"
        " already-trained dataset items).",
        restored_step,
        self.policy_version,
        self.dispatch_window.dataset_skip_count,
    )

  async def _dispatch_wave(self, pending: Sequence[_PendingPrompt]) -> None:
    """Logs, accounts, and dispatches one coalesced wave of admitted prompts."""
    assert self.engine is not None
    batch_version = self.policy_version
    next_batch = self.dispatch_window.next_batch
    # One `[pipeline] DISPATCH` line per prompt, logged when its wave is sent.
    # Log parsers read `policy_version` from this line, and its timestamp is
    # the start of the prompt's rollout latency.
    for prompt_id, coordinates, _ in pending:
      logging.info(
          "[pipeline] DISPATCH prompt_id=%s prompt_idx=%d batch_idx=%d"
          " intra_batch_idx=%d policy_version=%d next_batch=%d",
          prompt_id,
          coordinates["prompt_idx"],
          coordinates["batch_idx"],
          coordinates["intra_batch_idx"],
          batch_version,
          next_batch,
      )
    logging.info(
        "[pipeline] WAVE_DISPATCH count=%d policy_version=%d next_batch=%d",
        len(pending),
        batch_version,
        next_batch,
    )
    prompts = [prompt_item for _, _, prompt_item in pending]
    self._in_flight_rollouts += len(prompts) * self.num_generations
    if self._relay is not None:
      await self.engine.dispatch_rollouts(
          prompts,
          num_generations=self.num_generations,
          policy_version=batch_version,
          stage_routed_experts=True,
          max_response_length=self.max_response_length,
      )
    else:
      await self.engine.dispatch_rollouts(
          prompts,
          num_generations=self.num_generations,
          policy_version=batch_version,
      )

  async def _plan_startup_recovery(self) -> None:
    """Metadata-only startup scan for priority resume and completed short-circuit."""
    if self._trajectory_store is None:
      self._startup_recovery_plan = startup_recovery.StartupRecoveryPlan()
      return
    effective_run_id = (
        self.engine.run_id if self.engine is not None else "default"
    )
    self._startup_recovery_plan = await asyncio.to_thread(
        startup_recovery.plan_startup_recovery,
        self._trajectory_store,
        run_id=effective_run_id,
        cur_policy_version=self.policy_version,
        min_policy_version=self.policy_version - self.max_staleness,
        num_generations=self.num_generations,
        resume_skip_count=self.dispatch_window.resume_skip_count,
        committed_prompt_ids=self.dispatch_window.committed_prompt_ids,
        skipped_prompt_ids=self.dispatch_window.skipped_prompt_ids,
        committed_traj_ids=self.dispatch_window.committed_traj_ids,
        permanently_dropped_traj_ids=(
            self.dispatch_window.permanently_dropped_traj_ids
        ),
    )
    if self._startup_recovery_plan.has_work:
      logging.info(
          "Startup trajectory recovery planned: priority_prompts=%d"
          " completed_prompts=%d other_incomplete_prompts=%d"
          " complete_candidates=%d.",
          len(self._startup_recovery_plan.priority_prompt_ids),
          len(self._startup_recovery_plan.completed_prompt_ids),
          len(self._startup_recovery_plan.other_incomplete_prompt_ids),
          len(self._startup_recovery_plan.complete_traj_ids),
      )

  def _tag_recovery_item(
      self,
      dataset_item: _DispatchedPromptItem | None,
      prompt_idx: int | None,
      base_meta: dict[str, object] | None = None,
  ) -> tuple[_DispatchedPromptItem | None, dict[str, int] | None]:
    """Computes dataset coordinates and tags `dataset_item` / `base_meta`."""
    if prompt_idx is None:
      return dataset_item, None
    coords = tagging.prompt_coordinates(prompt_idx, self.full_batch_size)
    if base_meta is not None:
      base_meta.update(coords)
    tagged = (
        tagging.tag_prompt(dataset_item, coords)
        if dataset_item is not None
        else None
    )
    return tagged, coords

  async def _enqueue_rollout_item(
      self,
      item: datatypes.TrajectoryItem,
      *,
      coordinates: Mapping[str, int] | None = None,
  ) -> None:
    """Stamps coordinates, records failed tombstones, and enqueues `item`."""
    if coordinates is not None:
      item.metadata.update(coordinates)
    if not item.is_valid and bool(item.metadata.get("failed_tombstone")):
      self.dispatch_window.record_permanently_dropped_traj(item)
    await self.raw_q.put(item)

  async def _dispatch_recovered_prompt(
      self,
      prompt_id: str,
      plan: startup_recovery.StartupRecoveryPlan,
      *,
      rehydrated: Mapping[str, datatypes.TrajectoryItem],
      dataset_by_pid: Mapping[str, tuple[int, _DispatchedPromptItem]],
      prompt_texts: dict[str, object],
      defer_complete: set[str] | None = None,
      deferred_siblings: (
          list[tuple[str, int, str, dict[str, object], int | None]] | None
      ) = None,
  ) -> bool:
    """Short-circuits completed/dropped trajs and dispatches incomplete ones."""
    assert self.engine is not None
    rep_meta = plan.prompt_meta[prompt_id]
    prompt_idx, dataset_item = dataset_by_pid.get(
        prompt_id, (startup_recovery.prompt_idx_from_meta(rep_meta), None)
    )
    if prompt_idx is None and self.on_prompt_finished is not None:
      return False
    base_meta = dict(rep_meta.extra) if rep_meta.extra else {}
    deferred_set = defer_complete or set()
    dropped = self.dispatch_window.permanently_dropped_traj_ids
    skipped = (
        set(rehydrated) | deferred_set | dropped | set(plan.timeout_traj_ids)
    )
    needs_dispatch = any(
        datatypes.format_traj_id(prompt_id, g) not in skipped
        for g in range(self.num_generations)
    )
    if (
        needs_dispatch
        and dataset_item is None
        and prompt_id not in prompt_texts
    ):
      await startup_recovery.ensure_prompt_texts_async(
          self._trajectory_store,
          [prompt_id],
          plan,
          dataset_by_pid,
          prompt_texts,
      )
      if prompt_id not in prompt_texts:
        return False
    if not await self.dispatch_window.admit(prompt_id, prompt_idx=prompt_idx):
      return False
    tagged, coordinates = self._tag_recovery_item(
        dataset_item, prompt_idx, base_meta
    )
    live_min_pv = self.trainer_policy_version - self.max_staleness
    live_max_pv = max(self.policy_version, self.trainer_policy_version)
    to_enqueue, to_defer, reqs = startup_recovery.partition_prompt_generations(
        prompt_id=prompt_id,
        num_generations=self.num_generations,
        policy_version=self.policy_version,
        plan=plan,
        base_meta=base_meta,
        tagged_dataset_item=tagged,
        prompt_idx=prompt_idx,
        prompt_text=prompt_texts.get(prompt_id),
        rehydrated=rehydrated,
        dropped_tids=dropped,
        deferred_set=deferred_set if deferred_siblings is not None else (),
        default_max_response_length=self.max_response_length,
        stage_routed_experts=self._relay is not None,
        min_policy_version=live_min_pv,
        max_policy_version=live_max_pv,
    )
    for item in to_enqueue:
      await self._enqueue_rollout_item(item, coordinates=coordinates)
    if deferred_siblings is not None:
      deferred_siblings.extend(to_defer)
    if reqs:
      self._in_flight_rollouts += len(reqs)
      await self.engine.dispatch_rollout_requests(reqs)
    return True

  async def _flush_deferred_siblings(
      self,
      plan: startup_recovery.StartupRecoveryPlan,
      deferred_siblings: list[
          tuple[str, int, str, dict[str, object], int | None]
      ],
      prompt_texts: dict[str, object],
      *,
      dataset_by_pid: Mapping[str, tuple[int, _DispatchedPromptItem]],
      traj_ids: Sequence[str] | None = None,
  ) -> dict[str, datatypes.TrajectoryItem]:
    """Rehydrates completed candidates and flushes deferred Phase 1 siblings."""
    assert self.engine is not None
    rehydrated = await startup_recovery.rehydrate_completed_items_async(
        self._trajectory_store,
        plan.complete_traj_ids if traj_ids is None else traj_ids,
        require_logprobs=bool(self.algo_config.use_rollout_logps),
        require_routed_experts=self._rollout_returns_routed_experts,
        require_topk=bool(self.algo_config.score_centering),
    )
    missing_pids = [
        pid for pid, _, tid, _, _ in deferred_siblings if tid not in rehydrated
    ]
    if missing_pids:
      await startup_recovery.ensure_prompt_texts_async(
          self._trajectory_store,
          missing_pids,
          plan,
          dataset_by_pid,
          prompt_texts,
      )
    fallback_reqs: list[datatypes.RolloutRequest] = []
    for prompt_id, g, tid, base_meta, prompt_idx in deferred_siblings:
      ds_entry = dataset_by_pid.get(prompt_id)
      ds_item = ds_entry[1] if ds_entry is not None else None
      tagged, coords = self._tag_recovery_item(ds_item, prompt_idx)
      if tid in rehydrated:
        await self._enqueue_rollout_item(rehydrated[tid], coordinates=coords)
        continue
      if ds_item is None and prompt_id not in prompt_texts:
        await self._enqueue_rollout_item(
            startup_recovery.make_failed_tombstone(
                prompt_id,
                g,
                base_meta,
                error_message="Missing prompt payload during startup recovery",
            ),
            coordinates=coords,
        )
        continue
      fallback_reqs.append(
          startup_recovery.build_recovery_request(
              prompt_id=prompt_id,
              group_index=g,
              num_generations=self.num_generations,
              policy_version=self.policy_version,
              prompt_text=prompt_texts.get(prompt_id),
              base_meta=base_meta,
              tagged_dataset_item=tagged,
              default_max_response_length=self.max_response_length,
              stage_routed_experts=self._relay is not None,
              resume=True,
          )
      )
    deferred_siblings.clear()
    if fallback_reqs:
      self._in_flight_rollouts += len(fallback_reqs)
      await self.engine.dispatch_rollout_requests(fallback_reqs)
    return rehydrated

  async def _dispatch_buffered_prompt(
      self,
      prompt_idx: int,
      prompt_id: Hashable,
      normalized_item: _DispatchedPromptItem,
  ) -> None:
    """Admits and dispatches one buffered unwritten dataset item in order."""
    if await self.dispatch_window.admit(prompt_id, prompt_idx=prompt_idx):
      coordinates = tagging.prompt_coordinates(prompt_idx, self.full_batch_size)
      await self._dispatch_wave([(
          prompt_id,
          coordinates,
          tagging.tag_prompt(normalized_item, coordinates),
      )])
    else:
      self._notify_prompt_finished(prompt_idx)

  async def _maybe_handle_recovered_prompt(
      self,
      prompt_idx: int,
      prompt_id: Hashable,
      normalized_item: _DispatchedPromptItem,
      plan: startup_recovery.StartupRecoveryPlan,
      recovered_prompt_ids: set[str],
      dataset_by_pid: dict[str, tuple[int, _DispatchedPromptItem]],
      pending: list[_PendingPrompt],
  ) -> bool:
    """Handles already-recovered or lazily discovered prompts in main loop."""
    pid_str = str(prompt_id)
    if pid_str in recovered_prompt_ids:
      self.dispatch_window.register_prompt_index(prompt_idx, prompt_id)
      return True
    if pid_str not in plan.prompt_meta:
      return False
    if pending:
      await self._dispatch_wave(pending)
      pending.clear()
    dataset_by_pid[pid_str] = (prompt_idx, normalized_item)
    prompt_texts = dict(plan.prompt_texts)
    late_deferred: list[tuple[str, int, str, dict[str, object], int | None]] = (
        []
    )
    if not await self._dispatch_recovered_prompt(
        pid_str,
        plan,
        rehydrated={},
        dataset_by_pid=dataset_by_pid,
        prompt_texts=prompt_texts,
        defer_complete=set(plan.complete_traj_ids),
        deferred_siblings=late_deferred,
    ):
      self._notify_prompt_finished(prompt_idx)
    elif late_deferred:
      await self._flush_deferred_siblings(
          plan,
          late_deferred,
          prompt_texts,
          dataset_by_pid=dataset_by_pid,
          traj_ids=[tid for _, _, tid, _, _ in late_deferred],
      )
    recovered_prompt_ids.add(pid_str)
    return True

  async def rollout_dispatch_stage(self) -> None:
    """Stage 1A: Dispatches rollout requests across workers asynchronously.

    Ensures that all dataset items carry unique, collision-free `prompt_id`s
    (e.g., `f"prompt_{prompt_idx}"`) before dispatching to the engine layer,
    satisfying the engine's strict `prompt_id` contract.

    Also stamps each prompt's dataset coordinates (`prompt_idx`, `batch_idx`,
    `intra_batch_idx`) into its metadata, where they ride along untouched to the
    queue managers. Consumers that order or account per prompt batch read them;
    nothing upstream of the dispatcher knows dataset position.
    """
    assert self.engine is not None
    if self.dataset is None:
      raise ValueError(
          "StandardRLProgram requires a dataset either at init or in run()."
      )

    pending: list[_PendingPrompt] = []
    normalize = functools.partial(
        _normalize_prompt_item, max_response_length=self.max_response_length
    )
    try:
      dataset_iter = dataset_utils.iter_dataset_async(
          self.dataset,
          skip_count=self.dispatch_window.dataset_skip_count,
          prefetch_size=max(1, self.full_batch_size),
          on_skip=self.on_prompt_finished,
      )
      max_scan = (
          max(
              self.full_batch_size * (self.max_staleness + 2),
              len(self._startup_recovery_plan.prompt_meta) * 2,
          )
          + len(self.dispatch_window.committed_prompt_ids)
          + len(self.dispatch_window.skipped_prompt_ids)
      )
      dataset_by_pid, buffered_items = (
          await startup_recovery.prefetch_recovery_dataset_items(
              self._startup_recovery_plan,
              dataset_iter,
              normalize_fn=normalize,
              max_scan=max_scan,
              skip_count=self.dispatch_window.dataset_skip_count,
          )
      )
      plan = self._startup_recovery_plan
      recovered_prompt_ids, consumed_buffered = (
          await startup_recovery.run_startup_recovery_phases(
              plan=plan,
              prompt_arrival=(self.group_order == GroupOrder.PROMPT_ARRIVAL),
              full_batch_size=self.full_batch_size,
              dataset_by_pid=dataset_by_pid,
              can_admit_fn=lambda: self.dispatch_window.can_admit,
              flush_deferred_fn=functools.partial(
                  self._flush_deferred_siblings,
                  plan,
                  dataset_by_pid=dataset_by_pid,
              ),
              dispatch_prompt_fn=self._dispatch_recovered_prompt,
              buffered_items=buffered_items,
              dispatch_buffered_fn=self._dispatch_buffered_prompt,
          )
      )
      async for (
          prompt_idx,
          prompt_id,
          normalized_item,
      ) in startup_recovery.iter_after_prefetch(
          buffered_items,
          dataset_iter,
          normalize_fn=normalize,
          skip_buffered_indices=consumed_buffered,
      ):
        if await self._maybe_handle_recovered_prompt(
            prompt_idx,
            prompt_id,
            normalized_item,
            plan,
            recovered_prompt_ids,
            dataset_by_pid,
            pending,
        ):
          continue
        # The window can fill while this loop waits for the dataset (starting
        # a weight sync holds back one batch), so flush before `admit()` parks.
        if pending and not self.dispatch_window.can_admit:
          await self._dispatch_wave(pending)
          pending = []
        if await self.dispatch_window.admit(prompt_id, prompt_idx=prompt_idx):
          coordinates = tagging.prompt_coordinates(
              prompt_idx, self.full_batch_size
          )
          pending.append((
              prompt_id,
              coordinates,
              tagging.tag_prompt(normalized_item, coordinates),
          ))
        else:
          self._notify_prompt_finished(prompt_idx)
        # Flush at the wave cap, at prompt-batch boundaries, or whenever the
        # dispatch window is full so pending prompts run before `admit()` parks.
        is_batch_end = (prompt_idx + 1) % self.full_batch_size == 0
        if pending and (
            len(pending) >= _MAX_DISPATCH_BATCH_SIZE
            or is_batch_end
            or not self.dispatch_window.can_admit
        ):
          await self._dispatch_wave(pending)
          pending = []
      if pending:
        await self._dispatch_wave(pending)
    finally:
      self._dispatch_done.set()

  async def polling_stage(self) -> None:
    """Stage 1B: Long-polls completed worker rollout responses into the queue."""
    assert self.engine is not None
    try:
      while not self._dispatch_done.is_set() or self._in_flight_rollouts > 0:
        completed = await self.engine.poll_rollouts()
        if isinstance(completed, list) and completed:
          self._in_flight_rollouts -= len(completed)
          for item in completed:
            await self._enqueue_rollout_item(item)
    finally:
      # NB: We currently assume it's safe to silently drop partial groups upon EOF.
      await self.raw_q.close()

  def _build_scored_item(
      self,
      src_item: datatypes.TrajectoryItem,
      payload: datatypes.RLTrainerPayload,
      reward_val: float,
  ) -> datatypes.TrajectoryItem:
    """Builds a scored TrajectoryItem for telemetry and trajectory logging."""
    src_traj = src_item.traj
    if isinstance(src_traj, dict):
      raw_status = src_traj.get("status") or getattr(src_item, "status", None)
      # The payload owns `routed_experts` and the `[T, k]` Score Centering
      # top-k from here on, which also keeps them out of the trajectory logs.
      src_traj.pop("routed_experts", None)
      src_traj.pop("old_topk_token_ids", None)
      src_traj.pop("old_topk_logprobs", None)
      traj_dict = dict(src_traj)
    elif src_traj is not None:
      raw_status = getattr(src_traj, "status", None) or getattr(
          src_item, "status", None
      )
      traj_dict = src_traj.to_dict() if hasattr(src_traj, "to_dict") else {}
      traj_dict.pop("routed_experts", None)
    else:
      raw_status = getattr(src_item, "status", None)
      traj_dict = {}
    if isinstance(raw_status, datatypes.TrajectoryStatus):
      status = raw_status
    elif isinstance(raw_status, str):
      status = getattr(
          datatypes.TrajectoryStatus,
          raw_status.upper(),
          datatypes.TrajectoryStatus.SUCCEEDED
          if raw_status.upper() in ("COMPLETED", "SUCCESS")
          else datatypes.TrajectoryStatus.RUNNING,
      )
    else:
      status = datatypes.TrajectoryStatus.RUNNING
    metadata = dict(src_item.metadata) if src_item.metadata else {}
    if isinstance(src_item.metadata, dict):
      src_item.metadata.pop("routed_experts", None)
    metadata.pop("routed_experts", None)
    traj_dict["trajectory_reward"] = reward_val
    traj_dict["status"] = status
    traj_dict["conversation_masks"] = payload.completion_mask
    return datatypes.TrajectoryItem(
        prompt_id=src_item.prompt_id,
        group_index=src_item.group_index,
        start_step=0,
        traj=traj_dict,
        is_valid=src_item.is_valid,
        prompt_tokens=getattr(src_item, "prompt_tokens", None),
        completion_tokens=getattr(src_item, "completion_tokens", None),
        action_mask=getattr(src_item, "action_mask", None),
        routed_experts=None,
        routed_experts_ref=None,
        metadata=metadata,
        # TODO: b/552087289 - Replace TrajectoryItem with a compact typed
        # telemetry record (identity + reward + generation facts +
        # RolloutFacts).
    )

  def _critique_group(
      self,
      group: Sequence[datatypes.TrajectoryItem],
      rollout_ready_mono: float | None = None,
  ) -> ScoredGroup | list[float]:
    """Scores a trajectory group and builds its RLTrainerPayloads and ScoredGroup off-loop.

    Args:
      group: Raw trajectory items of one prompt group.
      rollout_ready_mono: Orchestrator monotonic timestamp when the group's
        rollouts became ready, or `None` when unknown.

    Returns:
      The `ScoredGroup`, or the group's per-trajectory rewards when
      `algo_config.drop_zero_variance_groups` is on and the group's rewards tie.
    """
    critique_start = time.monotonic()
    rewards, group_reward_log_metrics = score_group(
        group, reward_manager=self.reward_manager, mode=self.mode
    )
    if (
        self.algo_config.drop_zero_variance_groups
        and advantages_lib.tied_rewards(
            rewards, [item.is_valid for item in group]
        )
    ):
      self._otel_metrics.record_phase_time(
          "critique", time.monotonic() - critique_start
      )
      return rewards
    payloads = payload_builder.create_trainer_payloads(
        group,
        rewards=rewards,
        algo_config=self.algo_config,
    )
    if len(payloads) != len(group):
      raise ValueError(
          f"create_trainer_payloads returned {len(payloads)} payloads"
          f" for a group of {len(group)} items."
      )
    items = [
        self._build_scored_item(src_item, payload, reward_val)
        for src_item, payload, reward_val in zip(group, payloads, rewards)
    ]
    critique_time_s = time.monotonic() - critique_start
    self._otel_metrics.record_phase_time("critique", critique_time_s)
    self._otel_event_logs.record_scored_group(items, rewards)
    return ScoredGroup(
        payloads=tuple(payloads),
        items=tuple(items),
        rewards=tuple(rewards),
        rollout_ready_mono=rollout_ready_mono,
        critique_time_s=critique_time_s,
        reward_log_metrics=group_reward_log_metrics,
    )

  def _record_phase_time(
      self,
      step_times: step_telemetry.StepTimes,
      phase: _StepTimesPhase,
      duration_sec: float,
  ) -> None:
    """Accumulates a `train_stage` phase into both `StepTimes` and OTel."""
    attr = _STEP_TIMES_PHASE_ATTRS[phase]
    setattr(step_times, attr, getattr(step_times, attr) + duration_sec)
    self._otel_metrics.record_phase_time(phase, duration_sec)

  @contextlib.contextmanager
  def _time_phase(
      self,
      step_times: step_telemetry.StepTimes,
      phase: _StepTimesPhase,
  ) -> Iterator[None]:
    """Times a `train_stage` phase on normal exit and records it."""
    # Validate `phase` before entering the timed block so typos fail early.
    _ = _STEP_TIMES_PHASE_ATTRS[phase]
    start = time.monotonic()
    yield
    self._record_phase_time(step_times, phase, time.monotonic() - start)

  def _can_drop_invalid_groups(self) -> bool:
    """Returns whether all-infra-failure groups can be dropped in this mode."""
    return (self.group_order, self.mode) == (
        GroupOrder.TRAJECTORY_COMPLETION,
        Mode.TRAIN,
    )

  def _drop_filtered_group(
      self,
      group: list[datatypes.TrajectoryItem],
      *,
      reason: str,
      rewards: Sequence[float] = (),
  ) -> None:
    """Drops a filtered group so a replacement prompt can be dispatched.

    Frees the group's dispatch slot and staged MoE routing refs via
    `_on_raw_group_filtered`, records per-step counts and tied-group finite
    valid reward totals without retaining `TrajectoryItem`s in RAM, and
    enforces the consecutive-drop circuit breaker.

    Args:
      group: Raw trajectory items of the dropped prompt group.
      reason: One of `otel_events.FILTER_REASON_TIED_REWARDS` or
        `otel_events.FILTER_REASON_INVALID_GROUP`.
      rewards: Per-trajectory rewards aligned with `group` (for tied-reward
        drops).

    Raises:
      RuntimeError: If `algo_config.max_consecutive_filtered_groups` (or
        `_DEFAULT_MAX_CONSECUTIVE_INVALID_GROUPS` for all-invalid drops when
        `None`) is reached.
    """
    is_invalid = reason == otel_events.FILTER_REASON_INVALID_GROUP
    if is_invalid:
      logging.warning(
          "[pipeline] DROP reason=%s prompt_id=%s valid=0/%d",
          reason,
          group[0].prompt_id,
          len(group),
      )
    else:
      logging.info(
          "[pipeline] DROP reason=%s prompt_id=%s", reason, group[0].prompt_id
      )
    self._on_raw_group_filtered(group, filter_reason=reason)
    drops = self._filtered_drops
    drops.groups_by_reason[reason] += 1
    drops.trajectories += len(group)
    if rewards:
      for item, reward in zip(group, rewards, strict=True):
        if item.is_valid and np.isfinite(reward):
          drops.tied_reward_sum += float(reward)
          drops.tied_reward_count += 1
    if self._otel_event_logs.enabled:
      drops.trajectory_ids.extend(
          item.traj_id for item in group if item.traj_id
      )
    drops.consecutive_by_reason[reason] += 1
    tied = drops.consecutive_by_reason[otel_events.FILTER_REASON_TIED_REWARDS]
    invalid = drops.consecutive_by_reason[
        otel_events.FILTER_REASON_INVALID_GROUP
    ]
    limit = self.algo_config.max_consecutive_filtered_groups
    if limit is not None and tied + invalid >= limit:
      if tied > 0 and invalid > 0:
        raise RuntimeError(
            f"Dropped {tied + invalid} filtered groups in a row"
            f" ({tied} zero-variance, {invalid} all-invalid)."
        )
      if invalid > 0:
        raise RuntimeError(
            f"Dropped {limit} all-invalid groups in a row (0 valid"
            " trajectories per group; set"
            " algo_config.max_consecutive_filtered_groups to override)."
        )
      raise RuntimeError(f"Dropped {limit} zero-variance groups in a row.")
    if (
        limit is None
        and is_invalid
        and invalid >= _DEFAULT_MAX_CONSECUTIVE_INVALID_GROUPS
    ):
      if tied > 0:
        raise RuntimeError(
            f"Dropped {_DEFAULT_MAX_CONSECUTIVE_INVALID_GROUPS} all-invalid"
            " groups since last admitted group"
            f" ({tied} zero-variance also dropped; 0 valid trajectories per"
            " invalid group; set algo_config.max_consecutive_filtered_groups"
            " to override)."
        )
      raise RuntimeError(
          f"Dropped {_DEFAULT_MAX_CONSECUTIVE_INVALID_GROUPS} all-invalid"
          " groups in a row (0 valid trajectories per group; set"
          " algo_config.max_consecutive_filtered_groups to override)."
      )

  async def _apply_opd(self, scored_group: ScoredGroup) -> ScoredGroup:
    """Scores a group's unassembled trajectories and fixes its advantages."""
    assert self.opd_config is not None
    # Only padded assembly truncates a trajectory after it was scored. Sequence
    # packing keeps every token and rejects a trajectory over its row budget.
    max_prompt_length = max_response_length = None
    if isinstance(self.assembler, batch_assembly.PaddedBatchAssembler):
      max_prompt_length = self.assembler.max_prompt_length
      max_response_length = self.assembler.max_response_length
    teacher_scorer = None
    if self.opd_config.coefficient > 0:
      teacher_scorer = on_policy.resolve_teacher_scorer(
          scored_group.items, self.teacher_scorers
      )
    updated, metrics = await on_policy.score_and_apply_opd(
        scored_group.payloads,
        opd_config=self.opd_config,
        teacher_scorer=teacher_scorer,
        max_prompt_length=max_prompt_length,
        max_response_length=max_response_length,
    )
    return dataclasses.replace(
        scored_group,
        payloads=tuple(updated),
        reward_log_metrics={**scored_group.reward_log_metrics, **metrics},
    )

  def _log_group_arrived(self, arrival_info: _GroupArrivalInfo) -> None:
    logging.info(
        "[pipeline] ARRIVED prompt_id=%s prompt_idx=%s batch_idx=%s"
        " intra_batch_idx=%s policy_version=%s",
        arrival_info.prompt_id,
        arrival_info.prompt_idx,
        arrival_info.batch_idx,
        arrival_info.intra_batch_idx,
        arrival_info.policy_version,
    )

  async def _critique_groups(
      self,
      *,
      opd_tasks: asyncio.TaskGroup | None = None,
      pending_opd: dict[asyncio.Task[None], ScoredGroup] | None = None,
  ) -> None:
    """Consumes `raw_q`, scores rewards, and enqueues or schedules OPD."""
    while True:
      try:
        timed_group = await self.raw_q.get_timed_group()
        if timed_group is None:
          break
      except Exception:
        if pending_opd is not None:
          for task in list(pending_opd):
            task.cancel()
        break
      group, rollout_ready_mono = timed_group

      if len(group) != self.num_generations:
        raise ValueError(
            f"raw_q returned a group of {len(group)} items; expected"
            f" num_generations={self.num_generations}."
        )

      if self._can_drop_invalid_groups() and all(
          _is_infra_failure(item) for item in group
      ):
        self._drop_filtered_group(
            group, reason=otel_events.FILTER_REASON_INVALID_GROUP
        )
        continue

      scored_group = await asyncio.to_thread(
          self._critique_group, group, rollout_ready_mono
      )
      if not isinstance(scored_group, ScoredGroup):
        self._drop_filtered_group(
            group,
            reason=otel_events.FILTER_REASON_TIED_REWARDS,
            rewards=scored_group,
        )
        continue
      self._notify_group_prompt_finished(group)
      self._filtered_drops.reset_streaks()
      if self._relay is not None:
        self._relay.release_unreferenced_critique_refs(
            group, scored_group.payloads
        )
      arrival_info: _GroupArrivalInfo | None = None
      if group:
        first_meta = group[0].metadata
        arrival_info = _GroupArrivalInfo(
            prompt_id=group[0].prompt_id,
            prompt_idx=first_meta.get("prompt_idx"),
            batch_idx=first_meta.get("batch_idx"),
            intra_batch_idx=first_meta.get("intra_batch_idx"),
            policy_version=_group_latest_policy_version(group),
        )
      del group
      if opd_tasks is not None:
        assert pending_opd is not None

        async def _finish_opd(
            sg: ScoredGroup = scored_group,
            info: _GroupArrivalInfo | None = arrival_info,
        ) -> None:
          updated = await self._apply_opd(sg)
          await self.scored_q.put(updated)
          task = asyncio.current_task()
          assert task is not None
          pending_opd.pop(task, None)
          if info is not None:
            self._log_group_arrived(info)

        # No local cap: OPD requires `max_staleness=0`, so `DispatchWindow`
        # bounds the groups in flight to one batch, and the teacher scorer
        # bounds its own requests.
        try:
          task = opd_tasks.create_task(_finish_opd())
        except BaseException:
          self._on_scored_group_dropped(scored_group)
          raise
        pending_opd[task] = scored_group
        del scored_group
      else:
        try:
          await self.scored_q.put(scored_group)
        except BaseException:
          self._on_scored_group_dropped(scored_group)
          raise
        del scored_group
        if arrival_info is not None:
          self._log_group_arrived(arrival_info)

  async def critique_stage(self) -> None:
    """Stage 2: Scores rewards, PRMs, and reference KL logprobs."""
    assert self.engine is not None
    try:
      if self.opd_config is None:
        await self._critique_groups()
        return
      pending_opd: dict[asyncio.Task[None], ScoredGroup] = {}
      try:
        async with asyncio.TaskGroup() as opd_tasks:
          await self._critique_groups(
              opd_tasks=opd_tasks, pending_opd=pending_opd
          )
      except ExceptionGroup as eg:
        exc = eg.exceptions[0]
        raise exc from exc.__cause__
      finally:
        for dropped in pending_opd.values():
          self._on_scored_group_dropped(dropped)
        pending_opd.clear()
    finally:
      await self.scored_q.close()

  def _log_metric(
      self,
      metric_name: str,
      scalar_value: float | np.ndarray,
      step: int,
      *,
      prefix: str | None = None,
      scalar_sink: dict[str, float] | None = None,
  ) -> None:
    """Logs a scalar metric using RLEngine-compatible '<prefix>/<mode>/<name>' layout."""
    if prefix is None:
      if "/" in metric_name:
        prefix, metric_name = metric_name.split("/", maxsplit=1)
      else:
        prefix = "global"
    bare_prefix = prefix
    if self.metrics_prefix:
      prefix = (
          f"{self.metrics_prefix}/{prefix}" if prefix else self.metrics_prefix
      )
    self.metrics_logger.log(prefix, metric_name, scalar_value, self.mode, step)
    if scalar_sink is not None:
      otel_value = _extract_scalar(scalar_value)
      if otel_value is not None:
        key = f"{bare_prefix}/{metric_name}" if bare_prefix else metric_name
        scalar_sink[key] = otel_value

  async def _drain_filtered_groups(
      self,
  ) -> list[list[datatypes.TrajectoryItem]]:
    """Drains the groups dropped by `raw_q`."""
    return await self.raw_q.get_filtered_groups()

  def _collect_and_log_step_metrics(
      self,
      *,
      all_step_items: Sequence[datatypes.TrajectoryItem],
      step_advantages: Sequence[float] | None = None,
      prompt_lengths: Sequence[int] = (),
      completion_lengths: Sequence[int] = (),
      generation_metrics: Mapping[str, float] | None = None,
      step_result: Any = None,
      trainer_metrics: Any = None,
      num_rollouts: int,
      num_microbatches: int,
      padding_stats: Sequence[batch_assembly.PaddingStats],
      packing_time_sec: float,
      step_time_sec: float,
      consumed_policy_version: int,
      log_step: int,
      sampler_agreement: dict[str, tuple[Any, list[Any]]] | None = None,
      filtered_groups: Sequence[Sequence[datatypes.TrajectoryItem]] = (),
      extra_filtered_groups_count: int = 0,
      extra_filtered_trajectories_count: int = 0,
      tied_dropped_reward_sum: float = 0.0,
      tied_dropped_reward_count: int = 0,
      step_times: step_telemetry.StepTimes | None = None,
      reward_log_metrics: Sequence[RewardLogMetrics] = (),
      trainer_data_waits: Sequence[tuple[float, float | None]] = (),
      scalar_sink: dict[str, float] | None = None,
  ) -> dict[str, Any]:
    """Logs rollout, reward, trainer, and orchestrator metrics.

    TODO: b/552087289 - All metrics in this program are currently aggregated
    and flushed at the trainer's global step T boundary, which relies on an
    ON-POLICY assumption.
    In off-policy / asynchronous RL:
     1. Rollout/critique workers run asynchronously and may produce or buffer
        data across multiple steps; data generated during global step T might
        only be consumed at later steps (T+1, T+2, ...) or discarded.
     2. The batch consumed at step T directly updates the policy to pi_{T+1},
        but logging worker/rollout metrics at step T couples worker generation
        timelines to the trainer clock.
    Future work under b/552087289 will decouple metric logging so workers emit
    their own generation metrics independently (keyed by policy version or
    sample count), rather than forcing all worker metrics into the trainer's
    global step boundary.
    """
    log_metric = (
        functools.partial(self._log_metric, scalar_sink=scalar_sink)
        if scalar_sink is not None
        else self._log_metric
    )
    # --- 1. Rollout metrics & Ingestion Staleness ---
    total_lengths = [
        p_len + c_len
        for p_len, c_len in zip(prompt_lengths, completion_lengths, strict=True)
    ]
    staleness_list: list[float] = []
    version_span_list: list[float] = []
    for item in all_step_items:
      # Invalid items contribute no gradient, so their version is not part of
      # the consumed batch's staleness. A valid item must carry one.
      if not item.is_valid:
        continue
      item_version = trajectory_queue_manager.item_policy_version(item)
      # With `max_staleness == 0` only current-version rollouts are admitted,
      # so staleness is 0 by construction and is not logged. Version span is
      # still logged: in-flight weight updates can raise it without staleness.
      if self.max_staleness > 0:
        staleness_list.append(
            float(max(0, consumed_policy_version - item_version))
        )
      version_span_list.append(
          float(trajectory_queue_manager.item_version_span(item))
      )

    if prompt_lengths:
      log_metric(
          "rollout/prompts/mean_length",
          float(np.mean(prompt_lengths)),
          log_step,
      )
      log_metric(
          "rollout/prompts/max_length",
          float(np.max(prompt_lengths)),
          log_step,
      )
      log_metric(
          "rollout/prompts/min_length",
          float(np.min(prompt_lengths)),
          log_step,
      )
    if completion_lengths:
      log_metric(
          "rollout/completions/mean_length",
          float(np.mean(completion_lengths)),
          log_step,
      )
      log_metric(
          "rollout/completions/max_length",
          float(np.max(completion_lengths)),
          log_step,
      )
      log_metric(
          "rollout/completions/min_length",
          float(np.min(completion_lengths)),
          log_step,
      )
    if total_lengths:
      log_metric(
          "rollout/total_tokens_mean",
          float(np.mean(total_lengths)),
          log_step,
      )
    if staleness_list:
      staleness_stats = {
          "staleness_mean": float(np.mean(staleness_list)),
          "staleness_max": float(np.max(staleness_list)),
          "staleness_min": float(np.min(staleness_list)),
      }
      for tag, val in staleness_stats.items():
        log_metric(f"rollout/{tag}", val, log_step)
    if version_span_list:
      log_metric(
          "rollout/version_span_mean",
          float(np.mean(version_span_list)),
          log_step,
      )
      log_metric(
          "rollout/version_span_max",
          float(np.max(version_span_list)),
          log_step,
      )

    rollout_facts = [
        step_telemetry.RolloutFacts.of(item) for item in all_step_items
    ]
    rollout_health = step_telemetry.rollout_health(rollout_facts)
    for tag, val in rollout_health.metrics.items():
      log_metric(tag, val, log_step)
    slowest = step_telemetry.slowest_rollouts_summary(
        rollout_facts, k=_NUM_SLOWEST_ROLLOUTS_LOGGED
    )
    if slowest is not None:
      logging.info("[rollout] step=%d %s", log_step, slowest)

    # Generation/rollout metrics grouped under rollout/*.
    if generation_metrics:
      for tag, val in generation_metrics.items():
        if tag.startswith("generation/"):
          tag = "rollout/" + tag.removeprefix("generation/")
        log_metric(tag, val, log_step)

    filtered_groups_count = len(filtered_groups) + extra_filtered_groups_count
    filtered_trajectories_count = (
        sum(len(g) for g in filtered_groups) + extra_filtered_trajectories_count
    )
    log_metric(
        "rollout/filtered_groups_count",
        float(filtered_groups_count),
        log_step,
    )
    log_metric(
        "rollout/filtered_trajectories_count",
        float(filtered_trajectories_count),
        log_step,
    )

    # --- 2. Reward Metrics ---
    if all_step_items:
      valid_flags = [item.is_valid for item in all_step_items]
      log_metric(
          "rollout/invalid_trajectory_frac",
          1.0 - float(np.mean(valid_flags)),
          log_step,
      )
    # Reduce each per-trajectory reward manager metric across valid kept
    # trajectories. When `drop_zero_variance_groups=True`, keep `rewards/mean`
    # (and the rest of `rewards/*`) kept-only and log the unfiltered
    # kept+dropped mean under `rewards/unfiltered_mean`.
    reward_metrics_accum: dict[
        str, tuple[RewardLogMetricAggFn, list[np.ndarray]]
    ] = {}
    for group_reward_metrics in reward_log_metrics:
      for name, (value, agg_fn) in group_reward_metrics.items():
        if name not in reward_metrics_accum:
          reward_metrics_accum[name] = (agg_fn, [])
        reward_metrics_accum[name][1].append(np.atleast_1d(value))
    step_reward_metrics: dict[str, float] = {
        name: float(agg_fn(np.concatenate(values)))
        for name, (agg_fn, values) in reward_metrics_accum.items()
    }
    if self.algo_config.drop_zero_variance_groups:
      if tied_dropped_reward_count > 0:
        kept = (
            np.concatenate(reward_metrics_accum["rewards/mean"][1])
            if "rewards/mean" in reward_metrics_accum
            else np.empty(0)
        )
        kept = kept[np.isfinite(kept)]
        step_reward_metrics["rewards/unfiltered_mean"] = (
            float(np.sum(kept)) + tied_dropped_reward_sum
        ) / (kept.size + tied_dropped_reward_count)
      elif "rewards/mean" in step_reward_metrics:
        step_reward_metrics["rewards/unfiltered_mean"] = step_reward_metrics[
            "rewards/mean"
        ]
    for name, val in step_reward_metrics.items():
      log_metric(name, val, log_step)
    # A step whose groups all lack valid trajectories has no reward summary.
    reward_mean, reward_std = (
        (
            step_reward_metrics["rewards/mean"],
            step_reward_metrics["rewards/std"],
        )
        if "rewards/mean" in step_reward_metrics
        else (0.0, 0.0)
    )

    # --- Advantage Metrics ---
    advantage_mean = float(np.mean(step_advantages)) if step_advantages else 0.0
    advantage_std = float(np.std(step_advantages)) if step_advantages else 0.0
    advantage_min = float(np.min(step_advantages)) if step_advantages else 0.0
    advantage_max = float(np.max(step_advantages)) if step_advantages else 0.0
    advantage_abs_mean = (
        float(np.mean(np.abs(step_advantages))) if step_advantages else 0.0
    )
    advantage_nonzero_frac = (
        float(np.mean(np.abs(step_advantages) > 1e-8))
        if step_advantages
        else 0.0
    )
    if step_advantages:
      advantage_stats = {
          "mean": advantage_mean,
          "max": advantage_max,
          "min": advantage_min,
          "std": advantage_std,
          "abs_mean": advantage_abs_mean,
          "nonzero_frac": advantage_nonzero_frac,
      }
      for tag, val in advantage_stats.items():
        log_metric(f"rewards/advantage/{tag}", val, log_step)

    # --- 3. Perf & Orchestrator Metrics ---
    log_metric("perf/global_step_time", float(step_time_sec), log_step)
    orchestrator_stats = {
        "policy_version": float(self.trainer_policy_version),
        "num_rollouts": float(num_rollouts),
        "num_microbatches": float(num_microbatches),
    }
    for tag, val in orchestrator_stats.items():
      log_metric(f"orchestrator/{tag}", val, log_step)
    if step_times is not None:
      for tag, val in dataclasses.asdict(step_times).items():
        log_metric(f"perf/{tag}", val, log_step)
    for tag, val in step_telemetry.aggregate_trainer_data_wait(
        trainer_data_waits
    ).items():
      log_metric(tag, val, log_step)
    if padding_stats:
      for tag, val in batch_assembly.summarize_padding_stats(
          padding_stats
      ).items():
        log_metric(f"efficiency/padding/{tag}", val, log_step)
      packing_stats = {
          "time_sec_total": float(packing_time_sec),
          "time_sec_mean": float(packing_time_sec) / len(padding_stats),
      }
      for tag, val in packing_stats.items():
        log_metric(f"efficiency/packing/{tag}", val, log_step)

    # --- 4. Actor Trainer Metrics ---
    loss_val = None
    perplexity_val = None
    if trainer_metrics is None:
      if isinstance(step_result, dict):
        trainer_metrics = step_result.get("metrics")
      elif step_result is not None:
        trainer_metrics = step_result

    if trainer_metrics is not None:
      scalar_metrics = {}
      weighted_metrics = {}
      aggregation_fns: dict[str, Callable[[Any], Any]] = {}
      if hasattr(trainer_metrics, "scalar_metrics"):
        scalar_metrics.update(trainer_metrics.scalar_metrics or {})
      if hasattr(trainer_metrics, "weighted_metrics"):
        weighted_metrics.update(trainer_metrics.weighted_metrics or {})
      if hasattr(trainer_metrics, "aggregation_fns"):
        aggregation_fns.update(trainer_metrics.aggregation_fns or {})
      if isinstance(trainer_metrics, dict):
        if (
            "scalar_metrics" in trainer_metrics
            or "weighted_metrics" in trainer_metrics
        ):
          scalar_metrics.update(trainer_metrics.get("scalar_metrics") or {})
          weighted_metrics.update(trainer_metrics.get("weighted_metrics") or {})
          aggregation_fns.update(trainer_metrics.get("aggregation_fns") or {})
        else:
          for k, v in trainer_metrics.items():
            if k == "metrics":
              continue
            scalar_metrics[k] = v

      def _reducer(key: str, clean_key: str) -> Callable[[Any], Any]:
        return (
            aggregation_fns.get(key)
            or aggregation_fns.get(clean_key)
            or metrics_logger_lib.default_scalar_reducer(clean_key)
        )

      def _pop_metric(clean_key: str, *dicts: dict[str, Any]) -> float | None:
        for d in dicts:
          for k in (clean_key, f"trainer/{clean_key}", f"actor/{clean_key}"):
            if k in d and (val := d.pop(k)) is not None:
              return _extract_scalar(val, aggregation_fn=_reducer(k, clean_key))
        return None

      def _log_aux(clean_key: str, val: float | None) -> None:
        if val is None:
          return
        prefix = (
            None
            if clean_key.startswith(
                metrics_logger_lib.TOP_LEVEL_METRIC_PREFIXES
            )
            else "actor"
        )
        log_metric(clean_key, val, log_step, prefix=prefix)

      # Loss & Perplexity
      loss_val = _pop_metric("loss", scalar_metrics, weighted_metrics)
      if loss_val is not None:
        log_metric("loss", loss_val, log_step, prefix="actor")
        perplexity_val = float(np.exp(loss_val))
        log_metric("perplexity", perplexity_val, log_step, prefix="actor")

      # Learning Rate & Grad Norm
      for name in ("learning_rate", "grad_norm"):
        if (val := _pop_metric(name, scalar_metrics)) is not None:
          log_metric(name, val, log_step, prefix="actor")

      # Auxiliary weighted metrics
      for k, v in weighted_metrics.items():
        clean_key = k.removeprefix("trainer/").removeprefix("actor/")
        _log_aux(clean_key, _extract_scalar(v))

      # Auxiliary scalar metrics
      for k, v in scalar_metrics.items():
        if k in ("perplexity", "trainer/perplexity", "actor/perplexity"):
          continue
        clean_key = k.removeprefix("trainer/").removeprefix("actor/")
        _log_aux(
            clean_key, _extract_scalar(v, aggregation_fn=_reducer(k, clean_key))
        )

    # --- 5. Sampler/Trainer Agreement Metrics ---
    # Names are already namespaced under ``rollout_corr/*`` by the shared
    # helper; reduce each metric's per-microbatch values with the aggregation fn
    # the helper paired with it.
    if sampler_agreement:
      for name, (agg_fn, values) in sampler_agreement.items():
        if not values:
          continue
        log_metric(name, float(agg_fn(values)), log_step)

    return {
        "reward_mean": reward_mean,
        "reward_std": reward_std,
        "advantage_mean": advantage_mean,
        "advantage_std": advantage_std,
        "loss_val": loss_val,
        "perplexity_val": perplexity_val,
        "filtered_groups_count": filtered_groups_count,
        "filtered_trajectories_count": filtered_trajectories_count,
    }

  async def _apply_sampler_trainer_agreement(
      self,
      batch: datatypes.RLTrainerPayload,
      accumulator: dict[str, tuple[Any, list[Any]]],
  ) -> datatypes.RLTrainerPayload:
    """Records sampler-vs-trainer agreement and feeds IS/RS weights into a batch.

    Recomputes per-token log-probs under the trainer's live (actor) weights and
    compares them against the sampler's recorded ``old_per_token_logps`` to
    quantify sampler-vs-trainer drift, appending the resulting metrics to
    ``accumulator`` (keyed by the shared helper's already-namespaced names).
    When ``sampler_is == "token"`` or ``sampler_rs is not None`` it also writes
    importance-sampling / rejection-sampling weights and overwrites
    ``old_per_token_logps`` with the trainer logps so the policy loss can
    correct for off-policy drift, matching the agentic learner.

    Args:
      batch: The microbatch to score; must carry ``old_per_token_logps``.
      accumulator: Per-step map of metric name -> (agg_fn, values) to extend.

    Returns:
      The batch, marked with ``sampler_agreement_applied=True`` and updated with
      IS/RS weights and trainer logps when configured.
    """
    assert self.engine is not None
    logps_req = datatypes.LogprobsRequest(
        prompt_tokens=batch.prompt_ids,
        completion_tokens=batch.completion_ids,
        temperature=self._rollout_temperature,
        model_role="actor",
        pad_id=self.pad_id,
        eos_id=self.eos_id,
        segment_ids=batch.segment_ids,
        segment_positions=batch.segment_positions,
        # Score under the same replayed routing the loss will use, so the
        # agreement / TIS check compares the sampler against the trainer's
        # actual training forward rather than a freshly re-gated one.
        routed_experts=batch.routed_experts,
        metadata=self._lineage_metadata(batch.metadata),
        token_mask=batch_assembly.batch_token_mask(batch),
    )
    trainer_logps = await self.engine.per_token_logps(
        datatypes.Role.ACTOR, items=logps_req
    )
    trainer_logps = np.asarray(trainer_logps.per_token_logps, dtype=np.float32)
    sa_metrics, sampler_is_weights, filtered_completion_mask = (
        rl_common.sampler_trainer_agreement(
            batch.old_per_token_logps,
            trainer_logps,
            batch.completion_mask,
            sampler_is=self.sampler_is,
            sampler_is_threshold=self.sampler_is_threshold,
            sampler_rs=self.sampler_rs,
            sampler_rs_min=self.sampler_rs_min,
            sampler_rs_max=self.sampler_rs_max,
            seq_logprob_error_threshold=self.seq_logprob_error_threshold,
            segment_ids=batch.segment_ids,
        )
    )
    for name, (value, agg_fn) in sa_metrics.items():
      accumulator.setdefault(name, (agg_fn, []))[1].append(value)

    updates: dict[str, Any] = {"sampler_agreement_applied": True}
    if self.seq_logprob_error_threshold is not None:
      updates["completion_mask"] = filtered_completion_mask
    if sampler_is_weights is not None:
      updates["sampler_is_weights"] = sampler_is_weights
    if (
        self.sampler_is == "token"
        or self.sampler_rs is not None
        or self.seq_logprob_error_threshold is not None
    ):
      updates["old_per_token_logps"] = trainer_logps
    batch = dataclasses.replace(batch, **updates)
    return batch

  def _log_consumed_trajectories(
      self,
      all_step_items: Sequence[datatypes.TrajectoryItem],
      *,
      log_step: int,
      consumed_policy_version: int,
  ) -> None:
    """Persists one row per consumed rollout when trajectory logging is enabled."""
    if self.trajectory_logger is None:
      return
    for item in all_step_items:
      metadata = dict(getattr(item, "metadata", None) or {})
      metadata.pop("routed_experts", None)
      metadata.pop("env_config", None)
      # Logging must never take down a training step, so read defensively
      # rather than reusing the strict `_extract_reward` above.
      traj = dict(getattr(item, "traj", None) or {})
      traj.pop("routed_experts", None)
      status = traj.get("status", None)
      reward = traj.get("trajectory_reward", None)
      if isinstance(status, datatypes.TrajectoryStatus):
        status = status.name
      row = {
          "global_step": log_step,
          "consumed_policy_version": consumed_policy_version,
          "prompt_id": getattr(item, "prompt_id", ""),
          "group_index": getattr(item, "group_index", 0),
          "rollout_policy_version": (
              trajectory_queue_manager.item_policy_version(item)
              if trajectory_queue_manager.has_policy_version(item)
              else None
          ),
          "status": status or "UNKNOWN",
          "reward": float(reward) if reward is not None else None,
          "question": metadata.get("question", ""),
          "prompt": _extract_rollout_prompt(
              metadata, traj.get("conversation_text")
          ),
          "completion": _format_rollout_completion(
              traj.get("conversation_text", "")
          ),
          "gold_answer": metadata.get(
              "gold_answer", metadata.get("answer", "")
          ),
          "prompt_tokens": getattr(item, "prompt_tokens", None),
          "completion_tokens": getattr(item, "completion_tokens", None),
          "metadata": metadata,
          "trajectory": traj,
      }
      self.trajectory_logger.log_item_async(row)

  async def _timed_train_step(
      self, batch: datatypes.RLTrainerPayload, *, apply_optimizer: bool
  ) -> tuple[Any, float, float]:
    """Runs one microbatch's `train_step`; returns (result, start, end).

    Intermediate `train_step` calls (`apply_optimizer=False`) return once
    `fwd_bwd` is dispatched on the Trainer, and up to
    `_MAX_INFLIGHT_TRAIN_STEPS` microbatches may be in flight concurrently so
    the next microbatch's RPC serialization, network transfer, and worker
    deserialization overlap with the current microbatch's Trainer execution.

    Args:
      batch: Microbatch payload for the trainer worker.
      apply_optimizer: Whether to apply the accumulated gradients on this step.

    Returns:
      A `(result, start_time, end_time)` tuple.
    """
    assert self.engine is not None
    start = time.monotonic()
    result = await self.engine.train_step(
        batch,
        role=datatypes.Role.ACTOR,
        accumulate_gradients=True,
        apply_optimizer=apply_optimizer,
    )
    return result, start, time.monotonic()

  async def _iter_group_microbatches(
      self,
      payloads: list[datatypes.RLTrainerPayload] | None,
  ) -> AsyncIterator[tuple[batch_assembly.AssembledBatch, float, float]]:
    """Yields `(microbatch, pack_dt, fetch_dt)` without retaining frame refs."""
    if self._relay is not None:
      async for item in self._relay.iter_planned_microbatches(
          assembler=self.assembler,
          lock=self._assembler_lock,
          payloads=payloads,
      ):
        yield item
      return

    with self._assembler_lock:
      batch_iter = iter(
          self.assembler.flush()
          if payloads is None
          else self.assembler.feed(payloads)
      )
    del payloads
    while True:
      packing_start = time.perf_counter()
      mb = (
          await asyncio.to_thread(
              _next_microbatch, batch_iter, self._assembler_lock
          )
      ).pop()
      pack_dt = time.perf_counter() - packing_start
      if mb is None:
        break
      ready = [mb]
      del mb
      yield ready.pop(), pack_dt, 0.0

  @property
  def trainer_policy_version(self) -> int:
    """Policy version of the weights the trainer holds.

    One ahead of `policy_version`, the version the rollouts serve, while a
    weight sync round is in flight.
    """
    return self.policy_version + int(self._inflight_sync is not None)

  def _commit_completed_sync(self, sync_task: asyncio.Task[int]) -> None:
    """Publishes a committed round: rollout version, then dispatch capacity.

    Also the round's done callback, so the rollouts' new version is dispatched
    on without waiting for the next join. A failed or cancelled round stays
    attached, and the next join raises it.
    """
    if (
        self._inflight_sync is not sync_task
        or sync_task.cancelled()
        or sync_task.exception() is not None
    ):
      return
    self._inflight_sync = None
    new_version = sync_task.result()
    self.policy_version = (
        new_version if new_version is not None else self.policy_version + 1
    )
    self.dispatch_window.release()

  async def _join_inflight_sync(self) -> None:
    """Waits for the in-flight weight sync round, if any, and publishes it."""
    sync_task = self._inflight_sync
    if sync_task is None:
      return
    await sync_task
    self._commit_completed_sync(sync_task)

  async def _start_weight_sync(self) -> None:
    """Starts a weight sync round; returns once the trainer may train again.

    That is when the round reports the trainer's weights staged: the rest of
    it reads only the staged copy. An on-policy program (`max_staleness == 0`)
    has nothing to train on until the rollouts serve the new version, so it
    waits for the commit.
    """
    assert self.engine is not None
    # On-policy the trainer waits for the commit, so no early signal is needed.
    source_prepared = asyncio.Event() if self.max_staleness > 0 else None
    next_version = self.policy_version + 1
    min_retained: int | None = None
    if self._relay is not None:
      min_retained = relay_coordinator.min_retained_policy_version(
          next_version,
          max_staleness=self.max_staleness,
          max_version_span=self.max_version_span,
      )
    sync_task = asyncio.create_task(
        self.engine.sync_weights(
            role=datatypes.Role.ACTOR,
            min_retained_policy_version=min_retained,
            min_policy_version=next_version - self.max_staleness,
            source_prepared=source_prepared,
        )
    )
    # Attached before the first await: the trainer already holds the next
    # version, so the dispatch lag must apply to every admission from here.
    self._inflight_sync = sync_task
    sync_task.add_done_callback(self._commit_completed_sync)
    if source_prepared is not None:
      staged = asyncio.create_task(source_prepared.wait())
      try:
        await asyncio.wait(
            (sync_task, staged), return_when=asyncio.FIRST_COMPLETED
        )
      finally:
        staged.cancel()
    if source_prepared is None or sync_task.done():
      await self._join_inflight_sync()

  async def train_stage(self) -> None:
    """Stage 3: Streaming gradient accumulation with RLTrainerPayloads."""
    assert self.engine is not None

    pending_prep: asyncio.Task[None] | None = None
    pending_trains: collections.deque[
        asyncio.Task[tuple[Any, float, float]]
    ] = collections.deque()
    step_result: Any = None
    step_times = step_telemetry.StepTimes()
    last_train_end_mono = 0.0

    async def _drain_pending_prep() -> None:
      nonlocal pending_prep
      task, pending_prep = pending_prep, None
      if task is not None:
        await task

    async def _next_scored_group() -> ScoredGroup | None:
      # Surface a failed in-flight `pending_prep` or weight sync round while
      # waiting for the next group instead of stalling until that group
      # arrives from `scored_q`.
      get_task = asyncio.ensure_future(self.scored_q.get())
      try:
        while not get_task.done():
          watched = [
              task
              for task in (pending_prep, self._inflight_sync)
              if task is not None
          ]
          if not watched:
            break
          await asyncio.wait(
              (get_task, *watched), return_when=asyncio.FIRST_COMPLETED
          )
          if pending_prep is not None and pending_prep.done():
            await _drain_pending_prep()
          if self._inflight_sync is not None and self._inflight_sync.done():
            await self._join_inflight_sync()
        return await get_task
      finally:
        get_task.cancel()

    async def _await_oldest_train() -> None:
      nonlocal step_result, last_train_end_mono
      if not pending_trains:
        return
      task = pending_trains.popleft()
      step_result, start_mono, end_mono = await task
      effective_start = max(start_mono, last_train_end_mono)
      train_dt = max(0.0, end_mono - effective_start)
      self._record_phase_time(step_times, "policy_training", train_dt)
      last_train_end_mono = max(last_train_end_mono, end_mono)

    async def _drain_pending_trains() -> None:
      while pending_trains:
        await _await_oldest_train()

    try:
      while self.max_steps is None or self._step < self.max_steps:
        current_step = self._step
        step_start_time = time.monotonic()
        step_start_unix_s = time.time()
        step_times = step_telemetry.StepTimes()
        last_train_end_mono = 0.0
        # Latest rollout-ready monotonic time among the groups consumed so far:
        # a micro-batch can only be built once all of them were ready.
        rollout_ready_mono: float | None = None
        minibatch_prep_lags: list[float | None] = []
        trainer_data_waits: list[tuple[float, float | None]] = []
        consumed_policy_version = self.trainer_policy_version

        uncommitted_groups: list[list[datatypes.TrajectoryItem]] = []
        step_reward_log_metrics: list[RewardLogMetrics] = []
        step_result = None
        trainer_metrics = None
        step_sampler_agreement: dict[str, tuple[Any, list[Any]]] = {}
        step_advantages: list[float] = []
        step_prompt_lengths: list[int] = []
        step_completion_lengths: list[int] = []
        num_microbatches = 0
        step_microbatch_ids: list[str] = []
        step_padding_stats: list[batch_assembly.PaddingStats] = []
        step_packing_time_sec = 0.0
        num_rollouts = 0
        all_step_items: list[datatypes.TrajectoryItem] = []
        had_scored_items = False
        groups_consumed = 0
        checkpoint_saved = False
        final_minibatch_completed = False
        drop_snapshot: _FilteredDropSnapshot | None = None

        async def _maybe_save_checkpoint() -> None:
          nonlocal checkpoint_saved
          optimizer_step = self.step + 1
          if (
              isinstance(step_result, dict)
              and step_result.get("train_step") is not None
          ):
            optimizer_step = int(step_result["train_step"])
          with self._time_phase(step_times, "checkpoint"):
            await self.engine.save_checkpoint(
                role=datatypes.Role.ACTOR,
                metadata={
                    "step": optimizer_step,
                    "global_step": self.step + 1,
                    "policy_version": self.trainer_policy_version + 1,
                    "num_rollouts": num_rollouts,
                    "num_microbatches": num_microbatches,
                    **self.dispatch_window.checkpoint_metadata(
                        uncommitted_groups
                    ),
                },
            )
          checkpoint_saved = True

        async def _prepare_and_enqueue_train(
            mb: batch_assembly.AssembledBatch,
            mb_rollout_ready_mono: float | None,
        ) -> None:
          nonlocal num_microbatches
          batch = mb.payload
          batch_lineage_meta = (
              self._lineage_metadata(batch.metadata)
              if isinstance(batch, datatypes.RLTrainerPayload)
              else {}
          )
          batch_lineage = batch_lineage_meta.get("lineage")
          if batch_lineage is not None and batch_lineage.tracking_id:
            step_microbatch_ids.append(batch_lineage.tracking_id)
          if self.algo_config.requires_reference_kl:
            if not isinstance(batch, datatypes.RLTrainerPayload):
              raise TypeError(
                  "Reference KL requires an assembler that returns "
                  "datatypes.RLTrainerPayload microbatches; got "
                  f"{type(batch).__name__}."
              )
            with self._time_phase(step_times, "reference_logps"):
              ref_req = datatypes.LogprobsRequest(
                  request_id="reference_logps",
                  prompt_tokens=batch.prompt_ids,
                  completion_tokens=batch.completion_ids,
                  temperature=self._rollout_temperature,
                  model_role="reference",
                  segment_ids=batch.segment_ids,
                  segment_positions=batch.segment_positions,
                  metadata=batch_lineage_meta,
                  token_mask=batch_assembly.batch_token_mask(batch),
              )
              ref_logps = await self.engine.per_token_logps(
                  datatypes.Role.REFERENCE,
                  items=ref_req,
              )
              del ref_req
            batch = batch_assembly.with_ref_per_token_logps(batch, ref_logps)
          if (
              isinstance(batch, datatypes.RLTrainerPayload)
              and batch.old_per_token_logps is not None
              and self.algo_config.use_rollout_logps
              and not self.can_fuse_agreement_in_loss
          ):
            await _drain_pending_trains()
            with self._time_phase(step_times, "sampler_agreement"):
              batch = await self._apply_sampler_trainer_agreement(
                  batch, step_sampler_agreement
              )

          num_microbatches += 1
          step_padding_stats.append(mb.padding_stats)
          logging.info(
              "Packed %d trajectories into microbatch: %s"
              " (padding_ratio=%.3f, row_imbalance=%.3f)",
              len(mb.trajectory_ids),
              logging_utils.summarize_list(list(mb.trajectory_ids)),
              mb.padding_stats.padding_ratio,
              mb.padding_stats.row_imbalance,
          )
          is_final_batch = mb.is_final_batch
          while pending_trains and (
              pending_trains[0].done()
              or len(pending_trains) >= _MAX_INFLIGHT_TRAIN_STEPS
          ):
            await _await_oldest_train()
          minibatch_prep_lags.append(
              None
              if mb_rollout_ready_mono is None
              else max(0.0, time.monotonic() - mb_rollout_ready_mono)
          )
          pending_trains.append(
              asyncio.create_task(
                  self._timed_train_step(batch, apply_optimizer=is_final_batch)
              )
          )

        while groups_consumed < self.full_batch_size:
          with self._time_phase(step_times, "exposed_generation"):
            scored_group = await _next_scored_group()
          had_scored_items = scored_group is not None
          payloads: list[datatypes.RLTrainerPayload] | None = None
          if scored_group is not None:
            if groups_consumed == 0 and self.on_step_begin:
              self.on_step_begin(current_step)

            self._otel_event_logs.record_scored_group_dequeued(
                scored_group.items, step=current_step
            )
            groups_consumed += 1
            step_times.critique_time += scored_group.critique_time_s
            group_ready_mono = scored_group.rollout_ready_mono
            if group_ready_mono is not None and (
                rollout_ready_mono is None
                or group_ready_mono > rollout_ready_mono
            ):
              rollout_ready_mono = group_ready_mono
            group_items = list(scored_group.items)
            if scored_group.reward_log_metrics:
              step_reward_log_metrics.append(scored_group.reward_log_metrics)
            payloads = []
            for item, payload in zip(
                scored_group.items,
                scored_group.payloads,
                strict=True,
            ):
              advantages = np.asarray(payload.advantages)
              if self.opd_config is not None:
                active_adv = advantages[np.asarray(payload.completion_mask) > 0]
                if active_adv.size > 0:
                  step_advantages.append(float(np.mean(active_adv)))
              elif advantages.size > 0:
                step_advantages.append(float(np.mean(advantages)))
              del advantages
              step_prompt_lengths.append(
                  int(np.count_nonzero(payload.prompt_mask))
              )
              step_completion_lengths.append(
                  int(np.count_nonzero(payload.completion_mask))
              )
              payload = dataclasses.replace(
                  payload,
                  metadata={
                      **payload.metadata,
                      "traj_id": item.traj_id,
                      **self._lineage_metadata(item.metadata),
                  },
              )
              payloads.append(payload)
              del item, payload
            del scored_group
            uncommitted_groups.append(group_items)
            all_step_items.extend(group_items)
            num_rollouts += len(group_items)
            del group_items

          if not had_scored_items or groups_consumed >= self.full_batch_size:
            # Snapshot and reset pre-admission drop stats as soon as batch
            # consumption stops so next-step drops arriving during the final
            # group's training/checkpointing or post-batch drains/weight sync
            # under `max_staleness > 0` are attributed to the next step.
            drop_snapshot = self._filtered_drops.reset_step()

          mb_iter = self._iter_group_microbatches(payloads)
          payloads = None
          async for mb, pack_dt, fetch_dt in mb_iter:
            step_packing_time_sec += pack_dt
            self._otel_metrics.record_phase_time("packing", pack_dt)
            self._record_phase_time(
                step_times, "routed_experts_fetch", fetch_dt
            )
            await _drain_pending_prep()
            is_final_batch = mb.is_final_batch
            if is_final_batch:
              await _prepare_and_enqueue_train(mb, rollout_ready_mono)
              del mb
              await _drain_pending_trains()
              if isinstance(step_result, dict):
                trainer_metrics = step_result.get("metrics")
                if isinstance(trainer_metrics, datatypes.MetricsBuffer):
                  waits = trainer_metrics.microbatch_data_waits
                  if len(waits) == len(minibatch_prep_lags):
                    trainer_data_waits.extend(
                        (idle_s, None if lag_s is None else min(idle_s, lag_s))
                        for idle_s, lag_s in zip(waits, minibatch_prep_lags)
                    )
                  else:
                    trainer_data_waits.extend(
                        (idle_s, None) for idle_s in waits
                    )
              minibatch_prep_lags.clear()
              final_minibatch_completed = True
              # TODO(tunix-dev): Configurable checkpointing frequency. Today we
              # checkpoint at the same frequency as the weight update.
              # Save only at a resumable full-batch boundary. An optimizer step
              # can occur earlier when a full batch contains multiple mini
              # batches, but the dataset resume cursor advances in full batches.
              # TODO(tunix-dev): For now any failures in save_checkpoint will
              # abort the entire program. Make it configurable on whether to
              # fail or continue.
              full_batch_complete = (
                  groups_consumed >= self.full_batch_size
                  or not had_scored_items
              )
              if full_batch_complete:
                await _maybe_save_checkpoint()
            else:
              pending_prep = asyncio.create_task(
                  _prepare_and_enqueue_train(mb, rollout_ready_mono)
              )
              del mb
              await asyncio.sleep(0)
              if pending_prep.done():
                await _drain_pending_prep()

          if not had_scored_items or groups_consumed >= self.full_batch_size:
            break

        if drop_snapshot is None:
          drop_snapshot = self._filtered_drops.reset_step()

        await _drain_pending_prep()
        await _drain_pending_trains()
        if not checkpoint_saved and final_minibatch_completed:
          await _maybe_save_checkpoint()

        if not all_step_items:
          dropped_invalid = drop_snapshot.groups_by_reason.get(
              otel_events.FILTER_REASON_INVALID_GROUP, 0
          )
          dropped_tied = drop_snapshot.groups_by_reason.get(
              otel_events.FILTER_REASON_TIED_REWARDS, 0
          )
          if dropped_invalid or dropped_tied:
            logging.error(
                "Dataset exhausted at step %d before max_steps with 0 committed"
                " groups (dropped %d all-invalid and %d zero-variance groups).",
                current_step,
                dropped_invalid,
                dropped_tied,
            )
          else:
            logging.info(
                "Dataset exhausted at step %d before max_steps.", current_step
            )
          break

        if self._relay is not None:
          await self._relay.flush_releases()

        if self.sync_weights:
          # TODO(tunix-dev): Split into drain/transfer/publish once
          # `sync_weights` reports per-phase times; draining in-flight rollouts
          # can dominate this.
          # Charged here is only the time the trainer is held: the previous
          # round still closing (at most one is in flight) plus this round up
          # to its weights being staged, or to its commit when on-policy.
          with self._time_phase(step_times, "weight_sync"):
            await self._join_inflight_sync()
            await self._start_weight_sync()

        # Before `commit()`, which will eventually take ownership of the groups.
        generation_metrics = _generation_metrics(uncommitted_groups)
        logging.info(
            "[pipeline] COMMIT step=%d batch_idx=%s consumed_version=%d"
            " rollout_versions=%s groups=%s",
            current_step,
            # The trained batch: the cursor lags it while a round is in flight.
            self.dispatch_window.next_batch
            + int(self._inflight_sync is not None),
            consumed_policy_version,
            [_group_latest_policy_version(g) for g in uncommitted_groups if g],
            [
                (g[0].prompt_id, g[0].metadata.get("batch_idx"))
                for g in uncommitted_groups
                if g
            ],
        )
        self.dispatch_window.record_committed_groups(uncommitted_groups)
        self.scored_q.commit(current_step, groups=uncommitted_groups)

        step_time_sec = time.monotonic() - step_start_time
        step_end_unix_s = time.time()
        self._otel_metrics.record_step_duration(step_time_sec)

        tied_dropped_groups_count = drop_snapshot.groups_by_reason.get(
            otel_events.FILTER_REASON_TIED_REWARDS, 0
        )
        invalid_dropped_groups_count = drop_snapshot.groups_by_reason.get(
            otel_events.FILTER_REASON_INVALID_GROUP, 0
        )
        step_scalars: dict[str, float] | None = (
            {} if self._otel_event_logs.enabled else None
        )
        step_log_metric = (
            functools.partial(self._log_metric, scalar_sink=step_scalars)
            if step_scalars is not None
            else self._log_metric
        )
        if self.algo_config.drop_zero_variance_groups:
          step_log_metric(
              "rollout/tied_rewards_dropped_groups_count",
              float(tied_dropped_groups_count),
              current_step,
          )
          if drop_snapshot.tied_reward_count > 0:
            step_log_metric(
                "rollout/tied_rewards_dropped_mean",
                drop_snapshot.tied_reward_sum / drop_snapshot.tied_reward_count,
                current_step,
            )
        if self._can_drop_invalid_groups():
          step_log_metric(
              "rollout/invalid_dropped_groups_count",
              float(invalid_dropped_groups_count),
              current_step,
          )
        filtered_groups = await self._drain_filtered_groups()
        if self._relay is not None:
          await self._relay.flush_releases()
          await self._relay.log_staging_metrics(current_step, step_log_metric)

        metrics_summary = self._collect_and_log_step_metrics(
            all_step_items=all_step_items,
            step_advantages=step_advantages,
            prompt_lengths=step_prompt_lengths,
            completion_lengths=step_completion_lengths,
            generation_metrics=generation_metrics,
            step_result=step_result,
            trainer_metrics=trainer_metrics,
            num_rollouts=num_rollouts,
            num_microbatches=num_microbatches,
            padding_stats=step_padding_stats,
            packing_time_sec=step_packing_time_sec,
            step_time_sec=step_time_sec,
            consumed_policy_version=consumed_policy_version,
            log_step=current_step,
            sampler_agreement=step_sampler_agreement,
            filtered_groups=filtered_groups,
            extra_filtered_groups_count=sum(
                drop_snapshot.groups_by_reason.values()
            ),
            extra_filtered_trajectories_count=drop_snapshot.trajectories,
            tied_dropped_reward_sum=drop_snapshot.tied_reward_sum,
            tied_dropped_reward_count=drop_snapshot.tied_reward_count,
            step_times=step_times,
            reward_log_metrics=step_reward_log_metrics,
            trainer_data_waits=trainer_data_waits,
            scalar_sink=step_scalars,
        )
        if step_scalars is not None:
          filtered_trajectory_ids = [
              item.traj_id
              for item in itertools.chain.from_iterable(filtered_groups)
              if item.traj_id
          ] + drop_snapshot.trajectory_ids
          await self._record_step_completion_events(
              stats=otel_events.StepCommitStats(
                  step=current_step,
                  consumed_policy_version=consumed_policy_version,
                  policy_version=self.trainer_policy_version,
                  num_microbatches=num_microbatches,
                  microbatch_ids=step_microbatch_ids,
                  step_time_sec=step_time_sec,
                  step_start_unix_s=step_start_unix_s,
                  step_end_unix_s=step_end_unix_s,
                  metrics=step_scalars,
              ),
              step_items=all_step_items,
              filtered_trajectory_ids=filtered_trajectory_ids,
          )
        del filtered_groups
        self._log_consumed_trajectories(
            all_step_items,
            log_step=current_step,
            consumed_policy_version=consumed_policy_version,
        )

        self.last_step_result = RLStepResult(
            step=current_step,
            # The version this step produced. The rollouts serve it once the
            # step's sync round commits, which may be after this result.
            policy_version=self.trainer_policy_version,
            num_rollouts=num_rollouts,
            num_microbatches=num_microbatches,
            reward_mean=metrics_summary["reward_mean"],
            reward_std=metrics_summary["reward_std"],
            advantage_mean=metrics_summary["advantage_mean"],
            advantage_std=metrics_summary["advantage_std"],
            train_result=step_result,
        )

        loss_val = metrics_summary["loss_val"]
        perplexity_val = metrics_summary["perplexity_val"]
        if self.mode == Mode.TRAIN:
          logging.info(
              "Train step %d - loss: %s - reward_mean: %.4f - advantage_mean:"
              " %.4f - perplexity: %s - step_time: %.2fs",
              current_step,
              f"{loss_val:.4f}" if loss_val is not None else "N/A",
              metrics_summary["reward_mean"],
              metrics_summary["advantage_mean"],
              f"{perplexity_val:.4f}" if perplexity_val is not None else "N/A",
              step_time_sec,
          )

        if self.on_step_end:
          self.on_step_end(current_step, step_result)
        self._step += 1
        # Strictly after the increment: the dispatcher re-reads
        # `in_flight_prompts` on waking, and waking it on the old step would
        # park it again with no one left to set the event.
        self.dispatch_window.release()
      # The last step's round: the program is not done until the rollouts
      # serve the final weights, and a failure in it must not pass silently.
      await self._join_inflight_sync()
    finally:
      if self._inflight_sync is not None:
        sync_task, self._inflight_sync = self._inflight_sync, None
        sync_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
          await sync_task
      if pending_prep is not None:
        pending_prep.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
          await pending_prep
        pending_prep = None
      for task in pending_trains:
        task.cancel()
      while pending_trains:
        task = pending_trains.popleft()
        with contextlib.suppress(asyncio.CancelledError, Exception):
          await task

  async def run_async(
      self,
      engine: rl_engine_interface.AbstractRLEngine,
      **kwargs: Any,
  ) -> None:
    """Launches all stages concurrently on event loop."""
    del kwargs
    self.engine = engine
    # Must happen before any stage starts: train_stage reads `_step` for its
    # loop bound and rollout_dipatch_stage reads resumed `_step` to skip
    # the dataset prefix the previous run already consumed.
    await self._resume_from_checkpoint()
    logging.info("Starting StandardRLProgram concurrent stages...")

    if self._relay is not None:
      self._relay.bind_engine(
          engine,
          assembler=self.assembler,
          encode_mode=self.algo_config.routed_experts_encode_mode,
          num_experts=self.algo_config.routed_experts_num_experts,
          batch_config=self.batch_config,
          max_staleness=self.max_staleness,
          full_batch_size=self.full_batch_size,
          num_generations=self.num_generations,
      )

    tasks: list[asyncio.Task[Any]] = []
    completed_cleanly = False
    try:
      actor_setup = self._actor_setup()
      extra_kwargs: dict[str, Any] = (
          {"loss_fn": actor_setup.loss_fn}
          if actor_setup.loss_fn is not None
          else {}
      )
      engine.configure_worker(
          role=datatypes.Role.ACTOR,
          algo_config=actor_setup.algo_config,
          assembler=self.assembler,
          pad_id=actor_setup.pad_id,
          eos_id=actor_setup.eos_id,
          **extra_kwargs,
      )

      if self.sync_weights:
        await engine.prepare_rollout_policy(
            role=datatypes.Role.ACTOR,
            sync_weights=True,
            policy_version=self.policy_version,
            min_policy_version=self.policy_version - self.max_staleness,
        )

      await self._plan_startup_recovery()

      train_task = asyncio.create_task(self.train_stage())
      tasks = [
          asyncio.create_task(self.rollout_dispatch_stage()),
          asyncio.create_task(self.polling_stage()),
          asyncio.create_task(self.critique_stage()),
          train_task,
      ]

      pending_tasks = set(tasks)
      try:
        while not train_task.done() and pending_tasks:
          done, pending_tasks = await asyncio.wait(
              pending_tasks, return_when=asyncio.FIRST_COMPLETED, timeout=0.05
          )
          for task in done:
            if task.exception():
              raise task.exception()  # pyrefly: ignore[bad-raise]
        if train_task.exception():
          raise train_task.exception()  # pyrefly: ignore[bad-raise]
        completed_cleanly = True
      except Exception as exc:
        logging.error("Exception in StandardRLProgram execution: %s", exc)
        await self.raw_q.abort(exc)
        await self.scored_q.abort(exc)
        raise
    finally:
      for task in tasks:
        if not task.done():
          task.cancel()
      if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
      with self._assembler_lock:
        self.assembler.reset()
      self._filtered_drops.reset_step()
      self._filtered_drops.reset_streaks()
      if self._relay is not None:
        await self._relay.teardown(suppress_errors=not completed_cleanly)

  def run(
      self,
      engine: rl_engine_interface.AbstractRLEngine,
      **kwargs: Any,
  ) -> None:
    """Synchronous entry point running all stages on an event loop."""
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      loop = None

    def _retrieve_task_exception(t: asyncio.Task[Any]) -> None:
      try:
        t.result()
      except Exception:  # pylint: disable=broad-except
        # Exception is already logged inside run_async, we just need to
        # retrieve it so asyncio doesn't complain about unretrieved exceptions.
        pass

    if loop and loop.is_running():
      self._bg_task = asyncio.create_task(self.run_async(engine, **kwargs))
      self._bg_task.add_done_callback(_retrieve_task_exception)
    else:
      asyncio.run(self.run_async(engine, **kwargs))
