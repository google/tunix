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

"""Per-step telemetry for `StandardRLProgram`.

Types and pure functions that turn a train step's phase times and scored
rollouts into the metrics and log lines its train stage emits. None of them
touch the program's state, so they are tested here rather than through a
running program.
"""

import collections
from collections.abc import Hashable, Mapping, Sequence
import dataclasses
from typing import Any, Literal

import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_registry

FilterReason = Literal["version_window", "tied_rewards"]
FILTER_REASON_VERSION_WINDOW: FilterReason = "version_window"
FILTER_REASON_TIED_REWARDS: FilterReason = "tied_rewards"
FILTER_REASONS: frozenset[str] = frozenset(
    (FILTER_REASON_VERSION_WINDOW, FILTER_REASON_TIED_REWARDS)
)

# Shared with `rl_program._collect_and_log_step_metrics`'s
# `advantage_nonzero_frac` threshold so `zero_advantage` token counts stay
# consistent with W&B scalars despite float32 rounding noise around zero.
ZERO_ADVANTAGE_ATOL = 1e-8


@dataclasses.dataclass(kw_only=True)
class StepTimes:
  """Seconds the train stage waited on each phase, logged as `perf/*`.

  `exposed_generation_time`, `policy_training_time` and `weight_sync_time`
  match the MLPerf branch so dashboards compare across branches. Each is how
  long the orchestrator awaited that phase, not how long its work ran. The
  trainer answers `train_step` once its programs are dispatched (JAX runs them
  asynchronously), so device time lands in whichever later call first blocks
  on the trainer's results: with `PeftTrainerV2`, `TrainerWorker.update` at the
  end of `train_step(..., apply_optimizer=True)` (it flushes and reads the
  step's losses and gradient norm), counted in `policy_training_time`, or the
  actor logprob pass of a standalone sampler
  agreement check. Training that runs while the stage waits for scored groups
  or packs is hidden behind that waiting and packing, and `save_checkpoint`
  and `sync_weights` absorb training only when nothing before them blocked.
  So the phase split shows where the orchestrator waited, not where the
  device spent its time. The phases need not add up to `step_time_sec`: a
  microbatch's `train_step` keeps running in the background while the next
  microbatch is packed, reference-scored or awaited, and packing
  (`efficiency/packing/*`), committing and metric logging belong to no phase.
  Times are wall clock on the event loop, so they also absorb any stall from
  other stages sharing it.

  Attributes:
    exposed_generation_time: Waiting for scored rollout groups.
    policy_training_time: Union of (possibly overlapping) microbatch
      `train_step` intervals, each instant counted once (including `update` and
      metric flush on the final microbatch).
    reference_logps_time: Reference-model logprob passes for the KL penalty.
    sampler_agreement_time: `StandardRLProgram`'s standalone sampler-agreement
      pass, which computes trainer logprobs to compare with the sampler's.
    checkpoint_time: The `save_checkpoint` call. With async checkpointing that
      is only its blocking part (waiting out a previous save, copying the state
      off device); the write itself runs in the background, uncounted. About 0
      on steps the save policy skips.
    weight_sync_time: Syncing the new policy to the rollout workers.
    routed_experts_fetch_time: Pulling staged MoE `routed_experts` arrays from
      rollout workers prior to microbatch packing.
    critique_time: Sum of off-loop `_critique_group` durations across groups
      consumed in the step.
  """

  exposed_generation_time: float = 0.0
  policy_training_time: float = 0.0
  reference_logps_time: float = 0.0
  sampler_agreement_time: float = 0.0
  checkpoint_time: float = 0.0
  weight_sync_time: float = 0.0
  routed_experts_fetch_time: float = 0.0
  critique_time: float = 0.0


def aggregate_trainer_data_wait(
    waits: Sequence[tuple[float, float | None]],
) -> dict[str, float]:
  """Sums a step's `(wait_sec, data_plane_sec)` pairs into `perf/` metrics.

  Args:
    waits: `(wait_sec, data_plane_sec)` per micro-batch, in execution order.

  Returns:
    The step's trainer data wait: total, first micro-batch, later micro-batches
    and the longest single wait. When every micro-batch reports its data-plane
    part, also the split of the total into rollout and data plane. Note that
    `perf/trainer_data_wait_data_plane` covers all post-rollout orchestrator
    work before trainer dispatch (including exposed `Role.REFERENCE` KL scoring,
    which is logged separately as `perf/reference_logps_time`). Empty when
    `waits` is empty.
  """
  if not waits:
    return {}
  wait_secs = [wait_sec for wait_sec, _ in waits]
  total = sum(wait_secs)
  metrics = {
      "perf/trainer_data_wait_time": total,
      "perf/trainer_data_wait_first_mb": wait_secs[0],
      "perf/trainer_data_wait_intra_step": sum(wait_secs[1:]),
      "perf/trainer_data_wait_max": max(wait_secs),
  }
  data_plane_secs = [dp for _, dp in waits if dp is not None]
  if len(data_plane_secs) == len(waits):
    data_plane = sum(data_plane_secs)
    metrics["perf/trainer_data_wait_data_plane"] = data_plane
    metrics["perf/trainer_data_wait_rollout"] = total - data_plane
  return metrics


@dataclasses.dataclass(frozen=True, kw_only=True)
class RolloutWindow:
  """Dispatch, receive, and finish times of a rollout, and its worker.

  Attributes:
    dispatch_time_s: Unix time of the rollout's `engine.dispatch` event.
    finish_time_s: Unix time of its last `worker.rollout` event.
    worker_id: The rollout worker that handed the trajectory back.
    received_time_s: Unix time of its last `worker.received` event from
      `worker_id`, or None when not stamped.
    execution_time_s: Worker-side episode execution duration in seconds, or None
      when not stamped.
    batch_idx: Prompt cohort index from `engine.dispatch` or item metadata, or
      None when untagged.
  """

  dispatch_time_s: float
  finish_time_s: float
  worker_id: str
  received_time_s: float | None = None
  execution_time_s: float | None = None
  batch_idx: int | None = None

  @property
  def duration_s(self) -> float:
    """Seconds from dispatch to finish, including cross-host clock skew."""
    return self.finish_time_s - self.dispatch_time_s


def _rollout_window(item: datatypes.TrajectoryItem) -> RolloutWindow | None:
  """Reads a rollout's dispatch, received, and finish times from its lineage.

  `DistributedRLEngine` records `engine.dispatch` when it builds the request,
  the rollout worker records `worker.received` when `generate()` receives the
  request, and records `worker.rollout` when it hands the finished trajectory
  back. `dispatch_time_s` and `received_time_s` / `finish_time_s` come from
  different hosts' clocks, so `duration_s` and dispatch delay include their
  skew; `received_time_s` and `finish_time_s` share the winning worker's clock,
  and `execution_time_s` (when stamped by the worker) measures episode execution
  on the worker's own monotonic clock.

  Args:
    item: A scored rollout.

  Returns:
    The rollout's window, or None when it carries no lineage or either
    `engine.dispatch` or `worker.rollout` is missing.
  """
  lineage_ctx = lineage.extract_lineage(item.metadata)
  if lineage_ctx is None:
    return None
  dispatched = [
      event
      for event in lineage_ctx.events
      if event.component == "engine.dispatch"
  ]
  finished = [
      event
      for event in lineage_ctx.events
      if event.component == "worker.rollout"
  ]
  if not dispatched or not finished:
    return None
  dispatch_attrs = dispatched[0].attributes
  finish_attrs = finished[-1].attributes
  worker_id = str(finish_attrs["worker_id"])
  received = [
      event
      for event in lineage_ctx.events
      if event.component == "worker.received"
      and event.attributes.get("worker_id") is not None
      and str(event.attributes["worker_id"]) == worker_id
  ]
  raw_exec = finish_attrs.get("execution_time_s")
  raw_batch_idx = dispatch_attrs.get("batch_idx")
  if raw_batch_idx is None:
    raw_batch_idx = item.metadata.get("batch_idx")
  return RolloutWindow(
      dispatch_time_s=dispatched[0].timestamp_s,
      finish_time_s=finished[-1].timestamp_s,
      worker_id=worker_id,
      received_time_s=received[-1].timestamp_s if received else None,
      execution_time_s=float(raw_exec) if raw_exec is not None else None,
      batch_idx=int(raw_batch_idx) if raw_batch_idx is not None else None,
  )


def _env_time_s(traj: Mapping[str, Any]) -> float | None:
  """Sums `reset_latency`, `step_latency`, and `close_latency` from `env_time`."""
  env_time = traj.get("env_time")
  if env_time is None:
    return None
  return float(
      env_time["reset_latency"]
      + sum(env_time["step_latency"])
      + env_time["close_latency"]
  )


def _num_turns(traj: Mapping[str, Any]) -> int | None:
  """Counts the assistant turns in a Token-mode rollout's message list.

  Args:
    traj: A scored rollout's trajectory dict.

  Returns:
    The number of assistant messages in `conversation_text`, or None when the
    rollout carries no message list.
  """
  conversation = traj.get("conversation_text")
  if conversation is None:
    return None
  return sum(1 for message in conversation if message["role"] == "assistant")


@dataclasses.dataclass(frozen=True, kw_only=True)
class RolloutFacts:
  """What one scored rollout contributes to its step's telemetry.

  Read once per rollout, so the health metrics and the slowest-rollouts line
  share the lineage scan and turn count.

  Attributes:
    traj_id: The rollout's trajectory id.
    prompt_id: The prompt identifier grouping rollouts in a GRPO cohort.
    status: Name of the `TrajectoryStatus` the rollout ended in.
    num_turns: Assistant turns in `conversation_text`, or None without one.
    turn_lengths: Tokens sampled per assistant turn, from the
      `assistant_turn_lengths` the rollout collector records, or None without
      them. They do not depend on the training mask, so rollouts that were
      masked out still have them.
    window: Dispatch and finish times from lineage, or None without them.
    task_name: Semantic task name from lineage, or `""` when unset.
    env_time_s: Total environment interaction wall time (`reset` + `step` +
      `close`) in seconds, or None without `env_time`.
  """

  traj_id: str
  status: str
  num_turns: int | None
  turn_lengths: Sequence[int] | None
  window: RolloutWindow | None
  prompt_id: Hashable | None = None
  task_name: str = ""
  env_time_s: float | None = None

  @classmethod
  def of(cls, item: datatypes.TrajectoryItem) -> "RolloutFacts":
    """Reads the facts off a rollout as `critique_stage` emits it.

    Engine error placeholders carry no conversation and lineage is optional
    telemetry, so those facts may be None; a missing input is never read as
    zero.

    Args:
      item: A scored rollout.

    Returns:
      The rollout's facts.

    Raises:
      KeyError: If the rollout has no `status`, which `critique_stage` always
        sets.
    """
    traj = item.traj
    lineage_ctx = lineage.extract_lineage(item.metadata)
    task_name = lineage_ctx.task_name if lineage_ctx is not None else ""
    return cls(
        traj_id=item.traj_id,
        prompt_id=item.prompt_id,
        status=traj["status"].name,
        num_turns=_num_turns(traj),
        turn_lengths=traj.get("assistant_turn_lengths"),
        window=_rollout_window(item),
        task_name=task_name,
        env_time_s=_env_time_s(traj),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class RolloutHealth:
  """A step's rollout status, turn and latency metrics.

  Attributes:
    metrics: Fully-qualified metric name to step value; see `rollout_health`.
    status_counts: Rollouts per `TrajectoryStatus` name, every status listed in
      enum order, zeros included.
  """

  metrics: dict[str, float]
  status_counts: dict[str, int]


def _add_percentiles(
    metrics: dict[str, float],
    prefix: str,
    values: Sequence[float | int] | np.ndarray,
    *,
    include_mean: bool = False,
) -> None:
  """Records `prefix/{mean,p99,max}` summary statistics into `metrics`."""
  if len(values) == 0:
    return
  if include_mean:
    metrics[f"{prefix}/mean"] = float(np.mean(values))
  metrics[f"{prefix}/p99"] = float(np.percentile(values, 99))
  metrics[f"{prefix}/max"] = float(np.max(values))


def rollout_health(facts: Sequence[RolloutFacts]) -> RolloutHealth:
  """Computes the step's rollout status, turn and latency metrics.

  Covers the rollouts the step consumed; filtered groups are not included.

    * `rollout/status/<status>_frac`: share of rollouts that ended in each
      terminal `TrajectoryStatus`, all reported every step so dashboard series
      stay continuous. RUNNING is not reported: `critique_stage` maps a missing
      or unrecognized producer status to it, so the reported shares sum to
      less than 1 only when the producer misbehaves.
    * `rollout/num_turns_{mean,max}`: assistant turns per rollout, counted in
      `conversation_text`.
    * `rollout/turn_length/{mean,p99,max}`: tokens sampled per assistant
      turn, pooled over the step.
    * `rollout/env_time_sec/{mean,p99,max}`: environment (`reset` +
      `step` + `close`) wall time per rollout.
    * `rollout/duration_sec/{p99,max}`: seconds from the engine
      building a rollout's request to its worker handing the trajectory back,
      as the orchestrator sees it: queueing before the worker starts, pauses
      for weight sync and clock skew between hosts are all included.
      `rollout/execution_sec/{p99,max}` is the worker-side episode
      execution duration,
      `rollout/dispatch_delay_sec/{p99,max}` is `max(0, received_time_s
      - dispatch_time_s)`, capturing transport transit and any pre-reroute wait
      time on failed attempts before the winning worker received the request,
      and `rollout/worker_queue_wait_sec/{p99,max}` is
      `max(0, (finish_time_s - received_time_s) - execution_sec)` measured on
      the winning worker's clock (`duration ≈ dispatch_delay +
      worker_queue_wait + execution`). `rollout/tail_sec` is the slowest
      rollout's duration minus the median duration,
      `rollout/batch_wall_sec` is the maximum cohort span from first dispatch
      to last finish within each `batch_idx` cohort, and
      `rollout/group_straggler_sec/{mean,p99,max}` is the first-to-last
      finish span (`max(finish_time_s) - min(finish_time_s)`) within each
      `(batch_idx, prompt_id)` group with `> 1` rollout (including cross-host
      clock skew when a prompt group is striped across multiple rollout
      workers).

  The turn and duration families skip rollouts that lack their inputs and are
  omitted when no rollout has them.

  Args:
    facts: The step's scored rollouts, read with `RolloutFacts.of`.

  Returns:
    The metrics, and the rollout count per status they were derived from.
  """
  status_counts = {status.name: 0 for status in datatypes.TrajectoryStatus}
  turns: list[int] = []
  turn_lengths: list[int] = []
  windows: list[RolloutWindow] = []
  env_times: list[float] = []
  by_prompt: collections.defaultdict[
      tuple[int | None, Hashable], list[RolloutWindow]
  ] = collections.defaultdict(list)
  for fact in facts:
    status_counts[fact.status] += 1
    if fact.num_turns is not None:
      turns.append(fact.num_turns)
    if fact.turn_lengths is not None:
      turn_lengths.extend(fact.turn_lengths)
    if fact.window is not None:
      windows.append(fact.window)
      if fact.prompt_id not in (None, ""):
        by_prompt[(fact.window.batch_idx, fact.prompt_id)].append(fact.window)
    if fact.env_time_s is not None:
      env_times.append(fact.env_time_s)

  metrics: dict[str, float] = {}
  if facts:
    for name, count in status_counts.items():
      if name == datatypes.TrajectoryStatus.RUNNING.name:
        continue
      metrics[f"rollout/status/{name.lower()}_frac"] = count / len(facts)
  if turns:
    metrics["rollout/num_turns_mean"] = float(np.mean(turns))
    metrics["rollout/num_turns_max"] = float(np.max(turns))
  _add_percentiles(
      metrics, "rollout/turn_length", turn_lengths, include_mean=True
  )
  _add_percentiles(
      metrics, "rollout/env_time_sec", env_times, include_mean=True
  )
  if windows:
    durations = np.array([window.duration_s for window in windows])
    _add_percentiles(metrics, "rollout/duration_sec", durations)
    metrics["rollout/tail_sec"] = float(
        np.max(durations) - np.median(durations)
    )
    cohorts: collections.defaultdict[int | None, list[RolloutWindow]] = (
        collections.defaultdict(list)
    )
    for window in windows:
      cohorts[window.batch_idx].append(window)
    metrics["rollout/batch_wall_sec"] = float(
        max(
            max(w.finish_time_s for w in cohort)
            - min(w.dispatch_time_s for w in cohort)
            for cohort in cohorts.values()
        )
    )
    group_lags = [
        max(w.finish_time_s for w in grp) - min(w.finish_time_s for w in grp)
        for grp in by_prompt.values()
        if len(grp) > 1
    ]
    _add_percentiles(
        metrics,
        "rollout/group_straggler_sec",
        group_lags,
        include_mean=True,
    )
    dispatch_delays = [
        max(0.0, window.received_time_s - window.dispatch_time_s)
        for window in windows
        if window.received_time_s is not None
    ]
    _add_percentiles(metrics, "rollout/dispatch_delay_sec", dispatch_delays)
    exec_durations = [
        window.execution_time_s
        for window in windows
        if window.execution_time_s is not None
    ]
    _add_percentiles(metrics, "rollout/execution_sec", exec_durations)
    worker_queue_waits = [
        max(
            0.0,
            (window.finish_time_s - window.received_time_s)
            - window.execution_time_s,
        )
        for window in windows
        if window.received_time_s is not None
        and window.execution_time_s is not None
    ]
    _add_percentiles(
        metrics, "rollout/worker_queue_wait_sec", worker_queue_waits
    )
  return RolloutHealth(metrics=metrics, status_counts=status_counts)


def slowest_rollouts_summary(
    facts: Sequence[RolloutFacts], k: int
) -> str | None:
  """Describes the `k` rollouts that took longest from dispatch to finish.

  Args:
    facts: The step's scored rollouts, read with `RolloutFacts.of`.
    k: How many rollouts to describe.

  Returns:
    A one-line summary, or None when no rollout carries lineage.
  """
  timed: list[tuple[RolloutWindow, RolloutFacts]] = []
  for fact in facts:
    if fact.window is not None:
      timed.append((fact.window, fact))
  if not timed:
    return None
  timed.sort(key=lambda pair: pair[0].duration_s, reverse=True)
  described = []
  for window, fact in timed[:k]:
    fields = [
        fact.traj_id,
        f"dur={window.duration_s:.1f}s",
    ]
    if window.execution_time_s is not None:
      fields.append(f"exec={window.execution_time_s:.1f}s")
    if fact.env_time_s is not None:
      fields.append(f"env={fact.env_time_s:.1f}s")
    fields.append(f"status={fact.status}")
    if fact.num_turns is not None:
      fields.append(f"turns={fact.num_turns}")
    if fact.turn_lengths:
      fields.append(f"max_turn_length={max(fact.turn_lengths)}")
    fields.append(f"worker={window.worker_id}")
    described.append(" ".join(fields))
  return f"slowest {len(described)} of {len(timed)}: " + " | ".join(described)


def sampled_tokens(item: datatypes.TrajectoryItem) -> int | None:
  """Returns how many completion tokens `item` sampled, if recorded."""
  if not isinstance(item.traj, Mapping):
    return None
  turn_lengths = item.traj.get("assistant_turn_lengths")
  return None if turn_lengths is None else int(sum(turn_lengths))


def _check_loss_tokens(
    item: datatypes.TrajectoryItem,
    loss_tokens: int,
    sampled: int,
    mask_name: str,
) -> int:
  """Raises `ValueError` when masked-in loss tokens exceed `sampled_tokens`."""
  if loss_tokens > sampled:
    raise ValueError(
        f"{item.traj_id}: {mask_name} has {loss_tokens} nonzero tokens,"
        f" exceeding sampled_tokens {sampled}."
    )
  return loss_tokens


def _scored_item_loss_and_effective(
    item: datatypes.TrajectoryItem,
    payload: datatypes.RLTrainerPayload,
) -> tuple[int, int]:
  """Returns `(loss_tokens, effective_tokens)` for a valid scored item."""
  loss_mask = np.asarray(payload.completion_mask) != 0
  advantages = np.asarray(payload.advantages, dtype=np.float32)
  if advantages.size == 1:
    advantages = advantages.reshape(())
  elif advantages.shape != loss_mask.shape:
    raise ValueError(
        f"{item.traj_id}: advantages shape {advantages.shape} must be scalar"
        f" or match completion_mask shape {loss_mask.shape}."
    )
  loss_tokens = int(np.count_nonzero(loss_mask))
  eff = int(
      np.count_nonzero(loss_mask & (np.abs(advantages) > ZERO_ADVANTAGE_ATOL))
  )
  return loss_tokens, eff


def _non_empty(
    counts: Mapping[otel_registry.TokenFate, int],
) -> dict[otel_registry.TokenFate, int]:
  """Drops zero-count entries so fate dicts stay sparse."""
  return {fate: count for fate, count in counts.items() if count}


def classify_scored_goodput(
    items: Sequence[datatypes.TrajectoryItem],
    payloads: Sequence[datatypes.RLTrainerPayload],
) -> tuple[
    dict[otel_registry.TokenFate, int], dict[otel_registry.TokenFate, int]
]:
  """Partitions critique-time scored tokens and trajectories by fate in one pass.

  Runs at critique time (or after OPD), before downstream batch-assembly
  truncation or post-critique loss masking.

  Args:
    items: Trajectory items in the scored prompt group.
    payloads: Corresponding trainer payloads with completion masks and
      advantages.

  Returns:
    A `(token_fates, trajectory_fates)` tuple of non-zero counts keyed by
    `otel_registry.TokenFate`.
  """
  tok_eff = tok_zero = tok_masked = tok_invalid = 0
  trajs: dict[otel_registry.TokenFate, int] = {}
  for item, payload in zip(items, payloads, strict=True):
    sampled = sampled_tokens(item)
    # Only trajectories with invalid status (`FAILED`, `TIMEOUT`,
    # `ENV_TIMEOUT`, `CANCELLED`) count as `invalid`. Valid-status rollouts
    # masked out by `overlong_filter=True` flow through `completion_mask` (all
    # zeros) so their tokens and trajectory land in `loss_masked`.
    if item.has_invalid_status:
      trajs["invalid"] = trajs.get("invalid", 0) + 1
      tok_invalid += sampled or 0
      continue
    loss_tokens, eff = _scored_item_loss_and_effective(item, payload)
    if loss_tokens == 0:
      traj_fate: otel_registry.TokenFate = "loss_masked"
    elif eff == 0:
      traj_fate = "zero_advantage"
    else:
      traj_fate = "effective"
    trajs[traj_fate] = trajs.get(traj_fate, 0) + 1
    if sampled is not None:
      loss_tokens = _check_loss_tokens(
          item, loss_tokens, sampled, "completion_mask"
      )
      tok_eff += eff
      tok_zero += loss_tokens - eff
      tok_masked += sampled - loss_tokens
  return (
      _non_empty({
          "effective": tok_eff,
          "zero_advantage": tok_zero,
          "loss_masked": tok_masked,
          "invalid": tok_invalid,
      }),
      trajs,
  )


def _tied_item_loss_tokens(item: datatypes.TrajectoryItem) -> int | None:
  """Returns nonzero `conversation_masks` count for a tied item, or `None`."""
  if not item.is_valid:
    return 0
  masks = item.traj.get("conversation_masks")
  return (
      None if masks is None else int(np.count_nonzero(np.asarray(masks) != 0))
  )


def filtered_goodput(
    group: Sequence[datatypes.TrajectoryItem],
    *,
    filter_reason: FilterReason = FILTER_REASON_VERSION_WINDOW,
) -> tuple[
    dict[otel_registry.TokenFate, int], dict[otel_registry.TokenFate, int]
]:
  """Maps dropped-group tokens and trajectories to critique-time goodput fates."""
  if filter_reason not in FILTER_REASONS:
    raise ValueError(f"Unknown filter_reason {filter_reason!r}.")
  if filter_reason == FILTER_REASON_VERSION_WINDOW:
    tok_total = sum(sampled_tokens(item) or 0 for item in group)
    return (
        _non_empty({"filtered": tok_total}),
        _non_empty({"filtered": len(group)}),
    )
  tok_invalid = tok_masked = tok_zero = 0
  traj_invalid = traj_masked = traj_zero = 0
  for item in group:
    count = sampled_tokens(item)
    if item.has_invalid_status:
      traj_invalid += 1
      tok_invalid += count or 0
      continue
    loss_tokens = _tied_item_loss_tokens(item)
    if loss_tokens == 0:
      # Valid-status rollouts with zeroed `conversation_masks` (e.g.
      # `overlong_filter=True` or explicit `is_valid=True` with zero masks)
      # are masked out rather than zero-advantage.
      traj_masked += 1
      tok_masked += count or 0
      continue
    traj_zero += 1
    if count is None:
      continue
    if loss_tokens is None:
      tok_zero += count
    else:
      loss_tokens = _check_loss_tokens(
          item, loss_tokens, count, "conversation_masks"
      )
      tok_zero += loss_tokens
      tok_masked += count - loss_tokens
  return (
      _non_empty({
          "zero_advantage": tok_zero,
          "loss_masked": tok_masked,
          "invalid": tok_invalid,
      }),
      _non_empty({
          "zero_advantage": traj_zero,
          "loss_masked": traj_masked,
          "invalid": traj_invalid,
      }),
  )


def rollout_duration_segments(
    items: Sequence[datatypes.TrajectoryItem],
) -> list[tuple[otel_registry.RolloutDurationSegment, float]]:
  """Extracts group-level `(segment, duration_sec)` samples for one group."""
  windows = [
      window for item in items if (window := _rollout_window(item)) is not None
  ]
  if not windows:
    return []
  finish_times = [w.finish_time_s for w in windows]
  # `dispatch_time_s` (Orchestrator host) and `finish_time_s` (RolloutWorker
  # host) come from distinct wall clocks; clamping at 0.0 prevents small NTP
  # skew from producing negative histogram observations.
  group_e2e = max(
      0.0,
      max(finish_times) - min(w.dispatch_time_s for w in windows),
  )
  segments: list[tuple[otel_registry.RolloutDurationSegment, float]] = [
      ("group_e2e", group_e2e)
  ]
  if len(finish_times) >= 2:
    segments.append(("group_straggler", max(finish_times) - min(finish_times)))
  return segments
