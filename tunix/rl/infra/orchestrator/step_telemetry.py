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
from typing import Any

import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.common import lineage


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
  lineage_ctx: lineage.LineageContext | None = item.metadata.get("lineage")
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


def _completion_tokens(traj: Mapping[str, Any]) -> int | None:
  """Returns generated completion tokens from `traj`, or None when absent."""
  turn_lengths = traj.get("assistant_turn_lengths")
  if turn_lengths is not None:
    return int(sum(turn_lengths))
  masks = traj.get("conversation_masks")
  if masks is not None:
    return int(np.count_nonzero(masks))
  return None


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
    completion_tokens: Total sampled assistant/completion tokens, summed from
      `assistant_turn_lengths` when present or counted from non-zero
      `conversation_masks` otherwise; None when neither is present.
  """

  traj_id: str
  status: str
  num_turns: int | None
  turn_lengths: Sequence[int] | None
  window: RolloutWindow | None
  prompt_id: Hashable | None = None
  task_name: str = ""
  env_time_s: float | None = None
  completion_tokens: int | None = None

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
    lineage_ctx = item.metadata.get("lineage")
    task_name = (
        lineage_ctx.task_name
        if isinstance(lineage_ctx, lineage.LineageContext)
        else ""
    )
    return cls(
        traj_id=item.traj_id,
        prompt_id=item.prompt_id,
        status=traj["status"].name,
        num_turns=_num_turns(traj),
        turn_lengths=traj.get("assistant_turn_lengths"),
        window=_rollout_window(item),
        task_name=task_name,
        env_time_s=_env_time_s(traj),
        completion_tokens=_completion_tokens(traj),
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


@dataclasses.dataclass
class RolloutWorkTotals:
  """Lightweight scalar totals of rollout work for utilization & throughput.

  Accumulates completion tokens, worker execution time, environment time, and
  distinct worker IDs as scalars so dropped zero-variance groups are counted
  without retaining `TrajectoryItem`s in host RAM.

  Attributes:
    completion_tokens: Total assistant/completion tokens generated.
    execution_sec: Sum of worker-side episode execution durations in seconds.
    env_time_sec: Sum of environment (`reset` + `step` + `close`) wall times in
      seconds.
    worker_ids: Distinct rollout `worker_id`s observed in lineage.
  """

  completion_tokens: int = 0
  execution_sec: float = 0.0
  env_time_sec: float = 0.0
  worker_ids: set[str] = dataclasses.field(default_factory=set)

  def _record(
      self,
      completion_tokens: int | None,
      env_time_s: float | None,
      window: RolloutWindow | None,
  ) -> None:
    """Adds one trajectory's tokens, env time, and lineage window."""
    if completion_tokens is not None and completion_tokens > 0:
      self.completion_tokens += completion_tokens
    if env_time_s is not None and env_time_s > 0.0:
      self.env_time_sec += env_time_s
    if window is None:
      return
    self.worker_ids.add(window.worker_id)
    if window.execution_time_s is not None and window.execution_time_s > 0.0:
      self.execution_sec += window.execution_time_s

  def add_items(self, items: Sequence[datatypes.TrajectoryItem]) -> None:
    """Accumulates work totals from raw or scored `TrajectoryItem`s."""
    for item in items:
      traj = item.traj
      tokens = _completion_tokens(traj) if isinstance(traj, Mapping) else None
      env_s = _env_time_s(traj) if isinstance(traj, Mapping) else None
      self._record(tokens, env_s, _rollout_window(item))

  def add_facts(self, facts: Sequence[RolloutFacts]) -> None:
    """Accumulates work totals from already-parsed `RolloutFacts`."""
    for fact in facts:
      self._record(fact.completion_tokens, fact.env_time_s, fact.window)

  def add_totals(self, other: "RolloutWorkTotals") -> None:
    """Merges another `RolloutWorkTotals` into this instance."""
    self.completion_tokens += other.completion_tokens
    self.execution_sec += other.execution_sec
    self.env_time_sec += other.env_time_sec
    self.worker_ids.update(other.worker_ids)


def trainer_utilization_metrics(
    *,
    step_time_sec: float,
    trainer_data_wait_time: float | None = None,
    weight_sync_time: float = 0.0,
    valid_tokens: float | None = None,
    padding_ratio: float | None = None,
) -> dict[str, float]:
  """Computes trainer utilization and throughput metrics for one step.

  Args:
    step_time_sec: Wall-clock duration of the training step in seconds.
    trainer_data_wait_time: Total seconds the trainer waited for data in the
      step (`perf/trainer_data_wait_time`), or None when waits were not
      reported.
    weight_sync_time: Seconds spent in weight sync during the step.
    valid_tokens: Total non-padding tokens processed by the trainer in the step,
      or None when padding stats were not reported.
    padding_ratio: Token-weighted padding fraction in `[0.0, 1.0]`, or None when
      padding stats were not reported.

  Returns:
    Fully-qualified `efficiency/trainer/*` and `perf/trainer/*` metrics:
      * `efficiency/trainer/busy_time_sec`: `max(0, step_time - wait - sync)`.
      * `efficiency/trainer/utilization`: `busy_time / step_time` in `[0, 1]`.
      * `efficiency/trainer/idle_frac`: `wait / step_time` in `[0, 1]`.
      * `efficiency/trainer/effective_utilization`: `utilization * (1 - pad)`.
      * `perf/trainer/throughput_tokens_per_sec`: `valid_tokens / step_time`.
      * `perf/trainer/busy_tokens_per_sec`: `valid_tokens / busy_time`.
    Empty when `step_time_sec <= 0`.
  """
  if step_time_sec <= 0.0:
    return {}
  metrics: dict[str, float] = {}
  if valid_tokens is not None:
    metrics["perf/trainer/throughput_tokens_per_sec"] = (
        valid_tokens / step_time_sec
    )
  if trainer_data_wait_time is None:
    return metrics
  busy_time_sec = max(
      0.0, step_time_sec - trainer_data_wait_time - weight_sync_time
  )
  utilization = min(1.0, max(0.0, busy_time_sec / step_time_sec))
  metrics["efficiency/trainer/busy_time_sec"] = busy_time_sec
  metrics["efficiency/trainer/utilization"] = utilization
  metrics["efficiency/trainer/idle_frac"] = min(
      1.0, max(0.0, trainer_data_wait_time / step_time_sec)
  )
  if padding_ratio is not None:
    metrics["efficiency/trainer/effective_utilization"] = utilization * (
        1.0 - padding_ratio
    )
  if valid_tokens is not None and busy_time_sec > 0.0:
    metrics["perf/trainer/busy_tokens_per_sec"] = valid_tokens / busy_time_sec
  return metrics


def rollout_utilization_metrics(
    *,
    facts: Sequence[RolloutFacts],
    step_time_sec: float,
    num_rollouts: int,
    filtered_trajectories_count: int,
    filtered_groups: Sequence[Sequence[datatypes.TrajectoryItem]] = (),
    tied_dropped_totals: RolloutWorkTotals | None = None,
    active_rollout_replicas: int | None = None,
    fallback_kept_completion_tokens: int = 0,
) -> dict[str, float]:
  """Computes rollout utilization and throughput metrics for one step.

  Includes work from kept rollouts (`facts`), version/queue-filtered groups
  (`filtered_groups`), and tied-reward dropped groups (`tied_dropped_totals`).

  Args:
    facts: Parsed `RolloutFacts` for the step's kept rollouts.
    step_time_sec: Wall-clock duration of the training step in seconds.
    num_rollouts: Number of kept trajectories consumed by the step.
    filtered_trajectories_count: Total filtered + tied-dropped trajectories.
    filtered_groups: Groups filtered by the raw queue during the step.
    tied_dropped_totals: Scalar work totals for zero-variance groups dropped
      during the step.
    active_rollout_replicas: Active rollout worker count reported by the engine;
      falls back to distinct lineage `worker_id` count when None or `<= 0`.
    fallback_kept_completion_tokens: Total kept completion tokens to use when no
      kept `RolloutFacts` carried `assistant_turn_lengths` or
      `conversation_masks`.

  Returns:
    Fully-qualified `perf/rollout/*` and `efficiency/rollout/*` metrics:
      * `perf/rollout/gen_tokens_per_sec`
      * `perf/rollout/gen_tokens_per_sec_per_replica`
      * `efficiency/rollout/kept_trajectory_frac`
      * `efficiency/rollout/env_time_frac`
      * `efficiency/rollout/avg_active_episodes_per_replica`
  """
  totals = RolloutWorkTotals()
  totals.add_facts(facts)
  if (
      all(fact.completion_tokens is None for fact in facts)
      and fallback_kept_completion_tokens > 0
  ):
    totals.completion_tokens += fallback_kept_completion_tokens
  for group in filtered_groups:
    totals.add_items(group)
  if tied_dropped_totals is not None:
    totals.add_totals(tied_dropped_totals)

  replicas = (
      active_rollout_replicas
      if active_rollout_replicas is not None and active_rollout_replicas > 0
      else len(totals.worker_ids)
  )

  metrics: dict[str, float] = {}
  total_trajectories = num_rollouts + filtered_trajectories_count
  if total_trajectories > 0:
    metrics["efficiency/rollout/kept_trajectory_frac"] = (
        num_rollouts / total_trajectories
    )
  if totals.env_time_sec > 0.0 and totals.execution_sec > 0.0:
    metrics["efficiency/rollout/env_time_frac"] = (
        totals.env_time_sec / totals.execution_sec
    )
  if step_time_sec <= 0.0:
    return metrics
  if totals.completion_tokens > 0:
    gen_tps = totals.completion_tokens / step_time_sec
    metrics["perf/rollout/gen_tokens_per_sec"] = gen_tps
    if replicas > 0:
      metrics["perf/rollout/gen_tokens_per_sec_per_replica"] = (
          gen_tps / replicas
      )
  if replicas > 0 and totals.execution_sec > 0.0:
    metrics["efficiency/rollout/avg_active_episodes_per_replica"] = (
        totals.execution_sec / (step_time_sec * replicas)
    )
  return metrics
