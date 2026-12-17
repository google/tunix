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

"""Pluggable closed-loop autoscaler simulator and candidate KEDA policies.

Provides a deterministic, tick-driven closed-loop autoscaler harness for Phase 3
policy evaluation on top of `SimulatedElasticCluster` (or any
`ElasticClusterActuator`):
  - `MinimalKedaPolicy`: Baseline wait-plus-utilization rules without boot-lag,
    stall-attribution, KV-headroom, Floor Guard, or hung-worker protections.
  - `GuardedKedaPolicy`: Full Phase 3a candidate policy enforcing Step-0
    scale-in lock, duplicate-boot guard, orchestrator-authoritative active
    counts, absent-metric hold, sync-valley sliding window, `N - 1` KV headroom,
    cold-sandbox and weight-sync pause vetoes, Floor Guard (`delta_T < G_min`
    latch + 50% demand-surge reset), hung-sampler replacement veto, and
    off-policy stale-drop scale-out/shrink-veto rules.
  - `SimulatedAutoscaler`: Tick-driven controller supporting live cap edits,
    operator pause/resume, Kueue preemption/quota restoration, and a structured
    `PolicyScorecard`.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any, Literal, Protocol

from tunix.rl import rl_program
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.infra.orchestrator import worker_registry
from tunix.tests.rl import simulated_elastic_cluster as sim_lib

AutoscalerAction = Literal["hold", "scale_out", "scale_in", "replace"]


def _validate_int(value: object, *, name: str, min_value: int) -> int:
  """Validates `value` is a non-bool integer >= `min_value`."""
  if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
    raise ValueError(f"{name} must be an int >= {min_value}, got {value!r}.")
  return value


def _validate_finite_float(
    value: object,
    *,
    name: str,
    min_value: float,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
  """Validates `value` is a finite number within `[min_value, max_value]`."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"{name} must be a finite float, got {value!r}.")
  fval = float(value)
  below_min = fval <= min_value if strict_min else fval < min_value
  if not math.isfinite(fval) or below_min:
    op = ">" if strict_min else ">="
    raise ValueError(
        f"{name} must be finite and {op} {min_value}, got {value!r}."
    )
  if max_value is not None and fval > max_value:
    raise ValueError(
        f"{name} must be finite and <= {max_value}, got {value!r}."
    )
  return fval


@dataclasses.dataclass(frozen=True)
class AutoscalerBounds:
  """Inclusive `[min_replicas, max_replicas]` autoscaling bounds."""

  min_replicas: int = 1
  max_replicas: int = 4

  def __post_init__(self) -> None:
    lo = _validate_int(self.min_replicas, name="min_replicas", min_value=1)
    hi = _validate_int(self.max_replicas, name="max_replicas", min_value=lo)
    object.__setattr__(self, "min_replicas", lo)
    object.__setattr__(self, "max_replicas", hi)


@dataclasses.dataclass(frozen=True)
class AutoscalerConfig:
  """Policy thresholds and stabilization windows shared across policies."""

  bounds: AutoscalerBounds = dataclasses.field(default_factory=AutoscalerBounds)
  scale_out_idle_threshold_s: float = 3.0
  scale_out_kv_threshold: float = 0.70
  scale_in_kv_headroom_threshold: float = 0.70
  scale_in_idle_threshold_s: float = 0.5
  scale_in_max_sampling_per_worker: float = 0.5
  scale_in_stabilization_ticks: int = 3
  scale_out_cooldown_ticks: int = 1
  scale_in_cooldown_ticks: int = 2
  valley_window_ticks: int = 3
  floor_guard_min_gain_ratio: float = 0.10
  floor_guard_surge_ratio: float = 0.50
  hung_decode_stall_ticks: int = 2
  stale_drop_trigger_delta: int = 1

  def __post_init__(self) -> None:
    if not isinstance(self.bounds, AutoscalerBounds):
      raise TypeError(
          f"bounds must be AutoscalerBounds, got {type(self.bounds).__name__}."
      )
    _validate_finite_float(
        self.scale_out_idle_threshold_s,
        name="scale_out_idle_threshold_s",
        min_value=0.0,
    )
    _validate_finite_float(
        self.scale_out_kv_threshold,
        name="scale_out_kv_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    _validate_finite_float(
        self.scale_in_kv_headroom_threshold,
        name="scale_in_kv_headroom_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    _validate_finite_float(
        self.scale_in_idle_threshold_s,
        name="scale_in_idle_threshold_s",
        min_value=0.0,
    )
    _validate_finite_float(
        self.scale_in_max_sampling_per_worker,
        name="scale_in_max_sampling_per_worker",
        min_value=0.0,
    )
    _validate_int(
        self.scale_in_stabilization_ticks,
        name="scale_in_stabilization_ticks",
        min_value=1,
    )
    _validate_int(
        self.scale_out_cooldown_ticks,
        name="scale_out_cooldown_ticks",
        min_value=0,
    )
    _validate_int(
        self.scale_in_cooldown_ticks,
        name="scale_in_cooldown_ticks",
        min_value=0,
    )
    _validate_int(
        self.valley_window_ticks, name="valley_window_ticks", min_value=1
    )
    _validate_finite_float(
        self.floor_guard_min_gain_ratio,
        name="floor_guard_min_gain_ratio",
        min_value=0.0,
        max_value=1.0,
    )
    _validate_finite_float(
        self.floor_guard_surge_ratio,
        name="floor_guard_surge_ratio",
        min_value=0.0,
        strict_min=True,
    )
    _validate_int(
        self.hung_decode_stall_ticks,
        name="hung_decode_stall_ticks",
        min_value=1,
    )
    _validate_int(
        self.stale_drop_trigger_delta,
        name="stale_drop_trigger_delta",
        min_value=1,
    )


@dataclasses.dataclass(frozen=True)
class WorkerObservation:
  """Per-worker OTel metric observation for one autoscaler tick."""

  worker_id: str
  sampling: float = 0.0
  env: float = 0.0
  paused: float = 0.0
  vllm_running: float | None = None
  vllm_waiting: float | None = None
  kv_usage: float | None = None
  decode_tokens: float | None = None
  is_stale_series: bool = False


@dataclasses.dataclass(frozen=True)
class AutoscalerObservation:
  """Cluster-wide observation consumed by an `AutoscalerPolicy` on one tick."""

  tick: int
  now_s: float
  active_workers: int
  registered_workers: int = 0
  pending_weight_sync_workers: int = 0
  training_step: int = 0
  last_step_duration_s: float | None = None
  trainer_warmup_idle_s: float | None = None
  trainer_steady_idle_s: float | None = None
  workers: tuple[WorkerObservation, ...] = ()
  active_worker_ids: tuple[str, ...] = ()
  skipped_prompt_count: int = 0
  metrics_absent: bool = False

  @property
  def joining_workers(self) -> int:
    return self.registered_workers + self.pending_weight_sync_workers

  @property
  def live_workers(self) -> tuple[WorkerObservation, ...]:
    """Worker observations belonging to currently active workers (non-stale)."""
    if self.active_worker_ids:
      active_set = set(self.active_worker_ids)
      return tuple(
          w
          for w in self.workers
          if not w.is_stale_series and w.worker_id in active_set
      )
    return tuple(w for w in self.workers if not w.is_stale_series)

  @property
  def observed_worker_count(self) -> int:
    """Count of worker series visible in Prometheus (including stale series)."""
    return len(self.workers)

  @property
  def trainer_idle_s(self) -> float:
    """Current live trainer idle seconds across warmup or steady phase."""
    if self.trainer_steady_idle_s is not None:
      return self.trainer_steady_idle_s
    if self.trainer_warmup_idle_s is not None:
      return self.trainer_warmup_idle_s
    return 0.0

  @property
  def total_sampling(self) -> float:
    return sum(w.sampling for w in self.live_workers)

  @property
  def total_env(self) -> float:
    return sum(w.env for w in self.live_workers)

  @property
  def total_paused(self) -> float:
    return sum(w.paused for w in self.live_workers)

  @property
  def total_vllm_waiting(self) -> float:
    return sum(
        w.vllm_waiting for w in self.live_workers if w.vllm_waiting is not None
    )

  @property
  def raw_total_sampling(self) -> float:
    return sum(w.sampling for w in self.workers)

  @property
  def raw_total_vllm_waiting(self) -> float:
    return sum(
        w.vllm_waiting for w in self.workers if w.vllm_waiting is not None
    )

  @property
  def avg_kv_usage(self) -> float | None:
    kvs = [w.kv_usage for w in self.live_workers if w.kv_usage is not None]
    return sum(kvs) / len(kvs) if kvs else None

  @property
  def max_kv_usage(self) -> float | None:
    kvs = [w.kv_usage for w in self.live_workers if w.kv_usage is not None]
    return max(kvs) if kvs else None

  @property
  def raw_avg_kv_usage(self) -> float | None:
    kvs = [w.kv_usage for w in self.workers if w.kv_usage is not None]
    return sum(kvs) / len(kvs) if kvs else None


@dataclasses.dataclass(frozen=True)
class AutoscalerDecision:
  """Single-tick decision emitted by an `AutoscalerPolicy`."""

  action: AutoscalerAction
  target_replicas: int
  reason: str
  veto: str | None = None
  victim_worker_id: str | None = None


@dataclasses.dataclass(frozen=True)
class PolicyScorecard:
  """Quantitative summary of a closed-loop autoscaler simulation run."""

  ticks: int
  scale_out_count: int
  scale_in_count: int
  replace_count: int
  veto_counts: Mapping[str, int]
  wasted_boots: int
  thrash_count: int
  simulated_chip_steps: float
  trainer_idle_ticks: int
  trainer_idle_share: float
  decisions: tuple[AutoscalerDecision, ...]


class AutoscalerPolicy(Protocol):
  """Pluggable policy interface evaluated once per autoscaler tick."""

  def evaluate(
      self, obs: AutoscalerObservation, bounds: AutoscalerBounds
  ) -> AutoscalerDecision:
    ...

  def on_scale_event(self, event: str) -> None:
    ...


class ElasticClusterActuator(Protocol):
  """Cluster observation and actuation seam used by `SimulatedAutoscaler`."""

  def read_observation(
      self, *, tick: int, now_s: float
  ) -> AutoscalerObservation:
    ...

  def actuate_scale_out(self) -> str:
    ...

  def actuate_scale_in(self, worker_id: str | None = None) -> str:
    ...

  def actuate_replace(self, worker_id: str) -> str:
    ...


def _is_cold_sandbox_stall(
    obs: AutoscalerObservation, config: AutoscalerConfig
) -> bool:
  """Returns True when workers are stalled behind external env resets/steps."""
  return (
      obs.total_env > 0.0
      and obs.total_env > obs.total_sampling
      and obs.total_vllm_waiting == 0.0
      and (
          obs.max_kv_usage is None
          or obs.max_kv_usage < config.scale_out_kv_threshold
      )
  )


def _is_weight_sync_pause(obs: AutoscalerObservation) -> bool:
  """Returns True when inflight rollouts are paused solely for weight sync."""
  return obs.total_paused > 0.0 and obs.total_sampling == 0.0


def find_scale_out_veto(
    obs: AutoscalerObservation,
    config: AutoscalerConfig,
    *,
    floor_guard_latched: bool,
    stale_drop_pressure: bool,
) -> tuple[str, str] | None:
  """Returns `(reason, veto)` when a safety guard vetoes scale-out."""
  if obs.joining_workers > 0:
    return ("joining_workers_in_progress", "joining_in_progress")
  if stale_drop_pressure:
    return None
  if _is_weight_sync_pause(obs):
    return ("weight_sync_pause_veto", "weight_sync_pause")
  if _is_cold_sandbox_stall(obs, config):
    return ("cold_sandbox_env_stall_veto", "cold_sandbox_stall")
  if floor_guard_latched:
    return ("floor_guard_latched_veto", "floor_guard_latched")
  return None


class _HungWorkerDetector:
  """Tracks per-worker consecutive ticks with active sampling and 0 decode delta."""

  def __init__(self, stall_ticks: int) -> None:
    self._stall_ticks = _validate_int(
        stall_ticks, name="stall_ticks", min_value=1
    )
    self._last_tokens: dict[str, float] = {}
    self._stall_streaks: dict[str, int] = {}

  def update(self, obs: AutoscalerObservation) -> list[str]:
    """Updates stall streaks from `obs.live_workers` and returns hung worker IDs."""
    live_ids: set[str] = set()
    hung: list[str] = []
    for w in obs.live_workers:
      live_ids.add(w.worker_id)
      if w.sampling < 1.0 or w.decode_tokens is None:
        self._stall_streaks[w.worker_id] = 0
        if w.decode_tokens is not None:
          self._last_tokens[w.worker_id] = w.decode_tokens
        continue
      prev = self._last_tokens.get(w.worker_id)
      if prev is not None and w.decode_tokens <= prev:
        streak = self._stall_streaks.get(w.worker_id, 0) + 1
      else:
        # First tick observing 0 tokens on an active sampler counts as tick 1
        # of a zero-token stall if decode_tokens == 0.0; positive token counts
        # start their flat streak on the following non-advancing tick.
        streak = 1 if prev is None and w.decode_tokens == 0.0 else 0
      self._stall_streaks[w.worker_id] = streak
      self._last_tokens[w.worker_id] = w.decode_tokens
      if streak >= self._stall_ticks:
        hung.append(w.worker_id)
    for stale_wid in list(self._last_tokens):
      if stale_wid not in live_ids:
        self._last_tokens.pop(stale_wid, None)
        self._stall_streaks.pop(stale_wid, None)
    return sorted(hung)

  def reset_worker(self, worker_id: str) -> None:
    self._last_tokens.pop(worker_id, None)
    self._stall_streaks.pop(worker_id, None)


class _FloorGuardTracker:
  """Shared Floor Guard (`delta_T / T_prev < G_min`) latch and surge reset."""

  def __init__(self, *, min_gain_ratio: float, surge_ratio: float) -> None:
    self._min_gain_ratio = min_gain_ratio
    self._surge_ratio = surge_ratio
    self._last_step_seen = 0
    self._last_step_duration_s: float | None = None
    self._pending_eval: tuple[int, float] | None = None
    self._latched = False
    self._demand_baseline = 0.0

  @property
  def latched(self) -> bool:
    return self._latched

  def reset(self) -> None:
    self._latched = False
    self._pending_eval = None

  def record_scale_out(self, target_replicas: int) -> None:
    if (
        self._last_step_duration_s is not None
        and self._last_step_duration_s > 0.0
    ):
      self._pending_eval = (target_replicas, self._last_step_duration_s)

  def update(self, obs: AutoscalerObservation) -> None:
    """Evaluates step-duration gain after scale-out and demand-surge reset."""
    current_demand = obs.total_sampling + obs.total_vllm_waiting
    if self._latched:
      surge_threshold = max(
          1.0, self._demand_baseline * (1.0 + self._surge_ratio)
      )
      if current_demand >= surge_threshold:
        self._latched = False
        self._pending_eval = None

    if (
        obs.last_step_duration_s is not None
        and obs.training_step > self._last_step_seen
    ):
      self._last_step_seen = obs.training_step
      if self._pending_eval is not None:
        target_n, t_before = self._pending_eval
        if obs.active_workers >= target_n and t_before > 0.0:
          gain = (t_before - obs.last_step_duration_s) / t_before
          if gain < self._min_gain_ratio:
            self._latched = True
            self._demand_baseline = max(1.0, current_demand)
          self._pending_eval = None
      self._last_step_duration_s = obs.last_step_duration_s


class _ClusterSignalAudit:
  """Tracks hung samplers, Floor Guard state, and stale-drop deltas."""

  def __init__(self, config: AutoscalerConfig) -> None:
    self._hung = _HungWorkerDetector(config.hung_decode_stall_ticks)
    self._floor = _FloorGuardTracker(
        min_gain_ratio=config.floor_guard_min_gain_ratio,
        surge_ratio=config.floor_guard_surge_ratio,
    )
    self._prev_skipped_prompts: int | None = None

  @property
  def floor_guard_latched(self) -> bool:
    return self._floor.latched

  def update(self, obs: AutoscalerObservation) -> tuple[list[str], int]:
    """Updates floor/hung state and returns `(hung_workers, skipped_delta)`."""
    self._floor.update(obs)
    hung_workers = self._hung.update(obs)
    skipped_delta = (
        0
        if self._prev_skipped_prompts is None
        else max(0, obs.skipped_prompt_count - self._prev_skipped_prompts)
    )
    self._prev_skipped_prompts = obs.skipped_prompt_count
    return hung_workers, skipped_delta

  def record_scale_out(self, target_replicas: int) -> None:
    self._floor.record_scale_out(target_replicas)

  def reset_floor_guard(self) -> None:
    self._floor.reset()

  def reset_hung_worker(self, worker_id: str) -> None:
    self._hung.reset_worker(worker_id)


class MinimalKedaPolicy:
  """Naive baseline KEDA policy using raw Prometheus metrics without guards.

  Intentionally omits duplicate-boot, Prometheus staleness, Step-0 lock,
  cold-sandbox, weight-sync pause, KV-headroom, Floor Guard, hung-sampler, and
  stale-drop protections so Phase 3a benchmarks quantify the value of each
  guard in `GuardedKedaPolicy`.
  """

  def __init__(self, config: AutoscalerConfig | None = None) -> None:
    self.config = config if config is not None else AutoscalerConfig()

  def on_scale_event(self, event: str) -> None:
    del event

  def evaluate(
      self, obs: AutoscalerObservation, bounds: AutoscalerBounds
  ) -> AutoscalerDecision:
    """Evaluates naive raw-metric rules without Phase 3a safety guards."""
    # Minimal baseline naively treats visible Prometheus worker series as live
    # replicas when present, falling back to active_workers when none exist.
    current = (
        obs.observed_worker_count
        if obs.observed_worker_count > 0
        else obs.active_workers
    )
    if current < bounds.min_replicas:
      return AutoscalerDecision(
          action="scale_out",
          target_replicas=min(bounds.max_replicas, current + 1),
          reason="minimal_below_min_replicas",
      )
    if current > bounds.max_replicas:
      return AutoscalerDecision(
          action="scale_in",
          target_replicas=max(bounds.min_replicas, current - 1),
          reason="minimal_above_max_replicas",
      )
    raw_kv = obs.raw_avg_kv_usage
    scale_out_pressure = (
        obs.trainer_idle_s >= self.config.scale_out_idle_threshold_s
        or obs.raw_total_vllm_waiting > 0.0
        or (raw_kv is not None and raw_kv >= self.config.scale_out_kv_threshold)
    )
    if scale_out_pressure and current < bounds.max_replicas:
      return AutoscalerDecision(
          action="scale_out",
          target_replicas=current + 1,
          reason="minimal_pressure_scale_out",
      )
    if (
        obs.raw_total_sampling == 0.0
        and obs.raw_total_vllm_waiting == 0.0
        and obs.trainer_idle_s <= self.config.scale_in_idle_threshold_s
        and current > bounds.min_replicas
    ):
      return AutoscalerDecision(
          action="scale_in",
          target_replicas=current - 1,
          reason="minimal_zero_load_scale_in",
      )
    return AutoscalerDecision(
        action="hold",
        target_replicas=current,
        reason="minimal_hold",
    )


class GuardedKedaPolicy:
  """Phase 3a guarded KEDA autoscaling policy.

  Enforces all Phase 3a safety and stability guards:
    - Orchestrator-authoritative active count (immune to Prometheus stale-series
      masking).
    - Absent-metric hold.
    - Joining-worker duplicate-boot guard (`registered + pending_weight_sync`).
    - Step-0 scale-in lock (allows warmup scale-out, locks shrink until Step 0
      commits).
    - Hung-sampler evict-not-scale-out veto (`sampling >= 1` with flat
      `decode_tokens` replaces the hung worker instead of scaling out).
    - Non-TPU stall vetoes (cold sandbox `env` stall and weight-sync `paused`).
    - Floor Guard (`delta_T_step / T_prev < G_min` latches further scale-out;
      resets on scale-in or `>= 50%` demand surge).
    - Off-policy stale-drop trigger and shrink veto (`skipped_prompt_count`
      growth).
    - Sliding-window inflight valley guard (`partial_rollout=False` sync
      valleys) and `N - 1` long-context KV headroom shrink veto.
    - Sequential 1-replica-at-a-time scale-in with stabilization and cooldowns.
  """

  def __init__(self, config: AutoscalerConfig | None = None) -> None:
    self.config = config if config is not None else AutoscalerConfig()
    self._audit = _ClusterSignalAudit(self.config)
    self._sampling_window: collections.deque[float] = collections.deque(
        maxlen=self.config.valley_window_ticks
    )
    self._low_load_streak = 0
    self._last_scale_out_tick: int | None = None
    self._last_scale_in_tick: int | None = None
    self._stale_drop_hold_remaining = 0

  @property
  def floor_guard_latched(self) -> bool:
    return self._audit.floor_guard_latched

  def on_scale_event(self, event: str) -> None:
    if event in ("scale_in", "kueue_preempt"):
      self._audit.reset_floor_guard()
      self._low_load_streak = 0

  def _hold(
      self,
      reason: str,
      *,
      target_replicas: int,
      veto: str | None = None,
  ) -> AutoscalerDecision:
    self._low_load_streak = 0
    return AutoscalerDecision(
        action="hold",
        target_replicas=target_replicas,
        reason=reason,
        veto=veto,
    )

  def _evaluate_scale_out(
      self,
      obs: AutoscalerObservation,
      bounds: AutoscalerBounds,
      *,
      stale_drop_pressure: bool,
  ) -> AutoscalerDecision:
    """Evaluates scale-out vetoes, cooldowns, and Floor Guard tracking."""
    active = obs.active_workers
    total_planned = active + obs.joining_workers
    veto_hit = find_scale_out_veto(
        obs,
        self.config,
        floor_guard_latched=self._audit.floor_guard_latched,
        stale_drop_pressure=stale_drop_pressure,
    )
    if veto_hit is not None:
      reason, veto = veto_hit
      target = (
          total_planned if veto == "joining_in_progress" else active
      )
      return self._hold(reason, target_replicas=target, veto=veto)
    if total_planned >= bounds.max_replicas:
      return self._hold(
          (
              "stale_drop_at_max_replicas"
              if stale_drop_pressure
              else "at_max_replicas"
          ),
          target_replicas=total_planned,
          veto="stale_drop_shrink_veto" if stale_drop_pressure else None,
      )
    if (
        self.config.scale_out_cooldown_ticks > 0
        and self._last_scale_out_tick is not None
        and (obs.tick - self._last_scale_out_tick)
        <= self.config.scale_out_cooldown_ticks
    ):
      return self._hold(
          "scale_out_cooldown",
          target_replicas=total_planned,
          veto="stale_drop_shrink_veto" if stale_drop_pressure else None,
      )
    self._low_load_streak = 0
    target = total_planned + 1
    self._audit.record_scale_out(target)
    self._last_scale_out_tick = obs.tick
    if stale_drop_pressure:
      reason = "stale_drop_scale_out"
    elif obs.training_step < 1 and obs.trainer_warmup_idle_s is not None:
      reason = "warmup_idle_scale_out"
    else:
      reason = "pressure_scale_out"
    return AutoscalerDecision(
        action="scale_out",
        target_replicas=target,
        reason=reason,
    )

  def _evaluate_scale_in(
      self,
      obs: AutoscalerObservation,
      bounds: AutoscalerBounds,
      *,
      avg_kv: float | None,
      stale_drop_hold_active: bool,
  ) -> AutoscalerDecision:
    """Evaluates scale-in eligibility, safety vetoes, and stabilization."""
    active = obs.active_workers
    total_planned = active + obs.joining_workers
    if active <= bounds.min_replicas:
      return self._hold("at_min_replicas", target_replicas=active)
    if obs.joining_workers > 0:
      return self._hold(
          "joining_workers_in_progress",
          target_replicas=total_planned,
          veto="joining_in_progress",
      )
    if obs.training_step < 1:
      return self._hold(
          "step0_scale_in_locked",
          target_replicas=active,
          veto="step0_scale_in_lock",
      )
    if stale_drop_hold_active:
      return self._hold(
          "stale_drop_shrink_veto",
          target_replicas=active,
          veto="stale_drop_shrink_veto",
      )

    # Low-load check: trainer idle low, no waiting queue, and per-worker active
    # sampling at or below `scale_in_max_sampling_per_worker`.
    low_idle = obs.trainer_idle_s <= self.config.scale_in_idle_threshold_s
    low_sampling = (
        obs.total_sampling
        <= float(active) * self.config.scale_in_max_sampling_per_worker
    )
    if not low_idle or obs.total_vllm_waiting > 0.0 or not low_sampling:
      return self._hold("steady_healthy", target_replicas=active)

    # Sync-valley sliding window guard (`partial_rollout=False` brief valleys).
    if obs.total_paused > 0.0 or (
        obs.total_sampling == 0.0
        and max(self._sampling_window, default=0.0) > 0.0
    ):
      return self._hold(
          "sync_valley_window_veto",
          target_replicas=active,
          veto="sync_valley_window",
      )

    # Long-context `N - 1` KV headroom safety check.
    if active > 1 and avg_kv is not None:
      projected_kv = (active * avg_kv) / float(active - 1)
      if projected_kv > self.config.scale_in_kv_headroom_threshold:
        return self._hold(
            "kv_headroom_n_minus_1_veto",
            target_replicas=active,
            veto="kv_headroom_n_minus_1",
        )

    # Require sustained low load before sequential scale-in (-1 at a time).
    self._low_load_streak += 1
    if self._low_load_streak < self.config.scale_in_stabilization_ticks:
      return AutoscalerDecision(
          action="hold",
          target_replicas=active,
          reason="scale_in_stabilizing",
      )
    if (
        self.config.scale_in_cooldown_ticks > 0
        and self._last_scale_in_tick is not None
        and (obs.tick - self._last_scale_in_tick)
        <= self.config.scale_in_cooldown_ticks
    ):
      return AutoscalerDecision(
          action="hold",
          target_replicas=active,
          reason="scale_in_cooldown",
      )
    self._low_load_streak = 0
    self._last_scale_in_tick = obs.tick
    self.on_scale_event("scale_in")
    return AutoscalerDecision(
        action="scale_in",
        target_replicas=active - 1,
        reason="sustained_low_load_scale_in",
    )

  def evaluate(
      self, obs: AutoscalerObservation, bounds: AutoscalerBounds
  ) -> AutoscalerDecision:
    """Evaluates all Phase 3a guards and returns one tick's scaling decision."""
    active = obs.active_workers
    total_planned = active + obs.joining_workers

    if obs.metrics_absent:
      return self._hold(
          "absent_metrics_hold",
          target_replicas=total_planned,
          veto="absent_metrics",
      )

    hung_workers, skipped_delta = self._audit.update(obs)
    self._sampling_window.append(obs.total_sampling)

    stale_drop_pressure = skipped_delta >= self.config.stale_drop_trigger_delta
    stale_drop_hold_active = self._stale_drop_hold_remaining > 0
    if stale_drop_pressure:
      self._stale_drop_hold_remaining = self.config.scale_in_stabilization_ticks
    elif self._stale_drop_hold_remaining > 0:
      self._stale_drop_hold_remaining -= 1

    # 1. Hard bounds enforcement using orchestrator-authoritative active count.
    if total_planned < bounds.min_replicas:
      self._low_load_streak = 0
      self._last_scale_out_tick = obs.tick
      return AutoscalerDecision(
          action="scale_out",
          target_replicas=min(bounds.max_replicas, total_planned + 1),
          reason="below_min_replicas",
      )
    if active > bounds.max_replicas:
      self._low_load_streak = 0
      self._last_scale_in_tick = obs.tick
      self.on_scale_event("scale_in")
      return AutoscalerDecision(
          action="scale_in",
          target_replicas=active - 1,
          reason="above_max_replicas",
      )

    # 2. Hung-sampler evict-not-scale-out veto: replace deadlocked sampler
    # rather than adding TPU replicas behind a stalled worker.
    if hung_workers:
      victim = hung_workers[0]
      self._audit.reset_hung_worker(victim)
      self._low_load_streak = 0
      return AutoscalerDecision(
          action="replace",
          target_replicas=active,
          reason="hung_sampler_zero_decode_tokens",
          veto="hung_sampler_replace",
          victim_worker_id=victim,
      )

    # 3. Scale-out pressure vs. scale-in eligibility.
    avg_kv = obs.avg_kv_usage
    scale_out_pressure = (
        obs.trainer_idle_s >= self.config.scale_out_idle_threshold_s
        or (avg_kv is not None and avg_kv >= self.config.scale_out_kv_threshold)
        or obs.total_vllm_waiting > 0.0
        or stale_drop_pressure
    )
    if scale_out_pressure:
      return self._evaluate_scale_out(
          obs, bounds, stale_drop_pressure=stale_drop_pressure
      )
    return self._evaluate_scale_in(
        obs,
        bounds,
        avg_kv=avg_kv,
        stale_drop_hold_active=stale_drop_hold_active,
    )


def _optional_single(
    snap: sim_lib.ElasticMetricSnapshot, metric_name: str, **attrs: Any
) -> float | None:
  try:
    return snap.single_value(metric_name, **attrs)
  except KeyError:
    return None


def _index_worker_points(
    snap: sim_lib.ElasticMetricSnapshot,
    metric_name: str,
    *,
    key_attr: str | None = None,
) -> dict[Any, float]:
  """Indexes the first point per `worker_id` (or `(worker_id, key_attr)`) in `snap`."""
  indexed: dict[Any, float] = {}
  for val, _, attrs in snap.points(metric_name):
    wid = attrs.get("worker_id")
    if not isinstance(wid, str):
      continue
    if key_attr is None:
      indexed.setdefault(wid, float(val))
    else:
      indexed.setdefault((wid, attrs.get(key_attr)), float(val))
  return indexed


def extract_observation_from_snapshot(
    snap: sim_lib.ElasticMetricSnapshot,
    *,
    tick: int,
    now_s: float,
    active_worker_ids: Sequence[str],
    skipped_prompt_count: int = 0,
    prev_step_duration_sum: float = 0.0,
    prev_step_duration_count: int = 0,
) -> tuple[AutoscalerObservation, float, int]:
  """Builds an `AutoscalerObservation` from a real `ElasticMetricSnapshot`.

  Args:
    snap: Merged OTel metric snapshot from
      `SimulatedElasticCluster.read_metrics`.
    tick: Monotonic autoscaler poll tick index.
    now_s: Virtual or monotonic poll timestamp in seconds.
    active_worker_ids: Currently active rollout worker IDs from
      `WorkerRegistry`.
    skipped_prompt_count: Cumulative stale-dropped prompt count (HEAD oracle).
    prev_step_duration_sum: Previous cumulative `step.duration` histogram sum.
    prev_step_duration_count: Previous cumulative `step.duration` histogram
      count.

  Returns:
    `(observation, new_step_duration_sum, new_step_duration_count)`.
  """
  active_val = _optional_single(
      snap, otel_registry.FT_FLEET_WORKERS_SPEC.name, status="active"
  )
  registered_val = _optional_single(
      snap, otel_registry.FT_FLEET_WORKERS_SPEC.name, status="registered"
  )
  pending_val = _optional_single(
      snap,
      otel_registry.FT_FLEET_WORKERS_SPEC.name,
      status="pending_weight_sync",
  )
  warmup_idle = _optional_single(
      snap,
      otel_registry.TRAINER_IDLE_CURRENT_SPEC.name,
      worker_id="trainer_0",
      phase="warmup",
  )
  steady_idle = _optional_single(
      snap,
      otel_registry.TRAINER_IDLE_CURRENT_SPEC.name,
      worker_id="trainer_0",
      phase="steady",
  )
  step_val = _optional_single(
      snap, otel_registry.ORCHESTRATOR_STEP_SPEC.name, mode="train"
  )

  metrics_absent = active_val is None or (
      warmup_idle is None and steady_idle is None
  )

  new_dur_sum = prev_step_duration_sum
  new_dur_count = prev_step_duration_count
  last_step_dur: float | None = None
  try:
    cur_dur_count = snap.step_duration_count(mode="train")
    cur_dur_sum = snap.single_value(
        otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name, mode="train"
    )
    if cur_dur_count > prev_step_duration_count:
      delta_count = cur_dur_count - prev_step_duration_count
      last_step_dur = max(
          0.0, (cur_dur_sum - prev_step_duration_sum) / delta_count
      )
      new_dur_sum = cur_dur_sum
      new_dur_count = cur_dur_count
  except KeyError:
    pass

  # Index each metric once (`setdefault` keeps live slot at index 0 over stale).
  inflight = _index_worker_points(
      snap, otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name, key_attr="phase"
  )
  vllm_req = _index_worker_points(
      snap, otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC.name, key_attr="state"
  )
  kv_by_wid = _index_worker_points(
      snap, otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name
  )
  tokens_by_wid = _index_worker_points(
      snap, otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC.name
  )
  wids = sorted(
      {wid for wid, _ in inflight}
      | {wid for wid, _ in vllm_req}
      | kv_by_wid.keys()
      | tokens_by_wid.keys()
  )

  active_id_set = set(active_worker_ids)
  worker_obs = [
      WorkerObservation(
          worker_id=wid,
          sampling=inflight.get((wid, "sampling"), 0.0),
          env=inflight.get((wid, "env"), 0.0),
          paused=inflight.get((wid, "paused"), 0.0),
          vllm_running=vllm_req.get((wid, "running")),
          vllm_waiting=vllm_req.get((wid, "waiting")),
          kv_usage=kv_by_wid.get(wid),
          decode_tokens=tokens_by_wid.get(wid),
          is_stale_series=wid not in active_id_set,
      )
      for wid in wids
  ]

  obs = AutoscalerObservation(
      tick=tick,
      now_s=now_s,
      active_workers=int(active_val or 0),
      registered_workers=int(registered_val or 0),
      pending_weight_sync_workers=int(pending_val or 0),
      training_step=int(step_val or 0),
      last_step_duration_s=last_step_dur,
      trainer_warmup_idle_s=warmup_idle,
      trainer_steady_idle_s=steady_idle,
      workers=tuple(worker_obs),
      active_worker_ids=tuple(sorted(active_id_set)),
      skipped_prompt_count=skipped_prompt_count,
      metrics_absent=metrics_absent,
  )
  return obs, new_dur_sum, new_dur_count


class SimulatedElasticClusterActuator:
  """Actuator adapter connecting `SimulatedAutoscaler` to `SimulatedElasticCluster`."""

  def __init__(
      self,
      sim: sim_lib.SimulatedElasticCluster,
      *,
      program: rl_program.StandardRLProgram | None = None,
      scale_in_mode: sim_lib.ScaleInMode = "sigterm",
      scale_in_grace_s: float = 0.2,
      stale_ttl_s: float = 0.0,
      include_stale: bool = True,
  ) -> None:
    if scale_in_mode not in ("sigterm", "hard_kill"):
      raise ValueError(
          f"Unsupported scale_in_mode {scale_in_mode!r}; expected 'sigterm' or"
          " 'hard_kill'."
      )
    self._sim = sim
    self._program = program
    self._scale_in_mode: sim_lib.ScaleInMode = scale_in_mode
    self._scale_in_grace_s = _validate_finite_float(
        scale_in_grace_s, name="scale_in_grace_s", min_value=0.0
    )
    self._stale_ttl_s = _validate_finite_float(
        stale_ttl_s, name="stale_ttl_s", min_value=0.0
    )
    self._include_stale = include_stale
    self._prev_dur_sum = 0.0
    self._prev_dur_count = 0

  def active_rollout_worker_ids(self) -> list[str]:
    """Returns active rollout worker IDs sorted by ascending numeric ordinal."""
    targets = self._sim.orchestrator.registry.targets(
        role=datatypes.Role.ROLLOUT,
        statuses=(worker_registry.AdmissionStatus.ACTIVE,),
    )

    def _ordinal_key(wid: str) -> tuple[int, str]:
      head, _, tail = wid.rpartition("_")
      return (int(tail), wid) if head and tail.isdigit() else (-1, wid)

    return sorted((info.worker_id for info, _ in targets), key=_ordinal_key)

  def read_observation(
      self,
      *,
      tick: int,
      now_s: float,
      update_duration_cursor: bool = True,
  ) -> AutoscalerObservation:
    """Reads live + optional stale OTel metrics and builds an observation."""
    snap = self._sim.read_metrics(
        now_s=now_s, include_stale=self._include_stale
    )
    skipped = 0
    if self._program is not None and self._program.dispatch_window is not None:
      skipped = len(self._program.dispatch_window.skipped_prompt_ids)
    obs, new_dur_sum, new_dur_count = extract_observation_from_snapshot(
        snap,
        tick=tick,
        now_s=now_s,
        active_worker_ids=self.active_rollout_worker_ids(),
        skipped_prompt_count=skipped,
        prev_step_duration_sum=self._prev_dur_sum,
        prev_step_duration_count=self._prev_dur_count,
    )
    if update_duration_cursor:
      self._prev_dur_sum = new_dur_sum
      self._prev_dur_count = new_dur_count
    return obs

  def peek_observation(
      self, *, tick: int, now_s: float
  ) -> AutoscalerObservation:
    """Reads an observation without advancing the step-duration cursor."""
    return self.read_observation(
        tick=tick, now_s=now_s, update_duration_cursor=False
    )

  def actuate_scale_out(self) -> str:
    return self._sim.scale_out()

  def actuate_scale_in(self, worker_id: str | None = None) -> str:
    """Scales in `worker_id` (or the highest-ordinal active rollout worker)."""
    if worker_id is None:
      active = self.active_rollout_worker_ids()
      if not active:
        raise RuntimeError("No active rollout workers available to scale in.")
      worker_id = active[-1]
    self._sim.scale_in(
        worker_id,
        mode=self._scale_in_mode,
        grace=self._scale_in_grace_s,
        stale_ttl_s=self._stale_ttl_s,
    )
    return worker_id

  def actuate_replace(self, worker_id: str) -> str:
    self._sim.restart_worker(worker_id, override=True)
    return worker_id


class SimulatedAutoscaler:
  """Deterministic closed-loop autoscaler controller with Policy Scorecard."""

  def __init__(
      self,
      *,
      policy: AutoscalerPolicy,
      actuator: ElasticClusterActuator,
      config: AutoscalerConfig | None = None,
  ) -> None:
    self._policy = policy
    self._actuator = actuator
    self._config = config if config is not None else AutoscalerConfig()
    self._bounds = self._config.bounds
    self._kueue_cap: int | None = None
    self._paused = False
    self._tick = 0

    # Scorecard tracking.
    self._decisions: list[AutoscalerDecision] = []
    self._scale_out_count = 0
    self._scale_in_count = 0
    self._replace_count = 0
    self._veto_counts: dict[str, int] = {}
    self._wasted_boots = 0
    self._thrash_count = 0
    self._simulated_chip_steps = 0.0
    self._trainer_idle_ticks = 0
    self._last_direction: (
        tuple[Literal["scale_out", "scale_in"], int] | None
    ) = None
    self._audit = _ClusterSignalAudit(self._config)

  @property
  def effective_bounds(self) -> AutoscalerBounds:
    if self._kueue_cap is None:
      return self._bounds
    max_r = min(self._bounds.max_replicas, self._kueue_cap)
    min_r = min(self._bounds.min_replicas, max_r)
    return AutoscalerBounds(min_replicas=min_r, max_replicas=max_r)

  def set_bounds(
      self, *, min_replicas: int | None = None, max_replicas: int | None = None
  ) -> AutoscalerBounds:
    """Applies a live operator cap edit (`min_replicas` / `max_replicas`)."""
    new_bounds = AutoscalerBounds(
        min_replicas=(
            self._bounds.min_replicas if min_replicas is None else min_replicas
        ),
        max_replicas=(
            self._bounds.max_replicas if max_replicas is None else max_replicas
        ),
    )
    self._bounds = new_bounds
    return self.effective_bounds

  def pause(self) -> None:
    self._paused = True

  def resume(self) -> None:
    self._paused = False

  def kueue_preempt(
      self,
      worker_id: str | None = None,
      *,
      cap_replicas: int | None = None,
  ) -> str:
    """Forces an external Kueue preemption independent of autoscaler pause."""
    if cap_replicas is not None:
      _validate_int(cap_replicas, name="cap_replicas", min_value=1)
      self._kueue_cap = cap_replicas
    victim = self._actuator.actuate_scale_in(worker_id)
    self._audit.reset_floor_guard()
    self._policy.on_scale_event("kueue_preempt")
    return victim

  def kueue_restore_quota(self) -> None:
    """Restores external Kueue quota so scaling may return to operator caps."""
    self._kueue_cap = None

  def _record_direction(
      self, direction: Literal["scale_out", "scale_in"], tick: int
  ) -> None:
    """Tracks scale direction reversals within the thrash window."""
    thrash_window = (
        max(
            self._config.scale_out_cooldown_ticks,
            self._config.scale_in_cooldown_ticks,
        )
        + 1
    )
    if (
        self._last_direction is not None
        and self._last_direction[0] != direction
        and (tick - self._last_direction[1]) <= thrash_window
    ):
      self._thrash_count += 1
    self._last_direction = (direction, tick)

  def _is_wasted_boot(
      self,
      obs: AutoscalerObservation,
      hung_workers: Sequence[str],
      bounds: AutoscalerBounds,
      *,
      stale_drop_pressure: bool,
  ) -> bool:
    """Returns True when a scale-out occurs behind a non-TPU or redundant stall."""
    if obs.metrics_absent:
      return True
    if obs.active_workers + obs.joining_workers < bounds.min_replicas:
      return False
    veto_hit = find_scale_out_veto(
        obs,
        self._config,
        floor_guard_latched=self._audit.floor_guard_latched,
        stale_drop_pressure=stale_drop_pressure,
    )
    return veto_hit is not None or (
        not stale_drop_pressure and bool(hung_workers)
    )

  def step(self, *, now_s: float) -> AutoscalerDecision:
    """Executes one deterministic poll-evaluate-actuate tick."""
    tick = self._tick
    self._tick += 1
    obs = self._actuator.read_observation(tick=tick, now_s=now_s)
    self._simulated_chip_steps += float(
        obs.active_workers + obs.joining_workers
    )
    if obs.trainer_idle_s > 0.0:
      self._trainer_idle_ticks += 1

    if self._paused:
      decision = AutoscalerDecision(
          action="hold",
          target_replicas=obs.active_workers + obs.joining_workers,
          reason="autoscaler_paused",
          veto="paused_by_operator",
      )
      self._veto_counts["paused_by_operator"] = (
          self._veto_counts.get("paused_by_operator", 0) + 1
      )
      self._decisions.append(decision)
      return decision

    hung_workers: list[str] = []
    stale_drop_pressure = False
    if not obs.metrics_absent:
      hung_workers, skipped_delta = self._audit.update(obs)
      stale_drop_pressure = (
          skipped_delta >= self._config.stale_drop_trigger_delta
      )

    bounds = self.effective_bounds
    decision = self._policy.evaluate(obs, bounds)
    if decision.veto is not None:
      self._veto_counts[decision.veto] = (
          self._veto_counts.get(decision.veto, 0) + 1
      )

    if decision.action == "scale_out":
      if self._is_wasted_boot(
          obs, hung_workers, bounds, stale_drop_pressure=stale_drop_pressure
      ):
        self._wasted_boots += 1
      if (
          not obs.metrics_absent
          and obs.active_workers + obs.joining_workers >= bounds.min_replicas
      ):
        self._audit.record_scale_out(decision.target_replicas)
      self._actuator.actuate_scale_out()
      self._scale_out_count += 1
      self._record_direction("scale_out", tick)
    elif decision.action == "scale_in":
      self._audit.reset_floor_guard()
      self._actuator.actuate_scale_in(decision.victim_worker_id)
      self._scale_in_count += 1
      self._record_direction("scale_in", tick)
    elif decision.action == "replace":
      if decision.victim_worker_id is None:
        raise ValueError("replace decision must specify victim_worker_id.")
      self._actuator.actuate_replace(decision.victim_worker_id)
      self._audit.reset_hung_worker(decision.victim_worker_id)
      self._replace_count += 1

    self._decisions.append(decision)
    return decision

  def scorecard(self) -> PolicyScorecard:
    """Returns the cumulative `PolicyScorecard` for all executed ticks."""
    ticks = len(self._decisions)
    return PolicyScorecard(
        ticks=ticks,
        scale_out_count=self._scale_out_count,
        scale_in_count=self._scale_in_count,
        replace_count=self._replace_count,
        veto_counts=dict(self._veto_counts),
        wasted_boots=self._wasted_boots,
        thrash_count=self._thrash_count,
        simulated_chip_steps=self._simulated_chip_steps,
        trainer_idle_ticks=self._trainer_idle_ticks,
        trainer_idle_share=(
            self._trainer_idle_ticks / float(ticks) if ticks > 0 else 0.0
        ),
        decisions=tuple(self._decisions),
    )
