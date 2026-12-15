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

"""Zero-dependency OpenTelemetry instrument catalog and URL helper for Tunix RL.

Every streaming instrument is declared once here as an `InstrumentSpec` (with
`deps = []` under the lazy-export package `tunix.rl.common`, so OSS and
Blaze launchers never pull in JAX or compiled worker extensions). Producer
modules build their OpenTelemetry meters from these specs, and
`otel_dashboard.py` reads the same registry and groups charts by performance
`category` with no edits to dashboard code when new specs are added.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Literal, cast, get_args
import urllib.parse

Kind = Literal["counter", "histogram", "gauge"]
Role = Literal[
    "cluster",
    "rollout",
    "trainer",
    "fault_tolerance",
    "weight_sync",
    "orchestrator",
    "traj_store",
]
Category = Literal[
    "duty_cycle",
    "goodput",
    "compute_efficiency",
]
Section = Category | Role
Aligner = Literal["ALIGN_RATE", "ALIGN_DELTA", "ALIGN_MEAN", "ALIGN_MAX"]
Reducer = Literal[
    "REDUCE_SUM",
    "REDUCE_MEAN",
    "REDUCE_MAX",
    "REDUCE_PERCENTILE_50",
    "REDUCE_PERCENTILE_90",
    "REDUCE_PERCENTILE_99",
]
PlotType = Literal["LINE", "STACKED_AREA", "STACKED_BAR"]
RolloutInflightPhase = Literal["sampling", "env", "paused"]
VllmRequestState = Literal["running", "waiting"]
VllmPrefillTokenSource = Literal["computed", "cached"]
TrainerIdlePhase = Literal["warmup", "steady"]
# Mirrors `tunix.common.datatypes.WeightSyncMode`; kept stdlib-only so
# `otel_registry` and `otel_metrics` avoid pulling in NumPy. Parity is verified
# in `weight_sync_coordinator_test.test_handler_mode_properties`.
WeightSyncMode = Literal[
    "none",
    "noop",
    "raiden",
    "in_memory",
    "fs",
    "nccl",
    "basic",
]
WeightSyncPhase = Literal[
    "source_prepare",
    "register",
    "pre",
    "transfer",
    "h2d",
    "post",
    "release",
    "total",
]
WeightSyncRoundMode = Literal["full", "delta"]
WeightSyncBreakdownStage = Literal[
    "d2h",
    "h2h_recv_span",
    "h2d_active",
    "h2d_span",
    "h2d_work",
    "h2d_tail",
    "delta_validate",
    "delta_apply",
    "delta_h2d",
]
OrchestratorMode = Literal["train", "eval"]
OrchestratorPhase = Literal[
    "exposed_generation",
    "critique",
    "packing",
    "routed_experts_fetch",
    "reference_logps",
    "sampler_agreement",
    "policy_training",
    "checkpoint",
    "weight_sync",
]
OrchestratorQueue = Literal["raw_partial", "raw_ready", "scored"]
TrajStoreBackend = Literal["file", "sql"]
TrajStoreCallerOp = Literal["enqueue", "flush", "read", "close"]
TrajStoreLostReason = Literal["queue_full", "write_error", "close_timeout"]
TrajStoreRecordType = Literal["step", "metadata", "metrics"]

ROLLOUT_INFLIGHT_PHASES: tuple[RolloutInflightPhase, ...] = get_args(
    RolloutInflightPhase
)
VLLM_REQUEST_STATES: tuple[VllmRequestState, ...] = get_args(VllmRequestState)
VLLM_PREFILL_TOKEN_SOURCES: tuple[VllmPrefillTokenSource, ...] = get_args(
    VllmPrefillTokenSource
)
TRAINER_IDLE_PHASES: tuple[TrainerIdlePhase, ...] = get_args(TrainerIdlePhase)
WEIGHT_SYNC_MODES: tuple[WeightSyncMode, ...] = get_args(WeightSyncMode)
WEIGHT_SYNC_PHASES: tuple[WeightSyncPhase, ...] = get_args(WeightSyncPhase)
WEIGHT_SYNC_ROUND_MODES: tuple[WeightSyncRoundMode, ...] = get_args(
    WeightSyncRoundMode
)
WEIGHT_SYNC_BREAKDOWN_STAGES: tuple[WeightSyncBreakdownStage, ...] = get_args(
    WeightSyncBreakdownStage
)
ORCHESTRATOR_MODES: tuple[OrchestratorMode, ...] = get_args(OrchestratorMode)
ORCHESTRATOR_PHASES: tuple[OrchestratorPhase, ...] = get_args(OrchestratorPhase)
ORCHESTRATOR_QUEUES: tuple[OrchestratorQueue, ...] = get_args(OrchestratorQueue)
TRAJ_STORE_BACKENDS: tuple[TrajStoreBackend, ...] = get_args(TrajStoreBackend)
TRAJ_STORE_CALLER_OPS: tuple[TrajStoreCallerOp, ...] = get_args(
    TrajStoreCallerOp
)
TRAJ_STORE_LOST_REASONS: tuple[TrajStoreLostReason, ...] = get_args(
    TrajStoreLostReason
)
TRAJ_STORE_RECORD_TYPES: tuple[TrajStoreRecordType, ...] = get_args(
    TrajStoreRecordType
)

VALID_AGGREGATIONS: Mapping[Kind, frozenset[tuple[Aligner, Reducer]]] = {
    "counter": frozenset({("ALIGN_RATE", "REDUCE_SUM")}),
    "histogram": frozenset({
        ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
        ("ALIGN_DELTA", "REDUCE_PERCENTILE_90"),
        ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
    }),
    "gauge": frozenset({
        ("ALIGN_MEAN", "REDUCE_MEAN"),
        ("ALIGN_MEAN", "REDUCE_SUM"),
        ("ALIGN_MAX", "REDUCE_MAX"),
    }),
}

DEFAULT_AGGREGATIONS: Mapping[Kind, tuple[tuple[Aligner, Reducer], ...]] = {
    "counter": (("ALIGN_RATE", "REDUCE_SUM"),),
    "histogram": (("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),),
    "gauge": (("ALIGN_MEAN", "REDUCE_MEAN"),),
}

ROLE_TITLES: Mapping[Role, str] = {
    "cluster": "Cluster Capacity",
    "rollout": "Rollout Worker",
    "trainer": "Trainer Worker",
    "fault_tolerance": "Fault Tolerance",
    "weight_sync": "Weight Sync",
    "orchestrator": "Orchestrator",
    "traj_store": "Trajectory Store",
}

# Canonical 3-Breakdown North Star bottleneck factors:
# Effective trained tokens / chip-hour =
#   Factor 1 (Chip Duty Cycle) * Factor 2 (Token Goodput)
#   * Factor 3 (Active Compute Efficiency) * Peak Roofline Speed.
# Specs whose `effective_category` is None render below these three sections
# grouped by their native `role` (`ROLE_TITLES` order).
CATEGORY_TITLES: Mapping[Category, str] = {
    "duty_cycle": "Factor 1: Chip Duty Cycle (Wait, Pipeline & Cluster)",
    "goodput": "Factor 2: Token Goodput (Rollout Output & Waste)",
    "compute_efficiency": (
        "Factor 3: Active Compute Efficiency (MFU / MBU / KV Cache)"
    ),
}

_DEFAULT_CATEGORY_BY_ROLE: Mapping[Role, Category] = {
    "cluster": "duty_cycle",
    "rollout": "duty_cycle",
    "trainer": "duty_cycle",
    "fault_tolerance": "duty_cycle",
    "weight_sync": "duty_cycle",
    "orchestrator": "duty_cycle",
}


def dashboard_url(
    *,
    dashboard_id: str,
    project: str,
    run_id: str | None = None,
) -> str:
  """Builds a Cloud Monitoring dashboard URL, optionally filtered to `run_id`."""
  base = (
      "https://console.cloud.google.com/monitoring/dashboards/builder/"
      + urllib.parse.quote(dashboard_id, safe="")
  )
  if run_id:
    escaped = (
        run_id.replace("\\", "\\\\").replace(",", "\\,").replace("+", "\\+")
    )
    encoded_run = urllib.parse.quote(escaped, safe="-._~")
    base += f";filters=type:mlabel,key:tunix_run_id,val:{encoded_run}"
  return base + "?project=" + urllib.parse.quote(project, safe="")


@dataclasses.dataclass(frozen=True, kw_only=True)
class InstrumentSpec:
  """Canonical definition of one streaming RL OpenTelemetry instrument.

  Attributes:
    name: OpenTelemetry instrument name (for example
      `"tunix.worker.execution_sec"`).
    kind: Instrument kind (`"counter"`, `"histogram"`, or `"gauge"`).
    role: Emitting component; selects the default `category` when `category` is
      unset.
    unit: OpenTelemetry unit string (for example `"s"`, `"{token}"`, `"1"`).
    description: Instrument description passed to the OpenTelemetry meter.
    group_by: Bounded attribute names to group by on the dashboard (without the
      `"metric.label."` prefix). High-cardinality `"worker_id"` is forbidden.
    y_label: Optional chart y-axis label; defaults to `unit`.
    plot_type: Cloud Monitoring plot type (`"LINE"`, `"STACKED_AREA"`, or
      `"STACKED_BAR"`).
    aggregations: Sequence of `(aligner, reducer)` pairs to render as charts;
      empty tuple uses `DEFAULT_AGGREGATIONS[kind]`.
    category: Optional 3-Breakdown bottleneck factor (`"duty_cycle"`,
      `"goodput"`, or `"compute_efficiency"`); defaults by `role` for core RL
      roles, or `None` so uncategorized roles (such as `traj_store` or external
      `env`) stay grouped by `role`.
  """

  name: str
  kind: Kind
  role: Role
  unit: str
  description: str
  group_by: tuple[str, ...] = ()
  y_label: str = ""
  plot_type: PlotType = "LINE"
  aggregations: tuple[tuple[Aligner, Reducer], ...] = ()
  category: Category | None = None

  def __post_init__(self) -> None:
    if self.category is not None and self.category not in CATEGORY_TITLES:
      raise ValueError(
          f"{self.name}: invalid category {self.category!r}; expected one of"
          f" {tuple(CATEGORY_TITLES)}."
      )
    for label in self.group_by:
      clean = label.removeprefix("metric.label.")
      if clean in ("worker_id", "tunix_worker_id"):
        raise ValueError(
            f"{self.name}: group_by must not contain high-cardinality"
            f" {label!r}."
        )
    valid = VALID_AGGREGATIONS[self.kind]
    for agg in self.effective_aggregations:
      if agg not in valid:
        raise ValueError(
            f"{self.name}: aggregation {agg} is invalid for {self.kind!r};"
            f" expected one of {sorted(valid)}."
        )

  @property
  def effective_y_label(self) -> str:
    """Returns the Y-axis label, falling back to `unit`."""
    return self.y_label or self.unit

  @property
  def effective_aggregations(self) -> tuple[tuple[Aligner, Reducer], ...]:
    """Returns explicit aggregations or kind-based defaults."""
    return self.aggregations or DEFAULT_AGGREGATIONS[self.kind]

  @property
  def effective_category(self) -> Category | None:
    """Returns explicit `category`, role default, or None for role fallback."""
    if self.category is not None:
      return self.category
    # Roles outside the 3 bottleneck factors (e.g., `traj_store` or external
    # `env`) intentionally return None so they group under their native `role`.
    return _DEFAULT_CATEGORY_BY_ROLE.get(self.role)


_REGISTRY: dict[str, InstrumentSpec] = {}


def register(spec: InstrumentSpec) -> InstrumentSpec:
  """Registers `spec` globally and returns it, rejecting duplicate names."""
  if spec.name in _REGISTRY:
    raise ValueError(
        f"Duplicate InstrumentSpec registration for {spec.name!r}."
    )
  _REGISTRY[spec.name] = spec
  return spec


def role_title(role: Role) -> str:
  """Returns the display header for `role`."""
  return ROLE_TITLES[role]


def specs_by_role(
    specs: Sequence[InstrumentSpec] | None = None,
) -> dict[Role, tuple[InstrumentSpec, ...]]:
  """Groups `specs` (defaulting to the global registry) by `role`."""
  items = tuple(_REGISTRY.values()) if specs is None else tuple(specs)
  grouped: dict[Role, list[InstrumentSpec]] = {}
  for spec in items:
    grouped.setdefault(spec.role, []).append(spec)
  return {role: tuple(grouped[role]) for role in ROLE_TITLES if role in grouped}


def section_title(section: Section) -> str:
  """Returns the display header for a bottleneck category or fallback role."""
  if section in CATEGORY_TITLES:
    return CATEGORY_TITLES[cast(Category, section)]
  return ROLE_TITLES[cast(Role, section)]


def specs_by_section(
    specs: Sequence[InstrumentSpec] | None = None,
) -> dict[Section, tuple[InstrumentSpec, ...]]:
  """Groups `specs` by bottleneck category, then uncategorized specs by role."""
  items = tuple(_REGISTRY.values()) if specs is None else tuple(specs)
  by_cat: dict[Category, list[InstrumentSpec]] = {}
  by_role: dict[Role, list[InstrumentSpec]] = {}
  for spec in items:
    if (cat := spec.effective_category) is not None:
      by_cat.setdefault(cat, []).append(spec)
    else:
      by_role.setdefault(spec.role, []).append(spec)
  sections: dict[Section, tuple[InstrumentSpec, ...]] = {
      cat: tuple(by_cat[cat]) for cat in CATEGORY_TITLES if cat in by_cat
  }
  for role in ROLE_TITLES:
    if role in by_role:
      sections[role] = tuple(by_role[role])
  return sections


# Registered streaming worker instruments (single source of truth for both
# OpenTelemetry meter creation and automatic Cloud Monitoring dashboards).
# Histograms keep the default `plot_type="LINE"` because stacking per-label
# percentiles sums medians and double-counts overlapping intervals (such as
# `total_paused` with `pre`/`h2d`/`post`).
TRAINER_STEP_DURATION_SPEC = register(
    InstrumentSpec(
        name="tunix.trainer.step.duration",
        kind="histogram",
        role="trainer",
        unit="s",
        description=(
            "Execution or dispatch duration of trainer worker operations by"
            " phase (for async phases such as fwd_bwd_device, measured from"
            " max(RPC entry, previous device completion) to readiness, which"
            " includes host dispatch/compile when the device was idle; host"
            " phases such as optimizer_step still record host wall-clock"
            " duration including queued fwd_bwd drain time)."
        ),
        group_by=("phase",),
        y_label="seconds",
    )
)
TRAINER_TOKENS_PROCESSED_SPEC = register(
    InstrumentSpec(
        name="tunix.trainer.tokens.processed",
        kind="counter",
        role="trainer",
        unit="{token}",
        description=(
            "Total valid and padded tokens processed by the trainer worker"
            " across BatchAssembler-stamped RLTrainerPayload microbatches."
        ),
        group_by=("token_type",),
        y_label="tokens/s",
        plot_type="STACKED_AREA",
        category="goodput",
    )
)
TRAINER_WEIGHT_SYNC_DURATION_SPEC = register(
    InstrumentSpec(
        name="tunix.trainer.weight_sync.duration",
        kind="histogram",
        role="trainer",
        unit="s",
        description=(
            "Duration of trainer weight sync staging and release (staging"
            " includes waiting on queued device work)."
        ),
        group_by=("direction",),
        y_label="seconds",
    )
)
TRAINER_IDLE_CURRENT_SPEC = register(
    InstrumentSpec(
        name="tunix.trainer.idle_current_sec",
        kind="gauge",
        role="trainer",
        unit="s",
        description=(
            "Elapsed seconds the trainer device has been sitting idle, split by"
            " phase (`warmup` before the first completed optimizer update in"
            " this process, including Step-0 cold start and restart"
            " rehydration; `steady` thereafter)."
        ),
        group_by=("phase",),
        aggregations=(("ALIGN_MAX", "REDUCE_MAX"),),
    )
)
# TODO(b/579110728): Export a Tunix-measured per-phase elapsed duration counter
# (idle + busy) and render `idle_total_sec` on the dashboard via
# `timeSeriesFilterRatio` (`ALIGN_DELTA(idle) / ALIGN_DELTA(phase_elapsed)`) so
# partial phase-transition and exit windows use Tunix's active phase duration
# instead of Cloud Monitoring's wall-clock `ALIGN_RATE` bucket width.
TRAINER_IDLE_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.trainer.idle_total_sec",
        kind="counter",
        role="trainer",
        unit="s",
        description=(
            "Cumulative seconds the trainer device sat idle waiting for work,"
            " split by phase (`warmup` before the first completed optimizer"
            " update in this process, `steady` thereafter so cold-start and"
            " restart rehydration waits do not pollute steady-state rates)."
        ),
        group_by=("phase",),
        y_label="s/s",
    )
)

ROLLOUT_TRAJ_COMPLETED_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.trajectories.completed",
        kind="counter",
        role="rollout",
        unit="{trajectory}",
        description="Count of completed rollout trajectories.",
        group_by=("status",),
        y_label="trajectories/s",
        plot_type="STACKED_AREA",
        category="goodput",
    )
)
ROLLOUT_TURNS_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.turns.total",
        kind="counter",
        role="rollout",
        unit="{turn}",
        description="Total assistant turns generated across trajectories.",
        group_by=("task_name",),
        y_label="turns/s",
        category="goodput",
    )
)
ROLLOUT_PROMPT_TOKENS_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.prompt_tokens",
        kind="histogram",
        role="rollout",
        unit="{token}",
        description="Prompt token count per rollout trajectory.",
        group_by=("task_name",),
        y_label="tokens",
        category="goodput",
    )
)
ROLLOUT_COMPLETION_TOKENS_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.completion_tokens",
        kind="histogram",
        role="rollout",
        unit="{token}",
        description="Completion token count per rollout trajectory.",
        group_by=("task_name",),
        y_label="tokens",
        category="goodput",
    )
)
ROLLOUT_EXECUTION_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.execution_sec",
        kind="histogram",
        role="rollout",
        unit="s",
        description="End-to-end episode execution time on the rollout worker.",
        group_by=("status",),
        y_label="seconds",
        aggregations=(
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )
)
ROLLOUT_SAMPLER_TIME_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.sampler_time_s",
        kind="histogram",
        role="rollout",
        unit="s",
        description=(
            "Cumulative model sampler inference latency per trajectory."
        ),
        group_by=("task_name",),
        y_label="seconds",
    )
)
ROLLOUT_ENV_TIME_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.env_time_sec",
        kind="histogram",
        role="rollout",
        unit="s",
        description="Environment interaction latency by operation.",
        group_by=("op",),
        y_label="seconds",
    )
)
ROLLOUT_REWARD_TIME_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.reward_time_sec",
        kind="histogram",
        role="rollout",
        unit="s",
        description="Final reward computation latency per trajectory.",
        group_by=("task_name",),
        y_label="seconds",
    )
)
ROLLOUT_WEIGHT_SYNC_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.weight_sync.duration",
        kind="histogram",
        role="rollout",
        unit="s",
        description=(
            "Rollout worker weight sync phase and total paused duration."
        ),
        group_by=("phase",),
        y_label="seconds",
    )
)
ROLLOUT_REQUESTS_INFLIGHT_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.requests_inflight",
        kind="gauge",
        role="rollout",
        unit="{request}",
        description=(
            "Number of active rollout episodes in flight on this worker by"
            " execution phase: sampling (awaiting sampler.sample() while the"
            " sampler is not frozen for weight sync, including sampler"
            " queueing), env (environment reset/step/close, reward, and host"
            " work outside sampling and pause), and paused (held at the"
            " collector turn-boundary pause gate or frozen in-place inside"
            " sampler.sample() during a partial-rollout weight sync)."
        ),
        group_by=("phase",),
        y_label="requests",
        plot_type="STACKED_AREA",
        aggregations=(("ALIGN_MEAN", "REDUCE_SUM"),),
    )
)
ROLLOUT_VLLM_REQUESTS_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.requests",
        kind="gauge",
        role="rollout",
        unit="{request}",
        description=(
            "Active vLLM engine request counts by scheduler state: running"
            " (admitted to KV cache across DP ranks) and waiting (queued in"
            " vLLM scheduler waiting/deferred queues, including preempted"
            " requests awaiting recomputation). During partial_rollout weight"
            " sync (pause(mode='keep')), vLLM keeps frozen requests in"
            " running/waiting with KV cache retained while"
            " tunix.worker.requests_inflight reclassifies them as"
            " phase='paused'. Absent when vLLM stats are unavailable or the"
            " worker is stopped."
        ),
        group_by=("state",),
        y_label="requests",
        plot_type="STACKED_AREA",
        aggregations=(("ALIGN_MEAN", "REDUCE_SUM"),),
        category="compute_efficiency",
    )
)
ROLLOUT_KV_CACHE_USAGE_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.kv_cache_usage_ratio",
        kind="gauge",
        role="rollout",
        unit="1",
        description=(
            "Fraction of vLLM KV cache blocks currently in use in [0.0, 1.0]"
            " (max across DP ranks on this worker). Absent when vLLM stats are"
            " unavailable or the worker is stopped."
        ),
        y_label="ratio",
        aggregations=(("ALIGN_MAX", "REDUCE_MAX"),),
        category="compute_efficiency",
    )
)
ROLLOUT_DECODE_TOKENS_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.decode_tokens.total",
        kind="counter",
        role="rollout",
        unit="{token}",
        description=(
            "Cumulative decode tokens generated by the vLLM engine across"
            " steps, updated live before trajectories finish. Absent when vLLM"
            " stats are unavailable or the worker is stopped."
        ),
        y_label="tokens/s",
        category="compute_efficiency",
    )
)
ROLLOUT_PREFILL_TOKENS_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.prefill_tokens.total",
        kind="counter",
        role="rollout",
        unit="{token}",
        description=(
            "Cumulative vLLM prompt/prefill tokens by source: computed"
            " (newly prefilled on accelerator) and cached (skipped via local"
            " or external prefix cache), updated live across DP ranks before"
            " trajectories finish (first-prefill only; excludes post-preemption"
            " recomputation). Absent when vLLM prompt-token stats are"
            " unavailable or the worker is stopped."
        ),
        group_by=("source",),
        y_label="tokens/s",
        plot_type="STACKED_AREA",
        category="compute_efficiency",
    )
)
ROLLOUT_VLLM_PREEMPTIONS_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.preemptions.total",
        kind="counter",
        role="rollout",
        unit="{preemption}",
        description=(
            "Cumulative KV-cache preemptions where vLLM evicted a running"
            " request back to the waiting queue across DP ranks. Absent when"
            " vLLM stats are unavailable or the worker is stopped."
        ),
        y_label="preemptions/s",
        category="compute_efficiency",
    )
)
FT_FLEET_WORKERS_SPEC = register(
    InstrumentSpec(
        name="tunix.ft.fleet.workers",
        kind="gauge",
        role="fault_tolerance",
        unit="{worker}",
        description=(
            "Live rollout workers by WorkerRegistry admission status"
            " (registered, pending_weight_sync, active)."
        ),
        y_label="workers",
        group_by=("status",),
        plot_type="STACKED_AREA",
        aggregations=(("ALIGN_MEAN", "REDUCE_MEAN"),),
    )
)
FT_FLEET_ACTIVE_RATIO_SPEC = register(
    InstrumentSpec(
        name="tunix.ft.fleet.active_ratio",
        kind="gauge",
        role="fault_tolerance",
        unit="1",
        description=(
            "Active rollout workers divided by peak active rollout workers"
            " (1.0 before any rollout worker reaches active)."
        ),
        y_label="fraction",
        aggregations=(("ALIGN_MEAN", "REDUCE_MEAN"),),
    )
)
FT_FLEET_DEGRADED_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.ft.fleet.degraded_sec",
        kind="gauge",
        role="fault_tolerance",
        unit="s",
        description=(
            "Elapsed seconds rollout capacity has remained below a configured"
            " floor (min_workers or staging_slots) before RolloutCapacityError"
            " triggers; 0 when healthy or fault tolerance is disabled, and"
            " resets on the next capacity check (poll or weight sync)."
        ),
        y_label="seconds",
        group_by=("reason",),
        plot_type="LINE",
        aggregations=(("ALIGN_MAX", "REDUCE_MAX"),),
    )
)
FT_EVENTS_SPEC = register(
    InstrumentSpec(
        name="tunix.ft.events.total",
        kind="counter",
        role="fault_tolerance",
        unit="1",
        description=(
            "Cumulative fault-tolerance events across task retries, session"
            " evictions, rejoin promotions, bring-up failures, unrecovered"
            " tasks, evicted release skips, and stale responses."
        ),
        y_label="events/s",
        group_by=("event",),
        plot_type="STACKED_BAR",
    )
)

WEIGHT_SYNC_PHASE_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.perf.weight_sync.phase_sec",
        kind="histogram",
        role="weight_sync",
        unit="s",
        description=(
            "Single-clock WeightSyncCoordinator wall-clock duration per phase"
            " (source_prepare, register, pre, transfer, h2d, post, release,"
            " total; register = destination bind + metadata fetch +"
            " manifest/auto_h2d preflight + handler work-unit registration)."
            " When auto_h2d='true', transfer overlaps H2H with pipelined"
            " streaming H2D while h2d awaits completion and applies weights;"
            " when auto_h2d='false', transfer runs background H2H into"
            " destination host DRAM while rollout keeps serving and h2d runs"
            " bulk H2D."
        ),
        group_by=("mode", "auto_h2d", "phase"),
        y_label="seconds",
    )
)
WEIGHT_SYNC_BYTES_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.perf.weight_sync.bytes_total",
        kind="counter",
        role="weight_sync",
        unit="By",
        description=(
            "Cumulative single-copy logical model weight bytes across"
            " completed coordinator transfers (deduplicated across source hosts"
            " from WorkUnitMetadata, not multiplied by destination replica"
            " count; omitted for protocol-only noop transfers; for mode='fs',"
            " counts finalized staged checkpoint payloads verified by transfer"
            " and read by workers during h2d). Divide per-round bytes by"
            " transfer duration (or transfer + h2d when auto_h2d='true' or"
            " mode='fs') for effective goodput in bytes/s."
        ),
        group_by=("mode", "auto_h2d"),
        y_label="bytes/s",
    )
)
WEIGHT_SYNC_BREAKDOWN_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.perf.weight_sync.breakdown_sec",
        kind="histogram",
        role="weight_sync",
        unit="s",
        description=(
            "Per-round worker-reported weight-sync sub-phase latency (max"
            " across reporting workers per round: d2h from source staging,"
            " h2h_recv_span/h2d_active/h2d_span/h2d_work/h2d_tail and"
            " delta_validate/delta_apply/delta_h2d from rollout workers)."
            " Split by round_mode ('full' or 'delta'). Omitted when workers do"
            " not report a sub-phase."
        ),
        group_by=("mode", "auto_h2d", "round_mode", "subphase"),
        y_label="seconds",
    )
)
ORCHESTRATOR_PHASE_TIME_SPEC = register(
    InstrumentSpec(
        name="tunix.orchestrator.phase.time_sec",
        kind="counter",
        role="orchestrator",
        unit="s",
        description=(
            "Cumulative wall-clock seconds spent in each orchestrator phase"
            " (exposed_generation, critique, packing, routed_experts_fetch,"
            " reference_logps, sampler_agreement, policy_training, checkpoint,"
            " weight_sync; weight_sync measures trainer-blocking wait up to"
            " staged or commit). ALIGN_RATE gives per-phase time share."
        ),
        y_label="time fraction (s/s)",
        group_by=("phase",),
    )
)
ORCHESTRATOR_STEP_DURATION_SPEC = register(
    InstrumentSpec(
        name="tunix.orchestrator.step.duration",
        kind="histogram",
        role="orchestrator",
        unit="s",
        description="End-to-end global training step wall-clock duration.",
        y_label="seconds",
        aggregations=(
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )
)
ORCHESTRATOR_QUEUE_GROUPS_SPEC = register(
    InstrumentSpec(
        name="tunix.orchestrator.queue.groups",
        kind="gauge",
        role="orchestrator",
        unit="{group}",
        description=(
            "Live prompt groups buffered in active orchestrator pipeline queues"
            " (raw_partial, raw_ready, scored)."
        ),
        y_label="groups",
        group_by=("queue",),
        plot_type="STACKED_AREA",
        aggregations=(("ALIGN_MEAN", "REDUCE_MEAN"),),
    )
)
ORCHESTRATOR_STEP_SPEC = register(
    InstrumentSpec(
        name="tunix.training.step",
        kind="gauge",
        role="orchestrator",
        unit="{step}",
        description=(
            "Completed global training steps (StandardRLProgram.step, sampled"
            " continuously from initialization; reports 0 during worker"
            " bring-up until checkpoint restoration applies the resumed step or"
            " step 1 commits)."
        ),
        y_label="step",
        aggregations=(("ALIGN_MAX", "REDUCE_MAX"),),
    )
)
TRAJ_STORE_CALLER_STALL_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.traj_store.caller_stall_sec",
        kind="histogram",
        role="traj_store",
        unit="s",
        description=(
            "Caller-thread wall seconds spent in TrajectoryStore operations"
            " (enqueue, flush, read, close)."
        ),
        group_by=("tunix_role", "backend", "op"),
        y_label="seconds",
        aggregations=(
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )
)
TRAJ_STORE_WRITE_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.traj_store.write_sec",
        kind="histogram",
        role="traj_store",
        unit="s",
        description=(
            "Background AsyncWriter batch processing duration (serialization"
            " and storage persistence)."
        ),
        group_by=("backend",),
        y_label="seconds",
        aggregations=(
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )
)
TRAJ_STORE_QUEUE_DEPTH_SPEC = register(
    InstrumentSpec(
        name="tunix.traj_store.queue_depth",
        kind="gauge",
        role="traj_store",
        unit="{task}",
        description=(
            "Pending write tasks buffered in TrajectoryStore AsyncWriter"
            " queues."
        ),
        group_by=("backend",),
        y_label="tasks",
        aggregations=(("ALIGN_MAX", "REDUCE_MAX"),),
    )
)
TRAJ_STORE_LOST_TASKS_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.traj_store.lost_tasks_total",
        kind="counter",
        role="traj_store",
        unit="{task}",
        description=(
            "Cumulative TrajectoryStore write tasks dropped on queue capacity"
            " limits, persistence errors, or close drain timeouts."
        ),
        group_by=("backend", "reason"),
        y_label="tasks/s",
        plot_type="STACKED_BAR",
    )
)
TRAJ_STORE_TASKS_WRITTEN_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.traj_store.tasks_written_total",
        kind="counter",
        role="traj_store",
        unit="{task}",
        description=(
            "Cumulative TrajectoryStore write tasks successfully persisted by"
            " AsyncWriter."
        ),
        group_by=("backend",),
        y_label="tasks/s",
    )
)
TRAJ_STORE_BYTES_WRITTEN_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.traj_store.bytes_written_total",
        kind="counter",
        role="traj_store",
        unit="By",
        description=(
            "Cumulative estimated TrajectoryStore payload bytes written by"
            " AsyncWriter across backends and record types (step, metadata,"
            " metrics)."
        ),
        group_by=("backend", "record_type"),
        y_label="bytes/s",
        plot_type="STACKED_AREA",
    )
)
CLUSTER_ALLOCATED_CHIPS_SPEC = register(
    InstrumentSpec(
        name="tunix.cluster.allocated_chips",
        kind="gauge",
        role="cluster",
        unit="{chip}",
        description=(
            "Live Orchestrator-managed physical accelerator chips by canonical"
            " compute role (plus deduplicated 'all') and post-bring-up"
            " admission status."
        ),
        group_by=("role", "status"),
        y_label="chips",
    )
)
