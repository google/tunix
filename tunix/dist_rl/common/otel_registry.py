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

"""Zero-dependency OpenTelemetry instrument catalog and URL helper for dist_rl.

Every streaming instrument is declared once here as an `InstrumentSpec` (with
`deps = []` under the namespace package `tunix.dist_rl.common`, so OSS and
Blaze launchers never pull in JAX or compiled worker extensions). Producer
modules build their OpenTelemetry meters from these specs, and
`otel_dashboard.py` reads the same registry and groups charts by `role` with
no edits to dashboard code when new specs are added.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Literal, get_args
import urllib.parse

Kind = Literal["counter", "histogram", "gauge"]
Role = Literal[
    "rollout", "trainer", "fault_tolerance", "weight_sync", "orchestrator"
]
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
TokenFate = Literal[
    "effective",
    "zero_advantage",
    "loss_masked",
    "invalid",
    "filtered",
]
RolloutDurationSegment = Literal[
    "e2e",
    "dispatch_delay",
    "queue_wait",
    "group_straggler",
]

FATE_EFFECTIVE: TokenFate = "effective"
FATE_ZERO_ADVANTAGE: TokenFate = "zero_advantage"
FATE_LOSS_MASKED: TokenFate = "loss_masked"
FATE_INVALID: TokenFate = "invalid"
FATE_FILTERED: TokenFate = "filtered"

SEGMENT_E2E: RolloutDurationSegment = "e2e"
SEGMENT_DISPATCH_DELAY: RolloutDurationSegment = "dispatch_delay"
SEGMENT_QUEUE_WAIT: RolloutDurationSegment = "queue_wait"
SEGMENT_GROUP_STRAGGLER: RolloutDurationSegment = "group_straggler"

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
ORCHESTRATOR_PHASES: tuple[OrchestratorPhase, ...] = get_args(OrchestratorPhase)
TOKEN_FATES: tuple[TokenFate, ...] = get_args(TokenFate)
ROLLOUT_DURATION_SEGMENTS: tuple[RolloutDurationSegment, ...] = get_args(
    RolloutDurationSegment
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
    "rollout": "Rollout Worker",
    "trainer": "Trainer Worker",
    "fault_tolerance": "Fault Tolerance",
    "weight_sync": "Weight Sync",
    "orchestrator": "Orchestrator",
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
  """Canonical definition of one streaming dist_rl OpenTelemetry instrument.

  Attributes:
    name: OpenTelemetry instrument name (for example
      `"tunix.worker.execution_sec"`).
    kind: Instrument kind (`"counter"`, `"histogram"`, or `"gauge"`).
    role: Logical role section for automatic dashboard grouping.
    unit: OpenTelemetry unit string (for example `"s"`, `"{token}"`, `"1"`).
    description: Instrument description passed to the OpenTelemetry meter.
    group_by: Bounded attribute names to group by on the dashboard (without the
      `"metric.label."` prefix). High-cardinality `"worker_id"` is forbidden.
    y_label: Optional chart y-axis label; defaults to `unit`.
    plot_type: Cloud Monitoring plot type (`"LINE"`, `"STACKED_AREA"`, or
      `"STACKED_BAR"`).
    aggregations: Sequence of `(aligner, reducer)` pairs to render as charts;
      empty tuple uses `DEFAULT_AGGREGATIONS[kind]`.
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

  def __post_init__(self) -> None:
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
            "Host-side execution or dispatch duration of trainer worker"
            " operations by phase."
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
            " floor (active_ratio, min_workers, or staging_slots) before"
            " RolloutCapacityError triggers; 0 when healthy or fault tolerance"
            " is disabled, and resets on the next capacity check (poll or"
            " weight sync)."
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
ORCHESTRATOR_TOKEN_FATE_SPEC = register(
    InstrumentSpec(
        name="tunix.goodput.tokens.total",
        kind="counter",
        role="orchestrator",
        unit="{token}",
        description="Sampled completion tokens by goodput ledger fate.",
        y_label="tokens/s",
        group_by=("fate",),
        plot_type="STACKED_AREA",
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
ORCHESTRATOR_DISPATCH_BLOCKED_CURRENT_SPEC = register(
    InstrumentSpec(
        name="tunix.orchestrator.dispatch.blocked_current_sec",
        kind="gauge",
        role="orchestrator",
        unit="s",
        description=(
            "Elapsed seconds the rollout dispatcher is currently blocked on"
            " DispatchWindow.admit with zero in-flight rollouts."
        ),
        y_label="seconds",
        aggregations=(("ALIGN_MAX", "REDUCE_MAX"),),
    )
)
ORCHESTRATOR_DISPATCH_BLOCKED_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.orchestrator.dispatch.blocked_total_sec",
        kind="counter",
        role="orchestrator",
        unit="s",
        description=(
            "Cumulative seconds rollout dispatch waited on"
            " DispatchWindow.admit with zero in-flight rollouts, sampled"
            " continuously (banked + active) so ALIGN_RATE stays in [0, 1]."
        ),
        y_label="blocked fraction (s/s)",
    )
)
ORCHESTRATOR_ROLLOUT_DURATION_SPEC = register(
    InstrumentSpec(
        name="tunix.orchestrator.rollout.duration",
        kind="histogram",
        role="orchestrator",
        unit="s",
        description=(
            "Orchestrator rollout durations across e2e, queue_wait,"
            " dispatch_delay, and group_straggler segments."
        ),
        y_label="seconds",
        group_by=("segment",),
        aggregations=(
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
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
