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
    "cluster",
    "rollout",
    "trainer",
    "fault_tolerance",
    "weight_sync",
    "orchestrator",
    "traj_store",
    "env",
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
VllmMemoryDirection = Literal["read", "write"]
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
VLLM_MEMORY_DIRECTIONS: tuple[VllmMemoryDirection, ...] = get_args(
    VllmMemoryDirection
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
    # REDUCE_MEAN is only for per-unit normalized counters (such as per-chip
    # FLOPs or bytes); fleet-additive counters (tokens, preemptions) must keep
    # REDUCE_SUM.
    "counter": frozenset({
        ("ALIGN_RATE", "REDUCE_SUM"),
        ("ALIGN_RATE", "REDUCE_MEAN"),
    }),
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
    "env": "Environment",
}


def dashboard_url(
    *,
    dashboard_id: str,
    project: str,
    run_id: str | None = None,
) -> str:
  """Builds a Cloud Monitoring dashboard URL, optionally filtered to `run_id`.

  When `run_id` is set, the URL binds `var:tunix_run_id` to match the
  `templateVariable: "tunix_run_id"` dashboard filter rendered by
  `otel_dashboard.py`. Pinned custom or pre-existing dashboards passed via
  `otel_config.dashboard_id` (where `--ensure` is skipped) must define
  `templateVariable: "tunix_run_id"` and `${tunix_run_id}` references—or be
  refreshed with `otel_dashboard --ensure`—for the URL filter to apply.

  Args:
    dashboard_id: Cloud Monitoring dashboard ID.
    project: Target GCP project ID.
    run_id: Optional `tunix_run_id` filter value; omit for an unfiltered URL.

  Returns:
    The formatted Cloud Monitoring dashboard builder URL.
  """
  base = (
      "https://console.cloud.google.com/monitoring/dashboards/builder/"
      + urllib.parse.quote(dashboard_id, safe="")
  )
  if run_id:
    escaped = (
        run_id.replace("\\", "\\\\").replace(",", "\\,").replace("+", "\\+")
    )
    encoded_run = urllib.parse.quote(escaped, safe="-._~")
    base += (
        f";filters=type:mlabel,key:tunix_run_id,val:{encoded_run}"
        ",var:tunix_run_id"
    )
  return base + "?project=" + urllib.parse.quote(project, safe="")


@dataclasses.dataclass(frozen=True, kw_only=True)
class InstrumentSpec:
  """Canonical definition of one streaming RL OpenTelemetry instrument.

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
ROLLOUT_VLLM_FLOPS_PER_CHIP_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.flops_per_chip.total",
        kind="counter",
        role="rollout",
        unit="{flop}",
        description=(
            "Cumulative estimated floating-point operations per accelerator"
            " chip reported by vLLM PerfMetricsProm (enable_mfu_metrics=True),"
            " averaged across vLLM engines on this worker (exact for a single"
            " engine / DP=1); divide rate by chip peak FLOPs/s for Sampler MFU."
            " Absent until non-zero vLLM perf stats are observed or when the"
            " worker is stopped."
        ),
        y_label="FLOPs/s",
        aggregations=(("ALIGN_RATE", "REDUCE_MEAN"),),
    )
)
ROLLOUT_VLLM_MEMORY_BYTES_PER_CHIP_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.memory_bytes_per_chip.total",
        kind="counter",
        role="rollout",
        unit="By",
        description=(
            "Cumulative estimated HBM bytes transferred per accelerator chip by"
            " direction (read, write) reported by vLLM PerfMetricsProm"
            " (enable_mfu_metrics=True), averaged across vLLM engines on this"
            " worker (exact for a single engine / DP=1); divide total rate"
            " (read + write) by chip HBM bandwidth for Sampler MBU. Absent"
            " until non-zero vLLM perf stats are observed or when the worker is"
            " stopped."
        ),
        group_by=("direction",),
        y_label="bytes/s",
        plot_type="STACKED_AREA",
        aggregations=(("ALIGN_RATE", "REDUCE_MEAN"),),
    )
)
ROLLOUT_VLLM_TTFT_SUM_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.ttft.sum_sec",
        kind="counter",
        role="rollout",
        unit="s",
        description=(
            "Cumulative vLLM time-to-first-token (TTFT) latency seconds summed"
            " across DP ranks (from vllm:time_to_first_token_seconds_sum,"
            " recorded live on each request's first generated token; includes"
            " queueing, preemption, and pause(mode='keep') weight-sync wait)."
            " Divide rate by tunix.worker.vllm.ttft.count rate for weighted"
            " mean TTFT. Absent when vLLM stats are unavailable or the worker"
            " is stopped."
        ),
        y_label="s/s",
    )
)
ROLLOUT_VLLM_TTFT_COUNT_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.ttft.count",
        kind="counter",
        role="rollout",
        unit="{request}",
        description=(
            "Cumulative vLLM time-to-first-token (TTFT) observation count"
            " summed across DP ranks (from"
            " vllm:time_to_first_token_seconds_count). Pair with"
            " tunix.worker.vllm.ttft.sum_sec for weighted mean TTFT. Absent"
            " when vLLM stats are unavailable or the worker is stopped."
        ),
        y_label="requests/s",
    )
)
ROLLOUT_VLLM_ITL_SUM_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.itl.sum_sec",
        kind="counter",
        role="rollout",
        unit="s",
        description=(
            "Cumulative vLLM inter-token latency (ITL) seconds summed across DP"
            " ranks (from vllm:inter_token_latency_seconds_sum, recorded live"
            " on each non-prefill decode step; includes preemption and"
            " pause(mode='keep') weight-sync pauses; equals TPOT without"
            " speculative decoding, or seconds per decode step with it). Divide"
            " rate by tunix.worker.vllm.itl.count rate for weighted mean ITL."
            " Absent when vLLM stats are unavailable or the worker is stopped."
        ),
        y_label="s/s",
    )
)
ROLLOUT_VLLM_ITL_COUNT_SPEC = register(
    InstrumentSpec(
        name="tunix.worker.vllm.itl.count",
        kind="counter",
        role="rollout",
        unit="{step}",
        description=(
            "Cumulative vLLM inter-token latency (ITL) observation count summed"
            " across DP ranks (from vllm:inter_token_latency_seconds_count, one"
            " observation per non-prefill decode step per request). Pair with"
            " tunix.worker.vllm.itl.sum_sec for weighted mean ITL. Absent when"
            " vLLM stats are unavailable or the worker is stopped."
        ),
        y_label="steps/s",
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
# Generic sandbox / environment instruments emitted by external environment
# backends into the host process's OpenTelemetry MeterProvider.
ENV_ACQUIRE_SEC_SPEC = register(
    InstrumentSpec(
        name="tunix.env.acquire_sec",
        kind="histogram",
        role="env",
        unit="s",
        description=(
            "Latency to acquire a sandbox pod or claim (including transient"
            " retries), grouped by warm-pool hit classification."
        ),
        group_by=("warm",),
        y_label="seconds",
        aggregations=(
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )
)
ENV_ACQUIRES_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.env.acquires.total",
        kind="counter",
        role="env",
        unit="{acquire}",
        description=(
            "Cumulative sandbox acquire requests by outcome (warm, cold,"
            " unknown, failed)."
        ),
        group_by=("outcome",),
        y_label="acquires/s",
        plot_type="STACKED_AREA",
    )
)
ENV_WARMPOOL_REPLICAS_SPEC = register(
    InstrumentSpec(
        name="tunix.env.warmpool.replicas",
        kind="gauge",
        role="env",
        unit="{sandbox}",
        description=(
            "Run-wide sandbox warm-pool replica counts by state (demand vs."
            " ready)."
        ),
        group_by=("state",),
        y_label="sandboxes",
        aggregations=(("ALIGN_MEAN", "REDUCE_MEAN"),),
    )
)
ENV_ACTIVE_LEASES_SPEC = register(
    InstrumentSpec(
        name="tunix.env.active_leases",
        kind="gauge",
        role="env",
        unit="{lease}",
        description="Number of sandbox leases currently held by this worker.",
        group_by=(),
        y_label="leases",
        aggregations=(("ALIGN_MEAN", "REDUCE_SUM"),),
    )
)
ENV_PREMATURE_ENDS_TOTAL_SPEC = register(
    InstrumentSpec(
        name="tunix.env.premature_ends.total",
        kind="counter",
        role="env",
        unit="{event}",
        description=(
            "Cumulative sandboxes that terminated before episode close, grouped"
            " by reason."
        ),
        group_by=("reason",),
        y_label="events/s",
        plot_type="STACKED_BAR",
    )
)
