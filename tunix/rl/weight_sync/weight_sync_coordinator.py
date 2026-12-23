# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Drives weight sync rounds across the orchestrator's worker registry.

`WeightSyncHandler` knows how to talk to a transport; it does not know who the
participants are. This module supplies that half: it looks workers up by role
in the `WorkerRegistry`, collects transport-neutral work-unit metadata from
each side (reusing verified destination metadata across steady-state rounds),
registers sources and new or changed destinations, and drives the round. The
default deployment uses `RaidenHandler`, but no coordinator, worker protocol, or
public result below contains a Raiden type or planner option.

One round, in order:

    source                          destination
    ------                          -----------
    prepare_weight_sync()                                    (both sides still
      rebind arrays, FFI D2H,                                serving; metadata
      return this round's metadata                           and registration
      [source_prepared is set]                               happen before any
                                                             downtime)
                                    [cached: get_weight_sync_status()]
                                    [cold/stale: bind_weight_sync() +
                                      get_weight_sync_metadata()]
    [register sources + new/changed destinations]
                                    pre_weight_sync()
                                      stop admitting, drain,
                                      free prefix + KV cache
    [handler.transfer]  --------->  (transport delivers the prepared weights)
    [release_weight_sync() overlaps here if releases_source_after_transfer]
                                    weight_sync()
                                      materialize into the STAGING copy only;
                                      record pending policy version
                                    post_weight_sync()
                                      atomically publish staging as serving,
                                      rebuild KV cache, resume admitting
    [await or run release_weight_sync()]

When `auto_h2d=False` (deferred-H2D mode), every destination must report
`auto_h2d=False` in its `WorkUnitMetadata` so `handler.transfer` stages bytes
into destination host DRAM without touching live device HBM. The coordinator
then runs `handler.transfer` before `pre_weight_sync`, overlapping Host-to-Host
transfer with active rollout generation so downtime starts only at
`pre_weight_sync` -> `weight_sync` (H2D) -> `post_weight_sync`.

On failure before any `weight_sync()` started, every destination that was asked
to prepare is told to `abort_weight_sync()`: discard staging, rebuild the KV
cache, resume serving the old weights. (If `handler.transfer` fails before
`pre_weight_sync` when `auto_h2d=False`, destinations were never quiesced, so
no rollback is needed and the round aborts with zero downtime.)

The staging contract, and what it is NOT. Rollback is only possible because
`weight_sync()` MUST NOT touch the serving copy: publishing is
`post_weight_sync()`'s job and must be atomic per worker. This is a REQUIREMENT
on destination implementations, not something the transport does for them:
`h2d()` writes whatever arrays the synchronizer is currently bound to. Two
known ways a real destination can satisfy it: bind the synchronizer to a
dedicated staging array set and publish with an on-device copy, or use
`WeightSynchronizer.bind_weights()` (rebinds arrays in place, ports stable) to
ping-pong between two buffer sets with a pointer-swap publish. Until a real
McJAX destination passes two rounds under this contract on TPU, treat
multi-round ping-pong as unproven; the fakes here prove the coordinator,
nothing more.

Failure states are not collapsed, and neither are the two axes they live on.
Version consistency (who serves which policy version) and worker health (who is
serving at all) are separate dimensions; `WeightSyncResult.workers` carries the
per-worker record and `state` the round-level summary:

  ABORTED               rollback ran and every destination confirmed it.
  PARTIALLY_COMMITTED   some destinations published, others did not. Mixed
                        versions; no coordinator call can fix it.
  FAILED_NEEDS_RESTART  at least one destination could not be rolled back or
                        is in an unknown state; it may be stuck unserving.
  UNKNOWN_TRANSFER_STATE the transfer call timed out. The executor thread may
                        STILL BE WRITING into destination staging, so nothing
                        was aborted and source staging was NOT released;
                        anything else would destroy memory in use.

After any of the last three, the coordinator is poisoned: further `sync()`
calls raise until `reset_after_recovery()` is called, because starting a new
round against workers in unknown states can corrupt them further (or regress
policy versions).

Rounds are STRICTLY SYNCHRONOUS by design: rollout resumes only once the
serving fleet is on one policy version, so a round either publishes
everywhere or rolls back, and a split fleet is a failure rather than a mode.
That is what the current path needs, and it is the only setting in which the
per-worker records above mean what they say.

TODO(haochengd): support mixed-version serving as an opt-in alternative.
Letting fast destinations serve version N+1 while slow ones still serve N
removes the global barrier and the wait on the slowest worker, at the price
of off-policy rollouts. It is not a relaxation of the checks here but a
second consistency policy, and it needs all of: per-trajectory policy-version
tagging so the trainer can tell which policy produced a sample, an explicit
staleness bound (how many versions behind a destination may serve before it
is drained), a trainer-side contract for what to do with stale trajectories,
and a round state that reports a version spread instead of treating one as
PARTIALLY_COMMITTED. Until those exist, a split fleet stays a failure.

Worker-side contract: workers keep their current round keyed by the
(req_id, uuid) carried in `WeightSyncRequest.extra_config`, make every phase
idempotent for that key, reject phase calls carrying a stale key OR an
unknown key that cannot open a round (only a pre or an abort may), and report
their round through `get_weight_sync_status()`. `WorkerRoundTracker` in this
module implements exactly that and is what the fakes and the on-cluster mock
embed. The report is what the coordinator consults whenever a phase call
fails: an RPC error means "the reply is lost", not "the work did not happen".
One more obligation the tracker cannot carry for the worker: the coordinator
never issues overlapping phase calls for a live round, but a TIMED-OUT phase
RPC may still be executing when the rollback's abort arrives, so destinations
must serialize their phase bodies themselves (the on-cluster samplers hold an
asyncio.Lock across each phase).

This module sits after the worker lifecycle in `lifecycle.py`, it does not
replace it. `LifecycleDriver.bring_up` runs initialize -> compile -> start;
weight sync begins once workers are up and serving.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Mapping
import contextlib
import dataclasses
import enum
import functools
import itertools
import math
import numbers
import os
import statistics
import threading
import time
from typing import Any, Optional, Sequence, TYPE_CHECKING, TypedDict

from absl import logging
from tunix.rl.common import datatypes
from tunix.rl.common import otel_events
from tunix.rl.common import otel_metrics
from tunix.rl.common import otel_registry
from tunix.rl.common import timeouts as timeouts_lib
from tunix.rl.infra.worker import remote_execution
from tunix.rl.weight_sync import basic_handler
from tunix.rl.weight_sync import delta_round_policy
from tunix.rl.weight_sync import weight_sync

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  # Type-only: rollout workers import this module and must not import the
  # orchestrator at runtime (packaged `tunix.rl.infra.worker` would cycle).
  from tunix.rl.infra.orchestrator import worker_registry  # pylint: disable=g-bad-import-order,g-import-not-at-top

_SOURCE_RELEASE_MAX_ATTEMPTS = 3
_SOURCE_RELEASE_RETRY_BACKOFF_S = 0.05
# Bounded retries for fast transient transport blips on idempotent pre-transfer
# destination RPCs (1 initial + 2 retries, 0.5s then 1.0s backoff, within a
# 5.0s per-destination elapsed budget so slow keepalive/connect failures on a
# dead peer are not multiplied) before evicting an active replica.
_PRE_TRANSFER_MAX_RETRIES = 2
_PRE_TRANSFER_RETRY_BACKOFF_S = 0.5
_PRE_TRANSFER_RETRY_BUDGET_S = 5.0
_PHASE_EVENT_NAMES: dict[str, str] = {
    "pre_weight_sync": "pre",
    "weight_sync": "install",
    "post_weight_sync": "post",
    "abort_weight_sync": "abort",
}

# Rollout-side latency keys (milliseconds) carried inside the `weight_sync`
# return payload under `"weight_sync_metrics"`.
_ROLLOUT_METRIC_KEYS: tuple[str, ...] = (
    "h2h_recv_span_ms",
    "h2d_active_ms",
    "h2d_span_ms",
    "h2d_work_ms",
    "h2d_tail_ms",
    "delta_validate_ms",
    "delta_apply_ms",
    "delta_h2d_ms",
)


def _fmt_opt_s(val: Optional[float]) -> str:
  return "n/a" if val is None else f"{val:.3f}"


def _fmt_pair_s(p50: Optional[float], mx: Optional[float]) -> str:
  if p50 is None or mx is None:
    return "n/a"
  return f"{p50:.3f}/{mx:.3f}"


def _p50_and_max(
    values: Sequence[float],
) -> tuple[Optional[float], Optional[float]]:
  """Returns `(median, max)` of `values`, or `(None, None)` when empty."""
  if not values:
    return None, None
  return float(statistics.median(values)), max(values)


def _extract_replica_metrics_s(h2d_value: Any) -> dict[str, float]:
  """Extracts rollout per-round latencies (seconds) from a `weight_sync` reply."""
  if not isinstance(h2d_value, Mapping):
    return {}
  raw = h2d_value.get("weight_sync_metrics")
  if not isinstance(raw, Mapping):
    return {}
  parsed: dict[str, float] = {}
  for key in _ROLLOUT_METRIC_KEYS:
    metric_val = raw.get(key)
    is_numpy_bool = (
        type(metric_val).__module__ == "numpy"
        and type(metric_val).__name__ in ("bool", "bool_")
    )
    if (
        isinstance(metric_val, bool)
        or is_numpy_bool
        or not isinstance(metric_val, numbers.Real)
    ):
      continue
    try:
      fval = float(metric_val)
    except (OverflowError, TypeError, ValueError):
      continue
    if math.isfinite(fval) and fval >= 0.0:
      parsed[key] = fval / 1000.0 + 0.0
  return parsed


@dataclasses.dataclass(frozen=True)
class WeightSyncRoundMetrics:
  """Per-round latency breakdown aggregated across trainer and rollout replicas.

  All durations are in seconds. Optional fields remain `None` when not reported
  by workers so downstream telemetry never fabricates zeros for missing data.

  Attributes:
    round_index: Zero-based coordinator round ordinal.
    mode: Round transfer mode (`"FULL"` or `"DELTA"`).
    wall_s: End-to-end coordinator round wall time in seconds.
    d2h_s: Max source-side D2H staging duration reported across source units.
    transfer_s: Coordinator wall time spent in `handler.transfer()`.
    h2h_recv_span_s_p50: Median rollout H2H receive span in seconds.
    h2h_recv_span_s_max: Max rollout H2H receive span in seconds.
    h2d_active_s_p50: Median rollout active H2D duration in seconds.
    h2d_active_s_max: Max rollout active H2D duration in seconds.
    h2d_span_s_p50: Median rollout H2D wall span in seconds.
    h2d_span_s_max: Max rollout H2D wall span in seconds.
    h2d_work_s_p50: Median rollout summed H2D work time in seconds.
    h2d_work_s_max: Max rollout summed H2D work time in seconds.
    h2d_tail_s_p50: Median rollout H2D tail wait duration in seconds.
    h2d_tail_s_max: Max rollout H2D tail wait duration in seconds.
    delta_validate_s_p50: Median rollout delta patch validation duration.
    delta_validate_s_max: Max rollout delta patch validation duration.
    delta_apply_s_p50: Median rollout delta patch apply duration.
    delta_apply_s_max: Max rollout delta patch apply duration.
    delta_h2d_s_p50: Median rollout delta H2D duration.
    delta_h2d_s_max: Max rollout delta H2D duration.
    reported_replicas: Number of rollout replicas that reported metrics.
    total_replicas: Total rollout destinations participating in the round.
  """

  round_index: int
  mode: str
  wall_s: float
  d2h_s: Optional[float] = None
  transfer_s: Optional[float] = None
  h2h_recv_span_s_p50: Optional[float] = None
  h2h_recv_span_s_max: Optional[float] = None
  h2d_active_s_p50: Optional[float] = None
  h2d_active_s_max: Optional[float] = None
  h2d_span_s_p50: Optional[float] = None
  h2d_span_s_max: Optional[float] = None
  h2d_work_s_p50: Optional[float] = None
  h2d_work_s_max: Optional[float] = None
  h2d_tail_s_p50: Optional[float] = None
  h2d_tail_s_max: Optional[float] = None
  delta_validate_s_p50: Optional[float] = None
  delta_validate_s_max: Optional[float] = None
  delta_apply_s_p50: Optional[float] = None
  delta_apply_s_max: Optional[float] = None
  delta_h2d_s_p50: Optional[float] = None
  delta_h2d_s_max: Optional[float] = None
  reported_replicas: int = 0
  total_replicas: int = 0

  def to_otel_breakdown(
      self,
  ) -> dict[otel_registry.WeightSyncBreakdownStage, float]:
    """Returns reported worker sub-phase latencies (seconds, max per round)."""
    entries: tuple[
        tuple[otel_registry.WeightSyncBreakdownStage, Optional[float]], ...
    ] = (
        ("d2h", self.d2h_s),
        ("h2h_recv_span", self.h2h_recv_span_s_max),
        ("h2d_active", self.h2d_active_s_max),
        ("h2d_span", self.h2d_span_s_max),
        ("h2d_work", self.h2d_work_s_max),
        ("h2d_tail", self.h2d_tail_s_max),
        ("delta_validate", self.delta_validate_s_max),
        ("delta_apply", self.delta_apply_s_max),
        ("delta_h2d", self.delta_h2d_s_max),
    )
    return {stage: val for stage, val in entries if val is not None}

  def format_log_line(self) -> str:
    """Formats the single-line orchestrator summary for this round."""
    rollout_pairs = (
        ("h2h_recv_span_s", self.h2h_recv_span_s_p50, self.h2h_recv_span_s_max),
        ("h2d_active_s", self.h2d_active_s_p50, self.h2d_active_s_max),
        ("h2d_span_s", self.h2d_span_s_p50, self.h2d_span_s_max),
        ("h2d_work_s", self.h2d_work_s_p50, self.h2d_work_s_max),
        ("h2d_tail_s", self.h2d_tail_s_p50, self.h2d_tail_s_max),
        (
            "delta_validate_s",
            self.delta_validate_s_p50,
            self.delta_validate_s_max,
        ),
        ("delta_apply_s", self.delta_apply_s_p50, self.delta_apply_s_max),
        ("delta_h2d_s", self.delta_h2d_s_p50, self.delta_h2d_s_max),
    )
    rollout_summary = " ".join(
        f"{stem}(p50/max)={_fmt_pair_s(p50, mx)}"
        for stem, p50, mx in rollout_pairs
    )
    return (
        f"WEIGHT_SYNC_METRICS R{self.round_index} mode={self.mode}"
        f" wall_s={self.wall_s:.3f}"
        f" d2h_s={_fmt_opt_s(self.d2h_s)}"
        f" transfer_s={_fmt_opt_s(self.transfer_s)}"
        f" {rollout_summary}"
        f" reported={self.reported_replicas}/{self.total_replicas}"
    )


def _summarize_round_metrics(
    *,
    round_index: int,
    delta_decision: Optional[delta_round_policy.RoundDecision],
    wall_s: float,
    src_metadata: Sequence[weight_sync.WorkUnitMetadata],
    transfer_s: Optional[float],
    h2d_values: Sequence[Any],
    total_replicas: int,
) -> WeightSyncRoundMetrics:
  """Aggregates trainer `d2h_s`, coordinator `transfer_s`, and rollout metrics."""
  is_delta = (
      delta_decision is not None
      and delta_decision.kind is delta_round_policy.RoundKind.DELTA
  )
  mode = "DELTA" if is_delta else "FULL"
  d2h_vals = [m.d2h_s for m in src_metadata if m.d2h_s is not None]
  d2h_s = max(d2h_vals) if d2h_vals else None

  samples: dict[str, list[float]] = {k: [] for k in _ROLLOUT_METRIC_KEYS}
  reported_replicas = 0
  for val in h2d_values:
    parsed = _extract_replica_metrics_s(val)
    if not parsed:
      continue
    reported_replicas += 1
    for key, sec in parsed.items():
      samples[key].append(sec)

  h2h_p50, h2h_max = _p50_and_max(samples["h2h_recv_span_ms"])
  h2d_act_p50, h2d_act_max = _p50_and_max(samples["h2d_active_ms"])
  h2d_span_p50, h2d_span_max = _p50_and_max(samples["h2d_span_ms"])
  h2d_work_p50, h2d_work_max = _p50_and_max(samples["h2d_work_ms"])
  h2d_tail_p50, h2d_tail_max = _p50_and_max(samples["h2d_tail_ms"])
  dv_p50, dv_max = _p50_and_max(samples["delta_validate_ms"])
  da_p50, da_max = _p50_and_max(samples["delta_apply_ms"])
  dh_p50, dh_max = _p50_and_max(samples["delta_h2d_ms"])

  return WeightSyncRoundMetrics(
      round_index=round_index,
      mode=mode,
      wall_s=wall_s,
      d2h_s=d2h_s,
      transfer_s=transfer_s,
      h2h_recv_span_s_p50=h2h_p50,
      h2h_recv_span_s_max=h2h_max,
      h2d_active_s_p50=h2d_act_p50,
      h2d_active_s_max=h2d_act_max,
      h2d_span_s_p50=h2d_span_p50,
      h2d_span_s_max=h2d_span_max,
      h2d_work_s_p50=h2d_work_p50,
      h2d_work_s_max=h2d_work_max,
      h2d_tail_s_p50=h2d_tail_p50,
      h2d_tail_s_max=h2d_tail_max,
      delta_validate_s_p50=dv_p50,
      delta_validate_s_max=dv_max,
      delta_apply_s_p50=da_p50,
      delta_apply_s_max=da_max,
      delta_h2d_s_p50=dh_p50,
      delta_h2d_s_max=dh_max,
      reported_replicas=reported_replicas,
      total_replicas=total_replicas,
  )


_SourceAlignmentKey = tuple[str, str, remote_execution.ActorHandle]


def validate_align_replicate_max_bytes(
    value: int | None, *, name: str
) -> int | None:
  """Validates an optional non-negative int replicate threshold."""
  if value is None:
    return None
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(
        f"{name} must be a non-negative int or None, got {value!r}."
    )
  return value


async def _sleep_before_pre_transfer_retry(
    worker_id: str,
    handle: remote_execution.ActorHandle,
    method_name: str,
    attempt: int,
    started_s: float,
    exc: BaseException,
) -> bool:
  """Sleeps with backoff and returns True if `exc` should be retried."""
  # Skip timeouts, permanently closed handles, and slow transport failures
  # (e.g. keepalive/connect UNAVAILABLE) that exceed the retry budget.
  if (
      attempt >= _PRE_TRANSFER_MAX_RETRIES
      or isinstance(exc, remote_execution.ClosedActorError)
      or remote_execution.is_timeout_error(exc)
      or handle.is_closed
      or not remote_execution.is_transport_error(exc, handle=handle)
  ):
    return False
  delay_s = _PRE_TRANSFER_RETRY_BACKOFF_S * (2**attempt)
  elapsed_s = asyncio.get_running_loop().time() - started_s
  if elapsed_s + delay_s > _PRE_TRANSFER_RETRY_BUDGET_S:
    return False
  logging.warning(
      "%s on %s failed with transient transport error (attempt %d/%d),"
      " retrying in %.2fs: %r",
      method_name,
      worker_id,
      attempt + 1,
      _PRE_TRANSFER_MAX_RETRIES + 1,
      delay_s,
      exc,
  )
  await asyncio.sleep(delay_s)
  return not handle.is_closed


async def _call_dest_with_retry(
    target: _Target,
    method_name: str,
    timeout: float,
    kwargs: Mapping[str, Any],
) -> Any:
  """Invokes one pre-transfer destination RPC with bounded retries."""
  info, handle = target
  started_s = asyncio.get_running_loop().time()
  attempt = 0
  while True:
    try:
      return await asyncio.wait_for(
          handle.asubmit(method_name, **kwargs), timeout
      )
    except Exception as exc:  # pylint: disable=broad-except
      if not await _sleep_before_pre_transfer_retry(
          info.worker_id, handle, method_name, attempt, started_s, exc
      ):
        raise
      attempt += 1


def _is_missing_rpc_error(exc: BaseException, method_name: str) -> bool:
  """Returns True when an actor RPC failed because `method_name` is absent."""
  msg = str(exc)
  if isinstance(exc, AttributeError):
    return (
        f"has no attribute '{method_name}'" in msg
        or f'has no attribute "{method_name}"' in msg
        or f"Method '{method_name}' not found" in msg
        or f'Method "{method_name}" not found' in msg
    )
  if isinstance(exc, remote_execution.RemoteCallError):
    return remote_execution.is_missing_method_error(exc, method_name)
  return False


def _resolve_rollout_mesh_shapes(
    worker_ids: Sequence[str],
    results: Sequence[Mapping[str, list[int]] | None | BaseException],
) -> Mapping[str, list[int]] | None:
  """Resolves rollout mesh shapes (caller re-raises non-missing errors)."""
  if not worker_ids:
    return None
  missing = [
      (wid, res)
      for wid, res in zip(worker_ids, results, strict=True)
      if isinstance(res, BaseException)
  ]
  if len(missing) == len(worker_ids):
    logging.warning(
        "align_trainer_sharding_to_rollout=True skipped because destination"
        " workers do not support get_weight_mesh_shapes: %s",
        missing[0][1],
    )
    return None
  if missing:
    raise RuntimeError(
        "Mixed rollout fleet during trainer ICI alignment: destination(s)"
        f" {[wid for wid, _ in missing]} do not support"
        " get_weight_mesh_shapes while other rollout workers responded."
    ) from missing[0][1]
  values: list[Mapping[str, list[int]] | None] = [
      res or None for res in results if not isinstance(res, BaseException)
  ]
  canonical = values[0]
  for wid, normalized in zip(worker_ids[1:], values[1:], strict=True):
    if normalized != canonical:
      raise RuntimeError(
          f"Rollout worker {wid!r} reported conflicting weight mesh shapes"
          f" ({normalized}) compared to {worker_ids[0]!r} ({canonical})."
      )
  if not canonical:
    logging.warning(
        "align_trainer_sharding_to_rollout=True but rollout workers returned"
        " no weight mesh shapes; skipping trainer ICI alignment."
    )
  return canonical


class NullHandler(weight_sync.WeightSyncHandler):
  """Runs every phase without moving bytes."""

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    """Transport mode reported for coordinator telemetry."""
    return weight_sync.WeightSyncMode.NOOP

  def register_work_unit(self, metadata: Any) -> None:
    del metadata

  def transfer(
      self,
      src_units: Any,
      dst_units: Any,
      req_id: str | None = None,
      generation: Any = None,
  ) -> weight_sync.TransferResult:
    del src_units, dst_units, generation
    return weight_sync.TransferResult(req_id=req_id or "", success=True)


def create_default_handler(
    mode: str | weight_sync.WeightSyncMode | None = None,
) -> weight_sync.WeightSyncHandler:
  """Creates the default coordinator weight sync handler.

  Supports `WeightSyncMode.RAIDEN` for production TPU RMA weight sync,
  `WeightSyncMode.FS` for checkpoint-staged sync (`FSHandler`), and
  `WeightSyncMode.NOOP` / `WeightSyncMode.NONE` for protocol-only no-op
  transfers (`NullHandler`).
  Raises `NotImplementedError` for valid modes without a coordinator transport
  handler yet, and `ValueError` for unknown mode strings.
  """
  raw_mode = mode or os.getenv("WEIGHT_SYNC_MODE", "raiden")
  try:
    resolved_mode = (
        raw_mode
        if isinstance(raw_mode, weight_sync.WeightSyncMode)
        else weight_sync.WeightSyncMode(str(raw_mode).lower())
    )
  except ValueError as exc:
    raise ValueError(f"Unknown weight sync mode: {raw_mode!r}") from exc
  if resolved_mode == weight_sync.WeightSyncMode.RAIDEN:
    from tunix.rl.weight_sync import raiden_handler

    handler = raiden_handler.RaidenHandler(
        transfer_options=raiden_handler.make_host_staged_transfer_options()
    )
    logging.info("Built RaidenHandler natively; port %d", handler.port)
    return handler
  if resolved_mode == weight_sync.WeightSyncMode.FS:
    from tunix.rl.weight_sync import fs_handler  # pylint: disable=g-import-not-at-top

    logging.info("Built FSHandler for checkpoint-staged weight sync.")
    return fs_handler.FSHandler()
  if resolved_mode == weight_sync.WeightSyncMode.BASIC:
    logging.info(
        "Built BasicWeightSyncHandler for cross-framework basic weight"
        " sync."
    )
    return basic_handler.BasicWeightSyncHandler()
  if resolved_mode in (
      weight_sync.WeightSyncMode.NONE,
      weight_sync.WeightSyncMode.NOOP,
  ):
    logging.info(
        "Built protocol-only NullHandler; weight sync running protocol-only."
    )
    return NullHandler()
  raise NotImplementedError(
      f"Weight sync handler for mode={resolved_mode.value!r} is not"
      " implemented in WeightSyncCoordinator yet."
  )


_Participant = tuple[str, remote_execution.ActorHandle]


# The worker-report phases a failed RPC may be reconciled against, per
# coordinator call: exactly the states proving THIS call's work happened (or
# was passed by a later phase of the same round). Explicit sets rather than a
# rank comparison, because "committed" and "aborted" are both terminal but
# prove opposite things: a failed post reconciled against an "aborted" report
# is a real failure, and a failed abort reconciled against "committed" means
# the publish stands and rollback did NOT happen.
_PHASE_ACCEPTS = {
    "pre_weight_sync": frozenset({"prepared", "h2d_done", "committed"}),
    "weight_sync": frozenset({"h2d_done", "committed"}),
    "post_weight_sync": frozenset({"committed"}),
    "abort_weight_sync": frozenset({"aborted"}),
}

# Forward progression of a round on the worker side; `WorkerRoundTracker` uses
# it for duplicate detection. The two terminals share a rank and are NOT
# interchangeable -- the tracker special-cases the conflict (commit after abort
# is refused, abort after commit is a no-op) before this ordering is consulted.
_PHASE_ORDER = {
    "idle": 0,
    "prepared": 1,
    "h2d_done": 2,
    "committed": 3,
    "aborted": 3,
}

# The only phases a round the worker has never seen may arrive as. "prepared"
# is the phase that opens a round; "aborted" is admitted too because a
# cancellation can reach the worker before pre does, and refusing it would
# leave a round nobody can close. A mid-round phase for an unknown round is a
# stray -- a duplicated weight_sync, a late post from an abandoned round -- and
# admitting it would raise the worker's high-water mark past rounds that are
# still legitimately coming.
_ROUND_OPENING_PHASES = frozenset({"prepared", "aborted"})


def _manifest_entries(
    metadata_list: Sequence[weight_sync.WorkUnitMetadata],
    side: str,
    problems: list[str],
) -> dict[str, tuple[Optional[tuple[int, ...]], Optional[int]]]:
  """variable name -> (global shape, item_size), across a side's units.

  Multi-tensor units contribute their variables manifest; single-tensor
  units contribute under their WorkUnitId.data_name. Units of one side share
  names (one per host); the shapes are GLOBAL, so every host must agree --
  a disagreement is recorded as a problem instead of being collapsed away.
  """
  entries: dict[str, tuple[Optional[tuple[int, ...]], Optional[int]]] = {}

  def record(name, shape, item_size):
    value = (shape, item_size)
    if name in entries and entries[name] != value:
      problems.append(
          f"preflight: {side} units disagree on {name!r}:"
          f" {entries[name]} vs {value}"
      )
    entries[name] = value

  for metadata in metadata_list:
    if metadata.variables:
      for variable in metadata.variables:
        record(variable.name, tuple(variable.shape), variable.item_size)
    else:
      record(
          metadata.unit.data_name,
          tuple(metadata.global_shape) if metadata.global_shape else None,
          metadata.item_size,
      )
  return entries


def _manifest_payload_bytes(
    entries: Mapping[str, tuple[Optional[tuple[int, ...]], Optional[int]]],
) -> int:
  """Returns total logical weight bytes across deduplicated manifest entries."""
  return sum(
      math.prod(shape) * item_size
      for shape, item_size in entries.values()
      if shape is not None and item_size is not None
  )


_DeltaLayersSignature = Optional[tuple[tuple[str, int, tuple[int, ...]], ...]]
_ManifestEntrySig = tuple[str, Optional[tuple[int, ...]], Optional[int]]
_SourceManifestSignature = tuple[tuple[_ManifestEntrySig, ...], ...]
_PreflightCacheKey = tuple[_SourceManifestSignature, tuple[str, ...]]
_Target = tuple[datatypes.WorkerInfo, remote_execution.ActorHandle]
_DstUnits = tuple[weight_sync.WorkUnitMetadata, ...]
_DstMetaByDest = tuple[_DstUnits, ...]


@dataclasses.dataclass(frozen=True)
class _DstMetadataCacheEntry:
  """Cached bind/metadata state for one live destination incarnation."""

  instance_id: str
  handle: remote_execution.ActorHandle
  delta_layers_sig: _DeltaLayersSignature
  metadata: tuple[weight_sync.WorkUnitMetadata, ...]
  delta_variables_validated: bool = False
  registered_metadata: Optional[tuple[weight_sync.WorkUnitMetadata, ...]] = None


@dataclasses.dataclass(frozen=True)
class _VerifiedPreflight:
  """Cached result of a passing `_manifest_mismatches` check."""

  key: _PreflightCacheKey
  payload_bytes: int


class _ControlPlaneCache:
  """Steady-state coordinator caches with fail-closed invalidation and pruning.

  Caches destination bind/metadata (along with per-incarnation delta variable
  validation and destination registration state) and verified manifest
  preflight results (including `payload_bytes`). Every entry is gated on a
  non-empty `WorkerInfo.instance_id` so incarnation-less workers always re-bind,
  re-check, and re-register fresh. Departed workers are pruned each round and
  all caches are cleared on any uncommitted round or `reset_after_recovery()`.
  """

  def __init__(self) -> None:
    self.dst_metadata: dict[str, _DstMetadataCacheEntry] = {}
    self.last_verified_preflight: Optional[_VerifiedPreflight] = None
    self.last_committed_round: Optional[tuple[str, int]] = None

  def clear(self) -> None:
    """Drops all cached destination and preflight entries."""
    self.dst_metadata.clear()
    self.last_verified_preflight = None
    self.last_committed_round = None

  def partition_destinations(
      self,
      destination_targets: Sequence[_Target],
      delta_layers: Optional[Mapping[str, _DeltaLayerSpec]],
  ) -> tuple[
      list[_Target],
      list[_Target],
      _DeltaLayersSignature,
  ]:
    """Prunes departed destinations and splits targets into cached vs uncached."""
    delta_layers_sig: _DeltaLayersSignature = None
    if delta_layers:
      delta_layers_sig = tuple(
          sorted(
              (name, spec["capacity"], tuple(spec["trainer_shards"]))
              for name, spec in delta_layers.items()
          )
      )
    active_ids = {info.worker_id for info, _ in destination_targets}
    self.dst_metadata = {
        wid: entry
        for wid, entry in self.dst_metadata.items()
        if wid in active_ids
    }
    cached_targets: list[_Target] = []
    uncached: list[_Target] = []
    for info, handle in destination_targets:
      entry = self.dst_metadata.get(info.worker_id)
      if (
          info.instance_id
          and entry is not None
          and entry.instance_id == info.instance_id
          and entry.handle is handle
          and entry.delta_layers_sig == delta_layers_sig
      ):
        cached_targets.append((info, handle))
      else:
        self.dst_metadata.pop(info.worker_id, None)
        uncached.append((info, handle))
    return cached_targets, uncached, delta_layers_sig

  def verify_cached_statuses(
      self,
      cached_targets: Sequence[_Target],
      status_reports: Sequence[Mapping[str, Any]],
  ) -> list[_Target]:
    """Evicts cached destinations whose live round status mismatches last commit."""
    expected = self.last_committed_round
    stale: list[_Target] = []
    for (info, handle), report in zip(
        cached_targets, status_reports, strict=True
    ):
      if expected is not None and (
          report.get("req_id"),
          report.get("uuid"),
          report.get("phase"),
      ) == (*expected, "committed"):
        continue
      self.dst_metadata.pop(info.worker_id, None)
      stale.append((info, handle))
    return stale

  def lookup_preflight(
      self,
      src_metadata: Sequence[weight_sync.WorkUnitMetadata],
      destination_targets: Sequence[_Target],
      by_dest: Sequence[tuple[weight_sync.WorkUnitMetadata, ...]],
  ) -> tuple[Optional[_SourceManifestSignature], Optional[int]]:
    """Returns `(src_sig, cached_payload_bytes)` on a preflight cache check."""
    all_cacheable = all(
        bool(info.instance_id and per_dest)
        for (info, _), per_dest in zip(
            destination_targets, by_dest, strict=True
        )
    )
    if not all_cacheable:
      return None, None
    src_sig: _SourceManifestSignature = tuple(
        tuple((v.name, v.shape, v.item_size) for v in m.variables)
        if m.variables
        else ((m.unit.data_name, m.global_shape, m.item_size),)
        for m in src_metadata
    )
    has_uncached = any(
        info.worker_id not in self.dst_metadata
        for info, _ in destination_targets
    )
    if has_uncached or self.last_verified_preflight is None:
      return src_sig, None
    dst_sig = tuple(info.worker_id for info, _ in destination_targets)
    if (src_sig, dst_sig) == self.last_verified_preflight.key:
      return src_sig, self.last_verified_preflight.payload_bytes
    return src_sig, None

  def record_verified_destinations(
      self,
      destination_targets: Sequence[_Target],
      by_dest: Sequence[tuple[weight_sync.WorkUnitMetadata, ...]],
      delta_layers_sig: _DeltaLayersSignature,
      src_sig: Optional[_SourceManifestSignature],
      payload_bytes: int,
  ) -> None:
    """Stores newly verified destination metadata and preflight key/bytes."""
    for (info, handle), per_dest in zip(
        destination_targets, by_dest, strict=True
    ):
      if (
          info.worker_id not in self.dst_metadata
          and info.instance_id
          and per_dest
      ):
        self.dst_metadata[info.worker_id] = _DstMetadataCacheEntry(
            instance_id=info.instance_id,
            handle=handle,
            delta_layers_sig=delta_layers_sig,
            metadata=per_dest,
        )
    if src_sig is None:
      self.last_verified_preflight = None
      return
    dst_sig = tuple(info.worker_id for info, _ in destination_targets)
    self.last_verified_preflight = _VerifiedPreflight(
        key=(src_sig, dst_sig),
        payload_bytes=payload_bytes,
    )

  def validate_destination_superset(
      self,
      destination_targets: Sequence[_Target],
      dst_meta_by_dest: Sequence[tuple[weight_sync.WorkUnitMetadata, ...]],
  ) -> None:
    """Validates destination superset variables once per cached incarnation."""
    for (info, _), per_dest in zip(
        destination_targets, dst_meta_by_dest, strict=True
    ):
      entry = self.dst_metadata.get(info.worker_id)
      if entry is not None and entry.delta_variables_validated:
        continue
      for m in per_dest:
        delta_round_policy.validate_round_variables(m)
      if entry is not None:
        self.dst_metadata[info.worker_id] = dataclasses.replace(
            entry, delta_variables_validated=True
        )

  def select_registrations(
      self,
      src_metadata: Sequence[weight_sync.WorkUnitMetadata],
      destination_targets: Sequence[_Target],
      dst_meta_by_dest: Sequence[tuple[weight_sync.WorkUnitMetadata, ...]],
  ) -> tuple[
      list[weight_sync.WorkUnitMetadata],
      list[tuple[str, tuple[weight_sync.WorkUnitMetadata, ...]]],
  ]:
    """Returns units needing registration and cached destinations to mark."""
    to_register: list[weight_sync.WorkUnitMetadata] = list(src_metadata)
    pending_dests: list[
        tuple[str, tuple[weight_sync.WorkUnitMetadata, ...]]
    ] = []
    for (info, _), per_dest in zip(
        destination_targets, dst_meta_by_dest, strict=True
    ):
      entry = self.dst_metadata.get(info.worker_id)
      if (
          entry is not None
          and entry.registered_metadata is not None
          and (
              entry.registered_metadata is per_dest
              or entry.registered_metadata == per_dest
          )
      ):
        continue
      to_register.extend(per_dest)
      if entry is not None:
        pending_dests.append((info.worker_id, per_dest))
    return to_register, pending_dests

  def record_registered_destinations(
      self,
      registered: Sequence[
          tuple[str, tuple[weight_sync.WorkUnitMetadata, ...]]
      ],
  ) -> None:
    """Marks cached destinations whose units registered cleanly."""
    for worker_id, per_dest in registered:
      entry = self.dst_metadata.get(worker_id)
      if entry is not None:
        self.dst_metadata[worker_id] = dataclasses.replace(
            entry, registered_metadata=per_dest
        )

  def mark_committed(self, req_id: str, uuid: int) -> None:
    """Records the committed round key for next-round status verification."""
    self.last_committed_round = (req_id, uuid)


def _manifest_mismatches(
    src_metadata: Sequence[weight_sync.WorkUnitMetadata],
    dst_metadata: Sequence[weight_sync.WorkUnitMetadata],
) -> tuple[list[str], int]:
  """Name/shape/item_size preflight across the two sides plus payload bytes.

  The controller pairs variables by EXACT name and silently skips
  mismatches -- a typo'd wire name loses a tensor while the round still
  reports success. This check runs before any destination is quiesced, so
  a mismatch costs nothing but the round attempt.

  Args:
    src_metadata: Source work-unit metadata collected from trainer hosts.
    dst_metadata: Destination work-unit metadata collected from rollout hosts.

  Returns:
    A `(problems, payload_bytes)` tuple where `problems` lists any manifest
    discrepancies and `payload_bytes` is the deduplicated logical source model
    size in bytes.
  """
  problems: list[str] = []
  src = _manifest_entries(src_metadata, "source", problems)
  dst = _manifest_entries(dst_metadata, "destination", problems)
  for name in sorted(set(src) - set(dst)):
    problems.append(
        f"preflight: source variable {name!r} has no destination counterpart"
    )
  for name in sorted(set(dst) - set(src)):
    problems.append(
        f"preflight: destination variable {name!r} has no source counterpart"
    )
  for name in sorted(set(src) & set(dst)):
    src_shape, src_item = src[name]
    dst_shape, dst_item = dst[name]
    if src_shape != dst_shape:
      problems.append(
          f"preflight: {name!r} global shape differs: source {src_shape},"
          f" destination {dst_shape}"
      )
    if src_item != dst_item:
      problems.append(
          f"preflight: {name!r} item_size differs: source {src_item},"
          f" destination {dst_item}"
      )
  return problems, _manifest_payload_bytes(src)


def _auto_h2d_mismatches(
    dst_metadata: Sequence[weight_sync.WorkUnitMetadata],
) -> list[str]:
  """Verifies every destination work unit confirmed `auto_h2d=False`.

  When `auto_h2d=False`, `handler.transfer()` runs while destinations are still
  serving. A destination with `auto_h2d=True` (or unreported `None`) could
  stream incoming bytes directly into live device HBM during decoding, so the
  round refuses to proceed before any destination is quiesced.

  Args:
    dst_metadata: Destination work-unit metadata collected for this round.

  Returns:
    Human-readable preflight error strings for destinations that did not report
    `auto_h2d=False`.
  """
  return [
      f"preflight: destination unit {m.unit.job_name}:{m.unit.job_replica_id}"
      f" reported auto_h2d={m.auto_h2d!r}, expected False when auto_h2d=False"
      for m in dst_metadata
      if m.auto_h2d is None or m.auto_h2d
  ]


class StaleRoundError(RuntimeError):
  """A phase call carried a round key the worker cannot honor.

  Raised when the key is older than the round the worker is on, when it
  reuses the current uuid under a different req_id, when the phase cannot
  open the unknown round it names, or when the requested phase conflicts
  with a terminal phase this round already reached (committing an aborted
  round).
  """


class WorkerRoundTracker:
  """Worker-side round state: (req_id, uuid) keyed idempotency and staleness.

  Destinations embed one and bracket every phase with it:

      if self._tracker.admit(request, "committed"):
        ...do the work (which must itself be re-runnable)...
        self._tracker.complete(request, "committed")

  `admit` returns False when this round already reached (or passed) the phase,
  making duplicate deliveries of the same RPC a no-op; it raises
  `StaleRoundError` when the key is older than the round the worker is on, so
  a late retry from a previous round cannot touch current state. A NEWER key
  resets the tracker only when it arrives as "prepared", the phase that opens
  a round, or as "aborted", which may outrun pre. A newer key arriving
  mid-round -- "h2d_done" or "committed" for a round this worker never opened --
  is refused without touching any state: taking it would move the high-water
  mark past the smaller round still legitimately on its way, and that round
  would then be rejected as stale forever on this worker.

  `complete` is separate from `admit` on purpose: a worker that crashes
  between doing the work and recording it will re-report the previous phase,
  the coordinator will retry, and the work must tolerate re-running. That is
  the crash-consistency window; hiding it inside one call would not close it.

  Thread safety: the tracker serializes its own state, because a remote
  execution server is not guaranteed to deliver phase RPCs on one thread. The
  phase WORK around it is the worker's to serialize -- a timed-out phase RPC
  can still be executing when the rollback's abort arrives, so destinations
  must hold their own lock across each phase body.
  """

  def __init__(self):
    self._lock = threading.Lock()
    self._req_id: Optional[str] = None
    self._uuid: int = -1
    self._phase: str = "idle"
    self._policy_version: int = -1

  @staticmethod
  def _key_of(sync_request: Any) -> tuple[str, int]:
    extra = getattr(sync_request, "extra_config", None) or {}
    return (extra.get("req_id", ""), int(extra.get("uuid", 0)))

  def admit(self, sync_request: Any, phase: str) -> bool:
    req_id, uuid = self._key_of(sync_request)
    with self._lock:
      if self._req_id is not None and uuid < self._uuid:
        raise StaleRoundError(
            f"phase {phase!r} for round (req_id={req_id!r}, uuid={uuid})"
            f" rejected: this worker is on uuid {self._uuid}"
        )
      if (
          self._req_id is not None
          and uuid == self._uuid
          and req_id != self._req_id
      ):
        raise StaleRoundError(
            f"phase {phase!r} carries uuid {uuid} under req_id {req_id!r},"
            f" but this worker's round {uuid} is req_id {self._req_id!r};"
            " a round key must never be reused"
        )
      # `self._req_id is None` covers the sentinel: a tracker that has never
      # seen a round sits at uuid -1, and the two guards above are both
      # conditioned on a round existing, so without this clause an incoming
      # uuid of -1 would slip past every check and open a round as any phase.
      if self._req_id is None or uuid > self._uuid:
        if phase not in _ROUND_OPENING_PHASES:
          raise StaleRoundError(
              f"phase {phase!r} cannot open a round: (req_id={req_id!r},"
              f" uuid={uuid}) is unknown to this worker, which is on uuid"
              f" {self._uuid}; only a pre or an abort may start a round"
          )
        # A new round supersedes whatever came before it.
        self._req_id, self._uuid, self._phase = req_id, uuid, "idle"
        self._policy_version = getattr(sync_request, "policy_version", -1)
      # The two terminals are not ordered against each other. Committing an
      # aborted round is refused loudly -- the staging this round would publish
      # was already discarded. Aborting a committed round is a no-op -- the
      # publish stands, and rollback of a publish needs a new round, not a
      # late abort.
      if phase == "committed" and self._phase == "aborted":
        raise StaleRoundError(
            f"commit refused: round (req_id={req_id!r}, uuid={uuid}) was"
            " already aborted on this worker"
        )
      if phase == "aborted" and self._phase == "committed":
        return False
      if _PHASE_ORDER[phase] <= _PHASE_ORDER.get(self._phase, 0) and (
          self._phase != "idle"
      ):
        return False  # already there: duplicate delivery, no-op
      return True

  def complete(self, sync_request: Any, phase: str) -> None:
    req_id, uuid = self._key_of(sync_request)
    with self._lock:
      if uuid != self._uuid or (
          self._req_id is not None and req_id != self._req_id
      ):
        raise StaleRoundError(
            f"complete({phase!r}) for round (req_id={req_id!r}, uuid={uuid})"
            f" but the worker is on (req_id={self._req_id!r},"
            f" uuid={self._uuid})"
        )
      self._phase = phase
      self._policy_version = getattr(
          sync_request, "policy_version", self._policy_version
      )

  def report(self) -> dict[str, Any]:
    with self._lock:
      return {
          "req_id": self._req_id,
          "uuid": self._uuid,
          "phase": self._phase,
          "policy_version": self._policy_version,
      }


# The participant protocols live in the transport-neutral contracts module
# (weight_sync.py) so every layer shares one definition. Aliases keep the
# existing import sites and test doubles working unchanged.
WeightSyncSource = weight_sync.WeightSyncSource
WeightSyncDestination = weight_sync.WeightSyncDestination


class RoundState(enum.Enum):
  """Round-level summary.

  Per-worker truth lives in `WeightSyncResult.workers`.
  """

  IDLE = "idle"
  PREPARING = "preparing"
  PREPARED = "prepared"
  TRANSFERRING = "transferring"
  H2D_IN_PROGRESS = "h2d_in_progress"
  PENDING_COMMIT = "pending_commit"
  COMMITTED = "committed"
  ABORTED = "aborted"
  PARTIALLY_COMMITTED = "partially_committed"
  FAILED_NEEDS_RESTART = "failed_needs_restart"
  # The transfer call timed out with its executor thread possibly still
  # writing. Nothing was aborted and source staging was not released; doing
  # either could destroy memory a live transfer is using.
  UNKNOWN_TRANSFER_STATE = "unknown_transfer_state"


_POISONING_STATES = frozenset({
    RoundState.PARTIALLY_COMMITTED,
    RoundState.FAILED_NEEDS_RESTART,
    RoundState.UNKNOWN_TRANSFER_STATE,
})


@dataclasses.dataclass(frozen=True)
class PhaseTimeouts:
  """Per-phase deadlines, in seconds.

  Weight sync moves gigabytes; generic RPC defaults (tens of seconds) are not
  enough for D2H, transfer, or H2D, and a too-short deadline turns a slow
  round into a spurious rollback. These deadlines govern the coordinator's
  waiting only; a remote worker adapter must configure its own RPC deadline
  at least `max_rpc_phase_s()`.
  """

  bind: float = 300.0
  metadata: float = 300.0
  source_prepare: float = 900.0
  pre: float = timeouts_lib.DEFAULT_PRE_WEIGHT_SYNC_TIMEOUT_S
  transfer: float = 1800.0
  h2d: float = 1800.0
  post: float = 300.0
  abort: float = 180.0
  status: float = 30.0
  release: float = 120.0

  @classmethod
  def for_drain_timeout(cls, drain_timeout_s: float) -> PhaseTimeouts:
    """Builds `PhaseTimeouts` with `pre` sized for a rollout `drain_timeout_s`."""
    required_pre = timeouts_lib.pre_weight_sync_timeout_for(drain_timeout_s)
    return cls(
        pre=max(timeouts_lib.DEFAULT_PRE_WEIGHT_SYNC_TIMEOUT_S, required_pre)
    )

  def max_rpc_phase_s(self) -> float:
    """Returns the largest deadline among worker-RPC-backed phases."""
    return max(
        self.bind,
        self.metadata,
        self.source_prepare,
        self.pre,
        self.h2d,
        self.post,
        self.abort,
        self.status,
        self.release,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class WorkerRoundReport:
  """Per-destination outcome of one round.

  Version consistency and health are separate axes: a worker can hold the old
  weights and still be down.

  Attributes:
    worker_id: Registry id of the destination worker.
    phase: The worker's last known self-reported phase ("unknown" when the
      worker could not be reached at all).
    handle: The exact `ActorHandle` that participated in this round, so callers
      promoting `PENDING_WEIGHT_SYNC` workers can guard against ABA handle
      re-registration.
    error: Failure details for this worker, or "" if it did not fail.
    needs_restart: Whether the worker is in an unknown state and must be
      restarted before it can serve again.
  """

  worker_id: str
  phase: str
  handle: remote_execution.ActorHandle
  error: str = ""
  needs_restart: bool = False


class _DeltaLayerSpec(TypedDict):
  """Per-layer delta spec passed to destination `bind_weight_sync`.

  Uses `{"capacity", "trainer_shards"}` to match upstream
  `vllm-project/tpu-inference` (`RaidenWorkerSync(delta_layers=...)`, PR #4118),
  which translates them to `tpu_raiden`'s `{"patch_capacity", "sender_shards"}`
  keys when constructing `WeightSynchronizer`.
  """

  capacity: int
  trainer_shards: list[int]


def _unit_delta_layers(
    unit: weight_sync.WorkUnitMetadata,
) -> dict[str, _DeltaLayerSpec]:
  """Extracts validated `{weight_name: _DeltaLayerSpec}` from one source unit."""
  patched_weights = delta_round_policy.validate_round_variables(unit)
  suffix = weight_sync.PATCH_NAME_SUFFIX
  by_name = {v.name: v for v in unit.variables}
  specs: dict[str, _DeltaLayerSpec] = {}
  for weight_name in sorted(patched_weights):
    weight = by_name[weight_name]
    variable = by_name[weight_name + suffix]
    if variable.patch_capacity is None:
      raise ValueError(
          f"unit {unit.unit}: patch variable {variable.name!r} is missing"
          " patch_capacity"
      )
    if (
        variable.item_size != weight_sync.PATCH_ITEM_SIZE
        or variable.shape[:-1] != weight.mesh_shape
        or variable.mesh_shape != (*weight.mesh_shape, 1)
    ):
      raise ValueError(
          f"unit {unit.unit}: patch variable {variable.name!r} geometry"
          f" (shape={variable.shape}, mesh_shape={variable.mesh_shape},"
          f" item_size={variable.item_size}) does not match weight mesh_shape"
          f" {weight.mesh_shape}"
      )
    specs[weight_name] = {
        "capacity": variable.patch_capacity,
        "trainer_shards": list(variable.shape[:-1]),
    }
  return specs


@dataclasses.dataclass(frozen=True)
class WeightSyncResult:
  """Outcome of one coordinated round."""

  policy_version: int
  round_index: int
  req_id: str
  uuid: int
  state: RoundState
  transfer: Optional[weight_sync.TransferResult]
  source_units: tuple[weight_sync.WorkUnitId, ...]
  destination_units: tuple[weight_sync.WorkUnitId, ...]
  workers: tuple[WorkerRoundReport, ...] = ()
  failures: tuple[str, ...] = ()
  # What the round sent when delta weight sync is on; None when it is off or
  # the round failed before the kind was chosen.
  delta_decision: Optional[delta_round_policy.RoundDecision] = None
  # Per-round D2H/H2H/H2D breakdown populated on committed rounds; None on
  # uncommitted rounds.
  metrics: Optional[WeightSyncRoundMetrics] = None

  @property
  def success(self) -> bool:
    return self.state is RoundState.COMMITTED


class WeightSyncError(RuntimeError):
  """A round did not commit. Carries the round's result.

  Raised rather than returned: an unchecked `success=False` silently leaves
  the RL loop training against stale samplers. The caller decides between
  retrying, restarting workers, and stopping the loop; `result.state` and
  `result.workers` say which of those are on the table.
  """

  def __init__(self, message: str, result: WeightSyncResult):
    super().__init__(message)
    self.result = result


class _DeltaStaleStatusError(RuntimeError):
  """Cached destination reported stale round status before a delta round."""


@dataclasses.dataclass(frozen=True)
class _DeltaRoundContext:
  """Per-round delta participants and base generation from `begin_round`."""

  senders: tuple[delta_round_policy.Participant, ...]
  base_generation: Optional[int]


@dataclasses.dataclass
class _RoundState:
  """Mutable per-round state shared across coordinator phases."""

  policy_version: int
  round_index: int
  req_id: str
  uuid: int
  state: RoundState = RoundState.PREPARING
  transfer: Optional[weight_sync.TransferResult] = None
  source_units: tuple[weight_sync.WorkUnitId, ...] = ()
  destination_targets: list[_Target] = dataclasses.field(default_factory=list)
  dst_meta_by_handle: dict[int, _DstUnits] = dataclasses.field(
      default_factory=dict
  )
  failures: list[str] = dataclasses.field(default_factory=list)
  worker_reports: dict[str, WorkerRoundReport] = dataclasses.field(
      default_factory=dict
  )
  quiesce_attempted: bool = False
  release_source: bool = True
  release_task: Optional[asyncio.Task[list[BaseException | None]]] = None
  payload_bytes: int = 0
  # True exactly while the blocking transfer may be running in its executor
  # thread. Cancellation cannot reach that thread, so a cancel landing in this
  # window gets the timeout treatment, not the rollback treatment.
  transfer_in_flight: bool = False
  delta: Optional[_DeltaRoundContext] = None
  delta_decision: Optional[delta_round_policy.RoundDecision] = None
  transfer_s: Optional[float] = None
  metrics: Optional[WeightSyncRoundMetrics] = None

  @property
  def destinations(self) -> list[_Participant]:
    return [(i.worker_id, h) for i, h in self.destination_targets]

  @property
  def dst_meta_by_dest(self) -> _DstMetaByDest:
    if not self.dst_meta_by_handle:
      return ()
    return tuple(
        self.dst_meta_by_handle[id(h)] for _, h in self.destination_targets
    )

  @property
  def dst_metadata(self) -> list[weight_sync.WorkUnitMetadata]:
    return list(itertools.chain.from_iterable(self.dst_meta_by_dest))

  @property
  def destination_units(self) -> tuple[weight_sync.WorkUnitId, ...]:
    return tuple(m.unit for m in self.dst_metadata)

  def to_result(self) -> WeightSyncResult:
    return WeightSyncResult(
        policy_version=self.policy_version,
        round_index=self.round_index,
        req_id=self.req_id,
        uuid=self.uuid,
        state=self.state,
        transfer=self.transfer,
        source_units=self.source_units,
        destination_units=self.destination_units,
        workers=tuple(self.worker_reports.values()),
        failures=tuple(self.failures),
        delta_decision=self.delta_decision,
        metrics=self.metrics,
    )

  def to_error(self, message: str) -> WeightSyncError:
    return WeightSyncError(
        f"round {self.round_index} (req_id {self.req_id}, uuid {self.uuid}):"
        f" {message}; final state {self.state.value}",
        self.to_result(),
    )


class WeightSyncCoordinator:
  """Runs weight sync rounds against a `WorkerRegistry`.

  Async throughout: destination phases run concurrently (serializing them
  multiplies the fleet's downtime by the worker count), and the blocking
  `handler.transfer` runs in an executor so it does not stall the loop.

  Single-flight: a second `sync()` while one is in flight raises immediately.
  Overlapping rounds would have destinations freeing their KV cache while a
  transfer into them is still running.

  Poisoning: a round ending in PARTIALLY_COMMITTED, FAILED_NEEDS_RESTART, or
  UNKNOWN_TRANSFER_STATE poisons the coordinator; `sync()` raises until
  `reset_after_recovery()` is called. Driving new rounds into workers in
  unknown states compounds the damage and can regress policy versions.

  Round uuids are monotonic PER COORDINATOR INSTANCE. After a coordinator
  restart, construct with `first_uuid` greater than any uuid the fleet has
  seen (or restart the workers too); otherwise every worker's tracker
  rejects the new coordinator's rounds as stale.

  Transport-specific planner knobs are handler configuration rather than
  worker request data. The coordinator passes only stable work-unit ids, the
  round request id, and its monotonic generation.

  `AbstractRLEngine.sync_weights()` remains the outward-facing entry point;
  an engine implements it by calling `sync()` here and deciding what a raised
  `WeightSyncError` means for the training loop.

  Delta weight sync (off unless `delta_full_round_interval` is given): sources
  that delta-encode their weights publish, next to the weights, `#delta_patch`
  variables carrying explicit `TensorMetadata.patch_capacity` values. A
  `DeltaRoundPolicy` decides per round whether to send full weights (FULL) or
  patches (DELTA); the coordinator registers only the source variables that
  kind sends, keeping destinations on their full superset when
  `handler.accepts_destination_superset` is True. Any round that does not
  commit is followed by a FULL round.
  """

  def __init__(
      self,
      registry: worker_registry.WorkerRegistry,
      handler: weight_sync.WeightSyncHandler,
      source_role: str = datatypes.Role.ACTOR.value,
      destination_role: str = datatypes.Role.ROLLOUT.value,
      controller_id: str = "",
      req_id_prefix: str = "wsync",
      first_uuid: int = 1,
      timeouts: Optional[PhaseTimeouts] = None,
      auto_h2d: bool = True,
      meter_provider: otel_api_types.MeterProvider | None = None,
      otel_logger_provider: otel_logs_types.LoggerProvider | None = None,
      delta_full_round_interval: Optional[int] = None,
      align_trainer_sharding_to_rollout: bool = False,
      align_trainer_replicate_max_bytes: int | None = None,
      on_destination_failed: (
          Callable[[remote_execution.ActorHandle, str, bool], bool] | None
      ) = None,
  ):
    """Initializes the weight sync coordinator.

    Args:
      registry: Worker registry providing source and destination handles.
      handler: Transport handler that registers units and runs transfers.
      source_role: Registry role for weight sources (trainers).
      destination_role: Registry role for weight destinations (rollouts).
      controller_id: Controller identifier forwarded on `WeightSyncRequest`.
      req_id_prefix: Prefix for per-round `req_id` strings.
      first_uuid: Starting monotonic generation id. Must be a positive signed
        64-bit integer in `[1, 2**63)` when `delta_full_round_interval` is set,
        and a positive integer when `auto_h2d=False`.
      timeouts: Optional per-phase deadline overrides.
      auto_h2d: Whether destinations auto-H2D during transfer (quiesced before
        transfer) vs. staging into host DRAM first (`auto_h2d=False`).
      meter_provider: Optional OTel `MeterProvider` for weight sync metrics.
      otel_logger_provider: Optional OTel `LoggerProvider` for phase events.
      delta_full_round_interval: None leaves delta weight sync off. Otherwise a
        positive integer giving the maximum number of rounds between forced FULL
        rounds (`1` sends FULL every round); see `DeltaRoundPolicy`.
      align_trainer_sharding_to_rollout: When True, queries rollout per-weight
        mesh shapes and pushes them to each unaligned source incarnation before
        its first `prepare_weight_sync()`.
      align_trainer_replicate_max_bytes: Optional global tensor byte threshold
        override forwarded on `set_rollout_mesh_shapes`. When None (default),
        omitted so the trainer backend keeps its own default threshold.
      on_destination_failed: Optional `(handle, reason, allow_active) -> bool`
        callback to evict failing pre-transfer destinations in-place (continues
        iff all failures are accepted and >= 1 survivor remains). `allow_active`
        is True only for transport errors and delta-stale resets. Fast transient
        transport errors on pre-transfer destination RPCs are retried up to
        `_PRE_TRANSFER_MAX_RETRIES` times with exponential backoff within
        `_PRE_TRANSFER_RETRY_BUDGET_S` before invoking this callback (timeouts,
        slow failures exceeding the budget, closed handles, caller
        cancellations, application errors, and post-transfer RPCs are never
        retried).
    """
    if not isinstance(auto_h2d, bool):
      raise TypeError(f"auto_h2d must be a bool, got {auto_h2d!r}")
    if not isinstance(align_trainer_sharding_to_rollout, bool):
      raise TypeError(
          "align_trainer_sharding_to_rollout must be a bool, got"
          f" {type(align_trainer_sharding_to_rollout).__name__}."
      )
    validated_replicate_max_bytes = validate_align_replicate_max_bytes(
        align_trainer_replicate_max_bytes,
        name="align_trainer_replicate_max_bytes",
    )
    if not auto_h2d and (
        isinstance(first_uuid, bool)
        or not isinstance(first_uuid, int)
        or first_uuid <= 0
    ):
      raise ValueError(
          "auto_h2d=False requires an integer first_uuid > 0, got"
          f" {first_uuid!r}"
      )
    self._delta_policy: Optional[delta_round_policy.DeltaRoundPolicy] = None
    if delta_full_round_interval is not None:
      if (
          isinstance(first_uuid, bool)
          or not isinstance(first_uuid, int)
          or not 1 <= first_uuid < (1 << 63)
      ):
        raise ValueError(
            "delta_full_round_interval requires an integer first_uuid in"
            f" [1, 2**63), got {first_uuid!r}"
        )
      self._delta_policy = delta_round_policy.DeltaRoundPolicy(
          delta_full_round_interval
      )
    self._registry = registry
    self._handler = handler
    self._source_role = source_role
    self._destination_role = destination_role
    self._controller_id = controller_id
    self._req_id_prefix = req_id_prefix
    self._timeouts = timeouts or PhaseTimeouts()
    self._auto_h2d = auto_h2d
    self._align_trainer_sharding_to_rollout = align_trainer_sharding_to_rollout
    self._align_trainer_replicate_max_bytes = validated_replicate_max_bytes
    self._on_destination_failed = on_destination_failed
    self._aligned_sources: set[_SourceAlignmentKey] = set()
    self._otel = otel_metrics.WeightSyncOtelMetrics(
        mode=handler.mode.value,
        auto_h2d=auto_h2d,
        meter_provider=meter_provider,
    )
    self._events = otel_events.OtelEventLogger(
        "tunix.weight_sync", logger_provider=otel_logger_provider
    )

    self._round_index = 0
    self._next_uuid = first_uuid
    self._in_flight = False
    self._poisoned: Optional[str] = None
    self._last_committed_version: Optional[int] = None
    self._cache = _ControlPlaneCache()

  @property
  def auto_h2d(self) -> bool:
    """Whether destinations auto-H2D during transfer (quiesced beforehand)."""
    return self._auto_h2d

  @property
  def align_trainer_sharding_to_rollout(self) -> bool:
    """Whether sources are seeded with rollout mesh shapes before round 0."""
    return self._align_trainer_sharding_to_rollout

  @property
  def align_trainer_replicate_max_bytes(self) -> int | None:
    """Optional replicate byte threshold override for trainer ICI alignment."""
    return self._align_trainer_replicate_max_bytes

  @property
  def round_index(self) -> int:
    """Number of rounds started so far."""
    return self._round_index

  def _event_span(
      self,
      phase: str,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
      worker_id: str = "",
      worker_role: str = "",
      extra_attrs: Optional[dict[str, Any]] = None,
      done_attrs: Optional[dict[str, Any]] = None,
  ) -> contextlib.AbstractContextManager[None]:
    """Returns a paired `weight_sync.{phase}_{start,done}` OTel event span."""
    if not self._events.enabled:
      return contextlib.nullcontext()
    round_track = f"weight_sync:{req_id}"
    if worker_id:
      track_id = f"{worker_role}:{worker_id}" if worker_role else worker_id
      parents = (round_track,)
    else:
      track_id = round_track
      parents = ("weight_sync",)
    attrs: dict[str, Any] = {
        "req_id": req_id,
        "policy_version": int(policy_version),
        "round_index": int(round_index),
        "auto_h2d": bool(self._auto_h2d),
    }
    if worker_id:
      attrs["worker_id"] = worker_id
    if worker_role:
      attrs["worker_role"] = worker_role
    if extra_attrs:
      attrs.update(extra_attrs)
    return self._events.span(
        "weight_sync",
        phase,
        tracking_id=track_id,
        parent_tracking_ids=parents,
        attributes=attrs,
        done_attributes=done_attrs,
    )

  @property
  def last_committed_version(self) -> Optional[int]:
    return self._last_committed_version

  @property
  def poisoned(self) -> Optional[str]:
    """Why the coordinator refuses new rounds, or None."""
    return self._poisoned

  def reset_after_recovery(self) -> None:
    """Clears the poison and cached source alignment after fleet recovery.

    Deliberately explicit: the coordinator cannot verify the recovery, it can
    only insist a human (or supervisor) claims it happened.
    """
    logging.warning("coordinator poison cleared: %s", self._poisoned)
    self._poisoned = None
    self._cache.clear()
    self._aligned_sources.clear()

  async def _align_one_source(
      self,
      source_key: _SourceAlignmentKey,
      mesh_shapes: Mapping[str, list[int]],
  ) -> None:
    """Seeds one unaligned source with rollout mesh shapes."""
    wid, _, handle = source_key
    rpc_kwargs: dict[str, Any] = {"mesh_shapes": mesh_shapes}
    if self._align_trainer_replicate_max_bytes is not None:
      rpc_kwargs["replicate_max_bytes"] = (
          self._align_trainer_replicate_max_bytes
      )
    try:
      resp = await asyncio.wait_for(
          handle.asubmit("set_rollout_mesh_shapes", **rpc_kwargs),
          self._timeouts.metadata,
      )
    except (AttributeError, remote_execution.RemoteCallError) as exc:
      if not _is_missing_rpc_error(exc, "set_rollout_mesh_shapes"):
        raise
      logging.warning(
          "align_trainer_sharding_to_rollout=True skipped for source %r"
          " because it does not support set_rollout_mesh_shapes: %s",
          wid,
          exc,
      )
      self._aligned_sources.add(source_key)
      return
    if (
        isinstance(resp, datatypes.Response)
        and "rollout_mesh_shapes_configured" in resp.metadata
        and not resp.metadata["rollout_mesh_shapes_configured"]
    ):
      logging.warning(
          "align_trainer_sharding_to_rollout=True but source %r does not"
          " support rollout mesh shape alignment.",
          wid,
      )
    self._aligned_sources.add(source_key)

  async def _gather_per_dest(
      self,
      targets: Sequence[_Target],
      method_name: str,
      timeout: float,
      **kwargs: Any,
  ) -> tuple[list[tuple[_Target, Any]], list[tuple[_Target, BaseException]]]:
    """Invokes `method_name` across `targets`, partitioning ok vs failed."""
    results = await asyncio.gather(
        *(
            _call_dest_with_retry(target, method_name, timeout, kwargs)
            for target in targets
        ),
        return_exceptions=True,
    )
    ok, failed = [], []
    for target, res in zip(targets, results, strict=True):
      if isinstance(res, (KeyboardInterrupt, SystemExit)):
        raise res
      if isinstance(res, asyncio.CancelledError):
        if not remote_execution.is_transport_error(res, handle=target[1]):
          raise res
        res = remote_execution.ClosedActorError(f"{method_name}: {res}")
      (failed if isinstance(res, BaseException) else ok).append((target, res))
    return ok, failed

  def _try_evict_destinations(
      self,
      targets: Sequence[_Target],
      failed: Sequence[tuple[_Target, BaseException]],
      *,
      phase: str,
      ctx: _RoundState | None = None,
      allow_active_errors: bool = True,
  ) -> list[_Target] | None:
    """Evicts failed destinations; returns survivors iff all are accepted."""
    callback = self._on_destination_failed
    if callback is None or not failed:
      return None
    failed_by_h = {id(t[1]): (t, r) for t, r in reversed(failed)}
    survivors = [t for t in targets if id(t[1]) not in failed_by_h]
    if not survivors:
      return None
    evicted: set[int] = set()
    for (info, handle), err in failed_by_h.values():
      allow_active = allow_active_errors and (
          isinstance(err, _DeltaStaleStatusError)
          or remote_execution.is_transport_error(err, handle=handle)
      )
      try:
        accepted = bool(callback(handle, f"{phase}: {err!r}", allow_active))
      except Exception:  # pylint: disable=broad-except
        logging.warning(
            "on_destination_failed raised for %r (%s: %r)",
            info.worker_id,
            phase,
            err,
            exc_info=True,
        )
        accepted = False
      if accepted:
        self._cache.dst_metadata.pop(info.worker_id, None)
        self._cache.last_verified_preflight = None
        evicted.add(id(handle))
    if ctx is not None and evicted:
      ctx.destination_targets = [t for t in targets if id(t[1]) not in evicted]
    return survivors if len(evicted) == len(failed_by_h) else None

  async def _maybe_align_sources_to_rollout(
      self,
      source_targets: Sequence[_Target],
      destination_targets: Sequence[_Target],
  ) -> list[_Target]:
    """Seeds unaligned sources with rollout mesh shapes before prepare."""
    targets = list(destination_targets)
    if not self._align_trainer_sharding_to_rollout or not targets:
      return targets
    source_keys = [(i.worker_id, i.instance_id, h) for i, h in source_targets]
    self._aligned_sources.intersection_update(source_keys)
    unaligned = [k for k in source_keys if k not in self._aligned_sources]
    if not unaligned:
      return targets
    ok_shapes, failed_shapes = await self._gather_per_dest(
        targets, "get_weight_mesh_shapes", self._timeouts.metadata
    )
    non_missing = [
        (t, e)
        for t, e in failed_shapes
        if not _is_missing_rpc_error(e, "get_weight_mesh_shapes")
    ]
    if non_missing:
      survivors = self._try_evict_destinations(
          targets, non_missing, phase="get_weight_mesh_shapes"
      )
      if survivors is None:
        raise non_missing[0][1]
      targets = survivors
    by_h = {id(t[1]): v for t, v in (*ok_shapes, *failed_shapes)}
    mesh_shapes = _resolve_rollout_mesh_shapes(
        [i.worker_id for i, _ in targets], [by_h[id(h)] for _, h in targets]
    )
    if not mesh_shapes:
      self._aligned_sources.update(unaligned)
      return targets
    source_results = await asyncio.gather(
        *(self._align_one_source(key, mesh_shapes) for key in unaligned),
        return_exceptions=True,
    )
    source_errs = [r for r in source_results if isinstance(r, BaseException)]
    if source_errs:
      raise source_errs[0]
    return targets

  # ---------------------------------------------------------------- lookup

  def _targets(
      self,
      role: str,
      *,
      statuses: Collection[datatypes.AdmissionStatus] = (
          datatypes.AdmissionStatus.ACTIVE,
      ),
  ) -> list[tuple[datatypes.WorkerInfo, remote_execution.ActorHandle]]:
    """Returns `(info, handle)` for `role` workers in `statuses`."""
    targets = self._registry.targets(role, statuses=statuses)
    if not targets:
      raise ValueError(
          f"no workers registered for role {role!r} with status in"
          f" {[s.value for s in statuses]}"
      )
    return targets

  # ---------------------------------------------------------------- request

  def build_request(
      self,
      policy_version: int,
      req_id: str = "",
      uuid: int = 0,
      round_index: int = 0,
      source_metadata: Any = None,
      min_retained_policy_version: int | None = None,
      **extra_config,
  ) -> datatypes.WeightSyncRequest:
    """Builds the request carried through every phase of one round.

    The round's identity (req_id, uuid, round_index) rides in `extra_config`:
    workers key their `WorkerRoundTracker` on it.
    """
    return datatypes.WeightSyncRequest(
        controller_id=self._controller_id,
        policy_version=policy_version,
        source_metadata=source_metadata,
        min_retained_policy_version=min_retained_policy_version,
        extra_config=dict(
            req_id=req_id, uuid=uuid, round_index=round_index, **extra_config
        ),
    )

  # ------------------------------------------------------------- phase plumbing

  async def _worker_phase(
      self,
      destination: _Participant,
      request: datatypes.WeightSyncRequest,
  ) -> Optional[str]:
    """The worker's self-reported phase for THIS round, or None if unknown."""
    _, handle = destination
    try:
      report = await asyncio.wait_for(
          handle.asubmit("get_weight_sync_status"), self._timeouts.status
      )
    except asyncio.CancelledError as e:
      if not remote_execution.is_transport_error(e, handle=handle):
        raise
      return None
    except Exception:  # pylint: disable=broad-except
      return None
    if report.get("req_id") == request.extra_config.get(
        "req_id"
    ) and report.get("uuid") == request.extra_config.get("uuid"):
      return report.get("phase")
    return None

  async def _call_phase_with_value(
      self,
      destination: _Participant,
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
  ) -> tuple[Any, Optional[BaseException], Optional[str]]:
    """Runs one phase RPC on one destination, returning `(value, error, phase)`.

    ANY failure -- timeout, connection reset, transport error -- is reconciled
    against the worker's own round report before being declared real: an RPC
    error means the reply is lost, not that the work did not happen, and for
    `post_weight_sync` in particular the work may be a completed publish.

    Args:
      destination: `(worker_id, handle)` tuple for the target rollout worker.
      method_name: Phase RPC method name to invoke on the destination.
      request: Round `WeightSyncRequest` forwarded to the destination.
      timeout: Per-RPC timeout in seconds.

    Returns:
      Tuple `(value, error, observed_phase)` where `error` is `None` on success
      or reconciled lost-reply completion (with `value=None` when reconciled),
      `error` holds the raised exception on failure, and `observed_phase` is the
      worker's reconciled phase for this round when queried (or `None`).
    """
    wid, handle = destination
    accepts = _PHASE_ACCEPTS.get(method_name)
    event_phase = _PHASE_EVENT_NAMES[method_name]
    extra = request.extra_config
    phase_done: dict[str, Any] = {}
    with self._event_span(
        event_phase,
        req_id=str(extra["req_id"]),
        policy_version=request.policy_version,
        round_index=int(extra["round_index"]),
        worker_id=wid,
        worker_role=self._destination_role,
        done_attrs=phase_done,
    ):
      try:
        value = await asyncio.wait_for(
            handle.asubmit(method_name, request), timeout
        )
        return value, None, None
      except asyncio.CancelledError as e:
        if not remote_execution.is_transport_error(e, handle=handle):
          raise
        phase_done["ok"] = False
        return (
            None,
            remote_execution.ClosedActorError(f"{method_name}: {e}"),
            None,
        )
      except (KeyboardInterrupt, SystemExit):
        raise  # interpreter shutdown is not a phase failure to reconcile
      except BaseException as e:  # pylint: disable=broad-except
        observed_phase: Optional[str] = None
        if accepts is not None:
          observed_phase = await self._worker_phase(destination, request)
          if observed_phase is not None and observed_phase in accepts:
            logging.info(
                "%s on %s failed (%r) but the worker reports phase %s for this"
                " round; treating as success",
                method_name,
                wid,
                e,
                observed_phase,
            )
            return None, None, observed_phase
        phase_done["ok"] = False
        return None, e, observed_phase

  async def _call_phase(
      self,
      destination: _Participant,
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
  ) -> Optional[BaseException]:
    """Runs one phase method on one destination. Returns its failure, if any."""
    _, error, _ = await self._call_phase_with_value(
        destination, method_name, request, timeout
    )
    return error

  async def _call_phase_with_retry(
      self,
      destination: _Participant,
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
  ) -> tuple[Any, Optional[BaseException], Optional[str]]:
    """Runs one pre-transfer phase RPC with bounded retries after reconcile."""
    wid, handle = destination
    started_s = asyncio.get_running_loop().time()
    attempt = 0
    while True:
      value, error, observed_phase = await self._call_phase_with_value(
          destination, method_name, request, timeout
      )
      # Narrows `error` to BaseException and skips error checks on OK.
      # NOMUTANTS(SBR): equivalent; is_transport_error(None) is False.
      if error is None:
        return value, None, observed_phase
      # Never retry an already-aborted round (re-calling pre_weight_sync would
      # turn a transport failure into a non-evictable RemoteCallError or a
      # silent no-op on a bare tracker). Same-round "idle" still retries per
      # WorkerRoundTracker.
      if (
          observed_phase == "aborted"
          or not await _sleep_before_pre_transfer_retry(
              wid, handle, method_name, attempt, started_s, error
          )
      ):
        return value, error, observed_phase
      attempt += 1

  async def _phase_results(
      self,
      destinations: Sequence[_Participant],
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
      *,
      retry_transient: bool = False,
  ) -> list[tuple[_Participant, Any, Optional[BaseException]]]:
    """Runs `method_name` across `destinations`, optionally retrying blips."""
    runner = (
        self._call_phase_with_retry
        if retry_transient
        else self._call_phase_with_value
    )
    outcomes = await asyncio.gather(
        *[runner(d, method_name, request, timeout) for d in destinations]
    )
    return [
        (destination, value, error)
        for destination, (value, error, _) in zip(destinations, outcomes)
    ]

  async def _phase_values_and_failures(
      self,
      destinations: Sequence[_Participant],
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
  ) -> tuple[list[Any], list[str]]:
    """Runs one phase across destinations, returning `(values, failures)`."""
    results = await self._phase_results(
        destinations, method_name, request, timeout
    )
    values = [value for _, value, error in results if error is None]
    failures = [
        f"{destination[0]}: {method_name}: {error!r}"
        for destination, _, error in results
        if error is not None
    ]
    return values, failures

  async def _phase_on_all(
      self,
      destinations: Sequence[_Participant],
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
  ) -> list[str]:
    _, failures = await self._phase_values_and_failures(
        destinations, method_name, request, timeout
    )
    return failures

  async def _abort_all(
      self,
      destinations: Sequence[_Participant],
      request: datatypes.WeightSyncRequest,
  ) -> list[str]:
    """Rolls back every destination given, returning rollback failures.

    Every destination the round touched is aborted, not only the ones whose
    phase call returned cleanly: a worker that raised halfway through pre may
    already have gated admission or freed its cache, and abort is idempotent
    by contract, so over-calling is safe where under-calling strands a worker.
    """
    return await self._phase_on_all(
        destinations, "abort_weight_sync", request, self._timeouts.abort
    )

  # ---------------------------------------------------------------- the round

  async def sync(
      self,
      policy_version: int = 0,
      *,
      destination_statuses: Collection[datatypes.AdmissionStatus] = (
          datatypes.AdmissionStatus.ACTIVE,
      ),
      min_retained_policy_version: int | None = None,
      source_prepared: asyncio.Event | None = None,
      **extra_config,
  ) -> WeightSyncResult:
    """Runs one full round; returns only if it committed.

    Anything short of COMMITTED raises `WeightSyncError` carrying the result;
    by then rollback (where safe) has already run and the result's state and
    per-worker reports say what the fleet looks like.

    Args:
      policy_version: Version of the weights being pushed. Must not regress
        below the last committed version; pushing the same version again is
        allowed (it is how a failed round is retried).
      destination_statuses: `AdmissionStatus` values of the destination workers
        to include. Defaults to `(ACTIVE,)`.
      min_retained_policy_version: Optional zombie-eviction floor forwarded on
        `WeightSyncRequest` to rollout workers during `post_weight_sync`.
      source_prepared: Set once every source has staged this round's weights
        and returned its metadata. A caller running this round as a task may
        then let the source train again, so the handler must transfer only the
        staged copy. Never set if the round fails before or during source
        prepare.
      **extra_config: Carried to the workers in the request.
    """
    if self._poisoned:
      raise RuntimeError(
          f"coordinator is poisoned ({self._poisoned}); recover the fleet and"
          " call reset_after_recovery() before starting another round"
      )
    if self._in_flight:
      raise RuntimeError(
          "a weight sync round is already in flight; rounds must not overlap"
      )
    if (
        source_prepared is not None
        and not self._handler.transfers_from_staged_copy
    ):
      raise ValueError(
          "the source may train while this round runs, but the handler's"
          " transfer reads the source's live weights; transfer the staged"
          " copy instead (for Raiden: skip_d2h=True with no skip_tiling layer)"
      )
    if (
        self._last_committed_version is not None
        and policy_version < self._last_committed_version
    ):
      raise ValueError(
          f"policy_version {policy_version} regresses below the last"
          f" committed version {self._last_committed_version}"
      )

    self._in_flight = True
    start_time = time.monotonic()
    round_committed = False
    try:
      with self._otel.track_phase("total"):
        result = await self._run_round(
            policy_version,
            extra_config,
            destination_statuses=destination_statuses,
            min_retained_policy_version=min_retained_policy_version,
            source_prepared=source_prepared,
            round_start_time=start_time,
        )
      round_committed = True
      return result
    finally:
      elapsed_time = time.monotonic() - start_time
      logging.info("Weight sync finished in %.2f seconds.", elapsed_time)
      if not round_committed:
        self._cache.clear()
      if self._delta_policy is not None and self._delta_policy.round_open:
        # The round did not commit. Closing it unconfirmed makes the next
        # round send the full weights.
        self._delta_policy.finish_round(())
      self._in_flight = False

  def _begin_delta_round(
      self,
      ctx: _RoundState,
      source_targets: Sequence[
          tuple[datatypes.WorkerInfo, remote_execution.ActorHandle]
      ],
      destination_targets: Sequence[
          tuple[datatypes.WorkerInfo, remote_execution.ActorHandle]
      ],
      extra_config: dict[str, Any],
  ) -> dict[str, Any]:
    """Opens a delta policy round on `ctx` and returns updated `extra_config`."""
    if self._delta_policy is None:
      return extra_config
    # `instance_id` changes when a worker process restarts and loses its copy.
    senders = tuple(
        delta_round_policy.Participant(info.worker_id, info.instance_id)
        for info, _ in source_targets
    )
    replicas = tuple(
        delta_round_policy.Participant(info.worker_id, info.instance_id)
        for info, _ in destination_targets
    )
    base_generation = self._delta_policy.begin_round(
        ctx.uuid, senders, replicas
    ).base_generation
    ctx.delta = _DeltaRoundContext(
        senders=senders,
        base_generation=base_generation,
    )
    return {**extra_config, weight_sync.BASE_GENERATION_KEY: base_generation}

  def _confirm_delta_round(self, ctx: _RoundState) -> None:
    """Confirms a committed round with only its actually committed replicas."""
    if self._delta_policy is not None and ctx.delta is not None:
      self._delta_policy.finish_round(
          tuple(
              delta_round_policy.Participant(i.worker_id, i.instance_id)
              for i, _ in ctx.destination_targets
          )
      )

  def _delta_bind_kwargs(
      self, src_metadata: Sequence[weight_sync.WorkUnitMetadata]
  ) -> dict[str, dict[str, _DeltaLayerSpec]]:
    """Returns `bind_weight_sync` kwargs carrying rollout `delta_layers`."""
    if self._delta_policy is None or not src_metadata:
      return {}
    specs = _unit_delta_layers(src_metadata[0])
    for unit in src_metadata[1:]:
      unit_specs = _unit_delta_layers(unit)
      if unit_specs != specs:
        diff_keys = sorted(
            (set(specs) ^ set(unit_specs))
            | {
                k
                for k in specs
                if k in unit_specs and specs[k] != unit_specs[k]
            }
        )
        key = diff_keys[0]
        raise ValueError(
            f"source units disagree on delta spec for {key!r}:"
            f" {specs.get(key)} vs {unit_specs.get(key)}"
        )
    return {"delta_layers": specs} if specs else {}

  def _apply_delta_round(
      self,
      ctx: _RoundState,
      src_meta_by_source: Sequence[tuple[weight_sync.WorkUnitMetadata, ...]],
      extra_config: dict[str, Any],
  ) -> tuple[tuple[weight_sync.WorkUnitMetadata, ...], dict[str, Any]]:
    """Chooses FULL vs DELTA, filters manifests, and updates `payload_bytes`."""
    delta_ctx = ctx.delta
    if self._delta_policy is None or delta_ctx is None:
      return (
          tuple(itertools.chain.from_iterable(src_meta_by_source)),
          extra_config,
      )
    try:
      decision = self._delta_policy.choose_round_kind({
          sender: delta_round_policy.sender_statuses_from_metadata(per_source)
          for sender, per_source in zip(
              delta_ctx.senders, src_meta_by_source, strict=True
          )
      })
      filtered_src = tuple(
          delta_round_policy.for_round(m, decision.kind)
          for m in itertools.chain.from_iterable(src_meta_by_source)
      )
      by_h: dict[int, _DstUnits] = {}
      dst_errors: list[tuple[_Target, ValueError]] = []
      for target, per_dest in zip(
          ctx.destination_targets, ctx.dst_meta_by_dest, strict=True
      ):
        try:
          if self._handler.accepts_destination_superset:
            self._cache.validate_destination_superset((target,), (per_dest,))
            by_h[id(target[1])] = per_dest
          else:
            by_h[id(target[1])] = tuple(
                delta_round_policy.for_round(m, decision.kind) for m in per_dest
            )
        except ValueError as err:
          dst_errors.append((target, err))
      if dst_errors:
        if (
            self._try_evict_destinations(
                ctx.destination_targets,
                dst_errors,
                phase="delta_validation",
                ctx=ctx,
                allow_active_errors=False,
            )
            is None
        ):
          raise dst_errors[0][1]
      ctx.dst_meta_by_handle = by_h
    except ValueError as e:
      ctx.failures.append(f"delta: {e}")
      raise ctx.to_error(
          "delta weight sync could not choose the round's layers before any"
          f" destination was quiesced; no rollback needed ({e})"
      ) from e
    ctx.delta_decision = decision
    # Recompute OTel payload bytes from post-`for_round` source metadata so
    # weights and `#delta_patch` variables are not double-counted.
    ctx.payload_bytes = _manifest_payload_bytes(
        _manifest_entries(filtered_src, "source", [])
    )
    # If the round fell back to FULL after prepare (for example due to
    # SENDER_OVERFLOW or SENDER_NO_BASE), clear BASE_GENERATION_KEY in the
    # request sent to destinations so they apply FULL weights rather than
    # expecting a patch diff against `delta_ctx.base_generation`.
    prepared_extra_config = (
        {**extra_config, weight_sync.BASE_GENERATION_KEY: None}
        if decision.kind is delta_round_policy.RoundKind.FULL
        else extra_config
    )
    reason_suffix = (
        f", full because {decision.full_reason.value}"
        if decision.full_reason is not None
        else ""
    )
    logging.info(
        "round %d (uuid %d): %s round, base generation %s%s",
        ctx.round_index,
        ctx.uuid,
        decision.kind.value,
        delta_ctx.base_generation,
        reason_suffix,
    )
    return filtered_src, prepared_extra_config

  async def _execute_registrations(
      self,
      ctx: _RoundState,
      to_register: Sequence[weight_sync.WorkUnitMetadata],
      pending_dests: Sequence[
          tuple[str, tuple[weight_sync.WorkUnitMetadata, ...]]
      ],
      loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Runs changed work-unit registrations concurrently with cancel shield."""
    if not to_register:
      return
    # Registrations are independent replacement writes into the handler's
    # owned controller, so they run concurrently. `return_exceptions=True` is
    # load-bearing rather than stylistic: an executor future cannot be
    # cancelled once it is running, so returning on the first exception would
    # leave the other registrations still writing into the controller while
    # this round unwinds and the next one starts. Every future settles before
    # any error is acted on. The shield exists for the same reason
    # cancellation-side: a cancel cannot stop the executor threads, only orphan
    # them -- and an orphaned registration landing AFTER the next round
    # re-registers the same unit would overwrite fresh ports/layout with this
    # round's stale ones. On cancel, every registration is awaited to
    # completion before the cancellation propagates.
    registration_gather = asyncio.gather(
        *[
            loop.run_in_executor(
                None, self._handler.register_work_unit, metadata
            )
            for metadata in to_register
        ],
        return_exceptions=True,
    )
    try:
      registrations = await asyncio.shield(registration_gather)
    except asyncio.CancelledError:
      await registration_gather
      raise
    registration_errors: list[
        tuple[weight_sync.WorkUnitMetadata, BaseException]
    ] = []
    for metadata, result_or_error in zip(
        to_register, registrations, strict=True
    ):
      if isinstance(result_or_error, asyncio.CancelledError):
        raise result_or_error  # cancellation is never a phase failure
      if isinstance(result_or_error, BaseException):
        registration_errors.append((metadata, result_or_error))
        logging.error(
            "work-unit registration failed: unit=%s shards=%r control=%s"
            " mesh_shape=%s layout=%s global_shape=%s item_size=%s"
            " variables=%d error=%r",
            metadata.unit,
            metadata.shards,
            metadata.control_plane_rpc_address,
            metadata.mesh_shape,
            metadata.layout,
            metadata.global_shape,
            metadata.item_size,
            len(metadata.variables),
            result_or_error,
            exc_info=(
                type(result_or_error),
                result_or_error,
                result_or_error.__traceback__,
            ),
        )
    if not registration_errors:
      self._cache.record_registered_destinations(pending_dests)
      return
    owner_by_id: dict[int, _Target] = {}
    for target in ctx.destination_targets:
      owner_by_id.update(
          dict.fromkeys(map(id, ctx.dst_meta_by_handle[id(target[1])]), target)
      )
    dest_errors = [
        (owner, err)
        for m, err in registration_errors
        if (owner := owner_by_id.get(id(m))) is not None
    ]
    survivors = None
    if len(dest_errors) == len(registration_errors):
      survivors = self._try_evict_destinations(
          ctx.destination_targets,
          dest_errors,
          phase="register_work_unit",
          ctx=ctx,
          allow_active_errors=False,
      )
    if survivors is None:
      ctx.failures.extend(
          f"registration: {e!r}" for _, e in registration_errors
      )
      raise ctx.to_error(
          "work-unit registration failed before any destination was"
          " quiesced; no rollback needed"
      )
    keep_wids = {i.worker_id for i, _ in survivors}
    self._cache.record_registered_destinations(
        [(wid, m) for wid, m in pending_dests if wid in keep_wids]
    )

  def _poison_if_needed(self, ctx: _RoundState) -> None:
    if ctx.state in _POISONING_STATES and not self._poisoned:
      self._poisoned = (
          f"round {ctx.round_index} (req_id {ctx.req_id}) ended"
          f" {ctx.state.value}"
      )

  async def _record_workers(
      self,
      ctx: _RoundState,
      destinations: Sequence[_Participant],
      request: datatypes.WeightSyncRequest,
      final_error: str = "",
  ) -> None:
    """Records final phase reports for destinations not yet reported."""
    to_probe: list[_Participant] = []
    for destination in destinations:
      wid, handle = destination
      if wid in ctx.worker_reports:
        continue
      if not ctx.quiesce_attempted:
        # Before `pre_weight_sync`, no destination has opened `(req_id, uuid)`
        # in its round tracker, so polling `get_weight_sync_status` would
        # always return None after burning status RPCs.
        ctx.worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase="unknown",
            error=final_error,
            needs_restart=ctx.state is RoundState.UNKNOWN_TRANSFER_STATE,
            handle=handle,
        )
        continue
      to_probe.append(destination)
    if to_probe:
      phases = await asyncio.gather(
          *[self._worker_phase(d, request) for d in to_probe]
      )
      for (wid, handle), phase in zip(to_probe, phases):
        ctx.worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase=phase or "unknown",
            error=final_error if phase is None else "",
            needs_restart=(
                ctx.state is RoundState.UNKNOWN_TRANSFER_STATE or phase is None
            ),
            handle=handle,
        )

  def _record_round_metrics(
      self,
      ctx: _RoundState,
      *,
      round_done: dict[str, Any],
      round_start_time: float,
      src_metadata: Sequence[weight_sync.WorkUnitMetadata],
      h2d_values: Sequence[Any],
      total_replicas: int,
  ) -> None:
    """Summarizes and emits per-round latency metrics via OTel and logs."""
    try:
      metrics = _summarize_round_metrics(
          round_index=ctx.round_index,
          delta_decision=ctx.delta_decision,
          wall_s=time.monotonic() - round_start_time,
          src_metadata=src_metadata,
          transfer_s=ctx.transfer_s,
          h2d_values=h2d_values,
          total_replicas=total_replicas,
      )
      ctx.metrics = metrics
      round_mode: otel_registry.WeightSyncRoundMode = (
          "delta" if metrics.mode == "DELTA" else "full"
      )
      breakdown_sec = metrics.to_otel_breakdown()
      self._otel.record_breakdown(
          round_mode=round_mode, subphases_sec=breakdown_sec
      )
      round_done["round_mode"] = round_mode
      round_done["reported_replicas"] = metrics.reported_replicas
      round_done["total_replicas"] = metrics.total_replicas
      for subphase, sec in breakdown_sec.items():
        round_done[f"{subphase}_s"] = sec
      logging.info("%s", metrics.format_log_line())
    except Exception:  # pylint: disable=broad-except
      # Telemetry must never fail a committed weight-sync round.
      ctx.metrics = None
      logging.warning(
          "Failed to summarize or emit weight-sync round %d metrics.",
          ctx.round_index,
          exc_info=True,
      )

  def _drop_or_evict_pre_failures(
      self,
      targets: Sequence[_Target],
      failed: Sequence[tuple[_Target, BaseException]],
      *,
      ctx: _RoundState,
      allow_eviction: bool,
  ) -> bool:
    """Marks and drops draining destinations; evicts others if allowed."""
    # `DistributedRLEngine.sync_weights()` refreshes capacity timers via
    # `check_rollout_capacity()` after a committed round; an aborted round
    # raises `WeightSyncError`.
    draining_ids = {
        id(handle)
        for (info, handle), err in failed
        if remote_execution.is_worker_draining(err)
        and (
            self._registry.mark_handle_draining(handle) is not None
            or self._registry.is_draining_or_unregistered(
                info.worker_id, handle
            )
        )
    }
    if not draining_ids:
      return allow_eviction and bool(
          self._try_evict_destinations(
              targets, failed, phase="pre_weight_sync", ctx=ctx
          )
      )
    remaining_targets = [t for t in targets if id(t[1]) not in draining_ids]
    dropped_wids = [
        info.worker_id
        for (info, handle), _ in failed
        if id(handle) in draining_ids
    ]
    for wid in dropped_wids:
      self._cache.dst_metadata.pop(wid, None)
    self._cache.last_verified_preflight = None
    logging.info(
        "Weight sync round %d: dropping draining destination(s) %s after"
        " WorkerDrainingError in pre_weight_sync.",
        ctx.round_index,
        dropped_wids,
    )
    ctx.destination_targets = remaining_targets
    if not remaining_targets:
      return False
    failed = [item for item in failed if id(item[0][1]) not in draining_ids]
    if not failed:
      return True
    return allow_eviction and bool(
        self._try_evict_destinations(
            remaining_targets, failed, phase="pre_weight_sync", ctx=ctx
        )
    )

  async def _run_pre_phase(
      self,
      ctx: _RoundState,
      prepared_request: datatypes.WeightSyncRequest,
      *,
      allow_eviction: bool,
  ) -> None:
    """Quiesces destinations; drops draining/evictable failures or rolls back."""
    # --- downtime starts here ---
    ctx.quiesce_attempted = True
    targets = list(ctx.destination_targets)
    with self._otel.track_phase("pre"):
      pre_results = await self._phase_results(
          ctx.destinations,
          "pre_weight_sync",
          prepared_request,
          self._timeouts.pre,
          retry_transient=allow_eviction,
      )
    failed = [
        (t, err)
        for t, (_, _, err) in zip(targets, pre_results, strict=True)
        if err is not None
    ]
    if failed:
      if self._drop_or_evict_pre_failures(
          targets, failed, ctx=ctx, allow_eviction=allow_eviction
      ):
        ctx.state = RoundState.PREPARED
        return
      rollback_dests = ctx.destinations
      ctx.failures += [
          f"{i.worker_id}: pre_weight_sync: {e!r}" for (i, _), e in failed
      ]
      ctx.state = await self._rollback(
          rollback_dests, prepared_request, ctx.failures
      )
      self._poison_if_needed(ctx)
      await self._record_workers(
          ctx, rollback_dests, prepared_request, "pre_weight_sync failed"
      )
      raise ctx.to_error("pre_weight_sync failed")
    ctx.state = RoundState.PREPARED

  async def _run_transfer_phase(
      self,
      ctx: _RoundState,
      sources: Sequence[_Participant],
      prepared_request: datatypes.WeightSyncRequest,
      loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Runs the blocking handler transfer in an executor thread."""
    destinations = ctx.destinations
    ctx.state = RoundState.TRANSFERRING
    ctx.transfer_in_flight = True
    transfer_done: dict[str, Any] = {}
    transfer_t0 = time.monotonic()
    try:
      with (
          self._otel.track_phase("transfer"),
          self._event_span(
              "transfer",
              req_id=ctx.req_id,
              policy_version=ctx.policy_version,
              round_index=ctx.round_index,
              done_attrs=transfer_done,
          ),
      ):
        ctx.transfer = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                functools.partial(
                    self._handler.transfer,
                    src_units=list(ctx.source_units),
                    dst_units=list(ctx.destination_units),
                    req_id=ctx.req_id,
                    generation=ctx.uuid,
                ),
            ),
            self._timeouts.transfer,
        )
        ctx.transfer_s = time.monotonic() - transfer_t0
        ctx.transfer_in_flight = False
        transfer_done["ok"] = bool(ctx.transfer and ctx.transfer.success)
    except (
        asyncio.TimeoutError,
        weight_sync.TransferOutcomeUnknownError,
    ) as e:
      # Two triggers, one meaning: the coordinator's own deadline elapsed
      # (the executor thread is still running), or the transport reported
      # its RPC outcome unknown (reply lost, server possibly still
      # executing). Either way the transfer may still be WRITING into
      # destination staging. Aborting destinations would discard buffers a
      # live transfer is filling; releasing source staging would pull
      # memory out from under it. Neither is safe, so neither happens: the
      # round parks in UNKNOWN_TRANSFER_STATE, the coordinator poisons
      # itself, and recovery is worker restarts plus reset_after_recovery().
      # (On Python 3.11+ asyncio.TimeoutError is the builtin TimeoutError,
      # so an unwrapped transport timeout also lands here rather than in the
      # rollback branch below.)
      ctx.failures.append(
          f"transfer: outcome unknown ({e!r}); the transfer may still be"
          " running"
      )
      ctx.state = RoundState.UNKNOWN_TRANSFER_STATE
      ctx.release_source = False
      self._poison_if_needed(ctx)
      await self._record_workers(
          ctx, destinations, prepared_request, "transfer timed out"
      )
      raise ctx.to_error(
          "transfer timed out; destinations NOT aborted and source staging"
          " NOT released because the transfer may still be running"
      ) from e
    except Exception as e:  # pylint: disable=broad-except
      logging.error("transfer raised exception: %s", e, exc_info=True)
      ctx.transfer_in_flight = False
      ctx.failures.append(f"transfer: {e!r}")
      if ctx.quiesce_attempted:
        ctx.state = await self._rollback(
            destinations, prepared_request, ctx.failures
        )
        self._poison_if_needed(ctx)
        await self._record_workers(
            ctx, destinations, prepared_request, "transfer raised"
        )
      else:
        ctx.state = RoundState.ABORTED
      raise ctx.to_error("transfer raised") from e

    if not ctx.transfer.success:
      ctx.failures.append(f"transfer: {ctx.transfer.message}")
      if ctx.quiesce_attempted:
        ctx.state = await self._rollback(
            destinations, prepared_request, ctx.failures
        )
        self._poison_if_needed(ctx)
        await self._record_workers(
            ctx, destinations, prepared_request, "transfer failed"
        )
      else:
        ctx.state = RoundState.ABORTED
      raise ctx.to_error("transfer failed")

    # Protocol-only noop handlers move zero bytes even when metadata has shapes.
    if self._handler.mode != weight_sync.WeightSyncMode.NOOP:
      self._otel.record_bytes(ctx.payload_bytes)

    # When the transport guarantees transfer already delivered bytes into
    # destination memory (e.g. Raiden / Basic), overlap source staging release
    # with remaining destination phases while still awaiting completion in
    # `finally:`. Checkpoint-backed handlers (FS) keep this False because
    # destinations still read the staged artifact during `weight_sync`.
    if self._handler.releases_source_after_transfer:
      ctx.release_task = asyncio.create_task(
          self._run_release_sources(
              sources,
              prepared_request,
              req_id=ctx.req_id,
              policy_version=ctx.policy_version,
              round_index=ctx.round_index,
          )
      )

  async def _verify_cached_destinations(
      self,
      ctx: _RoundState,
      cached: Sequence[_Target],
      uncached: list[_Target],
      *,
      reject_reset_for_delta: bool,
  ) -> None:
    """Probes cached destinations; evicts dead or delta-stale entries."""
    if not cached:
      return
    ok_cached, status_failed = await self._gather_per_dest(
        cached, "get_weight_sync_status", self._timeouts.status
    )
    stale = self._cache.verify_cached_statuses(
        [t for t, _ in ok_cached],
        [r for _, r in ok_cached],
    )
    if reject_reset_for_delta and stale:
      stale_err = _DeltaStaleStatusError(
          f"cached destination(s) {[i.worker_id for i, _ in stale]} reported"
          " stale round status before delta round; aborting before quiesce"
      )
      status_failed.extend((t, stale_err) for t in stale)
    else:
      uncached.extend(stale)
    if status_failed:
      if (
          self._try_evict_destinations(
              ctx.destination_targets,
              status_failed,
              phase="get_weight_sync_status",
              ctx=ctx,
          )
          is None
      ):
        raise status_failed[0][1]

  async def _fetch_uncached_destinations(
      self,
      ctx: _RoundState,
      uncached: list[_Target],
      bind_kwargs: Mapping[str, Any],
  ) -> dict[str, _DstUnits]:
    """Binds and fetches metadata for uncached destinations, evicting bad."""
    if not uncached:
      return {}
    ok_bound, bind_failed = await self._gather_per_dest(
        uncached, "bind_weight_sync", self._timeouts.bind, **bind_kwargs
    )
    if bind_failed:
      if (
          self._try_evict_destinations(
              ctx.destination_targets,
              bind_failed,
              phase="bind_weight_sync",
              ctx=ctx,
          )
          is None
      ):
        raise bind_failed[0][1]
      uncached = [t for t, _ in ok_bound]
    if not uncached:
      return {}
    fetched: dict[str, _DstUnits] = {}
    ok_meta, meta_failed = await self._gather_per_dest(
        uncached, "get_weight_sync_metadata", self._timeouts.metadata
    )
    for target, per_dest in ok_meta:
      try:
        fetched[target[0].worker_id] = tuple(
            weight_sync.dict_to_metadata(m) for m in per_dest
        )
      except Exception as err:  # pylint: disable=broad-except
        meta_failed.append((target, err))
    if meta_failed:
      if (
          self._try_evict_destinations(
              ctx.destination_targets,
              meta_failed,
              phase="get_weight_sync_metadata",
              ctx=ctx,
          )
          is None
      ):
        raise meta_failed[0][1]
    return fetched

  async def _run_round(
      self,
      policy_version: int,
      extra_config: dict[str, Any],
      *,
      destination_statuses: Collection[datatypes.AdmissionStatus],
      min_retained_policy_version: int | None = None,
      source_prepared: asyncio.Event | None = None,
      round_start_time: float,
  ) -> WeightSyncResult:
    source_targets = self._targets(self._source_role)
    destination_targets = self._targets(
        self._destination_role, statuses=destination_statuses
    )
    destination_targets = await self._maybe_align_sources_to_rollout(
        source_targets, destination_targets
    )
    round_index = self._round_index
    self._round_index += 1
    uuid = self._next_uuid
    self._next_uuid += 1
    req_id = f"{self._req_id_prefix}-v{policy_version}-r{round_index}"

    sources = [(info.worker_id, handle) for info, handle in source_targets]
    ctx = _RoundState(
        policy_version=policy_version,
        round_index=round_index,
        req_id=req_id,
        uuid=uuid,
        destination_targets=list(destination_targets),
    )
    extra_config = self._begin_delta_round(
        ctx, source_targets, ctx.destination_targets, extra_config
    )

    request = self.build_request(
        policy_version,
        req_id=req_id,
        uuid=uuid,
        round_index=round_index,
        min_retained_policy_version=min_retained_policy_version,
        **extra_config,
    )
    prepared_request: Optional[datatypes.WeightSyncRequest] = None
    # Tracks the `register` phase (destination bind + metadata fetch +
    # manifest/auto_h2d preflights + handler registration) once `source_prepare`
    # succeeds. Using ExitStack avoids re-indenting ~200 lines across the
    # pre-quiesce try/except; close() is idempotent, so closing after
    # registration and at the top of `finally:` guarantees exact-once recording
    # on failures/cancellations without including `release` latency.
    register_span = contextlib.ExitStack()
    round_done: dict[str, Any] = {}
    round_cm = self._event_span(
        "round",
        req_id=req_id,
        policy_version=policy_version,
        round_index=round_index,
        extra_attrs={
            "num_sources": len(sources),
            "num_destinations": len(ctx.destination_targets),
        },
        done_attrs=round_done,
    )
    round_cm.__enter__()

    try:
      # Everything up to `pre` runs while the destinations are still serving:
      # bind (a no-op on an already-bound worker), metadata collection, and
      # registration cost no downtime. Failures here need no rollback either.
      # The source goes first so `source_prepared` fires as early as it can.
      try:

        async def _prepare_one_source(
            wid: str, handle: remote_execution.ActorHandle
        ) -> Any:
          with self._event_span(
              "prepare",
              req_id=req_id,
              policy_version=policy_version,
              round_index=round_index,
              worker_id=wid,
              worker_role=self._source_role,
          ):
            return await asyncio.wait_for(
                handle.asubmit("prepare_weight_sync", request),
                self._timeouts.source_prepare,
            )

        # Metadata is collected exactly once and the same objects flow to both
        # registration and the request. Collecting twice would hand the
        # controller endpoints from a different rebind than the one staged.
        with self._otel.track_phase("source_prepare"):
          src_meta_lists = await asyncio.gather(
              *[_prepare_one_source(wid, handle) for wid, handle in sources]
          )
          src_meta_by_source = [
              tuple(weight_sync.dict_to_metadata(m) for m in per_source)
              for per_source in src_meta_lists
          ]
          src_metadata = list(itertools.chain.from_iterable(src_meta_by_source))
        if src_metadata and source_prepared is not None:
          source_prepared.set()
        register_span.enter_context(self._otel.track_phase("register"))
        bind_kwargs = self._delta_bind_kwargs(src_metadata)
        cached_targets, uncached_targets, delta_layers_sig = (
            self._cache.partition_destinations(
                ctx.destination_targets, bind_kwargs.get("delta_layers")
            )
        )
        await self._verify_cached_destinations(
            ctx,
            cached_targets,
            uncached_targets,
            reject_reset_for_delta=(
                ctx.delta is not None and ctx.delta.base_generation is not None
            ),
        )
        fetched_by_wid = await self._fetch_uncached_destinations(
            ctx, uncached_targets, bind_kwargs
        )
      except asyncio.CancelledError:
        raise
      except Exception as e:  # pylint: disable=broad-except
        logging.error("pre-quiesce setup failed: %s", e, exc_info=True)
        ctx.failures.append(f"pre-quiesce setup: {e!r}")
        raise ctx.to_error(
            "bind/metadata/source-prepare failed before any destination was"
            " quiesced; no rollback needed"
        ) from e

      dst_meta_by_handle = {
          id(h): (
              self._cache.dst_metadata[i.worker_id].metadata
              if i.worker_id in self._cache.dst_metadata
              else fetched_by_wid[i.worker_id]
          )
          for i, h in ctx.destination_targets
      }
      dst_unit_count = sum(len(v) for v in dst_meta_by_handle.values())
      if not src_metadata or not dst_unit_count:
        ctx.failures.append(
            f"metadata: {len(src_metadata)} source, {dst_unit_count}"
            " destination unit(s)"
        )
        raise ctx.to_error("metadata collection returned an empty side")
      ctx.source_units = tuple(m.unit for m in src_metadata)
      ctx.dst_meta_by_handle = dst_meta_by_handle
      # Diagnostics only (--v=1). Raiden partitions across units sharing a
      # job_name and broadcasts across distinct ones, so these identities decide
      # whether a replica gets a copy or a slice.
      if logging.vlog_is_on(1):
        for side, metas in (("src", src_metadata), ("dst", ctx.dst_metadata)):
          for m in metas:
            logging.vlog(
                1,
                "%s unit job_name=%r job_replica_id=%r shards=%d %s",
                side,
                m.unit.job_name,
                m.unit.job_replica_id,
                len(m.shards),
                list(m.shards),
            )
        # Unequal shard counts are normal -- each side is sized by its own
        # topology. Correctness is the manifest preflight's job, below.
        src_shards = sum(len(m.shards) for m in src_metadata)
        for m in ctx.dst_metadata:
          if src_shards and len(m.shards) != src_shards:
            logging.vlog(
                1,
                "destination %r has %d shard(s) against the source's %d;"
                " expected whenever the two sides differ in topology.",
                m.unit.job_name,
                len(m.shards),
                src_shards,
            )

      # Manifest preflight, before registration and before any downtime:
      # the controller pairs variables by exact name and silently skips
      # mismatches, so a bad wire name or shape must stop the round HERE --
      # afterwards it degrades into a lost tensor under a green round.
      src_manifest_sig, cached_payload_bytes = self._cache.lookup_preflight(
          src_metadata,
          ctx.destination_targets,
          ctx.dst_meta_by_dest,
      )
      if cached_payload_bytes is not None:
        per_dest_problems: list[tuple[_Target, list[str]]] = []
        ctx.payload_bytes = cached_payload_bytes
      else:
        checks = [
            (t, *_manifest_mismatches(src_metadata, pd))
            for t, pd in zip(
                ctx.destination_targets, ctx.dst_meta_by_dest, strict=True
            )
        ]
        ctx.payload_bytes = checks[0][2]
        per_dest_problems = [(t, p) for t, p, _ in checks if p]
      if per_dest_problems and self._try_evict_destinations(
          ctx.destination_targets,
          [(t, ValueError(p[0])) for t, p in per_dest_problems],
          phase="manifest_preflight",
          ctx=ctx,
          allow_active_errors=False,
      ):
        src_manifest_sig, _ = self._cache.lookup_preflight(
            src_metadata, ctx.destination_targets, ctx.dst_meta_by_dest
        )
        per_dest_problems = []
      preflight_problems = list(
          dict.fromkeys(p for _, ps in per_dest_problems for p in ps)
      )
      if preflight_problems:
        ctx.failures.extend(preflight_problems)
        src_names = sorted(
            v.name
            for v in itertools.chain.from_iterable(
                m.variables for m in src_metadata
            )
        )
        dst_names = sorted(
            v.name
            for v in itertools.chain.from_iterable(
                m.variables for m in ctx.dst_metadata
            )
        )
        logging.error(
            "manifest preflight failed: %d source var(s), %d destination"
            " var(s), %d problem(s)\n"
            "  source sample:\n    %s\n"
            "  destination sample:\n    %s\n"
            "  problems (first 20):\n    %s",
            len(src_names),
            len(dst_names),
            len(preflight_problems),
            "\n    ".join(src_names[:8]),
            "\n    ".join(dst_names[:8]),
            "\n    ".join(preflight_problems[:20]),
        )
        raise ctx.to_error(
            "manifest preflight failed before any destination was quiesced;"
            f" no rollback needed ({len(preflight_problems)} problems, first:"
            f" {preflight_problems[0]})"
        )

      if not self._auto_h2d:
        h2h_problems = _auto_h2d_mismatches(ctx.dst_metadata)
        if h2h_problems and self._try_evict_destinations(
            ctx.destination_targets,
            [
                (t, ValueError(p[0]))
                for t, pd in zip(
                    ctx.destination_targets, ctx.dst_meta_by_dest, strict=True
                )
                if (p := _auto_h2d_mismatches(pd))
            ],
            phase="auto_h2d_preflight",
            ctx=ctx,
            allow_active_errors=False,
        ):
          h2h_problems = []
        if h2h_problems:
          ctx.failures.extend(h2h_problems)
          logging.error(
              "auto_h2d=False preflight failed: %d problem(s)\n    %s",
              len(h2h_problems),
              "\n    ".join(h2h_problems[:20]),
          )
          raise ctx.to_error(
              "auto_h2d=False preflight failed before any destination was"
              f" quiesced; no rollback needed ({len(h2h_problems)} problems,"
              f" first: {h2h_problems[0]})"
          )

      self._cache.record_verified_destinations(
          ctx.destination_targets,
          ctx.dst_meta_by_dest,
          delta_layers_sig,
          src_manifest_sig,
          ctx.payload_bytes,
      )

      src_metadata, extra_config = self._apply_delta_round(
          ctx, src_meta_by_source, extra_config
      )

      loop = asyncio.get_running_loop()
      to_register, pending_dests = self._cache.select_registrations(
          src_metadata, ctx.destination_targets, ctx.dst_meta_by_dest
      )
      await self._execute_registrations(ctx, to_register, pending_dests, loop)
      register_span.close()

      prepared_request = self.build_request(
          policy_version,
          req_id=req_id,
          uuid=uuid,
          round_index=round_index,
          source_metadata=tuple(src_metadata),
          min_retained_policy_version=min_retained_policy_version,
          **extra_config,
      )

      if self._auto_h2d:
        await self._run_pre_phase(ctx, prepared_request, allow_eviction=True)
      await self._run_transfer_phase(ctx, sources, prepared_request, loop)
      if not self._auto_h2d:
        # Destinations confirmed auto_h2d=False above, so H2H transfer landed in
        # host staging DRAM while rollouts kept serving; downtime starts here.
        await self._run_pre_phase(ctx, prepared_request, allow_eviction=False)

      destinations = ctx.destinations
      ctx.state = RoundState.H2D_IN_PROGRESS
      with self._otel.track_phase("h2d"):
        h2d_values, h2d_failures = await self._phase_values_and_failures(
            destinations, "weight_sync", prepared_request, self._timeouts.h2d
        )
      if h2d_failures:
        # Staging-only H2D means the serving copy is untouched everywhere,
        # so rolling all destinations back is safe even though some finished.
        ctx.failures += h2d_failures
        ctx.state = await self._rollback(
            destinations, prepared_request, ctx.failures
        )
        self._poison_if_needed(ctx)
        await self._record_workers(
            ctx, destinations, prepared_request, "weight_sync failed"
        )
        raise ctx.to_error("weight_sync (H2D) failed")

      ctx.state = RoundState.PENDING_COMMIT
      with self._otel.track_phase("post"):
        post_results = await self._phase_results(
            destinations,
            "post_weight_sync",
            prepared_request,
            self._timeouts.post,
        )
      failed_posts = [(d, e) for d, _, e in post_results if e is not None]
      if failed_posts:
        ctx.state = await self._resolve_post_failures(
            destinations,
            failed_posts,
            prepared_request,
            ctx.failures,
            ctx.worker_reports,
        )
        if ctx.state is not RoundState.COMMITTED:
          self._poison_if_needed(ctx)
          await self._record_workers(
              ctx, destinations, prepared_request, "post_weight_sync failed"
          )
          raise ctx.to_error(
              "post_weight_sync did not commit everywhere; see workers"
          )

      ctx.state = RoundState.COMMITTED
      self._last_committed_version = policy_version
      self._confirm_delta_round(ctx)
      self._cache.mark_committed(req_id, uuid)
      round_done["num_destinations"] = len(destinations)
      for wid, handle in destinations:
        ctx.worker_reports.setdefault(
            wid,
            WorkerRoundReport(worker_id=wid, phase="committed", handle=handle),
        )
      self._record_round_metrics(
          ctx,
          round_done=round_done,
          round_start_time=round_start_time,
          src_metadata=src_metadata,
          h2d_values=h2d_values,
          total_replicas=len(destinations),
      )
      return ctx.to_result()

    except asyncio.CancelledError:
      # The caller's task got cancelled mid-round.
      if ctx.transfer_in_flight:
        # The cancel landed while the blocking transfer may still be running
        # in its executor thread, which cancellation cannot reach. This is
        # the timeout case with a different trigger: aborting destinations or
        # releasing source staging could destroy memory the live transfer is
        # using, so neither happens and the coordinator poisons itself.
        ctx.failures.append(
            "cancelled during transfer; the executor thread may still be"
            " writing"
        )
        ctx.state = RoundState.UNKNOWN_TRANSFER_STATE
        ctx.release_source = False
        self._poison_if_needed(ctx)
        logging.error(
            "round %d cancelled during transfer: destinations NOT aborted,"
            " source staging NOT released; coordinator poisoned",
            round_index,
        )
        raise
      # Quiesced destinations must not be stranded unserving; the recovery is
      # shielded from the cancellation so it actually runs.
      if (
          ctx.quiesce_attempted
          and prepared_request is not None
          and ctx.state not in (RoundState.UNKNOWN_TRANSFER_STATE,)
      ):
        if ctx.state is RoundState.PENDING_COMMIT:
          # Post RPCs were in flight: some workers may already have
          # published. A blanket rollback would no-op on those (abort after
          # commit protects the publish) while unwinding the rest -- a
          # mixed-version fleet with nobody told. Sort by each worker's own
          # report, abort only the unpublished, and poison if the fleet
          # ended up split.
          async def recover_pending_commit() -> None:
            # The SAME classification as _resolve_post_failures, for the
            # same reason: `_worker_phase` returns None both for
            # "unreachable" and "on a different round", and nothing can be
            # inferred from None -- including that the worker did NOT
            # publish. Aborting it could roll back a publish that happened.
            # Only a positively confirmed quiesced-and-unpublished worker
            # is an abort candidate, on this path like every other.
            committed_ws: list[_Participant] = []
            recovered_ws: list[_Participant] = []
            abortable: list[_Participant] = []
            unknown_ws: list[_Participant] = []
            phases = await asyncio.gather(*[
                self._worker_phase(d, prepared_request)
                for d in ctx.destinations
            ])
            for destination, phase in zip(ctx.destinations, phases):
              if phase == "committed":
                committed_ws.append(destination)
              elif phase == "aborted":
                recovered_ws.append(destination)  # already rolled back
              elif phase in ("prepared", "h2d_done"):
                abortable.append(destination)
              else:
                unknown_ws.append(destination)
            for wid, _ in unknown_ws:
              ctx.failures.append(
                  f"{wid}: state unknown at"
                  " cancellation; not aborted (an abort could roll back a"
                  " publish that happened)"
              )
            abort_failures: list[str] = []
            if abortable and not committed_ws and not unknown_ws:
              # Uniform rollback is allowed only when the round PROVABLY
              # published nowhere. With a commit present, aborting an
              # h2d_done worker would reopen it serving the old policy next
              # to workers serving the new one -- the normal path refuses
              # exactly that (it leaves the worker quiesced with
              # needs_restart), and cancellation is no license for it. With
              # an unknown present, the unknown may BE a commit.
              abort_failures = await self._abort_all(
                  abortable, prepared_request
              )
              ctx.failures.extend(abort_failures)
              # A clean abort RPC includes the no-op-on-committed case (a
              # post that finished between classification and the abort), so
              # the reports are re-read: without this, an actually-committed
              # fleet would end unrecorded and unpoisoned.
              recheck = await asyncio.gather(
                  *[self._worker_phase(d, prepared_request) for d in abortable]
              )
              rechecked = list(zip(abortable, recheck))
              abortable = []
              for destination, phase in rechecked:
                wid = destination[0]
                if phase == "committed":
                  committed_ws.append(destination)
                  ctx.failures.append(
                      f"{wid}: abort returned cleanly"
                      " but the worker reports committed; the publish"
                      " stands and was NOT rolled back"
                  )
                elif phase == "aborted":
                  recovered_ws.append(destination)
                else:
                  unknown_ws.append(destination)
                  ctx.failures.append(
                      f"{wid}: rollback unconfirmed"
                      " after a clean abort; the worker reports"
                      f" {phase or 'unknown'!r}"
                  )
            elif abortable:
              for wid, _ in abortable:
                ctx.failures.append(
                    f"{wid}: left quiesced, not aborted:"
                    " the round has a commit or an unknown elsewhere, and"
                    " reopening this worker on the old policy would serve"
                    " mixed versions"
                )
            not_committed = abortable + recovered_ws + unknown_ws
            # Same precedence as the normal path: an unknown worker outranks
            # a version split, because "unknown" already contains the
            # possibility of one and nothing about the fleet can be stated
            # until that worker is recovered.
            if unknown_ws or abort_failures:
              ctx.state = RoundState.FAILED_NEEDS_RESTART
            elif committed_ws and not_committed:
              ctx.state = RoundState.PARTIALLY_COMMITTED
              logging.error(
                  "round %d cancelled during post: %d worker(s) committed,"
                  " %d did not; fleet holds mixed versions",
                  round_index,
                  len(committed_ws),
                  len(not_committed),
              )
            elif committed_ws:
              # Everyone published: the cancel lost the result, not the
              # round. Record the version so the next round's regression
              # guard stays truthful.
              self._last_committed_version = policy_version
            else:
              ctx.state = RoundState.ABORTED
            self._poison_if_needed(ctx)

          await asyncio.shield(recover_pending_commit())
        else:
          logging.warning(
              "round %d cancelled mid-flight; rolling destinations back",
              round_index,
          )
          abort_failures = await asyncio.shield(
              self._abort_all(ctx.destinations, prepared_request)
          )
          if abort_failures:
            # A dropped rollback failure would leave poisoned=None over a
            # worker that may be stuck unserving.
            ctx.failures.extend(abort_failures)
            ctx.state = RoundState.FAILED_NEEDS_RESTART
            self._poison_if_needed(ctx)
            logging.error(
                "cancelled-round rollback incomplete: %s", abort_failures
            )
          else:
            ctx.state = RoundState.ABORTED
      raise
    finally:
      register_span.close()
      try:
        if ctx.release_source:
          await self._release_sources(
              sources,
              prepared_request or request,
              req_id=req_id,
              policy_version=policy_version,
              round_index=round_index,
              release_task=ctx.release_task,
          )
        else:
          logging.error(
              "round %d: source staging deliberately NOT released; a timed-out"
              " transfer may still be reading it",
              round_index,
          )
      finally:
        round_done["state"] = ctx.state.value
        round_done["ok"] = ctx.state is RoundState.COMMITTED
        # Pass (None, None, None) intentionally so OtelEventLogger.span() still
        # merges round_done["state"] when the round exits via an exception.
        round_cm.__exit__(None, None, None)

  async def _release_one_source(
      self,
      wid: str,
      handle: remote_execution.ActorHandle,
      release_request: datatypes.WeightSyncRequest,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
  ) -> None:
    """Releases staged weights on one source worker with bounded retries."""
    with self._event_span(
        "release",
        req_id=req_id,
        policy_version=policy_version,
        round_index=round_index,
        worker_id=wid,
        worker_role=self._source_role,
    ):
      for attempt in range(1, _SOURCE_RELEASE_MAX_ATTEMPTS + 1):
        try:
          await asyncio.wait_for(
              handle.asubmit("release_weight_sync", release_request),
              self._timeouts.release,
          )
          break
        except (asyncio.CancelledError, TimeoutError):
          # Do not retry timeouts: an unanswered release RPC may still
          # be queued or executing on the source worker (and a late
          # duplicate could overlap the next round's prepare), and
          # retrying timeouts would multiply worst-case `finally:`
          # latency by `_SOURCE_RELEASE_MAX_ATTEMPTS`.
          raise
        except Exception as e:  # pylint: disable=broad-except
          if attempt == _SOURCE_RELEASE_MAX_ATTEMPTS:
            raise
          logging.warning(
              "source %s failed to release round %d staging (attempt"
              " %d/%d), retrying: %r",
              wid,
              round_index,
              attempt,
              _SOURCE_RELEASE_MAX_ATTEMPTS,
              e,
          )
          await asyncio.sleep(_SOURCE_RELEASE_RETRY_BACKOFF_S)

  async def _run_release_sources(
      self,
      sources: Sequence[_Participant],
      release_request: datatypes.WeightSyncRequest,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
  ) -> list[BaseException | None]:
    """Runs source releases under truthful OTel `release` phase timing."""
    with self._otel.track_phase("release"):
      return await asyncio.gather(
          *[
              self._release_one_source(
                  wid,
                  handle,
                  release_request,
                  req_id=req_id,
                  policy_version=policy_version,
                  round_index=round_index,
              )
              for wid, handle in sources
          ],
          return_exceptions=True,
      )

  async def _release_sources(
      self,
      sources: Sequence[_Participant],
      release_request: datatypes.WeightSyncRequest,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
      release_task: Optional[asyncio.Task[list[BaseException | None]]] = None,
  ) -> None:
    """Releases staged weights on source workers with shielded completion."""
    # Shielded AND awaited to completion on cancellation. The shield
    # alone only stops the cancel from killing the release; the awaiting
    # coroutine still leaves immediately, so the release would run on
    # behind a round the caller already considers over -- overlapping the
    # next round's prepare, or a close() that frees what it is reading.
    # Because `TimeoutError` is not retried, worst-case wait here is
    # typically bounded to one `timeouts.release` deadline (or up to
    # `_SOURCE_RELEASE_MAX_ATTEMPTS * timeouts.release` plus backoff if
    # every attempt fails late with a non-timeout transport error).
    task = release_task or asyncio.create_task(
        self._run_release_sources(
            sources,
            release_request,
            req_id=req_id,
            policy_version=policy_version,
            round_index=round_index,
        )
    )
    try:
      release_errors = await asyncio.shield(task)
    except asyncio.CancelledError:
      release_errors = await task
      for (wid, _), error in zip(sources, release_errors):
        if isinstance(error, BaseException):
          logging.warning(
              "source %s failed to release round %d staging during a"
              " cancellation: %r",
              wid,
              round_index,
              error,
          )
      raise
    for (wid, _), error in zip(sources, release_errors):
      if isinstance(error, BaseException):
        logging.warning(
            "source %s failed to release round %d staging: %r",
            wid,
            round_index,
            error,
        )

  async def _resolve_post_failures(
      self,
      destinations: Sequence[_Participant],
      failed_posts: Sequence[tuple[_Participant, BaseException]],
      request: datatypes.WeightSyncRequest,
      failures: list[str],
      worker_reports: dict[str, WorkerRoundReport],
  ) -> RoundState:
    """Classifies post failures by the worker's own report, then acts.

    `_call_phase` already treated workers reporting "committed" as successes,
    so what arrives here failed AND did not confirm the publish. Each is
    classified by its explicit report:

      "h2d_done"   the publish definitively did not happen; retry once
                   (post is idempotent for the round key).
      "aborted"    the worker rolled this round back (an out-of-band abort,
                   or its tracker refusing to commit an aborted round). It is
                   alive and consistent on the OLD weights -- a version
                   outcome, not a health problem. Never retried: the round
                   key is dead on that worker.
      unknown      the worker is unreachable or on another round; nothing can
                   be inferred, including that it did NOT publish. Marked
                   needs_restart, never retried, never aborted (an abort
                   could roll back a publish that actually happened).

    Outcome: everyone committed after retry -> COMMITTED. Any unknown ->
    FAILED_NEEDS_RESTART. Nobody committed and everyone alive -> rollback ->
    ABORTED. Some committed and some not -> PARTIALLY_COMMITTED.
    """
    retryable: list[_Participant] = []
    rolled_back: list[_Participant] = []
    unknown: list[_Participant] = []
    phases = await asyncio.gather(
        *[self._worker_phase(d, request) for d, _ in failed_posts]
    )
    for (destination, error), phase in zip(failed_posts, phases):
      wid, handle = destination
      if phase == "committed":
        # The RPC failed but the worker finished publishing between
        # _call_phase's reconciliation poll and this one -- a timed-out post
        # can still be executing at the first poll. Same verdict as
        # _PHASE_ACCEPTS["post_weight_sync"]: success.
        logging.info(
            "%s: post_weight_sync failed (%r) but the worker now reports"
            " committed; treating as success",
            wid,
            error,
        )
        continue
      if phase == "h2d_done":
        retryable.append(destination)
      elif phase == "aborted":
        rolled_back.append(destination)
        failures.append(
            f"{wid}: post_weight_sync: {error!r} (worker aborted the round)"
        )
        worker_reports[wid] = WorkerRoundReport(
            worker_id=wid, phase="aborted", error=repr(error), handle=handle
        )
      else:
        unknown.append(destination)
        failures.append(f"{wid}: post_weight_sync: {error!r} (state unknown)")
        worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase=phase or "unknown",
            error=repr(error),
            needs_restart=True,
            handle=handle,
        )

    still_failed: list[_Participant] = []
    if retryable:
      logging.warning(
          "retrying post_weight_sync on %d destination(s) that report"
          " h2d_done: %s",
          len(retryable),
          [d[0] for d in retryable],
      )
      retry_results = await self._phase_results(
          destinations=retryable,
          method_name="post_weight_sync",
          request=request,
          timeout=self._timeouts.post,
      )
      failed_retries = [
          (destination, error)
          for destination, _, error in retry_results
          if error is not None
      ]
      retry_phases = await asyncio.gather(
          *[self._worker_phase(d, request) for d, _ in failed_retries]
      )
      for (destination, error), phase in zip(failed_retries, retry_phases):
        wid, handle = destination
        # Classify by the worker's CURRENT report, not the pre-retry one:
        # the same late-completion and out-of-band-abort races apply here,
        # and so does the unknown rule -- a worker that was h2d_done before
        # the retry but cannot confirm it now might have published in
        # between. Only a POSITIVELY confirmed h2d_done is an abort
        # candidate; unknown is never aborted, here or anywhere.
        if phase == "committed":
          continue
        if phase == "aborted":
          rolled_back.append(destination)
          failures.append(
              f"{wid}: post_weight_sync retry: {error!r} (worker aborted)"
          )
          worker_reports[wid] = WorkerRoundReport(
              worker_id=wid, phase="aborted", error=repr(error), handle=handle
          )
          continue
        if phase == "h2d_done":
          still_failed.append(destination)
          failures.append(f"{wid}: post_weight_sync retry: {error!r}")
          worker_reports[wid] = WorkerRoundReport(
              worker_id=wid,
              phase="h2d_done",
              error=repr(error),
              needs_restart=True,
              handle=handle,
          )
          continue
        unknown.append(destination)
        failures.append(
            f"{wid}: post_weight_sync retry: {error!r} (state unknown"
            " after retry)"
        )
        worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase=phase or "unknown",
            error=repr(error),
            needs_restart=True,
            handle=handle,
        )

    if not unknown and not still_failed and not rolled_back:
      return RoundState.COMMITTED

    committed_count = (
        len(destinations) - len(unknown) - len(still_failed) - len(rolled_back)
    )
    if unknown:
      return RoundState.FAILED_NEEDS_RESTART
    if committed_count == 0:
      # Nobody published and everyone is alive; a uniform rollback is safe
      # (already-aborted workers treat the extra abort as an idempotent
      # no-op).
      to_abort = list(still_failed) + list(rolled_back)
      rollback_state = await self._rollback(
          to_abort, request, failures, commit_possible=True
      )
      if rollback_state in (RoundState.ABORTED, RoundState.COMMITTED):
        # Every worker confirmed one terminal: the interim per-worker
        # records (h2d_done, needs_restart) are now stale and would direct
        # restarts of healthy workers. The result must agree with its own
        # state.
        phase_name = (
            "aborted" if rollback_state is RoundState.ABORTED else "committed"
        )
        for wid, handle in to_abort:
          previous = worker_reports.get(wid)
          worker_reports[wid] = WorkerRoundReport(
              worker_id=wid,
              phase=phase_name,
              error=previous.error if previous else "",
              needs_restart=False,
              handle=handle,
          )
      return rollback_state
    return RoundState.PARTIALLY_COMMITTED

  async def _rollback(
      self,
      destinations: Sequence[_Participant],
      request: datatypes.WeightSyncRequest,
      failures: list[str],
      *,
      commit_possible: bool = False,
  ) -> RoundState:
    """Aborts every destination; reports honestly if any refused.

    A failed abort is already reconciled against the worker's own report by
    `_call_phase` (`_PHASE_ACCEPTS`), so a lost reply over a real rollback
    does not reach `abort_failures` -- anything that does means the worker
    did not report "aborted".

    `commit_possible` says whether any destination can have PUBLISHED this
    round (post ran somewhere). It decides how much a clean abort RPC
    proves:

      False (pre/H2D failures): no post ever ran, so the tracker's only
        clean-RPC blind spot -- the no-op on a committed round -- cannot
        exist. A clean abort IS the rollback; a later status flake is not
        escalated, because poisoning the coordinator over a worker that
        provably held no publish would turn rollbacks into outages
        (`test_stale_round_report_does_not_count` pins this).
      True (post failures): a clean abort might be that no-op over a post
        that completed between classification and the abort. The reports
        are re-read and only their word counts: confirmed aborted
        everywhere -> ABORTED; any commit -> the publish stands
        (PARTIALLY_COMMITTED, or COMMITTED if every single one turns out
        published); anything unconfirmable -> FAILED_NEEDS_RESTART, because
        "aborted" and "possibly serving the new weights" must never be the
        same verdict.
    """
    abort_failures = await self._abort_all(destinations, request)
    if abort_failures:
      failures += abort_failures
      logging.error(
          "rollback incomplete: %d destination(s) failed to abort and may be"
          " stuck unserving: %s",
          len(abort_failures),
          abort_failures,
      )
      return RoundState.FAILED_NEEDS_RESTART
    if not commit_possible:
      return RoundState.ABORTED
    phases = await asyncio.gather(
        *[self._worker_phase(d, request) for d in destinations]
    )
    published = [
        d[0]
        for d, phase in zip(destinations, phases)
        if phase == "committed"
    ]
    unconfirmed = [
        d[0]
        for d, phase in zip(destinations, phases)
        if phase not in ("committed", "aborted")
    ]
    if published:
      failures.extend(
          f"{wid}: abort returned cleanly but the worker reports committed;"
          " the publish stands and was NOT rolled back"
          for wid in published
      )
    if unconfirmed:
      failures.extend(
          f"{wid}: rollback unconfirmed after a clean abort; the worker's"
          " report does not say aborted"
          for wid in unconfirmed
      )
    if published and len(published) == len(destinations):
      # Every "rollback target" turns out to have published: the round
      # committed everywhere and the aborts were no-ops. Report the truth.
      return RoundState.COMMITTED
    if published:
      logging.error(
          "rollback found %d destination(s) already published: the fleet"
          " holds mixed versions",
          len(published),
      )
      return RoundState.PARTIALLY_COMMITTED
    if unconfirmed:
      logging.error(
          "rollback unconfirmed on %d destination(s); a clean abort here"
          " can be a no-op over a completed publish, so this is not a"
          " certified rollback",
          len(unconfirmed),
      )
      return RoundState.FAILED_NEEDS_RESTART
    return RoundState.ABORTED
