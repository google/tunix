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
each side exactly once per round, registers every work unit, and drives the
round. The default deployment uses `RaidenHandler`, but no coordinator,
worker protocol, or public result below contains a Raiden type or planner
option.

One round, in order:

    source                          destination
    ------                          -----------
    prepare_weight_sync()                                    (both sides still
      rebind arrays, FFI D2H,                                serving; metadata
      return this round's metadata                           and registration
      [source_prepared is set]                               happen before any
                                    bind_weight_sync()       downtime)
                                      idempotent; builds
                                      the synchronizer if
                                      absent, keeps ports
                                    get_weight_sync_metadata()
    [register all units]
                                    pre_weight_sync()
                                      stop admitting, drain,
                                      free prefix + KV cache
    [handler.transfer]  --------->  (transport delivers the prepared weights)
                                    weight_sync()
                                      materialize into the STAGING copy only;
                                      record pending policy version
                                    post_weight_sync()
                                      atomically publish staging as serving,
                                      rebuild KV cache, resume admitting
    release_weight_sync()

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
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
import contextlib
import dataclasses
import enum
import functools
import itertools
import math
import os
import threading
import time
from typing import Any, Optional, TYPE_CHECKING

from absl import logging
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import otel_events
from tunix.dist_rl.common import otel_metrics
from tunix.dist_rl.common import timeouts as timeouts_lib
from tunix.dist_rl.weight_sync import basic_handler
from tunix.dist_rl.weight_sync import weight_sync
from tunix.dist_rl.worker import remote_execution

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  # Type-only: rollout workers import this module and must not import the
  # orchestrator at runtime (packaged `tunix.dist_rl.worker` would cycle).
  from tunix.dist_rl.orchestrator import worker_registry  # pylint: disable=g-bad-import-order,g-import-not-at-top

_SOURCE_RELEASE_MAX_ATTEMPTS = 3
_SOURCE_RELEASE_RETRY_BACKOFF_S = 0.05
_PHASE_EVENT_NAMES: dict[str, str] = {
    "pre_weight_sync": "pre",
    "weight_sync": "install",
    "post_weight_sync": "post",
    "abort_weight_sync": "abort",
}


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
    from tunix.dist_rl.weight_sync import raiden_handler

    handler = raiden_handler.RaidenHandler(
        transfer_options=raiden_handler.make_host_staged_transfer_options()
    )
    logging.info("Built RaidenHandler natively; port %d", handler.port)
    return handler
  if resolved_mode == weight_sync.WeightSyncMode.FS:
    from tunix.dist_rl.weight_sync import fs_handler  # pylint: disable=g-import-not-at-top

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


def _manifest_mismatches(
    src_metadata: Sequence[weight_sync.WorkUnitMetadata],
    dst_by_wid: Mapping[str, Sequence[weight_sync.WorkUnitMetadata]],
) -> tuple[list[str], int, dict[str, str]]:
  """Name/shape/item_size preflight per destination plus payload bytes.

  The controller pairs variables by EXACT name and silently skips
  mismatches -- a typo'd wire name loses a tensor while the round still
  reports success. This check runs before any destination is quiesced, so
  a mismatch costs nothing but the round attempt. Checking per destination
  attributes mismatches to the destination that caused them; source-side
  problems are returned without blaming any destination.

  Args:
    src_metadata: Source work-unit metadata collected from trainer hosts.
    dst_by_wid: Destination work-unit metadata grouped by destination worker ID.

  Returns:
    A `(problems, payload_bytes, errors_by_wid)` tuple with human-readable
    mismatch descriptions, logical source payload bytes, and the first
    mismatch per failing destination worker ID (empty on source-side errors).
  """
  src_problems: list[str] = []
  src = _manifest_entries(src_metadata, "source", src_problems)
  payload_bytes = _manifest_payload_bytes(src)
  if src_problems:
    return src_problems, payload_bytes, {}
  all_problems: list[str] = []
  errors_by_wid: dict[str, str] = {}
  for wid, metas in dst_by_wid.items():
    problems: list[str] = []
    dst = _manifest_entries(metas, "destination", problems)
    problems.extend(
        f"preflight: source variable {name!r} has no destination counterpart"
        for name in sorted(set(src) - set(dst))
    )
    problems.extend(
        f"preflight: destination variable {name!r} has no source counterpart"
        for name in sorted(set(dst) - set(src))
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
    if problems:
      errors_by_wid[wid] = f"manifest preflight: {problems[0]}"
      all_problems.extend(f"{wid}: {p}" for p in problems)
  return all_problems, payload_bytes, errors_by_wid


def _auto_h2d_mismatches(
    dst_by_wid: Mapping[str, Sequence[weight_sync.WorkUnitMetadata]],
) -> tuple[list[str], dict[str, str]]:
  """Verifies every destination work unit confirmed `auto_h2d=False`.

  When `auto_h2d=False`, `handler.transfer()` runs while destinations are still
  serving. A destination with `auto_h2d=True` (or unreported `None`) could
  stream incoming bytes directly into live device HBM during decoding, so the
  round refuses to proceed before any destination is quiesced.

  Args:
    dst_by_wid: Destination work-unit metadata grouped by destination worker ID.

  Returns:
    A `(problems, errors_by_wid)` tuple with human-readable preflight error
    strings and the first mismatch per failing destination worker ID.
  """
  all_problems: list[str] = []
  errors_by_wid: dict[str, str] = {}
  for wid, metas in dst_by_wid.items():
    problems = [
        f"preflight: destination unit {m.unit.job_name}:{m.unit.job_replica_id}"
        f" reported auto_h2d={m.auto_h2d!r}, expected False when"
        " auto_h2d=False"
        for m in metas
        if m.auto_h2d is None or m.auto_h2d
    ]
    if problems:
      errors_by_wid[wid] = f"auto_h2d preflight: {problems[0]}"
      all_problems.extend(f"{wid}: {p}" for p in problems)
  return all_problems, errors_by_wid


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
      worker could not be reached at all, or "preparing" when the coordinator
      attributed a pre-quiesce failure before entering `pre_weight_sync`).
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

  @property
  def success(self) -> bool:
    return self.state is RoundState.COMMITTED


class WeightSyncError(RuntimeError):
  """A round did not commit. Carries the round's result.

  Raised rather than returned: an unchecked `success=False` silently leaves
  the RL loop training against stale samplers. When destination fault tolerance
  is configured via `fault_tolerance_config`, `sync()` raises only after
  its recovery (see `sync()`) gave up; `result.state` and `result.workers` say
  what the fleet looks like.
  """

  def __init__(self, message: str, result: WeightSyncResult):
    super().__init__(message)
    self.result = result


OnDestinationFailedFn = Callable[
    [remote_execution.ActorHandle, Exception], None
]


@dataclasses.dataclass(frozen=True)
class WeightSyncFaultToleranceConfig:
  """Destination fault-tolerance configuration for `WeightSyncCoordinator`.

  Attributes:
    on_destination_failed: Callback invoked to evict each failed destination
      handle, or `None` when destination fault tolerance is disabled.
    max_retries: Maximum number of times a failed round is re-run on surviving
      destinations (or without `PENDING_WEIGHT_SYNC` destinations after an
      unattributed `ABORTED` failure). Failed evictable destinations are still
      evicted even when `max_retries=0` or the retry budget is exhausted.
    evictable_statuses: `AdmissionStatus` values a failed destination may have
      had at the start of the round for the round to be recovered. `None`
      (default) allows any status. A failure on any other status (such as
      `ACTIVE` when `FaultToleranceConfig.enabled=False`) re-raises
      `WeightSyncError` without evicting any worker or clearing poison.
  """

  on_destination_failed: Optional[OnDestinationFailedFn] = None
  max_retries: int = 0
  evictable_statuses: Optional[Collection[datatypes.AdmissionStatus]] = None

  def __post_init__(self) -> None:
    if isinstance(self.max_retries, bool) or not isinstance(
        self.max_retries, int
    ):
      raise TypeError(f"max_retries must be an int, got {self.max_retries!r}")
    if self.max_retries < 0:
      raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
    if self.max_retries > 0 and self.on_destination_failed is None:
      raise ValueError(
          "max_retries > 0 requires on_destination_failed to be set"
      )
    if self.evictable_statuses is not None:
      if isinstance(self.evictable_statuses, (str, bytes)):
        raise TypeError(
            "evictable_statuses must be a collection of AdmissionStatus, got"
            f" {self.evictable_statuses!r}"
        )
      statuses = frozenset(self.evictable_statuses)
      if not all(isinstance(s, datatypes.AdmissionStatus) for s in statuses):
        raise TypeError(
            "evictable_statuses must be a collection of AdmissionStatus, got"
            f" {self.evictable_statuses!r}"
        )
      object.__setattr__(self, "evictable_statuses", statuses)


@dataclasses.dataclass
class _SourceStaging:
  """Owns source staging metadata and idempotent release across retries."""

  src_metadata: tuple[weight_sync.WorkUnitMetadata, ...] = ()
  release_request: Optional[datatypes.WeightSyncRequest] = None
  req_id: str = ""
  round_index: int = 0
  released: bool = False
  skip_release: bool = False

  @property
  def is_staged(self) -> bool:
    return self.release_request is not None

  def record(
      self,
      src_metadata: Sequence[weight_sync.WorkUnitMetadata],
      release_request: datatypes.WeightSyncRequest,
      *,
      req_id: str,
      round_index: int,
  ) -> None:
    self.src_metadata = tuple(src_metadata)
    self.release_request = release_request
    self.req_id = req_id
    self.round_index = round_index

  def mark_skip_release(self) -> None:
    self.skip_release = True

  async def release_once(
      self,
      release_fn: Callable[..., Awaitable[None]],
      sources: Sequence[_Participant],
      *,
      policy_version: int,
  ) -> None:
    """Releases a staged source at most once with consistent event tagging."""
    if not self.is_staged or self.released or self.skip_release:
      return
    assert self.release_request is not None
    self.released = True
    await release_fn(
        sources,
        self.release_request,
        req_id=self.req_id,
        policy_version=policy_version,
        round_index=self.round_index,
    )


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
  destination_units: tuple[weight_sync.WorkUnitId, ...] = ()
  failures: list[str] = dataclasses.field(default_factory=list)
  worker_reports: dict[str, WorkerRoundReport] = dataclasses.field(
      default_factory=dict
  )
  phase_errors: dict[str, str] = dataclasses.field(default_factory=dict)
  quiesce_attempted: bool = False
  release_source: bool = True
  payload_bytes: int = 0
  # True exactly while the blocking transfer may be running in its executor
  # thread. Cancellation cannot reach that thread, so a cancel landing in this
  # window gets the timeout treatment, not the rollback treatment.
  transfer_in_flight: bool = False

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
    )

  def to_error(self, message: str) -> WeightSyncError:
    return WeightSyncError(
        f"round {self.round_index} (req_id {self.req_id}, uuid {self.uuid}):"
        f" {message}; final state {self.state.value}",
        self.to_result(),
    )

  def preparing_error(
      self,
      destinations: Sequence[_Participant],
      message: str,
      *,
      record_workers: bool = True,
  ) -> WeightSyncError:
    """Attaches preparing-phase destination reports and builds `WeightSyncError`."""
    if record_workers:
      for wid, handle in destinations:
        if wid in self.phase_errors:
          self.worker_reports[wid] = WorkerRoundReport(
              worker_id=wid,
              phase="preparing",
              handle=handle,
              error=self.phase_errors[wid],
          )
    return self.to_error(message)

  def parse_destination_metadata(
      self,
      destinations: Sequence[_Participant],
      dst_meta_lists: Sequence[Any],
  ) -> tuple[
      list[weight_sync.WorkUnitMetadata],
      dict[str, list[weight_sync.WorkUnitMetadata]],
  ]:
    """Parses destination metadata per worker, attributing empty/malformed entries."""
    dst_metadata: list[weight_sync.WorkUnitMetadata] = []
    dst_by_wid: dict[str, list[weight_sync.WorkUnitMetadata]] = {}
    for (wid, _), per_dest in zip(destinations, dst_meta_lists, strict=True):
      if not per_dest:
        self.phase_errors[wid] = "empty destination metadata"
        continue
      try:
        parsed = [weight_sync.dict_to_metadata(m) for m in per_dest]
      except Exception as e:  # pylint: disable=broad-except
        self.phase_errors[wid] = f"invalid destination metadata: {e!r}"
        continue
      dst_metadata.extend(parsed)
      dst_by_wid[wid] = parsed
    return dst_metadata, dst_by_wid

  def check_preflights(
      self,
      src_metadata: Sequence[weight_sync.WorkUnitMetadata],
      dst_metadata: Sequence[weight_sync.WorkUnitMetadata],
      dst_by_wid: Mapping[str, Sequence[weight_sync.WorkUnitMetadata]],
      destinations: Sequence[_Participant],
      *,
      auto_h2d: bool,
  ) -> None:
    """Runs manifest and `auto_h2d=False` preflights, raising on mismatch."""
    # Both preflights run before raising so destinations broken in different
    # ways are attributed and evicted in a single retry (except on source-side
    # manifest errors, where retrying cannot succeed).
    preflight_problems, self.payload_bytes, manifest_errors = (
        _manifest_mismatches(src_metadata, dst_by_wid)
    )
    self.phase_errors.update(manifest_errors)
    if preflight_problems:
      self.failures.extend(preflight_problems)
      src_names = sorted(
          v.name
          for v in itertools.chain.from_iterable(
              m.variables for m in src_metadata
          )
      )
      dst_names = sorted(
          v.name
          for v in itertools.chain.from_iterable(
              m.variables for m in dst_metadata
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

    h2h_problems: list[str] = []
    if not auto_h2d and (not preflight_problems or manifest_errors):
      h2h_problems, h2h_errors = _auto_h2d_mismatches(dst_by_wid)
      for wid, err in h2h_errors.items():
        if wid not in self.phase_errors:
          self.phase_errors[wid] = err
      if h2h_problems:
        self.failures.extend(h2h_problems)
        logging.error(
            "auto_h2d=False preflight failed: %d problem(s)\n    %s",
            len(h2h_problems),
            "\n    ".join(h2h_problems[:20]),
        )

    if preflight_problems or h2h_problems:
      label, problems = (
          ("manifest", preflight_problems)
          if preflight_problems
          else ("auto_h2d=False", h2h_problems)
      )
      raise self.preparing_error(
          destinations,
          f"{label} preflight failed before any destination was quiesced;"
          f" no rollback needed ({len(problems)} problems, first:"
          f" {problems[0]})",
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
      fault_tolerance_config: Optional[WeightSyncFaultToleranceConfig] = None,
  ):
    if not isinstance(auto_h2d, bool):
      raise TypeError(f"auto_h2d must be a bool, got {auto_h2d!r}")
    if not auto_h2d and (
        isinstance(first_uuid, bool)
        or not isinstance(first_uuid, int)
        or first_uuid <= 0
    ):
      raise ValueError(
          "auto_h2d=False requires an integer first_uuid > 0, got"
          f" {first_uuid!r}"
      )
    self._registry = registry
    self._handler = handler
    self._source_role = source_role
    self._destination_role = destination_role
    self._controller_id = controller_id
    self._req_id_prefix = req_id_prefix
    self._timeouts = timeouts or PhaseTimeouts()
    self._auto_h2d = auto_h2d
    self._fault_tolerance_config = (
        fault_tolerance_config or WeightSyncFaultToleranceConfig()
    )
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

  @property
  def auto_h2d(self) -> bool:
    """Whether destinations auto-H2D during transfer (quiesced beforehand)."""
    return self._auto_h2d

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
    """Clears the poison after the operator restored the fleet.

    Deliberately explicit: the coordinator cannot verify the recovery, it can
    only insist a human (or supervisor) claims it happened.
    """
    logging.warning("coordinator poison cleared: %s", self._poisoned)
    self._poisoned = None

  # ---------------------------------------------------------------- lookup

  def _members(
      self,
      role: str,
      *,
      statuses: Collection[datatypes.AdmissionStatus] = (
          datatypes.AdmissionStatus.ACTIVE,
      ),
  ) -> list[_Participant]:
    """Returns `(worker_id, handle)` for `role` workers in `statuses`."""
    targets = self._registry.targets(role, statuses=statuses)
    if not targets:
      raise ValueError(
          f"no workers registered for role {role!r} with status in"
          f" {[s.value for s in statuses]}"
      )
    return [(info.worker_id, handle) for info, handle in targets]

  def _sources(self) -> list[_Participant]:
    return self._members(self._source_role)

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

  async def _call_worker(
      self,
      wid: str,
      handle: remote_execution.ActorHandle,
      method_name: str,
      *args: Any,
      timeout: float,
  ) -> Any:
    """Calls `method_name` on `handle`, mapping transport cancels to errors.

    grpc.aio cancels in-flight calls with `asyncio.CancelledError` when the
    channel is closed (e.g. by a concurrent eviction). Unless the calling task
    itself is being cancelled, that is a worker failure, so it is raised as
    `ConnectionError`.

    Args:
      wid: Worker ID of the target participant (used in error messages).
      handle: ActorHandle to invoke `method_name` on.
      method_name: Remote method name to submit.
      *args: Positional arguments forwarded to `handle.asubmit`.
      timeout: Per-RPC deadline in seconds.

    Returns:
      The remote call result returned by `handle.asubmit`.
    """
    try:
      return await asyncio.wait_for(
          handle.asubmit(method_name, *args),
          timeout,
      )
    except asyncio.CancelledError as exc:
      curr_task = asyncio.current_task()
      if curr_task is None or curr_task.cancelling() > 0:
        raise
      raise ConnectionError(
          f"transport cancelled {method_name} on {wid}"
      ) from exc

  async def _worker_phase(
      self,
      destination: _Participant,
      request: datatypes.WeightSyncRequest,
  ) -> Optional[str]:
    """The worker's self-reported phase for THIS round, or None if unknown."""
    wid, handle = destination
    try:
      report = await self._call_worker(
          wid,
          handle,
          "get_weight_sync_status",
          timeout=self._timeouts.status,
      )
    except Exception:  # pylint: disable=broad-except
      return None
    if report.get("req_id") == request.extra_config.get(
        "req_id"
    ) and report.get("uuid") == request.extra_config.get("uuid"):
      return report.get("phase")
    return None

  async def _call_phase(
      self,
      destination: _Participant,
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
  ) -> Optional[BaseException]:
    """Runs one phase method on one destination. Returns its failure, if any.

    ANY failure -- timeout, connection reset, transport error -- is reconciled
    against the worker's own round report before being declared real: an RPC
    error means the reply is lost, not that the work did not happen, and for
    `post_weight_sync` in particular the work may be a completed publish.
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
        await self._call_worker(
            wid, handle, method_name, request, timeout=timeout
        )
        return None
      except asyncio.CancelledError:
        raise
      except (KeyboardInterrupt, SystemExit):
        raise  # interpreter shutdown is not a phase failure to reconcile
      except BaseException as e:  # pylint: disable=broad-except
        if accepts is not None:
          phase = await self._worker_phase(destination, request)
          if phase is not None and phase in accepts:
            logging.info(
                "%s on %s failed (%r) but the worker reports phase %s for this"
                " round; treating as success",
                method_name,
                wid,
                e,
                phase,
            )
            return None
        phase_done["ok"] = False
        return e

  async def _phase_results(
      self,
      destinations: Sequence[_Participant],
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
  ) -> list[tuple[_Participant, Optional[BaseException]]]:
    errors = await asyncio.gather(*[
        self._call_phase(d, method_name, request, timeout) for d in destinations
    ])
    return list(zip(destinations, errors))

  async def _phase_on_all(
      self,
      destinations: Sequence[_Participant],
      method_name: str,
      request: datatypes.WeightSyncRequest,
      timeout: float,
      *,
      phase_errors: dict[str, str],
  ) -> list[str]:
    """Runs `method_name` across `destinations` and returns any failures."""
    failures: list[str] = []
    for (wid, _), error in await self._phase_results(
        destinations, method_name, request, timeout
    ):
      if error is not None:
        failures.append(f"{wid}: {method_name}: {error!r}")
        phase_errors[wid] = repr(error)
    return failures

  async def _abort_all(
      self,
      destinations: Sequence[_Participant],
      request: datatypes.WeightSyncRequest,
      *,
      clean_abort_reports: Optional[dict[str, WorkerRoundReport]] = None,
      phase_errors: Optional[Mapping[str, str]] = None,
  ) -> list[str]:
    """Rolls back every destination given, returning rollback failures.

    Every destination the round touched is aborted, not only the ones whose
    phase call returned cleanly: a worker that raised halfway through pre may
    already have gated admission or freed its cache, and abort is idempotent
    by contract, so over-calling is safe where under-calling strands a worker.
    When `clean_abort_reports` is passed (`not commit_possible`), cleanly
    aborted destinations are recorded directly so `_record_workers()` does not
    re-poll them when a sibling fails abort.
    """
    errors = phase_errors or {}
    abort_failures: list[str] = []
    for (wid, handle), err in await self._phase_results(
        destinations, "abort_weight_sync", request, self._timeouts.abort
    ):
      if err is not None:
        abort_failures.append(f"{wid}: abort_weight_sync: {err!r}")
      elif clean_abort_reports is not None and wid not in clean_abort_reports:
        clean_abort_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase="aborted",
            error=errors.get(wid, ""),
            needs_restart=False,
            handle=handle,
        )
    return abort_failures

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
    """Runs weight sync until it commits or recovery gives up.

    Anything short of COMMITTED raises `WeightSyncError` carrying the final
    attempt's result; by then rollback (where safe) has already run and the
    result's state and per-worker reports say what the fleet looks like.

    When `fault_tolerance_config.on_destination_failed` is set, a failed round
    is recovered where that is safe (never after `UNKNOWN_TRANSFER_STATE`):
      1. Failed destinations (`error` or `needs_restart`) are evicted through
         `on_destination_failed`, using the exact handle that took part (even
         on the final attempt or when `max_retries=0`). Nothing is evicted if
         every destination failed (systemic) or a failed destination's status
         is outside `evictable_statuses`. Coordinator poison is cleared once
         every `needs_restart` worker is unregistered and no surviving
         participant published in this round.
      2. If every participant still registered after eviction already committed
         `policy_version`, the round is fast-forwarded to COMMITTED without a
         re-run.
      3. If no destination is blamed (for example, an unattributed `ABORTED`
         transfer failure where all destinations remain reachable) and
         `PENDING_WEIGHT_SYNC` destinations took part, the re-run excludes them
         so a broken newcomer cannot block `ACTIVE` workers; they stay pending
         for the next `sync()`.
      4. Otherwise, after evicting failed destinations (or excluding
         `PENDING_WEIGHT_SYNC` on an unattributed `ABORTED` failure), if no
         surviving participant committed (a split fleet raises with poison
         kept), the round is re-run on the surviving initial participants up to
         `max_retries` times while reusing the single staged source copy.
         Systemic failures (every destination failed), non-evictable destination
         failures, and unattributed failures with no `PENDING_WEIGHT_SYNC`
         participant raise without re-running. `result.round_index` and
         `result.req_id` belong to the last attempt.

    Args:
      policy_version: Version of the weights being pushed. Must not regress
        below the last committed version; pushing the same version again is
        allowed (it is how a failed round is retried).
      destination_statuses: `AdmissionStatus` values of the destination workers
        to include. Defaults to `(ACTIVE,)`.
      min_retained_policy_version: Optional zombie-eviction floor forwarded on
        `WeightSyncRequest` to rollout workers during `post_weight_sync`.
      source_prepared: Set once every source has staged this round's weights and
        returned its metadata. A caller running this round as a task may then
        let the source train again, so the handler must transfer only the staged
        copy. Never set if the round fails before or during source prepare.
      **extra_config: Carried to the workers in the request.

    Returns:
      The committed `WeightSyncResult` from the final attempt executed.

    Raises:
      RuntimeError: If the coordinator is poisoned or a round is already in
        flight.
      ValueError: If `policy_version` regresses, `source_prepared` is passed
        with a handler that reads live weights, or no source or destination
        matches the requested roles/statuses.
      WeightSyncError: If the round (and any configured retries) fails to
        commit.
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

    statuses = tuple(destination_statuses)
    max_retries = self._fault_tolerance_config.max_retries

    sources = tuple(self._sources())
    participants = {
        (info.worker_id, handle): status
        for info, handle, status in self._registry.targets_with_status(
            self._destination_role, statuses=statuses
        )
    }
    if not participants:
      raise ValueError(
          f"no workers registered for role {self._destination_role!r} with"
          f" status in {[s.value for s in statuses]}"
      )

    self._in_flight = True
    start_time = time.monotonic()
    staging = _SourceStaging()
    last_error: Optional[WeightSyncError] = None
    try:
      with self._otel.track_phase("total"):
        try:
          for attempt in range(max_retries + 1):
            if attempt > 0:
              logging.warning(
                  "Retrying weight sync version %d on %s destinations after a"
                  " failure (attempt %d/%d): %s",
                  policy_version,
                  "/".join(s.value for s in statuses),
                  attempt,
                  max_retries,
                  last_error,
              )
            can_retry = attempt < max_retries
            try:
              return await self._run_round(
                  policy_version,
                  extra_config,
                  sources=sources,
                  destinations=list(participants),
                  min_retained_policy_version=min_retained_policy_version,
                  source_prepared=source_prepared,
                  staging=staging,
                  defer_release_on_failure=can_retry,
              )
            except WeightSyncError as e:
              last_error = e
              committed, participants, statuses = self._recover_failed_round(
                  e, participants, statuses, can_retry
              )
              if committed is not None:
                return committed
          assert last_error is not None
          raise last_error
        finally:
          await staging.release_once(
              self._release_sources,
              sources,
              policy_version=policy_version,
          )
    finally:
      elapsed_time = time.monotonic() - start_time
      logging.info("Weight sync finished in %.2f seconds.", elapsed_time)
      self._in_flight = False

  def _evict_and_fast_forward(
      self,
      error: WeightSyncError,
      failed: Sequence[WorkerRoundReport],
      participants: Mapping[_Participant, datatypes.AdmissionStatus],
      on_destination_failed: OnDestinationFailedFn,
  ) -> Optional[WeightSyncResult]:
    """Evicts `failed` destinations, clears poison if clean, or fast-forwards.

    Clears coordinator poison once every `needs_restart` destination is
    unregistered and either zero or all surviving participants committed in
    this round. A split fleet (some survivors committed and some did not)
    raises `error` with poison intact.

    Args:
      error: The round failure being recovered.
      failed: Blamed destination reports (`error` or `needs_restart`).
      participants: Initial participating `(worker_id, handle) -> status` map.
      on_destination_failed: Eviction callback invoked for each failed handle.

    Returns:
      A fast-forwarded `COMMITTED` `WeightSyncResult` if all surviving
      participants already committed this round, or `None` when a retry (or
      error propagation if out of retries) should follow.
    """
    if len(failed) == len(participants):
      logging.error(
          "Every destination failed weight sync round %d; not evicting what"
          " looks like a systemic failure.",
          error.result.round_index,
      )
      raise error
    evictable = self._fault_tolerance_config.evictable_statuses
    if evictable is not None and any(
        participants[(r.worker_id, r.handle)] not in evictable for r in failed
    ):
      raise error
    for r in failed:
      on_destination_failed(
          r.handle,
          RuntimeError(
              r.error or f"weight sync round failed in phase {r.phase}"
          ),
      )
    registered = {
        (info.worker_id, handle)
        for info, handle in self._registry.targets(
            self._destination_role, statuses=None
        )
    }
    if any((r.worker_id, r.handle) in registered for r in failed):
      raise error
    survivors = [p for p in participants if p in registered]
    committed = {
        r.worker_id: r.handle
        for r in error.result.workers
        if r.phase == "committed"
    }
    committed_survivors = sum(
        committed.get(wid) is handle for wid, handle in survivors
    )
    if 0 < committed_survivors < len(survivors):
      # Split survivors: some published and some did not. Refuse to retry or
      # clear poison so a split fleet is never masked.
      raise error
    if self._poisoned is not None:
      logging.warning(
          "coordinator poison cleared after fleet recovery: %s", self._poisoned
      )
      self._poisoned = None
    if committed_survivors == 0:
      # Every `needs_restart` worker was evicted above and no surviving worker
      # published in this round, so the remaining fleet is clean even if no
      # retry runs after this.
      return None
    self._last_committed_version = error.result.policy_version
    logging.warning(
        "Weight sync version %d committed on all %d surviving destination(s)"
        " after evicting failed destination(s); fast-forwarding without"
        " re-running round.",
        error.result.policy_version,
        len(survivors),
    )
    return dataclasses.replace(
        error.result,
        state=RoundState.COMMITTED,
        workers=tuple(
            r
            for r in error.result.workers
            if (r.worker_id, r.handle) in survivors
        ),
        failures=(),
    )

  def _recover_failed_round(
      self,
      error: WeightSyncError,
      participants: Mapping[_Participant, datatypes.AdmissionStatus],
      statuses: tuple[datatypes.AdmissionStatus, ...],
      can_retry: bool,
  ) -> tuple[
      Optional[WeightSyncResult],
      dict[_Participant, datatypes.AdmissionStatus],
      tuple[datatypes.AdmissionStatus, ...],
  ]:
    """Recovers a failed round via eviction/fast-forward or pending exclusion."""
    on_destination_failed = self._fault_tolerance_config.on_destination_failed
    if (
        on_destination_failed is None
        or error.result.state is RoundState.UNKNOWN_TRANSFER_STATE
    ):
      raise error
    failed = [r for r in error.result.workers if r.error or r.needs_restart]
    next_statuses = statuses
    if failed:
      committed = self._evict_and_fast_forward(
          error, failed, participants, on_destination_failed
      )
      if committed is not None:
        return committed, {}, statuses
    else:
      pending = datatypes.AdmissionStatus.PENDING_WEIGHT_SYNC
      next_statuses = tuple(s for s in statuses if s is not pending)
      # Only exclude PENDING_WEIGHT_SYNC when the failure was unattributed and
      # cleanly ABORTED; an unattributed failure across an all-ACTIVE fleet is
      # raised rather than blind-retried because no broken peer can be removed.
      if (
          error.result.state is not RoundState.ABORTED
          or not next_statuses
          or pending not in participants.values()
      ):
        raise error
    if not can_retry:
      raise error
    # Keep only surviving participants from this round so a newcomer joining
    # mid-retry cannot enter the final attempt and abort the healthy survivors.
    next_participants = {
        (info.worker_id, handle): status
        for info, handle, status in self._registry.targets_with_status(
            self._destination_role, statuses=next_statuses
        )
        if (info.worker_id, handle) in participants
    }
    if not next_participants:
      raise error
    return None, next_participants, next_statuses

  async def _call_preparing(
      self,
      ctx: _RoundState,
      destinations: Sequence[_Participant],
      method_name: str,
      timeout: float,
  ) -> list[Any]:
    """Runs one pre-quiesce RPC across destinations, attributing errors."""
    results = await asyncio.gather(
        *[
            self._call_worker(wid, handle, method_name, timeout=timeout)
            for wid, handle in destinations
        ],
        return_exceptions=True,
    )
    first_err: Optional[BaseException] = None
    outputs: list[Any] = []
    for (wid, _), res in zip(destinations, results, strict=True):
      if isinstance(
          res, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)
      ):
        raise res
      if isinstance(res, BaseException):
        ctx.phase_errors[wid] = repr(res)
        first_err = first_err or res
      else:
        outputs.append(res)
    if first_err is not None:
      raise first_err
    return outputs

  async def _register_work_units(
      self,
      ctx: _RoundState,
      src_metadata: Sequence[weight_sync.WorkUnitMetadata],
      dst_by_wid: Mapping[str, Sequence[weight_sync.WorkUnitMetadata]],
      destinations: Sequence[_Participant],
      loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Concurrently registers source and destination units with the handler."""
    # Registrations are independent replacement writes into the handler's
    # owned controller, so they run concurrently. `return_exceptions=True` is
    # load-bearing rather than stylistic: an executor future cannot be
    # cancelled once it is running, so returning on the first exception
    # would leave the other registrations still writing into the
    # controller while this round unwinds and the next one starts. Every
    # future settles before any error is acted on. The shield exists for the
    # same reason cancellation-side: a cancel cannot stop the executor
    # threads, only orphan them -- and an orphaned registration landing
    # AFTER the next round (or a back-to-back retry attempt) re-registers the
    # same unit would overwrite fresh ports/layout with this round's stale
    # ones. On cancel, every registration is awaited to completion before the
    # cancellation propagates. Re-registering cached `src_metadata` on retries
    # also re-arms handlers like `FSHandler` that consume fresh-source
    # registration per transfer.
    registration_entries: list[
        tuple[Optional[str], weight_sync.WorkUnitMetadata]
    ] = [(None, m) for m in src_metadata]
    for wid, metas in dst_by_wid.items():
      for m in metas:
        registration_entries.append((wid, m))
    registration_gather = asyncio.gather(
        *[
            loop.run_in_executor(
                None, self._handler.register_work_unit, metadata
            )
            for _, metadata in registration_entries
        ],
        return_exceptions=True,
    )
    try:
      registrations = await asyncio.shield(registration_gather)
    except asyncio.CancelledError:
      await registration_gather
      raise
    registration_errors: list[BaseException] = []
    source_registration_failed = False
    for (owner_wid, metadata), result_or_error in zip(
        registration_entries, registrations, strict=True
    ):
      if isinstance(
          result_or_error,
          (asyncio.CancelledError, KeyboardInterrupt, SystemExit),
      ):
        raise result_or_error  # cancellation is never a phase failure
      if isinstance(result_or_error, BaseException):
        registration_errors.append(result_or_error)
        if owner_wid is not None:
          ctx.phase_errors.setdefault(owner_wid, repr(result_or_error))
        else:
          source_registration_failed = True
        # `WeightSyncError` carries these failures structurally, but an
        # uncaught exception renderer normally prints only its outer
        # message. Log the unit and original traceback here so a production
        # registration failure remains diagnosable.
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
    if registration_errors:
      ctx.failures.extend(f"registration: {e!r}" for e in registration_errors)
      raise ctx.preparing_error(
          destinations,
          "work-unit registration failed before any destination was"
          " quiesced; no rollback needed",
          record_workers=not source_registration_failed,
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
    for destination in destinations:
      wid, handle = destination
      if wid in ctx.worker_reports:
        continue
      if ctx.state is RoundState.ABORTED:
        ctx.worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase="aborted",
            error=ctx.phase_errors.get(wid, ""),
            needs_restart=False,
            handle=handle,
        )
        continue
      if not ctx.quiesce_attempted:
        # Before `pre_weight_sync`, no destination has opened `(req_id, uuid)`
        # in its round tracker, so polling `get_weight_sync_status` would
        # always return None after burning serial status RPCs.
        ctx.worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase="unknown",
            error=final_error,
            needs_restart=ctx.state is RoundState.UNKNOWN_TRANSFER_STATE,
            handle=handle,
        )
        continue
      phase = await self._worker_phase(destination, request)
      needs_restart = ctx.state is RoundState.UNKNOWN_TRANSFER_STATE or (
          phase not in ("aborted", "committed")
      )
      default_error = final_error if needs_restart else ""
      error = (
          ""
          if phase == "committed"
          else ctx.phase_errors.get(wid, default_error)
      )
      ctx.worker_reports[wid] = WorkerRoundReport(
          worker_id=wid,
          phase=phase or "unknown",
          error=error,
          needs_restart=needs_restart,
          handle=handle,
      )

  async def _probe_destinations_after_transfer_failure(
      self,
      ctx: _RoundState,
      destinations: Sequence[_Participant],
  ) -> None:
    """Probes destination liveness after an `auto_h2d=False` transfer failure.

    When `auto_h2d=False`, `transfer()` runs before `pre_weight_sync` so no
    rollback RPCs run on failure. A concurrent `get_weight_sync_status` probe
    attributes unreachable destinations so `sync()` can evict and retry on
    surviving workers (while skipping extra RPCs when no eviction callback is
    configured).

    Args:
      ctx: Mutable state of the failed round receiving attributed worker
        reports.
      destinations: Participating `(worker_id, handle)` pairs to probe.
    """
    if self._fault_tolerance_config.on_destination_failed is None:
      return
    results = await asyncio.gather(
        *[
            self._call_worker(
                wid,
                handle,
                "get_weight_sync_status",
                timeout=self._timeouts.status,
            )
            for wid, handle in destinations
        ],
        return_exceptions=True,
    )
    for (wid, handle), res in zip(destinations, results, strict=True):
      if isinstance(
          res, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)
      ):
        raise res
      if isinstance(res, BaseException):
        ctx.worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase="unknown",
            handle=handle,
            error=f"post-transfer liveness probe: {res!r}",
            needs_restart=False,
        )

  async def _abort_failed_round(
      self,
      ctx: _RoundState,
      destinations: Sequence[_Participant],
      request: datatypes.WeightSyncRequest,
      reason: str,
  ) -> None:
    """Rolls back (or probes if unquiesced), records, and poisons if needed."""
    if not ctx.quiesce_attempted:
      ctx.state = RoundState.ABORTED
      await self._probe_destinations_after_transfer_failure(ctx, destinations)
      return
    if (
        self._auto_h2d
        and self._handler.mode == weight_sync.WeightSyncMode.RAIDEN
        and ctx.state in (RoundState.TRANSFERRING, RoundState.H2D_IN_PROGRESS)
    ):
      # With auto_h2d=True, Raiden streams into live TPU weight buffers during
      # transfer() before destinations latch uncommitted HBM mutation in
      # weight_sync(). Refusing rollback across transfer and H2D prevents
      # unlatched destinations from resuming corrupted HBM.
      if ctx.state is RoundState.TRANSFERRING:
        ctx.state = RoundState.UNKNOWN_TRANSFER_STATE
        ctx.release_source = False
      else:
        ctx.state = RoundState.FAILED_NEEDS_RESTART
      self._poison_if_needed(ctx)
      await self._record_workers(ctx, destinations, request, reason)
      return
    ctx.state = await self._rollback(
        destinations,
        request,
        ctx.failures,
        worker_reports=ctx.worker_reports,
        phase_errors=ctx.phase_errors,
    )
    await self._record_workers(ctx, destinations, request, reason)
    if ctx.state is RoundState.FAILED_NEEDS_RESTART and all(
        ctx.worker_reports[wid].phase == "aborted"
        and not ctx.worker_reports[wid].needs_restart
        for wid, _ in destinations
    ):
      # Every destination whose abort reply was lost later confirmed "aborted"
      # during `_record_workers()`, so the rollback is provably complete.
      ctx.state = RoundState.ABORTED
    self._poison_if_needed(ctx)

  async def _run_pre_phase(
      self,
      ctx: _RoundState,
      destinations: Sequence[_Participant],
      prepared_request: datatypes.WeightSyncRequest,
  ) -> None:
    """Quiesces destinations before weight overwrite; rolls back on failure."""
    # --- downtime starts here ---
    ctx.quiesce_attempted = True
    with self._otel.track_phase("pre"):
      pre_failures = await self._phase_on_all(
          destinations,
          "pre_weight_sync",
          prepared_request,
          self._timeouts.pre,
          phase_errors=ctx.phase_errors,
      )
    if pre_failures:
      ctx.failures += pre_failures
      await self._abort_failed_round(
          ctx, destinations, prepared_request, "pre_weight_sync failed"
      )
      raise ctx.to_error("pre_weight_sync failed")
    ctx.state = RoundState.PREPARED

  async def _run_transfer_phase(
      self,
      ctx: _RoundState,
      destinations: Sequence[_Participant],
      prepared_request: datatypes.WeightSyncRequest,
      loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Runs the blocking handler transfer in an executor thread."""
    ctx.state = RoundState.TRANSFERRING
    ctx.transfer_in_flight = True
    transfer_done: dict[str, Any] = {}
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
      await self._abort_failed_round(
          ctx,
          destinations,
          prepared_request,
          "transfer raised",
      )
      raise ctx.to_error("transfer raised") from e

    if not ctx.transfer.success:
      ctx.failures.append(f"transfer: {ctx.transfer.message}")
      await self._abort_failed_round(
          ctx,
          destinations,
          prepared_request,
          "transfer failed",
      )
      raise ctx.to_error("transfer failed")

    # Protocol-only noop handlers move zero bytes even when metadata has shapes.
    if self._handler.mode != weight_sync.WeightSyncMode.NOOP:
      self._otel.record_bytes(ctx.payload_bytes)

  async def _run_round(
      self,
      policy_version: int,
      extra_config: dict[str, Any],
      *,
      sources: Sequence[_Participant],
      destinations: list[_Participant],
      min_retained_policy_version: int | None = None,
      source_prepared: asyncio.Event | None = None,
      staging: _SourceStaging,
      defer_release_on_failure: bool,
  ) -> WeightSyncResult:
    round_index = self._round_index
    self._round_index += 1
    uuid = self._next_uuid
    self._next_uuid += 1
    req_id = f"{self._req_id_prefix}-v{policy_version}-r{round_index}"

    ctx = _RoundState(
        policy_version=policy_version,
        round_index=round_index,
        req_id=req_id,
        uuid=uuid,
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
    cancelled = False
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
            "num_destinations": len(destinations),
        },
        done_attrs=round_done,
    )
    round_cm.__enter__()

    try:
      # Everything up to `pre` runs while the destinations are still serving:
      # bind (a no-op on an already-bound worker), metadata collection, and
      # registration cost no downtime. Failures here need no rollback either.
      # The source goes first so `source_prepared` fires as early as it can,
      # and is staged at most once across destination retries.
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
            return await self._call_worker(
                wid,
                handle,
                "prepare_weight_sync",
                request,
                timeout=self._timeouts.source_prepare,
            )

        if staging.is_staged:
          src_metadata = list(staging.src_metadata)
        else:
          # Metadata is collected exactly once and the same objects flow to
          # both registration and the request. Collecting twice would hand the
          # controller endpoints from a different rebind than the one staged.
          with self._otel.track_phase("source_prepare"):
            src_meta_lists = await asyncio.gather(
                *[_prepare_one_source(wid, handle) for wid, handle in sources]
            )
            src_metadata = [
                weight_sync.dict_to_metadata(m)
                for per_source in src_meta_lists
                for m in per_source
            ]
          if not src_metadata:
            ctx.failures.append(
                "metadata: 0 source unit(s) (destinations not queried)"
            )
            raise ctx.to_error("metadata collection returned an empty side")
          staging.record(
              src_metadata,
              dataclasses.replace(request, source_metadata=tuple(src_metadata)),
              req_id=req_id,
              round_index=round_index,
          )
          if source_prepared is not None:
            source_prepared.set()

        register_span.enter_context(self._otel.track_phase("register"))
        await self._call_preparing(
            ctx, destinations, "bind_weight_sync", self._timeouts.bind
        )
        dst_meta_lists = await self._call_preparing(
            ctx,
            destinations,
            "get_weight_sync_metadata",
            self._timeouts.metadata,
        )
      except (asyncio.CancelledError, WeightSyncError):
        raise
      except Exception as e:  # pylint: disable=broad-except
        logging.error("pre-quiesce setup failed: %s", e, exc_info=True)
        ctx.failures.append(f"pre-quiesce setup: {e!r}")
        raise ctx.preparing_error(
            destinations,
            "bind/metadata/source-prepare failed before any destination was"
            " quiesced; no rollback needed",
        ) from e

      dst_metadata, dst_by_wid = ctx.parse_destination_metadata(
          destinations, dst_meta_lists
      )
      if ctx.phase_errors:
        ctx.failures.append(
            f"metadata: {len(src_metadata)} source, {len(dst_metadata)}"
            " destination unit(s)"
        )
        ctx.failures.extend(
            f"{wid}: {err}" for wid, err in ctx.phase_errors.items()
        )
        raise ctx.preparing_error(
            destinations,
            "invalid or empty destination metadata",
        )
      ctx.source_units = tuple(m.unit for m in src_metadata)
      ctx.destination_units = tuple(m.unit for m in dst_metadata)
      # Diagnostics only (--v=1). Raiden partitions across units sharing a
      # job_name and broadcasts across distinct ones, so these identities decide
      # whether a replica gets a copy or a slice.
      if logging.vlog_is_on(1):
        for side, metas in (("src", src_metadata), ("dst", dst_metadata)):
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
        for m in dst_metadata:
          if src_shards and len(m.shards) != src_shards:
            logging.vlog(
                1,
                "destination %r has %d shard(s) against the source's %d;"
                " expected whenever the two sides differ in topology.",
                m.unit.job_name,
                len(m.shards),
                src_shards,
            )

      ctx.check_preflights(
          src_metadata,
          dst_metadata,
          dst_by_wid,
          destinations,
          auto_h2d=self._auto_h2d,
      )

      loop = asyncio.get_running_loop()
      await self._register_work_units(
          ctx, src_metadata, dst_by_wid, destinations, loop
      )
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

      if not self._auto_h2d:
        # Destinations confirmed auto_h2d=False above, so H2H transfer lands in
        # host staging DRAM while rollouts keep serving; downtime starts only
        # at pre_weight_sync right before H2D.
        await self._run_transfer_phase(
            ctx, destinations, prepared_request, loop
        )
        await self._run_pre_phase(ctx, destinations, prepared_request)
      else:
        await self._run_pre_phase(ctx, destinations, prepared_request)
        await self._run_transfer_phase(
            ctx, destinations, prepared_request, loop
        )

      ctx.state = RoundState.H2D_IN_PROGRESS
      with self._otel.track_phase("h2d"):
        h2d_failures = await self._phase_on_all(
            destinations,
            "weight_sync",
            prepared_request,
            self._timeouts.h2d,
            phase_errors=ctx.phase_errors,
        )
      if h2d_failures:
        # Staging-only H2D means the serving copy is untouched everywhere,
        # so rolling all destinations back is safe even though some finished.
        ctx.failures += h2d_failures
        await self._abort_failed_round(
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
      failed_posts = [(d, e) for d, e in post_results if e is not None]
      if failed_posts:
        ctx.state = await self._resolve_post_failures(
            destinations,
            failed_posts,
            prepared_request,
            ctx.failures,
            ctx.worker_reports,
            phase_errors=ctx.phase_errors,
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
      for wid, handle in destinations:
        if wid not in ctx.worker_reports:
          ctx.worker_reports[wid] = WorkerRoundReport(
              worker_id=wid, phase="committed", handle=handle
          )
      return ctx.to_result()

    except asyncio.CancelledError:
      cancelled = True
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
      if ctx.state in _POISONING_STATES:
        self._poison_if_needed(ctx)
        raise
      # Quiesced destinations must not be stranded unserving; the recovery is
      # shielded from the cancellation so it actually runs.
      if (
          ctx.quiesce_attempted
          and prepared_request is not None
          and ctx.state not in (RoundState.ABORTED, RoundState.COMMITTED)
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
            for destination in destinations:
              phase = await self._worker_phase(destination, prepared_request)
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
        elif (
            self._auto_h2d
            and self._handler.mode == weight_sync.WeightSyncMode.RAIDEN
            and ctx.state is RoundState.H2D_IN_PROGRESS
        ):
          ctx.failures.append(
              "cancelled after in-place Raiden transfer; destinations NOT"
              " aborted so overwritten HBM is not resumed"
          )
          ctx.state = RoundState.FAILED_NEEDS_RESTART
          self._poison_if_needed(ctx)
          logging.error(
              "round %d cancelled after in-place Raiden transfer:"
              " destinations NOT aborted; coordinator poisoned",
              round_index,
          )
        else:
          logging.warning(
              "round %d cancelled mid-flight; rolling destinations back",
              round_index,
          )
          abort_failures = await asyncio.shield(
              self._abort_all(destinations, prepared_request)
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
        defer_release = (
            defer_release_on_failure
            and not cancelled
            and ctx.state not in (
                RoundState.COMMITTED,
                RoundState.UNKNOWN_TRANSFER_STATE,
            )
            and staging.is_staged
        )
        if not ctx.release_source:
          staging.mark_skip_release()
          logging.error(
              "round %d: source staging deliberately NOT released; a timed-out"
              " transfer may still be reading it",
              round_index,
          )
        elif not defer_release:
          if staging.is_staged:
            await staging.release_once(
                self._release_sources,
                sources,
                policy_version=policy_version,
            )
          else:
            await self._release_sources(
                sources,
                prepared_request or request,
                req_id=req_id,
                policy_version=policy_version,
                round_index=round_index,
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

  async def _release_sources(
      self,
      sources: Sequence[_Participant],
      release_request: datatypes.WeightSyncRequest,
      *,
      req_id: str,
      policy_version: int,
      round_index: int,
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
    with self._otel.track_phase("release"):
      release_gather = asyncio.gather(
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
      try:
        release_errors = await asyncio.shield(release_gather)
      except asyncio.CancelledError:
        release_errors = await release_gather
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
      *,
      phase_errors: dict[str, str],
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
    for destination, error in failed_posts:
      phase = await self._worker_phase(destination, request)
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
      for destination, error in retry_results:
        if error is not None:
          wid, handle = destination
          # Classify by the worker's CURRENT report, not the pre-retry one:
          # the same late-completion and out-of-band-abort races apply here,
          # and so does the unknown rule -- a worker that was h2d_done before
          # the retry but cannot confirm it now might have published in
          # between. Only a POSITIVELY confirmed h2d_done is an abort
          # candidate; unknown is never aborted, here or anywhere.
          phase = await self._worker_phase(destination, request)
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
    if not unknown and committed_count == 0:
      # Nobody published and everyone is alive; a uniform rollback is safe
      # (already-aborted workers treat the extra abort as an idempotent
      # no-op). Pop interim reports into phase_errors so _record_workers()
      # records the post-rollback truth for every outcome (ABORTED,
      # COMMITTED, PARTIALLY_COMMITTED, or FAILED_NEEDS_RESTART).
      to_abort = list(still_failed) + list(rolled_back)
      for wid, _ in to_abort:
        prev = worker_reports.pop(wid, None)
        if prev is not None and prev.error:
          phase_errors[wid] = prev.error
      return await self._rollback(
          to_abort,
          request,
          failures,
          commit_possible=True,
          worker_reports=worker_reports,
          phase_errors=phase_errors,
      )

    for wid, handle in destinations:
      if wid not in worker_reports:
        worker_reports[wid] = WorkerRoundReport(
            worker_id=wid, phase="committed", handle=handle
        )
    if unknown:
      return RoundState.FAILED_NEEDS_RESTART
    return RoundState.PARTIALLY_COMMITTED

  async def _rollback(
      self,
      destinations: Sequence[_Participant],
      request: datatypes.WeightSyncRequest,
      failures: list[str],
      *,
      commit_possible: bool = False,
      worker_reports: dict[str, WorkerRoundReport],
      phase_errors: Mapping[str, str],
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
        (`test_stale_round_report_does_not_count` pins this). Cleanly aborted
        destinations are recorded directly in `worker_reports` so
        `_record_workers()` does not re-poll them when a sibling fails abort.
      True (post failures): a clean abort might be that no-op over a post
        that completed between classification and the abort. The reports
        are re-read and only their word counts: confirmed aborted
        everywhere -> ABORTED; any commit -> the publish stands
        (PARTIALLY_COMMITTED, or COMMITTED if every single one turns out
        published); anything unconfirmable -> FAILED_NEEDS_RESTART, because
        "aborted" and "possibly serving the new weights" must never be the
        same verdict.
    """
    abort_failures = await self._abort_all(
        destinations,
        request,
        clean_abort_reports=None if commit_possible else worker_reports,
        phase_errors=phase_errors,
    )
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
    published: list[str] = []
    unconfirmed: list[str] = []
    for (wid, handle), phase in zip(destinations, phases, strict=True):
      if phase == "committed":
        published.append(wid)
        worker_reports[wid] = WorkerRoundReport(
            worker_id=wid, phase="committed", handle=handle
        )
      elif phase == "aborted":
        worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase="aborted",
            error=phase_errors.get(wid, ""),
            handle=handle,
        )
      else:
        unconfirmed.append(wid)
        worker_reports[wid] = WorkerRoundReport(
            worker_id=wid,
            phase=phase or "unknown",
            error=phase_errors.get(wid, "post_weight_sync failed"),
            needs_restart=True,
            handle=handle,
        )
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
