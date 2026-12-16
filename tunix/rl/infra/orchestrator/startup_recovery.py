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

"""Orchestrator startup recovery scan, static-window filter, and rehydration."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Collection, Hashable, Mapping, Sequence
import dataclasses
from typing import Any, TypeVar

from absl import logging
import numpy as np
from tunix.rl.agentic.trajectory import rehydration
from tunix.rl.common import datatypes
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types

TERMINAL_COMPLETED_STATUSES = rehydration.TERMINAL_COMPLETED_STATUSES
has_fresh_env_handle = rehydration.has_fresh_env_handle


@dataclasses.dataclass(frozen=True, kw_only=True)
class StartupRecoveryPlan:
  """Typed startup recovery plan partitioned into priority, completed, and other.

  Attributes:
    active_meta: Active written trajectory metadata above the drained watermark,
      excluding committed and permanently dropped IDs.
    prompt_meta: Representative metadata keyed by `prompt_id` for O(1) lookup.
    complete_traj_ids: Candidate completed, in-window trajectory IDs eligible
      for Goal 1 batch rehydration (0-worker short-circuiting).
    timeout_traj_ids: Fresh timed-out trajectory IDs routed directly to invalid
      tombstones without re-rolling.
    prompt_texts: Resolved prompt payload keyed by `prompt_id` for prompts that
      require RolloutWorker dispatch when no dataset item is available.
    priority_prompt_ids: Active prompt IDs with at least one fresh-`env_handle`
      incomplete trajectory (dispatched before completed/other/new prompts).
    completed_prompt_ids: Active prompt IDs whose non-dropped generations are
      all candidates in `complete_traj_ids`.
    other_incomplete_prompt_ids: Remaining active prompt IDs needing dispatch.
  """

  active_meta: dict[str, trajectory_types.TunixTrajectoryMetadata] = (
      dataclasses.field(default_factory=dict)
  )
  prompt_meta: dict[str, trajectory_types.TunixTrajectoryMetadata] = (
      dataclasses.field(default_factory=dict)
  )
  complete_traj_ids: tuple[str, ...] = ()
  timeout_traj_ids: tuple[str, ...] = ()
  prompt_texts: dict[str, object] = dataclasses.field(default_factory=dict)
  priority_prompt_ids: tuple[str, ...] = ()
  completed_prompt_ids: tuple[str, ...] = ()
  other_incomplete_prompt_ids: tuple[str, ...] = ()

  @property
  def has_work(self) -> bool:
    """Whether any active prompts require recovery short-circuit or dispatch."""
    return bool(
        self.priority_prompt_ids
        or self.completed_prompt_ids
        or self.other_incomplete_prompt_ids
    )


def validate_max_total_attempts(max_total_attempts: int | None) -> int | None:
  """Validates optional `max_total_attempts` cap as a positive non-bool int."""
  if max_total_attempts is None:
    return None
  if isinstance(max_total_attempts, bool) or not isinstance(
      max_total_attempts, int
  ):
    raise TypeError(
        "max_total_attempts must be a positive int or None, got"
        f" {type(max_total_attempts).__name__}."
    )
  if max_total_attempts < 1:
    raise ValueError(
        f"max_total_attempts must be >= 1, got {max_total_attempts}."
    )
  return max_total_attempts


def _is_within_policy_window(
    meta: trajectory_types.TunixTrajectoryMetadata | None,
    min_policy_version: int | None,
    max_policy_version: int | None,
) -> bool:
  """Returns True when `meta`'s step policy versions fit `[min, max]`."""
  if min_policy_version is None and max_policy_version is None:
    return True
  if meta is None:
    return False
  step_min = meta.step_min_policy_version
  step_max = meta.step_max_policy_version
  if step_min is None or step_max is None:
    return False
  if min_policy_version is not None and step_min < min_policy_version:
    return False
  if max_policy_version is not None and step_max > max_policy_version:
    return False
  return True


def filter_traj_ids(
    active_meta: Mapping[str, trajectory_types.TunixTrajectoryMetadata],
    *,
    cur_policy_version: int,
    min_policy_version: int,
) -> tuple[list[str], list[str]]:
  """Partitions active trajectory metadata into `(complete, incomplete)` IDs.

  A trajectory qualifies for `complete_traj_ids` only when its status is a
  valid terminal completion (`TERMINAL_COMPLETED_STATUSES`) and its stored
  policy-version span lies inside the static window
  `[min_policy_version, cur_policy_version]`. Rollback trajectories with
  `step_max_policy_version > cur_policy_version` (even if previously completed)
  and stale trajectories with `step_min_policy_version < min_policy_version`
  are routed to `incomplete_traj_ids`.

  Args:
    active_meta: Mapping of `traj_id` to highest-valid-attempt metadata.
    cur_policy_version: Current restored trainer policy version (upper bound).
    min_policy_version: Staleness floor `cur_policy_version - max_staleness`.

  Returns:
    Tuple `(complete_traj_ids, incomplete_traj_ids)` preserving input order.
  """
  complete_ids: list[str] = []
  incomplete_ids: list[str] = []
  for traj_id, meta in active_meta.items():
    if meta.status in TERMINAL_COMPLETED_STATUSES and _is_within_policy_window(
        meta, min_policy_version, cur_policy_version
    ):
      complete_ids.append(traj_id)
    else:
      incomplete_ids.append(traj_id)
  return complete_ids, incomplete_ids


def _rehydrate_one(
    stored: trajectory_lib.Trajectory[Any] | None,
    *,
    overlong_filter: bool,
    require_logprobs: bool,
    require_routed_experts: bool,
    require_topk: bool,
) -> datatypes.TrajectoryItem | None:
  """Rehydrates one stored trajectory into a `TrajectoryItem`, or None."""
  if stored is None or not isinstance(
      stored, trajectory_types.TunixTrajectoryMetadata
  ):
    return None
  if not stored.prompt_id:
    return None
  try:
    if not rehydration.has_required_training_arrays(
        stored.steps,
        require_logprobs=require_logprobs,
        require_routed_experts=require_routed_experts,
        require_topk=require_topk,
        require_policy_version=True,
    ):
      return None
    token_dict = rehydration.rehydrate_token_dict(
        stored, overlong_filter=overlong_filter
    )
  except (ValueError, TypeError) as exc:
    logging.warning(
        "Demoting stored trajectory %r from Goal 1 rehydration: %s",
        stored.trajectory_id,
        exc,
    )
    return None
  if not token_dict.get("policy_versions"):
    return None
  if not token_dict["env_time"]:
    token_dict["env_time"] = None
  if not token_dict["reward_time"]:
    token_dict["reward_time"] = None
  item_meta = dict(stored.extra) if stored.extra else {}
  item_meta["group_index"] = stored.group_index
  item_meta["rehydrated_from_store"] = True
  start_step = (
      stored.step_min_policy_version
      if stored.step_min_policy_version is not None
      else 0
  )
  return datatypes.TrajectoryItem(
      prompt_id=stored.prompt_id,
      group_index=stored.group_index,
      start_step=start_step,
      traj=token_dict,
      metadata=item_meta,
  )


def _load_completed_trajectories(
    trajectory_store: store_lib.TrajectoryStore[Any],
    complete_traj_ids: Sequence[str],
) -> dict[str, trajectory_lib.Trajectory[Any]]:
  """Loads completed trajectories strictly, isolating corrupt records per ID."""
  try:
    return trajectory_store.get_trajectories(
        list(complete_traj_ids), ignore_missing=True, strict=True
    )
  except Exception as exc:  # pylint: disable=broad-exception-caught
    logging.warning(
        "Strict batch trajectory read failed (%s); falling back to per-ID"
        " reads for %d trajectory(ies).",
        exc,
        len(complete_traj_ids),
    )
  loaded: dict[str, trajectory_lib.Trajectory[Any]] = {}
  for traj_id in complete_traj_ids:
    try:
      single = trajectory_store.get_trajectories(
          [traj_id], ignore_missing=True, strict=True
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Demoting unreadable trajectory %r from Goal 1 rehydration: %s",
          traj_id,
          exc,
      )
      continue
    if traj_id in single:
      loaded[traj_id] = single[traj_id]
  return loaded


def rehydrate_completed_items(
    trajectory_store: store_lib.TrajectoryStore[Any],
    complete_traj_ids: Sequence[str],
    *,
    overlong_filter: bool = False,
    require_logprobs: bool = True,
    require_routed_experts: bool = False,
    require_topk: bool = False,
) -> tuple[dict[str, datatypes.TrajectoryItem], list[str]]:
  """Batch-rehydrates completed trajectories into `TrajectoryItem`s.

  Any trajectory that is missing, unreadable, or lacks required training arrays
  is returned in `demoted_incomplete` so it falls back to RolloutWorker
  dispatch cleanly.

  Args:
    trajectory_store: Store backend holding persisted trajectories.
    complete_traj_ids: Candidate completed trajectory IDs to rehydrate.
    overlong_filter: Whether to mask out overlong trajectories.
    require_logprobs: Whether `old_logprobs` is required for training.
    require_routed_experts: Whether `routed_experts` is required for training.
    require_topk: Whether top-k logprobs/token IDs are required for training.

  Returns:
    Tuple `(rehydrated_by_traj_id, demoted_incomplete_ids)`.
  """
  if not complete_traj_ids:
    return {}, []
  # Top-k logprobs are not persisted in TrajectoryStore; demote without I/O.
  if require_topk:
    return {}, list(complete_traj_ids)
  loaded = _load_completed_trajectories(trajectory_store, complete_traj_ids)
  rehydrated: dict[str, datatypes.TrajectoryItem] = {}
  demoted: list[str] = []
  for traj_id in complete_traj_ids:
    item = _rehydrate_one(
        loaded.get(traj_id),
        overlong_filter=overlong_filter,
        require_logprobs=require_logprobs,
        require_routed_experts=require_routed_experts,
        require_topk=require_topk,
    )
    if item is None:
      demoted.append(traj_id)
    else:
      rehydrated[traj_id] = item
  return rehydrated, demoted


async def rehydrate_completed_items_async(
    trajectory_store: store_lib.TrajectoryStore[Any] | None,
    complete_traj_ids: Sequence[str],
    *,
    require_logprobs: bool = False,
    require_routed_experts: bool = False,
    require_topk: bool = False,
) -> dict[str, datatypes.TrajectoryItem]:
  """Non-blocking Goal 1 batch rehydration with error fallback to dispatch."""
  if not complete_traj_ids or trajectory_store is None:
    return {}
  try:
    rehydrated, demoted = await asyncio.to_thread(
        rehydrate_completed_items,
        trajectory_store,
        complete_traj_ids,
        require_logprobs=require_logprobs,
        require_routed_experts=require_routed_experts,
        require_topk=require_topk,
    )
    if demoted:
      logging.warning(
          "Startup Goal 1 rehydration demoted %d trajectory(ies) to"
          " RolloutWorker dispatch.",
          len(demoted),
      )
    return rehydrated
  except Exception as exc:  # pylint: disable=broad-exception-caught
    logging.warning(
        "Startup Goal 1 batch rehydration failed (%s); falling back to"
        " RolloutWorker dispatch for %d trajectory(ies).",
        exc,
        len(complete_traj_ids),
    )
    return {}


def attempt_suffix(orch_epoch: int, rollout_attempt: int) -> str:
  """Returns the attempt suffix appended to fenced rollout request IDs."""
  if orch_epoch > 0:
    return f"_o{orch_epoch}_a{rollout_attempt}"
  return f"_a{rollout_attempt}" if rollout_attempt > 0 else ""


def format_attempt_request_id(
    base_request_id: str,
    old_orch_epoch: int,
    old_rollout_attempt: int,
    new_orch_epoch: int,
    new_rollout_attempt: int,
) -> str:
  """Builds a unique request_id per `(traj_id, orch_epoch, rollout_attempt)`."""
  old_suffix = attempt_suffix(old_orch_epoch, old_rollout_attempt)
  if old_suffix and base_request_id.endswith(old_suffix):
    base_request_id = base_request_id[: -len(old_suffix)]
  new_suffix = attempt_suffix(new_orch_epoch, new_rollout_attempt)
  return f"{base_request_id}{new_suffix}"


def make_failed_tombstone(
    prompt_id: str,
    group_index: int,
    metadata: Mapping[str, Any] | None = None,
    *,
    error_message: str | None = None,
    status: datatypes.TrajectoryStatus = datatypes.TrajectoryStatus.FAILED,
) -> datatypes.TrajectoryItem:
  """Builds an `is_valid=False` zero-turn tombstone so groups commit cleanly."""
  item_meta: dict[str, Any] = dict(metadata) if metadata else {}
  item_meta["prompt_id"] = prompt_id
  item_meta["group_index"] = group_index
  item_meta["failed_tombstone"] = True
  if error_message is not None:
    item_meta["error"] = error_message
  return datatypes.TrajectoryItem(
      prompt_id=prompt_id,
      group_index=group_index,
      traj={
          "conversation_text": [],
          "prompt_tokens": np.zeros(1, dtype=np.int32),
          "conversation_tokens": np.zeros(1, dtype=np.int32),
          "conversation_masks": np.zeros(1, dtype=np.float32),
          "old_logprobs": np.zeros(1, dtype=np.float32),
          "status": status,
          "trajectory_reward": 0.0,
      },
      metadata=item_meta,
      is_valid=False,
  )


def prompt_idx_from_meta(
    meta: trajectory_types.TunixTrajectoryMetadata,
) -> int | None:
  """Returns the non-negative `prompt_idx` stamped in `meta.extra`, if any."""
  if not meta.extra or "prompt_idx" not in meta.extra:
    return None
  raw = meta.extra["prompt_idx"]
  if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
    return raw
  return None


def sort_prompt_arrival_recovery_ids(
    plan: StartupRecoveryPlan,
    prompt_indices: Mapping[str, int | None],
    full_batch_size: int,
) -> list[str]:
  """Orders recovered prompts by `(batch_idx, priority_rank, intra_batch_idx)`."""
  priority_set = set(plan.priority_prompt_ids)
  completed_set = set(plan.completed_prompt_ids)
  keyed: list[tuple[tuple[int, int, int], str]] = []
  for pid in (
      *plan.priority_prompt_ids,
      *plan.completed_prompt_ids,
      *plan.other_incomplete_prompt_ids,
  ):
    idx = prompt_indices.get(pid)
    if idx is None:
      idx = prompt_idx_from_meta(plan.prompt_meta[pid])
    b_idx = (idx // full_batch_size) if idx is not None else 10**9
    prio = 0 if pid in priority_set else (1 if pid in completed_set else 2)
    intra = (idx % full_batch_size) if idx is not None else 10**9
    keyed.append(((b_idx, prio, intra), pid))
  keyed.sort(key=lambda pair: pair[0])
  return [pid for _, pid in keyed]


_ItemT = TypeVar("_ItemT")


def _merge_dataset_item_fields(
    tagged_dataset_item: object,
    req_meta: dict[str, Any],
    default_max_response_length: int | None,
) -> tuple[object, int | None, int | None]:
  """Extracts prompt, `max_turns`, `max_response_length`, and metadata fields."""
  is_mapping = isinstance(tagged_dataset_item, Mapping)
  extra_meta = (
      tagged_dataset_item.get("metadata")
      if is_mapping
      else getattr(tagged_dataset_item, "metadata", None)
  )
  if isinstance(extra_meta, Mapping):
    req_meta.update(extra_meta)
  raw_prompt = (
      tagged_dataset_item.get("prompt", tagged_dataset_item)
      if is_mapping
      else getattr(tagged_dataset_item, "prompt", tagged_dataset_item)
  )
  raw_turns = (
      tagged_dataset_item.get("max_turns")
      if is_mapping
      else getattr(tagged_dataset_item, "max_turns", None)
  )
  max_turns = (
      raw_turns
      if isinstance(raw_turns, int) and not isinstance(raw_turns, bool)
      else None
  )
  raw_resp = (
      tagged_dataset_item.get("max_response_length")
      if is_mapping
      else getattr(tagged_dataset_item, "max_response_length", None)
  )
  max_resp = (
      raw_resp
      if isinstance(raw_resp, int) and not isinstance(raw_resp, bool)
      else default_max_response_length
  )
  task_name = (
      tagged_dataset_item.get("task_name")
      if is_mapping
      else getattr(tagged_dataset_item, "task_name", None)
  )
  if isinstance(task_name, str) and task_name:
    req_meta["task_name"] = task_name
  return raw_prompt, max_turns, max_resp


def build_recovery_request(
    *,
    prompt_id: str,
    group_index: int,
    num_generations: int,
    policy_version: int,
    prompt_text: object,
    base_meta: Mapping[str, object],
    tagged_dataset_item: object,
    default_max_response_length: int | None,
    stage_routed_experts: bool,
    resume: bool,
) -> datatypes.RolloutRequest:
  """Builds a typed `RolloutRequest` for a startup-recovered trajectory."""
  req_meta: dict[str, Any] = dict(base_meta)
  raw_prompt = prompt_text
  max_turns: int | None = None
  max_resp = default_max_response_length
  if tagged_dataset_item is not None:
    raw_prompt, max_turns, max_resp = _merge_dataset_item_fields(
        tagged_dataset_item, req_meta, default_max_response_length
    )
  req_meta["group_index"] = group_index
  req_meta["num_generations"] = num_generations
  if isinstance(req_meta.get("env_config"), Mapping):
    env_config = dict(req_meta["env_config"])
    env_config["group_index"] = group_index
    env_config["num_generations"] = num_generations
    env_config["policy_version"] = policy_version
    req_meta["env_config"] = env_config
  return datatypes.RolloutRequest(
      request_id=f"req_{prompt_id}_g{group_index}_v{policy_version}_rec",
      prompt=raw_prompt,
      prompt_id=prompt_id,
      group_index=group_index,
      target_policy_version=policy_version,
      resume=resume,
      max_turns=max_turns,
      max_response_length=max_resp,
      stage_routed_experts=stage_routed_experts,
      metadata=req_meta,
  )


async def prefetch_recovery_dataset_items(
    plan: StartupRecoveryPlan,
    dataset_iter: AsyncIterator[tuple[int, object]],
    *,
    normalize_fn: Callable[[int, object], tuple[Hashable, _ItemT]],
    max_scan: int,
    skip_count: int = 0,
) -> tuple[dict[str, tuple[int, _ItemT]], list[tuple[int, Hashable, _ItemT]]]:
  """Prefetches active-window dataset items so recovered requests keep config."""
  dataset_by_pid: dict[str, tuple[int, _ItemT]] = {}
  buffered: list[tuple[int, Hashable, _ItemT]] = []
  if not plan.has_work:
    return dataset_by_pid, buffered
  max_rec_idx = max(
      (
          idx
          for meta in plan.prompt_meta.values()
          if (idx := prompt_idx_from_meta(meta)) is not None
      ),
      default=-1,
  )
  desired_scan = max(max_scan, max_rec_idx - skip_count + 1)
  scan_cap = max(max_scan * 2, max_scan)
  if desired_scan > scan_cap:
    logging.warning(
        "Capping startup recovery dataset prefetch from %d to %d"
        " (max_rec_idx=%d, skip_count=%d); remaining prompts will recover"
        " lazily in the main dispatch loop.",
        desired_scan,
        scan_cap,
        max_rec_idx,
        skip_count,
    )
  effective_max_scan = min(desired_scan, scan_cap)
  needed_pids = set(plan.prompt_meta)
  scanned = 0
  while needed_pids and scanned < effective_max_scan:
    try:
      prompt_idx, raw_item = await anext(dataset_iter)
    except StopAsyncIteration:
      break
    scanned += 1
    prompt_id, normalized_item = normalize_fn(prompt_idx, raw_item)
    pid_str = str(prompt_id)
    if pid_str in needed_pids:
      dataset_by_pid[pid_str] = (prompt_idx, normalized_item)
      needed_pids.discard(pid_str)
    else:
      buffered.append((prompt_idx, prompt_id, normalized_item))
  return dataset_by_pid, buffered


async def iter_after_prefetch(
    buffered_items: Sequence[tuple[int, Hashable, _ItemT]],
    dataset_iter: AsyncIterator[tuple[int, object]],
    *,
    normalize_fn: Callable[[int, object], tuple[Hashable, _ItemT]],
    skip_buffered_indices: Collection[int] = (),
) -> AsyncIterator[tuple[int, Hashable, _ItemT]]:
  """Yields unconsumed buffered pre-fetched items first, then remaining items."""
  for idx, entry in enumerate(buffered_items):
    if idx not in skip_buffered_indices:
      yield entry
  async for prompt_idx, prompt_item in dataset_iter:
    prompt_id, normalized_item = normalize_fn(prompt_idx, prompt_item)
    yield prompt_idx, prompt_id, normalized_item


async def ensure_prompt_texts_async(
    trajectory_store: store_lib.TrajectoryStore[Any] | None,
    prompt_ids: Sequence[str],
    plan: StartupRecoveryPlan,
    dataset_by_pid: Mapping[str, object],
    prompt_texts: dict[str, object],
) -> None:
  """Resolves missing fallback prompt texts off-loop from stored step 0."""
  if trajectory_store is None:
    return
  missing = {
      pid: plan.prompt_meta[pid]
      for pid in prompt_ids
      if pid not in dataset_by_pid
      and pid not in prompt_texts
      and pid in plan.prompt_meta
  }
  if missing:
    resolved = await asyncio.to_thread(
        resolve_prompt_texts, trajectory_store, missing
    )
    prompt_texts.update(resolved)


def partition_prompt_generations(
    *,
    prompt_id: str,
    num_generations: int,
    policy_version: int,
    plan: StartupRecoveryPlan,
    base_meta: dict[str, object],
    tagged_dataset_item: object,
    prompt_idx: int | None,
    prompt_text: object,
    rehydrated: Mapping[str, datatypes.TrajectoryItem],
    dropped_tids: Collection[str],
    deferred_set: Collection[str],
    default_max_response_length: int | None,
    stage_routed_experts: bool,
    min_policy_version: int | None = None,
    max_policy_version: int | None = None,
) -> tuple[
    list[datatypes.TrajectoryItem],
    list[tuple[str, int, str, dict[str, object], int | None]],
    list[datatypes.RolloutRequest],
]:
  """Partitions a recovered prompt's generations into enqueue, defer, and dispatch."""
  to_enqueue: list[datatypes.TrajectoryItem] = []
  to_defer: list[tuple[str, int, str, dict[str, object], int | None]] = []
  to_dispatch: list[datatypes.RolloutRequest] = []
  timeout_tids = frozenset(plan.timeout_traj_ids)
  for g in range(num_generations):
    tid = datatypes.format_traj_id(prompt_id, g)
    is_fresh = _is_within_policy_window(
        plan.active_meta.get(tid), min_policy_version, max_policy_version
    )
    if tid in rehydrated and is_fresh:
      to_enqueue.append(rehydrated[tid])
    elif tid in deferred_set and is_fresh:
      to_defer.append((prompt_id, g, tid, base_meta, prompt_idx))
    elif tid in timeout_tids and (tid in dropped_tids or is_fresh):
      to_enqueue.append(
          make_failed_tombstone(
              prompt_id,
              g,
              base_meta,
              error_message="Trajectory timed out before restart",
              status=datatypes.TrajectoryStatus.TIMEOUT,
          )
      )
    elif tid in dropped_tids:
      to_enqueue.append(make_failed_tombstone(prompt_id, g, base_meta))
    else:
      to_dispatch.append(
          build_recovery_request(
              prompt_id=prompt_id,
              group_index=g,
              num_generations=num_generations,
              policy_version=policy_version,
              prompt_text=prompt_text,
              base_meta=base_meta,
              tagged_dataset_item=tagged_dataset_item,
              default_max_response_length=default_max_response_length,
              stage_routed_experts=stage_routed_experts,
              resume=tid in plan.active_meta,
          )
      )
  return to_enqueue, to_defer, to_dispatch


def _build_prompt_arrival_schedule(
    plan: StartupRecoveryPlan,
    full_batch_size: int,
    dataset_by_pid: Mapping[str, tuple[int, Any]],
    buffered_items: Sequence[tuple[int, Hashable, Any]],
) -> list[tuple[str, Any]]:
  """Orders recovered and buffered prompts into `(kind, payload)` steps."""
  priority_set = set(plan.priority_prompt_ids)
  ordered_pids = sort_prompt_arrival_recovery_ids(
      plan,
      {pid: entry[0] for pid, entry in dataset_by_pid.items()},
      full_batch_size,
  )
  items: list[tuple[tuple[int, int, int], str, Any]] = []
  for pid in ordered_pids:
    if pid not in dataset_by_pid:
      # Leave prompts outside the prefetched range (unindexed or past the scan
      # cap) to the main dispatch loop so they keep dataset config/coordinates
      # and never fill the window ahead of an unscanned earlier batch.
      continue
    idx = dataset_by_pid[pid][0]
    b_idx = idx // full_batch_size
    rank = 0 if pid in priority_set else 2
    intra = idx % full_batch_size
    items.append(((b_idx, rank, intra), "rec", pid))
  for buf_pos, (p_idx, p_id, norm_item) in enumerate(buffered_items):
    items.append((
        (p_idx // full_batch_size, 1, p_idx % full_batch_size),
        "buf",
        (buf_pos, p_idx, p_id, norm_item),
    ))
  items.sort(key=lambda entry: entry[0])
  return [(kind, payload) for _, kind, payload in items]


async def _run_prompt_arrival_recovery(
    *,
    plan: StartupRecoveryPlan,
    full_batch_size: int,
    dataset_by_pid: Mapping[str, tuple[int, Any]],
    buffered_items: Sequence[tuple[int, Hashable, Any]],
    prompt_texts: dict[str, object],
    can_admit_fn: Callable[[], bool],
    flush_deferred_fn: Callable[
        [
            list[tuple[str, int, str, dict[str, object], int | None]],
            dict[str, object],
        ],
        Any,
    ],
    dispatch_prompt_fn: Callable[..., Any],
    dispatch_buffered_fn: Callable[[int, Hashable, Any], Any] | None,
) -> tuple[set[str], set[int]]:
  """Dispatches recovered and buffered prompts in batch order without deadlock."""
  handled: set[str] = set()
  consumed_buffered: set[int] = set()
  complete_set = set(plan.complete_traj_ids)
  deferred: list[tuple[str, int, str, dict[str, object], int | None]] = []
  rehydrated: dict[str, datatypes.TrajectoryItem] | None = None

  schedule = _build_prompt_arrival_schedule(
      plan,
      full_batch_size,
      dataset_by_pid,
      buffered_items if dispatch_buffered_fn is not None else (),
  )
  rehydrated_arg: dict[str, datatypes.TrajectoryItem] = {}
  defer_arg: set[str] | None = complete_set
  deferred_arg: (
      list[tuple[str, int, str, dict[str, object], int | None]] | None
  ) = deferred
  for kind, payload in schedule:
    if rehydrated is None and deferred and not can_admit_fn():
      rehydrated = await flush_deferred_fn(deferred, prompt_texts)
      rehydrated_arg, defer_arg, deferred_arg = rehydrated, None, None
    if kind == "buf":
      assert dispatch_buffered_fn is not None
      buf_pos, p_idx, p_id, norm_item = payload
      await dispatch_buffered_fn(p_idx, p_id, norm_item)
      consumed_buffered.add(buf_pos)
      continue
    if await dispatch_prompt_fn(
        payload,
        plan,
        rehydrated=rehydrated_arg,
        dataset_by_pid=dataset_by_pid,
        prompt_texts=prompt_texts,
        defer_complete=defer_arg,
        deferred_siblings=deferred_arg,
    ):
      handled.add(payload)
  if rehydrated is None and deferred:
    await flush_deferred_fn(deferred, prompt_texts)
  return handled, consumed_buffered


async def _dispatch_prompt_list(
    prompt_ids: Sequence[str],
    plan: StartupRecoveryPlan,
    *,
    rehydrated: Mapping[str, datatypes.TrajectoryItem],
    dataset_by_pid: Mapping[str, tuple[int, Any]],
    prompt_texts: dict[str, object],
    dispatch_prompt_fn: Callable[..., Any],
) -> set[str]:
  """Dispatches each recovered prompt ID and returns those handled."""
  handled: set[str] = set()
  for pid in prompt_ids:
    if pid not in dataset_by_pid:
      continue
    if await dispatch_prompt_fn(
        pid,
        plan,
        rehydrated=rehydrated,
        dataset_by_pid=dataset_by_pid,
        prompt_texts=prompt_texts,
    ):
      handled.add(pid)
  return handled


async def run_startup_recovery_phases(
    *,
    plan: StartupRecoveryPlan,
    prompt_arrival: bool,
    full_batch_size: int,
    dataset_by_pid: Mapping[str, tuple[int, Any]],
    can_admit_fn: Callable[[], bool],
    flush_deferred_fn: Callable[
        [
            list[tuple[str, int, str, dict[str, object], int | None]],
            dict[str, object],
        ],
        Any,
    ],
    dispatch_prompt_fn: Callable[..., Any],
    buffered_items: Sequence[tuple[int, Hashable, Any]] = (),
    dispatch_buffered_fn: Callable[[int, Hashable, Any], Any] | None = None,
) -> tuple[set[str], set[int]]:
  """Runs startup recovery phases with Goal 2 priority and deadlock-safe flushing."""
  if not plan.has_work:
    return set(), set()
  prompt_texts = dict(plan.prompt_texts)
  if prompt_arrival:
    return await _run_prompt_arrival_recovery(
        plan=plan,
        full_batch_size=full_batch_size,
        dataset_by_pid=dataset_by_pid,
        buffered_items=buffered_items,
        prompt_texts=prompt_texts,
        can_admit_fn=can_admit_fn,
        flush_deferred_fn=flush_deferred_fn,
        dispatch_prompt_fn=dispatch_prompt_fn,
        dispatch_buffered_fn=dispatch_buffered_fn,
    )

  handled: set[str] = set()
  complete_set = set(plan.complete_traj_ids)
  deferred: list[tuple[str, int, str, dict[str, object], int | None]] = []
  rehydrated: dict[str, datatypes.TrajectoryItem] | None = None
  rehydrated_arg: dict[str, datatypes.TrajectoryItem] = {}
  defer_arg: set[str] | None = complete_set
  deferred_arg: (
      list[tuple[str, int, str, dict[str, object], int | None]] | None
  ) = deferred
  for pid in filter(dataset_by_pid.__contains__, plan.priority_prompt_ids):
    if rehydrated is None and deferred and not can_admit_fn():
      rehydrated = await flush_deferred_fn(deferred, prompt_texts)
      rehydrated_arg, defer_arg, deferred_arg = rehydrated, None, None
    if await dispatch_prompt_fn(
        pid,
        plan,
        rehydrated=rehydrated_arg,
        dataset_by_pid=dataset_by_pid,
        prompt_texts=prompt_texts,
        defer_complete=defer_arg,
        deferred_siblings=deferred_arg,
    ):
      handled.add(pid)
  if rehydrated is None:
    rehydrated = await flush_deferred_fn(deferred, prompt_texts)
  handled.update(
      await _dispatch_prompt_list(
          (*plan.completed_prompt_ids, *plan.other_incomplete_prompt_ids),
          plan,
          rehydrated=rehydrated,
          dataset_by_pid=dataset_by_pid,
          prompt_texts=prompt_texts,
          dispatch_prompt_fn=dispatch_prompt_fn,
      )
  )
  return handled, set()


def resolve_prompt_texts(
    trajectory_store: store_lib.TrajectoryStore[Any],
    prompt_metas: Mapping[str, trajectory_types.TunixTrajectoryMetadata],
) -> dict[str, object]:
  """Resolves prompt payloads from `meta.extra['prompt']` or stored step 0."""
  resolved: dict[str, object] = {}
  missing_tid_to_pid: dict[str, str] = {}
  for pid, meta in prompt_metas.items():
    if meta.extra and "prompt" in meta.extra:
      resolved[pid] = meta.extra["prompt"]
    elif meta.trajectory_id is not None:
      missing_tid_to_pid[meta.trajectory_id] = pid
  if missing_tid_to_pid:
    loaded = trajectory_store.get_trajectories(
        list(missing_tid_to_pid), ignore_missing=True, strict=False
    )
    for tid, pid in missing_tid_to_pid.items():
      stored = loaded.get(tid)
      if stored is not None and stored.steps:
        resolved[pid] = stored.steps[0].message
  return resolved


def _is_rung_a_eligible(
    meta: trajectory_types.TunixTrajectoryMetadata,
    *,
    cur_policy_version: int,
    now_s: float | None,
) -> bool:
  max_pv = meta.step_max_policy_version
  return has_fresh_env_handle(meta, now_s=now_s) and (
      max_pv is None or max_pv <= cur_policy_version
  )


def _filter_above_watermark(
    raw_active: Mapping[str, object],
    resume_skip_count: int,
    dropped_set: Collection[str] = (),
) -> tuple[
    dict[str, trajectory_types.TunixTrajectoryMetadata],
    dict[str, trajectory_types.TunixTrajectoryMetadata],
]:
  """Splits above-watermark metadata into `(active_meta, dropped_timeout_meta)`."""
  active_meta: dict[str, trajectory_types.TunixTrajectoryMetadata] = {}
  dropped_timeout_meta: dict[str, trajectory_types.TunixTrajectoryMetadata] = {}
  for tid, meta in raw_active.items():
    if not isinstance(meta, trajectory_types.TunixTrajectoryMetadata):
      continue
    p_idx = prompt_idx_from_meta(meta)
    if (p_idx is not None and p_idx < resume_skip_count) or not meta.prompt_id:
      continue
    if tid in dropped_set:
      if meta.status == datatypes.TrajectoryStatus.TIMEOUT.name:
        dropped_timeout_meta[tid] = meta
    else:
      active_meta[tid] = meta
  return active_meta, dropped_timeout_meta


def _partition_prompts(
    prompt_order: Mapping[str, trajectory_types.TunixTrajectoryMetadata],
    *,
    num_generations: int,
    priority_tids: frozenset[str],
    rehydrated: Collection[str],
    dropped_tids: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
  """Partitions recovered prompt IDs into `(priority, completed, other)`."""
  priority_pids: list[str] = []
  completed_pids: list[str] = []
  other_pids: list[str] = []
  for pid in prompt_order:
    group_tids = [
        datatypes.format_traj_id(pid, g) for g in range(num_generations)
    ]
    if any(tid in priority_tids for tid in group_tids):
      priority_pids.append(pid)
    elif any(tid in rehydrated for tid in group_tids) and all(
        tid in rehydrated or tid in dropped_tids for tid in group_tids
    ):
      completed_pids.append(pid)
    else:
      other_pids.append(pid)
  return tuple(priority_pids), tuple(completed_pids), tuple(other_pids)


def plan_startup_recovery(
    trajectory_store: store_lib.TrajectoryStore[Any],
    *,
    run_id: str | None = None,
    cur_policy_version: int,
    min_policy_version: int,
    num_generations: int,
    resume_skip_count: int = 0,
    committed_prompt_ids: Collection[str] = (),
    skipped_prompt_ids: Collection[str] = (),
    committed_traj_ids: Collection[str] = (),
    permanently_dropped_traj_ids: Collection[str] = (),
    now_s: float | None = None,
) -> StartupRecoveryPlan:
  """Metadata-only startup scan partitioning priority, completed, and other.

  Defers full-trajectory Goal 1 `get_trajectories` I/O to
  `rehydrate_completed_items` so Goal 2 fresh-`env_handle` prompts can dispatch
  immediately without waiting on store reads.

  Args:
    trajectory_store: Store backend to scan for active written trajectories.
    run_id: Optional run identifier scoping the store query.
    cur_policy_version: Restored trainer policy version (inclusive upper bound).
    min_policy_version: Staleness floor `cur_policy_version - max_staleness`.
    num_generations: Number of trajectories per prompt group.
    resume_skip_count: Exclusive drained dataset prefix watermark.
    committed_prompt_ids: Active-window committed prompt IDs to exclude.
    skipped_prompt_ids: Active-window skipped prompt IDs to exclude.
    committed_traj_ids: Active-window committed trajectory IDs to exclude.
    permanently_dropped_traj_ids: Permanently dropped trajectory IDs to exclude.
    now_s: Optional Unix epoch seconds override for `env_handle` lease checks.

  Returns:
    A `StartupRecoveryPlan` ordering priority, completed, and other prompts.
  """
  dropped_set = frozenset(permanently_dropped_traj_ids)
  try:
    raw_active = trajectory_store.get_active_written_trajectories(
        run_id=run_id,
        exclude_prompt_ids=set(committed_prompt_ids) | set(skipped_prompt_ids),
        exclude_traj_ids=set(committed_traj_ids),
    )
  except NotImplementedError:
    logging.info(
        "%s does not implement get_active_written_trajectories; skipping"
        " startup trajectory scan.",
        type(trajectory_store).__name__,
    )
    return StartupRecoveryPlan()

  active_meta, dropped_timeout_meta = _filter_above_watermark(
      raw_active, resume_skip_count, dropped_set
  )
  if not active_meta and not dropped_timeout_meta:
    return StartupRecoveryPlan()

  complete_ids, incomplete_ids = filter_traj_ids(
      active_meta,
      cur_policy_version=cur_policy_version,
      min_policy_version=min_policy_version,
  )
  final_complete = tuple(complete_ids)
  # Fresh agent-constraint TIMEOUT trajectories already exhausted their time
  # budget before restart; route them to tombstones instead of re-rolling, and
  # preserve TIMEOUT status across subsequent restarts when already dropped.
  timeout_ids: list[str] = []
  dispatchable_incomplete: list[str] = []
  for tid in incomplete_ids:
    meta = active_meta[tid]
    if meta.status == datatypes.TrajectoryStatus.TIMEOUT.name and (
        _is_within_policy_window(meta, min_policy_version, cur_policy_version)
    ):
      timeout_ids.append(tid)
    else:
      dispatchable_incomplete.append(tid)
  final_timeouts = tuple(dict.fromkeys((*timeout_ids, *dropped_timeout_meta)))
  priority_incomplete = frozenset(
      tid
      for tid in dispatchable_incomplete
      if _is_rung_a_eligible(
          active_meta[tid],
          cur_policy_version=cur_policy_version,
          now_s=now_s,
      )
  )
  prompt_meta: dict[str, trajectory_types.TunixTrajectoryMetadata] = {}
  for meta in (*active_meta.values(), *dropped_timeout_meta.values()):
    assert meta.prompt_id is not None
    prompt_meta.setdefault(meta.prompt_id, meta)

  priority_pids, completed_pids, other_pids = _partition_prompts(
      prompt_meta,
      num_generations=num_generations,
      priority_tids=priority_incomplete,
      rehydrated=frozenset(final_complete),
      dropped_tids=dropped_set | frozenset(final_timeouts),
  )
  prompt_texts: dict[str, object] = {}
  for pid, meta in prompt_meta.items():
    if meta.extra and "prompt" in meta.extra:
      prompt_texts[pid] = meta.extra["prompt"]

  return StartupRecoveryPlan(
      active_meta=active_meta,
      prompt_meta=prompt_meta,
      complete_traj_ids=final_complete,
      timeout_traj_ids=final_timeouts,
      prompt_texts=prompt_texts,
      priority_prompt_ids=priority_pids,
      completed_prompt_ids=completed_pids,
      other_incomplete_prompt_ids=other_pids,
  )
