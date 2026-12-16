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

"""Stage 1 / 3a / 3b per-attempt recovery helpers for RolloutWorker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import contextvars
import dataclasses
import inspect
import threading
from typing import Any

from absl import logging
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.trajectory import rehydration
from tunix.rl.common import datatypes
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types

TERMINAL_COMPLETED_STATUSES = rehydration.TERMINAL_COMPLETED_STATUSES
has_required_training_arrays = rehydration.has_required_training_arrays


@dataclasses.dataclass(frozen=True, kw_only=True)
class PreflightDecision:
  """Result of Stage 1 / Stage 3a preflight inspection before env creation.

  `fenced` is `None` when the attempt may proceed (or rehydrate); otherwise it
  carries `RolloutStatus.SUPERSEDED` or `RolloutStatus.ATTEMPT_COLLISION`.
  """

  fenced: datatypes.RolloutStatus | None = None
  rehydrated_token_dict: dict[str, Any] | None = None
  parent_attempt: int | None = None
  prefix_steps: tuple[trajectory_lib.Step, ...] = ()
  stored_metadata: trajectory_types.TunixTrajectoryMetadata | None = None
  prev_env_handle: dict[str, Any] | None = None


def fenced_response(
    request: datatypes.RolloutRequest,
    status: datatypes.RolloutStatus,
) -> datatypes.RolloutResponse:
  """Builds the canonical wire `RolloutResponse` for a fenced attempt."""
  metadata = dict(request.metadata or {})
  metadata.pop("env_config", None)
  metadata.update({
      "prompt_id": request.prompt_id,
      "group_index": request.group_index,
      "traj_id": request.traj_id,
      "orch_epoch": request.orch_epoch,
      "rollout_attempt": request.rollout_attempt,
      "attempt": store_lib.encode_attempt(
          request.orch_epoch, request.rollout_attempt
      ),
  })
  return datatypes.RolloutResponse(
      request_id=request.request_id,
      status=status,
      metadata=metadata,
  )


def max_stored_attempt(
    trajectory_store: store_lib.TrajectoryStore[Any],
    traj_id: str,
) -> int:
  """Returns the maximum stored integer attempt ID for `traj_id`, or `0`.

  Calls `get_attempt_ids` (which includes corrupt/unvalidated attempts) and
  propagates `NotImplementedError` so callers fail closed when a backend does
  not support per-attempt fencing.

  Args:
    trajectory_store: Trajectory store backend to query.
    traj_id: Trajectory identifier to inspect.

  Returns:
    The highest integer attempt ID stored for `traj_id`, or `0` if absent.
  """
  return max(trajectory_store.get_attempt_ids(traj_id), default=0)


def _fence_attempt(
    observed_attempt: int, own_attempt: int
) -> datatypes.RolloutStatus | None:
  """Returns `SUPERSEDED` or `ATTEMPT_COLLISION` when fenced, else `None`."""
  if observed_attempt > own_attempt:
    return datatypes.RolloutStatus.SUPERSEDED
  if observed_attempt == own_attempt:
    return datatypes.RolloutStatus.ATTEMPT_COLLISION
  return None


def _truncate_future_policy_versions(
    steps: Sequence[trajectory_lib.Step],
    max_policy_version: int | None,
) -> tuple[list[trajectory_lib.Step], bool]:
  """Truncates steps before the first agent turn exceeding `max_policy_version`."""
  if max_policy_version is None:
    return list(steps), False
  for idx, step in enumerate(steps):
    if step.source != trajectory_lib.Source.AGENT:
      continue
    pv = trajectory_types.TunixAgentStep.from_atif_step(step).policy_version
    if pv is not None and int(pv) > max_policy_version:
      return trim_to_env_step(steps[:idx]), True
  return list(steps), False


def _are_policy_versions_valid(
    versions: Sequence[int],
    min_policy_version: int | None,
    max_policy_version: int | None,
) -> bool:
  """Returns whether `versions` are non-decreasing and within freshness bounds."""
  if any(a > b for a, b in zip(versions, versions[1:])):
    return False
  if min_policy_version is None and max_policy_version is None:
    return True
  if not versions:
    return False
  if min_policy_version is not None and min(versions) < min_policy_version:
    return False
  if max_policy_version is not None and max(versions) > max_policy_version:
    return False
  return True


def is_rehydrated_dict_fresh(
    token_dict: Mapping[str, Any],
    *,
    min_policy_version: int | None,
    max_policy_version: int | None = None,
) -> bool:
  """Re-checks rehydrated `policy_versions` against live worker bounds."""
  versions = [int(v) for v in (token_dict.get("policy_versions") or ())]
  return _are_policy_versions_valid(
      versions, min_policy_version, max_policy_version
  )


def _is_prefix_fresh(
    steps: Sequence[trajectory_lib.Step],
    min_policy_version: int | None,
    max_policy_version: int | None = None,
) -> bool:
  """Returns whether stored agent policy versions are monotonic and in bounds."""
  versions: list[int] = []
  for step in steps:
    if step.source != trajectory_lib.Source.AGENT:
      continue
    pv = trajectory_types.TunixAgentStep.from_atif_step(step).policy_version
    if pv is None:
      if min_policy_version is None and max_policy_version is None:
        continue
      return False
    versions.append(int(pv))
  return _are_policy_versions_valid(
      versions, min_policy_version, max_policy_version
  )


def trim_to_env_step(
    steps: Sequence[trajectory_lib.Step],
) -> list[trajectory_lib.Step]:
  """Trims trailing unpaired agent steps so the prefix ends on a `TunixEnvStep`."""
  end = len(steps)
  while end > 0 and steps[end - 1].source == trajectory_lib.Source.AGENT:
    end -= 1
  return list(steps[:end])


def _clear_terminal_fields(
    stored_meta: trajectory_types.TunixTrajectoryMetadata,
) -> trajectory_types.TunixTrajectoryMetadata:
  """Clears terminal outcome fields so partial prefixes never double-count rewards."""
  return stored_meta.model_copy(
      update={
          "status": "RUNNING",
          "total_reward": None,
          "final_reward": None,
          "masked_out": None,
      }
  )


def evaluate_resume_preflight(
    trajectory_store: store_lib.TrajectoryStore[Any],
    request: datatypes.RolloutRequest,
    *,
    overlong_filter: bool,
    require_logprobs: bool,
    require_routed_experts: bool,
    require_topk: bool = False,
    min_policy_version: int | None = None,
    max_policy_version: int | None = None,
    now_s: float | None = None,
) -> PreflightDecision:
  """Runs Stage 1 / 3a store inspection before instantiating any environment.

  Checks attempt fencing against `max_stored_attempt`, truncates trailing turns
  above `max_policy_version` (disallowing completed rehydration and Rung A live
  takeover when truncation occurs), rehydrates fresh completed trajectories
  with zero sandboxes when all required training arrays are present, and
  otherwise returns a validated `TunixEnvStep`-aligned partial prefix
  (`keep_steps >= 3`) or a clean-reset plan.

  Args:
    trajectory_store: Trajectory store backend to inspect.
    request: Incoming rollout request carrying `orch_epoch`, `rollout_attempt`,
      and `traj_id`.
    overlong_filter: Whether to mask overlong completed trajectories.
    require_logprobs: Whether stored steps must carry logprobs.
    require_routed_experts: Whether stored steps must carry MoE routing arrays.
    require_topk: Whether stored steps must carry top-k token IDs and logprobs.
    min_policy_version: Optional inclusive lower bound on stored step policy
      versions (worker-side floor updated on `post_weight_sync`).
    max_policy_version: Optional inclusive upper bound on stored step policy
      versions (e.g. current worker `target_policy_version`) used to truncate
      stale-future turns after a checkpoint rollback.
    now_s: Optional Unix epoch seconds override for deterministic lease TTL
      freshness checks.

  Returns:
    A `PreflightDecision` encoding fencing status, rehydrated dict, or prefix.
  """
  traj_id = request.traj_id
  own_attempt = store_lib.encode_attempt(
      request.orch_epoch, request.rollout_attempt
  )
  try:
    observed_max = max_stored_attempt(trajectory_store, traj_id)
  except NotImplementedError:
    logging.log_first_n(
        logging.WARNING,
        "%s does not implement per-attempt fencing; falling back to clean"
        " reset without prefix resume.",
        1,
        type(trajectory_store).__name__,
    )
    return PreflightDecision()

  fenced = _fence_attempt(observed_max, own_attempt)
  if fenced is not None:
    return PreflightDecision(fenced=fenced)

  stored = trajectory_store.get_trajectories(
      [traj_id], ignore_missing=True, strict=False
  ).get(traj_id)
  if stored is None:
    return PreflightDecision()

  fenced = _fence_attempt(int(stored.attempt), own_attempt)
  if fenced is not None:
    return PreflightDecision(fenced=fenced)

  # A stored TIMEOUT trajectory already exhausted its episode time budget; fall
  # back to a clean reset rather than granting a second budget on top of a
  # partial prefix.
  if stored.status == agent_types.TrajectoryStatus.TIMEOUT.name:
    return PreflightDecision()

  truncated_steps, was_truncated = _truncate_future_policy_versions(
      stored.steps, max_policy_version
  )
  is_completed = (
      not was_truncated and stored.status in TERMINAL_COMPLETED_STATUSES
  )
  steps = truncated_steps if is_completed else trim_to_env_step(truncated_steps)
  if not (
      _is_prefix_fresh(
          steps,
          min_policy_version,
          max_policy_version=max_policy_version,
      )
      and has_required_training_arrays(
          steps,
          require_logprobs=require_logprobs,
          require_routed_experts=require_routed_experts,
          require_topk=require_topk,
          allow_terminal_no_tokens=is_completed,
      )
  ):
    return PreflightDecision()

  if is_completed:
    return PreflightDecision(
        rehydrated_token_dict=rehydration.rehydrate_token_dict(
            stored,
            overlong_filter=overlong_filter,
            group_id=request.group_index,
        ),
    )

  stored_meta = _clear_terminal_fields(
      trajectory_types.TunixTrajectoryMetadata.from_atif_metadata(stored)
  )
  # Hard Rung A block when rollback truncation occurred: never attach to a live
  # sandbox whose filesystem mutated during the truncated future turns.
  prev_env_handle = (
      None
      if was_truncated
      else rehydration.extract_fresh_env_handle(stored_meta, now_s=now_s)
  )
  return PreflightDecision(
      parent_attempt=int(stored.attempt),
      prefix_steps=tuple(steps),
      stored_metadata=stored_meta,
      prev_env_handle=prev_env_handle,
  )


def resolve_recover_prefix(
    recover_res: base_environment.RecoverResult,
    preflight: PreflightDecision,
    *,
    min_policy_version: int | None = None,
    max_policy_version: int | None = None,
) -> tuple[
    agent_types.Trajectory | None,
    int | None,
    int,
    dict[str, Any] | None,
]:
  """Resolves validated resume trajectory, ancestor cap, and handle from recover.

  Re-validates prefix freshness against live `(min_policy_version,
  max_policy_version)` bounds in O(len(kept)) memory so prefixes that turned
  stale during a slow `env.recover()` (e.g., concurrent `post_weight_sync`)
  fall back cleanly to a fresh reset instead of committing stale turns.

  Args:
    recover_res: Result returned by `BaseTaskEnv.recover()`.
    preflight: Stage 1/3a preflight decision holding stored prefix metadata.
    min_policy_version: Optional live inclusive lower bound on policy versions.
    max_policy_version: Optional live inclusive upper bound on policy versions.

  Returns:
    Tuple `(resume_traj, parent_attempt, keep_steps, env_handle)`.
  """
  handle = (
      dict(recover_res.env_handle)
      if isinstance(recover_res.env_handle, dict) and recover_res.env_handle
      else None
  )
  if (
      recover_res.outcome == base_environment.RecoveryOutcome.RECOVERED
      and 3 <= recover_res.keep_steps <= len(preflight.prefix_steps)
      and preflight.parent_attempt is not None
      and preflight.stored_metadata is not None
  ):
    raw_slice = list(preflight.prefix_steps[: recover_res.keep_steps])
    kept = trim_to_env_step(raw_slice)
    if len(kept) == recover_res.keep_steps and _is_prefix_fresh(
        kept, min_policy_version, max_policy_version=max_policy_version
    ):
      partial_stored = preflight.stored_metadata.create_trajectory(
          steps=kept, strict=False
      )
      return (
          converter_lib.to_tunix_trajectory(partial_stored),
          preflight.parent_attempt,
          len(kept),
          handle,
      )
    return None, None, 0, None
  if recover_res.outcome == base_environment.RecoveryOutcome.RECOVERED:
    return None, None, 0, None
  return None, None, 0, handle


def commit_stage3b_and_sweep(
    trajectory_store: store_lib.TrajectoryStore[Any],
    env: base_environment.BaseTaskEnv,
    metadata: trajectory_types.TunixTrajectoryMetadata | None,
    *,
    own_attempt: int,
    parent_attempt: int | None,
    keep_steps: int,
    env_handle: dict[str, Any] | None,
) -> datatypes.RolloutStatus | None:
  """Executes post-acquire re-check, durable `resume_attempt`, and stale sweep.

  If a newer or colliding attempt appeared while `env.recover()` acquired a
  sandbox, destroys the newly acquired sandbox via `env.close()` without
  writing own metadata and returns `SUPERSEDED` or `ATTEMPT_COLLISION`.

  Args:
    trajectory_store: Trajectory store backend to commit into.
    env: Environment holding the newly acquired sandbox.
    metadata: Attempt metadata to persist durably (must be non-None).
    own_attempt: Current worker's packed integer attempt ID.
    parent_attempt: Inherited ancestor attempt ID, or None for clean reset.
    keep_steps: Number of inherited prefix steps to pin in `caps`.
    env_handle: Acquired sandbox handle metadata, if any.

  Returns:
    `None` on commit, or `RolloutStatus.SUPERSEDED`/`ATTEMPT_COLLISION`.

  Raises:
    RuntimeError: If `metadata` is missing on a resumed attempt, or if a
      backend without `resume_attempt` is asked to commit a partial resume.
  """
  if metadata is None or not metadata.trajectory_id:
    raise RuntimeError(
        "Cannot commit Stage 3b recovery without initialized trajectory"
        " metadata."
    )
  try:
    observed_max = max_stored_attempt(trajectory_store, metadata.trajectory_id)
  except NotImplementedError:
    if parent_attempt is not None:
      env.close()
      raise RuntimeError(
          f"{type(trajectory_store).__name__} does not support per-attempt"
          " fencing required for partial prefix resume."
      ) from None
    return None

  fenced = _fence_attempt(observed_max, own_attempt)
  if fenced is not None:
    env.close()
    return fenced
  if env_handle is not None:
    metadata.env_handle = dict(env_handle)
  try:
    trajectory_store.resume_attempt(
        metadata,
        parent_attempt=parent_attempt,
        keep_steps=keep_steps,
    )
  except store_lib.AttemptCollisionError:
    env.close()
    return datatypes.RolloutStatus.ATTEMPT_COLLISION
  except NotImplementedError:
    if parent_attempt is not None:
      env.close()
      raise RuntimeError(
          f"{type(trajectory_store).__name__} does not support resume_attempt"
          " required for partial prefix resume."
      ) from None
    return None

  env.sweep_stale_sandboxes(
      own_attempt=own_attempt,
      own_env_handle=env_handle,
  )
  return None


def build_env_config(
    base_env_config: Mapping[str, Any],
    env_factory: Callable[..., Any],
    traj_id: str,
    request: datatypes.RolloutRequest,
) -> dict[str, Any]:
  """Builds env constructor kwargs, forwarding `traj_id`/`own_attempt`.

  Forwarding requires explicit named `traj_id` / `own_attempt` parameters on
  `env_factory` so generic `**kwargs` environments do not receive unexpected
  recovery keys. Sandboxed envs also always receive `own_attempt` via
  `BaseTaskEnv.recover(own_attempt=...)`.

  Args:
    base_env_config: Default environment kwargs from `RolloutManager`.
    env_factory: Callable constructing the environment.
    traj_id: Canonical trajectory identifier.
    request: Rollout request carrying per-request metadata and attempt fields.

  Returns:
    Merged environment constructor keyword arguments.
  """
  env_config = dict(base_env_config)
  env_config.update(request.metadata.get("env_config", {}))
  env_config.setdefault("group_index", request.group_index)
  env_config.setdefault("policy_version", request.target_policy_version)
  try:
    env_params = inspect.signature(env_factory).parameters
  except (TypeError, ValueError):
    logging.log_first_n(
        logging.WARNING,
        "Could not inspect env_factory signature; skipping traj_id and"
        " own_attempt constructor forwarding.",
        1,
    )
    env_params = {}
  if "traj_id" in env_params:
    env_config.setdefault("traj_id", traj_id)
  if "own_attempt" in env_params:
    env_config.setdefault(
        "own_attempt",
        store_lib.encode_attempt(request.orch_epoch, request.rollout_attempt),
    )
  return env_config


def build_trajectory_error(
    traj_id: str,
    request: datatypes.RolloutRequest,
    exc: Exception,
) -> trajectory_types.TrajectoryError:
  """Wraps an uncaught episode exception in a structured `TrajectoryError`."""
  error_metadata = dict(request.metadata or {})
  error_metadata.pop("env_config", None)
  error_metadata["prompt_id"] = request.prompt_id
  error_metadata["group_index"] = request.group_index
  error_metadata["policy_version"] = int(request.target_policy_version or 0)
  return trajectory_types.TrajectoryError(
      trajectory_id=traj_id,
      prompt_id=request.prompt_id,
      error_message=str(exc),
      error_type=type(exc).__name__,
      metadata=error_metadata,
  )


def _close_env_safe(env: base_environment.BaseTaskEnv) -> None:
  """Closes an abandoned environment safely without propagating errors."""
  try:
    env.close()
  except Exception:  # pylint: disable=broad-exception-caught
    logging.warning("Failed to close abandoned environment.", exc_info=True)


def _consume_future_exception(done_fut: asyncio.Future[Any]) -> None:
  if not done_fut.cancelled():
    _ = done_fut.exception()


def start_guarded_recover(
    loop: asyncio.AbstractEventLoop,
    env: base_environment.BaseTaskEnv,
    preflight: PreflightDecision,
    own_attempt: int,
) -> tuple[
    asyncio.Future[base_environment.RecoverResult], Callable[[], None]
]:
  """Starts `env.recover()` with shutdown-safe deferred close on abandonment."""
  lock = threading.Lock()
  done = False
  abandoned = False

  def _run() -> base_environment.RecoverResult:
    nonlocal done
    try:
      with lock:
        if abandoned:
          return base_environment.RecoverResult(
              outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
              keep_steps=0,
              rung="abandoned_before_start",
          )
      return env.recover(
          env_handle=preflight.prev_env_handle,
          steps_prefix=preflight.prefix_steps,
          own_attempt=own_attempt,
      )
    finally:
      with lock:
        done = True
        should_close = abandoned
      if should_close:
        _close_env_safe(env)

  ctx = contextvars.copy_context()
  fut = loop.run_in_executor(None, ctx.run, _run)

  def _abandon() -> None:
    nonlocal abandoned
    fut.add_done_callback(_consume_future_exception)
    with lock:
      if abandoned:
        return
      abandoned = True
      already_done = done
    if already_done:
      if not loop.is_closed():
        try:
          loop.run_in_executor(None, _close_env_safe, env)
          return
        except RuntimeError:
          pass
      _close_env_safe(env)

  return fut, _abandon


def extract_clean_reset(
    recover_res: base_environment.RecoverResult,
    resume_tunix_traj: agent_types.Trajectory | None,
) -> tuple[Any, dict[str, Any], float] | None:
  """Returns pre-fetched `(obs, info, 0.0)` when `recover()` did a clean reset."""
  if (
      resume_tunix_traj is None
      and recover_res.outcome == base_environment.RecoveryOutcome.CLEAN_RESET
      and recover_res.initial_observation is not None
  ):
    return (
        recover_res.initial_observation,
        dict(recover_res.initial_info or {}),
        0.0,
    )
  return None


async def run_clean_reset_env(
    env: base_environment.BaseTaskEnv,
    *,
    env_handle: dict[str, Any] | None,
    reset_timeout_s: float,
) -> tuple[tuple[Any, dict[str, Any], float], dict[str, Any] | None]:
  """Runs a timed `env.reset()` and resolves any refreshed `env_handle`."""
  t0 = asyncio.get_running_loop().time()
  obs, info = await asyncio.wait_for(
      asyncio.to_thread(env.reset),
      timeout=reset_timeout_s,
  )
  reset_latency = asyncio.get_running_loop().time() - t0
  reset_info = dict(info) if info else {}
  resolved_handle = (
      rehydration.extract_env_handle(env, reset_info) or env_handle
  )
  return (obs, reset_info, reset_latency), resolved_handle
