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

"""In-memory implementation for Trajectory Store."""

import collections
from collections.abc import Collection, Iterable, Mapping, Sequence
import threading
from typing import Any, ClassVar, TypeVar

from tunix.trajectory import base_store as store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types

MetadataT = TypeVar("MetadataT", bound=trajectory_lib.TrajectoryMetadata)


def _validate_trajectory_id(trajectory_id: str | None) -> str:
  """Validates that trajectory_id is non-empty.

  Args:
    trajectory_id: The trajectory identifier to validate.

  Returns:
    The validated trajectory_id string.

  Raises:
    ValueError: If trajectory_id is None or empty.
  """
  if not trajectory_id:
    raise ValueError("TrajectoryMetadata must have a non-empty trajectory_id.")
  return trajectory_id


def _step_ordinal(step: trajectory_lib.Step) -> int:
  """Returns 1-based step ordinal matching `create_trajectory` rehydration.

  `TunixAgentStep` and `TunixEnvStep` are 0-indexed (`step_id=0, 1, ...`); base
  ATIF `Step`s (including those upcast by `TunixTrajectoryMetadata`) are
  1-indexed (`step_id=1, 2, ...`).

  Args:
    step: Stored step instance whose ordinal is computed.

  Returns:
    The 1-based integer ordinal of `step`.
  """
  if isinstance(
      step, (trajectory_types.TunixAgentStep, trajectory_types.TunixEnvStep)
  ):
    return step.step_id + 1
  return step.step_id


def _merge_policy_version_bounds(
    meta: trajectory_lib.TrajectoryMetadata,
    versions: Iterable[int | None],
) -> None:
  """Expands `step_min_policy_version`/`step_max_policy_version` on Tunix metadata."""
  if not isinstance(meta, trajectory_types.TunixTrajectoryMetadata):
    return
  present = [v for v in versions if v is not None]
  if not present:
    return
  lo = min(present)
  hi = max(present)
  meta.step_min_policy_version = (
      lo
      if meta.step_min_policy_version is None
      else min(meta.step_min_policy_version, lo)
  )
  meta.step_max_policy_version = (
      hi
      if meta.step_max_policy_version is None
      else max(meta.step_max_policy_version, hi)
  )


class InMemoryTrajectoryStore(store.TrajectoryStore[MetadataT]):
  """In-memory per-attempt implementation of TrajectoryStore.

  Stores each `(trajectory_id, attempt)` as an independent append-only record
  with frozen `[ancestor_attempt, step_count]` caps and a run-level monotonic
  `orch_epoch` counter guarded by a re-entrant lock.

  Process-local: the steps written here are visible only to the process that
  wrote them. Configuring this backend for a run whose reader and writer live
  in different processes gives the reader an empty store.
  """

  BACKEND: ClassVar[str] = "memory"

  def __init__(self) -> None:
    """Initializes the InMemoryTrajectoryStore."""
    super().__init__()
    self._lock = threading.RLock()
    self._run_id: str | None = None
    self._orch_epoch: int | None = None
    self._metadata_by_attempt: dict[str, dict[int, MetadataT]] = (
        collections.defaultdict(dict)
    )
    self._steps_by_attempt: dict[
        str, dict[int, dict[int, trajectory_lib.Step]]
    ] = collections.defaultdict(lambda: collections.defaultdict(dict))
    self._caps_by_attempt: dict[str, dict[int, list[tuple[int, int]]]] = (
        collections.defaultdict(dict)
    )
    self._metrics_by_trajectory_id: dict[
        str, trajectory_lib.TrajectoryMetrics
    ] = {}

  @classmethod
  def _from_config(
      cls, config: Mapping[str, Any]
  ) -> "InMemoryTrajectoryStore[MetadataT]":
    """Builds an in-memory store; this backend takes no other configuration."""
    del config
    return cls()

  def to_config(self) -> dict[str, Any]:
    """Returns the config dict that rebuilds an equivalent store."""
    return {
        "backend": self.BACKEND,
    }

  def allocate_orch_epoch(self, run_id: str = "default") -> int:
    """Atomically allocates the next monotonic run-level orchestrator epoch.

    Returns 0 on an empty store, 1 if legacy trajectories exist without an
    epoch, and `latest + 1` on subsequent boots. Because an
    `InMemoryTrajectoryStore` instance holds a single run, passing a different
    `run_id` after one has been bound raises `ValueError`.

    Args:
      run_id: Run identifier scoping the counter.

    Returns:
      The newly allocated integer orchestrator epoch.

    Raises:
      ValueError: If `run_id` is empty/whitespace or conflicts with an already
        bound `run_id` on this store instance.
    """
    if not run_id or not run_id.strip():
      raise ValueError("run_id must be non-empty.")
    with self._lock:
      if self._run_id is None:
        self._run_id = run_id
        has_legacy = any(self._metadata_by_attempt.values())
        self._orch_epoch = 1 if has_legacy else 0
      elif self._run_id != run_id:
        raise ValueError(
            f"InMemoryTrajectoryStore is bound to run_id={self._run_id!r},"
            f" got {run_id!r}."
        )
      else:
        assert self._orch_epoch is not None
        self._orch_epoch += 1
      return self._orch_epoch

  def get_latest_orch_epoch(self, run_id: str = "default") -> int | None:
    """Returns the latest allocated orchestrator epoch for `run_id`, or None."""
    with self._lock:
      if self._run_id != run_id:
        return None
      return self._orch_epoch

  def get_attempt_ids(self, trajectory_id: str) -> list[int]:
    """Returns all stored integer attempt IDs for `trajectory_id`, ascending."""
    with self._lock:
      return sorted(self._metadata_by_attempt.get(trajectory_id, ()))

  def get_attempt_caps(
      self, trajectory_id: str, attempt: int
  ) -> list[tuple[int, int]]:
    """Returns a copy of frozen `(ancestor_attempt, step_count)` caps."""
    store.decode_attempt(attempt)
    with self._lock:
      return list(self._caps_by_attempt.get(trajectory_id, {}).get(attempt, ()))

  def _compute_attempt_caps(
      self,
      traj_id: str,
      parent_attempt: int | None,
      keep_steps: int,
  ) -> list[tuple[int, int]]:
    """Computes frozen sorted `[attempt, step_count]` caps from `parent_attempt`."""
    if parent_attempt is None:
      return []
    if parent_attempt not in self._metadata_by_attempt.get(traj_id, {}):
      raise store.TrajectoryNotFoundError(traj_id)
    if keep_steps == 0:
      return []
    parent_caps = self._caps_by_attempt.get(traj_id, {}).get(parent_attempt, [])
    caps: list[tuple[int, int]] = []
    prev_cap = 0
    for anc_attempt, anc_cap in parent_caps:
      clamped = min(anc_cap, keep_steps)
      if clamped > prev_cap:
        caps.append((anc_attempt, clamped))
        prev_cap = clamped
    if prev_cap < keep_steps:
      parent_own = self._steps_by_attempt.get(traj_id, {}).get(
          parent_attempt, {}
      )
      own_ordinals = {_step_ordinal(s) for s in parent_own.values()}
      if keep_steps - prev_cap > len(own_ordinals):
        raise ValueError(
            f"parent_attempt={parent_attempt} for '{traj_id}' cannot back"
            f" keep_steps={keep_steps}: missing step ordinals"
            f" (available={prev_cap + len(own_ordinals)})."
        )
      missing = [
          o
          for o in range(prev_cap + 1, keep_steps + 1)
          if o not in own_ordinals
      ]
      if missing:
        raise ValueError(
            f"parent_attempt={parent_attempt} for '{traj_id}' cannot back"
            f" keep_steps={keep_steps}: missing step ordinals {missing}."
        )
      caps.append((parent_attempt, keep_steps))
    return caps

  def resume_attempt(
      self,
      metadata: MetadataT,
      *,
      parent_attempt: int | None = None,
      keep_steps: int = 0,
  ) -> None:
    """Atomically opens a new attempt with frozen ancestor caps.

    Args:
      metadata: Metadata for the new attempt (with `metadata.attempt >= 1`).
      parent_attempt: Exact ancestor attempt read during recovery, or `None` for
        a clean reset.
      keep_steps: Number of leading steps (`len(prefix)`) retained from
        `parent_attempt` (must be `0` when `parent_attempt is None`).

    Raises:
      store.AttemptCollisionError: If `(trajectory_id, attempt)` already exists.
      store.TrajectoryNotFoundError: If `parent_attempt` does not exist.
      ValueError: If `keep_steps` or `parent_attempt` arguments are invalid, or
        if `parent_attempt` lacks contiguous steps backing `1..keep_steps`.
    """
    with self._lock:
      self._validate_and_bind_metadata(metadata)
      store.decode_attempt(metadata.attempt)
      traj_id = _validate_trajectory_id(metadata.trajectory_id)
      if (
          isinstance(keep_steps, bool)
          or not isinstance(keep_steps, int)
          or keep_steps < 0
      ):
        raise ValueError(f"keep_steps must be an int >= 0, got {keep_steps!r}.")
      if parent_attempt is None:
        if keep_steps != 0:
          raise ValueError("keep_steps must be 0 when parent_attempt is None.")
      else:
        store.decode_attempt(parent_attempt)
        if parent_attempt >= metadata.attempt:
          raise ValueError(
              f"parent_attempt ({parent_attempt}) must be < metadata.attempt"
              f" ({metadata.attempt})."
          )
      existing_attempts = self._metadata_by_attempt.get(traj_id)
      if (
          existing_attempts is not None
          and metadata.attempt in existing_attempts
      ):
        raise store.AttemptCollisionError(traj_id, metadata.attempt)
      caps = self._compute_attempt_caps(traj_id, parent_attempt, keep_steps)
      stored_meta = trajectory_lib.deep_copy(metadata)
      if isinstance(stored_meta, trajectory_types.TunixTrajectoryMetadata):
        stored_meta.step_min_policy_version = None
        stored_meta.step_max_policy_version = None
      self._metadata_by_attempt[traj_id][metadata.attempt] = stored_meta
      self._caps_by_attempt[traj_id][metadata.attempt] = caps
      if caps:
        _merge_policy_version_bounds(
            stored_meta,
            (
                s.policy_version
                for s in self._assemble_attempt_steps(traj_id, metadata.attempt)
                if isinstance(s, trajectory_types.TunixAgentStep)
            ),
        )

  def _assemble_attempt_steps(
      self,
      traj_id: str,
      attempt: int,
  ) -> list[trajectory_lib.Step]:
    """Stitches disjoint ancestor cap slices plus `attempt`'s own steps."""
    caps = self._caps_by_attempt.get(traj_id, {}).get(attempt, [])
    own_steps = self._steps_by_attempt.get(traj_id, {}).get(attempt, {})
    if not caps:
      return [
          trajectory_lib.deep_copy(s)
          for s in sorted(own_steps.values(), key=_step_ordinal)
      ]
    assembled: list[trajectory_lib.Step] = []
    prev_cap = 0
    for anc_attempt, cap in caps:
      anc_steps = self._steps_by_attempt.get(traj_id, {}).get(anc_attempt, {})
      for step in sorted(anc_steps.values(), key=_step_ordinal):
        ordinal = _step_ordinal(step)
        if prev_cap < ordinal <= cap:
          assembled.append(trajectory_lib.deep_copy(step))
      prev_cap = cap
    for step in sorted(own_steps.values(), key=_step_ordinal):
      if _step_ordinal(step) > prev_cap:
        assembled.append(trajectory_lib.deep_copy(step))
    return assembled

  def get_trajectories_metadata(
      self,
      trajectory_ids: Sequence[str] | None = None,
      *,
      ignore_missing: bool = False,
  ) -> dict[str, MetadataT]:
    """Retrieves highest-attempt metadata for trajectories in the run.

    Args:
      trajectory_ids: Optional sequence of unique trajectory identifiers. If
        specified, only metadata for these IDs is returned. If None, metadata
        for all trajectories in the run is returned.
      ignore_missing: If True, trajectory IDs with no stored metadata are
        omitted from the returned dictionary instead of raising
        TrajectoryMetadataNotFoundError.

    Returns:
      A dictionary mapping trajectory IDs to TrajectoryMetadata objects for the
      present trajectories, in the order of `trajectory_ids` if specified.

    Raises:
      store.TrajectoryMetadataNotFoundError: If `ignore_missing` is False and
        any requested trajectory ID does not exist.
    """
    with self._lock:
      ids = (
          list(self._metadata_by_attempt)
          if trajectory_ids is None
          else trajectory_ids
      )
      metas: dict[str, MetadataT] = {}
      for traj_id in ids:
        attempts = self._metadata_by_attempt.get(traj_id) or {}
        meta = next(
            (
                attempts[a]
                for a in sorted(attempts, reverse=True)
                if isinstance(attempts[a], trajectory_lib.TrajectoryMetadata)
            ),
            None,
        )
        if meta is None:
          if ignore_missing or trajectory_ids is None:
            continue
          raise store.TrajectoryMetadataNotFoundError(traj_id)
        metas[traj_id] = trajectory_lib.deep_copy(meta)
      return metas

  def get_active_written_trajectories(
      self,
      *,
      run_id: str | None = None,
      exclude_prompt_ids: Collection[str] | None = None,
      exclude_traj_ids: Collection[str] | None = None,
  ) -> dict[str, MetadataT]:
    """Returns latest-attempt metadata for written trajectories minus exclusions."""
    if run_id is not None and not run_id.strip():
      raise ValueError("run_id must be non-empty when provided.")
    excluded_prompts = frozenset(exclude_prompt_ids or ())
    excluded_trajs = frozenset(exclude_traj_ids or ())
    with self._lock:
      if (
          run_id is not None
          and self._run_id is not None
          and run_id != self._run_id
      ):
        return {}
      active: dict[str, MetadataT] = {}
      for traj_id, meta in self.get_trajectories_metadata().items():
        if traj_id in excluded_trajs:
          continue
        if (
            excluded_prompts
            and isinstance(meta, trajectory_types.TunixTrajectoryMetadata)
            and meta.prompt_id in excluded_prompts
        ):
          continue
        active[traj_id] = meta
      return active

  def get_trajectories(
      self,
      trajectory_ids: Sequence[str],
      *,
      ignore_missing: bool = False,
      strict: bool = True,
      attempt: int | None = None,
  ) -> dict[str, trajectory_lib.Trajectory[Any]]:
    """Retrieves full trajectories for a sequence of trajectory IDs.

    Resolves the highest integer attempt per trajectory when `attempt` is
    `None`, or loads the exact requested `attempt` when specified.

    Args:
      trajectory_ids: Sequence of unique trajectory identifiers to load.
      ignore_missing: If True, trajectory IDs with no stored records are omitted
        from the returned dictionary instead of raising TrajectoryNotFoundError.
      strict: If False, retains the longest contiguous valid prefix, resets
        completion fields (`status = None`, `total_reward = None`) and sets
        `is_incomplete` when steps are incomplete.
      attempt: Optional exact integer attempt ID to inspect instead of the
        highest attempt.

    Returns:
      A dictionary mapping trajectory IDs to full Trajectory objects for the
      present trajectories, in the order of `trajectory_ids`.

    Raises:
      store.TrajectoryNotFoundError: If `ignore_missing` is False and any
        requested trajectory ID (or `attempt`) does not exist.
      TypeError: If `attempt` is not an int (e.g. bool).
      ValueError: If `attempt` is outside the valid encoded attempt range.
      pydantic.ValidationError: If `strict` is True and steps contain gaps or
        fail model validation.
    """
    if attempt is not None:
      store.decode_attempt(attempt)
    with self._lock:
      result: dict[str, trajectory_lib.Trajectory[Any]] = {}
      for traj_id in trajectory_ids:
        attempts = self._metadata_by_attempt.get(traj_id) or {}
        if attempt is not None:
          cand_meta = attempts.get(attempt)
          target_attempt = (
              attempt
              if isinstance(cand_meta, trajectory_lib.TrajectoryMetadata)
              else None
          )
        else:
          target_attempt = next(
              (
                  a
                  for a in sorted(attempts, reverse=True)
                  if isinstance(attempts[a], trajectory_lib.TrajectoryMetadata)
              ),
              None,
          )
        if target_attempt is None:
          if ignore_missing:
            continue
          raise store.TrajectoryNotFoundError(traj_id)
        meta = attempts[target_attempt]
        steps = self._assemble_attempt_steps(traj_id, target_attempt)
        result[traj_id] = meta.create_trajectory(steps=steps, strict=strict)
      return result

  def get_trajectories_metrics(
      self, trajectory_ids: Sequence[str] | None = None
  ) -> dict[str, trajectory_lib.TrajectoryMetrics]:
    """Retrieves trajectory metrics for the requested or all trajectories.

    Args:
      trajectory_ids: Optional list of unique trajectory identifiers. If
        specified, only metrics for these IDs is returned. If None, metrics for
        all trajectories with recorded metrics is returned.

    Returns:
      A mapping from trajectory_id to TrajectoryMetrics.

    Raises:
      store.TrajectoryMetricsNotFoundError: If any requested trajectory ID does
        not exist in the store.
    """
    with self._lock:
      ids = (
          list(self._metrics_by_trajectory_id)
          if trajectory_ids is None
          else trajectory_ids
      )
      result: dict[str, trajectory_lib.TrajectoryMetrics] = {}
      for traj_id in ids:
        if traj_id not in self._metrics_by_trajectory_id:
          raise store.TrajectoryMetricsNotFoundError(traj_id)
        result[traj_id] = trajectory_lib.deep_copy(
            self._metrics_by_trajectory_id[traj_id]
        )
      return result

  def add_step(
      self,
      step: trajectory_lib.Step,
      metadata: MetadataT,
  ) -> None:
    """Atomically logs a turn step under `(metadata.trajectory_id, attempt)`.

    Both `step` and `metadata` are deep copied in memory, so the stored
    trajectory reflects the step as it was at call time and is unaffected by
    later mutations of the caller's object.

    Args:
      step: Step object to log.
      metadata: TrajectoryMetadata containing trajectory_id and attempt.

    Raises:
      TypeError: If metadata is not a TrajectoryMetadata instance or its type
        conflicts with the store's bound metadata type.
      ValueError: If metadata.trajectory_id is empty or None.
    """
    with self._lock:
      self._validate_and_bind_metadata(metadata)
      store.decode_attempt(metadata.attempt)
      traj_id = _validate_trajectory_id(metadata.trajectory_id)
      step_copy = trajectory_lib.deep_copy(step)
      ordinal = _step_ordinal(step_copy)
      all_caps = self._caps_by_attempt.get(traj_id, {})
      caps = all_caps.get(metadata.attempt, [])
      last_cap = caps[-1][1] if caps else 0
      if last_cap and ordinal <= last_cap:
        raise ValueError(
            f"Cannot write step_id={step_copy.step_id} (ordinal {ordinal})"
            f" into frozen ancestor prefix (keep_steps={last_cap}) of"
            f" ({traj_id!r}, attempt={metadata.attempt})."
        )
      for desc_caps in all_caps.values():
        prev_cap = 0
        for anc_attempt, cap in desc_caps:
          if anc_attempt == metadata.attempt and prev_cap < ordinal <= cap:
            raise ValueError(
                f"Cannot overwrite step_id={step_copy.step_id} (ordinal"
                f" {ordinal}) of ({traj_id!r}, attempt={metadata.attempt})"
                " pinned in a descendant frozen prefix."
            )
          prev_cap = cap
      self.update_metadata(metadata)
      attempt_steps = self._steps_by_attempt[traj_id][metadata.attempt]
      replaced = ordinal in attempt_steps
      attempt_steps[ordinal] = step_copy
      stored_meta = self._metadata_by_attempt[traj_id][metadata.attempt]
      if replaced and isinstance(
          stored_meta, trajectory_types.TunixTrajectoryMetadata
      ):
        stored_meta.step_min_policy_version = None
        stored_meta.step_max_policy_version = None
        _merge_policy_version_bounds(
            stored_meta,
            (
                s.policy_version
                for s in self._assemble_attempt_steps(traj_id, metadata.attempt)
                if isinstance(s, trajectory_types.TunixAgentStep)
            ),
        )
      elif isinstance(step_copy, trajectory_types.TunixAgentStep):
        _merge_policy_version_bounds(stored_meta, (step_copy.policy_version,))

  def update_metadata(
      self,
      metadata: MetadataT,
  ) -> None:
    """Updates (or creates) trajectory metadata for `(trajectory_id, attempt)`.

    The metadata is deep copied, so later mutations of the caller's object do
    not retroactively change what this store reports.

    Args:
      metadata: TrajectoryMetadata containing trajectory_id and attempt.

    Raises:
      TypeError: If metadata is not a TrajectoryMetadata instance or its type
        conflicts with the store's bound metadata type.
      ValueError: If metadata.trajectory_id is empty or None.
    """
    with self._lock:
      self._validate_and_bind_metadata(metadata)
      store.decode_attempt(metadata.attempt)
      traj_id = _validate_trajectory_id(metadata.trajectory_id)
      existing = self._metadata_by_attempt.get(traj_id, {}).get(
          metadata.attempt
      )
      copied = trajectory_lib.deep_copy(metadata)
      if isinstance(
          existing, trajectory_types.TunixTrajectoryMetadata
      ) and isinstance(copied, trajectory_types.TunixTrajectoryMetadata):
        copied.step_min_policy_version = existing.step_min_policy_version
        copied.step_max_policy_version = existing.step_max_policy_version
      self._metadata_by_attempt[traj_id][metadata.attempt] = copied

  def update_metrics(
      self,
      trajectory_id: str,
      metrics: trajectory_lib.TrajectoryMetrics,
  ) -> None:
    """Updates (or creates) trajectory metrics for a trajectory.

    The metrics object is deep copied, so later mutations of the caller's
    object do not retroactively change what this store reports.

    Args:
      trajectory_id: Unique identifier of the trajectory.
      metrics: TrajectoryMetrics containing trajectory-level metrics.

    Raises:
      TypeError: If metrics is not a TrajectoryMetrics instance.
      ValueError: If trajectory_id is empty or whitespace.
    """
    if not isinstance(metrics, trajectory_lib.TrajectoryMetrics):
      raise TypeError(
          f"Expected TrajectoryMetrics instance, got {type(metrics).__name__}."
      )
    if not trajectory_id or not trajectory_id.strip():
      raise ValueError("trajectory_id must be non-empty.")

    with self._lock:
      copied = trajectory_lib.deep_copy(metrics)
      if trajectory_id in self._metrics_by_trajectory_id:
        existing = self._metrics_by_trajectory_id[trajectory_id]
        if existing.extra is None and copied.extra is None:
          merged_extra = None
        else:
          merged_extra = {
              **(existing.extra or {}),
              **(copied.extra or {}),
          }
        self._metrics_by_trajectory_id[trajectory_id] = existing.model_copy(
            update={"extra": merged_extra}
        )
      else:
        self._metrics_by_trajectory_id[trajectory_id] = copied

  def flush(self) -> None:
    """Flushes any pending or asynchronous writes to persistent storage."""
    pass

  def close(self) -> None:
    """No-op: this store holds no background thread or file handle.

    Provided so that callers can treat every TrajectoryWriter uniformly. Data
    stays readable after closing.
    """
    pass
