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

"""Policy-staleness dispatch window for prompt batches."""

import asyncio
import collections
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class HasPromptId(Protocol):
  """Protocol for trajectory or prompt objects carrying a `prompt_id`."""

  @property
  def prompt_id(self) -> Hashable:
    ...


@runtime_checkable
class HasTrajId(HasPromptId, Protocol):
  """Protocol for trajectory items carrying both `prompt_id` and `traj_id`."""

  @property
  def traj_id(self) -> str:
    ...


def _extract_str_ids(ckpt_meta: Mapping[str, object], key: str) -> set[str]:
  """Extracts a string set of IDs from checkpoint metadata."""
  raw = ckpt_meta[key] if key in ckpt_meta else ()
  if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
    return {str(entry) for entry in raw}
  return set()


def _validate_prompt_idx(prompt_idx: int | None) -> None:
  """Validates optional sequential dataset index."""
  if prompt_idx is None:
    return
  if isinstance(prompt_idx, bool) or not isinstance(prompt_idx, int):
    raise TypeError(f"prompt_idx must be an int or None, got {prompt_idx!r}.")
  if prompt_idx < 0:
    raise ValueError(f"prompt_idx must be non-negative, got {prompt_idx}.")


def _record_group_ids(
    group: Sequence[HasPromptId],
    prompt_ids: set[str],
    traj_ids: set[str],
    prompt_to_tids: dict[str, set[str]],
    *,
    track_traj_ids: bool,
) -> None:
  """Records a group's `prompt_id` and (when enabled) its `traj_id`s."""
  if not group or group[0].prompt_id in (None, ""):
    return
  pid = str(group[0].prompt_id)
  prompt_ids.add(pid)
  if not track_traj_ids:
    return
  if pid not in prompt_to_tids:
    prompt_to_tids[pid] = set()
  for item in group:
    if isinstance(item, HasTrajId) and item.traj_id:
      traj_ids.add(item.traj_id)
      prompt_to_tids[pid].add(item.traj_id)


def _drain_watermark(
    resume_skip_count: int,
    active_prompt_order: dict[int, str],
    committed_pids: set[str],
    skipped_pids: set[str],
    committed_tids: set[str],
    dropped_tids: set[str],
    prompt_to_tids: dict[str, set[str]],
) -> int:
  """Advances `resume_skip_count` across contiguous done prompts and prunes IDs."""
  while resume_skip_count in active_prompt_order:
    pid = active_prompt_order[resume_skip_count]
    if pid not in committed_pids and pid not in skipped_pids:
      break
    del active_prompt_order[resume_skip_count]
    committed_pids.discard(pid)
    skipped_pids.discard(pid)
    for tid in prompt_to_tids.pop(pid, ()):
      committed_tids.discard(tid)
      dropped_tids.discard(tid)
    # Also prune restored traj_ids for prompts committed/skipped before restart.
    prefix = f"traj_{pid}_g"
    prefix_len = len(prefix)
    committed_tids.difference_update({
        tid
        for tid in committed_tids
        if tid.startswith(prefix) and tid[prefix_len:].isdigit()
    })
    dropped_tids.difference_update({
        tid
        for tid in dropped_tids
        if tid.startswith(prefix) and tid[prefix_len:].isdigit()
    })
    resume_skip_count += 1
  return resume_skip_count


class DispatchWindow:
  """Bounds how many prompts ahead of training the dispatcher may run.

  - **Capacity bound**: `admit()` allows up to `(max_staleness + 1) *
    full_batch_size` prompts in flight at once, parking when full until
    `release()` wakes it.
  - **In-flight accounting**:
    `in_flight_prompts = admitted_prompts - (next_batch - start_step) *
    full_batch_size - filtered_groups`, where `start_step` is anchored to
    `next_batch` on the first admitted prompt:
    - Each completed training step advances `next_batch` by 1, freeing
      `full_batch_size` slots.
    - Each dropped trajectory group (`on_group_filtered`) increments
      `filtered_groups` by 1, replenishing 1 slot immediately.
  - **Checkpoint resume**:
    - In-order (`out_of_order_resume=False`): skips the first `next_batch *
      full_batch_size` dataset items via `dataset_skip_count`.
    - Out-of-order (`out_of_order_resume=True`): records `committed_prompt_ids`
      and `skipped_prompt_ids` (plus any prior prefix `resume_skip_count`) so
      `admit()` and `dataset_skip_count` skip already-handled prompts on resume.
  """

  def __init__(
      self,
      max_staleness: int,
      next_batch_fn: Callable[[], int],
      *,
      full_batch_size: int = 1,
      out_of_order_resume: bool = False,
      persist_checkpoint_state: bool = False,
  ):
    if max_staleness < 0:
      raise ValueError(
          f"max_staleness must be non-negative, got {max_staleness}."
      )
    if full_batch_size <= 0:
      raise ValueError(
          f"full_batch_size must be positive, got {full_batch_size}."
      )
    self.max_staleness = max_staleness
    self.full_batch_size = full_batch_size
    self.out_of_order_resume = out_of_order_resume
    self.persist_checkpoint_state = persist_checkpoint_state
    self._next_batch_fn = next_batch_fn
    self._release = asyncio.Event()
    self._filtered_groups = 0
    self._committed_prompt_ids: set[str] = set()
    self._skipped_prompt_ids: set[str] = set()
    self._committed_traj_ids: set[str] = set()
    self._permanently_dropped_traj_ids: set[str] = set()
    self._active_prompt_order: dict[int, str] = {}
    self._prompt_to_traj_ids: dict[str, set[str]] = collections.defaultdict(set)
    self._has_resume_state = False
    self._resume_skip_count = 0
    self._start_step: int | None = None
    self._admitted_prompts = 0

  @property
  def next_batch(self) -> int:
    """Index of the next prompt batch the trainer will consume."""
    return self._next_batch_fn()

  @property
  def committed_prompt_ids(self) -> set[str]:
    """Prompt IDs committed across completed training steps."""
    return self._committed_prompt_ids

  @property
  def skipped_prompt_ids(self) -> set[str]:
    """Prompt IDs dropped by upstream queue filtering."""
    return self._skipped_prompt_ids

  @property
  def committed_traj_ids(self) -> set[str]:
    """Active-window trajectory IDs committed across completed steps."""
    return self._committed_traj_ids

  @property
  def permanently_dropped_traj_ids(self) -> set[str]:
    """Active-window trajectory IDs permanently dropped (tombstoned/filtered)."""
    return self._permanently_dropped_traj_ids

  @property
  def resume_skip_count(self) -> int:
    """Contiguous drained dataset prefix watermark."""
    return self._resume_skip_count

  @property
  def uses_prompt_id_resume(self) -> bool:
    """Whether dataset iteration filters by prompt_id vs. prefix-skipping."""
    return self.out_of_order_resume and self._has_resume_state

  @property
  def dataset_skip_count(self) -> int:
    """Number of leading dataset items `iter_dataset_async` can skip."""
    if self.uses_prompt_id_resume:
      return self._resume_skip_count
    if self.persist_checkpoint_state and self._has_resume_state:
      return self._resume_skip_count
    return self.next_batch * self.full_batch_size

  @property
  def in_flight_prompts(self) -> int:
    """Net admitted prompts relative to steps advanced and groups filtered."""
    if self._start_step is None:
      return 0
    trained_since_start = (
        self.next_batch - self._start_step
    ) * self.full_batch_size
    return self._admitted_prompts - trained_since_start - self._filtered_groups

  @property
  def can_admit(self) -> bool:
    """Whether at least one in-flight prompt slot is currently available."""
    return (
        self.in_flight_prompts < (self.max_staleness + 1) * self.full_batch_size
    )

  @property
  def is_released(self) -> bool:
    """Whether a release signal is currently set."""
    return self._release.is_set()

  def release(self) -> None:
    """Wakes the dispatcher after `next_batch` advances."""
    self._release.set()

  def _advance_watermark(self) -> None:
    """Advances the drained prefix watermark when bounded persistence is active."""
    if not self.persist_checkpoint_state:
      return
    self._resume_skip_count = _drain_watermark(
        self._resume_skip_count,
        self._active_prompt_order,
        self._committed_prompt_ids,
        self._skipped_prompt_ids,
        self._committed_traj_ids,
        self._permanently_dropped_traj_ids,
        self._prompt_to_traj_ids,
    )

  def record_permanently_dropped_traj(self, item: HasTrajId) -> None:
    """Records a permanently failed (tombstoned) trajectory in the active window."""
    if not self.persist_checkpoint_state:
      return
    tid = item.traj_id
    if not tid:
      raise ValueError("traj_id must be non-empty.")
    self._permanently_dropped_traj_ids.add(tid)
    if item.prompt_id not in (None, ""):
      self._prompt_to_traj_ids[str(item.prompt_id)].add(tid)

  def on_group_filtered(self, filtered_group: Sequence[HasPromptId]) -> None:
    """Replenishes capacity and records skipped prompt_id on group drop."""
    _record_group_ids(
        filtered_group,
        self._skipped_prompt_ids,
        self._permanently_dropped_traj_ids,
        self._prompt_to_traj_ids,
        track_traj_ids=self.persist_checkpoint_state,
    )
    self._filtered_groups += 1
    self._advance_watermark()
    self.release()

  def record_committed_groups(
      self, groups: Sequence[Sequence[HasPromptId]]
  ) -> None:
    """Records prompt_ids and active-window traj_ids of committed groups."""
    if not self.out_of_order_resume and not self.persist_checkpoint_state:
      return
    for g in groups:
      _record_group_ids(
          g,
          self._committed_prompt_ids,
          self._committed_traj_ids,
          self._prompt_to_traj_ids,
          track_traj_ids=self.persist_checkpoint_state,
      )
    self._advance_watermark()

  def _should_persist_metadata(self) -> bool:
    if self.persist_checkpoint_state:
      return True
    if not self.out_of_order_resume:
      return False
    return (
        self.max_staleness > 0
        or bool(self._skipped_prompt_ids)
        or self._has_resume_state
    )

  def checkpoint_metadata(
      self, pending_groups: Sequence[Sequence[HasPromptId]] = ()
  ) -> dict[str, list[str] | int]:
    """Returns bounded active-window IDs and watermark for checkpoint metadata."""
    if not self._should_persist_metadata():
      return {}
    committed_pids = set(self._committed_prompt_ids)
    skipped_pids = set(self._skipped_prompt_ids)
    committed_tids = set(self._committed_traj_ids)
    dropped_tids = set(self._permanently_dropped_traj_ids)
    prompt_to_tids = {
        pid: set(tids) for pid, tids in self._prompt_to_traj_ids.items()
    }
    for g in pending_groups:
      _record_group_ids(
          g,
          committed_pids,
          committed_tids,
          prompt_to_tids,
          track_traj_ids=self.persist_checkpoint_state,
      )
    projected_skip = self._resume_skip_count
    if self.persist_checkpoint_state:
      projected_skip = _drain_watermark(
          projected_skip,
          dict(self._active_prompt_order),
          committed_pids,
          skipped_pids,
          committed_tids,
          dropped_tids,
          prompt_to_tids,
      )
    metadata: dict[str, list[str] | int] = {
        "committed_prompt_ids": sorted(committed_pids),
        "skipped_prompt_ids": sorted(skipped_pids),
    }
    if self.persist_checkpoint_state or committed_tids or dropped_tids:
      metadata["committed_traj_ids"] = sorted(committed_tids)
      metadata["permanently_dropped_traj_ids"] = sorted(dropped_tids)
    if projected_skip > 0 or self.persist_checkpoint_state:
      metadata["resume_skip_count"] = projected_skip
    return metadata

  def restore_checkpoint_metadata(
      self, ckpt_meta: Mapping[str, object] | None
  ) -> bool:
    """Restores committed/skipped IDs, traj_id sets, and `resume_skip_count`."""
    if not self.out_of_order_resume and not self.persist_checkpoint_state:
      return False
    has_state_keys = isinstance(ckpt_meta, Mapping) and any(
        key in ckpt_meta
        for key in (
            "committed_prompt_ids",
            "skipped_prompt_ids",
            "committed_traj_ids",
            "permanently_dropped_traj_ids",
        )
    )
    if not has_state_keys:
      if self.next_batch < 0:
        raise ValueError(
            f"next_batch must be non-negative, got {self.next_batch}."
        )
      # Prefix-skip resume (`max_staleness == 0` with no prior drops) skips the
      # first `next_batch * full_batch_size` dataset items without recording
      # their prompt_ids in `_committed_prompt_ids`. Retain that prefix bound so
      # if a later step drops a group and switches subsequent checkpoints to
      # prompt_id resume, a second restart still skips those prefix items
      # instead of replaying step 0.
      self._has_resume_state = False
      self._committed_prompt_ids = set()
      self._skipped_prompt_ids = set()
      self._committed_traj_ids = set()
      self._permanently_dropped_traj_ids = set()
      self._active_prompt_order.clear()
      self._prompt_to_traj_ids.clear()
      self._resume_skip_count = self.next_batch * self.full_batch_size
      return False

    assert isinstance(ckpt_meta, Mapping)
    raw_skip_count = (
        ckpt_meta["resume_skip_count"]
        if "resume_skip_count" in ckpt_meta
        else 0
    )
    if isinstance(raw_skip_count, bool) or not isinstance(raw_skip_count, int):
      raise TypeError(
          "checkpoint metadata resume_skip_count must be an int, got"
          f" {raw_skip_count!r}."
      )
    if raw_skip_count < 0:
      raise ValueError(
          "checkpoint metadata resume_skip_count must be non-negative, got"
          f" {raw_skip_count}."
      )
    self._has_resume_state = True
    self._resume_skip_count = raw_skip_count
    self._committed_prompt_ids = _extract_str_ids(
        ckpt_meta, "committed_prompt_ids"
    )
    self._skipped_prompt_ids = _extract_str_ids(ckpt_meta, "skipped_prompt_ids")
    self._committed_traj_ids = _extract_str_ids(ckpt_meta, "committed_traj_ids")
    self._permanently_dropped_traj_ids = _extract_str_ids(
        ckpt_meta, "permanently_dropped_traj_ids"
    )
    self._active_prompt_order.clear()
    self._prompt_to_traj_ids.clear()
    return True

  def _track_active_prompt(self, prompt_idx: int | None, pid: str) -> None:
    if (
        self.persist_checkpoint_state
        and prompt_idx is not None
        and prompt_idx >= self._resume_skip_count
    ):
      self._active_prompt_order[prompt_idx] = pid

  def register_prompt_index(self, prompt_idx: int, prompt_id: Hashable) -> None:
    """Associates `prompt_idx` with an already-admitted recovered prompt."""
    _validate_prompt_idx(prompt_idx)
    self._track_active_prompt(prompt_idx, str(prompt_id))
    self._advance_watermark()

  async def admit(
      self, prompt_id: Hashable, *, prompt_idx: int | None = None
  ) -> bool:
    """Waits for a free in-flight slot and claims it for `prompt_id`.

    Args:
      prompt_id: Identifier of the candidate prompt.
      prompt_idx: Optional 0-based sequential dataset index for watermark
        tracking when `persist_checkpoint_state=True`.

    Returns:
      True once an in-flight slot is claimed for `prompt_id`, or False if
      `prompt_id` was already committed or skipped before checkpoint resume.
    """
    if prompt_id in (None, ""):
      raise ValueError("prompt_id must be non-empty.")
    _validate_prompt_idx(prompt_idx)
    pid = str(prompt_id)
    if (
        self._has_resume_state
        and (self.out_of_order_resume or self.persist_checkpoint_state)
        and (
            pid in self._committed_prompt_ids or pid in self._skipped_prompt_ids
        )
    ):
      self._track_active_prompt(prompt_idx, pid)
      self._advance_watermark()
      return False
    if self._start_step is None:
      self._start_step = self.next_batch
    while not self.can_admit:
      # Wait first, clear second. The reverse loses a release that lands
      # between the test above and the clear, and nothing would set it again.
      await self._release.wait()
      self._release.clear()
    self._admitted_prompts += 1
    self._track_active_prompt(prompt_idx, pid)
    return True
