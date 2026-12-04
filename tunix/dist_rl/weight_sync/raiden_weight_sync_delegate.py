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

"""Raiden weight sync delegate for destination-side rollout workers."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import os
from typing import Any, List, Mapping, Protocol

from absl import logging
import jax
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.weight_sync import raiden_synchronizer
from tunix.dist_rl.weight_sync import weight_sync_coordinator


def round_uuid(sync_request: Any) -> int:
  """Extracts this weight-sync round's transfer generation.

  The coordinator stamps each round with a monotonic `uuid` in
  `extra_config` and passes that same value to Raiden as the transfer
  `generation`, so it is what the destination must wait on to be sure it
  observed *this* round's transfer rather than a neighbouring one.

  Args:
    sync_request: The `WeightSyncRequest` for this round, or any object carrying
      an `extra_config` mapping.

  Returns:
    The round's transfer generation, always positive.

  Raises:
    ValueError: If the uuid is absent, non-positive, or malformed. This
      mirrors the send side, which rejects a non-positive generation in
      `raiden_handler.transfer`. Degrading to an untargeted wait instead
      would silently reintroduce the cross-round race that waiting on a
      specific generation exists to prevent, so it is refused loudly.
  """
  extra = getattr(sync_request, "extra_config", None) or {}
  raw = extra.get("uuid")
  if raw is None:
    raise ValueError(
        "weight sync round is missing a usable transfer uuid:"
        " extra_config['uuid'] is unset. The coordinator always stamps one;"
        " a hand-built WeightSyncRequest must supply one too."
    )
  try:
    uuid = int(raw)
  except (TypeError, ValueError) as e:
    raise ValueError(
        f"weight sync round is missing a usable transfer uuid: got {raw!r},"
        " which is not an integer."
    ) from e
  if uuid <= 0:
    raise ValueError(
        f"weight sync round carries a non-positive transfer uuid ({uuid});"
        " Raiden generations start at 1, and 0 is WorkerRoundTracker's"
        " 'no round' sentinel."
    )
  return uuid


def canonicalize_variable_names(entry: Mapping[str, Any]) -> Mapping[str, Any]:
  """Rewrites destination variable names into the canonical dotted key format.

  The weight-sync controller pairs source and destination variables by exact
  name. `tpu_inference.rl.raiden_worker_sync` formats destination variable names
  with brackets and quotes (e.g. ['base']['decoder']...), whereas
  `raiden_synchronizer` expects canonical dotted keys (e.g. decoder...). This
  function canonicalizes names using `raiden_synchronizer._param_key`.

  Args:
    entry: One worker's Raiden registration metadata, with its destination
      variables under `"variables"`.

  Returns:
    `entry` unchanged if it has no variables, otherwise a copy whose variable
    names are canonical dotted keys.

  Raises:
    ValueError: If a variable name canonicalizes to an empty key, or two names
      canonicalize to the same key.
  """
  variables = entry.get("variables")
  if not variables:
    return entry

  canonical = []
  renamed = 0
  seen: dict[str, str] = {}
  for v in variables:
    if isinstance(v, Mapping) and v.get("name"):
      original = v["name"]
      key = raiden_synchronizer._param_key(original)  # pylint: disable=protected-access
      if not key:
        raise ValueError(
            "Raiden destination variable name canonicalised to an empty key: "
            f"{original!r}. Refusing to publish a manifest that cannot pair."
        )
      if seen.setdefault(key, original) != original:
        raise ValueError(
            f"Raiden destination variables {seen[key]!r} and {original!r} both "
            f"canonicalise to {key!r}. Refusing to publish an ambiguous "
            "manifest."
        )
      if key != original:
        renamed += 1
      v = {**v, "name": key}
    canonical.append(v)

  if renamed:
    logging.info(
        "Canonicalised %d/%d destination variable names for manifest pairing"
        " (e.g. %r -> %r).",
        renamed,
        len(canonical),
        variables[0].get("name"),
        canonical[0].get("name"),
    )
  out = dict(entry)
  out["variables"] = canonical
  return out


class DestinationWeightSynchronizer(Protocol):
  """Structural contract for destination-side weight synchronizers."""

  h2d_mutates_in_place: bool

  @property
  def bound(self) -> bool:
    ...

  def bind(self, state: Any) -> None:
    ...

  def h2d(
      self, sync_request: datatypes.WeightSyncRequest | None = None
  ) -> None:
    ...

  def apply_to_sampler(self, sampler: Any) -> None:
    ...

  def abort(
      self, sync_request: datatypes.WeightSyncRequest | None = None
  ) -> None:
    ...

  def work_unit_metadata(self) -> Any:
    ...

  def metrics(self) -> Mapping[str, Any]:
    ...

  def checksums(self) -> Mapping[str, float | int]:
    ...

  def close(self) -> None:
    ...


async def _to_thread_uninterruptible(
    fn: Callable[..., Any],
    /,
    *args: Any,
    on_error: Callable[[], None] | None = None,
    **kwargs: Any,
) -> Any:
  """Runs `fn` in a worker thread, keeping caller locks held until it exits."""
  task = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
  cancel_exc: asyncio.CancelledError | None = None
  while not task.done():
    try:
      await asyncio.wait((task,))
    except asyncio.CancelledError as exc:
      cancel_exc = exc
  err = None if task.cancelled() else task.exception()
  if err is not None and on_error is not None:
    on_error()
  if cancel_exc is not None:
    if err is not None:
      logging.warning(
          "Worker thread for %r raised after cancellation: %r", fn, err
      )
    raise cancel_exc
  return task.result()


class RaidenWeightSyncDelegate:
  """Manages weight synchronization over Raiden for rollout samplers.

  The destination side of a weight sync round: bind_weight_sync binds the
  sampler's transformer state to the raiden transport, the transfer lands
  in host staging, and weight_sync installs it on device.

  The transport is any synchronizer implementing `DestinationWeightSynchronizer`
  (`bind`/`h2d`/`apply_to_sampler`/`abort`): Raiden by default, or an injected
  `synchronizer` (e.g. a checkpoint-staged `FSSynchronizer`).

  Caveat: depending on `synchronizer.h2d_mutates_in_place`, live HBM mutation
  begins either in `weight_sync()` (e.g., in-place Raiden `h2d()`) or in
  `post_weight_sync()` (e.g., `apply_to_sampler()` for staged transports).
  Serving is protected by the manager's closed-admission window, and this
  delegate tracks the uncommitted live-HBM mutation window until commit: an
  exception during live mutation or an abort while uncommitted latches
  `serving_corrupted=True` and rejects subsequent phases.
  Known gap: with auto_h2d=True, chunks may land in the bound live state during
  handler.transfer(), and the delegate has no transfer-started signal, so an
  abort during transfer (before weight_sync) is not latched.
  """

  @property
  def serving_corrupted(self) -> bool:
    return self._serving_corrupted

  @property
  def has_uncommitted_mutation(self) -> bool:
    return self._uncommitted_mutation

  def _mark_serving_corrupted(self) -> None:
    self._serving_corrupted = True

  def __init__(
      self,
      *,
      worker_index: int = 0,
      server_id: str = "rollout",
      auto_h2d: bool = True,
      synchronizer: DestinationWeightSynchronizer | None = None,
  ):
    if not isinstance(auto_h2d, bool):
      raise TypeError(f"auto_h2d must be a bool, got {auto_h2d!r}")
    # TODO(tunix-dev): add a lock when enabling multiple samplers in one worker.
    # The bound sampler's `config` (a `RolloutConfig`) is the source of truth
    # for `partial_rollout` and `rollout_vllm_free_kv_cache_during_weight_sync`.
    self._sampler = None
    self._auto_h2d = auto_h2d

    # TODO(tunix-dev): Collapse `_synchronizers` to a single synchronizer once
    # multi-sampler-per-worker is ruled out.
    if synchronizer is None:
      synchronizer = raiden_synchronizer.RaidenSynchronizer(
          job_name=server_id,
          worker_index=worker_index,
          auto_h2d=auto_h2d,
          is_destination=True,
      )
    if not isinstance(synchronizer.h2d_mutates_in_place, bool):
      raise TypeError(
          "synchronizer.h2d_mutates_in_place must be a bool, got"
          f" {synchronizer.h2d_mutates_in_place!r}"
      )
    self._h2d_mutates_in_place: bool = synchronizer.h2d_mutates_in_place
    self._synchronizers: List[DestinationWeightSynchronizer] = [synchronizer]
    self._version = 0
    self._pending_version: int | None = None
    self._kv_cache_freed = False
    self._sync_lock = asyncio.Lock()
    self._tracker = weight_sync_coordinator.WorkerRoundTracker()
    self._uncommitted_mutation: bool = False
    self._serving_corrupted: bool = False

  def close(self) -> None:
    for sync in self._synchronizers:
      sync.close()

  def is_bounded(
      self,
  ) -> bool:
    """Returns whether every managed synchronizer exists and is bound."""
    return bool(self._synchronizers) and all(
        s.bound for s in self._synchronizers
    )

  async def bind_weight_sync(
      self,
      sync_request: Any = None,
      state: Any = None,
      sampler: Any = None,
      **kwargs,
  ) -> Any:
    """Binds destination-side transport resources for weight sync."""
    del sync_request, kwargs
    async with self._sync_lock:
      if sampler is not None:
        self._sampler = sampler

      for sync in self._synchronizers:
        # The state arrays never change, so one bind covers every round.
        if not sync.bound:
          sync.bind(state)

      return True

  async def get_weight_sync_metadata(self, **kwargs) -> Any:
    """Retrieves destination worker metadata for the sync coordinator."""
    del kwargs
    return [s.work_unit_metadata() for s in self._synchronizers]

  def _has_round(self, sync_request: Any) -> bool:
    extra = getattr(sync_request, "extra_config", None) or {}
    return extra.get("req_id") is not None

  async def pre_weight_sync(
      self, sync_request: datatypes.WeightSyncRequest, **kwargs
  ) -> Any:
    """Pre-sync phase hook executed before weight transfer begins."""
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Serving weights are corrupted from a previous failed or aborted"
            " weight install; cannot admit new round."
        )
      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "prepared"):
          return True

      if self._sampler is None:
        raise RuntimeError("Sampler is not available for weight sync")

      config = self._sampler.config
      if config.partial_rollout:
        pass
      elif config.rollout_vllm_free_kv_cache_during_weight_sync:
        self._sampler.delete_cache()
        self._kv_cache_freed = True
      else:
        # The KV pool stays allocated; only its stale prefix entries go.
        self._sampler.reset_prefix_cache()
      jax.effects_barrier()

      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "prepared")

      return True

  async def weight_sync(
      self, sync_request: datatypes.WeightSyncRequest, **kwargs
  ) -> Any:
    """Executes weight installation on device from host staging buffer."""
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Serving weights are corrupted from a previous failed or aborted"
            " weight install; cannot admit weight_sync."
        )
      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "h2d_done"):
          return (
              self._pending_version
              if self._pending_version is not None
              else self._version
          )

      if not self.is_bounded():
        raise RuntimeError("bind_weight_sync must run before weight_sync")
      uuid = None if self._auto_h2d else round_uuid(sync_request)
      if self._h2d_mutates_in_place:
        self._uncommitted_mutation = True
      on_h2d_error = (
          self._mark_serving_corrupted if self._h2d_mutates_in_place else None
      )
      h2d_kwargs: dict[str, Any] = {"sync_request": sync_request}
      if uuid is not None:
        h2d_kwargs["uuid"] = uuid
      for sync in self._synchronizers:
        # With auto_h2d=True, chunks install as they arrive and h2d() awaits
        # installation; with auto_h2d=False, transfer staged weights in host
        # DRAM and h2d(uuid=...) waits for that round's transfer before
        # copying to HBM.
        await _to_thread_uninterruptible(
            sync.h2d, on_error=on_h2d_error, **h2d_kwargs
        )
        if os.environ.get("VERIFY_WEIGHTS", "").lower() == "true":
          logging.info("destination checksums: %s", sync.checksums())
      self._pending_version = sync_request.policy_version

      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "h2d_done")

      return self._pending_version

  async def post_weight_sync(
      self, sync_request: datatypes.WeightSyncRequest, **kwargs
  ) -> Any:
    """Post-sync phase hook executed after weight installation completes."""
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Serving weights are corrupted from a previous failed or aborted"
            " weight install; cannot commit round."
        )
      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "committed"):
          return True

      if os.environ.get("VERIFY_WEIGHTS", "").lower() == "true":
        for sync in self._synchronizers:
          logging.info("raiden metrics: %s", sync.metrics())

      if self._sampler is None:
        raise RuntimeError("Sampler is not available for weight sync")

      self._uncommitted_mutation = True
      for sync in self._synchronizers:
        await _to_thread_uninterruptible(
            sync.apply_to_sampler,
            self._sampler,
            on_error=self._mark_serving_corrupted,
        )
      if self._kv_cache_freed:
        self._sampler.reinitialize_cache()
        self._kv_cache_freed = False
      else:
        self._sampler.refresh_state_leaves()
      self._version = sync_request.policy_version
      self._pending_version = None
      self._uncommitted_mutation = False

      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "committed")

      return True

  async def abort_weight_sync(
      self, sync_request: datatypes.WeightSyncRequest, **kwargs
  ) -> Any:
    """Safely handles abort of weight sync round."""
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Cannot abort weight sync after partial weight install failure;"
            " serving weights are corrupted."
        )
      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "aborted"):
          return False
      if self._uncommitted_mutation:
        self._serving_corrupted = True
        raise RuntimeError(
            "Cannot roll back uncommitted weight update when aborting round;"
            " serving weights may be partially overwritten."
        )
      for sync in self._synchronizers:
        sync.abort(sync_request)
      self._pending_version = None
      if self._kv_cache_freed and self._sampler is not None:
        self._sampler.reinitialize_cache()
        self._kv_cache_freed = False
      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "aborted")
      return True

  def get_weight_sync_status(self) -> Mapping[str, Any]:
    """Reports worker-side round status for coordinator recovery checks."""
    return self._tracker.report()
