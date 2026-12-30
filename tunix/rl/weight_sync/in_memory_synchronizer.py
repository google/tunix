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

"""In-process ICI weight sync for trainer and rollout workers sharing a process."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, Protocol

import jax
from tunix.rl.common import datatypes
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator


class ParamUpdatableSampler(Protocol):
  """Minimal sampler interface required by `InMemoryDestinationDelegate`."""

  def update_params(
      self,
      updated_weights: Any,
      *,
      filter_types: tuple[type[Any], ...] | None = None,
  ) -> None:
    ...


_bound_weights: Any = None


class InMemorySourceSynchronizer:
  """Trainer-side weight sync source exposing live HBM arrays in-process."""

  stages_native_weights: bool = True

  def __init__(self, *, worker_id: str = "trainer") -> None:
    self._worker_id = worker_id

  def bind(self, state: Any) -> None:
    global _bound_weights
    _bound_weights = state

  def unbind(self) -> None:
    """No-op: live arrays stay visible until `release()` after sync."""

  def d2h(
      self,
      sync_request: datatypes.WeightSyncRequest | None = None,
  ) -> None:
    """No-op: weights remain on device in HBM for ICI reshard."""
    del sync_request
    if _bound_weights is None:
      raise RuntimeError("bind() must be called before d2h().")

  def work_unit_metadata(self) -> weight_sync.WorkUnitMetadata:
    return weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId(
            job_name=self._worker_id,
            job_replica_id=str(jax.process_index()),
        ),
        transport_mode=weight_sync.WeightSyncMode.IN_MEMORY.value,
    )

  def release(
      self,
      sync_request: datatypes.WeightSyncRequest | None = None,
  ) -> None:
    del sync_request
    global _bound_weights
    _bound_weights = None

  def metrics(self) -> dict[str, float]:
    return {}

  def checksums(self) -> dict[str, float]:
    return {}

  def close(self) -> None:
    self.release()


class InMemoryDestinationDelegate:
  """Rollout-side delegate applying live HBM arrays in-place over ICI."""

  def __init__(
      self,
      *,
      sampler: ParamUpdatableSampler,
      server_id: str = "rollout",
  ) -> None:
    self._server_id = server_id
    self._sampler = sampler
    self._closed = False
    self._has_uncommitted_mutation = False
    self._serving_corrupted = False
    self._last_committed_version = 0
    self._pending_version: int | None = None
    self._tracker = weight_sync_coordinator.WorkerRoundTracker()
    self._sync_lock = asyncio.Lock()

  @property
  def serving_corrupted(self) -> bool:
    return self._serving_corrupted

  @property
  def has_uncommitted_mutation(self) -> bool:
    return self._has_uncommitted_mutation

  def is_bounded(self) -> bool:
    return not self._closed

  def close(self) -> None:
    self._closed = True

  @staticmethod
  def _has_round(sync_request: datatypes.WeightSyncRequest) -> bool:
    return sync_request.extra_config.get("req_id") is not None

  async def get_weight_sync_metadata(
      self, **kwargs: Any
  ) -> list[weight_sync.WorkUnitMetadata]:
    del kwargs
    return [
        weight_sync.WorkUnitMetadata(
            unit=weight_sync.WorkUnitId(
                job_name=self._server_id,
                job_replica_id=str(jax.process_index()),
            ),
            transport_mode=weight_sync.WeightSyncMode.IN_MEMORY.value,
        )
    ]

  async def bind_weight_sync(
      self,
      *,
      sampler: ParamUpdatableSampler | None = None,
      **kwargs: Any,
  ) -> bool:
    del kwargs
    async with self._sync_lock:
      if self._closed:
        raise RuntimeError("InMemoryDestinationDelegate is closed.")
      if sampler is not None:
        self._sampler = sampler
      return True

  async def pre_weight_sync(
      self,
      sync_request: datatypes.WeightSyncRequest,
      **kwargs: Any,
  ) -> bool:
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Serving weights are corrupted from a previous failed or aborted"
            " weight install; cannot admit new round."
        )

      if self._closed:
        raise RuntimeError("InMemoryDestinationDelegate is closed.")

      if _bound_weights is None:
        raise ValueError("No bound weights available for in-memory sync.")

      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "prepared"):
          return True

      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "prepared")

      return True

  async def weight_sync(
      self,
      sync_request: datatypes.WeightSyncRequest,
      **kwargs: Any,
  ) -> int | None:
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Serving weights are corrupted from a previous failed or aborted"
            " weight install; cannot admit weight_sync."
        )

      if self._closed:
        raise RuntimeError("InMemoryDestinationDelegate is closed.")

      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "h2d_done"):
          return (
              self._pending_version
              if self._pending_version is not None
              else self._last_committed_version
          )

      weights = _bound_weights
      if weights is None:
        raise ValueError("No bound weights available for in-memory sync.")

      self._has_uncommitted_mutation = True
      task = asyncio.ensure_future(
          asyncio.to_thread(self._sampler.update_params, weights)
      )

      cancelled_exc: asyncio.CancelledError | None = None
      try:
        while not task.done():
          try:
            await asyncio.shield(task)
          except asyncio.CancelledError as exc:
            cancelled_exc = exc
        task.result()
      except BaseException:
        self._serving_corrupted = True
        if cancelled_exc is not None:
          raise cancelled_exc
        raise

      if cancelled_exc is not None:
        self._serving_corrupted = True
        raise cancelled_exc

      self._pending_version = sync_request.policy_version
      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "h2d_done")

      return sync_request.policy_version

  async def post_weight_sync(
      self,
      sync_request: datatypes.WeightSyncRequest,
      **kwargs: Any,
  ) -> bool:
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Serving weights are corrupted from a previous failed or aborted"
            " weight install; cannot commit round."
        )

      if self._closed:
        raise RuntimeError("InMemoryDestinationDelegate is closed.")

      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "committed"):
          return True

      self._has_uncommitted_mutation = False
      self._last_committed_version = sync_request.policy_version
      self._pending_version = None

      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "committed")

      return True

  async def abort_weight_sync(
      self,
      sync_request: datatypes.WeightSyncRequest,
      **kwargs: Any,
  ) -> bool:
    del kwargs
    async with self._sync_lock:
      if self._serving_corrupted:
        raise RuntimeError(
            "Cannot abort weight sync after partial weight install failure;"
            " serving weights are corrupted."
        )

      if self._closed:
        raise RuntimeError("InMemoryDestinationDelegate is closed.")

      if self._has_round(sync_request):
        if not self._tracker.admit(sync_request, "aborted"):
          return False

      if self._has_uncommitted_mutation:
        self._serving_corrupted = True
        raise RuntimeError(
            "Cannot roll back uncommitted in-place weight update when aborting"
            " round; serving weights may be partially overwritten."
        )

      self._pending_version = None
      if self._has_round(sync_request):
        self._tracker.complete(sync_request, "aborted")

      return True

  def get_weight_sync_status(self) -> Mapping[str, Any]:
    return {
        **self._tracker.report(),
        "transport": weight_sync.WeightSyncMode.IN_MEMORY.value,
        "bound": not self._closed,
        "last_committed_version": self._last_committed_version,
        "serving_corrupted": self._serving_corrupted,
    }
