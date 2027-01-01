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

"""Direct Raiden weight synchronization for the standalone RL driver.

Replaces the 3.4k-line multi-transport WeightSyncCoordinator with a ~170-line
fail-fast Raiden sync loop over Tunix's canonical `RaidenHandler`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import time
from typing import Any, Protocol

from absl import logging

from tunix.experimental.standalone_rl import rpc
from tunix.rl.common import datatypes
from tunix.rl.weight_sync import weight_sync


class WeightSyncTrainer(Protocol):
  """Minimal trainer surface needed for weight synchronization."""

  def prepare_weight_sync(self, *, sync_request: Any = None) -> Any:
    ...

  def release_weight_sync(self, *, sync_request: Any = None) -> Any:
    ...


class WeightSyncer(Protocol):
  """Interface implemented by `RaidenWeightSyncer` and `NoopWeightSyncer`."""

  async def bind_all(
      self,
  ) -> tuple[tuple[int, int] | None, dict[str, list[int]] | None]:
    ...

  async def sync(
      self,
      *,
      policy_version: int,
      min_retained_policy_version: int | None = None,
      source_prepared: asyncio.Event | None = None,
  ) -> float:
    ...

  def close(self) -> None:
    ...


class NoopWeightSyncer:
  """No-op weight syncer for `weight_sync.mode == 'none'` and unit tests."""

  def __init__(self, rollout_clients: Sequence[rpc.RpcClient]) -> None:
    self._clients = list(rollout_clients)

  async def bind_all(
      self,
  ) -> tuple[tuple[int, int] | None, dict[str, list[int]] | None]:
    infos = await asyncio.gather(
        *(client.call("health") for client in self._clients)
    )
    shape = infos[0]["routed_experts_shape"] if infos else None
    return shape, None

  async def sync(
      self,
      *,
      policy_version: int,
      min_retained_policy_version: int | None = None,
      source_prepared: asyncio.Event | None = None,
  ) -> float:
    del policy_version, min_retained_policy_version
    if source_prepared is not None:
      source_prepared.set()
    return 0.0

  def close(self) -> None:
    return


class RaidenWeightSyncer:
  """Direct fail-fast Raiden weight syncer using `RaidenHandler`."""

  def __init__(
      self,
      *,
      trainer: WeightSyncTrainer,
      rollout_clients: Sequence[rpc.RpcClient],
      run_on_trainer: Callable[[Callable[[], Any]], asyncio.Future[Any]],
      auto_h2d: bool = True,
      parallelism: int = 16,
      group_size: int = 128,
      handler: weight_sync.WeightSyncHandler | None = None,
  ) -> None:
    self._trainer = trainer
    self._clients = list(rollout_clients)
    self._run_on_trainer = run_on_trainer
    self._auto_h2d = auto_h2d
    if handler is None:
      from tunix.rl.weight_sync import raiden_handler  # pylint: disable=g-import-not-at-top

      options = raiden_handler.make_host_staged_transfer_options(
          parallelism=parallelism,
          group_size=group_size,
      )
      handler = raiden_handler.RaidenHandler(transfer_options=options)
    self._handler = handler
    self._registered_units: set[weight_sync.WorkUnitId] = set()
    self._dst_units: list[weight_sync.WorkUnitId] = []
    self._round = 0

  def _register_once(
      self, metadata_list: Sequence[weight_sync.WorkUnitMetadata]
  ) -> list[weight_sync.WorkUnitId]:
    units: list[weight_sync.WorkUnitId] = []
    for meta in metadata_list:
      if meta.unit not in self._registered_units:
        self._handler.register_work_unit(meta)
        self._registered_units.add(meta.unit)
      units.append(meta.unit)
    return units

  async def bind_all(
      self,
  ) -> tuple[tuple[int, int] | None, dict[str, list[int]] | None]:
    """Binds Raiden on every rollout pod and registers destination work units."""
    replies = await asyncio.gather(
        *(client.call("bind_weight_sync") for client in self._clients)
    )
    self._dst_units = []
    routed_shape: tuple[int, int] | None = None
    mesh_shapes: dict[str, list[int]] | None = None
    for reply in replies:
      dst_meta: Sequence[weight_sync.WorkUnitMetadata] = reply["metadata"]
      if not dst_meta:
        raise RuntimeError(
            f"Rollout worker {reply['worker_id']!r} returned empty Raiden"
            " metadata."
        )
      self._dst_units.extend(self._register_once(dst_meta))
      if routed_shape is None:
        routed_shape = reply["routed_experts_shape"]
      if mesh_shapes is None:
        mesh_shapes = reply["weight_mesh_shapes"]
    logging.info(
        "Bound Raiden across %d rollout pod(s) (%d dst work units).",
        len(self._clients),
        len(self._dst_units),
    )
    return routed_shape, mesh_shapes

  async def sync(
      self,
      *,
      policy_version: int,
      min_retained_policy_version: int | None = None,
      source_prepared: asyncio.Event | None = None,
  ) -> float:
    """Runs one end-to-end Raiden weight sync round and returns elapsed sec."""
    t0 = time.perf_counter()
    self._round += 1
    req_id = f"standalone_sync_{self._round}"
    uuid = self._round
    sync_req = datatypes.WeightSyncRequest(
        policy_version=policy_version,
        min_retained_policy_version=min_retained_policy_version,
        extra_config={"req_id": req_id, "uuid": uuid},
    )

    # 1. Stage trainer weights into host DRAM (D2H).
    src_meta: Sequence[weight_sync.WorkUnitMetadata] = (
        await self._run_on_trainer(
            lambda: self._trainer.prepare_weight_sync(sync_request=sync_req)
        )
    )
    if not src_meta:
      raise RuntimeError("Trainer prepare_weight_sync returned empty metadata.")
    src_units = self._register_once(src_meta)

    # Once host staging completes, an off-policy trainer can resume training
    # while Raiden ships host bytes to rollout pods.
    if source_prepared is not None:
      source_prepared.set()

    transfer_fut: asyncio.Future[weight_sync.TransferResult] | None = None
    try:
      # 2. Quiesce + transfer (order depends on auto_h2d).
      def _do_transfer() -> weight_sync.TransferResult:
        return self._handler.transfer(
            src_units,
            self._dst_units,
            req_id=req_id,
            generation=uuid,
        )

      if self._auto_h2d:
        await asyncio.gather(
            *(
                client.call("pre_weight_sync", sync_req)
                for client in self._clients
            )
        )
        transfer_fut = asyncio.ensure_future(asyncio.to_thread(_do_transfer))
        transfer_result = await asyncio.shield(transfer_fut)
      else:
        transfer_fut = asyncio.ensure_future(asyncio.to_thread(_do_transfer))
        transfer_result = await asyncio.shield(transfer_fut)
        await asyncio.gather(
            *(
                client.call("pre_weight_sync", sync_req)
                for client in self._clients
            )
        )
      if not transfer_result.success:
        raise RuntimeError(
            f"Raiden transfer failed for round {self._round}:"
            f" {transfer_result.message}"
        )

      # 3. Install weights on rollout TPUs (H2D) and publish/resume.
      await asyncio.gather(
          *(client.call("weight_sync", sync_req) for client in self._clients)
      )
      await asyncio.gather(
          *(
              client.call("post_weight_sync", sync_req)
              for client in self._clients
          )
      )
    finally:
      if transfer_fut is not None and not transfer_fut.done():
        await asyncio.gather(transfer_fut, return_exceptions=True)
      await asyncio.to_thread(
          lambda: self._trainer.release_weight_sync(sync_request=sync_req)
      )

    elapsed_s = time.perf_counter() - t0
    logging.info(
        "Weight sync round=%d policy_version=%d completed in %.2fs.",
        self._round,
        policy_version,
        elapsed_s,
    )
    return elapsed_s

  def close(self) -> None:
    self._handler.close()
