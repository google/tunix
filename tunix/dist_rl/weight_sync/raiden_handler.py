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

"""TPU Raiden implementation of the weight synchronization transport.

`RaidenHandler` is the orchestrator-facing facade. It accepts only the neutral
types in `weight_sync` and hides the Raiden controller, protos, future-driving
rules, and planner options behind `_RaidenTransport`.

The transport owns one controller for both sides of a transfer. Workers
register their endpoints and layouts; the controller plans the reshard and
instructs source workers to push directly to destination workers. No weight
bytes pass through the orchestrator.

The owned controller is called directly. `RaidenControllerClientFacade` is a
remote stub that serializes a proto and opens a network connection; using it
for an in-process controller would also hide planner arguments supported only
by `RaidenController.start_transfer`. The server remains necessary for remote
controller clients and a genuine peer controller.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import threading
from typing import Any, Optional, Sequence

from tunix.dist_rl.weight_sync import weight_sync

from tpu_sync.rpc import controller_service_pb2
from tpu_sync.rpc import raiden_controller
from tpu_sync.rpc import raiden_service_pb2


@dataclasses.dataclass(frozen=True)
class RaidenTransferOptions:
  """Raiden planner knobs that are constant for one deployment."""

  parallelism: Optional[int] = None
  expected_block_count: Optional[int] = None
  skip_d2h: bool = False
  skip_tiling: Optional[dict[int, bool]] = None
  group_size: int = 1

  def __post_init__(self) -> None:
    if self.parallelism is not None and self.parallelism <= 0:
      raise ValueError("parallelism must be positive when specified")
    if self.group_size <= 0:
      raise ValueError("group_size must be positive")
    if self.expected_block_count is not None and self.expected_block_count < 0:
      raise ValueError(
          "expected_block_count must be None (auto) or non-negative"
      )
    if self.skip_tiling is not None and any(
        layer_idx < 0 for layer_idx in self.skip_tiling
    ):
      raise ValueError("skip_tiling layer indices must be non-negative")
    if self.skip_d2h and self.skip_tiling is None:
      raise ValueError(
          "skip_d2h=True requires an explicit skip_tiling map describing"
          " the source staging format"
      )


def make_host_staged_transfer_options(
    parallelism: int = 16,
    group_size: int = 128,
    max_layers: int = 4096,
) -> RaidenTransferOptions:
  """Transfer options for host-staged (CPU) weight sources.

  The source has already staged logical bytes into host memory during
  `prepare_weight_sync` (`d2h`), so `skip_d2h=True` prevents the transfer
  phase from running a second device-to-host copy on temporary XLA buffers.
  The controller derives skip_tiling from slice geometry when none is
  given, marking aligned tensors as pre-tiled — but a host-staged source
  can only stage logical bytes, so the derived plan installs permuted
  data. An explicit all-False map keeps every tensor on the logical path.

  Args:
    parallelism: Number of concurrent transfer streams.
    group_size: Number of tensors the controller moves per group.
    max_layers: Upper bound for the skip_tiling map. Defaults to 4096 so deeper
      FP8 MoE models whose per-tensor layer indices exceed 2048 are still
      covered on Raiden planners that require explicit map entries; receivers
      drop indices past their own layer count.

  Returns:
    Options matching the validated e2e run and the pathways benchmark
    client.

  Raises:
    TypeError: If `max_layers` is a bool or not an `int`.
    ValueError: If `max_layers` is not positive.
  """
  if isinstance(max_layers, bool) or not isinstance(max_layers, int):
    raise TypeError(f"max_layers must be an int, got {max_layers!r}.")
  if max_layers <= 0:
    raise ValueError(f"max_layers must be a positive int, got {max_layers}.")
  return RaidenTransferOptions(
      parallelism=parallelism,
      group_size=group_size,
      skip_d2h=True,
      skip_tiling={i: False for i in range(max_layers)},
  )


class _RaidenTransport:
  """Private Raiden controller, registration, and transfer implementation."""

  def __init__(
      self,
      port: int = 0,
      advertised_address: Optional[str] = None,
      loopback_address: Optional[str] = None,
      name_resolver: Optional[raiden_controller.NameResolver] = None,
      transfer_parallelism: Optional[int] = None,
      transfer_uuid: int = 1,
      transfer_options: Optional[RaidenTransferOptions] = None,
  ):
    """Starts the controller and its listener.

    Args:
      port: TCP port for the controller. Zero lets the kernel choose one.
      advertised_address: Address remote clients or a peer controller dial.
      loopback_address: This controller's same-host spelling, used to reject a
        self-addressed peer. Defaults to IPv6 loopback because a listener may
        be IPv6-only.
      name_resolver: Resolver for outbound worker control-plane calls.
      transfer_parallelism: Convenience default for transport parallelism.
      transfer_uuid: Default transfer generation.
      transfer_options: Raiden planner configuration. Mutually exclusive with
        `transfer_parallelism`.
    """
    if transfer_parallelism is not None and transfer_parallelism <= 0:
      raise ValueError("transfer_parallelism must be positive when specified")
    if transfer_uuid <= 0:
      raise ValueError("transfer_uuid must be positive")
    if transfer_options is not None and transfer_parallelism is not None:
      raise ValueError(
          "set transfer parallelism either through transfer_options or"
          " transfer_parallelism, not both"
      )
    worker_rpc_client = None
    if name_resolver is not None:
      worker_rpc_client = raiden_controller.WeightSyncWorkerRpcClient(
          name_resolver=name_resolver
      )
    self._controller = raiden_controller.RaidenController(
        port=port, worker_rpc_client=worker_rpc_client
    )
    self._server = raiden_controller.RaidenControllerServer(self._controller)
    self._port = self._server.start()
    self._loopback_address = (
        loopback_address or f"[::1]:{self._port}"
    )
    self._advertised_address = advertised_address or self._loopback_address
    self._transfer_options = transfer_options or RaidenTransferOptions(
        parallelism=transfer_parallelism
    )
    self._transfer_uuid = transfer_uuid
    # Maps each registered work unit to its declared `auto_h2d` flag so
    # transfer failures know whether destinations staged to host DRAM
    # (`auto_h2d is False`) or may have mutated live HBM in place.
    self._registered: dict[weight_sync.WorkUnitId, Optional[bool]] = {}
    self._registered_lock = threading.Lock()
    self._request_lock = threading.Lock()
    self._request_uuids: dict[str, int] = {}
    self._req_counter = 0

  @property
  def transfers_from_staged_copy(self) -> bool:
    """Whether transfers send the host copy the source staged, as staged.

    Needs `skip_d2h`, and no layer planned with `skip_tiling=True`: the source
    stages logical bytes, so such a layer is staged again from the device
    during the transfer.
    """
    options = self._transfer_options
    return options.skip_d2h and not any((options.skip_tiling or {}).values())

  @property
  def port(self) -> int:
    """Port the controller listens on."""
    return self._port

  @property
  def loopback_address(self) -> str:
    """This controller's same-host address. Nothing dials it by default."""
    return self._loopback_address

  @property
  def advertised_address(self) -> str:
    """Address remote controller clients or a peer controller should dial."""
    return self._advertised_address

  @property
  def registered_units(self) -> frozenset[weight_sync.WorkUnitId]:
    """Neutral work-unit ids currently registered with the controller."""
    with self._registered_lock:
      return frozenset(self._registered)

  @staticmethod
  def _to_raiden_id(unit: weight_sync.WorkUnitId) -> Any:
    return raiden_controller.RaidenId(
        job_name=unit.job_name,
        job_replica_id=unit.job_replica_id,
        data_name=unit.data_name,
        data_replica_idx=unit.data_replica_idx,
    )

  @staticmethod
  def _to_variable_proto(tensor: weight_sync.TensorMetadata) -> Any:
    """Converts a TensorMetadata object to a VariableMetadataProto."""
    return raiden_service_pb2.VariableMetadataProto(
        name=tensor.name,
        shape=list(tensor.shape),
        mesh_shape=list(tensor.mesh_shape),
        layout=list(tensor.layout),
        item_size=tensor.item_size,
        layer_idx=tensor.layer_idx,
        sharding_spec=list(tensor.sharding_spec),
        global_shard_indices=list(tensor.global_shard_indices),
    )

  def register_work_unit(self, metadata: weight_sync.WorkUnitMetadata) -> None:
    """Registers a work unit and its shard addresses with the controller."""
    if not metadata.shards:
      raise ValueError(
          f"work unit {metadata.unit} registered without any data-plane"
          " address; the synchronizer must be constructed before registration"
          " so its assigned ports are known"
      )
    self._validate_metadata(metadata)
    self._controller.register_work_unit(
        unit=self._to_raiden_id(metadata.unit),
        shards=list(metadata.shards),
        control_plane_rpc_address=metadata.control_plane_rpc_address or None,
        mesh_shape=metadata.mesh_shape,
        layout=metadata.layout,
        global_shape=metadata.global_shape,
        itemsize=metadata.item_size,
        mesh_axes=list(metadata.mesh_axes) if metadata.mesh_axes else None,
        variables=(
            [self._to_variable_proto(tensor) for tensor in metadata.variables]
            if metadata.variables
            else None
        ),
    )
    with self._registered_lock:
      self._registered[metadata.unit] = metadata.auto_h2d

  @staticmethod
  def _validate_metadata(metadata: weight_sync.WorkUnitMetadata) -> None:
    """Rejects manifests current Raiden cannot interpret unambiguously."""
    if not metadata.variables:
      return
    if not metadata.mesh_shape or not metadata.mesh_axes:
      raise ValueError(
          f"work unit {metadata.unit}: variables require the physical"
          " mesh_shape and mesh_axes"
      )
    if len(metadata.mesh_shape) != len(metadata.mesh_axes):
      raise ValueError(
          f"work unit {metadata.unit}: physical mesh_shape"
          f" {metadata.mesh_shape} and mesh_axes {metadata.mesh_axes} must"
          " have the same rank"
      )
    if len(set(metadata.mesh_axes)) != len(metadata.mesh_axes):
      raise ValueError(f"work unit {metadata.unit}: mesh_axes must be unique")
    physical_axes = dict(zip(metadata.mesh_axes, metadata.mesh_shape))
    keys: set[tuple[str, int]] = set()
    for tensor in metadata.variables:
      if not tensor.sharding_spec:
        raise ValueError(
            f"work unit {metadata.unit}: variable {tensor.name!r} must"
            " provide sharding_spec"
        )
      key = (tensor.name, tensor.layer_idx)
      if key in keys:
        raise ValueError(
            f"work unit {metadata.unit}: duplicate variable/layer {key}"
        )
      keys.add(key)
      for dim, axis in enumerate(tensor.sharding_spec):
        logical_size = tensor.mesh_shape[dim]
        if not axis:
          if logical_size != 1:
            raise ValueError(
                f"work unit {metadata.unit}: replicated dimension {dim}"
                f" of {tensor.name!r} must have logical mesh size 1, got"
                f" {logical_size}"
            )
          continue
        # A dimension may be sharded over the product of several axes, which
        # the wire form spells comma-joined; the controller splits it the same
        # way to fold the sub-axis coordinates into one tensor coordinate.
        sub_axes = axis.split(",")
        unknown = [a for a in sub_axes if a not in physical_axes]
        if unknown:
          raise ValueError(
              f"work unit {metadata.unit}: variable {tensor.name!r} names"
              f" unknown mesh axis {axis!r}"
          )
        physical_size = math.prod(physical_axes[a] for a in sub_axes)
        if logical_size != physical_size:
          raise ValueError(
              f"work unit {metadata.unit}: variable {tensor.name!r} maps axis"
              f" {axis!r} to logical size {logical_size}, but the physical"
              f" mesh has size {physical_size}"
          )

  def transfer(
      self,
      src_units: Sequence[weight_sync.WorkUnitId],
      dst_units: Sequence[weight_sync.WorkUnitId],
      req_id: Optional[str] = None,
      generation: Optional[int] = None,
      expected_block_count: Optional[int] = None,
      parallelism: Optional[int] = None,
      skip_d2h: Optional[bool] = None,
      skip_tiling: Optional[dict[int, bool]] = None,
      group_size: Optional[int] = None,
      **kwargs: Any,
  ) -> weight_sync.TransferResult:
    """Moves weights between registered neutral work-unit ids."""
    with self._registered_lock:
      missing = [
          unit
          for unit in (*src_units, *dst_units)
          if unit not in self._registered
      ]
      if missing:
        in_place_dsts = ()
      else:
        in_place_dsts = tuple(
            unit
            for unit in dst_units
            if self._registered[unit] is None or self._registered[unit]
        )
    if missing:
      raise ValueError(f"transfer requested for unregistered units: {missing}")

    options = self._transfer_options
    if expected_block_count is None:
      expected_block_count = options.expected_block_count
    resolved_uuid = self._transfer_uuid if generation is None else generation
    if resolved_uuid <= 0:
      raise ValueError(f"uuid must be positive, got {resolved_uuid}")
    resolved_options = RaidenTransferOptions(
        parallelism=options.parallelism if parallelism is None else parallelism,
        expected_block_count=expected_block_count,
        skip_d2h=options.skip_d2h if skip_d2h is None else skip_d2h,
        skip_tiling=(
            dict(options.skip_tiling)
            if skip_tiling is None and options.skip_tiling is not None
            else skip_tiling
        ),
        group_size=options.group_size if group_size is None else group_size,
    )

    try:
      asyncio.get_running_loop()
    except RuntimeError:
      pass
    else:
      raise RuntimeError(
          "RaidenHandler.transfer is blocking; call it from an executor"
      )

    kwargs.setdefault("use_block_chunks", True)
    kwargs.setdefault("dst_mem_type", raiden_controller.RaidenMemoryType.DRAM)
    kwargs.setdefault("is_sender", True)
    for key in ("src_controller_address", "dst_controller_address"):
      address = kwargs.get(key)
      if address and address in (
          self._advertised_address,
          self._loopback_address,
      ):
        raise ValueError(
            f"transfer {req_id}: {key}={address!r} is this handler's own"
            " controller; a self-addressed peer deadlocks the transfer."
            " Omit it for single-controller deployments."
        )

    resolved_block_count = resolved_options.expected_block_count or 0
    if kwargs["use_block_chunks"] and resolved_block_count == 0:
      logging.info(
          "transfer %s: expected_block_count auto; deferring to the"
          " controller's schedule-derived count",
          req_id,
      )

    loop = asyncio.new_event_loop()
    try:
      with self._request_lock:
        if req_id is None:
          while True:
            self._req_counter += 1
            candidate = f"wsync-{self._req_counter}"
            if candidate not in self._request_uuids:
              req_id = candidate
              break
        assert req_id is not None
        previous_uuid = self._request_uuids.get(req_id)
        if previous_uuid is not None and previous_uuid != resolved_uuid:
          raise ValueError(
              f"transfer {req_id!r} is already bound to uuid"
              f" {previous_uuid}, not {resolved_uuid}"
          )
        self._request_uuids[req_id] = resolved_uuid
        try:
          future = self._controller.start_transfer(
              src_units=[self._to_raiden_id(unit) for unit in src_units],
              dst_units=[self._to_raiden_id(unit) for unit in dst_units],
              req_id=req_id,
              expected_block_count=resolved_block_count,
              parallelism=resolved_options.parallelism,
              skip_d2h=resolved_options.skip_d2h,
              skip_tiling=resolved_options.skip_tiling,
              group_size=resolved_options.group_size,
              uuid=resolved_uuid,
              **kwargs,
          )
        except (RuntimeError, TimeoutError) as error:
          return weight_sync.TransferResult(
              req_id=req_id, success=False, message=str(error)
          )

      return self._resolve_transfer_result(loop, future, req_id, in_place_dsts)
    finally:
      loop.close()

  def _drive_future(
      self,
      loop: asyncio.AbstractEventLoop,
      future: raiden_controller.RaidenFuture,
  ) -> Optional[BaseException]:
    """Drives or awaits a transfer future, returning any non-shutdown error."""
    try:
      if future.try_start():
        loop.run_until_complete(future.wait())
      else:
        future.wait_threadsafe()
    except (KeyboardInterrupt, SystemExit):
      raise
    except BaseException as error:  # pylint: disable=broad-exception-caught
      return error
    return None

  def _resolve_transfer_result(
      self,
      loop: asyncio.AbstractEventLoop,
      future: raiden_controller.RaidenFuture,
      req_id: str,
      in_place_dsts: tuple[weight_sync.WorkUnitId, ...],
  ) -> weight_sync.TransferResult:
    """Drives a transfer future and maps terminal status to a neutral result.

    `RaidenFuture.wait()` records `Exception` failures on the future (causing
    `get_transfer_status(req_id)` to report `STATUS_FAILED`) and then re-raises
    them; `wait_threadsafe()` blocks until the driver finishes (any exception
    from a non-driver waiter is handled defensively). Querying
    `get_transfer_status(req_id)` even when driving raises lets host-staged
    transfers (`auto_h2d=False` on every destination) report a known failure,
    while destinations that may have mutated live HBM in place (`auto_h2d` is
    `True` or `None`) fail closed with `TransferOutcomeUnknownError`.

    Args:
      loop: Private event loop used to drive `future.wait()` when this caller
        wins `future.try_start()`.
      future: Controller transfer future returned by `start_transfer()`.
      req_id: Transfer request ID used to query `get_transfer_status()`.
      in_place_dsts: Destination units whose registered `auto_h2d` is not
        `False`.

    Returns:
      `TransferResult(success=True)` on `STATUS_COMPLETED` or
      `TransferResult(success=False)` on controller-confirmed `STATUS_FAILED`
      when every destination registered `auto_h2d=False`.

    Raises:
      TransferOutcomeUnknownError: If the final status cannot be observed, is
        non-terminal, disagrees with an exception raised while driving the
        future, or confirms `STATUS_FAILED` for any non-host-staged destination.
    """
    wait_error = self._drive_future(loop, future)
    try:
      status = self._controller.get_transfer_status(req_id)
    except (KeyboardInterrupt, SystemExit):
      raise
    except BaseException as error:  # pylint: disable=broad-exception-caught
      detail = (
          f" (wait error: {wait_error!r})" if wait_error is not None else ""
      )
      raise weight_sync.TransferOutcomeUnknownError(
          f"transfer {req_id}: the controller future or final status could"
          f" not be observed{detail}; the transfer may still be running"
      ) from error

    completed = (
        controller_service_pb2.GetTransferStatusResponse.STATUS_COMPLETED
    )
    failed = controller_service_pb2.GetTransferStatusResponse.STATUS_FAILED
    if status == failed:
      if in_place_dsts:
        raise weight_sync.TransferOutcomeUnknownError(
            f"transfer {req_id}: controller reported STATUS_FAILED with"
            f" non-host-staged destination(s) {list(in_place_dsts)}; live"
            " serving weights may be partially overwritten"
        ) from wait_error
      if wait_error is None:
        return weight_sync.TransferResult(
            req_id=req_id,
            success=False,
            message="transfer reported STATUS_FAILED",
        )
      logging.warning("transfer %s: STATUS_FAILED", req_id, exc_info=wait_error)
      detail = str(wait_error) or repr(wait_error)
      return weight_sync.TransferResult(
          req_id=req_id,
          success=False,
          message=f"transfer reported STATUS_FAILED: {detail}",
      )
    if wait_error is not None:
      # A non-Exception BaseException (such as asyncio.CancelledError) is not
      # recorded on RaidenFuture, so status can read STATUS_COMPLETED (or
      # STATUS_NOT_STARTED / STATUS_IN_PROGRESS if pruned/replaced). Failing
      # closed as outcome-unknown is safer than reporting success.
      raise weight_sync.TransferOutcomeUnknownError(
          f"transfer {req_id}: the controller future raised while status was"
          f" {status}; the transfer may still be running"
      ) from wait_error
    if status == completed:
      return weight_sync.TransferResult(req_id=req_id, success=True)
    raise weight_sync.TransferOutcomeUnknownError(
        f"transfer {req_id}: controller reported non-terminal status"
        f" {status} after its future resolved"
    )

  def close(self) -> None:
    self._server.stop()


class RaidenHandler(weight_sync.WeightSyncHandler):
  """Orchestrator-facing facade for the private TPU Raiden transport.

  The public surface accepts and returns the transport-neutral values from
  `weight_sync`. Controller objects, Raiden protos, request futures, and raw
  transfer statuses remain inside `_RaidenTransport`.
  """

  def __init__(
      self,
      port: int = 0,
      advertised_address: Optional[str] = None,
      loopback_address: Optional[str] = None,
      name_resolver: Optional[raiden_controller.NameResolver] = None,
      transfer_parallelism: Optional[int] = None,
      transfer_uuid: int = 1,
      transfer_options: Optional[RaidenTransferOptions] = None,
  ):
    """Starts the private transport and its controller listener.

    Args:
      port: TCP port for the controller. Zero lets the kernel choose one.
      advertised_address: Address remote clients or a peer controller dial.
      loopback_address: This controller's same-host spelling, used to reject a
        self-addressed peer. Defaults to IPv6 loopback because a listener may
        be IPv6-only.
      name_resolver: Resolver for outbound worker control-plane calls.
      transfer_parallelism: Convenience default for transport parallelism.
      transfer_uuid: Default transfer generation.
      transfer_options: Raiden planner configuration. Mutually exclusive with
        `transfer_parallelism`.
    """
    self._transport = _RaidenTransport(
        port=port,
        advertised_address=advertised_address,
        loopback_address=loopback_address,
        name_resolver=name_resolver,
        transfer_parallelism=transfer_parallelism,
        transfer_uuid=transfer_uuid,
        transfer_options=transfer_options,
    )

  @property
  def port(self) -> int:
    """Port the controller listens on."""
    return self._transport.port

  @property
  def loopback_address(self) -> str:
    """This controller's same-host address. Nothing dials it by default."""
    return self._transport.loopback_address

  @property
  def advertised_address(self) -> str:
    """Address remote controller clients or a peer controller should dial."""
    return self._transport.advertised_address

  @property
  def registered_units(self) -> frozenset[weight_sync.WorkUnitId]:
    """Neutral work-unit ids currently registered with the controller."""
    return self._transport.registered_units

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    """Transport mode reported for coordinator telemetry."""
    return weight_sync.WeightSyncMode.RAIDEN

  @property
  def transfers_from_staged_copy(self) -> bool:
    """True when the configured transfer never reads the source's device.

    Reflects the handler's `transfer_options`; a per-call override passed to
    `transfer` is not visible here.
    """
    return self._transport.transfers_from_staged_copy

  def register_work_unit(self, metadata: weight_sync.WorkUnitMetadata) -> None:
    self._transport.register_work_unit(metadata)

  def transfer(
      self,
      src_units: Sequence[weight_sync.WorkUnitId],
      dst_units: Sequence[weight_sync.WorkUnitId],
      req_id: Optional[str] = None,
      generation: Optional[int] = None,
      expected_block_count: Optional[int] = None,
      parallelism: Optional[int] = None,
      skip_d2h: Optional[bool] = None,
      skip_tiling: Optional[dict[int, bool]] = None,
      group_size: Optional[int] = None,
      **kwargs: Any,
  ) -> weight_sync.TransferResult:
    """Moves weights between registered neutral work-unit ids."""
    return self._transport.transfer(
        src_units=src_units,
        dst_units=dst_units,
        req_id=req_id,
        generation=generation,
        expected_block_count=expected_block_count,
        parallelism=parallelism,
        skip_d2h=skip_d2h,
        skip_tiling=skip_tiling,
        group_size=group_size,
        **kwargs,
    )

  def close(self) -> None:
    self._transport.close()
