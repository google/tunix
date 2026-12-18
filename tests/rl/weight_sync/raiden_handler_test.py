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

"""Unit tests for the Raiden weight sync handler.

The Raiden controller and its listener are mocked out, so this needs no TPU
and no network. Under test is the handler's contract: what it forwards to the
controller, what it advertises, how it drives a transfer future, and how it
reports transfer outcomes.

The controller mock is `autospec`ed, which is load-bearing rather than
stylistic: the handler calls the controller directly now, so a kwarg the real
`RaidenController` would reject has to fail here too.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import threading
from typing import Any, Optional
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.rl.weight_sync import delta_round_policy
from tunix.rl.weight_sync import raiden_handler
from tunix.rl.weight_sync import weight_sync


WorkUnitId = weight_sync.WorkUnitId

SRC = WorkUnitId(
    job_name="trainer", job_replica_id="0", data_name="weights",
    data_replica_idx=3,
)
DST = WorkUnitId(
    job_name="sampler", job_replica_id="0", data_name="weights",
    data_replica_idx=4,
)
RAIDEN_SRC = raiden_handler.raiden_controller.RaidenId(
    "trainer", "0", "weights", 3
)
RAIDEN_DST = raiden_handler.raiden_controller.RaidenId(
    "sampler", "0", "weights", 4
)


def make_metadata(
    unit: WorkUnitId,
    shards: tuple[str, ...] = ("10.0.0.1:20000",),
    variables: tuple[weight_sync.TensorMetadata, ...] = (),
    **overrides: Any,
) -> weight_sync.WorkUnitMetadata:
  fields: dict[str, Any] = dict(
      unit=unit,
      shards=shards,
      control_plane_rpc_address="10.0.0.1:20001",
      global_shape=(1024, 1024),
      mesh_shape=(4, 1),
      layout=(1, 0),
      item_size=4,
      variables=variables,
  )
  if variables:
    fields["mesh_axes"] = ("x", "y")
  fields.update(overrides)
  return weight_sync.WorkUnitMetadata(**fields)


class _FakeFuture:
  """Stands in for `RaidenFuture` and records how it was driven.

  A real `start_transfer` only builds the coroutine; whoever wins `try_start`
  has to run it, and `wait_threadsafe` alone would block forever because the
  event it waits on is set inside `wait`. Recording which path ran is how the
  tests pin that down.
  """

  def __init__(
      self,
      already_started: bool = False,
      exc: Optional[BaseException] = None,
      wait_threadsafe_exc: Optional[BaseException] = None,
  ):
    self._started = already_started
    self._exc = exc
    self._wait_threadsafe_exc = wait_threadsafe_exc
    self.waited_async = False
    self.waited_threadsafe = False

  def try_start(self) -> bool:
    if self._started:
      return False
    self._started = True
    return True

  async def wait(self) -> None:
    self.waited_async = True
    if self._exc:
      raise self._exc

  def wait_threadsafe(self, timeout: Optional[float] = None) -> None:
    del timeout
    self.waited_threadsafe = True
    if self._wait_threadsafe_exc:
      raise self._wait_threadsafe_exc

  def exception(self) -> Optional[Exception]:
    return self._exc if isinstance(self._exc, Exception) else None


class RaidenHandlerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    controller_patch = mock.patch.object(
        raiden_handler.raiden_controller, "RaidenController", autospec=True
    )
    server_patch = mock.patch.object(
        raiden_handler.raiden_controller, "RaidenControllerServer", autospec=True
    )
    rpc_client_patch = mock.patch.object(
        raiden_handler.raiden_controller,
        "WeightSyncWorkerRpcClient",
        autospec=True,
    )
    self.controller_cls = self.enter_context(controller_patch)
    self.server_cls = self.enter_context(server_patch)
    self.rpc_client_cls = self.enter_context(rpc_client_patch)

    self.server_cls.return_value.start.return_value = 15000
    self.controller = self.controller_cls.return_value
    self.controller.worker_rpc_client = mock.MagicMock()

    # A fresh future per call, kept so a test can assert which way it was
    # driven. `start_transfer` returning a bare Mock would not do: the
    # handler awaits `wait()`, and a Mock is not awaitable.
    self.futures: list[_FakeFuture] = []

    def _new_future(*args: Any, **kwargs: Any) -> _FakeFuture:
      del args, kwargs
      future = _FakeFuture()
      self.futures.append(future)
      return future

    self.controller.start_transfer.side_effect = _new_future
    # `transfer` verifies completion after the future resolves; without this
    # the mock's default return compares unequal and success is False.
    self.controller.get_transfer_status.return_value = (
        raiden_handler.controller_service_pb2.GetTransferStatusResponse.STATUS_COMPLETED
    )

    self.handler = raiden_handler.RaidenHandler(port=0)

  # ------------------------------------------------------------- addresses

  def test_mode_reports_raiden(self):
    self.assertIs(self.handler.mode, weight_sync.WeightSyncMode.RAIDEN)

  def test_loopback_address_uses_ipv6(self):
    # 127.0.0.1 would be wrong even though nothing dials this: the listener
    # can come up IPv6-only (its IPV6_V6ONLY setsockopt is wrapped in a
    # swallowing try/except), so the v4 spelling is not an alias for this
    # controller and would not be recognized as a self-addressed peer.
    self.assertEqual(self.handler.loopback_address, "[::1]:15000")

  def test_advertised_address_defaults_to_the_loopback_address(self):
    self.assertEqual(self.handler.advertised_address, "[::1]:15000")

  def test_explicit_advertised_address_is_kept_separate(self):
    handler = raiden_handler.RaidenHandler(
        port=0, advertised_address="controller-a.example:10019"
    )
    # Remote controller callers use the advertised name; the loopback spelling
    # stays as a second alias for the self-peer check.
    self.assertEqual(
        handler.advertised_address, "controller-a.example:10019"
    )
    self.assertEqual(handler.loopback_address, "[::1]:15000")

  def test_no_client_stub_is_constructed(self):
    # The handler owns the controller object, so reaching it through
    # RaidenControllerClientFacade would serialize a proto and open a TCP
    # connection to our own listener to call something already in hand.
    with mock.patch.object(
        raiden_handler.raiden_controller,
        "RaidenControllerClientFacade",
        autospec=True,
    ) as facade_cls:
      raiden_handler.RaidenHandler(port=0)
    facade_cls.assert_not_called()

  def test_transfer_never_defaults_controller_peer_addresses(self):
    # The controller treats a non-empty destination controller address as a
    # REMOTE peer and synchronously RPCs it; defaulting it to our own
    # address self-deadlocks coordinate_transfer (same req_id, circular
    # future wait, 300s facade timeout). Single-controller transfers must
    # carry NO peer addresses.
    handler = raiden_handler.RaidenHandler(
        port=0, advertised_address="controller-a.example:10019"
    )
    handler.register_work_unit(make_metadata(SRC))
    handler.register_work_unit(make_metadata(DST))

    handler.transfer(src_units=[SRC], dst_units=[DST], expected_block_count=4)

    kwargs = self.controller.start_transfer.call_args.kwargs
    self.assertNotIn("src_controller_address", kwargs)
    self.assertNotIn("dst_controller_address", kwargs)

  def test_transfer_rejects_self_addressed_controller_peer(self):
    handler = raiden_handler.RaidenHandler(
        port=0, advertised_address="controller-a.example:10019"
    )
    handler.register_work_unit(make_metadata(SRC))
    handler.register_work_unit(make_metadata(DST))

    with self.assertRaisesRegex(ValueError, "deadlock"):
      handler.transfer(
          src_units=[SRC],
          dst_units=[DST],
          expected_block_count=4,
          dst_controller_address="controller-a.example:10019",
      )
    self.controller.start_transfer.assert_not_called()

  def test_transfer_passes_a_genuinely_remote_controller_peer_through(self):
    # Dual-controller topologies pass the OTHER controller's address; that
    # must flow to the wire untouched.
    handler = raiden_handler.RaidenHandler(
        port=0, advertised_address="controller-a.example:10019"
    )
    handler.register_work_unit(make_metadata(SRC))
    handler.register_work_unit(make_metadata(DST))

    handler.transfer(
        src_units=[SRC],
        dst_units=[DST],
        expected_block_count=4,
        dst_controller_address="controller-b.example:10019",
    )

    kwargs = self.controller.start_transfer.call_args.kwargs
    self.assertEqual(
        kwargs["dst_controller_address"],
        "controller-b.example:10019",
    )

  def test_start_transfer_timeout_before_future_is_known_failure(self):
    # Direct start_transfer only plans and returns a lazy future. Before that
    # future exists no worker push has started, so this is a known failure.
    self._register_both()
    self.controller.start_transfer.side_effect = TimeoutError("recv timeout")

    result = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertFalse(result.success)
    self.assertIn("recv timeout", result.message)

  def test_resolver_reaches_the_controllers_outbound_client(self):
    # The facade resolving names is not enough: the controller itself makes
    # outbound calls to worker control-plane addresses through its
    # WeightSyncWorkerRpcClient, and that client needs the resolver too.
    resolver = object()
    self.rpc_client_cls.reset_mock()
    raiden_handler.RaidenHandler(port=0, name_resolver=resolver)

    self.rpc_client_cls.assert_called_once_with(name_resolver=resolver)
    self.assertIs(
        self.controller_cls.call_args.kwargs["worker_rpc_client"],
        self.rpc_client_cls.return_value,
    )

  def test_no_resolver_means_no_worker_rpc_client_override(self):
    self.assertIsNone(
        self.controller_cls.call_args.kwargs["worker_rpc_client"]
    )

  # ---------------------------------------------------------- registration

  def test_facade_hides_the_raiden_native_surface(self):
    self.assertIsInstance(self.handler, weight_sync.WeightSyncHandler)
    self.assertFalse(hasattr(self.handler, "_controller"))
    self.assertFalse(hasattr(self.handler, "registered_metadata"))
    self.assertFalse(hasattr(self.handler, "transfer_status"))

  def test_register_forwards_every_proto_field(self):
    self.handler.register_work_unit(make_metadata(SRC))

    self.controller.register_work_unit.assert_called_once()
    self.controller.attach_host.assert_not_called()
    kwargs = self.controller.register_work_unit.call_args.kwargs
    self.assertEqual(kwargs["unit"], RAIDEN_SRC)
    self.assertEqual(kwargs["shards"], ["10.0.0.1:20000"])
    self.assertEqual(kwargs["control_plane_rpc_address"], "10.0.0.1:20001")
    self.assertEqual(kwargs["global_shape"], (1024, 1024))
    self.assertEqual(kwargs["mesh_shape"], (4, 1))
    self.assertEqual(kwargs["layout"], (1, 0))
    self.assertEqual(kwargs["itemsize"], 4)
    self.assertIn(SRC, self.handler.registered_units)

  def test_register_multi_host_calls_public_attach_host_for_each_host(self):
    multi_unit = WorkUnitId(
        job_name="trainer",
        job_replica_id="",
        data_name="weights",
        data_replica_idx=3,
    )
    host0 = weight_sync.HostDescriptor(
        job_replica_id="0",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=("10.0.0.1:8000", "10.0.0.1:8000"),
    )
    host1 = weight_sync.HostDescriptor(
        job_replica_id="1",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=("10.0.0.2:8000", "10.0.0.2:8000"),
    )
    tensor = weight_sync.TensorMetadata(
        name="layer0",
        shape=(16, 8),
        mesh_shape=(2, 2),
        layout=(1, 0),
        item_size=4,
        sharding_spec=("fsdp", "tp"),
        global_shard_indices=(0, 1, 2, 3),
    )
    meta = weight_sync.WorkUnitMetadata(
        unit=multi_unit,
        shards=host0.shards + host1.shards,
        control_plane_rpc_address="10.0.0.1:9000,10.0.0.2:9000",
        mesh_shape=(2, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(tensor,),
        host_descriptors=(host0, host1),
    )

    self.handler.register_work_unit(meta)

    self.controller.register_work_unit.assert_called_once()
    reg_kwargs = self.controller.register_work_unit.call_args.kwargs
    self.assertEqual(
        reg_kwargs["unit"],
        raiden_handler.raiden_controller.RaidenId("trainer", "", "weights", 3),
    )
    self.assertEqual(reg_kwargs["shards"], list(host0.shards + host1.shards))
    self.assertEqual(
        reg_kwargs["control_plane_rpc_address"],
        "10.0.0.1:9000,10.0.0.2:9000",
    )
    self.assertEqual(
        self.controller.attach_host.call_args_list,
        [
            mock.call(
                unit=raiden_handler.raiden_controller.RaidenId(
                    "trainer", "0", "weights", 3
                ),
                control_address="10.0.0.1:9000",
                shards=["10.0.0.1:8000", "10.0.0.1:8000"],
            ),
            mock.call(
                unit=raiden_handler.raiden_controller.RaidenId(
                    "trainer", "1", "weights", 3
                ),
                control_address="10.0.0.2:9000",
                shards=["10.0.0.2:8000", "10.0.0.2:8000"],
            ),
        ],
    )
    self.assertIn(multi_unit, self.handler.registered_units)

    # Identical re-registration is deduplicated (no extra controller calls).
    self.handler.register_work_unit(meta)
    self.controller.register_work_unit.assert_called_once()
    self.assertEqual(self.controller.attach_host.call_count, 2)

    # Updated host port triggers fresh register_work_unit + attach_host calls.
    updated_host1 = dataclasses.replace(
        host1, control_plane_rpc_address="10.0.0.2:9001"
    )
    updated_meta = dataclasses.replace(
        meta,
        control_plane_rpc_address="10.0.0.1:9000,10.0.0.2:9001",
        host_descriptors=(host0, updated_host1),
    )
    self.handler.register_work_unit(updated_meta)
    self.assertEqual(self.controller.register_work_unit.call_count, 2)
    self.assertEqual(self.controller.attach_host.call_count, 4)
    self.assertEqual(
        self.controller.attach_host.call_args_list[-1],
        mock.call(
            unit=raiden_handler.raiden_controller.RaidenId(
                "trainer", "1", "weights", 3
            ),
            control_address="10.0.0.2:9001",
            shards=["10.0.0.2:8000", "10.0.0.2:8000"],
        ),
    )

  def test_register_multi_host_clears_entity_when_host_descriptors_change(self):
    multi_unit = WorkUnitId(
        job_name="trainer",
        job_replica_id="",
        data_name="weights",
        data_replica_idx=3,
    )
    raiden_unit = raiden_handler.raiden_controller.RaidenId(
        "trainer", "", "weights", 3
    )
    host0 = weight_sync.HostDescriptor(
        job_replica_id="0",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=("10.0.0.1:8000", "10.0.0.1:8001"),
    )
    host1 = weight_sync.HostDescriptor(
        job_replica_id="1",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=("10.0.0.2:8000", "10.0.0.2:8001"),
    )
    meta = make_metadata(
        multi_unit,
        shards=host0.shards + host1.shards,
        control_plane_rpc_address="10.0.0.1:9000,10.0.0.2:9000",
        host_descriptors=(host0, host1),
    )

    # Initial and identical registrations do not clear existing entity hosts.
    self.handler.register_work_unit(meta)
    self.handler.register_work_unit(meta)
    self.controller.get_entity.assert_not_called()

    # Changing host_descriptors clears prior host entries before re-registering.
    entity = self.controller.get_entity.return_value
    relabelled = dataclasses.replace(
        meta,
        host_descriptors=(
            dataclasses.replace(host0, job_replica_id="2"),
            dataclasses.replace(host1, job_replica_id="3"),
        ),
    )
    self.handler.register_work_unit(relabelled)
    self.controller.get_entity.assert_called_once_with(raiden_unit)
    entity.unregister_host_endpoints.assert_called_once_with()

    # If re-registration fails after clearing entity hosts, the stale cache
    # entry is evicted so re-registering the prior metadata is not skipped.
    self.controller.register_work_unit.side_effect = RuntimeError("boom")
    with self.assertRaisesRegex(RuntimeError, "boom"):
      self.handler.register_work_unit(meta)
    self.controller.register_work_unit.side_effect = None
    calls_before_retry = self.controller.register_work_unit.call_count
    self.handler.register_work_unit(relabelled)
    self.assertEqual(
        self.controller.register_work_unit.call_count, calls_before_retry + 1
    )

  def test_register_multi_host_attach_failure_evicts_cached_metadata(self):
    multi_unit = WorkUnitId(
        job_name="trainer",
        job_replica_id="",
        data_name="weights",
        data_replica_idx=3,
    )
    host0 = weight_sync.HostDescriptor(
        job_replica_id="0",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=("10.0.0.1:8000", "10.0.0.1:8001"),
    )
    host1 = weight_sync.HostDescriptor(
        job_replica_id="1",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=("10.0.0.2:8000", "10.0.0.2:8001"),
    )
    full_var = weight_sync.TensorMetadata(
        name="layer0",
        shape=(16, 8),
        mesh_shape=(2, 2),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("fsdp", "tp"),
        global_shard_indices=(0, 1, 2, 3),
    )
    delta_var = weight_sync.patch_tensor_metadata(
        full_var, segment_words=40, layer_idx=1, patch_capacity=16
    )
    full_meta = weight_sync.WorkUnitMetadata(
        unit=multi_unit,
        shards=host0.shards + host1.shards,
        control_plane_rpc_address="10.0.0.1:9000,10.0.0.2:9000",
        mesh_shape=(2, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(full_var,),
        host_descriptors=(host0, host1),
    )
    delta_meta = dataclasses.replace(full_meta, variables=(delta_var,))

    self.handler.register_work_unit(full_meta)
    self.assertEqual(self.controller.register_work_unit.call_count, 1)
    self.assertEqual(self.controller.attach_host.call_count, 2)

    # Re-registration with unchanged host_descriptors (full -> delta) succeeds
    # in controller.register_work_unit and host0 attach, then fails on host1.
    self.controller.attach_host.side_effect = [None, RuntimeError("host1 down")]
    with self.assertRaisesRegex(RuntimeError, "host1 down"):
      self.handler.register_work_unit(delta_meta)

    # Repeating full_meta must NOT hit the stale dedup cache entry.
    self.controller.attach_host.side_effect = None
    self.handler.register_work_unit(full_meta)
    self.assertEqual(self.controller.register_work_unit.call_count, 3)
    self.assertEqual(self.controller.attach_host.call_count, 6)

  def test_register_multi_host_validates_host_descriptors(self):
    logical_unit = WorkUnitId(job_name="trainer", job_replica_id="")
    host0 = weight_sync.HostDescriptor("0", "10.0.0.1:9000", ("10.0.0.1:8000",))
    host1 = weight_sync.HostDescriptor("1", "10.0.0.2:9000", ("10.0.0.2:8000",))

    with self.assertRaisesRegex(ValueError, "empty job_replica_id"):
      self.handler.register_work_unit(
          make_metadata(
              SRC,
              shards=("10.0.0.1:8000", "10.0.0.2:8000"),
              host_descriptors=(host0, host1),
          )
      )

    with self.assertRaisesRegex(ValueError, "non-empty control_plane_rpc"):
      self.handler.register_work_unit(
          make_metadata(
              logical_unit,
              shards=("10.0.0.1:8000", "10.0.0.2:8000"),
              host_descriptors=(
                  host0,
                  weight_sync.HostDescriptor("1", "  ", ("10.0.0.2:8000",)),
              ),
          )
      )

    with self.assertRaisesRegex(ValueError, "duplicate control_plane_rpc"):
      self.handler.register_work_unit(
          make_metadata(
              logical_unit,
              shards=("10.0.0.1:8000", "10.0.0.2:8000"),
              host_descriptors=(
                  host0,
                  weight_sync.HostDescriptor(
                      "1", "10.0.0.1:9000", ("10.0.0.2:8000",)
                  ),
              ),
          )
      )

    with self.assertRaisesRegex(ValueError, "overlapping data-plane shards"):
      self.handler.register_work_unit(
          make_metadata(
              logical_unit,
              shards=("10.0.0.1:8000", "10.0.0.1:8000"),
              host_descriptors=(
                  host0,
                  weight_sync.HostDescriptor(
                      "1", "10.0.0.2:9000", ("10.0.0.1:8000",)
                  ),
              ),
          )
      )

    with self.assertRaisesRegex(ValueError, "replica sort order"):
      self.handler.register_work_unit(
          make_metadata(
              logical_unit,
              shards=("10.0.0.2:8000", "10.0.0.1:8000"),
              host_descriptors=(host1, host0),
          )
      )

    # Numeric replica ordering puts "2" before "10" (not lexicographic).
    host2 = weight_sync.HostDescriptor("2", "10.0.0.1:9000", ("10.0.0.1:8000",))
    host10 = weight_sync.HostDescriptor(
        "10", "10.0.0.2:9000", ("10.0.0.2:8000",)
    )
    with self.assertRaisesRegex(ValueError, "replica sort order"):
      self.handler.register_work_unit(
          make_metadata(
              logical_unit,
              shards=("10.0.0.2:8000", "10.0.0.1:8000"),
              host_descriptors=(host10, host2),
          )
      )

    self.controller.register_work_unit.assert_not_called()
    self.controller.attach_host.assert_not_called()

    self.handler.register_work_unit(
        make_metadata(
            logical_unit,
            shards=("10.0.0.1:8000", "10.0.0.2:8000"),
            host_descriptors=(host2, host10),
        )
    )
    self.controller.register_work_unit.assert_called_once()
    self.assertEqual(self.controller.attach_host.call_count, 2)

  def test_register_forwards_global_shard_indices(self):
    tensor = weight_sync.TensorMetadata(
        name="layer0",
        shape=(1024, 1024),
        mesh_shape=(4, 1),
        layout=(1, 0),
        item_size=4,
        sharding_spec=("x", ""),
        global_shard_indices=(0, 2),
    )
    self.handler.register_work_unit(make_metadata(SRC, variables=(tensor,)))

    self.controller.register_work_unit.assert_called_once()
    kwargs = self.controller.register_work_unit.call_args.kwargs
    vars_passed = kwargs["variables"]
    self.assertLen(vars_passed, 1)
    self.assertEqual(list(vars_passed[0].global_shard_indices), [0, 2])

  def test_register_rejects_a_unit_without_a_data_address(self):
    # The synchronizer assigns ports on construction; registering beforehand
    # would publish an address that does not exist yet.
    with self.assertRaisesRegex(ValueError, "data-plane address"):
      self.handler.register_work_unit(make_metadata(SRC, shards=()))
    self.controller.register_work_unit.assert_not_called()

  def test_reregistering_a_unit_replaces_rather_than_accumulates(self):
    self.handler.register_work_unit(make_metadata(SRC))
    self.handler.register_work_unit(
        make_metadata(SRC, shards=("10.0.0.1:20099",))
    )
    self.assertEqual(self.handler.registered_units, frozenset({SRC}))

  def test_variables_manifest_is_converted_to_protos(self):
    variables = (
        weight_sync.TensorMetadata(
            name="layer_0", shape=(8, 4), mesh_shape=(1, 1), layout=(1, 0),
            item_size=4, layer_idx=0, sharding_spec=("", ""),
        ),
        weight_sync.TensorMetadata(
            name="layer_1", shape=(8, 4), mesh_shape=(1, 1), layout=(1, 0),
            item_size=4, layer_idx=1, sharding_spec=("", ""),
        ),
    )
    self.handler.register_work_unit(make_metadata(SRC, variables=variables))

    sent = self.controller.register_work_unit.call_args.kwargs["variables"]
    self.assertEqual([v.name for v in sent], ["layer_0", "layer_1"])
    self.assertEqual([v.layer_idx for v in sent], [0, 1])

  def test_mesh_axes_are_forwarded(self):
    # Without mesh_axes (and a variable's sharding_spec) the controller falls
    # back to inferring the host axis from mesh dimension SIZES, which is
    # ambiguous whenever two dimensions match and reports the miss as a log
    # warning rather than an error.
    self.handler.register_work_unit(
        make_metadata(SRC, mesh_axes=("fsdp", "tp"))
    )

    kwargs = self.controller.register_work_unit.call_args.kwargs
    self.assertEqual(kwargs["mesh_axes"], ["fsdp", "tp"])

  def test_absent_mesh_axes_send_none_rather_than_an_empty_list(self):
    self.handler.register_work_unit(make_metadata(SRC))
    self.assertIsNone(
        self.controller.register_work_unit.call_args.kwargs["mesh_axes"]
    )

  def test_pool_reshard_fields_are_never_sent(self):
    # The controller requires pool_manifest, layout_fingerprint, page_tokens,
    # transfer_parallelism and transfer_rank together or not at all. Weight
    # sync does byte-span reshard, so sending any of them can only produce a
    # registration that raises.
    self.handler.register_work_unit(make_metadata(SRC))

    kwargs = self.controller.register_work_unit.call_args.kwargs
    for field in (
        "pool_manifest",
        "layout_fingerprint",
        "page_tokens",
        "transfer_parallelism",
        "transfer_rank",
    ):
      self.assertNotIn(field, kwargs)

  def test_sharding_spec_reaches_the_variable_proto(self):
    variables = (
        weight_sync.TensorMetadata(
            # Raiden uses -1 for a replicated layout dimension; this is a
            # supported partial layout, not an invalid permutation.
            name="w", shape=(8, 4), mesh_shape=(1, 1), layout=(-1, 0),
            item_size=4, sharding_spec=("", "y"),
        ),
    )
    self.handler.register_work_unit(make_metadata(SRC, variables=variables))

    sent = self.controller.register_work_unit.call_args.kwargs["variables"]
    self.assertEqual(sent[0].sharding_spec, ["", "y"])
    self.assertEqual(sent[0].layout, [-1, 0])

  def test_variables_require_explicit_mesh_axes_and_sharding_spec(self):
    variable = weight_sync.TensorMetadata(
        name="w", shape=(8, 4), mesh_shape=(1, 1), layout=(1, 0),
        item_size=4,
    )

    with self.assertRaisesRegex(ValueError, "mesh_shape and mesh_axes"):
      self.handler.register_work_unit(
          make_metadata(SRC, variables=(variable,), mesh_axes=None)
      )
    with self.assertRaisesRegex(ValueError, "provide sharding_spec"):
      self.handler.register_work_unit(
          make_metadata(SRC, variables=(variable,))
      )

  def test_variable_axis_sizes_must_match_physical_mesh(self):
    variable = weight_sync.TensorMetadata(
        name="w", shape=(8, 4), mesh_shape=(1, 2), layout=(1, 0),
        item_size=4, sharding_spec=("", "y"),
    )

    with self.assertRaisesRegex(ValueError, "physical mesh has size 1"):
      self.handler.register_work_unit(
          make_metadata(SRC, variables=(variable,))
      )

  def test_variable_composite_product_mesh_axes_validation(self):
    # Physical mesh: fsdp=2, tp=2 (total product 4)
    variable = weight_sync.TensorMetadata(
        name="w",
        shape=(8, 4),
        mesh_shape=(4, 1),
        layout=(1, 0),
        item_size=4,
        sharding_spec=("fsdp,tp", ""),
    )
    meta = make_metadata(
        SRC,
        mesh_shape=(2, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(variable,),
    )
    # Should validate and register successfully
    self.handler.register_work_unit(meta)
    self.assertIn(SRC, self.handler.registered_units)

  def test_variable_composite_product_mesh_axes_failure_cases(self):
    # Unknown sub-axis in composite axis
    var_unknown = weight_sync.TensorMetadata(
        name="w",
        shape=(8, 4),
        mesh_shape=(4, 1),
        layout=(1, 0),
        item_size=4,
        sharding_spec=("fsdp,nonexistent", ""),
    )
    meta_unknown = make_metadata(
        SRC,
        mesh_shape=(2, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(var_unknown,),
    )
    with self.assertRaisesRegex(ValueError, "unknown mesh axis"):
      self.handler.register_work_unit(meta_unknown)

    # Size mismatch between logical size (8) and composite physical size (2*2=4)
    var_mismatch = weight_sync.TensorMetadata(
        name="w",
        shape=(8, 4),
        mesh_shape=(8, 1),
        layout=(1, 0),
        item_size=4,
        sharding_spec=("fsdp,tp", ""),
    )
    meta_mismatch = make_metadata(
        SRC,
        mesh_shape=(2, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(var_mismatch,),
    )
    with self.assertRaisesRegex(ValueError, "physical mesh has size 4"):
      self.handler.register_work_unit(meta_mismatch)

  def test_no_variables_sends_none_rather_than_an_empty_list(self):
    self.handler.register_work_unit(make_metadata(SRC))
    self.assertIsNone(
        self.controller.register_work_unit.call_args.kwargs["variables"]
    )

  # -------------------------------------------------------------- transfer

  def _register_both(self):
    self.handler.register_work_unit(make_metadata(SRC))
    self.handler.register_work_unit(make_metadata(DST))

  def test_transfer_passes_units_and_expected_block_count(self):
    self._register_both()

    result = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertTrue(result.success)
    kwargs = self.controller.start_transfer.call_args.kwargs
    self.assertEqual(kwargs["src_units"], [RAIDEN_SRC])
    self.assertEqual(kwargs["dst_units"], [RAIDEN_DST])
    self.assertEqual(kwargs["expected_block_count"], 4)

  def test_caller_uuid_overrides_the_handler_default(self):
    self._register_both()

    self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4, generation=77
    )

    kwargs = self.controller.start_transfer.call_args.kwargs
    self.assertEqual(kwargs["uuid"], 77)

  def test_status_lookup_is_keyed_on_req_id_alone(self):
    # The controller's active-task table is keyed on req_id, so a uuid
    # argument here would imply a scoping that does not exist.
    self._register_both()

    result = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4, generation=77
    )

    self.controller.get_transfer_status.assert_called_once_with(result.req_id)

  def test_zero_expected_block_count_defers_to_the_controller(self):
    # 0 is not an error: the controller's direct-schedule path derives the
    # per-destination push count from its own schedule, which is the only
    # authoritative source. The 0 must reach the controller untouched.
    self._register_both()

    self.handler.transfer(src_units=[SRC], dst_units=[DST])

    kwargs = self.controller.start_transfer.call_args.kwargs
    self.assertEqual(kwargs["expected_block_count"], 0)

  def test_negative_expected_block_count_is_refused(self):
    self._register_both()

    with self.assertRaisesRegex(ValueError, "expected_block_count"):
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=-1
      )
    self.controller.start_transfer.assert_not_called()

  def test_transfer_refuses_unregistered_units(self):
    self.handler.register_work_unit(make_metadata(SRC))
    with self.assertRaisesRegex(ValueError, "unregistered"):
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=4
      )
    self.controller.start_transfer.assert_not_called()

  def test_transfer_ids_are_unique_per_call(self):
    self._register_both()

    first = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )
    second = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertNotEqual(first.req_id, second.req_id)

  def test_caller_supplied_transfer_id_is_honoured(self):
    self._register_both()

    result = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], req_id="step-7",
        expected_block_count=4,
    )

    self.assertEqual(result.req_id, "step-7")

  def test_req_id_cannot_be_reused_with_a_different_uuid(self):
    self._register_both()
    self.handler.transfer(
        src_units=[SRC], dst_units=[DST], req_id="step-7", generation=7,
        expected_block_count=4,
    )

    with self.assertRaisesRegex(ValueError, "already bound to uuid 7"):
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], req_id="step-7", generation=8,
          expected_block_count=4,
      )

  def test_auto_req_id_skips_a_caller_reserved_name(self):
    self._register_both()
    self.handler.transfer(
        src_units=[SRC], dst_units=[DST], req_id="wsync-1",
        expected_block_count=4,
    )

    result = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertEqual(result.req_id, "wsync-2")

  def test_transport_failure_is_reported_not_raised(self):
    self._register_both()
    self.controller.start_transfer.side_effect = RuntimeError(
        "Timeout (300.0s) failed to connect"
    )

    result = self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertFalse(result.success)
    self.assertIn("Timeout", result.message)

  def test_the_transfer_future_is_actually_driven(self):
    # `start_transfer` only builds the coroutine. Whoever wins try_start has
    # to run it; waiting without running would block forever, because the
    # event wait_threadsafe blocks on is set inside wait().
    self._register_both()

    self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertLen(self.futures, 1)
    self.assertTrue(self.futures[0].waited_async)
    self.assertFalse(self.futures[0].waited_threadsafe)

  def test_a_future_someone_else_started_is_waited_on_not_driven(self):
    # Driving a coroutine a second time would re-run the transfer.
    self._register_both()
    already_running = _FakeFuture(already_started=True)
    self.controller.start_transfer.side_effect = None
    self.controller.start_transfer.return_value = already_running

    self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertTrue(already_running.waited_threadsafe)
    self.assertFalse(already_running.waited_async)

  def test_exception_driving_a_created_future_is_outcome_unknown(self):
    self._register_both()
    wait_err = RuntimeError("worker reset after push")
    future = _FakeFuture(exc=wait_err)
    self.controller.start_transfer.side_effect = None
    self.controller.start_transfer.return_value = future

    with self.assertRaisesRegex(
        weight_sync.TransferOutcomeUnknownError,
        "controller future or final status",
    ) as ctx:
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=4
      )
    self.assertIs(ctx.exception.__cause__, wait_err)

  def test_exception_waiting_on_another_driver_is_outcome_unknown(self):
    self._register_both()
    wait_err = RuntimeError("driver disappeared")
    future = _FakeFuture(already_started=True, wait_threadsafe_exc=wait_err)
    self.controller.start_transfer.side_effect = None
    self.controller.start_transfer.return_value = future

    with self.assertRaisesRegex(
        weight_sync.TransferOutcomeUnknownError,
        "controller future or final status",
    ) as ctx:
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=4
      )
    self.assertIs(ctx.exception.__cause__, wait_err)

  def test_final_status_query_failure_is_outcome_unknown(self):
    self._register_both()
    status_err = RuntimeError("status channel reset")
    self.controller.get_transfer_status.side_effect = status_err

    with self.assertRaisesRegex(
        weight_sync.TransferOutcomeUnknownError,
        "controller future or final status",
    ) as ctx:
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=4
      )
    self.assertIs(ctx.exception.__cause__, status_err)

  def test_loop_creation_failure_happens_before_future_is_requested(self):
    self._register_both()

    with mock.patch.object(
        raiden_handler.asyncio,
        "new_event_loop",
        side_effect=RuntimeError("cannot allocate loop"),
    ):
      with self.assertRaisesRegex(RuntimeError, "cannot allocate loop"):
        self.handler.transfer(
            src_units=[SRC], dst_units=[DST], expected_block_count=4
        )

    self.controller.start_transfer.assert_not_called()

  def test_parallelism_is_passed_to_the_transfer(self):
    # It belongs on start_transfer, not on the work-unit registration, where
    # it would be read as pool-reshard metadata.
    handler = raiden_handler.RaidenHandler(port=0, transfer_parallelism=8)
    handler.register_work_unit(make_metadata(SRC))
    handler.register_work_unit(make_metadata(DST))

    handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    self.assertEqual(
        self.controller.start_transfer.call_args.kwargs["parallelism"], 8
    )

  def test_handler_owned_options_reach_raiden_without_the_coordinator(self):
    handler = raiden_handler.RaidenHandler(
        port=0,
        transfer_options=raiden_handler.RaidenTransferOptions(
            parallelism=3,
            expected_block_count=7,
            skip_d2h=True,
            skip_tiling={0: True},
            group_size=2,
        ),
    )
    handler.register_work_unit(make_metadata(SRC))
    handler.register_work_unit(make_metadata(DST))

    handler.transfer(src_units=[SRC], dst_units=[DST])

    kwargs = self.controller.start_transfer.call_args.kwargs
    self.assertEqual(kwargs["parallelism"], 3)
    self.assertEqual(kwargs["expected_block_count"], 7)
    self.assertTrue(kwargs["skip_d2h"])
    self.assertEqual(kwargs["skip_tiling"], {0: True})
    self.assertEqual(kwargs["group_size"], 2)

  def test_per_call_parallelism_overrides_handler_default(self):
    handler = raiden_handler.RaidenHandler(port=0, transfer_parallelism=8)
    handler.register_work_unit(make_metadata(SRC))
    handler.register_work_unit(make_metadata(DST))

    handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4,
        parallelism=3,
    )

    self.assertEqual(
        self.controller.start_transfer.call_args.kwargs["parallelism"], 3
    )

  def test_d2h_and_tiling_knobs_default_to_controller_inference(self):
    # skip_tiling=None asks the controller to infer the map; it is not the
    # same as an explicitly empty map. group_size 1 gives every layer its own
    # routing key.
    self._register_both()

    self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4
    )

    kwargs = self.controller.start_transfer.call_args.kwargs
    self.assertFalse(kwargs["skip_d2h"])
    self.assertIsNone(kwargs["skip_tiling"])
    self.assertEqual(kwargs["group_size"], 1)

  def test_a_source_with_a_staging_contract_can_skip_controller_d2h(self):
    # This is safe only when source staging and tiling format are explicit.
    self._register_both()

    self.handler.transfer(
        src_units=[SRC],
        dst_units=[DST],
        expected_block_count=4,
        skip_d2h=True,
        skip_tiling={0: True},
    )

    self.assertTrue(
        self.controller.start_transfer.call_args.kwargs["skip_d2h"]
    )
    self.assertEqual(
        self.controller.start_transfer.call_args.kwargs["skip_tiling"],
        {0: True},
    )

  def test_skip_d2h_without_an_explicit_tiling_contract_is_rejected(self):
    self._register_both()

    with self.assertRaisesRegex(ValueError, "explicit skip_tiling"):
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=4,
          skip_d2h=True,
      )

    self.controller.start_transfer.assert_not_called()

  def test_explicit_empty_skip_tiling_map_is_forwarded(self):
    self._register_both()

    self.handler.transfer(
        src_units=[SRC], dst_units=[DST], expected_block_count=4,
        skip_tiling={},
    )

    self.assertEqual(
        self.controller.start_transfer.call_args.kwargs["skip_tiling"], {}
    )

  def test_transfers_from_staged_copy_needs_skip_d2h_and_no_pretiled_layer(self):
    staged = raiden_handler.RaidenHandler(
        transfer_options=raiden_handler.make_host_staged_transfer_options()
    )
    self.addCleanup(staged.close)
    # A layer planned as pre-tiled is staged again from the device mid-transfer.
    restaged = raiden_handler.RaidenHandler(
        transfer_options=raiden_handler.RaidenTransferOptions(
            skip_d2h=True, skip_tiling={0: False, 1: True}
        )
    )
    self.addCleanup(restaged.close)

    self.assertFalse(self.handler.transfers_from_staged_copy)
    self.assertTrue(staged.transfers_from_staged_copy)
    self.assertFalse(restaged.transfers_from_staged_copy)

  def test_make_host_staged_transfer_options_sets_skip_d2h_and_logical_tiling(
      self,
  ):
    options = raiden_handler.make_host_staged_transfer_options(
        parallelism=8, group_size=64, max_layers=4
    )

    self.assertEqual(options.parallelism, 8)
    self.assertEqual(options.group_size, 64)
    self.assertTrue(options.skip_d2h)
    self.assertEqual(
        options.skip_tiling, {0: False, 1: False, 2: False, 3: False}
    )

  def test_make_host_staged_transfer_options_defaults_to_4096_layers(self):
    options = raiden_handler.make_host_staged_transfer_options()
    self.assertEqual(options.skip_tiling, dict.fromkeys(range(4096), False))

  def test_make_host_staged_transfer_options_rejects_invalid_max_layers(self):
    for bad_max_layers, exc_type, pattern in (
        (0, ValueError, "max_layers must be a positive int"),
        (-1, ValueError, "max_layers must be a positive int"),
        (False, TypeError, "max_layers must be an int"),
        (True, TypeError, "max_layers must be an int"),
        ("4096", TypeError, "max_layers must be an int"),
    ):
      with self.subTest(max_layers=bad_max_layers):
        with self.assertRaisesRegex(exc_type, pattern):
          raiden_handler.make_host_staged_transfer_options(
              max_layers=bad_max_layers  # type: ignore[arg-type]
          )

  def test_incomplete_status_is_outcome_unknown(self):
    self._register_both()
    self.controller.get_transfer_status.return_value = (
        raiden_handler.controller_service_pb2.GetTransferStatusResponse.STATUS_IN_PROGRESS
    )

    with self.assertRaisesRegex(
        weight_sync.TransferOutcomeUnknownError,
        "non-terminal status",
    ) as ctx:
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=4
      )
    self.assertIsNone(ctx.exception.__cause__)

  @parameterized.named_parameters(
      dict(
          testcase_name="host_staged_auto_h2d_false",
          dst_modes=(False,),
          already_started=False,
          with_future_exc=False,
      ),
      dict(
          testcase_name="streaming_auto_h2d_true",
          dst_modes=(True,),
          already_started=False,
          with_future_exc=False,
      ),
      dict(
          testcase_name="default_auto_h2d_none",
          dst_modes=(None,),
          already_started=False,
          with_future_exc=False,
      ),
      dict(
          testcase_name="mixed_false_and_true",
          dst_modes=(False, True),
          already_started=False,
          with_future_exc=False,
      ),
      dict(
          testcase_name="non_driver_wait_threadsafe_with_cause",
          dst_modes=(False,),
          already_started=True,
          with_future_exc=True,
      ),
      dict(
          testcase_name="non_driver_wait_threadsafe_without_cause",
          dst_modes=(False,),
          already_started=True,
          with_future_exc=False,
      ),
  )
  def test_status_failed_is_outcome_unknown(
      self,
      dst_modes: tuple[Optional[bool], ...],
      already_started: bool,
      with_future_exc: bool,
  ):
    dst2 = WorkUnitId(
        job_name="sampler",
        job_replica_id="1",
        data_name="weights",
        data_replica_idx=5,
    )
    self.handler.register_work_unit(make_metadata(SRC))
    dst_units = [DST] if len(dst_modes) == 1 else [DST, dst2]
    for unit, auto_h2d in zip(dst_units, dst_modes, strict=True):
      self.handler.register_work_unit(make_metadata(unit, auto_h2d=auto_h2d))
    driver_exc = (
        RuntimeError("driver saw dead peer") if with_future_exc else None
    )
    future = _FakeFuture(already_started=already_started, exc=driver_exc)
    self.controller.start_transfer.side_effect = None
    self.controller.start_transfer.return_value = future
    self.controller.get_transfer_status.return_value = (
        raiden_handler.controller_service_pb2.GetTransferStatusResponse.STATUS_FAILED
    )

    with self.assertRaisesRegex(
        weight_sync.TransferOutcomeUnknownError,
        "STATUS_FAILED",
    ) as ctx:
      self.handler.transfer(
          src_units=[SRC], dst_units=dst_units, expected_block_count=4
      )
    self.assertIs(ctx.exception.__cause__, driver_exc)
    self.assertEqual(future.waited_threadsafe, already_started)
    self.assertEqual(future.waited_async, not already_started)

  @parameterized.named_parameters(
      dict(
          testcase_name="wait_keyboard_interrupt",
          phase="wait",
          exc_cls=KeyboardInterrupt,
      ),
      dict(
          testcase_name="wait_system_exit",
          phase="wait",
          exc_cls=SystemExit,
      ),
      dict(
          testcase_name="status_keyboard_interrupt",
          phase="status",
          exc_cls=KeyboardInterrupt,
      ),
      dict(
          testcase_name="status_system_exit",
          phase="status",
          exc_cls=SystemExit,
      ),
  )
  def test_keyboard_interrupt_and_system_exit_propagate_immediately(
      self, phase: str, exc_cls: type[BaseException]
  ):
    self.handler.register_work_unit(make_metadata(SRC))
    self.handler.register_work_unit(make_metadata(DST, auto_h2d=False))
    self.controller.start_transfer.side_effect = None
    if phase == "wait":
      self.controller.start_transfer.return_value = _FakeFuture(exc=exc_cls())
    else:
      self.controller.start_transfer.return_value = _FakeFuture()
      self.controller.get_transfer_status.side_effect = exc_cls()
    with self.assertRaises(exc_cls):
      self.handler.transfer(
          src_units=[SRC], dst_units=[DST], expected_block_count=4
      )

  def test_accepts_destination_superset_is_true(self):
    self.assertTrue(self.handler.accepts_destination_superset)
    self.assertTrue(self.handler.releases_source_after_transfer)

  def test_base_handler_capabilities_default_false(self):
    class _MinimalHandler(weight_sync.WeightSyncHandler):

      @property
      def mode(self) -> weight_sync.WeightSyncMode:
        return weight_sync.WeightSyncMode.NOOP

      def register_work_unit(
          self, metadata: weight_sync.WorkUnitMetadata
      ) -> None:
        del metadata

      def transfer(
          self,
          src_units,
          dst_units,
          req_id=None,
          generation=None,
      ) -> weight_sync.TransferResult:
        del src_units, dst_units, generation
        return weight_sync.TransferResult(req_id=req_id or "", success=True)

    minimal = _MinimalHandler()
    self.assertFalse(minimal.accepts_destination_superset)
    self.assertFalse(minimal.releases_source_after_transfer)

  def test_register_deduplicates_unchanged_and_telemetry_only_updates(self):
    base_w = weight_sync.TensorMetadata(
        name="moe/wi",
        shape=(16, 64),
        mesh_shape=(2, 2),
        layout=(1, 0),
        item_size=1,
        layer_idx=0,
        sharding_spec=("x", "y"),
    )
    patch_v1 = weight_sync.patch_tensor_metadata(
        base_w, segment_words=40, layer_idx=1, patch_capacity=23
    )
    base_meta = make_metadata(
        SRC,
        mesh_shape=(2, 2),
        mesh_axes=("x", "y"),
        variables=(base_w, patch_v1),
        auto_h2d=None,
    )
    with mock.patch.object(
        raiden_handler._RaidenTransport,
        "_validate_metadata",
        wraps=raiden_handler._RaidenTransport._validate_metadata,
    ) as validate_spy:
      self.handler.register_work_unit(base_meta)
      self.assertEqual(self.controller.register_work_unit.call_count, 1)
      self.assertEqual(validate_spy.call_count, 1)

      # Identical registration and per-round telemetry-only updates skip both
      # validation and controller registration.
      self.handler.register_work_unit(base_meta)
      telemetry_only = dataclasses.replace(
          base_meta,
          checksums={"moe/wi": 1.0},
          delta_device_statuses=("ok",),
      )
      self.handler.register_work_unit(telemetry_only)
      self.assertEqual(self.controller.register_work_unit.call_count, 1)
      self.assertEqual(validate_spy.call_count, 1)

      # Any structural change (shards, patch_capacity, auto_h2d) re-registers.
      self.handler.register_work_unit(
          dataclasses.replace(base_meta, shards=("10.0.0.1:20099",))
      )
      self.assertEqual(self.controller.register_work_unit.call_count, 2)

      patch_v2 = weight_sync.patch_tensor_metadata(
          base_w, segment_words=40, layer_idx=1, patch_capacity=31
      )
      self.handler.register_work_unit(
          dataclasses.replace(
              base_meta,
              shards=("10.0.0.1:20099",),
              variables=(base_w, patch_v2),
          )
      )
      self.assertEqual(self.controller.register_work_unit.call_count, 3)

      self.handler.register_work_unit(
          dataclasses.replace(
              base_meta,
              shards=("10.0.0.1:20099",),
              variables=(base_w, patch_v2),
              auto_h2d=False,
          )
      )
      self.assertEqual(self.controller.register_work_unit.call_count, 4)

  def test_register_failure_does_not_cache_and_preserves_prior_state(self):
    meta_v1 = make_metadata(SRC)
    self.controller.register_work_unit.side_effect = RuntimeError("transient")
    with self.assertRaisesRegex(RuntimeError, "transient"):
      self.handler.register_work_unit(meta_v1)
    self.assertNotIn(SRC, self.handler.registered_units)

    # Retrying after failure succeeds and caches `meta_v1`.
    self.controller.register_work_unit.side_effect = None
    self.handler.register_work_unit(meta_v1)
    self.assertEqual(self.controller.register_work_unit.call_count, 2)
    self.assertIn(SRC, self.handler.registered_units)

    # Failed replacement does not overwrite the cached `meta_v1` entry.
    meta_v2 = make_metadata(SRC, shards=("10.0.0.1:20099",))
    self.controller.register_work_unit.side_effect = RuntimeError("boom")
    with self.assertRaisesRegex(RuntimeError, "boom"):
      self.handler.register_work_unit(meta_v2)

    self.controller.register_work_unit.side_effect = None
    # Repeating `meta_v1` still hits cache; retrying `meta_v2` re-attempts.
    self.handler.register_work_unit(meta_v1)
    self.assertEqual(self.controller.register_work_unit.call_count, 3)
    self.handler.register_work_unit(meta_v2)
    self.assertEqual(self.controller.register_work_unit.call_count, 4)

  def test_concurrent_register_different_units_parallel_and_same_unit_serialized(
      self,
  ):
    # Distinct units must run `controller.register_work_unit` concurrently
    # (preserving Round-0 multi-unit parallelism).
    barrier = threading.Barrier(2, timeout=2.0)

    def _parallel_register(**kwargs):
      del kwargs
      barrier.wait()

    self.controller.register_work_unit.side_effect = _parallel_register
    errors: list[BaseException] = []

    def _run(meta):
      try:
        self.handler.register_work_unit(meta)
      except BaseException as exc:  # pylint: disable=broad-except
        errors.append(exc)

    t1 = threading.Thread(target=_run, args=(make_metadata(SRC),))
    t2 = threading.Thread(target=_run, args=(make_metadata(DST),))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    self.assertEmpty(errors)
    self.assertEqual(self.handler.registered_units, frozenset({SRC, DST}))

    # Concurrent registrations for the SAME unit must serialize so cached
    # normalized metadata never drifts from the last controller call.
    in_flight = 0
    overlap_detected = False
    observed_shards: list[tuple[str, ...]] = []
    state_lock = threading.Lock()
    first_entered = threading.Event()
    second_started = threading.Event()
    second_entered = threading.Event()
    release_first = threading.Event()
    self.addCleanup(release_first.set)

    def _serialized_register(**kwargs):
      nonlocal in_flight, overlap_detected
      shards = tuple(kwargs["shards"])
      with state_lock:
        in_flight += 1
        if in_flight > 1:
          overlap_detected = True
        first_call = len(observed_shards) == 0 and not first_entered.is_set()
        if first_call:
          first_entered.set()
      if first_call:
        release_first.wait(timeout=2.0)
      else:
        second_entered.set()
      with state_lock:
        observed_shards.append(shards)
        in_flight -= 1

    def _run_second(meta):
      second_started.set()
      _run(meta)

    self.controller.register_work_unit.side_effect = _serialized_register
    meta_a = make_metadata(SRC, shards=("10.0.0.1:21001",))
    meta_b = make_metadata(SRC, shards=("10.0.0.1:21002",))
    ta = threading.Thread(target=_run, args=(meta_a,))
    tb = threading.Thread(target=_run_second, args=(meta_b,))
    ta.start()
    self.assertTrue(first_entered.wait(timeout=2.0))
    tb.start()
    self.assertTrue(second_started.wait(timeout=2.0))
    # Negative control: `tb` must block on `unit_lock` while `ta` is held.
    self.assertFalse(second_entered.wait(timeout=0.05))
    release_first.set()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    self.assertEmpty(errors)
    self.assertTrue(second_entered.is_set())
    self.assertFalse(overlap_detected)
    self.assertLen(observed_shards, 2)
    self.assertEqual(
        self.handler._transport._registered[SRC].shards, observed_shards[-1]
    )


def _controller_supports_variable_fingerprint_plan_cache() -> bool:
  """Whether the installed `tpu_sync` wheel keys plan cache by variables."""
  return (
      "max_plan_cache_size"
      in inspect.signature(
          raiden_handler.raiden_controller.RaidenController.__init__
      ).parameters
  )


class RealRaidenControllerDeltaPlanTest(absltest.TestCase):
  """Exercises `RaidenHandler` + real `RaidenController` with delta layouts."""

  def setUp(self):
    super().setUp()
    server_cls = self.enter_context(
        mock.patch.object(
            raiden_handler.raiden_controller,
            "RaidenControllerServer",
            autospec=True,
        )
    )
    server_cls.return_value.start.return_value = 15000

  def _make_handler(self) -> raiden_handler.RaidenHandler:
    handler = raiden_handler.RaidenHandler(port=0)
    self.addCleanup(handler.close)
    return handler

  def test_replicated_source_bf16_patch_variables_deduplicate_to_one_segment_per_rollout_shard(
      self,
  ):
    # Reproduces 397B 256-chip trainer -> 8-chip rollout on aligned <16 MiB
    # BF16 layers:
    #   - shared_expert.wi: trainer_mesh=(1,8) replicated 32x, rollout=(1,8)
    #   - routed_experts.gate: trainer_mesh=(1,1) replicated 256x, rollout=(1,1)
    handler = self._make_handler()
    src_unit = WorkUnitId(job_name="trainer", job_replica_id="0")
    dst_unit = WorkUnitId(job_name="rollout_0", job_replica_id="0")
    src_id = raiden_handler.raiden_controller.RaidenId(
        job_name="trainer", job_replica_id="0"
    )
    dst_id = raiden_handler.raiden_controller.RaidenId(
        job_name="rollout_0", job_replica_id="0"
    )
    src_shards = tuple(f"10.0.0.{i // 8}:2000" for i in range(256))
    src_ctrl = ",".join(f"10.0.0.{h}:2500" for h in range(32))
    dst_shards = ("10.1.0.0:3000",) * 8
    dst_ctrl = "10.1.0.0:3500"

    shared_src_w = weight_sync.TensorMetadata(
        name="shared_expert.wi",
        shape=(2048, 4096),
        mesh_shape=(1, 8),
        layout=(1, 0),
        item_size=2,
        layer_idx=0,
        sharding_spec=("", "tp"),
        global_shard_indices=tuple(i % 8 for i in range(256)),
    )
    gate_src_w = weight_sync.TensorMetadata(
        name="routed_experts.gate",
        shape=(4096, 512),
        mesh_shape=(1, 1),
        layout=(1, 0),
        item_size=2,
        layer_idx=1,
        sharding_spec=("", ""),
        global_shard_indices=(0,) * 256,
    )
    shared_src_p = weight_sync.patch_tensor_metadata(
        shared_src_w, segment_words=100, layer_idx=2, patch_capacity=64
    )
    gate_src_p = weight_sync.patch_tensor_metadata(
        gate_src_w, segment_words=64, layer_idx=3, patch_capacity=32
    )

    shared_dst_w = weight_sync.TensorMetadata(
        name="shared_expert.wi",
        shape=(2048, 4096),
        mesh_shape=(1, 8),
        layout=(1, 0),
        item_size=2,
        layer_idx=0,
        sharding_spec=("", "tp"),
        global_shard_indices=tuple(range(8)),
    )
    gate_dst_w = weight_sync.TensorMetadata(
        name="routed_experts.gate",
        shape=(4096, 512),
        mesh_shape=(1, 1),
        layout=(1, 0),
        item_size=2,
        layer_idx=1,
        sharding_spec=("", ""),
        global_shard_indices=(0,) * 8,
    )
    shared_dst_p = weight_sync.patch_tensor_metadata(
        shared_dst_w, source_mesh_shape=(1, 8), segment_words=100, layer_idx=2
    )
    gate_dst_p = weight_sync.patch_tensor_metadata(
        gate_dst_w, source_mesh_shape=(1, 1), segment_words=64, layer_idx=3
    )

    superset_src = weight_sync.WorkUnitMetadata(
        unit=src_unit,
        shards=src_shards,
        control_plane_rpc_address=src_ctrl,
        mesh_shape=(32, 8),
        mesh_axes=("fsdp", "tp"),
        variables=(shared_src_w, gate_src_w, shared_src_p, gate_src_p),
    )
    superset_dst = weight_sync.WorkUnitMetadata(
        unit=dst_unit,
        shards=dst_shards,
        control_plane_rpc_address=dst_ctrl,
        mesh_shape=(1, 8),
        mesh_axes=("fsdp", "tp"),
        variables=(shared_dst_w, gate_dst_w, shared_dst_p, gate_dst_p),
    )
    delta_src = delta_round_policy.for_round(
        superset_src, delta_round_policy.RoundKind.DELTA
    )
    handler.register_work_unit(delta_src)
    handler.register_work_unit(superset_dst)

    controller = handler._transport._controller
    sched = asyncio.run(
        controller.warmup_transfer_plan(
            src_units=[src_id],
            dst_units=[dst_id],
            group_size=128,
            skip_tiling={i: False for i in range(4)},
        )
    )

    # Exactly 1 segment per rollout shard (8 shards each) = 16 total blocks.
    self.assertEqual(sched.dst_unit_layer_counts[dst_id], {2: 8, 3: 8})
    self.assertEqual(sched.expected_block_count, 16)
    for layer_idx, expected_bytes in ((2, 100 * 4), (3, 64 * 4)):
      pid = sched.variable_to_plan_id[src_id][layer_idx]
      plan = sched.variable_plans[src_id][pid]
      dst_shards_seen = []
      for chunks in plan.values():
        for chunk in chunks:
          local_dst_idx, dst_off, src_off, size = chunk[:4]
          dst_shards_seen.append(local_dst_idx)
          self.assertEqual(dst_off, 0)
          self.assertEqual(src_off, 0)
          self.assertEqual(size, expected_bytes)
      self.assertEqual(sorted(dst_shards_seen), list(range(8)))

  def _make_superset_round_manifests(self):
    src_unit = WorkUnitId(job_name="trainer", job_replica_id="0")
    dst_unit = WorkUnitId(job_name="rollout_0", job_replica_id="0")
    src_id = raiden_handler.raiden_controller.RaidenId(
        job_name="trainer", job_replica_id="0"
    )
    dst_id = raiden_handler.raiden_controller.RaidenId(
        job_name="rollout_0", job_replica_id="0"
    )
    src_w = weight_sync.TensorMetadata(
        name="moe/wi",
        shape=(16, 64),
        mesh_shape=(2, 4),
        layout=(1, 0),
        item_size=1,
        layer_idx=0,
        sharding_spec=("e", "f"),
        global_shard_indices=tuple(range(8)),
    )
    src_dense = weight_sync.TensorMetadata(
        name="norm",
        shape=(64,),
        mesh_shape=(1,),
        layout=(0,),
        item_size=2,
        layer_idx=1,
        sharding_spec=("",),
        global_shard_indices=(0,) * 8,
    )
    src_p = weight_sync.patch_tensor_metadata(
        src_w, segment_words=40, layer_idx=2, patch_capacity=23
    )
    dst_w = weight_sync.TensorMetadata(
        name="moe/wi",
        shape=(16, 64),
        mesh_shape=(2, 1),
        layout=(1, 0),
        item_size=1,
        layer_idx=0,
        sharding_spec=("e", ""),
        global_shard_indices=(0, 1),
    )
    dst_dense = weight_sync.TensorMetadata(
        name="norm",
        shape=(64,),
        mesh_shape=(1,),
        layout=(0,),
        item_size=2,
        layer_idx=1,
        sharding_spec=("",),
        global_shard_indices=(0, 0),
    )
    dst_p = weight_sync.patch_tensor_metadata(
        dst_w, source_mesh_shape=(2, 4), segment_words=40, layer_idx=2
    )
    superset_src = weight_sync.WorkUnitMetadata(
        unit=src_unit,
        shards=("10.0.0.1:2000",) * 8,
        control_plane_rpc_address="10.0.0.1:2500",
        mesh_shape=(2, 4),
        mesh_axes=("e", "f"),
        variables=(src_w, src_dense, src_p),
    )
    superset_dst = weight_sync.WorkUnitMetadata(
        unit=dst_unit,
        shards=("10.0.0.2:3000",) * 2,
        control_plane_rpc_address="10.0.0.2:3500",
        mesh_shape=(2,),
        mesh_axes=("e",),
        variables=(dst_w, dst_dense, dst_p),
    )
    return src_id, dst_id, superset_src, superset_dst

  def test_destination_superset_matches_filtered_block_counts_across_full_and_delta(
      self,
  ):
    src_id, dst_id, superset_src, superset_dst = (
        self._make_superset_round_manifests()
    )
    full_src = delta_round_policy.for_round(
        superset_src, delta_round_policy.RoundKind.FULL
    )
    delta_src = delta_round_policy.for_round(
        superset_src, delta_round_policy.RoundKind.DELTA
    )
    full_dst = delta_round_policy.for_round(
        superset_dst, delta_round_policy.RoundKind.FULL
    )
    delta_dst = delta_round_policy.for_round(
        superset_dst, delta_round_policy.RoundKind.DELTA
    )

    # Reference handler where dst is filtered per round.
    ref_handler = self._make_handler()
    ref = ref_handler._transport._controller
    skip = {0: False, 1: False, 2: False}
    ref_handler.register_work_unit(full_src)
    ref_handler.register_work_unit(full_dst)
    ref_full = asyncio.run(
        ref.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )
    ref_handler.register_work_unit(delta_src)
    ref_handler.register_work_unit(delta_dst)
    ref_delta = asyncio.run(
        ref.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )

    # Superset handler: register dst ONCE with superset, switch ONLY src.
    sup_handler = self._make_handler()
    self.assertTrue(sup_handler.accepts_destination_superset)
    ctrl = sup_handler._transport._controller
    sup_handler.register_work_unit(superset_dst)
    sup_handler.register_work_unit(full_src)
    sup_full_1 = asyncio.run(
        ctrl.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )
    self.assertEqual(
        sup_full_1.expected_block_count, ref_full.expected_block_count
    )
    self.assertEqual(
        sup_full_1.dst_unit_layer_counts, ref_full.dst_unit_layer_counts
    )

    # Switch ONLY src to DELTA.
    sup_handler.register_work_unit(delta_src)
    sup_delta_1 = asyncio.run(
        ctrl.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )
    self.assertEqual(
        sup_delta_1.expected_block_count, ref_delta.expected_block_count
    )
    self.assertEqual(
        sup_delta_1.dst_unit_layer_counts, ref_delta.dst_unit_layer_counts
    )

    # Switch ONLY src back to FULL: must match FULL block counts.
    sup_handler.register_work_unit(full_src)
    sup_full_2 = asyncio.run(
        ctrl.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )
    self.assertEqual(
        sup_full_2.expected_block_count, ref_full.expected_block_count
    )
    self.assertEqual(
        sup_full_2.dst_unit_layer_counts, ref_full.dst_unit_layer_counts
    )

  def test_destination_superset_preserves_plan_cache_across_full_and_delta(
      self,
  ):
    if not _controller_supports_variable_fingerprint_plan_cache():
      self.skipTest(
          "Installed tpu_sync wheel predates variable-fingerprint plan"
          " caching (RaidenController.__init__(..., max_plan_cache_size))"
      )
    src_id, dst_id, superset_src, superset_dst = (
        self._make_superset_round_manifests()
    )
    full_src = delta_round_policy.for_round(
        superset_src, delta_round_policy.RoundKind.FULL
    )
    delta_src = delta_round_policy.for_round(
        superset_src, delta_round_policy.RoundKind.DELTA
    )
    skip = {0: False, 1: False, 2: False}

    sup_handler = self._make_handler()
    ctrl = sup_handler._transport._controller
    sup_handler.register_work_unit(superset_dst)

    sup_handler.register_work_unit(full_src)
    sup_full_1 = asyncio.run(
        ctrl.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )
    sup_handler.register_work_unit(delta_src)
    asyncio.run(
        ctrl.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )
    self.assertEqual(ctrl.get_plan_cache_size(), 2)

    sup_handler.register_work_unit(full_src)
    sup_full_2 = asyncio.run(
        ctrl.warmup_transfer_plan(
            [src_id], [dst_id], group_size=128, skip_tiling=skip
        )
    )
    self.assertIs(sup_full_2, sup_full_1)

  def test_multi_host_attach_host_dispatches_per_host_owned_shards(self):
    handler = self._make_handler()
    ctrl = handler._transport._controller
    src_unit = WorkUnitId(job_name="trainer", job_replica_id="")
    dst_unit = WorkUnitId(job_name="rollout_0", job_replica_id="0")
    src_id = raiden_handler.raiden_controller.RaidenId(
        job_name="trainer", job_replica_id=""
    )

    host0 = weight_sync.HostDescriptor(
        job_replica_id="0",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=("10.0.0.1:8000",) * 4,
    )
    host1 = weight_sync.HostDescriptor(
        job_replica_id="1",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=("10.0.0.2:8000",) * 4,
    )
    src_var = weight_sync.TensorMetadata(
        name="layer0.weight",
        shape=(16, 64),
        mesh_shape=(4, 2),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("fsdp", "tp"),
        global_shard_indices=tuple(range(8)),
    )
    dst_var = weight_sync.TensorMetadata(
        name="layer0.weight",
        shape=(16, 64),
        mesh_shape=(1, 2),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("", "tp"),
        global_shard_indices=(0, 1),
    )
    src_meta = weight_sync.WorkUnitMetadata(
        unit=src_unit,
        shards=host0.shards + host1.shards,
        control_plane_rpc_address="10.0.0.1:9000,10.0.0.2:9000",
        mesh_shape=(4, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(src_var,),
        host_descriptors=(host0, host1),
    )
    dst_meta = weight_sync.WorkUnitMetadata(
        unit=dst_unit,
        shards=("10.1.0.1:8100",) * 2,
        control_plane_rpc_address="10.1.0.1:9100",
        mesh_shape=(1, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(dst_var,),
    )

    handler.register_work_unit(src_meta)
    handler.register_work_unit(dst_meta)

    src_entity = ctrl.get_entity(src_id)
    self.assertIsNotNone(src_entity)
    self.assertEqual(src_entity.num_hosts, 2)
    self.assertEqual(src_entity.shards, list(host0.shards + host1.shards))

    sent_requests: dict[str, list[Any]] = {}
    ok_resp = raiden_handler.raiden_service_pb2.ControlResponse(
        success=True
    ).SerializeToString()

    async def _fake_send_rpc(
        self_entity: Any, addr: str, payload: bytes, timeout: float = 600.0
    ) -> bytes:
      del self_entity, timeout
      req = raiden_handler.raiden_service_pb2.ControlRequest()
      req.ParseFromString(payload)
      sent_requests.setdefault(addr, []).append(req)
      return ok_resp

    with mock.patch.object(
        raiden_handler.raiden_controller.JobEntity,
        "_send_rpc",
        autospec=True,
        side_effect=_fake_send_rpc,
    ):
      result = handler.transfer(
          src_units=[src_unit],
          dst_units=[dst_unit],
          req_id="multihost-r1",
          generation=1,
          skip_d2h=True,
          skip_tiling={0: False},
      )

    self.assertTrue(result.success, result.message)
    plan = ctrl.get_plan("multihost-r1")
    self.assertIsNotNone(plan)
    self.assertEqual(
        plan.endpoint_to_shards[(src_id, "10.0.0.1:9000")], {0, 1, 2, 3}
    )
    self.assertEqual(
        plan.endpoint_to_shards[(src_id, "10.0.0.2:9000")], {4, 5, 6, 7}
    )

    self.assertIn("10.0.0.1:9000", sent_requests)
    self.assertIn("10.0.0.2:9000", sent_requests)
    self.assertIn("10.1.0.1:9100", sent_requests)
    host0_scheds = sent_requests["10.0.0.1:9000"][
        0
    ].start_transfer_request.shard_push_schedules
    host1_scheds = sent_requests["10.0.0.2:9000"][
        0
    ].start_transfer_request.shard_push_schedules
    self.assertEqual(set(host0_scheds.keys()), {0, 1, 2, 3})
    self.assertEqual(set(host1_scheds.keys()), {4, 5, 6, 7})

    # Re-registering with updated host ports cleanly replaces attached hosts.
    updated_host0 = dataclasses.replace(
        host0, control_plane_rpc_address="10.0.0.1:9010"
    )
    updated_host1 = dataclasses.replace(
        host1, control_plane_rpc_address="10.0.0.2:9010"
    )
    handler.register_work_unit(
        dataclasses.replace(
            src_meta,
            control_plane_rpc_address="10.0.0.1:9010,10.0.0.2:9010",
            host_descriptors=(updated_host0, updated_host1),
        )
    )
    sent_requests.clear()
    with mock.patch.object(
        raiden_handler.raiden_controller.JobEntity,
        "_send_rpc",
        autospec=True,
        side_effect=_fake_send_rpc,
    ):
      result2 = handler.transfer(
          src_units=[src_unit],
          dst_units=[dst_unit],
          req_id="multihost-r2",
          generation=2,
          skip_d2h=True,
          skip_tiling={0: False},
      )
    self.assertTrue(result2.success, result2.message)
    self.assertEqual(
        set(sent_requests.keys()),
        {"10.0.0.1:9010", "10.0.0.2:9010", "10.1.0.1:9100"},
    )
    self.assertEqual(
        set(
            sent_requests["10.0.0.1:9010"][
                0
            ].start_transfer_request.shard_push_schedules.keys()
        ),
        {0, 1, 2, 3},
    )
    self.assertEqual(
        set(
            sent_requests["10.0.0.2:9010"][
                0
            ].start_transfer_request.shard_push_schedules.keys()
        ),
        {4, 5, 6, 7},
    )

  def test_multi_host_interleaved_torus_dispatches_host_major_keys(self):
    handler = self._make_handler()
    src_unit = weight_sync.WorkUnitId("trainer", "")
    dst_unit = weight_sync.WorkUnitId("sampler", "")
    host0 = weight_sync.HostDescriptor(
        job_replica_id="0",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=("10.0.0.1:8000",) * 4,
    )
    host1 = weight_sync.HostDescriptor(
        job_replica_id="1",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=("10.0.0.2:8000",) * 4,
    )
    # 2x4 TPU torus: Host 0 owns slices (0, 1, 4, 5) -> TP cols {0, 1};
    # Host 1 owns slices (2, 3, 6, 7) -> TP cols {2, 3}.
    src_var = weight_sync.TensorMetadata(
        name="layer0.weight",
        shape=(16, 64),
        mesh_shape=(2, 4),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("fsdp", "tp"),
        global_shard_indices=(0, 1, 4, 5, 2, 3, 6, 7),
    )
    dst_var = weight_sync.TensorMetadata(
        name="layer0.weight",
        shape=(16, 64),
        mesh_shape=(1, 4),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("", "tp"),
        global_shard_indices=(0, 1, 2, 3),
    )
    src_meta = weight_sync.WorkUnitMetadata(
        unit=src_unit,
        shards=host0.shards + host1.shards,
        control_plane_rpc_address="10.0.0.1:9000,10.0.0.2:9000",
        mesh_shape=(2, 4),
        mesh_axes=("fsdp", "tp"),
        variables=(src_var,),
        host_descriptors=(host0, host1),
    )
    dst_meta = weight_sync.WorkUnitMetadata(
        unit=dst_unit,
        shards=("10.1.0.1:8100",) * 4,
        control_plane_rpc_address="10.1.0.1:9100",
        mesh_shape=(1, 4),
        mesh_axes=("fsdp", "tp"),
        variables=(dst_var,),
    )

    handler.register_work_unit(src_meta)
    handler.register_work_unit(dst_meta)

    sent_requests: dict[str, list[Any]] = {}
    ok_resp = raiden_handler.raiden_service_pb2.ControlResponse(
        success=True
    ).SerializeToString()

    async def _fake_send_rpc(
        self_entity: Any, addr: str, payload: bytes, timeout: float = 600.0
    ) -> bytes:
      del self_entity, timeout
      req = raiden_handler.raiden_service_pb2.ControlRequest()
      req.ParseFromString(payload)
      sent_requests.setdefault(addr, []).append(req)
      return ok_resp

    with mock.patch.object(
        raiden_handler.raiden_controller.JobEntity,
        "_send_rpc",
        autospec=True,
        side_effect=_fake_send_rpc,
    ):
      result = handler.transfer(
          src_units=[src_unit],
          dst_units=[dst_unit],
          req_id="torus-r1",
          generation=1,
          skip_d2h=True,
          skip_tiling={0: False},
      )

    self.assertTrue(result.success, result.message)
    host0_scheds = sent_requests["10.0.0.1:9000"][
        0
    ].start_transfer_request.shard_push_schedules
    host1_scheds = sent_requests["10.0.0.2:9000"][
        0
    ].start_transfer_request.shard_push_schedules
    self.assertEqual(set(host0_scheds.keys()), {0, 1, 2, 3})
    self.assertEqual(set(host1_scheds.keys()), {4, 5, 6, 7})

    def _dst_for_key(scheds, k):
      return {e.dst_shard_idx for e in scheds[k].entries}

    # Host 0 local slots 0..3 hold logical slices (0, 1, 4, 5) -> TP {0,1,0,1}.
    self.assertEqual(_dst_for_key(host0_scheds, 0), {0})
    self.assertEqual(_dst_for_key(host0_scheds, 1), {1})
    self.assertEqual(_dst_for_key(host0_scheds, 2), {0})
    self.assertEqual(_dst_for_key(host0_scheds, 3), {1})
    # Host 1 local slots 4..7 hold logical slices (2, 3, 6, 7) -> TP {2,3,2,3}.
    self.assertEqual(_dst_for_key(host1_scheds, 4), {2})
    self.assertEqual(_dst_for_key(host1_scheds, 5), {3})
    self.assertEqual(_dst_for_key(host1_scheds, 6), {2})
    self.assertEqual(_dst_for_key(host1_scheds, 7), {3})

  def test_reregister_changing_only_host_descriptors_clears_stale_replicas(
      self,
  ):
    handler = self._make_handler()
    ctrl = handler._transport._controller
    src_unit = WorkUnitId(job_name="trainer", job_replica_id="")
    dst_unit = WorkUnitId(job_name="rollout_0", job_replica_id="0")
    src_id = raiden_handler.raiden_controller.RaidenId(
        job_name="trainer", job_replica_id=""
    )

    flat_shards = (
        "10.0.0.1:8000",
        "10.0.0.1:8001",
        "10.0.0.2:8000",
        "10.0.0.2:8001",
    )
    flat_ctrl = "10.0.0.1:9000,10.0.0.2:9000"
    src_var = weight_sync.TensorMetadata(
        name="layer0.weight",
        shape=(8, 16),
        mesh_shape=(2, 2),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("fsdp", "tp"),
        global_shard_indices=(0, 1, 2, 3),
    )
    dst_var = weight_sync.TensorMetadata(
        name="layer0.weight",
        shape=(8, 16),
        mesh_shape=(1, 2),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("", "tp"),
        global_shard_indices=(0, 1),
    )
    host0 = weight_sync.HostDescriptor(
        job_replica_id="0",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=flat_shards[:2],
    )
    host1 = weight_sync.HostDescriptor(
        job_replica_id="1",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=flat_shards[2:],
    )
    src_meta = weight_sync.WorkUnitMetadata(
        unit=src_unit,
        shards=flat_shards,
        control_plane_rpc_address=flat_ctrl,
        mesh_shape=(2, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(src_var,),
        host_descriptors=(host0, host1),
    )
    dst_meta = weight_sync.WorkUnitMetadata(
        unit=dst_unit,
        shards=("10.1.0.1:8100",) * 2,
        control_plane_rpc_address="10.1.0.1:9100",
        mesh_shape=(1, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(dst_var,),
    )
    handler.register_work_unit(src_meta)
    handler.register_work_unit(dst_meta)

    # Change ONLY host_descriptors (new replica IDs and 1+3 shard split) while
    # flat shards, control_plane_rpc_address, and variables stay unchanged.
    host2 = weight_sync.HostDescriptor(
        job_replica_id="2",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=flat_shards[:1],
    )
    host3 = weight_sync.HostDescriptor(
        job_replica_id="3",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=flat_shards[1:],
    )
    handler.register_work_unit(
        dataclasses.replace(src_meta, host_descriptors=(host2, host3))
    )

    src_entity = ctrl.get_entity(src_id)
    self.assertIsNotNone(src_entity)
    self.assertEqual(src_entity.num_hosts, 2)
    self.assertEqual(
        [h.job_replica_id for h in src_entity.hosts], ["2", "3"]
    )
    self.assertEqual(src_entity.shards, list(flat_shards))
    self.assertEqual(
        src_entity.host_endpoints, ["10.0.0.1:9000", "10.0.0.2:9000"]
    )

    sent_requests: dict[str, list[Any]] = {}
    ok_resp = raiden_handler.raiden_service_pb2.ControlResponse(
        success=True
    ).SerializeToString()

    async def _fake_send_rpc(
        self_entity: Any, addr: str, payload: bytes, timeout: float = 600.0
    ) -> bytes:
      del self_entity, timeout
      req = raiden_handler.raiden_service_pb2.ControlRequest()
      req.ParseFromString(payload)
      sent_requests.setdefault(addr, []).append(req)
      return ok_resp

    with mock.patch.object(
        raiden_handler.raiden_controller.JobEntity,
        "_send_rpc",
        autospec=True,
        side_effect=_fake_send_rpc,
    ):
      result = handler.transfer(
          src_units=[src_unit],
          dst_units=[dst_unit],
          req_id="reattach-r1",
          generation=1,
          skip_d2h=True,
          skip_tiling={0: False},
      )
    self.assertTrue(result.success, result.message)
    self.assertEqual(
        set(
            sent_requests["10.0.0.1:9000"][
                0
            ].start_transfer_request.shard_push_schedules.keys()
        ),
        {0},
    )
    self.assertEqual(
        set(
            sent_requests["10.0.0.2:9000"][
                0
            ].start_transfer_request.shard_push_schedules.keys()
        ),
        {1, 2, 3},
    )

    # Clearing host_descriptors while flat fields stay identical removes prior
    # replica entries and restores flat endpoint/shard mapping.
    handler.register_work_unit(
        dataclasses.replace(src_meta, host_descriptors=())
    )
    self.assertEqual(src_entity.shards, list(flat_shards))
    self.assertEqual(
        src_entity.host_endpoints, ["10.0.0.1:9000", "10.0.0.2:9000"]
    )
    self.assertEqual(
        [h.job_replica_id for h in src_entity.hosts], ["0", "1"]
    )
    self.assertEqual([len(h.shards) for h in src_entity.hosts], [2, 2])

  def test_partial_attach_failure_clears_stale_hosts_before_next_registration(
      self,
  ):
    handler = self._make_handler()
    ctrl = handler._transport._controller
    src_unit = WorkUnitId(job_name="trainer", job_replica_id="")
    src_id = raiden_handler.raiden_controller.RaidenId(
        job_name="trainer", job_replica_id=""
    )
    flat_shards = (
        "10.0.0.1:8000",
        "10.0.0.1:8001",
        "10.0.0.2:8000",
        "10.0.0.2:8001",
    )
    flat_ctrl = "10.0.0.1:9000,10.0.0.2:9000"
    src_var = weight_sync.TensorMetadata(
        name="layer0.weight",
        shape=(8, 16),
        mesh_shape=(2, 2),
        layout=(1, 0),
        item_size=4,
        layer_idx=0,
        sharding_spec=("fsdp", "tp"),
        global_shard_indices=(0, 1, 2, 3),
    )
    host2 = weight_sync.HostDescriptor(
        job_replica_id="2",
        control_plane_rpc_address="10.0.0.1:9000",
        shards=flat_shards[:1],
    )
    host3 = weight_sync.HostDescriptor(
        job_replica_id="3",
        control_plane_rpc_address="10.0.0.2:9000",
        shards=flat_shards[1:],
    )
    src_meta = weight_sync.WorkUnitMetadata(
        unit=src_unit,
        shards=flat_shards,
        control_plane_rpc_address=flat_ctrl,
        mesh_shape=(2, 2),
        mesh_axes=("fsdp", "tp"),
        variables=(src_var,),
        host_descriptors=(host2, host3),
    )

    real_attach = ctrl.attach_host
    attach_calls = 0

    def _fail_second_attach(*args, **kwargs):
      nonlocal attach_calls
      attach_calls += 1
      if attach_calls == 2:
        raise RuntimeError("host3 down")
      return real_attach(*args, **kwargs)

    with mock.patch.object(
        ctrl, "attach_host", side_effect=_fail_second_attach
    ):
      with self.assertRaisesRegex(RuntimeError, "host3 down"):
        handler.register_work_unit(src_meta)

    # Retrying with identical flat fields but empty host_descriptors must not
    # leave partially attached host "2" (1-shard split) on the entity.
    handler.register_work_unit(
        dataclasses.replace(src_meta, host_descriptors=())
    )
    src_entity = ctrl.get_entity(src_id)
    self.assertIsNotNone(src_entity)
    self.assertEqual(src_entity.shards, list(flat_shards))
    self.assertEqual(
        src_entity.host_endpoints, ["10.0.0.1:9000", "10.0.0.2:9000"]
    )
    self.assertEqual(
        [h.job_replica_id for h in src_entity.hosts], ["0", "1"]
    )
    self.assertEqual([len(h.shards) for h in src_entity.hosts], [2, 2])


class RealRaidenControllerFailureTest(absltest.TestCase):
  """Pins `RaidenHandler` failure handling against real `RaidenController`."""

  def setUp(self):
    super().setUp()
    server_cls = self.enter_context(
        mock.patch.object(
            raiden_handler.raiden_controller,
            "RaidenControllerServer",
            autospec=True,
        )
    )
    server_cls.return_value.start.return_value = 15000

  def _make_registered_handler(self) -> raiden_handler.RaidenHandler:
    handler = raiden_handler.RaidenHandler(port=0)
    self.addCleanup(handler.close)
    handler.register_work_unit(
        make_metadata(
            SRC,
            shards=("10.0.0.1:20000",) * 4,
            control_plane_rpc_address="10.0.0.1:20001",
            auto_h2d=False,
        )
    )
    handler.register_work_unit(
        make_metadata(
            DST,
            shards=("10.0.0.2:20000",) * 4,
            control_plane_rpc_address="10.0.0.2:20001",
            auto_h2d=False,
        )
    )
    return handler

  def test_driver_rpc_failure_is_outcome_unknown_and_marks_status_failed(self):
    handler = self._make_registered_handler()
    ctrl = handler._transport._controller
    rpc_err = RuntimeError("worker rpc dead")

    with mock.patch.object(
        ctrl.worker_rpc_client,
        "start_transfer",
        autospec=True,
        side_effect=rpc_err,
    ):
      with self.assertRaisesRegex(
          weight_sync.TransferOutcomeUnknownError,
          "controller future or final status",
      ) as ctx:
        handler.transfer(
            src_units=[SRC],
            dst_units=[DST],
            expected_block_count=4,
            req_id="req_driver_fail",
        )

    self.assertIs(ctx.exception.__cause__, rpc_err)
    self.assertEqual(
        ctrl.get_transfer_status("req_driver_fail"),
        raiden_handler.controller_service_pb2.GetTransferStatusResponse.STATUS_FAILED,
    )

  def test_non_driver_wait_threadsafe_status_failed_is_outcome_unknown(self):
    handler = self._make_registered_handler()
    ctrl = handler._transport._controller
    rpc_err = RuntimeError("peer killed during push")

    with mock.patch.object(
        ctrl.worker_rpc_client,
        "start_transfer",
        autospec=True,
        side_effect=rpc_err,
    ):
      # First caller drives the real RaidenFuture to failure.
      with self.assertRaisesRegex(
          weight_sync.TransferOutcomeUnknownError,
          "controller future or final status",
      ) as driver_ctx:
        handler.transfer(
            src_units=[SRC],
            dst_units=[DST],
            expected_block_count=4,
            req_id="req_shared_fail",
        )
      self.assertIs(driver_ctx.exception.__cause__, rpc_err)

      # Second caller joins the same req_id via RaidenFuture.wait_threadsafe
      # (which returns None) and must still fail closed on STATUS_FAILED with
      # the original driver exception chained from future.exception().
      with self.assertRaisesRegex(
          weight_sync.TransferOutcomeUnknownError,
          "STATUS_FAILED",
      ) as ctx:
        handler.transfer(
            src_units=[SRC],
            dst_units=[DST],
            expected_block_count=4,
            req_id="req_shared_fail",
        )

    self.assertIs(ctx.exception.__cause__, rpc_err)

  def test_cancelled_error_is_outcome_unknown_despite_completed_status(self):
    handler = self._make_registered_handler()
    ctrl = handler._transport._controller
    cancelled_err = asyncio.CancelledError()

    with mock.patch.object(
        ctrl.worker_rpc_client,
        "start_transfer",
        autospec=True,
        side_effect=cancelled_err,
    ):
      with self.assertRaisesRegex(
          weight_sync.TransferOutcomeUnknownError,
          "controller future or final status",
      ) as ctx:
        handler.transfer(
            src_units=[SRC],
            dst_units=[DST],
            expected_block_count=4,
            req_id="req_cancelled",
        )

    self.assertIsInstance(ctx.exception.__cause__, asyncio.CancelledError)
    # Real RaidenFuture.wait() catches only Exception, so CancelledError leaves
    # _exception=None and STATUS_COMPLETED; handler must still fail closed.
    self.assertEqual(
        ctrl.get_transfer_status("req_cancelled"),
        raiden_handler.controller_service_pb2.GetTransferStatusResponse.STATUS_COMPLETED,
    )


if __name__ == "__main__":
  absltest.main()
